
import csv
import json
import math
import re
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

FEATURE_DIR = BASE_DIR / "ai_training" / "features"
CHECKPOINT_DIR = BASE_DIR / "ai_training" / "checkpoints"
RESULT_DIR = BASE_DIR / "ai_training" / "results"

CALIBRATION_FILE = (
    FEATURE_DIR / "calibration_biomedclip_features.pt"
)

TEST_FILE = (
    FEATURE_DIR / "test_biomedclip_features.pt"
)

CHECKPOINT_FILE = (
    CHECKPOINT_DIR / "best_retrieval_multipositive.pth"
)

CSV_OUTPUT = (
    RESULT_DIR / "conformal_prediction_test.csv"
)

JSON_OUTPUT = (
    RESULT_DIR / "conformal_prediction_test.json"
)

DEVICE = torch.device("cpu")

ALPHA_VALUES = [0.10, 0.05]

BATCH_SIZE = 256

torch.set_num_threads(4)
torch.manual_seed(42)


# ============================================================
# RETRIEVAL MODEL
# ============================================================

class ProjectionHead(nn.Module):

    def __init__(self):

        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(512, 256),
            nn.GELU(),
            nn.Linear(256, 512)
        )

        self.residual_scale = nn.Parameter(
            torch.tensor(0.1)
        )

        nn.init.zeros_(self.network[2].weight)
        nn.init.zeros_(self.network[2].bias)

    def forward(self, x):

        projected = (
            x + self.residual_scale * self.network(x)
        )

        return F.normalize(projected, dim=1)


class RetrievalModel(nn.Module):

    def __init__(self):

        super().__init__()

        self.image_projection = ProjectionHead()
        self.text_projection = ProjectionHead()


# ============================================================
# NORMALIZE IMPRESSIONS
# ============================================================

def normalize_impression(text):

    text = str(text).lower()

    text = re.sub(
        r"[^a-z0-9]+",
        " ",
        text
    )

    return " ".join(text.split())


# ============================================================
# LOAD FEATURES
# ============================================================

def load_features(file_path):

    if not file_path.exists():
        raise FileNotFoundError(file_path)

    data = torch.load(
        file_path,
        map_location="cpu",
        weights_only=False
    )

    required_keys = [
        "image_features",
        "text_features",
        "report_ids",
        "impressions"
    ]

    for key in required_keys:

        if key not in data:
            raise KeyError(
                f"Missing feature key: {key}"
            )

    images = F.normalize(
        data["image_features"].float(),
        dim=1
    )

    texts = F.normalize(
        data["text_features"].float(),
        dim=1
    )

    report_ids = [
        str(value)
        for value in data["report_ids"]
    ]

    impressions = [
        normalize_impression(value)
        for value in data["impressions"]
    ]

    if not (
        len(images)
        == len(texts)
        == len(report_ids)
        == len(impressions)
    ):
        raise ValueError(
            "Feature counts do not match."
        )

    if images.ndim != 2 or texts.ndim != 2:
        raise ValueError("Expected 2D feature tensors.")

    if images.shape[1] != 512 or texts.shape[1] != 512:
        raise ValueError("Expected 512-dimensional features.")

    if not torch.isfinite(images).all():
        raise ValueError("Invalid image feature values.")

    if not torch.isfinite(texts).all():
        raise ValueError("Invalid text feature values.")

    if any(not impression for impression in impressions):
        raise ValueError("Empty normalized impression found.")

    return {
        "images": images,
        "texts": texts,
        "report_ids": report_ids,
        "impressions": impressions
    }


# ============================================================
# LOAD TRAINED MODEL
# ============================================================

def load_model():

    if not CHECKPOINT_FILE.exists():
        raise FileNotFoundError(CHECKPOINT_FILE)

    checkpoint = torch.load(
        CHECKPOINT_FILE,
        map_location=DEVICE,
        weights_only=False
    )

    model = RetrievalModel().to(DEVICE)

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    model.eval()

    print(
        "Loaded checkpoint epoch:",
        checkpoint.get("epoch", "Unknown")
    )

    return model


# ============================================================
# PROJECT FEATURES
# ============================================================

def project_features(features, projection):

    batches = []

    with torch.inference_mode():

        for start in range(0, len(features), BATCH_SIZE):

            batch = features[
                start:start + BATCH_SIZE
            ].to(DEVICE)

            output = projection(batch)

            batches.append(output.cpu())

    return torch.cat(batches, dim=0)


# ============================================================
# BUILD FIXED REPORT CANDIDATES
# ============================================================

def build_candidates(calibration, test):

    """
    Build one common candidate library for calibration
    and test evaluation.

    Each report ID contributes one text embedding.
    """

    candidate_features = []
    candidate_ids = []
    candidate_impressions = []

    seen_ids = set()

    for dataset in [calibration, test]:

        for index, report_id in enumerate(
            dataset["report_ids"]
        ):

            if report_id in seen_ids:
                continue

            seen_ids.add(report_id)

            candidate_features.append(
                dataset["texts"][index]
            )

            candidate_ids.append(report_id)

            candidate_impressions.append(
                dataset["impressions"][index]
            )

    return {
        "features": torch.stack(candidate_features),
        "report_ids": candidate_ids,
        "impressions": candidate_impressions
    }


# ============================================================
# BUILD POSITIVE MASK
# ============================================================

def build_positive_mask(
    query_impressions,
    candidate_impressions
):

    """
    A candidate is positive when its normalized
    impression matches the query impression.
    """

    mask = torch.tensor(
        [
            [
                query == candidate
                for candidate in candidate_impressions
            ]
            for query in query_impressions
        ],
        dtype=torch.bool
    )

    if not mask.any(dim=1).all():
        raise ValueError(
            "At least one query has no matching candidate."
        )

    return mask


# ============================================================
# CALCULATE SIMILARITY
# ============================================================

def calculate_similarity(images, texts):

    return images @ texts.T


# ============================================================
# CALCULATE CONFORMAL SCORES
# ============================================================

def calculate_calibration_scores(
    similarity,
    positive_mask
):

    """
    Nonconformity score = 1 - cosine similarity.

    For multiple equivalent positive reports,
    use the best-matching positive.
    """

    positive_similarity = similarity.masked_fill(
        ~positive_mask,
        float("-inf")
    )

    best_positive_similarity = (
        positive_similarity.max(dim=1).values
    )

    scores = 1.0 - best_positive_similarity

    return scores


# ============================================================
# FINITE SAMPLE CONFORMAL QUANTILE
# ============================================================

def conformal_quantile(scores, alpha):

    n = len(scores)

    sorted_scores = torch.sort(scores).values

    rank = math.ceil(
        (n + 1) * (1 - alpha)
    )

    if rank > n:
        return float("inf")

    return sorted_scores[rank - 1].item()


# ============================================================
# EVALUATE PREDICTION SETS
# ============================================================

def evaluate_prediction_sets(
    similarity,
    positive_mask,
    threshold
):

    nonconformity = 1.0 - similarity

    prediction_sets = (
        nonconformity <= threshold
    )

    covered = (
        prediction_sets & positive_mask
    ).any(dim=1)

    set_sizes = prediction_sets.sum(dim=1)

    coverage = (
        covered.float().mean().item() * 100
    )

    average_size = (
        set_sizes.float().mean().item()
    )

    median_size = (
        set_sizes.float().median().item()
    )

    empty_percentage = (
        (set_sizes == 0).float().mean().item() * 100
    )

    return {
        "coverage_percentage": round(coverage, 4),

        "average_set_size": round(average_size, 4),

        "median_set_size": round(median_size, 4),

        "minimum_set_size": int(set_sizes.min().item()),

        "maximum_set_size": int(set_sizes.max().item()),

        "empty_set_percentage": round(
            empty_percentage,
            4
        )
    }


# ============================================================
# SAVE CSV
# ============================================================

def save_csv(rows):

    fieldnames = [
        "target_coverage",
        "alpha",
        "threshold",
        "empirical_coverage",
        "average_set_size",
        "median_set_size",
        "minimum_set_size",
        "maximum_set_size",
        "empty_set_percentage"
    ]

    with open(
        CSV_OUTPUT,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(rows)


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n==============================================")
    print("MULTI-POSITIVE CONFORMAL PREDICTION")
    print("==============================================")

    RESULT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\nLoading calibration features...")

    calibration = load_features(
        CALIBRATION_FILE
    )

    print("Calibration images:", len(calibration["images"]))

    print("\nLoading test features...")

    test = load_features(
        TEST_FILE
    )

    print("Test images:", len(test["images"]))

    print("\nLoading trained retrieval model...")

    model = load_model()

    print("\nBuilding common report candidate library...")

    candidates = build_candidates(
        calibration,
        test
    )

    print(
        "Unique report candidates:",
        len(candidates["report_ids"])
    )

    print("\nProjecting image and text features...")

    calibration_images = project_features(
        calibration["images"],
        model.image_projection
    )

    test_images = project_features(
        test["images"],
        model.image_projection
    )

    candidate_texts = project_features(
        candidates["features"],
        model.text_projection
    )

    print("\nCalculating similarities...")

    calibration_similarity = calculate_similarity(
        calibration_images,
        candidate_texts
    )

    test_similarity = calculate_similarity(
        test_images,
        candidate_texts
    )

    print("\nBuilding positive masks...")

    calibration_positive_mask = build_positive_mask(
        calibration["impressions"],
        candidates["impressions"]
    )

    test_positive_mask = build_positive_mask(
        test["impressions"],
        candidates["impressions"]
    )

    print("\nCalculating calibration scores...")

    calibration_scores = calculate_calibration_scores(
        calibration_similarity,
        calibration_positive_mask
    )

    results = []
    csv_rows = []

    for alpha in ALPHA_VALUES:

        target_coverage = (
            1.0 - alpha
        ) * 100

        threshold = conformal_quantile(
            calibration_scores,
            alpha
        )

        metrics = evaluate_prediction_sets(
            test_similarity,
            test_positive_mask,
            threshold
        )

        result = {
            "target_coverage": target_coverage,
            "alpha": alpha,
            "threshold": threshold,
            "metrics": metrics
        }

        results.append(result)

        csv_rows.append({
            "target_coverage": target_coverage,
            "alpha": alpha,
            "threshold": threshold,
            "empirical_coverage": metrics[
                "coverage_percentage"
            ],
            "average_set_size": metrics[
                "average_set_size"
            ],
            "median_set_size": metrics[
                "median_set_size"
            ],
            "minimum_set_size": metrics[
                "minimum_set_size"
            ],
            "maximum_set_size": metrics[
                "maximum_set_size"
            ],
            "empty_set_percentage": metrics[
                "empty_set_percentage"
            ]
        })

        print("\n----------------------------------------------")
        print("Target coverage:", target_coverage, "%")
        print("Threshold:", round(threshold, 6))
        print(
            "Empirical coverage:",
            metrics["coverage_percentage"],
            "%"
        )
        print(
            "Average prediction-set size:",
            metrics["average_set_size"]
        )
        print(
            "Empty prediction sets:",
            metrics["empty_set_percentage"],
            "%"
        )

    save_csv(csv_rows)

    final_results = {
        "experiment": "Multi-positive conformal retrieval",
        "calibration_images": len(calibration["images"]),
        "test_images": len(test["images"]),
        "candidate_reports": len(candidates["report_ids"]),
        "checkpoint": str(CHECKPOINT_FILE),
        "score": "1 - cosine similarity",
        "positive_definition": "same normalized impression",
        "candidate_strategy": (
            "One fixed report library containing unique "
            "calibration and test report IDs"
        ),
        "results": results
    }

    with open(
        JSON_OUTPUT,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            final_results,
            file,
            indent=4
        )

    print("\n==============================================")
    print("CONFORMAL PREDICTION COMPLETED")
    print("==============================================")

    print("\nCSV:", CSV_OUTPUT)
    print("JSON:", JSON_OUTPUT)


if __name__ == "__main__":
    main()
