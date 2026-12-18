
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
    RESULT_DIR / "conformal_aps_comparison.csv"
)

JSON_OUTPUT = (
    RESULT_DIR / "conformal_aps_comparison.json"
)

DEVICE = torch.device("cpu")

ALPHAS = [0.10, 0.05]
TEMPERATURE = 0.07
BATCH_SIZE = 256

torch.set_num_threads(4)
torch.manual_seed(42)


# ============================================================
# MODEL ARCHITECTURE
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
# NORMALIZATION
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

def load_features(path):

    if not path.exists():
        raise FileNotFoundError(path)

    data = torch.load(
        path,
        map_location="cpu",
        weights_only=False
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
        raise ValueError("Feature lengths do not match.")

    if images.ndim != 2 or texts.ndim != 2:
        raise ValueError("Expected 2D feature tensors.")

    if images.shape[1] != 512 or texts.shape[1] != 512:
        raise ValueError("Expected 512-dimensional features.")

    if not torch.isfinite(images).all():
        raise ValueError("Invalid image features.")

    if not torch.isfinite(texts).all():
        raise ValueError("Invalid text features.")

    if any(not impression for impression in impressions):
        raise ValueError("Empty impression found.")

    return {
        "images": images,
        "texts": texts,
        "report_ids": report_ids,
        "impressions": impressions
    }


# ============================================================
# LOAD MODEL
# ============================================================

def load_model():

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
        "Checkpoint epoch:",
        checkpoint.get("epoch", "Unknown")
    )

    return model


# ============================================================
# PROJECT FEATURES
# ============================================================

def project_features(features, projection):

    outputs = []

    with torch.inference_mode():

        for start in range(0, len(features), BATCH_SIZE):

            batch = features[
                start:start + BATCH_SIZE
            ].to(DEVICE)

            projected = projection(batch)

            outputs.append(projected.cpu())

    return torch.cat(outputs, dim=0)


# ============================================================
# BUILD COMMON REPORT LIBRARY
# ============================================================

def build_candidates(calibration, test):

    features = []
    report_ids = []
    impressions = []

    seen = set()

    for dataset in [calibration, test]:

        for index, report_id in enumerate(
            dataset["report_ids"]
        ):

            if report_id in seen:
                continue

            seen.add(report_id)

            features.append(
                dataset["texts"][index]
            )

            report_ids.append(report_id)

            impressions.append(
                dataset["impressions"][index]
            )

    return {
        "features": torch.stack(features),
        "report_ids": report_ids,
        "impressions": impressions
    }


# ============================================================
# BUILD POSITIVE MASK
# ============================================================

def build_positive_mask(
    query_impressions,
    candidate_impressions
):

    candidate_lookup = {}

    for index, impression in enumerate(
        candidate_impressions
    ):

        candidate_lookup.setdefault(
            impression,
            []
        ).append(index)

    mask = torch.zeros(
        len(query_impressions),
        len(candidate_impressions),
        dtype=torch.bool
    )

    for query_index, impression in enumerate(
        query_impressions
    ):

        for candidate_index in candidate_lookup.get(
            impression,
            []
        ):

            mask[
                query_index,
                candidate_index
            ] = True

    if not mask.any(dim=1).all():
        raise ValueError(
            "A query has no matching report candidate."
        )

    return mask


# ============================================================
# REPORT GROUPS
# ============================================================

def build_report_groups(report_ids):

    groups = {}

    for index, report_id in enumerate(report_ids):

        groups.setdefault(
            report_id,
            []
        ).append(index)

    return list(groups.values())


# ============================================================
# FINITE SAMPLE QUANTILE
# ============================================================

def conformal_quantile(scores, alpha):

    sorted_scores = torch.sort(scores).values

    n = len(sorted_scores)

    rank = math.ceil(
        (n + 1) * (1 - alpha)
    )

    if rank > n:
        return float("inf")

    return sorted_scores[rank - 1].item()


# ============================================================
# APS SCORES
# ============================================================

def calculate_aps_scores(similarity):

    """
    APS score for each candidate:
    cumulative softmax probability up to its rank.

    The score of the highest-ranked candidate is its
    own probability. Lower scores are more conforming.
    """

    probabilities = torch.softmax(
        similarity / TEMPERATURE,
        dim=1
    )

    sorted_probabilities, sorted_indices = (
        torch.sort(
            probabilities,
            dim=1,
            descending=True
        )
    )

    cumulative_probabilities = (
        torch.cumsum(
            sorted_probabilities,
            dim=1
        )
    )

    aps_scores = torch.zeros_like(
        probabilities
    )

    aps_scores.scatter_(
        1,
        sorted_indices,
        cumulative_probabilities
    )

    return aps_scores


# ============================================================
# CALIBRATION NONCONFORMITY
# ============================================================

def calibration_scores(
    candidate_scores,
    positive_mask
):

    """
    For equivalent positive reports, use the smallest
    nonconformity score among positives.
    """

    positive_scores = candidate_scores.masked_fill(
        ~positive_mask,
        float("inf")
    )

    return positive_scores.min(dim=1).values


# ============================================================
# GROUP-LEVEL CALIBRATION
# ============================================================

def group_calibration_scores(
    scores,
    report_ids
):

    groups = build_report_groups(report_ids)

    group_scores = []

    for indices in groups:

        # Worst image within the report group.
        group_scores.append(
            scores[indices].max()
        )

    return torch.stack(group_scores)


# ============================================================
# EVALUATION
# ============================================================

def evaluate_sets(
    candidate_scores,
    positive_mask,
    threshold,
    report_ids
):

    prediction_sets = (
        candidate_scores <= threshold
    )

    covered = (
        prediction_sets & positive_mask
    ).any(dim=1)

    set_sizes = prediction_sets.sum(dim=1)

    groups = build_report_groups(report_ids)

    group_covered = []

    for indices in groups:

        # All images from a report group must be covered.
        group_covered.append(
            covered[indices].all()
        )

    group_covered = torch.stack(
        group_covered
    )

    return {
        "image_coverage": round(
            covered.float().mean().item() * 100,
            4
        ),

        "group_coverage": round(
            group_covered.float().mean().item() * 100,
            4
        ),

        "average_set_size": round(
            set_sizes.float().mean().item(),
            4
        ),

        "median_set_size": round(
            set_sizes.float().median().item(),
            4
        ),

        "minimum_set_size": int(
            set_sizes.min().item()
        ),

        "maximum_set_size": int(
            set_sizes.max().item()
        ),

        "empty_set_percentage": round(
            (set_sizes == 0).float().mean().item() * 100,
            4
        )
    }


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n==============================================")
    print("CONFORMAL APS COMPARISON")
    print("==============================================")

    RESULT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\nLoading features...")

    calibration = load_features(
        CALIBRATION_FILE
    )

    test = load_features(
        TEST_FILE
    )

    print(
        "Calibration images:",
        len(calibration["images"])
    )

    print(
        "Test images:",
        len(test["images"])
    )

    print("\nLoading Multi-positive model...")

    model = load_model()

    print("\nBuilding fixed candidate library...")

    candidates = build_candidates(
        calibration,
        test
    )

    print(
        "Candidate reports:",
        len(candidates["report_ids"])
    )

    print("\nProjecting features...")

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

    calibration_similarity = (
        calibration_images @ candidate_texts.T
    )

    test_similarity = (
        test_images @ candidate_texts.T
    )

    calibration_positive_mask = build_positive_mask(
        calibration["impressions"],
        candidates["impressions"]
    )

    test_positive_mask = build_positive_mask(
        test["impressions"],
        candidates["impressions"]
    )

    print("\nCalculating conformal scores...")

    # Similarity-based nonconformity
    similarity_cal_scores = (
        1.0 - calibration_similarity
    )

    similarity_test_scores = (
        1.0 - test_similarity
    )

    # APS nonconformity
    aps_cal_scores = calculate_aps_scores(
        calibration_similarity
    )

    aps_test_scores = calculate_aps_scores(
        test_similarity
    )

    methods = {
        "Similarity": (
            similarity_cal_scores,
            similarity_test_scores
        ),

        "APS": (
            aps_cal_scores,
            aps_test_scores
        )
    }

    results = []
    csv_rows = []

    for method_name, (
        calibration_candidate_scores,
        test_candidate_scores
    ) in methods.items():

        print("\nMethod:", method_name)

        image_scores = calibration_scores(
            calibration_candidate_scores,
            calibration_positive_mask
        )

        report_group_scores = group_calibration_scores(
            image_scores,
            calibration["report_ids"]
        )

        for calibration_level, scores in [
            ("image", image_scores),
            ("report_group", report_group_scores)
        ]:

            for alpha in ALPHAS:

                threshold = conformal_quantile(
                    scores,
                    alpha
                )

                metrics = evaluate_sets(
                    test_candidate_scores,
                    test_positive_mask,
                    threshold,
                    test["report_ids"]
                )

                target = (1.0 - alpha) * 100

                row = {
                    "method": method_name,
                    "calibration_level": calibration_level,
                    "target_coverage": target,
                    "alpha": alpha,
                    "threshold": round(threshold, 6),
                    "image_coverage": metrics[
                        "image_coverage"
                    ],
                    "group_coverage": metrics[
                        "group_coverage"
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
                }

                csv_rows.append(row)
                results.append(row)

                print(
                    f"  {calibration_level} | "
                    f"Target {target:.0f}% | "
                    f"Image coverage "
                    f"{metrics['image_coverage']:.2f}% | "
                    f"Group coverage "
                    f"{metrics['group_coverage']:.2f}% | "
                    f"Average size "
                    f"{metrics['average_set_size']:.2f}"
                )

    # --------------------------------------------------------
    # SAVE CSV
    # --------------------------------------------------------

    fieldnames = [
        "method",
        "calibration_level",
        "target_coverage",
        "alpha",
        "threshold",
        "image_coverage",
        "group_coverage",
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
        writer.writerows(csv_rows)

    # --------------------------------------------------------
    # SAVE JSON
    # --------------------------------------------------------

    final_results = {
        "experiment": "Conformal APS comparison",
        "model": "Multi-positive",
        "temperature": TEMPERATURE,
        "calibration_images": len(
            calibration["images"]
        ),
        "test_images": len(
            test["images"]
        ),
        "calibration_report_groups": len(
            set(calibration["report_ids"])
        ),
        "test_report_groups": len(
            set(test["report_ids"])
        ),
        "candidate_reports": len(
            candidates["report_ids"]
        ),
        "candidate_strategy": (
            "One fixed library of unique calibration and "
            "test reports"
        ),
        "relevance_definition": (
            "Same normalized impression"
        ),
        "group_calibration_rule": (
            "Maximum nonconformity score among images "
            "sharing the same report ID"
        ),
        "group_coverage_rule": (
            "All images within a report group must be covered"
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
    print("APS COMPARISON COMPLETED")
    print("==============================================")

    print("\nCSV:", CSV_OUTPUT)
    print("JSON:", JSON_OUTPUT)


if __name__ == "__main__":
    main()
