
import json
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

TEST_FILE = FEATURE_DIR / "test_biomedclip_features.pt"

CHECKPOINT_FILE = (
    CHECKPOINT_DIR / "best_retrieval_reportid_symmetric.pth"
)

OUTPUT_FILE = (
    RESULT_DIR / "final_reportid_symmetric_test_evaluation.json"
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

TOP_K_VALUES = [1, 5, 10]

torch.set_num_threads(4)


# ============================================================
# MODEL ARCHITECTURE
# Must match the training model exactly.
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

    def forward(self, images, texts):

        image_features = self.image_projection(images)
        text_features = self.text_projection(texts)

        return image_features, text_features


# ============================================================
# TEXT NORMALIZATION
# ============================================================

def normalize_impression(text):

    text = str(text).lower()

    text = re.sub(
        r"[^a-z0-9]+",
        " ",
        text
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    ).strip()

    return text


# ============================================================
# LOAD TEST FEATURES
# ============================================================

def load_test_features():

    print("\nLoading untouched test features...")

    if not TEST_FILE.exists():
        raise FileNotFoundError(
            f"Test feature file not found: {TEST_FILE}"
        )

    data = torch.load(
        TEST_FILE,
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
                f"Missing required feature key: {key}"
            )

    image_features = data["image_features"].float()
    text_features = data["text_features"].float()

    report_ids = [
        str(value)
        for value in data["report_ids"]
    ]

    impressions = [
        str(value)
        for value in data["impressions"]
    ]

    if not (
        len(image_features)
        == len(text_features)
        == len(report_ids)
        == len(impressions)
    ):
        raise ValueError(
            "Feature counts, report IDs and impressions do not match."
        )

    if image_features.ndim != 2 or image_features.shape[1] != 512:
        raise ValueError(
            f"Unexpected image feature shape: {image_features.shape}"
        )

    if text_features.ndim != 2 or text_features.shape[1] != 512:
        raise ValueError(
            f"Unexpected text feature shape: {text_features.shape}"
        )

    image_features = F.normalize(
        image_features,
        dim=1
    )

    text_features = F.normalize(
        text_features,
        dim=1
    )

    normalized_impressions = [
        normalize_impression(value)
        for value in impressions
    ]

    print("\nTest dataset information")
    print("--------------------------------------------")
    print("Test images:", len(image_features))
    print("Unique report IDs:", len(set(report_ids)))
    print(
        "Unique normalized impressions:",
        len(set(normalized_impressions))
    )

    return {
        "image_features": image_features,
        "text_features": text_features,
        "report_ids": report_ids,
        "impressions": impressions,
        "normalized_impressions": normalized_impressions
    }


# ============================================================
# BUILD UNIQUE REPORT CANDIDATES
# First text embedding for each report ID is retained.
# ============================================================

def build_report_candidates(data):

    report_ids = data["report_ids"]
    impressions = data["impressions"]
    normalized_impressions = data["normalized_impressions"]
    text_features = data["text_features"]

    report_to_index = {}

    candidate_text_features = []
    candidate_report_ids = []
    candidate_impressions = []
    candidate_normalized_impressions = []

    for index, report_id in enumerate(report_ids):

        if report_id not in report_to_index:

            report_to_index[report_id] = len(
                candidate_report_ids
            )

            candidate_text_features.append(
                text_features[index]
            )

            candidate_report_ids.append(report_id)

            candidate_impressions.append(
                impressions[index]
            )

            candidate_normalized_impressions.append(
                normalized_impressions[index]
            )

    candidate_text_features = torch.stack(
        candidate_text_features
    )

    print("\nUnique report candidate information")
    print("--------------------------------------------")
    print(
        "Report candidates:",
        len(candidate_report_ids)
    )

    return {
        "text_features": candidate_text_features,
        "report_ids": candidate_report_ids,
        "impressions": candidate_impressions,
        "normalized_impressions": candidate_normalized_impressions
    }


# ============================================================
# RETRIEVAL METRICS
# ============================================================

def calculate_metrics(
    similarity,
    query_report_ids,
    candidate_report_ids,
    query_impressions,
    candidate_impressions
):

    similarity = similarity.float()

    rankings = torch.argsort(
        similarity,
        dim=1,
        descending=True
    )

    exact_ranks = []
    impression_ranks = []

    for query_index in range(len(query_report_ids)):

        ranked_indices = rankings[query_index]

        ranked_report_ids = [
            candidate_report_ids[index]
            for index in ranked_indices.tolist()
        ]

        ranked_impressions = [
            candidate_impressions[index]
            for index in ranked_indices.tolist()
        ]

        query_report_id = query_report_ids[query_index]
        query_impression = query_impressions[query_index]

        # Exact report ID relevance
        exact_positions = [
            index + 1
            for index, candidate_id in enumerate(
                ranked_report_ids
            )
            if candidate_id == query_report_id
        ]

        # Same normalized impression relevance
        impression_positions = [
            index + 1
            for index, candidate_impression in enumerate(
                ranked_impressions
            )
            if candidate_impression == query_impression
        ]

        if exact_positions:
            exact_ranks.append(min(exact_positions))

        if impression_positions:
            impression_ranks.append(
                min(impression_positions)
            )

    def summarize_ranks(ranks):

        if not ranks:
            return {
                "Recall@1": 0.0,
                "Recall@5": 0.0,
                "Recall@10": 0.0,
                "MRR": 0.0,
                "Median_Rank": None,
                "Mean_Rank": None,
                "Matched_Queries": 0,
                "Total_Queries": len(query_report_ids)
            }

        ranks_tensor = torch.tensor(
            ranks,
            dtype=torch.float32
        )

        result = {}

        for k in TOP_K_VALUES:

            result[f"Recall@{k}"] = round(
                (
                    ranks_tensor <= k
                ).float().mean().item() * 100,
                4
            )

        result["MRR"] = round(
            (1.0 / ranks_tensor).mean().item(),
            6
        )

        result["Median_Rank"] = round(
            ranks_tensor.median().item(),
            4
        )

        result["Mean_Rank"] = round(
            ranks_tensor.mean().item(),
            4
        )

        result["Matched_Queries"] = len(ranks)
        result["Total_Queries"] = len(query_report_ids)

        return result

    return {
        "exact_report_id": summarize_ranks(exact_ranks),
        "same_normalized_impression": summarize_ranks(
            impression_ranks
        )
    }


# ============================================================
# EVALUATE BOTH RETRIEVAL DIRECTIONS
# ============================================================

def evaluate_retrieval(
    image_features,
    report_features,
    image_report_ids,
    report_candidate_ids,
    image_impressions,
    report_candidate_impressions
):

    # --------------------------------------------------------
    # IMAGE TO REPORT
    # --------------------------------------------------------

    image_to_report_similarity = (
        image_features @ report_features.T
    )

    image_to_report = calculate_metrics(
        similarity=image_to_report_similarity,
        query_report_ids=image_report_ids,
        candidate_report_ids=report_candidate_ids,
        query_impressions=image_impressions,
        candidate_impressions=report_candidate_impressions
    )

    # --------------------------------------------------------
    # REPORT TO IMAGE
    # --------------------------------------------------------

    report_to_image_similarity = (
        report_features @ image_features.T
    )

    report_to_image = calculate_metrics(
        similarity=report_to_image_similarity,
        query_report_ids=report_candidate_ids,
        candidate_report_ids=image_report_ids,
        query_impressions=report_candidate_impressions,
        candidate_impressions=image_impressions
    )

    return {
        "image_to_report": image_to_report,
        "report_to_image": report_to_image
    }


# ============================================================
# PRINT RESULTS
# ============================================================

def print_results(title, results):

    print("\n")
    print("=" * 60)
    print(title)
    print("=" * 60)

    for direction, direction_results in results.items():

        print("\n", direction.upper())
        print("-" * 50)

        for relevance, metrics in direction_results.items():

            print("\n", relevance)

            print(
                "Recall@1:",
                metrics["Recall@1"],
                "%"
            )

            print(
                "Recall@5:",
                metrics["Recall@5"],
                "%"
            )

            print(
                "Recall@10:",
                metrics["Recall@10"],
                "%"
            )

            print(
                "MRR:",
                metrics["MRR"]
            )

            print(
                "Median rank:",
                metrics["Median_Rank"]
            )

            print(
                "Mean rank:",
                metrics["Mean_Rank"]
            )


# ============================================================
# LOAD TRAINED CHECKPOINT
# ============================================================

def load_trained_model():

    print("\nLoading symmetric checkpoint...")

    if not CHECKPOINT_FILE.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT_FILE}"
        )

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

    epoch = checkpoint.get("epoch", "Unknown")

    print("Checkpoint loaded successfully.")
    print("Checkpoint epoch:", epoch)

    return model, epoch


# ============================================================
# MAIN TEST EVALUATION
# ============================================================

def main():

    print("\n============================================")
    print(" REPORT-ID SYMMETRIC TEST EVALUATION")
    print("============================================")

    print("Device:", DEVICE)

    # --------------------------------------------------------
    # LOAD TEST DATA
    # --------------------------------------------------------

    data = load_test_features()

    image_features = data["image_features"]
    text_features = data["text_features"]

    report_ids = data["report_ids"]
    normalized_impressions = data[
        "normalized_impressions"
    ]

    # --------------------------------------------------------
    # BUILD UNIQUE REPORT CANDIDATES
    # --------------------------------------------------------

    candidates = build_report_candidates(data)

    report_candidate_features = candidates[
        "text_features"
    ]

    report_candidate_ids = candidates[
        "report_ids"
    ]

    report_candidate_impressions = candidates[
        "normalized_impressions"
    ]

    # --------------------------------------------------------
    # ORIGINAL BIOMEDCLIP BASELINE
    # --------------------------------------------------------

    print("\nEvaluating original BioMedCLIP baseline...")

    baseline_results = evaluate_retrieval(
        image_features=image_features,
        report_features=report_candidate_features,
        image_report_ids=report_ids,
        report_candidate_ids=report_candidate_ids,
        image_impressions=normalized_impressions,
        report_candidate_impressions=report_candidate_impressions
    )

    print_results(
        "ORIGINAL BIOMEDCLIP TEST RESULTS",
        baseline_results
    )

    # --------------------------------------------------------
    # LOAD TRAINED SYMMETRIC MODEL
    # --------------------------------------------------------

    model, checkpoint_epoch = load_trained_model()

    # --------------------------------------------------------
    # PROJECT TEST FEATURES
    # --------------------------------------------------------

    print("\nProjecting test features...")

    with torch.no_grad():

        image_features_device = image_features.to(DEVICE)

        report_features_device = (
            report_candidate_features.to(DEVICE)
        )

        projected_images = model.image_projection(
            image_features_device
        )

        projected_reports = model.text_projection(
            report_features_device
        )

        projected_images = projected_images.cpu()
        projected_reports = projected_reports.cpu()

    # --------------------------------------------------------
    # TRAINED MODEL EVALUATION
    # --------------------------------------------------------

    print("\nEvaluating report-ID symmetric model...")

    trained_results = evaluate_retrieval(
        image_features=projected_images,
        report_features=projected_reports,
        image_report_ids=report_ids,
        report_candidate_ids=report_candidate_ids,
        image_impressions=normalized_impressions,
        report_candidate_impressions=report_candidate_impressions
    )

    print_results(
        "REPORT-ID SYMMETRIC TEST RESULTS",
        trained_results
    )

    # --------------------------------------------------------
    # COMPARISON
    # --------------------------------------------------------

    print("\n")
    print("=" * 60)
    print("BASELINE VS SYMMETRIC MODEL")
    print("=" * 60)

    comparison = {}

    for direction in [
        "image_to_report",
        "report_to_image"
    ]:

        comparison[direction] = {}

        for relevance in [
            "exact_report_id",
            "same_normalized_impression"
        ]:

            baseline_r10 = baseline_results[
                direction
            ][relevance]["Recall@10"]

            trained_r10 = trained_results[
                direction
            ][relevance]["Recall@10"]

            improvement = trained_r10 - baseline_r10

            comparison[direction][relevance] = {
                "baseline_recall_at_10": baseline_r10,
                "symmetric_recall_at_10": trained_r10,
                "improvement_percentage_points": round(
                    improvement,
                    4
                )
            }

            print(
                f"\n{direction.upper()} - {relevance}"
            )

            print(
                "Baseline R@10:",
                baseline_r10,
                "%"
            )

            print(
                "Symmetric R@10:",
                trained_r10,
                "%"
            )

            print(
                "Improvement:",
                round(improvement, 4),
                "percentage points"
            )

    # --------------------------------------------------------
    # SAVE RESULTS
    # --------------------------------------------------------

    RESULT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    final_results = {
        "experiment": "report_id_symmetric_contrastive",
        "checkpoint": str(CHECKPOINT_FILE),
        "checkpoint_epoch": checkpoint_epoch,
        "device": str(DEVICE),

        "test_information": {
            "test_images": len(image_features),
            "unique_report_candidates": len(
                report_candidate_ids
            ),
            "unique_normalized_impressions": len(
                set(normalized_impressions)
            ),
            "candidate_strategy": (
                "First text embedding per unique report ID"
            )
        },

        "original_biomedclip": baseline_results,

        "report_id_symmetric": trained_results,

        "comparison_recall_at_10": comparison
    }

    with open(
        OUTPUT_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            final_results,
            file,
            indent=4
        )

    print("\n============================================")
    print(" TEST EVALUATION COMPLETED")
    print("============================================")

    print("\nCheckpoint epoch:", checkpoint_epoch)

    print("\nResults saved to:")
    print(OUTPUT_FILE)


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()
