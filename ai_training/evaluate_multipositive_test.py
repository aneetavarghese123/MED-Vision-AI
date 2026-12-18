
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
    CHECKPOINT_DIR / "best_retrieval_multipositive.pth"
)

RESULT_FILE = (
    RESULT_DIR / "final_multipositive_test_evaluation.json"
)

DEVICE = torch.device("cpu")

torch.set_num_threads(4)


# ============================================================
# MODEL
# ============================================================

class ProjectionHead(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(512, 256),
            nn.GELU(),
            nn.Linear(256, 512)
        )

        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

        self.residual_scale = nn.Parameter(
            torch.tensor(0.1)
        )

    def forward(self, x):

        output = (
            x + self.residual_scale * self.network(x)
        )

        return F.normalize(output, dim=1)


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

    if text is None:
        return ""

    text = str(text).lower().strip()

    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()


# ============================================================
# LOAD TEST FEATURES
# ============================================================

def load_test_features():

    if not TEST_FILE.exists():

        raise FileNotFoundError(
            f"Test feature file not found: {TEST_FILE}"
        )

    data = torch.load(
        TEST_FILE,
        map_location="cpu",
        weights_only=False
    )

    required = [
        "image_features",
        "text_features",
        "report_ids",
        "impressions"
    ]

    for key in required:

        if key not in data:

            raise KeyError(
                f"Missing {key} in test feature file."
            )

    images = torch.as_tensor(
        data["image_features"],
        dtype=torch.float32
    )

    texts = torch.as_tensor(
        data["text_features"],
        dtype=torch.float32
    )

    report_ids = [
        str(x) for x in data["report_ids"]
    ]

    impressions = [
        str(x) for x in data["impressions"]
    ]

    if not (
        len(images)
        == len(texts)
        == len(report_ids)
        == len(impressions)
    ):

        raise ValueError(
            "Test feature lengths do not match."
        )

    if images.shape[1] != 512 or texts.shape[1] != 512:

        raise ValueError(
            "Expected 512-dimensional features."
        )

    if not torch.isfinite(images).all():
        raise ValueError("Non-finite image features found.")

    if not torch.isfinite(texts).all():
        raise ValueError("Non-finite text features found.")

    images = F.normalize(images, dim=1)
    texts = F.normalize(texts, dim=1)

    normalized_impressions = []

    for i, impression in enumerate(impressions):

        normalized = normalize_impression(impression)

        if not normalized:
            normalized = f"__missing_impression_{i}__"

        normalized_impressions.append(normalized)

    return {
        "image_features": images,
        "text_features": texts,
        "report_ids": report_ids,
        "impressions": impressions,
        "normalized_impressions": normalized_impressions
    }


# ============================================================
# BUILD UNIQUE TEST REPORT CANDIDATES
# ============================================================

def build_report_candidates(data):

    report_to_index = {}

    candidate_texts = []
    candidate_report_ids = []
    candidate_impressions = []

    for i, report_id in enumerate(data["report_ids"]):

        if report_id not in report_to_index:

            report_to_index[report_id] = len(
                candidate_texts
            )

            candidate_texts.append(
                data["text_features"][i]
            )

            candidate_report_ids.append(
                report_id
            )

            candidate_impressions.append(
                data["normalized_impressions"][i]
            )

    return (
        torch.stack(candidate_texts),
        candidate_report_ids,
        candidate_impressions
    )


# ============================================================
# CALCULATE RETRIEVAL METRICS
# ============================================================

def calculate_metrics(
    similarities,
    query_report_ids,
    query_impressions,
    candidate_report_ids,
    candidate_impressions
):

    ranks_exact = []
    ranks_semantic = []

    for i in range(similarities.shape[0]):

        ranking = torch.argsort(
            similarities[i],
            descending=True
        ).tolist()

        exact_rank = None
        semantic_rank = None

        for rank, candidate_index in enumerate(
            ranking,
            start=1
        ):

            if (
                exact_rank is None
                and candidate_report_ids[candidate_index]
                == query_report_ids[i]
            ):

                exact_rank = rank

            if (
                semantic_rank is None
                and candidate_impressions[candidate_index]
                == query_impressions[i]
            ):

                semantic_rank = rank

            if (
                exact_rank is not None
                and semantic_rank is not None
            ):

                break

        if exact_rank is not None:
            ranks_exact.append(exact_rank)

        if semantic_rank is not None:
            ranks_semantic.append(semantic_rank)

    def summarize(ranks):

        total = len(query_report_ids)

        if not ranks:

            return {
                "Recall@1": 0.0,
                "Recall@5": 0.0,
                "Recall@10": 0.0,
                "MRR": 0.0,
                "Median_Rank": None,
                "Mean_Rank": None,
                "Matched_Queries": 0,
                "Total_Queries": total
            }

        rank_tensor = torch.tensor(
            ranks,
            dtype=torch.float32
        )

        return {
            "Recall@1": round(
                sum(r <= 1 for r in ranks) / total * 100,
                4
            ),

            "Recall@5": round(
                sum(r <= 5 for r in ranks) / total * 100,
                4
            ),

            "Recall@10": round(
                sum(r <= 10 for r in ranks) / total * 100,
                4
            ),

            "MRR": round(
                sum(1.0 / r for r in ranks) / total,
                6
            ),

            "Median_Rank": round(
                float(rank_tensor.median()),
                4
            ),

            "Mean_Rank": round(
                float(rank_tensor.mean()),
                4
            ),

            "Matched_Queries": len(ranks),
            "Total_Queries": total
        }

    return {
        "exact_report_id": summarize(ranks_exact),

        "same_normalized_impression": summarize(
            ranks_semantic
        )
    }


# ============================================================
# EVALUATE ORIGINAL BIOMEDCLIP
# ============================================================

@torch.no_grad()
def evaluate_original(data, candidate_texts,
                     candidate_report_ids,
                     candidate_impressions):

    print("\nEvaluating original BioMedCLIP...")

    similarities = (
        data["image_features"] @ candidate_texts.T
    )

    return calculate_metrics(
        similarities,
        data["report_ids"],
        data["normalized_impressions"],
        candidate_report_ids,
        candidate_impressions
    )


# ============================================================
# EVALUATE TRAINED MULTI-POSITIVE MODEL
# ============================================================

@torch.no_grad()
def evaluate_trained_model(
    data,
    candidate_texts,
    candidate_report_ids,
    candidate_impressions
):

    print("\nLoading multi-positive checkpoint...")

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
        checkpoint["model_state_dict"]
    )

    model.eval()

    print(
        "Checkpoint epoch:",
        checkpoint.get("epoch", "Unknown")
    )

    image_features = model.image_projection(
        data["image_features"]
    )

    text_features = model.text_projection(
        candidate_texts
    )

    similarities = (
        image_features @ text_features.T
    )

    return calculate_metrics(
        similarities,
        data["report_ids"],
        data["normalized_impressions"],
        candidate_report_ids,
        candidate_impressions
    )


# ============================================================
# MAIN
# ============================================================

def main():

    RESULT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\n============================================")
    print(" MULTI-POSITIVE UNTOUCHED TEST EVALUATION")
    print("============================================")

    print("\nLoading untouched test features...")

    data = load_test_features()

    (
        candidate_texts,
        candidate_report_ids,
        candidate_impressions
    ) = build_report_candidates(data)

    print(
        "Test images:",
        len(data["image_features"])
    )

    print(
        "Unique report IDs:",
        len(candidate_report_ids)
    )

    print(
        "Unique normalized impressions:",
        len(set(candidate_impressions))
    )

    # --------------------------------------------------------
    # ORIGINAL MODEL
    # --------------------------------------------------------

    original_results = evaluate_original(
        data,
        candidate_texts,
        candidate_report_ids,
        candidate_impressions
    )

    # --------------------------------------------------------
    # TRAINED MODEL
    # --------------------------------------------------------

    trained_results = evaluate_trained_model(
        data,
        candidate_texts,
        candidate_report_ids,
        candidate_impressions
    )

    # --------------------------------------------------------
    # IMPROVEMENTS
    # --------------------------------------------------------

    improvement = {}

    for metric_group in [
        "exact_report_id",
        "same_normalized_impression"
    ]:

        improvement[metric_group] = {}

        for metric in [
            "Recall@1",
            "Recall@5",
            "Recall@10",
            "MRR"
        ]:

            original_value = original_results[
                metric_group
            ][metric]

            trained_value = trained_results[
                metric_group
            ][metric]

            improvement[metric_group][metric] = round(
                trained_value - original_value,
                6
            )

    # --------------------------------------------------------
    # RESULTS
    # --------------------------------------------------------

    results = {
        "evaluation": (
            "Untouched test set with unique test report candidates"
        ),

        "total_test_images": len(data["image_features"]),

        "total_unique_report_candidates": len(
            candidate_report_ids
        ),

        "original_biomedclip": original_results,

        "trained_multipositive_model": trained_results,

        "improvement": improvement,

        "checkpoint": str(CHECKPOINT_FILE),

        "notes": [
            (
                "Test data was not used for training or "
                "checkpoint selection."
            ),
            (
                "Exact report ID retrieval and same-impression "
                "retrieval are reported separately."
            ),
            (
                "Same-impression retrieval is a semantic "
                "proxy, not diagnostic accuracy."
            ),
            (
                "Candidate reports are unique reports from "
                "the untouched test split."
            )
        ]
    }

    with open(
        RESULT_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            results,
            file,
            indent=4
        )

    # --------------------------------------------------------
    # PRINT FINAL RESULTS
    # --------------------------------------------------------

    print("\n============================================")
    print(" ORIGINAL BIOMEDCLIP TEST RESULTS")
    print("============================================")

    print(
        json.dumps(
            original_results,
            indent=4
        )
    )

    print("\n============================================")
    print(" MULTI-POSITIVE MODEL TEST RESULTS")
    print("============================================")

    print(
        json.dumps(
            trained_results,
            indent=4
        )
    )

    print("\n============================================")
    print(" IMPROVEMENT OVER ORIGINAL MODEL")
    print("============================================")

    print(
        json.dumps(
            improvement,
            indent=4
        )
    )

    print("\n============================================")
    print(" TEST EVALUATION COMPLETED")
    print("============================================")

    print("\nSaved results:")
    print(RESULT_FILE)


if __name__ == "__main__":

    main()
