
import json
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
    CHECKPOINT_DIR / "best_retrieval_contrastive.pth"
)

RESULT_FILE = (
    RESULT_DIR / "final_test_retrieval_evaluation.json"
)

DEVICE = "cpu"

INPUT_DIM = 512
HIDDEN_DIM = 256

torch.set_num_threads(4)


# ============================================================
# MODEL ARCHITECTURE
# Must match the training architecture exactly.
# ============================================================

class ProjectionHead(nn.Module):

    def __init__(self):

        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(INPUT_DIM, HIDDEN_DIM),
            nn.GELU(),
            nn.Linear(HIDDEN_DIM, INPUT_DIM)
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

        return (
            self.image_projection(images),
            self.text_projection(texts)
        )


# ============================================================
# LOAD TEST DATA
# ============================================================

def load_test_data():

    print("\nLoading untouched test features...")

    if not TEST_FILE.exists():
        raise FileNotFoundError(TEST_FILE)

    data = torch.load(
        TEST_FILE,
        map_location=DEVICE,
        weights_only=False
    )

    images = data["image_features"].float()
    texts = data["text_features"].float()

    report_ids = [
        str(value) for value in data["report_ids"]
    ]

    impressions = [
        str(value).strip().lower()
        for value in data["impressions"]
    ]

    if not (
        len(images)
        == len(texts)
        == len(report_ids)
        == len(impressions)
    ):
        raise ValueError("Test feature lengths do not match.")

    if images.shape[1] != INPUT_DIM:
        raise ValueError("Unexpected image feature dimension.")

    if texts.shape[1] != INPUT_DIM:
        raise ValueError("Unexpected text feature dimension.")

    if not torch.isfinite(images).all():
        raise ValueError("Invalid image features.")

    if not torch.isfinite(texts).all():
        raise ValueError("Invalid text features.")

    images = F.normalize(images, dim=1)
    texts = F.normalize(texts, dim=1)

    print("Test images:", len(images))
    print("Unique report IDs:", len(set(report_ids)))

    return images, texts, report_ids, impressions


# ============================================================
# UNIQUE REPORT CANDIDATES
# ============================================================

def create_unique_candidates(texts, report_ids):

    mapping = {}

    for index, report_id in enumerate(report_ids):

        if report_id not in mapping:
            mapping[report_id] = index

    candidate_ids = list(mapping.keys())

    indices = torch.tensor(
        [mapping[report_id] for report_id in candidate_ids],
        dtype=torch.long
    )

    candidate_texts = texts[indices]

    return candidate_texts, candidate_ids


# ============================================================
# POSITIVE MATCH MATRIX
# ============================================================

def build_positive_matrix(query_ids, candidate_ids):

    return torch.tensor(
        [
            [
                query_id == candidate_id
                for candidate_id in candidate_ids
            ]
            for query_id in query_ids
        ],
        dtype=torch.bool
    )


# ============================================================
# RETRIEVAL METRICS
# ============================================================

def calculate_metrics(similarity, positive_matrix):

    rankings = torch.argsort(
        similarity,
        dim=1,
        descending=True,
        stable=True
    )

    ranks = []

    for index in range(len(rankings)):

        ranked_positives = positive_matrix[index][
            rankings[index]
        ]

        positions = torch.where(ranked_positives)[0]

        if len(positions) == 0:
            raise ValueError(
                "A test image has no matching report candidate."
            )

        ranks.append(int(positions[0].item()) + 1)

    total = len(ranks)

    results = {}

    for k in [1, 5, 10]:

        results[f"Recall@{k}"] = round(
            100.0 * sum(rank <= k for rank in ranks) / total,
            4
        )

    results["MRR"] = round(
        sum(1.0 / rank for rank in ranks) / total,
        6
    )

    results["Median_Rank"] = float(
        torch.tensor(ranks).median().item()
    )

    results["Mean_Rank"] = round(
        sum(ranks) / total,
        4
    )

    results["Total_Queries"] = total
    results["Total_Candidates"] = int(similarity.shape[1])

    return results


# ============================================================
# MAIN EVALUATION
# ============================================================

def main():

    print("\n============================================")
    print(" UNTOUCHED TEST SET EVALUATION")
    print("============================================")

    if not CHECKPOINT_FILE.exists():
        raise FileNotFoundError(CHECKPOINT_FILE)

    images, texts, report_ids, impressions = load_test_data()

    candidate_texts, candidate_ids = create_unique_candidates(
        texts,
        report_ids
    )

    positive_matrix = build_positive_matrix(
        report_ids,
        candidate_ids
    )

    # --------------------------------------------------------
    # Original BioMedCLIP baseline
    # --------------------------------------------------------

    print("\nEvaluating original BioMedCLIP...")

    with torch.inference_mode():

        baseline_similarity = images @ candidate_texts.T

        baseline_results = calculate_metrics(
            baseline_similarity,
            positive_matrix
        )

    # --------------------------------------------------------
    # Load best trained checkpoint
    # --------------------------------------------------------

    print("\nLoading best trained checkpoint...")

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

    # --------------------------------------------------------
    # Evaluate trained model
    # --------------------------------------------------------

    print("\nEvaluating trained projection model...")

    with torch.inference_mode():

        projected_images = model.image_projection(images)

        projected_texts = model.text_projection(
            candidate_texts
        )

        trained_similarity = (
            projected_images @ projected_texts.T
        )

        trained_results = calculate_metrics(
            trained_similarity,
            positive_matrix
        )

    # --------------------------------------------------------
    # Results
    # --------------------------------------------------------

    print("\n============================================")
    print(" ORIGINAL BIOMEDCLIP TEST RESULTS")
    print("============================================")

    print(json.dumps(baseline_results, indent=4))

    print("\n============================================")
    print(" TRAINED MODEL TEST RESULTS")
    print("============================================")

    print(json.dumps(trained_results, indent=4))

    # --------------------------------------------------------
    # Improvement calculation
    # --------------------------------------------------------

    comparison = {}

    for metric in [
        "Recall@1",
        "Recall@5",
        "Recall@10"
    ]:

        comparison[metric] = round(
            trained_results[metric] - baseline_results[metric],
            4
        )

    comparison["MRR_difference"] = round(
        trained_results["MRR"] - baseline_results["MRR"],
        6
    )

    output = {

        "evaluation": "Untouched held-out test retrieval",

        "candidate_pool": (
            "Unique reports from the test split"
        ),

        "matching_rule": (
            "Exact report ID matching"
        ),

        "checkpoint": str(CHECKPOINT_FILE),

        "checkpoint_epoch": checkpoint.get("epoch"),

        "total_test_images": len(images),

        "total_test_report_candidates": len(candidate_ids),

        "baseline_results": baseline_results,

        "trained_model_results": trained_results,

        "improvement_over_baseline": comparison,

        "interpretation": (
            "These metrics measure image-to-report retrieval "
            "within the held-out test candidate pool. "
            "They are not clinical diagnostic accuracy."
        )
    }

    RESULT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        RESULT_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(output, file, indent=4)

    print("\n============================================")
    print(" TEST EVALUATION COMPLETED")
    print("============================================")

    print("\nImprovement over baseline:")
    print(json.dumps(comparison, indent=4))

    print("\nSaved results:")
    print(RESULT_FILE)


if __name__ == "__main__":
    main()
