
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

MULTIPOSITIVE_CHECKPOINT = (
    CHECKPOINT_DIR / "best_retrieval_multipositive.pth"
)

SYMMETRIC_CHECKPOINT = (
    CHECKPOINT_DIR / "best_retrieval_reportid_symmetric.pth"
)

OUTPUT_FILE = (
    RESULT_DIR / "unified_retrieval_model_comparison_test.json"
)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

torch.set_num_threads(4)

TOP_K_VALUES = [1, 5, 10]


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

    def forward(self, images, texts):

        image_features = self.image_projection(images)
        text_features = self.text_projection(texts)

        return image_features, text_features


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
        raise FileNotFoundError(TEST_FILE)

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
                f"Missing feature key: {key}"
            )

    images = data["image_features"].float()
    texts = data["text_features"].float()

    report_ids = [
        str(value)
        for value in data["report_ids"]
    ]

    impressions = [
        str(value)
        for value in data["impressions"]
    ]

    if not (
        len(images)
        == len(texts)
        == len(report_ids)
        == len(impressions)
    ):
        raise ValueError(
            "Test feature counts do not match."
        )

    if images.ndim != 2 or images.shape[1] != 512:
        raise ValueError(
            f"Invalid image feature shape: {images.shape}"
        )

    if texts.ndim != 2 or texts.shape[1] != 512:
        raise ValueError(
            f"Invalid text feature shape: {texts.shape}"
        )

    images = F.normalize(images, dim=1)
    texts = F.normalize(texts, dim=1)

    normalized_impressions = [
        normalize_impression(value)
        for value in impressions
    ]

    print("Test images:", len(images))
    print("Unique report IDs:", len(set(report_ids)))
    print(
        "Unique normalized impressions:",
        len(set(normalized_impressions))
    )

    return {
        "images": images,
        "texts": texts,
        "report_ids": report_ids,
        "impressions": normalized_impressions
    }


# ============================================================
# BUILD UNIQUE REPORT CANDIDATES
# ============================================================

def build_report_candidates(data):

    report_to_index = {}

    candidate_features = []
    candidate_ids = []
    candidate_impressions = []

    for index, report_id in enumerate(data["report_ids"]):

        if report_id not in report_to_index:

            report_to_index[report_id] = len(
                candidate_ids
            )

            candidate_features.append(
                data["texts"][index]
            )

            candidate_ids.append(report_id)

            candidate_impressions.append(
                data["impressions"][index]
            )

    candidate_features = torch.stack(
        candidate_features
    )

    print("\nUnique report candidates:", len(candidate_ids))

    return {
        "features": candidate_features,
        "report_ids": candidate_ids,
        "impressions": candidate_impressions
    }


# ============================================================
# CALCULATE RETRIEVAL METRICS
# ============================================================

def calculate_metrics(
    similarity,
    query_ids,
    candidate_ids,
    query_impressions,
    candidate_impressions
):

    rankings = torch.argsort(
        similarity,
        dim=1,
        descending=True
    )

    exact_ranks = []
    impression_ranks = []

    for query_index in range(len(query_ids)):

        ranked_indices = rankings[
            query_index
        ].tolist()

        ranked_ids = [
            candidate_ids[index]
            for index in ranked_indices
        ]

        ranked_impressions = [
            candidate_impressions[index]
            for index in ranked_indices
        ]

        query_id = query_ids[query_index]
        query_impression = query_impressions[query_index]

        exact_positions = [
            rank + 1
            for rank, candidate_id in enumerate(ranked_ids)
            if candidate_id == query_id
        ]

        impression_positions = [
            rank + 1
            for rank, candidate_impression in enumerate(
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

    def summarize(ranks):

        if not ranks:
            return {
                "Recall@1": 0.0,
                "Recall@5": 0.0,
                "Recall@10": 0.0,
                "MRR": 0.0,
                "Median_Rank": None,
                "Mean_Rank": None
            }

        rank_tensor = torch.tensor(
            ranks,
            dtype=torch.float32
        )

        results = {}

        for k in TOP_K_VALUES:

            results[f"Recall@{k}"] = round(
                (rank_tensor <= k).float().mean().item() * 100,
                4
            )

        results["MRR"] = round(
            (1.0 / rank_tensor).mean().item(),
            6
        )

        results["Median_Rank"] = round(
            rank_tensor.median().item(),
            4
        )

        results["Mean_Rank"] = round(
            rank_tensor.mean().item(),
            4
        )

        return results

    return {
        "exact_report_id": summarize(exact_ranks),
        "same_normalized_impression": summarize(
            impression_ranks
        )
    }


# ============================================================
# EVALUATE BOTH RETRIEVAL DIRECTIONS
# ============================================================

def evaluate_model(
    image_features,
    report_features,
    image_ids,
    report_ids,
    image_impressions,
    report_impressions
):

    # IMAGE TO REPORT

    image_to_report_similarity = (
        image_features @ report_features.T
    )

    image_to_report = calculate_metrics(
        similarity=image_to_report_similarity,
        query_ids=image_ids,
        candidate_ids=report_ids,
        query_impressions=image_impressions,
        candidate_impressions=report_impressions
    )

    # REPORT TO IMAGE

    report_to_image_similarity = (
        report_features @ image_features.T
    )

    report_to_image = calculate_metrics(
        similarity=report_to_image_similarity,
        query_ids=report_ids,
        candidate_ids=image_ids,
        query_impressions=report_impressions,
        candidate_impressions=image_impressions
    )

    return {
        "image_to_report": image_to_report,
        "report_to_image": report_to_image
    }


# ============================================================
# LOAD CHECKPOINT
# ============================================================

def load_checkpoint_model(checkpoint_path):

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=False
    )

    if "model_state_dict" not in checkpoint:
        raise KeyError(
            f"model_state_dict not found in {checkpoint_path.name}"
        )

    model = RetrievalModel().to(DEVICE)

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    model.eval()

    epoch = checkpoint.get("epoch", "Unknown")

    return model, epoch


# ============================================================
# PROJECT FEATURES
# ============================================================

def project_features(
    model,
    image_features,
    report_features
):

    with torch.no_grad():

        images = image_features.to(DEVICE)
        reports = report_features.to(DEVICE)

        projected_images = model.image_projection(
            images
        )

        projected_reports = model.text_projection(
            reports
        )

    return (
        projected_images.cpu(),
        projected_reports.cpu()
    )


# ============================================================
# PRINT MODEL RESULTS
# ============================================================

def print_model_results(model_name, results):

    print("\n" + "=" * 65)
    print(model_name.upper())
    print("=" * 65)

    for direction, direction_results in results.items():

        print("\n" + direction.upper())

        for relevance, metrics in direction_results.items():

            print("\n", relevance)

            print(
                "R@1:",
                metrics["Recall@1"],
                "%"
            )

            print(
                "R@5:",
                metrics["Recall@5"],
                "%"
            )

            print(
                "R@10:",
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
# BUILD COMPARISON TABLE
# ============================================================

def build_comparison(all_results):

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

            comparison[direction][relevance] = {}

            for model_name, results in all_results.items():

                metrics = results[direction][relevance]

                comparison[direction][relevance][
                    model_name
                ] = {
                    "Recall@1": metrics["Recall@1"],
                    "Recall@5": metrics["Recall@5"],
                    "Recall@10": metrics["Recall@10"],
                    "MRR": metrics["MRR"],
                    "Median_Rank": metrics["Median_Rank"],
                    "Mean_Rank": metrics["Mean_Rank"]
                }

    return comparison


# ============================================================
# PRINT FINAL RECALL@10 COMPARISON
# ============================================================

def print_comparison(comparison):

    print("\n")
    print("=" * 75)
    print("UNIFIED TEST COMPARISON - RECALL@10")
    print("=" * 75)

    for direction, direction_results in comparison.items():

        print("\n" + direction.upper())

        for relevance, model_results in direction_results.items():

            print("\n" + relevance)

            for model_name, metrics in model_results.items():

                print(
                    f"{model_name:25s}: "
                    f"{metrics['Recall@10']:.4f}%"
                )


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n============================================")
    print(" UNIFIED RETRIEVAL MODEL TEST COMPARISON")
    print("============================================")

    print("Device:", DEVICE)

    # --------------------------------------------------------
    # LOAD TEST DATA
    # --------------------------------------------------------

    data = load_test_features()

    image_features = data["images"]

    image_ids = data["report_ids"]

    image_impressions = data["impressions"]

    # --------------------------------------------------------
    # BUILD COMMON REPORT CANDIDATES
    # --------------------------------------------------------

    candidates = build_report_candidates(data)

    report_features = candidates["features"]

    report_ids = candidates["report_ids"]

    report_impressions = candidates["impressions"]

    # --------------------------------------------------------
    # ORIGINAL BIOMEDCLIP
    # --------------------------------------------------------

    print("\nEvaluating original BioMedCLIP...")

    baseline_results = evaluate_model(
        image_features=image_features,
        report_features=report_features,
        image_ids=image_ids,
        report_ids=report_ids,
        image_impressions=image_impressions,
        report_impressions=report_impressions
    )

    print_model_results(
        "Original BioMedCLIP",
        baseline_results
    )

    all_results = {
        "Original BioMedCLIP": baseline_results
    }

    checkpoint_information = {}

    # --------------------------------------------------------
    # MULTI-POSITIVE MODEL
    # --------------------------------------------------------

    print("\nLoading multi-positive model...")

    multipositive_model, multipositive_epoch = (
        load_checkpoint_model(
            MULTIPOSITIVE_CHECKPOINT
        )
    )

    print(
        "Multi-positive checkpoint epoch:",
        multipositive_epoch
    )

    multipositive_images, multipositive_reports = (
        project_features(
            multipositive_model,
            image_features,
            report_features
        )
    )

    multipositive_results = evaluate_model(
        image_features=multipositive_images,
        report_features=multipositive_reports,
        image_ids=image_ids,
        report_ids=report_ids,
        image_impressions=image_impressions,
        report_impressions=report_impressions
    )

    print_model_results(
        "Multi-positive model",
        multipositive_results
    )

    all_results["Multi-positive"] = multipositive_results

    checkpoint_information["Multi-positive"] = {
        "checkpoint": str(MULTIPOSITIVE_CHECKPOINT),
        "epoch": multipositive_epoch
    }

    del multipositive_model

    # --------------------------------------------------------
    # REPORT-ID SYMMETRIC MODEL
    # --------------------------------------------------------

    print("\nLoading report-ID symmetric model...")

    symmetric_model, symmetric_epoch = (
        load_checkpoint_model(
            SYMMETRIC_CHECKPOINT
        )
    )

    print(
        "Symmetric checkpoint epoch:",
        symmetric_epoch
    )

    symmetric_images, symmetric_reports = project_features(
        symmetric_model,
        image_features,
        report_features
    )

    symmetric_results = evaluate_model(
        image_features=symmetric_images,
        report_features=symmetric_reports,
        image_ids=image_ids,
        report_ids=report_ids,
        image_impressions=image_impressions,
        report_impressions=report_impressions
    )

    print_model_results(
        "Report-ID symmetric model",
        symmetric_results
    )

    all_results["Report-ID symmetric"] = symmetric_results

    checkpoint_information["Report-ID symmetric"] = {
        "checkpoint": str(SYMMETRIC_CHECKPOINT),
        "epoch": symmetric_epoch
    }

    # --------------------------------------------------------
    # UNIFIED COMPARISON
    # --------------------------------------------------------

    comparison = build_comparison(all_results)

    print_comparison(comparison)

    # --------------------------------------------------------
    # SAVE RESULTS
    # --------------------------------------------------------

    RESULT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    final_results = {
        "experiment": "unified_retrieval_model_test_comparison",

        "evaluation_split": "untouched_test",

        "device": str(DEVICE),

        "test_information": {
            "test_images": len(image_features),
            "unique_report_candidates": len(report_ids),
            "unique_normalized_impressions": len(
                set(image_impressions)
            ),
            "candidate_strategy": (
                "First text embedding per unique report ID"
            )
        },

        "checkpoint_information": checkpoint_information,

        "individual_results": all_results,

        "unified_comparison": comparison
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
    print(" UNIFIED COMPARISON COMPLETED")
    print("============================================")

    print("\nSaved results:")
    print(OUTPUT_FILE)


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()
