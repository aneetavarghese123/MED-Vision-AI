
import os
import re
import json
import torch
import pandas as pd
from pathlib import Path


# ============================================================
# PROJECT PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

FEATURE_DIR = BASE_DIR / "ai_training" / "features"
RESULT_DIR = BASE_DIR / "ai_training" / "results"

VALIDATION_FILE = FEATURE_DIR / "validation_biomedclip_features.pt"

RESULT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = "cpu"

RECALL_K_VALUES = [1, 5, 10]


# ============================================================
# CPU SETTINGS
# ============================================================

torch.set_num_threads(4)


# ============================================================
# TEXT NORMALIZATION
# ============================================================

def normalize_impression(text):

    if text is None:
        return ""

    text = str(text).lower().strip()

    # Normalize whitespace without removing meaningful punctuation.
    text = re.sub(r"\s+", " ", text)

    return text


# ============================================================
# LOAD VALIDATION FEATURES
# ============================================================

def load_validation_features():

    print("\nLoading validation features...")

    if not VALIDATION_FILE.exists():
        raise FileNotFoundError(
            f"Validation feature file not found:\n{VALIDATION_FILE}"
        )

    data = torch.load(
        VALIDATION_FILE,
        map_location=DEVICE,
        weights_only=False
    )

    image_features = data["image_features"].float()
    text_features = data["text_features"].float()

    report_ids = [str(x) for x in data["report_ids"]]

    image_filenames = [
        str(x) for x in data["image_filenames"]
    ]

    impressions = [
        normalize_impression(x)
        for x in data["impressions"]
    ]

    total = len(report_ids)

    if not (
        len(image_features)
        == len(text_features)
        == len(image_filenames)
        == len(impressions)
        == total
    ):
        raise ValueError(
            "Feature and metadata lengths do not match."
        )

    if total == 0:
        raise ValueError("No validation records found.")

    if any(not x for x in report_ids):
        raise ValueError("Empty report IDs found.")

    if any(not x for x in impressions):
        raise ValueError("Empty impressions found.")

    if not torch.isfinite(image_features).all():
        raise ValueError("Image features contain invalid values.")

    if not torch.isfinite(text_features).all():
        raise ValueError("Text features contain invalid values.")

    # Normalize features again to ensure cosine similarity.
    image_features = torch.nn.functional.normalize(
        image_features,
        p=2,
        dim=1
    )

    text_features = torch.nn.functional.normalize(
        text_features,
        p=2,
        dim=1
    )

    print("Validation features loaded successfully.")

    print("Total image-report pairs:", total)

    print(
        "Unique reports:",
        len(set(report_ids))
    )

    print(
        "Unique impressions:",
        len(set(impressions))
    )

    print(
        "Image feature shape:",
        tuple(image_features.shape)
    )

    print(
        "Text feature shape:",
        tuple(text_features.shape)
    )

    return (
        image_features,
        text_features,
        report_ids,
        image_filenames,
        impressions
    )


# ============================================================
# CREATE UNIQUE REPORT CANDIDATES
# ============================================================

def create_unique_reports(
    text_features,
    report_ids,
    impressions
):

    print("\nPreparing unique report candidates...")

    report_mapping = {}

    for index, report_id in enumerate(report_ids):

        if report_id not in report_mapping:

            report_mapping[report_id] = {
                "index": index,
                "impression": impressions[index]
            }

    unique_ids = list(report_mapping.keys())

    selected_indices = [
        report_mapping[report_id]["index"]
        for report_id in unique_ids
    ]

    unique_text_features = text_features[selected_indices]

    unique_impressions = [
        report_mapping[report_id]["impression"]
        for report_id in unique_ids
    ]

    print("Unique report candidates:", len(unique_ids))

    return (
        unique_text_features,
        unique_ids,
        unique_impressions
    )


# ============================================================
# CREATE MULTIPLE-POSITIVE MATCHING MATRIX
# ============================================================

def create_positive_matrix(
    query_report_ids,
    query_impressions,
    candidate_report_ids,
    candidate_impressions
):

    positive_matrix = torch.zeros(
        (
            len(query_report_ids),
            len(candidate_report_ids)
        ),
        dtype=torch.bool
    )

    for i in range(len(query_report_ids)):

        for j in range(len(candidate_report_ids)):

            same_report = (
                query_report_ids[i]
                == candidate_report_ids[j]
            )

            same_impression = (
                query_impressions[i]
                == candidate_impressions[j]
            )

            # Either matching report ID or identical
            # normalized impression is a valid positive.
            if same_report or same_impression:

                positive_matrix[i, j] = True

    return positive_matrix


# ============================================================
# CALCULATE RETRIEVAL METRICS
# ============================================================

def calculate_retrieval_metrics(
    similarity_matrix,
    positive_matrix,
    direction,
    query_ids
):

    print("\nEvaluating:", direction)

    rankings = torch.argsort(
        similarity_matrix,
        dim=1,
        descending=True,
        stable=True
    )

    query_ranks = []

    detailed_results = []

    for query_index in range(len(query_ids)):

        ordered_candidates = rankings[query_index]

        ordered_positives = positive_matrix[
            query_index
        ][ordered_candidates]

        positive_positions = torch.where(
            ordered_positives
        )[0]

        if len(positive_positions) == 0:

            raise ValueError(
                f"No positive match found for query: "
                f"{query_ids[query_index]}"
            )

        # Rank of the first valid positive match.
        best_rank = int(positive_positions[0].item()) + 1

        positive_count = int(
            positive_matrix[query_index].sum().item()
        )

        query_ranks.append(best_rank)

        top1_match = best_rank == 1

        detailed_results.append({
            "direction": direction,
            "query_id": query_ids[query_index],
            "best_positive_rank": best_rank,
            "number_of_positive_candidates": positive_count,
            "top1_match": top1_match
        })

    total_queries = len(query_ranks)

    metrics = {}

    for k in RECALL_K_VALUES:

        recall = sum(
            rank <= k for rank in query_ranks
        ) / total_queries

        metrics[f"Recall@{k}"] = round(
            recall * 100,
            4
        )

    reciprocal_ranks = [
        1.0 / rank for rank in query_ranks
    ]

    metrics["MRR"] = round(
        sum(reciprocal_ranks) / total_queries,
        6
    )

    metrics["Median_Rank"] = float(
        torch.tensor(query_ranks, dtype=torch.float32)
        .median()
        .item()
    )

    metrics["Mean_Rank"] = round(
        sum(query_ranks) / total_queries,
        4
    )

    metrics["Total_Queries"] = total_queries

    metrics["Total_Candidates"] = int(
        similarity_matrix.shape[1]
    )

    print("\n", direction)

    for key, value in metrics.items():

        print(f"{key}: {value}")

    return metrics, detailed_results


# ============================================================
# MAIN EVALUATION
# ============================================================

def main():

    print("\n============================================")
    print(" BIOMEDCLIP RETRIEVAL EVALUATION")
    print("============================================")

    print("Device:", DEVICE)

    (
        image_features,
        text_features,
        report_ids,
        image_filenames,
        impressions
    ) = load_validation_features()

    # --------------------------------------------------------
    # Prepare unique report candidates.
    # --------------------------------------------------------

    (
        unique_text_features,
        unique_report_ids,
        unique_impressions
    ) = create_unique_reports(
        text_features,
        report_ids,
        impressions
    )

    # --------------------------------------------------------
    # IMAGE TO REPORT RETRIEVAL
    # --------------------------------------------------------

    print("\n============================================")
    print(" IMAGE TO REPORT RETRIEVAL")
    print("============================================")

    image_to_report_similarity = (
        image_features @ unique_text_features.T
    )

    image_to_report_positive = create_positive_matrix(
        report_ids,
        impressions,
        unique_report_ids,
        unique_impressions
    )

    image_to_report_metrics, image_to_report_details = (
        calculate_retrieval_metrics(
            image_to_report_similarity,
            image_to_report_positive,
            "Image-to-Report",
            image_filenames
        )
    )

    # --------------------------------------------------------
    # REPORT TO IMAGE RETRIEVAL
    # --------------------------------------------------------

    print("\n============================================")
    print(" REPORT TO IMAGE RETRIEVAL")
    print("============================================")

    report_to_image_similarity = (
        unique_text_features @ image_features.T
    )

    report_to_image_positive = create_positive_matrix(
        unique_report_ids,
        unique_impressions,
        report_ids,
        impressions
    )

    report_to_image_metrics, report_to_image_details = (
        calculate_retrieval_metrics(
            report_to_image_similarity,
            report_to_image_positive,
            "Report-to-Image",
            unique_report_ids
        )
    )

    # --------------------------------------------------------
    # SAVE RESULTS
    # --------------------------------------------------------

    all_metrics = {
        "model": (
            "microsoft/BiomedCLIP-PubMedBERT_256-"
            "vit_base_patch16_224"
        ),

        "evaluation_split": "validation",

        "matching_strategy": (
            "Same report ID OR identical normalized impression"
        ),

        "image_to_report": image_to_report_metrics,

        "report_to_image": report_to_image_metrics
    }

    metrics_path = RESULT_DIR / (
        "biomedclip_validation_retrieval_metrics.json"
    )

    with open(
        metrics_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            all_metrics,
            file,
            indent=4
        )

    # Save individual query ranks.
    all_details = (
        image_to_report_details
        + report_to_image_details
    )

    details_df = pd.DataFrame(all_details)

    details_path = RESULT_DIR / (
        "biomedclip_validation_retrieval_details.csv"
    )

    details_df.to_csv(
        details_path,
        index=False
    )

    # --------------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------------

    print("\n============================================")
    print(" FINAL EVALUATION SUMMARY")
    print("============================================")

    print("\nIMAGE TO REPORT:")

    for key, value in image_to_report_metrics.items():

        print(f"{key}: {value}")

    print("\nREPORT TO IMAGE:")

    for key, value in report_to_image_metrics.items():

        print(f"{key}: {value}")

    print("\n============================================")
    print(" RESULTS SAVED")
    print("============================================")

    print("\nMetrics JSON:")
    print(metrics_path)

    print("\nDetailed CSV:")
    print(details_path)

    print("\nBioMedCLIP retrieval evaluation completed.")


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()
