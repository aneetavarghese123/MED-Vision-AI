
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

FEATURE_DIR = BASE_DIR / "ai_training" / "features"
RESULT_DIR = BASE_DIR / "ai_training" / "results"

TRAIN_FILE = FEATURE_DIR / "train_biomedclip_features.pt"
VALIDATION_FILE = FEATURE_DIR / "validation_biomedclip_features.pt"

IMAGE_ALPHA = 1.0
TEXT_ALPHA = 0.5

DEVICE = "cpu"


# ============================================================
# LOAD FEATURES
# ============================================================

def load_features(path, expected_split):

    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    data = torch.load(
        path,
        map_location="cpu",
        weights_only=False
    )

    if data.get("split") != expected_split:
        raise ValueError(
            f"Expected split '{expected_split}', "
            f"found '{data.get('split')}'"
        )

    required = [
        "image_features",
        "text_features",
        "report_ids",
        "image_filenames"
    ]

    for key in required:
        if key not in data:
            raise ValueError(f"Missing key: {key}")

    data["image_features"] = data["image_features"].float()
    data["text_features"] = data["text_features"].float()

    data["report_ids"] = [
        str(value) for value in data["report_ids"]
    ]

    if not torch.isfinite(data["image_features"]).all():
        raise ValueError("Invalid image features.")

    if not torch.isfinite(data["text_features"]).all():
        raise ValueError("Invalid text features.")

    print(f"\nLoaded {expected_split}")
    print("Image features:", tuple(data["image_features"].shape))
    print("Text features:", tuple(data["text_features"].shape))
    print("Pairs:", len(data["report_ids"]))
    print("Unique reports:", len(set(data["report_ids"])))

    return data


# ============================================================
# UNIQUE REPORT EMBEDDINGS
# ============================================================

def get_unique_reports(data):

    report_features = {}
    report_order = []

    for report_id, feature in zip(
        data["report_ids"],
        data["text_features"]
    ):

        if report_id not in report_features:
            report_features[report_id] = feature
            report_order.append(report_id)

    features = torch.stack([
        report_features[report_id]
        for report_id in report_order
    ])

    report_to_index = {
        report_id: index
        for index, report_id in enumerate(report_order)
    }

    return report_order, features, report_to_index


# ============================================================
# RETRIEVAL METRICS
# ============================================================

def calculate_rank_metrics(ranks):

    ranks = np.asarray(ranks, dtype=np.int64)

    return {
        "query_count": int(len(ranks)),
        "R@1_percent": float(np.mean(ranks <= 1) * 100),
        "R@5_percent": float(np.mean(ranks <= 5) * 100),
        "R@10_percent": float(np.mean(ranks <= 10) * 100),
        "MRR": float(np.mean(1.0 / ranks)),
        "median_rank": float(np.median(ranks)),
        "mean_rank": float(np.mean(ranks))
    }


# ============================================================
# EVALUATE ONE METHOD
# ============================================================

def evaluate_method(
    method_name,
    image_features,
    text_features,
    report_ids,
    image_filenames,
    report_to_index
):

    print("\nEvaluating:", method_name)

    similarities = image_features @ text_features.T

    if not torch.isfinite(similarities).all():
        raise ValueError(
            f"Non-finite similarities in {method_name}"
        )

    correct_indices = torch.tensor([
        report_to_index[report_id]
        for report_id in report_ids
    ], dtype=torch.long)

    rows = torch.arange(len(report_ids))

    correct_similarities = similarities[
        rows,
        correct_indices
    ]

    # --------------------------------------------------------
    # CORRECT REPORT RANK
    # --------------------------------------------------------

    correct_scores = similarities[
        rows,
        correct_indices
    ]

    # Exclude the correct candidate to find the hardest negative.
    negative_similarities = similarities.clone()

    negative_similarities[
        rows,
        correct_indices
    ] = float("-inf")

    hardest_negative_scores = negative_similarities.max(
        dim=1
    ).values

    # Strict rank: number of candidates with similarity
    # greater than or equal to the correct candidate.
    ranks = (
        similarities >= correct_scores.unsqueeze(1)
    ).sum(dim=1)

    ranks = ranks.numpy()

    # --------------------------------------------------------
    # TOP CANDIDATE INFORMATION
    # --------------------------------------------------------

    top_values, top_indices = torch.topk(
        similarities,
        k=2,
        dim=1
    )

    top1_scores = top_values[:, 0]
    top2_scores = top_values[:, 1]

    top1_indices = top_indices[:, 0]

    correct_is_top1 = (
        top1_indices == correct_indices
    )

    # Positive versus hardest negative margin.
    positive_negative_margin = (
        correct_similarities -
        hardest_negative_scores
    )

    # --------------------------------------------------------
    # SUMMARY METRICS
    # --------------------------------------------------------

    rank_metrics = calculate_rank_metrics(ranks)

    summary = {
        "method": method_name,
        **rank_metrics,

        "correct_similarity_mean": float(
            correct_similarities.mean().item()
        ),

        "correct_similarity_median": float(
            correct_similarities.median().item()
        ),

        "correct_similarity_std": float(
            correct_similarities.std().item()
        ),

        "hardest_negative_mean": float(
            hardest_negative_scores.mean().item()
        ),

        "positive_negative_margin_mean": float(
            positive_negative_margin.mean().item()
        ),

        "positive_negative_margin_median": float(
            positive_negative_margin.median().item()
        ),

        "positive_margin_above_zero_percent": float(
            (positive_negative_margin > 0).float().mean().item() * 100
        ),

        "correct_report_top1_percent": float(
            correct_is_top1.float().mean().item() * 100
        ),

        "top1_similarity_mean": float(
            top1_scores.mean().item()
        ),

        "top2_similarity_mean": float(
            top2_scores.mean().item()
        ),

        "top1_top2_gap_mean": float(
            (top1_scores - top2_scores).mean().item()
        )
    }

    # --------------------------------------------------------
    # PER-IMAGE RESULTS
    # --------------------------------------------------------

    image_rows = []

    for index in range(len(report_ids)):

        image_rows.append({
            "method": method_name,
            "image_filename": image_filenames[index],
            "report_id": report_ids[index],
            "correct_report_rank": int(ranks[index]),
            "correct_similarity": float(
                correct_similarities[index].item()
            ),
            "hardest_negative_similarity": float(
                hardest_negative_scores[index].item()
            ),
            "positive_negative_margin": float(
                positive_negative_margin[index].item()
            ),
            "correct_report_is_top1": bool(
                correct_is_top1[index].item()
            ),
            "top1_similarity": float(
                top1_scores[index].item()
            ),
            "top2_similarity": float(
                top2_scores[index].item()
            )
        })

    return summary, image_rows


# ============================================================
# REPORT-LEVEL METRICS
# ============================================================

def calculate_report_level_metrics(image_rows):

    grouped = {}

    for row in image_rows:

        report_id = row["report_id"]

        if report_id not in grouped:
            grouped[report_id] = []

        grouped[report_id].append(
            row["correct_report_rank"]
        )

    best_ranks = [
        min(ranks)
        for ranks in grouped.values()
    ]

    worst_ranks = [
        max(ranks)
        for ranks in grouped.values()
    ]

    return {
        "unique_report_count": len(grouped),
        "best_image_rank_metrics": calculate_rank_metrics(
            best_ranks
        ),
        "worst_image_rank_metrics": calculate_rank_metrics(
            worst_ranks
        )
    }


# ============================================================
# MAIN EXPERIMENT
# ============================================================

def main():

    print("\n==============================================")
    print("FINAL RETRIEVAL METHOD COMPARISON")
    print("==============================================")

    print("Device:", DEVICE)
    print("Image centering alpha:", IMAGE_ALPHA)
    print("Text centering alpha:", TEXT_ALPHA)

    RESULT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------------
    # 1. LOAD FEATURES
    # --------------------------------------------------------

    train = load_features(
        TRAIN_FILE,
        "train"
    )

    validation = load_features(
        VALIDATION_FILE,
        "validation"
    )

    train_reports = set(train["report_ids"])
    validation_reports = set(validation["report_ids"])

    overlap = train_reports & validation_reports

    print("\nTrain/validation report overlap:", len(overlap))

    if overlap:
        raise ValueError(
            "Train/validation report overlap detected."
        )

    # --------------------------------------------------------
    # 2. TRAINING-ONLY CENTERING MEANS
    # --------------------------------------------------------

    print("\nCalculating training-only means...")

    _, train_unique_text, _ = get_unique_reports(train)

    image_mean = train["image_features"].mean(dim=0)
    text_mean = train_unique_text.mean(dim=0)

    print(
        "Training image mean norm:",
        round(image_mean.norm().item(), 6)
    )

    print(
        "Training text mean norm:",
        round(text_mean.norm().item(), 6)
    )

    # --------------------------------------------------------
    # 3. UNIQUE VALIDATION REPORT CANDIDATES
    # --------------------------------------------------------

    (
        unique_report_ids,
        unique_report_features,
        report_to_index
    ) = get_unique_reports(validation)

    print("\nValidation candidate reports:", len(unique_report_ids))
    print("Validation image queries:", len(validation["report_ids"]))

    # --------------------------------------------------------
    # 4. METHOD 1: ORIGINAL COSINE
    # --------------------------------------------------------

    print("\nPreparing original cosine features...")

    original_images = F.normalize(
        validation["image_features"],
        dim=1
    )

    original_texts = F.normalize(
        unique_report_features,
        dim=1
    )

    original_summary, original_rows = evaluate_method(
        "original_cosine",
        original_images,
        original_texts,
        validation["report_ids"],
        validation["image_filenames"],
        report_to_index
    )

    # --------------------------------------------------------
    # 5. METHOD 2: INDEPENDENT CENTERING
    # --------------------------------------------------------

    print("\nPreparing independently centered features...")

    centered_images = F.normalize(
        validation["image_features"] -
        IMAGE_ALPHA * image_mean,
        dim=1
    )

    centered_texts = F.normalize(
        unique_report_features -
        TEXT_ALPHA * text_mean,
        dim=1
    )

    centered_summary, centered_rows = evaluate_method(
        "independent_centering_cosine",
        centered_images,
        centered_texts,
        validation["report_ids"],
        validation["image_filenames"],
        report_to_index
    )

    # --------------------------------------------------------
    # 6. REPORT-LEVEL METRICS
    # --------------------------------------------------------

    original_report_metrics = calculate_report_level_metrics(
        original_rows
    )

    centered_report_metrics = calculate_report_level_metrics(
        centered_rows
    )

    # --------------------------------------------------------
    # 7. PRINT COMPARISON
    # --------------------------------------------------------

    print("\n==============================================")
    print("FINAL COMPARISON")
    print("==============================================")

    comparison_df = pd.DataFrame([
        original_summary,
        centered_summary
    ])

    columns = [
        "method",
        "R@1_percent",
        "R@5_percent",
        "R@10_percent",
        "MRR",
        "median_rank",
        "mean_rank",
        "correct_similarity_mean",
        "hardest_negative_mean",
        "positive_negative_margin_mean",
        "positive_margin_above_zero_percent"
    ]

    print(
        comparison_df[columns].to_string(index=False)
    )

    print("\nREPORT-LEVEL RESULTS")
    print("----------------------------------------------")

    print("\nOriginal cosine:")
    print(
        json.dumps(
            original_report_metrics,
            indent=4
        )
    )

    print("\nIndependent centering:")
    print(
        json.dumps(
            centered_report_metrics,
            indent=4
        )
    )

    # --------------------------------------------------------
    # 8. SAVE RESULTS
    # --------------------------------------------------------

    summary_csv = (
        RESULT_DIR / "final_retrieval_method_comparison.csv"
    )

    per_image_csv = (
        RESULT_DIR / "final_retrieval_method_per_image.csv"
    )

    summary_json = (
        RESULT_DIR / "final_retrieval_method_comparison.json"
    )

    comparison_df.to_csv(
        summary_csv,
        index=False
    )

    pd.DataFrame(
        original_rows + centered_rows
    ).to_csv(
        per_image_csv,
        index=False
    )

    output = {
        "experiment": "Original versus independent centering",
        "model": validation.get("model_name", "Unknown"),
        "split": "validation",
        "candidate_count": len(unique_report_ids),
        "image_query_count": len(validation["report_ids"]),
        "image_centering_alpha": IMAGE_ALPHA,
        "text_centering_alpha": TEXT_ALPHA,
        "csls_k": 0,
        "train_validation_report_overlap": len(overlap),
        "methods": {
            "original_cosine": {
                "image_level": original_summary,
                "report_level": original_report_metrics
            },
            "independent_centering_cosine": {
                "image_level": centered_summary,
                "report_level": centered_report_metrics
            }
        },
        "limitations": [
            "Validation-only comparison.",
            "Candidate reports are unique validation report IDs.",
            "Strict report-level matching is used.",
            "No disease diagnosis performance is measured.",
            "Patient-level separation remains unverified."
        ]
    }

    with open(
        summary_json,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            output,
            file,
            indent=4,
            allow_nan=False
        )

    print("\n==============================================")
    print("COMPARISON COMPLETED")
    print("==============================================")

    print("\nSaved:")
    print(summary_csv)
    print(per_image_csv)
    print(summary_json)

    print("\nDONE")


if __name__ == "__main__":
    main()
