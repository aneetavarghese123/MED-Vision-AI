
import json
import math
from pathlib import Path
from collections import defaultdict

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

TARGET_ALPHAS = [0.10, 0.05]

TEMPERATURES = [
    0.01,
    0.02,
    0.03,
    0.05,
    0.07,
    0.10,
    0.15,
    0.20
]

N_FOLDS = 5
RANDOM_SEED = 42

DEVICE = torch.device("cpu")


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
            f"Expected {expected_split}, "
            f"found {data.get('split')}"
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
        raise ValueError("Non-finite image features.")

    if not torch.isfinite(data["text_features"]).all():
        raise ValueError("Non-finite text features.")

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
# FINITE-SAMPLE CONFORMAL QUANTILE
# ============================================================

def conformal_quantile(scores, alpha):

    scores = np.asarray(scores, dtype=np.float64)

    n = len(scores)

    if n == 0:
        raise ValueError("No calibration scores.")

    k = math.ceil((n + 1) * (1.0 - alpha))

    sorted_scores = np.sort(scores)

    if k > n:
        return float("inf"), k

    return float(sorted_scores[k - 1]), k


# ============================================================
# REPORT-LEVEL FOLDS
# ============================================================

def create_report_folds(report_ids):

    unique_ids = np.asarray(sorted(set(report_ids)))

    rng = np.random.default_rng(RANDOM_SEED)
    rng.shuffle(unique_ids)

    folds = np.array_split(unique_ids, N_FOLDS)

    return [
        set(fold.tolist())
        for fold in folds
    ]


# ============================================================
# APS SCORES
# ============================================================

def calculate_aps_scores(similarity_matrix, temperature):

    """
    Calculate deterministic APS scores.

    For each query:
        1. Convert cosine similarities to softmax probabilities.
        2. Sort candidates by descending probability.
        3. Calculate cumulative probability.
        4. Assign each candidate its cumulative probability
           through that candidate.

    The APS nonconformity score for the correct report is
    its cumulative probability through its sorted position.
    """

    probabilities = torch.softmax(
        similarity_matrix / temperature,
        dim=1
    )

    sorted_probabilities, sorted_indices = torch.sort(
        probabilities,
        dim=1,
        descending=True
    )

    cumulative_probabilities = torch.cumsum(
        sorted_probabilities,
        dim=1
    )

    aps_scores = torch.empty_like(probabilities)

    aps_scores.scatter_(
        1,
        sorted_indices,
        cumulative_probabilities
    )

    return probabilities, aps_scores


# ============================================================
# GROUP IMAGE SCORES BY REPORT
# ============================================================

def get_report_max_scores(
    image_scores,
    report_ids,
    selected_reports
):

    grouped = defaultdict(list)

    for report_id, score in zip(report_ids, image_scores):

        if report_id in selected_reports:
            grouped[report_id].append(float(score))

    return {
        report_id: max(scores)
        for report_id, scores in grouped.items()
    }


# ============================================================
# MAIN EXPERIMENT
# ============================================================

def main():

    print("\n==============================================")
    print("ADAPTIVE PREDICTION SETS - VALIDATION")
    print("==============================================")

    print("Device:", DEVICE)
    print("Image centering alpha:", IMAGE_ALPHA)
    print("Text centering alpha:", TEXT_ALPHA)
    print("Folds:", N_FOLDS)
    print("Temperatures:", TEMPERATURES)

    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------------
    # 1. LOAD TRAIN AND VALIDATION FEATURES
    # --------------------------------------------------------

    train = load_features(TRAIN_FILE, "train")

    validation = load_features(
        VALIDATION_FILE,
        "validation"
    )

    train_ids = set(train["report_ids"])
    validation_ids = set(validation["report_ids"])

    overlap = train_ids & validation_ids

    print("\nTrain/validation report overlap:", len(overlap))

    if overlap:
        raise ValueError("Train/validation report overlap detected.")

    # --------------------------------------------------------
    # 2. TRAINING-ONLY CENTERING MEANS
    # --------------------------------------------------------

    print("\nCalculating training-only means...")

    _, train_unique_text, _ = get_unique_reports(train)

    image_mean = train["image_features"].mean(dim=0)
    text_mean = train_unique_text.mean(dim=0)

    print("Image mean norm:", torch.norm(image_mean).item())
    print("Text mean norm:", torch.norm(text_mean).item())

    # --------------------------------------------------------
    # 3. PREPARE VALIDATION FEATURES
    # --------------------------------------------------------

    print("\nPreparing centered validation features...")

    validation_images = F.normalize(
        validation["image_features"] -
        IMAGE_ALPHA * image_mean,
        dim=1
    )

    (
        validation_report_ids,
        validation_texts,
        report_to_index
    ) = get_unique_reports(validation)

    validation_texts = F.normalize(
        validation_texts -
        TEXT_ALPHA * text_mean,
        dim=1
    )

    print("Validation images:", len(validation["report_ids"]))
    print("Validation candidate reports:", len(validation_report_ids))

    # --------------------------------------------------------
    # 4. CHECK THAT EVERY IMAGE HAS ITS REPORT CANDIDATE
    # --------------------------------------------------------

    correct_indices = []

    for report_id in validation["report_ids"]:

        if report_id not in report_to_index:
            raise ValueError(
                f"Missing correct report candidate: {report_id}"
            )

        correct_indices.append(report_to_index[report_id])

    correct_indices = torch.tensor(
        correct_indices,
        dtype=torch.long
    )

    row_indices = torch.arange(
        len(validation["report_ids"])
    )

    # --------------------------------------------------------
    # 5. CALCULATE COSINE SIMILARITY MATRIX
    # --------------------------------------------------------

    print("\nCalculating validation similarity matrix...")

    similarities = validation_images @ validation_texts.T

    if not torch.isfinite(similarities).all():
        raise ValueError("Invalid similarity matrix.")

    # --------------------------------------------------------
    # 6. CREATE REPORT-LEVEL FOLDS
    # --------------------------------------------------------

    folds = create_report_folds(
        validation["report_ids"]
    )

    all_reports = set(validation_report_ids)

    print("\nFOLD INFORMATION")
    print("----------------------------------------------")

    for index, fold in enumerate(folds):

        print(
            f"Fold {index + 1}: "
            f"{len(fold)} evaluation reports, "
            f"{len(all_reports - fold)} calibration reports"
        )

    # --------------------------------------------------------
    # 7. TEMPERATURE EXPERIMENT
    # --------------------------------------------------------

    summary_rows = []
    fold_rows = []

    for temperature in TEMPERATURES:

        print("\n==============================================")
        print(f"TEMPERATURE: {temperature}")
        print("==============================================")

        probabilities, aps_scores = calculate_aps_scores(
            similarities,
            temperature
        )

        correct_aps_scores = aps_scores[
            row_indices,
            correct_indices
        ].numpy()

        # Every report gets a maximum APS score across its images.
        report_scores = defaultdict(list)

        for report_id, score in zip(
            validation["report_ids"],
            correct_aps_scores
        ):
            report_scores[report_id].append(float(score))

        report_max_scores = {
            report_id: max(scores)
            for report_id, scores in report_scores.items()
        }

        for alpha in TARGET_ALPHAS:

            target_coverage = 1.0 - alpha

            fold_coverages = []
            fold_image_coverages = []
            fold_set_sizes = []
            fold_empty_rates = []

            for fold_index, evaluation_reports in enumerate(folds):

                calibration_reports = (
                    all_reports - evaluation_reports
                )

                calibration_scores = [
                    report_max_scores[report_id]
                    for report_id in calibration_reports
                ]

                threshold, quantile_index = conformal_quantile(
                    calibration_scores,
                    alpha
                )

                calibration_indices = [
                    index
                    for index, report_id in enumerate(
                        validation["report_ids"]
                    )
                    if report_id in calibration_reports
                ]

                evaluation_indices = [
                    index
                    for index, report_id in enumerate(
                        validation["report_ids"]
                    )
                    if report_id in evaluation_reports
                ]

                if not evaluation_indices:
                    continue

                # Build prediction sets using the fold threshold.
                if math.isinf(threshold):

                    prediction_sets = torch.ones_like(
                        aps_scores,
                        dtype=torch.bool
                    )

                else:

                    prediction_sets = (
                        aps_scores <= threshold
                    )

                # Only evaluation images are measured.
                eval_tensor = torch.tensor(
                    evaluation_indices,
                    dtype=torch.long
                )

                eval_sets = prediction_sets[eval_tensor]

                eval_correct = correct_indices[eval_tensor]

                eval_rows = torch.arange(
                    len(evaluation_indices)
                )

                correct_in_set = eval_sets[
                    eval_rows,
                    eval_correct
                ].numpy()

                set_sizes = eval_sets.sum(dim=1).numpy()

                image_coverage = float(
                    np.mean(correct_in_set)
                )

                image_set_size = float(
                    np.mean(set_sizes)
                )

                empty_rate = float(
                    np.mean(set_sizes == 0)
                )

                # Report-level coverage:
                # All images for a report must include their
                # correct report candidate.
                report_coverage_values = []

                for report_id in evaluation_reports:

                    report_image_indices = [
                        index
                        for index in evaluation_indices
                        if validation["report_ids"][index] == report_id
                    ]

                    local_positions = [
                        evaluation_indices.index(index)
                        for index in report_image_indices
                    ]

                    report_is_covered = bool(
                        np.all(correct_in_set[local_positions])
                    )

                    report_coverage_values.append(
                        report_is_covered
                    )

                report_coverage = float(
                    np.mean(report_coverage_values)
                )

                fold_coverages.append(report_coverage)
                fold_image_coverages.append(image_coverage)
                fold_set_sizes.append(image_set_size)
                fold_empty_rates.append(empty_rate)

                fold_rows.append({
                    "temperature": temperature,
                    "target_coverage": target_coverage,
                    "fold": fold_index + 1,
                    "calibration_report_count": len(calibration_reports),
                    "evaluation_report_count": len(evaluation_reports),
                    "conformal_threshold": (
                        threshold if math.isfinite(threshold) else None
                    ),
                    "image_level_coverage": image_coverage,
                    "report_level_all_images_coverage": report_coverage,
                    "average_prediction_set_size": image_set_size,
                    "empty_set_rate": empty_rate
                })

            result = {
                "temperature": temperature,
                "target_coverage": target_coverage,
                "mean_report_level_coverage": float(
                    np.mean(fold_coverages)
                ),
                "mean_image_level_coverage": float(
                    np.mean(fold_image_coverages)
                ),
                "mean_prediction_set_size": float(
                    np.mean(fold_set_sizes)
                ),
                "mean_empty_set_rate": float(
                    np.mean(fold_empty_rates)
                ),
                "folds": len(fold_coverages)
            }

            summary_rows.append(result)

            print(
                f"\nTarget coverage: {target_coverage * 100:.0f}%"
            )

            print(
                "Mean report-level coverage:",
                f"{result['mean_report_level_coverage'] * 100:.2f}%"
            )

            print(
                "Mean image-level coverage:",
                f"{result['mean_image_level_coverage'] * 100:.2f}%"
            )

            print(
                "Mean prediction-set size:",
                f"{result['mean_prediction_set_size']:.2f}"
            )

            print(
                "Mean empty-set rate:",
                f"{result['mean_empty_set_rate'] * 100:.2f}%"
            )

    # --------------------------------------------------------
    # 8. SAVE RESULTS
    # --------------------------------------------------------

    summary_df = pd.DataFrame(summary_rows)
    folds_df = pd.DataFrame(fold_rows)

    summary_path = (
        RESULT_DIR / "aps_validation_summary.csv"
    )

    folds_path = (
        RESULT_DIR / "aps_validation_fold_results.csv"
    )

    json_path = (
        RESULT_DIR / "aps_validation_summary.json"
    )

    summary_df.to_csv(
        summary_path,
        index=False
    )

    folds_df.to_csv(
        folds_path,
        index=False
    )

    output = {
        "experiment": "Adaptive Prediction Sets validation development",
        "model": validation.get("model_name", "Unknown"),
        "centering": {
            "image_alpha": IMAGE_ALPHA,
            "text_alpha": TEXT_ALPHA,
            "csls_k": 0
        },
        "folds": N_FOLDS,
        "fold_unit": "report_id",
        "temperatures": TEMPERATURES,
        "target_alphas": TARGET_ALPHAS,
        "validation_images": len(validation["report_ids"]),
        "validation_reports": len(validation_report_ids),
        "results": summary_rows,
        "limitations": [
            "This is a validation-only development experiment.",
            "The same validation candidate pool is used across folds.",
            "Results are exploratory and are not a final independent test.",
            "Report-level grouping does not establish patient-level independence.",
            "Prediction sets contain report candidates, not disease diagnoses."
        ]
    }

    with open(
        json_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            output,
            file,
            indent=4,
            allow_nan=False
        )

    # --------------------------------------------------------
    # 9. PRINT BEST DEVELOPMENT CONFIGURATIONS
    # --------------------------------------------------------

    print("\n==============================================")
    print("APS VALIDATION EXPERIMENT COMPLETED")
    print("==============================================")

    for alpha in TARGET_ALPHAS:

        target = 1.0 - alpha

        subset = summary_df[
            summary_df["target_coverage"] == target
        ].copy()

        # Rank by smallest set size among configurations
        # whose mean report coverage reaches the target.
        eligible = subset[
            subset["mean_report_level_coverage"] >= target
        ]

        print(
            f"\nTarget coverage: {target * 100:.0f}%"
        )

        if len(eligible) > 0:

            best = eligible.sort_values(
                "mean_prediction_set_size"
            ).iloc[0]

            print("Best eligible temperature:", best["temperature"])

            print(
                "Mean report-level coverage:",
                f"{best['mean_report_level_coverage'] * 100:.2f}%"
            )

            print(
                "Mean set size:",
                f"{best['mean_prediction_set_size']:.2f}"
            )

        else:

            print(
                "No temperature reached the target mean "
                "report-level coverage in cross-validation."
            )

    print("\nSaved files:")
    print(summary_path)
    print(folds_path)
    print(json_path)

    print("\nImportant:")
    print(
        "Do not use these validation results as final "
        "conformal coverage claims."
    )

    print("\nDONE")


if __name__ == "__main__":
    main()
