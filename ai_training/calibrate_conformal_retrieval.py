
import json
import math
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F


# ============================================================
# PATHS AND SETTINGS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

FEATURE_DIR = BASE_DIR / "ai_training" / "features"
RESULT_DIR = BASE_DIR / "ai_training" / "results"

TRAIN_FILE = FEATURE_DIR / "train_biomedclip_features.pt"
CALIBRATION_FILE = FEATURE_DIR / "calibration_biomedclip_features.pt"
TEST_FILE = FEATURE_DIR / "test_biomedclip_features.pt"

ALPHAS = [0.10, 0.05]

# Locked validation-selected independent centering settings.
IMAGE_CENTERING_ALPHA = 1.0
TEXT_CENTERING_ALPHA = 0.5

DEVICE = torch.device("cpu")


# ============================================================
# GENERAL FUNCTIONS
# ============================================================

def load_feature_file(path, expected_split):
    if not path.exists():
        raise FileNotFoundError(f"Feature file not found: {path}")

    print(f"\nLoading {expected_split} features...")
    data = torch.load(
        path,
        map_location="cpu",
        weights_only=False
    )

    required_keys = [
        "image_features",
        "text_features",
        "report_ids",
        "image_filenames",
        "split"
    ]

    for key in required_keys:
        if key not in data:
            raise ValueError(
                f"Missing key '{key}' in {path.name}"
            )

    if data["split"] != expected_split:
        raise ValueError(
            f"Expected split '{expected_split}', "
            f"but found '{data['split']}' in {path.name}"
        )

    image_features = data["image_features"].float()
    text_features = data["text_features"].float()

    if image_features.ndim != 2 or text_features.ndim != 2:
        raise ValueError("Feature tensors must be 2-dimensional.")

    if image_features.shape != text_features.shape:
        raise ValueError(
            f"Image/text feature shape mismatch: "
            f"{image_features.shape} vs {text_features.shape}"
        )

    count = image_features.shape[0]

    if len(data["report_ids"]) != count:
        raise ValueError("report_ids count does not match feature count.")

    if len(data["image_filenames"]) != count:
        raise ValueError(
            "image_filenames count does not match feature count."
        )

    if not torch.isfinite(image_features).all():
        raise ValueError(f"Non-finite image features in {expected_split}.")

    if not torch.isfinite(text_features).all():
        raise ValueError(f"Non-finite text features in {expected_split}.")

    data["image_features"] = image_features
    data["text_features"] = text_features
    data["report_ids"] = [str(x) for x in data["report_ids"]]

    print("Image features:", tuple(image_features.shape))
    print("Text features:", tuple(text_features.shape))
    print("Image-report pairs:", count)
    print("Unique reports:", len(set(data["report_ids"])))

    return data


def get_unique_report_features(data):
    """
    Select one text embedding per unique report.
    Returns:
        unique_report_ids
        unique_report_features
        report_to_index
    """

    report_to_feature = {}
    report_order = []

    for report_id, feature in zip(
        data["report_ids"],
        data["text_features"]
    ):
        if report_id not in report_to_feature:
            report_to_feature[report_id] = feature
            report_order.append(report_id)

    unique_features = torch.stack([
        report_to_feature[report_id]
        for report_id in report_order
    ])

    report_to_index = {
        report_id: index
        for index, report_id in enumerate(report_order)
    }

    return report_order, unique_features, report_to_index


def normalize_features(features):
    return F.normalize(features, p=2, dim=1)


def apply_independent_centering(
    image_features,
    text_features,
    image_mean,
    text_mean
):
    """
    Apply the locked independent centering configuration.
    """

    centered_images = (
        image_features -
        IMAGE_CENTERING_ALPHA * image_mean
    )

    centered_texts = (
        text_features -
        TEXT_CENTERING_ALPHA * text_mean
    )

    centered_images = normalize_features(centered_images)
    centered_texts = normalize_features(centered_texts)

    return centered_images, centered_texts


def calculate_conformal_quantile(scores, alpha):
    """
    Finite-sample split conformal quantile.

    k = ceil((n + 1) * (1 - alpha))

    If k > n, return infinity, which is the conservative
    finite-sample convention.
    """

    scores = np.asarray(scores, dtype=np.float64)

    if len(scores) == 0:
        raise ValueError("No calibration scores available.")

    n = len(scores)
    k = math.ceil((n + 1) * (1.0 - alpha))

    sorted_scores = np.sort(scores)

    if k > n:
        threshold = float("inf")
    else:
        threshold = float(sorted_scores[k - 1])

    return threshold, k, n


def grouped_report_scores(
    image_features,
    report_features,
    report_ids,
    report_to_index
):
    """
    Calculate one worst-case nonconformity score per report.

    For each image:
        score = 1 - cosine(image, its correct report)

    For each report:
        report score = maximum score across its images.

    This handles multiple images belonging to the same report.
    """

    report_image_scores = defaultdict(list)

    for image_index, report_id in enumerate(report_ids):
        if report_id not in report_to_index:
            raise ValueError(
                f"Report '{report_id}' is missing from its report candidates."
            )

        candidate_index = report_to_index[report_id]

        image_vector = image_features[image_index].unsqueeze(0)
        report_vector = report_features[candidate_index].unsqueeze(0)

        similarity = torch.sum(
            image_vector * report_vector,
            dim=1
        ).item()

        nonconformity = 1.0 - similarity

        report_image_scores[report_id].append(nonconformity)

    report_scores = {
        report_id: max(scores)
        for report_id, scores in report_image_scores.items()
    }

    return report_scores


# ============================================================
# MAIN EXPERIMENT
# ============================================================

def main():

    print("\n==============================================")
    print("GROUP-AWARE CONFORMAL RETRIEVAL EXPERIMENT")
    print("==============================================")

    print("Device:", DEVICE)
    print("Image centering alpha:", IMAGE_CENTERING_ALPHA)
    print("Text centering alpha:", TEXT_CENTERING_ALPHA)
    print("Target coverage levels:", [1.0 - a for a in ALPHAS])

    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------------
    # 1. LOAD FEATURES
    # --------------------------------------------------------

    train_data = load_feature_file(TRAIN_FILE, "train")

    calibration_data = load_feature_file(
        CALIBRATION_FILE,
        "calibration"
    )

    test_data = load_feature_file(TEST_FILE, "test")

    # --------------------------------------------------------
    # 2. CHECK REPORT-LEVEL SPLIT INTEGRITY
    # --------------------------------------------------------

    train_reports = set(train_data["report_ids"])
    calibration_reports = set(calibration_data["report_ids"])
    test_reports = set(test_data["report_ids"])

    train_calibration_overlap = (
        train_reports & calibration_reports
    )

    train_test_overlap = (
        train_reports & test_reports
    )

    calibration_test_overlap = (
        calibration_reports & test_reports
    )

    print("\nSPLIT INTEGRITY")
    print("----------------------------------------------")
    print("Train/calibration report overlap:",
          len(train_calibration_overlap))
    print("Train/test report overlap:",
          len(train_test_overlap))
    print("Calibration/test report overlap:",
          len(calibration_test_overlap))

    if train_calibration_overlap:
        raise ValueError("Train/calibration report overlap detected.")

    if train_test_overlap:
        raise ValueError("Train/test report overlap detected.")

    if calibration_test_overlap:
        raise ValueError("Calibration/test report overlap detected.")

    # --------------------------------------------------------
    # 3. CALCULATE TRAINING-ONLY CENTERING MEANS
    # --------------------------------------------------------

    print("\nCalculating training-only centering means...")

    _, train_unique_text, _ = get_unique_report_features(
        train_data
    )

    image_mean = train_data["image_features"].mean(dim=0)
    text_mean = train_unique_text.mean(dim=0)

    print("Training image mean norm:",
          round(torch.norm(image_mean).item(), 6))

    print("Training text mean norm:",
          round(torch.norm(text_mean).item(), 6))

    # --------------------------------------------------------
    # 4. CENTER CALIBRATION FEATURES
    # --------------------------------------------------------

    print("\nPreparing calibration features...")

    calibration_images, calibration_texts = (
        apply_independent_centering(
            calibration_data["image_features"],
            calibration_data["text_features"],
            image_mean,
            text_mean
        )
    )

    (
        calibration_unique_ids,
        calibration_unique_texts,
        calibration_report_to_index
    ) = get_unique_report_features(calibration_data)

    # Apply text centering to the unique report candidates.
    calibration_unique_texts = normalize_features(
        calibration_unique_texts -
        TEXT_CENTERING_ALPHA * text_mean
    )

    print("Calibration image count:",
          calibration_images.shape[0])

    print("Calibration unique reports:",
          len(calibration_unique_ids))

    # --------------------------------------------------------
    # 5. CALCULATE ONE SCORE PER CALIBRATION REPORT
    # --------------------------------------------------------

    print("\nCalculating report-level calibration scores...")

    calibration_report_scores = grouped_report_scores(
        calibration_images,
        calibration_unique_texts,
        calibration_data["report_ids"],
        calibration_report_to_index
    )

    calibration_scores = np.asarray(
        list(calibration_report_scores.values()),
        dtype=np.float64
    )

    if len(calibration_scores) != len(calibration_unique_ids):
        raise ValueError(
            "Calibration score count does not match unique report count."
        )

    print("Calibration reports used:", len(calibration_scores))
    print("Minimum score:", round(float(calibration_scores.min()), 6))
    print("Maximum score:", round(float(calibration_scores.max()), 6))
    print("Mean score:", round(float(calibration_scores.mean()), 6))
    print("Median score:", round(float(np.median(calibration_scores)), 6))

    # --------------------------------------------------------
    # 6. PREPARE TEST FEATURES AND CANDIDATE REPORTS
    # --------------------------------------------------------

    print("\nPreparing test features and candidate reports...")

    test_images, _ = apply_independent_centering(
        test_data["image_features"],
        test_data["text_features"],
        image_mean,
        text_mean
    )

    (
        test_unique_ids,
        test_unique_texts,
        test_report_to_index
    ) = get_unique_report_features(test_data)

    test_unique_texts = normalize_features(
        test_unique_texts -
        TEXT_CENTERING_ALPHA * text_mean
    )

    print("Test images:", test_images.shape[0])
    print("Test candidate reports:", len(test_unique_ids))

    # --------------------------------------------------------
    # 7. COMPUTE TEST IMAGE-TO-REPORT SIMILARITIES
    # --------------------------------------------------------

    print("\nComputing test image-to-report similarities...")

    similarity_matrix = (
        test_images @ test_unique_texts.T
    )

    if not torch.isfinite(similarity_matrix).all():
        raise ValueError("Non-finite values in test similarity matrix.")

    # Correct report candidate for every test image.
    correct_candidate_indices = []

    for report_id in test_data["report_ids"]:
        if report_id not in test_report_to_index:
            raise ValueError(
                f"Test report '{report_id}' is missing from candidates."
            )

        correct_candidate_indices.append(
            test_report_to_index[report_id]
        )

    correct_candidate_indices = torch.tensor(
        correct_candidate_indices,
        dtype=torch.long
    )

    row_indices = torch.arange(
        len(test_data["report_ids"]),
        dtype=torch.long
    )

    correct_similarities = similarity_matrix[
        row_indices,
        correct_candidate_indices
    ]

    test_nonconformity = (
        1.0 - correct_similarities
    ).numpy()

    # --------------------------------------------------------
    # 8. REPORT-LEVEL TEST SCORES
    # --------------------------------------------------------

    test_report_image_scores = defaultdict(list)

    for report_id, score in zip(
        test_data["report_ids"],
        test_nonconformity
    ):
        test_report_image_scores[report_id].append(float(score))

    test_report_scores = {
        report_id: max(scores)
        for report_id, scores in test_report_image_scores.items()
    }

    # --------------------------------------------------------
    # 9. CONFORMAL THRESHOLDS AND PREDICTION SETS
    # --------------------------------------------------------

    print("\n==============================================")
    print("CONFORMAL TEST EVALUATION")
    print("==============================================")

    all_image_results = []
    all_report_results = []
    summary_results = []

    calibration_thresholds = {}

    for alpha in ALPHAS:

        target_coverage = 1.0 - alpha

        threshold, k, calibration_count = (
            calculate_conformal_quantile(
                calibration_scores,
                alpha
            )
        )

        calibration_thresholds[str(target_coverage)] = (
            threshold if math.isfinite(threshold) else None
        )

        minimum_similarity = 1.0 - threshold

        print("\n----------------------------------------------")
        print(f"TARGET COVERAGE: {target_coverage * 100:.0f}%")
        print("----------------------------------------------")

        print("Calibration report count:", calibration_count)
        print("Conformal quantile index:", k)
        print("Nonconformity threshold:", threshold)
        print("Minimum accepted cosine similarity:",
              minimum_similarity)

        # Prediction set:
        # Include a report when 1 - similarity <= threshold.
        if math.isinf(threshold):
            prediction_sets = torch.ones_like(
                similarity_matrix,
                dtype=torch.bool
            )
        else:
            prediction_sets = (
                (1.0 - similarity_matrix) <= threshold
            )

        set_sizes = prediction_sets.sum(dim=1).numpy()

        # True paired report included?
        correct_in_set = prediction_sets[
            row_indices,
            correct_candidate_indices
        ].numpy()

        # Image-level results.
        image_coverage = float(np.mean(correct_in_set))
        average_set_size = float(np.mean(set_sizes))
        median_set_size = float(np.median(set_sizes))
        empty_set_rate = float(np.mean(set_sizes == 0))
        singleton_rate = float(np.mean(set_sizes == 1))

        # Report-level coverage:
        # A report is covered only if the correct report is included
        # for every image belonging to that report.
        report_covered = {}

        for report_id in test_unique_ids:
            image_indices = [
                i for i, rid in enumerate(test_data["report_ids"])
                if rid == report_id
            ]

            report_covered[report_id] = bool(
                np.all(correct_in_set[image_indices])
            )

            report_set_size = float(
                np.mean(set_sizes[image_indices])
            )

            report_worst_set_size = int(
                np.max(set_sizes[image_indices])
            )

            all_report_results.append({
                "target_coverage": target_coverage,
                "report_id": report_id,
                "image_count": len(image_indices),
                "all_images_covered": report_covered[report_id],
                "mean_image_prediction_set_size": report_set_size,
                "maximum_image_prediction_set_size": report_worst_set_size,
                "maximum_nonconformity": test_report_scores[report_id]
            })

        report_level_coverage = float(
            np.mean(list(report_covered.values()))
        )

        # Save per-image results.
        for image_index, report_id in enumerate(
            test_data["report_ids"]
        ):
            image_result = {
                "target_coverage": target_coverage,
                "image_filename": test_data["image_filenames"][image_index],
                "report_id": report_id,
                "correct_report_similarity": float(
                    correct_similarities[image_index].item()
                ),
                "correct_report_nonconformity": float(
                    test_nonconformity[image_index]
                ),
                "prediction_set_size": int(set_sizes[image_index]),
                "correct_report_in_prediction_set": bool(
                    correct_in_set[image_index]
                )
            }

            all_image_results.append(image_result)

        summary = {
            "target_coverage": target_coverage,
            "alpha": alpha,
            "calibration_report_count": calibration_count,
            "conformal_quantile_index": k,
            "nonconformity_threshold": (
                threshold if math.isfinite(threshold) else None
            ),
            "minimum_cosine_similarity": (
                minimum_similarity
                if math.isfinite(minimum_similarity)
                else None
            ),
            "test_image_count": len(test_data["report_ids"]),
            "test_report_count": len(test_unique_ids),
            "image_level_empirical_coverage": image_coverage,
            "report_level_all_images_coverage": report_level_coverage,
            "average_prediction_set_size": average_set_size,
            "median_prediction_set_size": median_set_size,
            "empty_prediction_set_rate": empty_set_rate,
            "singleton_prediction_set_rate": singleton_rate
        }

        summary_results.append(summary)

        print(
            f"Image-level empirical coverage: "
            f"{image_coverage * 100:.2f}%"
        )

        print(
            f"Report-level all-images coverage: "
            f"{report_level_coverage * 100:.2f}%"
        )

        print(
            f"Average prediction set size: "
            f"{average_set_size:.2f}"
        )

        print(
            f"Median prediction set size: "
            f"{median_set_size:.2f}"
        )

        print(
            f"Empty prediction set rate: "
            f"{empty_set_rate * 100:.2f}%"
        )

        print(
            f"Singleton prediction set rate: "
            f"{singleton_rate * 100:.2f}%"
        )

    # --------------------------------------------------------
    # 10. SAVE RESULTS
    # --------------------------------------------------------

    print("\nSaving conformal prediction results...")

    image_results_path = (
        RESULT_DIR / "conformal_test_image_results.csv"
    )

    report_results_path = (
        RESULT_DIR / "conformal_test_report_results.csv"
    )

    summary_csv_path = (
        RESULT_DIR / "conformal_retrieval_summary.csv"
    )

    summary_json_path = (
        RESULT_DIR / "conformal_retrieval_summary.json"
    )

    calibration_csv_path = (
        RESULT_DIR / "conformal_calibration_report_scores.csv"
    )

    pd.DataFrame(all_image_results).to_csv(
        image_results_path,
        index=False
    )

    pd.DataFrame(all_report_results).to_csv(
        report_results_path,
        index=False
    )

    pd.DataFrame(summary_results).to_csv(
        summary_csv_path,
        index=False
    )

    calibration_score_rows = []

    for report_id, score in calibration_report_scores.items():
        calibration_score_rows.append({
            "report_id": report_id,
            "maximum_image_nonconformity": score
        })

    pd.DataFrame(calibration_score_rows).to_csv(
        calibration_csv_path,
        index=False
    )

    output_json = {
        "experiment": "Group-aware split conformal retrieval",
        "model": calibration_data.get("model_name", "Unknown"),
        "method": "Independent centering cosine similarity",
        "image_centering_alpha": IMAGE_CENTERING_ALPHA,
        "text_centering_alpha": TEXT_CENTERING_ALPHA,
        "csls_k": 0,
        "calibration_unit": "report_id",
        "calibration_score": (
            "Maximum 1 - cosine similarity across images "
            "belonging to each report"
        ),
        "prediction_set_rule": (
            "Include candidate report when "
            "1 - cosine similarity <= conformal threshold"
        ),
        "calibration_report_count": len(calibration_scores),
        "test_image_count": len(test_data["report_ids"]),
        "test_report_count": len(test_unique_ids),
        "train_calibration_report_overlap": len(
            train_calibration_overlap
        ),
        "train_test_report_overlap": len(
            train_test_overlap
        ),
        "calibration_test_report_overlap": len(
            calibration_test_overlap
        ),
        "calibration_thresholds": calibration_thresholds,
        "results": summary_results,
        "limitations": [
            "This is retrieval-set prediction, not disease diagnosis.",
            "Coverage is marginal and relies on report-level exchangeability.",
            "Patient-level separation is unverified.",
            "Test candidate reports form a transductive retrieval pool.",
            "Synthetic corruption robustness does not establish conformal coverage under distribution shift.",
            "Empirical test coverage is an evaluation result, not a new guarantee."
        ]
    }

    with open(
        summary_json_path,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            output_json,
            file,
            indent=4,
            allow_nan=False
        )

    # --------------------------------------------------------
    # 11. FINAL OUTPUT
    # --------------------------------------------------------

    print("\n==============================================")
    print("CONFORMAL RETRIEVAL EXPERIMENT COMPLETED")
    print("==============================================")

    print("\nSaved files:")

    print(image_results_path)
    print(report_results_path)
    print(summary_csv_path)
    print(summary_json_path)
    print(calibration_csv_path)

    print("\nFINAL SUMMARY")
    print("----------------------------------------------")

    for result in summary_results:
        print(
            f"\nTarget coverage: "
            f"{result['target_coverage'] * 100:.0f}%"
        )

        print(
            f"Observed image coverage: "
            f"{result['image_level_empirical_coverage'] * 100:.2f}%"
        )

        print(
            f"Observed report-level coverage: "
            f"{result['report_level_all_images_coverage'] * 100:.2f}%"
        )

        print(
            f"Average prediction set size: "
            f"{result['average_prediction_set_size']:.2f}"
        )

    print("\nImportant:")
    print(
        "These results measure retrieval-set coverage, "
        "not diagnostic accuracy or clinical safety."
    )

    print("\n==============================================")
    print("DONE")
    print("==============================================")


if __name__ == "__main__":
    main()
