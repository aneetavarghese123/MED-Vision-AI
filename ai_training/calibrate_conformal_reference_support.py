
from pathlib import Path
import json
import math
import csv

import torch
import torch.nn.functional as F


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]

FEATURE_DIR = BASE_DIR / "ai_training" / "features"
RESULT_DIR = BASE_DIR / "ai_training" / "results"

TRAIN_FILE = FEATURE_DIR / "train_biomedclip_features.pt"
CALIBRATION_FILE = FEATURE_DIR / "calibration_biomedclip_features.pt"
TEST_FILE = FEATURE_DIR / "test_biomedclip_features.pt"

JSON_OUTPUT = RESULT_DIR / "conformal_reference_support.json"
CSV_OUTPUT = RESULT_DIR / "conformal_reference_support_scores.csv"

DEVICE = "cpu"

IMAGE_CENTERING_ALPHA = 1.0
TEXT_CENTERING_ALPHA = 0.5

ALPHAS = [0.10, 0.05]


# ============================================================
# LOAD FEATURE FILES
# ============================================================

def load_feature_file(path):

    if not path.exists():
        raise FileNotFoundError(
            f"Feature file not found: {path}"
        )

    data = torch.load(
        path,
        map_location=DEVICE,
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
                f"Missing '{key}' in feature file: {path}"
            )

    image_features = data["image_features"].float()
    text_features = data["text_features"].float()

    report_ids = [str(x) for x in data["report_ids"]]
    impressions = [str(x) for x in data["impressions"]]

    if image_features.ndim != 2:
        raise ValueError(
            f"Invalid image feature shape in {path}"
        )

    if text_features.ndim != 2:
        raise ValueError(
            f"Invalid text feature shape in {path}"
        )

    if len(image_features) != len(report_ids):
        raise ValueError(
            f"Image features and report IDs mismatch in {path}"
        )

    if len(text_features) != len(report_ids):
        raise ValueError(
            f"Text features and report IDs mismatch in {path}"
        )

    if len(impressions) != len(report_ids):
        raise ValueError(
            f"Impressions and report IDs mismatch in {path}"
        )

    if not torch.isfinite(image_features).all():
        raise ValueError(
            f"Non-finite image features found in {path}"
        )

    if not torch.isfinite(text_features).all():
        raise ValueError(
            f"Non-finite text features found in {path}"
        )

    return {
        "image_features": image_features,
        "text_features": text_features,
        "report_ids": report_ids,
        "impressions": impressions
    }


# ============================================================
# CREATE THE FIXED TRAINING REFERENCE DATABASE
# ============================================================

def create_training_reference_database(train_data):

    train_images = train_data["image_features"]
    train_texts = train_data["text_features"]
    train_report_ids = train_data["report_ids"]
    train_impressions = train_data["impressions"]

    # Same image mean used by the Django retrieval engine.
    image_mean = train_images.mean(dim=0)

    unique_reports = {}
    unique_text_features = []

    for index, report_id in enumerate(train_report_ids):

        impression = train_impressions[index].strip()

        if not impression:
            continue

        if report_id in unique_reports:
            continue

        unique_reports[report_id] = {
            "report_id": report_id,
            "impression": impression
        }

        unique_text_features.append(
            train_texts[index]
        )

    if not unique_text_features:
        raise ValueError(
            "No usable training reference reports found."
        )

    unique_text_features = torch.stack(
        unique_text_features
    )

    # Same text mean used by the Django retrieval engine.
    text_mean = unique_text_features.mean(dim=0)

    # Same independent text centering.
    reference_features = (
        unique_text_features
        - TEXT_CENTERING_ALPHA * text_mean
    )

    reference_features = F.normalize(
        reference_features,
        dim=-1
    )

    return (
        image_mean,
        reference_features,
        list(unique_reports.keys())
    )


# ============================================================
# CALCULATE IMAGE-TO-REFERENCE SIMILARITIES
# ============================================================

def calculate_reference_scores(
    image_features,
    image_mean,
    reference_features
):

    centered_images = (
        image_features
        - IMAGE_CENTERING_ALPHA * image_mean
    )

    centered_images = F.normalize(
        centered_images,
        dim=-1
    )

    similarities = (
        centered_images @ reference_features.T
    )

    similarities = similarities.clamp(
        min=-1.0,
        max=1.0
    )

    # Best similarity to any training reference report.
    maximum_similarities = similarities.max(dim=1).values

    # Nonconformity: lower means better reference support.
    nonconformity_scores = 1.0 - maximum_similarities

    return similarities, nonconformity_scores


# ============================================================
# GROUP IMAGE SCORES BY REPORT ID
# ============================================================

def calculate_report_group_scores(
    scores,
    report_ids
):

    grouped_scores = {}

    for score, report_id in zip(
        scores.tolist(),
        report_ids
    ):

        if report_id not in grouped_scores:
            grouped_scores[report_id] = []

        grouped_scores[report_id].append(
            float(score)
        )

    # Use the worst image score for each report.
    report_group_scores = {}

    for report_id, values in grouped_scores.items():

        report_group_scores[report_id] = max(values)

    return report_group_scores


# ============================================================
# FINITE-SAMPLE SPLIT CONFORMAL QUANTILE
# ============================================================

def conformal_quantile(scores, alpha):

    scores = sorted(
        float(x) for x in scores
    )

    number_of_groups = len(scores)

    if number_of_groups == 0:
        raise ValueError(
            "No report groups available for calibration."
        )

    k = math.ceil(
        (number_of_groups + 1) * (1.0 - alpha)
    )

    if k > number_of_groups:
        return float("inf"), k

    return scores[k - 1], k


# ============================================================
# EVALUATE REFERENCE SUPPORT
# ============================================================

def evaluate_support(
    similarities,
    image_scores,
    report_group_scores,
    threshold,
    number_of_candidates
):

    image_count = len(image_scores)

    image_accepted = (
        image_scores <= threshold
    )

    accepted_images = int(
        image_accepted.sum().item()
    )

    image_coverage = (
        accepted_images / image_count
        if image_count else 0.0
    )

    group_values = list(
        report_group_scores.values()
    )

    accepted_groups = sum(
        score <= threshold
        for score in group_values
    )

    group_coverage = (
        accepted_groups / len(group_values)
        if group_values else 0.0
    )

    # Reference-support set:
    # all training reports with similarity >= 1 - threshold.
    if math.isinf(threshold):

        set_sizes = [
            number_of_candidates
        ] * image_count

    else:

        similarity_floor = 1.0 - threshold

        set_sizes = (
            similarities >= similarity_floor
        ).sum(dim=1).tolist()

    average_set_size = (
        sum(set_sizes) / len(set_sizes)
        if set_sizes else 0.0
    )

    empty_set_count = sum(
        size == 0 for size in set_sizes
    )

    return {
        "image_count": image_count,
        "report_group_count": len(group_values),
        "accepted_images": accepted_images,
        "image_level_support_rate": image_coverage,
        "accepted_report_groups": accepted_groups,
        "report_group_support_rate": group_coverage,
        "average_reference_set_size": average_set_size,
        "empty_reference_set_count": empty_set_count,
        "empty_reference_set_rate": (
            empty_set_count / image_count
            if image_count else 0.0
        )
    }


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n" + "=" * 65)
    print("GROUP-AWARE CONFORMAL REFERENCE-SUPPORT CALIBRATION")
    print("=" * 65)

    RESULT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\nLoading feature files...")

    train_data = load_feature_file(TRAIN_FILE)
    calibration_data = load_feature_file(CALIBRATION_FILE)
    test_data = load_feature_file(TEST_FILE)

    train_ids = set(train_data["report_ids"])
    calibration_ids = set(calibration_data["report_ids"])
    test_ids = set(test_data["report_ids"])

    # Prevent report-level split leakage.
    if train_ids.intersection(calibration_ids):
        raise ValueError(
            "Training and calibration report IDs overlap."
        )

    if train_ids.intersection(test_ids):
        raise ValueError(
            "Training and test report IDs overlap."
        )

    if calibration_ids.intersection(test_ids):
        raise ValueError(
            "Calibration and test report IDs overlap."
        )

    print("Report-level split overlap: 0")

    print(
        "\nTraining images:",
        len(train_data["image_features"])
    )

    print(
        "Training report IDs:",
        len(train_ids)
    )

    print(
        "Calibration images:",
        len(calibration_data["image_features"])
    )

    print(
        "Calibration report groups:",
        len(calibration_ids)
    )

    print(
        "Test images:",
        len(test_data["image_features"])
    )

    print(
        "Test report groups:",
        len(test_ids)
    )

    # --------------------------------------------------------
    # Fixed training reference database
    # --------------------------------------------------------

    print("\nPreparing fixed training reference database...")

    (
        image_mean,
        reference_features,
        reference_report_ids
    ) = create_training_reference_database(train_data)

    number_of_candidates = len(reference_report_ids)

    print(
        "Training reference candidates:",
        number_of_candidates
    )

    # --------------------------------------------------------
    # Calibration scores against training candidates
    # --------------------------------------------------------

    print("\nCalculating calibration reference-support scores...")

    calibration_similarities, calibration_image_scores = (
        calculate_reference_scores(
            calibration_data["image_features"],
            image_mean,
            reference_features
        )
    )

    calibration_group_scores = calculate_report_group_scores(
        calibration_image_scores,
        calibration_data["report_ids"]
    )

    calibration_values = list(
        calibration_group_scores.values()
    )

    print(
        "Calibration report groups:",
        len(calibration_values)
    )

    # --------------------------------------------------------
    # Test scores against the SAME training candidates
    # --------------------------------------------------------

    print("\nCalculating held-out test scores...")

    test_similarities, test_image_scores = (
        calculate_reference_scores(
            test_data["image_features"],
            image_mean,
            reference_features
        )
    )

    test_group_scores = calculate_report_group_scores(
        test_image_scores,
        test_data["report_ids"]
    )

    # --------------------------------------------------------
    # Conformal thresholds and evaluation
    # --------------------------------------------------------

    all_results = {
        "project": (
            "Medical Vision-Language Framework "
            "with Conformal Reference Support"
        ),
        "method": "Group-aware split conformal reference support",
        "reference_database": "Training reports only",
        "number_of_training_reference_reports": number_of_candidates,
        "number_of_calibration_images": len(
            calibration_data["image_features"]
        ),
        "number_of_calibration_report_groups": len(
            calibration_group_scores
        ),
        "number_of_test_images": len(
            test_data["image_features"]
        ),
        "number_of_test_report_groups": len(
            test_group_scores
        ),
        "image_centering_alpha": IMAGE_CENTERING_ALPHA,
        "text_centering_alpha": TEXT_CENTERING_ALPHA,
        "thresholds": {},
        "limitations": [
            "Reference support is not diagnostic accuracy.",
            "The retrieved report is not guaranteed to be the true paired report.",
            "Coverage relies on exchangeability of report groups.",
            "Patient-level independence cannot be verified without patient IDs.",
            "The calibration reference database must remain identical to deployment."
        ]
    }

    csv_rows = []

    for alpha in ALPHAS:

        print("\n" + "-" * 60)

        print(
            f"Target miscoverage alpha: {alpha}"
        )

        threshold, quantile_rank = conformal_quantile(
            calibration_values,
            alpha
        )

        calibration_metrics = evaluate_support(
            calibration_similarities,
            calibration_image_scores,
            calibration_group_scores,
            threshold,
            number_of_candidates
        )

        test_metrics = evaluate_support(
            test_similarities,
            test_image_scores,
            test_group_scores,
            threshold,
            number_of_candidates
        )

        similarity_floor = (
            None
            if math.isinf(threshold)
            else 1.0 - threshold
        )

        threshold_result = {
            "alpha": alpha,
            "nominal_group_coverage": 1.0 - alpha,
            "calibration_group_count": len(
                calibration_values
            ),
            "finite_sample_quantile_rank": quantile_rank,
            "nonconformity_threshold": (
                None if math.isinf(threshold)
                else float(threshold)
            ),
            "minimum_similarity_for_reference_support": (
                similarity_floor
            ),
            "calibration_metrics": calibration_metrics,
            "held_out_test_metrics": test_metrics
        }

        all_results["thresholds"][str(alpha)] = (
            threshold_result
        )

        print(
            "Nonconformity threshold:",
            threshold
        )

        print(
            "Minimum similarity for support:",
            similarity_floor
        )

        print("\nCalibration report-group support rate:")

        print(
            f"{calibration_metrics['report_group_support_rate']:.4f}"
        )

        print("Test report-group support rate:")

        print(
            f"{test_metrics['report_group_support_rate']:.4f}"
        )

        print("Test image-level support rate:")

        print(
            f"{test_metrics['image_level_support_rate']:.4f}"
        )

        print("Average test reference-set size:")

        print(
            f"{test_metrics['average_reference_set_size']:.2f}"
            f" / {number_of_candidates}"
        )

        # Save calibration report-group scores.
        for report_id, score in calibration_group_scores.items():

            csv_rows.append({
                "split": "calibration",
                "alpha": alpha,
                "report_id": report_id,
                "group_nonconformity_score": score,
                "threshold": (
                    None if math.isinf(threshold)
                    else threshold
                ),
                "accepted": (
                    score <= threshold
                )
            })

        # Save held-out test report-group scores.
        for report_id, score in test_group_scores.items():

            csv_rows.append({
                "split": "test",
                "alpha": alpha,
                "report_id": report_id,
                "group_nonconformity_score": score,
                "threshold": (
                    None if math.isinf(threshold)
                    else threshold
                ),
                "accepted": (
                    score <= threshold
                )
            })

    # --------------------------------------------------------
    # Save JSON results
    # --------------------------------------------------------

    with open(
        JSON_OUTPUT,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            all_results,
            file,
            indent=4,
            allow_nan=False
        )

    # --------------------------------------------------------
    # Save CSV results
    # --------------------------------------------------------

    with open(
        CSV_OUTPUT,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        fieldnames = [
            "split",
            "alpha",
            "report_id",
            "group_nonconformity_score",
            "threshold",
            "accepted"
        ]

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(csv_rows)

    print("\n" + "=" * 65)
    print("CALIBRATION COMPLETED")
    print("=" * 65)

    print("\nSaved JSON:")
    print(JSON_OUTPUT)

    print("\nSaved CSV:")
    print(CSV_OUTPUT)

    print(
        "\nImportant: These results measure support from the "
        "training reference database, not diagnostic correctness."
    )


if __name__ == "__main__":
    main()
