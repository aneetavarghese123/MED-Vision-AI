
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

FEATURE_DIR = BASE_DIR / "features"
CHECKPOINT_DIR = BASE_DIR / "checkpoints"
RESULT_DIR = BASE_DIR / "results"

CHECKPOINT_FILE = (
    CHECKPOINT_DIR / "best_medclip_classifier.pth"
)

CALIBRATION_FILE = (
    FEATURE_DIR / "calibration_medclip_classification.pt"
)

TEST_FILE = (
    FEATURE_DIR / "test_medclip_classification.pt"
)

JSON_FILE = (
    RESULT_DIR / "medclip_conformal_results.json"
)

CSV_FILE = (
    RESULT_DIR / "medclip_conformal_results.csv"
)

RESULT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cpu")

TARGET_COVERAGES = [0.90, 0.95]

CLASS_NAMES = ["NORMAL", "PNEUMONIA"]

METHODS = [
    "LAC",
    "APS",
    "Randomized_APS"
]

SEED = 42

ECE_BINS = 15

# Keep False for calibration-only analysis.
# Enable later for exploratory test evaluation.

RUN_EXPLORATORY_TEST = False

torch.set_num_threads(4)
torch.manual_seed(SEED)
np.random.seed(SEED)


# ============================================================
# MEDCLIP CLASSIFIER
# ============================================================

class MedCLIPClassifier(nn.Module):

    def __init__(
        self,
        input_dim,
        hidden_dim_1,
        hidden_dim_2,
        num_classes,
        dropout
    ):

        super().__init__()

        self.classifier = nn.Sequential(

            nn.Linear(input_dim, hidden_dim_1),

            nn.LayerNorm(hidden_dim_1),

            nn.ReLU(),

            nn.Dropout(dropout),

            nn.Linear(hidden_dim_1, hidden_dim_2),

            nn.LayerNorm(hidden_dim_2),

            nn.ReLU(),

            nn.Dropout(dropout),

            nn.Linear(hidden_dim_2, num_classes)

        )

    def forward(self, x):

        return self.classifier(x)


# ============================================================
# LOAD TRAINED CLASSIFIER
# ============================================================

def load_model():

    print("\nLoading trained MedCLIP classifier...")

    checkpoint = torch.load(
        CHECKPOINT_FILE,
        map_location=DEVICE,
        weights_only=True
    )

    model = MedCLIPClassifier(

        input_dim=checkpoint["input_dim"],

        hidden_dim_1=checkpoint["hidden_dim_1"],

        hidden_dim_2=checkpoint["hidden_dim_2"],

        num_classes=checkpoint["num_classes"],

        dropout=checkpoint["dropout"]

    ).to(DEVICE)

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    model.eval()

    if list(checkpoint["class_names"]) != CLASS_NAMES:

        raise ValueError("Unexpected checkpoint class order.")

    print("Checkpoint loaded successfully.")

    print("Best epoch:", checkpoint["epoch"])

    print("Class names:", checkpoint["class_names"])

    print("Model architecture:")

    print(model)

    return model, checkpoint


# ============================================================
# LOAD FEATURES
# ============================================================

def load_features(file_path, expected_split, expected_count):

    if not file_path.exists():

        raise FileNotFoundError(file_path)

    data = torch.load(
        file_path,
        map_location=DEVICE,
        weights_only=True
    )

    features = data["image_features"].float()

    labels = data["labels"].long()

    if features.shape != (expected_count, 512):

        raise ValueError(
            f"Unexpected feature shape: {features.shape}"
        )

    if labels.shape != (expected_count,):

        raise ValueError("Invalid label shape.")

    if data["split"] != expected_split:

        raise ValueError("Incorrect dataset split.")

    if list(data["class_names"]) != CLASS_NAMES:

        raise ValueError("Incorrect class order.")

    if not torch.isfinite(features).all():

        raise ValueError("Invalid feature values.")

    if not torch.all((labels >= 0) & (labels < 2)):

        raise ValueError("Invalid labels.")

    if len(data["patient_ids"]) != expected_count:

        raise ValueError("Patient ID count mismatch.")

    print("\nLoaded:", file_path.name)

    print("Feature shape:", features.shape)

    print("Label shape:", labels.shape)

    for index, name in enumerate(CLASS_NAMES):

        print(
            name,
            (labels == index).sum().item()
        )

    return features, labels, data


# ============================================================
# PREDICT PROBABILITIES
# ============================================================

def predict_probabilities(model, features):

    with torch.inference_mode():

        logits = model(features.to(DEVICE))

        probabilities = torch.softmax(
            logits.double(),
            dim=1
        )

    if not torch.isfinite(probabilities).all():

        raise ValueError("Invalid predicted probabilities.")

    return probabilities.cpu().numpy()


# ============================================================
# EXPECTED CALIBRATION ERROR
# ============================================================

def calculate_ece(probabilities, labels):

    confidence = probabilities.max(axis=1)

    predictions = probabilities.argmax(axis=1)

    correctness = (predictions == labels).astype(float)

    boundaries = np.linspace(
        0.0,
        1.0,
        ECE_BINS + 1
    )

    ece = 0.0

    for index in range(ECE_BINS):

        lower = boundaries[index]

        upper = boundaries[index + 1]

        if index == ECE_BINS - 1:

            mask = (
                (confidence >= lower)
                & (confidence <= upper)
            )

        else:

            mask = (
                (confidence >= lower)
                & (confidence < upper)
            )

        if np.any(mask):

            bin_accuracy = correctness[mask].mean()

            bin_confidence = confidence[mask].mean()

            bin_weight = mask.mean()

            ece += bin_weight * abs(
                bin_accuracy - bin_confidence
            )

    return float(ece)


# ============================================================
# CLASSIFICATION METRICS
# ============================================================

def classification_metrics(probabilities, labels):

    predictions = probabilities.argmax(axis=1)

    positive_probabilities = probabilities[:, 1]

    cm = confusion_matrix(
        labels,
        predictions,
        labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()

    brier_score = np.mean(
        (positive_probabilities - labels) ** 2
    )

    metrics = {

        "accuracy": float(
            accuracy_score(labels, predictions)
        ),

        "balanced_accuracy": float(
            balanced_accuracy_score(labels, predictions)
        ),

        "precision": float(
            precision_score(
                labels,
                predictions,
                zero_division=0
            )
        ),

        "recall": float(
            recall_score(
                labels,
                predictions,
                zero_division=0
            )
        ),

        "specificity": float(
            tn / (tn + fp)
        ),

        "f1_score": float(
            f1_score(
                labels,
                predictions,
                zero_division=0
            )
        ),

        "auroc": float(
            roc_auc_score(
                labels,
                positive_probabilities
            )
        ),

        "ece_15_bins": calculate_ece(
            probabilities,
            labels
        ),

        "brier_score": float(brier_score),

        "mean_max_probability": float(
            probabilities.max(axis=1).mean()
        ),

        "confusion_matrix": cm.tolist()

    }

    return metrics


# ============================================================
# LAC NONCONFORMITY SCORES
# ============================================================

def lac_scores(probabilities):

    return 1.0 - probabilities


# ============================================================
# APS NONCONFORMITY SCORES
# ============================================================

def aps_scores(
    probabilities,
    randomized=False,
    seed=42
):

    sorted_indices = np.argsort(
        -probabilities,
        axis=1,
        kind="stable"
    )

    sorted_probabilities = np.take_along_axis(
        probabilities,
        sorted_indices,
        axis=1
    )

    cumulative = np.cumsum(
        sorted_probabilities,
        axis=1
    )

    # Avoid floating-point artifacts near 1.

    cumulative[:, -1] = 1.0

    if randomized:

        rng = np.random.default_rng(seed)

        uniform = rng.random(
            (len(probabilities), 1)
        )

        previous_cumulative = np.concatenate(

            [

                np.zeros(
                    (len(probabilities), 1)
                ),

                cumulative[:, :-1]

            ],

            axis=1

        )

        sorted_scores = (
            previous_cumulative
            + uniform * sorted_probabilities
        )

    else:

        sorted_scores = cumulative

    sorted_scores = np.clip(
        sorted_scores,
        0.0,
        1.0
    )

    scores = np.zeros_like(probabilities)

    np.put_along_axis(
        scores,
        sorted_indices,
        sorted_scores,
        axis=1
    )

    return scores


# ============================================================
# SELECT CONFORMAL METHOD
# ============================================================

def calculate_scores(
    probabilities,
    method,
    seed
):

    if method == "LAC":

        return lac_scores(probabilities)

    if method == "APS":

        return aps_scores(
            probabilities,
            randomized=False
        )

    if method == "Randomized_APS":

        return aps_scores(
            probabilities,
            randomized=True,
            seed=seed
        )

    raise ValueError(
        f"Unknown conformal method: {method}"
    )


# ============================================================
# FINITE-SAMPLE CONFORMAL QUANTILE
# ============================================================

def conformal_quantile(scores, target_coverage):

    n = len(scores)

    rank = math.ceil(
        (n + 1) * target_coverage
    )

    if rank > n:

        # All supported scores are bounded by 1.

        return 1.0

    sorted_scores = np.sort(scores)

    return float(
        sorted_scores[rank - 1]
    )


# ============================================================
# PREDICTION SET METRICS
# ============================================================

def evaluate_prediction_sets(
    prediction_sets,
    labels
):

    n = len(labels)

    true_label_in_set = prediction_sets[
        np.arange(n),
        labels
    ]

    set_sizes = prediction_sets.sum(axis=1)

    coverage = true_label_in_set.mean()

    empty_sets = int(
        np.sum(set_sizes == 0)
    )

    singleton_sets = int(
        np.sum(set_sizes == 1)
    )

    both_class_sets = int(
        np.sum(set_sizes == 2)
    )

    normal_mask = labels == 0

    pneumonia_mask = labels == 1

    singleton_mask = set_sizes == 1

    if singleton_sets > 0:

        singleton_accuracy = float(
            true_label_in_set[singleton_mask].mean()
        )

    else:

        singleton_accuracy = None

    return {

        "samples": n,

        "empirical_coverage": float(coverage),

        "average_set_size": float(
            set_sizes.mean()
        ),

        "empty_sets": empty_sets,

        "singleton_sets": singleton_sets,

        "both_class_sets": both_class_sets,

        "empty_set_rate": float(
            empty_sets / n
        ),

        "singleton_rate": float(
            singleton_sets / n
        ),

        "both_class_rate": float(
            both_class_sets / n
        ),

        "singleton_accuracy": singleton_accuracy,

        "normal_coverage": float(
            true_label_in_set[normal_mask].mean()
        ),

        "pneumonia_coverage": float(
            true_label_in_set[pneumonia_mask].mean()
        )

    }


# ============================================================
# PRINT CONFORMAL RESULTS
# ============================================================

def print_conformal_results(result):

    print("\nMethod:", result["method"])

    print("Split:", result["split"])

    print(
        "Target coverage:",
        f"{result['target_coverage'] * 100:.2f}%"
    )

    print(
        "Threshold:",
        f"{result['threshold']:.12f}"
    )

    print(
        "Empirical coverage:",
        f"{result['empirical_coverage'] * 100:.4f}%"
    )

    print(
        "Average set size:",
        f"{result['average_set_size']:.4f}"
    )

    print("Empty sets:", result["empty_sets"])

    print("Singleton sets:", result["singleton_sets"])

    print("Both-class sets:", result["both_class_sets"])

    print(
        "NORMAL coverage:",
        f"{result['normal_coverage'] * 100:.4f}%"
    )

    print(
        "PNEUMONIA coverage:",
        f"{result['pneumonia_coverage'] * 100:.4f}%"
    )

    print("-" * 60)


# ============================================================
# MAIN FUNCTION
# ============================================================

def main():

    print("=" * 60)

    print("MEDCLIP CONFORMAL PREDICTION")

    print("=" * 60)

    print("Device:", DEVICE)

    print("Methods:", METHODS)

    print("Target coverages:", TARGET_COVERAGES)

    # --------------------------------------------------------
    # LOAD MODEL
    # --------------------------------------------------------

    model, checkpoint = load_model()

    # --------------------------------------------------------
    # LOAD CALIBRATION FEATURES
    # --------------------------------------------------------

    calibration_features, calibration_labels, calibration_data = (
        load_features(
            CALIBRATION_FILE,
            "calibration",
            713
        )
    )

    if (
        calibration_data["preprocessing"]
        != checkpoint["preprocessing"]
    ):

        raise ValueError(
            "Calibration preprocessing does not match training."
        )

    calibration_labels = calibration_labels.numpy()

    calibration_probabilities = predict_probabilities(
        model,
        calibration_features
    )

    calibration_metrics = classification_metrics(
        calibration_probabilities,
        calibration_labels
    )

    print("\n" + "=" * 60)

    print("CALIBRATION CLASSIFICATION METRICS")

    print("=" * 60)

    print(
        json.dumps(
            calibration_metrics,
            indent=4
        )
    )

    # --------------------------------------------------------
    # OPTIONAL EXPLORATORY TEST EVALUATION
    # --------------------------------------------------------

    test_metrics = None

    if RUN_EXPLORATORY_TEST:

        test_features, test_labels, test_data = load_features(
            TEST_FILE,
            "test",
            618
        )

        if (
            test_data["preprocessing"]
            != checkpoint["preprocessing"]
        ):

            raise ValueError(
                "Test preprocessing does not match training."
            )

        overlap = set(
            calibration_data["patient_ids"]
        ).intersection(
            test_data["patient_ids"]
        )

        print(
            "\nCalibration/test group overlap:",
            len(overlap)
        )

        if overlap:

            raise ValueError(
                "Calibration/test group overlap detected."
            )

        test_labels = test_labels.numpy()

        test_probabilities = predict_probabilities(
            model,
            test_features
        )

        test_metrics = classification_metrics(
            test_probabilities,
            test_labels
        )

        print("\nEXPLORATORY TEST METRICS")

        print(
            json.dumps(
                test_metrics,
                indent=4
            )
        )

    # --------------------------------------------------------
    # CONFORMAL PREDICTION
    # --------------------------------------------------------

    results = []

    for method in METHODS:

        print("\n" + "=" * 60)

        print("METHOD:", method)

        print("=" * 60)

        calibration_scores = calculate_scores(
            calibration_probabilities,
            method,
            seed=SEED
        )

        true_calibration_scores = calibration_scores[
            np.arange(len(calibration_labels)),
            calibration_labels
        ]

        print(
            "Minimum calibration score:",
            float(true_calibration_scores.min())
        )

        print(
            "Median calibration score:",
            float(np.median(true_calibration_scores))
        )

        print(
            "Maximum calibration score:",
            float(true_calibration_scores.max())
        )

        if RUN_EXPLORATORY_TEST:

            test_scores = calculate_scores(
                test_probabilities,
                method,
                seed=SEED + 1
            )

        for target_coverage in TARGET_COVERAGES:

            threshold = conformal_quantile(
                true_calibration_scores,
                target_coverage
            )

            # Include all labels whose scores are
            # less than or equal to the threshold.
            # Do not force empty sets to argmax.

            calibration_sets = (
                calibration_scores <= threshold
            )

            calibration_result = {

                "method": method,

                "split": "calibration",

                "target_coverage": target_coverage,

                "threshold": threshold

            }

            calibration_result.update(

                evaluate_prediction_sets(
                    calibration_sets,
                    calibration_labels
                )

            )

            results.append(calibration_result)

            print_conformal_results(
                calibration_result
            )

            # Apply calibration threshold unchanged
            # to the optional exploratory test set.

            if RUN_EXPLORATORY_TEST:

                test_sets = (
                    test_scores <= threshold
                )

                test_result = {

                    "method": method,

                    "split": "test_exploratory",

                    "target_coverage": target_coverage,

                    "threshold": threshold

                }

                test_result.update(

                    evaluate_prediction_sets(
                        test_sets,
                        test_labels
                    )

                )

                results.append(test_result)

                print_conformal_results(
                    test_result
                )

    # --------------------------------------------------------
    # SAVE JSON RESULTS
    # --------------------------------------------------------

    final_results = {

        "model": "MedCLIP-ViT + MLP",

        "checkpoint_epoch": checkpoint["epoch"],

        "class_names": CLASS_NAMES,

        "calibration_samples": len(calibration_labels),

        "target_coverages": TARGET_COVERAGES,

        "random_seed": SEED,

        "test_evaluation_enabled": RUN_EXPLORATORY_TEST,

        "calibration_classification_metrics": (
            calibration_metrics
        ),

        "test_classification_metrics": test_metrics,

        "conformal_results": results

    }

    with open(
        JSON_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            final_results,
            file,
            indent=4,
            allow_nan=False
        )

    # --------------------------------------------------------
    # SAVE CSV RESULTS
    # --------------------------------------------------------

    with open(
        CSV_FILE,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(results[0].keys())
        )

        writer.writeheader()

        writer.writerows(results)

    print("\n" + "=" * 60)

    print("MEDCLIP CONFORMAL PREDICTION COMPLETED")

    print("=" * 60)

    print("JSON results:", JSON_FILE)

    print("CSV results:", CSV_FILE)

    if not RUN_EXPLORATORY_TEST:

        print("\nTest evaluation skipped.")

        print(
            "Calibration coverage is an in-sample diagnostic."
        )


if __name__ == "__main__":

    main()
