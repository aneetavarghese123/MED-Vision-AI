
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from sklearn.metrics import (
    accuracy_score,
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

RESULT_DIR.mkdir(parents=True, exist_ok=True)

CHECKPOINT_FILE = (
    CHECKPOINT_DIR
    / "best_biomedclip_classifier.pth"
)

CALIBRATION_FILE = (
    FEATURE_DIR
    / "calibration_biomedclip_classification.pt"
)

TEST_FILE = (
    FEATURE_DIR
    / "test_biomedclip_classification.pt"
)

RESULT_FILE = (
    RESULT_DIR
    / "biomedclip_aps_conformal_results.json"
)

CSV_FILE = (
    RESULT_DIR
    / "biomedclip_aps_conformal_results.csv"
)

DEVICE = torch.device("cpu")

torch.set_num_threads(4)

CLASS_NAMES = [
    "NORMAL",
    "PNEUMONIA"
]

ALPHAS = [0.10, 0.05]


# ============================================================
# CLASSIFIER
# ============================================================

class BioMedCLIPClassifier(nn.Module):

    def __init__(
        self,
        input_dim=512,
        hidden_dim=128,
        num_classes=2
    ):

        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, num_classes)
        )

    def forward(self, x):

        return self.network(x)


# ============================================================
# LOAD FEATURES
# ============================================================

def load_features(file_path):

    if not file_path.exists():
        raise FileNotFoundError(
            f"Missing feature file: {file_path}"
        )

    data = torch.load(
        file_path,
        map_location="cpu",
        weights_only=True
    )

    features = data["image_features"].float()
    labels = data["labels"].long()

    if len(features) != len(labels):
        raise ValueError(
            "Feature and label counts do not match."
        )

    if features.shape[1] != 512:
        raise ValueError(
            "Expected 512-dimensional features."
        )

    return features, labels


# ============================================================
# LOAD TRAINED CLASSIFIER
# ============================================================

def load_model():

    if not CHECKPOINT_FILE.exists():
        raise FileNotFoundError(
            f"Checkpoint missing: {CHECKPOINT_FILE}"
        )

    checkpoint = torch.load(
        CHECKPOINT_FILE,
        map_location="cpu",
        weights_only=True
    )

    model = BioMedCLIPClassifier(
        input_dim=checkpoint["input_dim"],
        hidden_dim=checkpoint["hidden_dim"],
        num_classes=checkpoint["num_classes"]
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.to(DEVICE)
    model.eval()

    print(
        "Loaded checkpoint epoch:",
        checkpoint["epoch"]
    )

    return model


# ============================================================
# PREDICT PROBABILITIES
# ============================================================

def get_probabilities(model, features):

    all_probs = []

    model.eval()

    with torch.inference_mode():

        for start in range(0, len(features), 128):

            batch = features[start:start + 128]

            logits = model(batch.to(DEVICE))

            probs = torch.softmax(
                logits,
                dim=1
            )

            all_probs.append(
                probs.cpu().numpy()
            )

    return np.concatenate(
        all_probs,
        axis=0
    )


# ============================================================
# FINITE-SAMPLE CONFORMAL QUANTILE
# ============================================================

def conformal_quantile(scores, alpha):

    n = len(scores)

    k = math.ceil(
        (n + 1) * (1 - alpha)
    )

    if k > n:
        return float("inf")

    sorted_scores = np.sort(scores)

    return float(sorted_scores[k - 1])


# ============================================================
# LAC CONFORMAL
# ============================================================

def lac_calibration_scores(
    probabilities,
    labels
):

    indices = np.arange(len(labels))

    true_probs = probabilities[
        indices,
        labels
    ]

    return 1.0 - true_probs


def lac_prediction_sets(
    probabilities,
    threshold
):

    scores = 1.0 - probabilities

    prediction_sets = (
        scores <= threshold
    )

    return prediction_sets


# ============================================================
# APS CONFORMAL
# ============================================================

def aps_all_class_scores(probabilities):

    """
    Deterministic APS nonconformity score:

    For each candidate class, sum the probabilities
    of all classes ranked at least as high as that
    candidate.

    This is a nonrandomized APS variant.
    Ties are handled using stable sorting.
    """

    n, num_classes = probabilities.shape

    sorted_indices = np.argsort(
        -probabilities,
        axis=1,
        kind="stable"
    )

    sorted_probs = np.take_along_axis(
        probabilities,
        sorted_indices,
        axis=1
    )

    cumulative_probs = np.cumsum(
        sorted_probs,
        axis=1
    )

    scores = np.empty_like(
        probabilities,
        dtype=np.float64
    )

    np.put_along_axis(
        scores,
        sorted_indices,
        cumulative_probs,
        axis=1
    )

    return scores


def aps_calibration_scores(
    probabilities,
    labels
):

    all_scores = aps_all_class_scores(
        probabilities
    )

    return all_scores[
        np.arange(len(labels)),
        labels
    ]


def aps_prediction_sets(
    probabilities,
    threshold
):

    scores = aps_all_class_scores(
        probabilities
    )

    # Nonrandomized APS: include candidates whose
    # cumulative probability score is <= threshold.
    # Empty sets are possible and are retained.
    return scores <= threshold


# ============================================================
# EVALUATE PREDICTION SETS
# ============================================================

def evaluate_sets(
    prediction_sets,
    labels
):

    n = len(labels)

    covered = prediction_sets[
        np.arange(n),
        labels
    ]

    set_sizes = prediction_sets.sum(
        axis=1
    )

    result = {
        "empirical_coverage": float(
            np.mean(covered)
        ),
        "average_set_size": float(
            np.mean(set_sizes)
        ),
        "empty_set_rate": float(
            np.mean(set_sizes == 0)
        ),
        "singleton_rate": float(
            np.mean(set_sizes == 1)
        ),
        "two_class_rate": float(
            np.mean(set_sizes == 2)
        ),
        "empty_set_count": int(
            np.sum(set_sizes == 0)
        ),
        "singleton_count": int(
            np.sum(set_sizes == 1)
        ),
        "two_class_count": int(
            np.sum(set_sizes == 2)
        )
    }

    for class_id, class_name in enumerate(
        CLASS_NAMES
    ):

        mask = labels == class_id

        result[
            class_name.lower() + "_coverage"
        ] = float(
            np.mean(covered[mask])
        )

    return result


# ============================================================
# CLASSIFICATION METRICS
# ============================================================

def classification_metrics(
    probabilities,
    labels
):

    predictions = np.argmax(
        probabilities,
        axis=1
    )

    return {
        "accuracy": float(
            accuracy_score(labels, predictions)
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
        "f1": float(
            f1_score(
                labels,
                predictions,
                zero_division=0
            )
        ),
        "auroc": float(
            roc_auc_score(
                labels,
                probabilities[:, 1]
            )
        ),
        "confusion_matrix": (
            confusion_matrix(
                labels,
                predictions,
                labels=[0, 1]
            ).tolist()
        )
    }


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 65)
    print("BIOMEDCLIP LAC VS APS CONFORMAL PREDICTION")
    print("=" * 65)

    print("\nLoading trained classifier...")

    model = load_model()

    print("\nLoading calibration features...")

    cal_features, cal_labels = load_features(
        CALIBRATION_FILE
    )

    print("Calibration images:", len(cal_labels))

    print("\nLoading test features...")

    test_features, test_labels = load_features(
        TEST_FILE
    )

    print("Test images:", len(test_labels))

    cal_probs = get_probabilities(
        model,
        cal_features
    )

    test_probs = get_probabilities(
        model,
        test_features
    )

    cal_y = cal_labels.numpy()
    test_y = test_labels.numpy()

    test_metrics = classification_metrics(
        test_probs,
        test_y
    )

    print("\nTEST CLASSIFICATION METRICS")
    print("-" * 50)

    for key, value in test_metrics.items():

        print(key, ":", value)

    results = {
        "model": (
            "Frozen BioMedCLIP + trained MLP"
        ),
        "evaluation_type": (
            "Exploratory reuse of previously "
            "examined test set"
        ),
        "calibration_samples": len(cal_y),
        "test_samples": len(test_y),
        "test_metrics": test_metrics,
        "conformal_results": []
    }

    csv_rows = []

    methods = {
        "LAC": (
            lac_calibration_scores,
            lac_prediction_sets
        ),
        "APS": (
            aps_calibration_scores,
            aps_prediction_sets
        )
    }

    for method_name, (
        score_function,
        set_function
    ) in methods.items():

        print("\n" + "=" * 60)
        print("METHOD:", method_name)
        print("=" * 60)

        calibration_scores = score_function(
            cal_probs,
            cal_y
        )

        for alpha in ALPHAS:

            threshold = conformal_quantile(
                calibration_scores,
                alpha
            )

            prediction_sets = set_function(
                test_probs,
                threshold
            )

            metrics = evaluate_sets(
                prediction_sets,
                test_y
            )

            result = {
                "method": method_name,
                "alpha": float(alpha),
                "target_coverage": float(
                    1 - alpha
                ),
                "threshold": float(threshold),
                **metrics
            }

            results[
                "conformal_results"
            ].append(result)

            csv_rows.append(result)

            print("\nTarget coverage:", 1 - alpha)
            print("Threshold:", round(threshold, 6))

            for key, value in metrics.items():

                if isinstance(value, float):
                    print(
                        f"{key}: {value:.6f}"
                    )
                else:
                    print(
                        f"{key}: {value}"
                    )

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

    with open(
        CSV_FILE,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(csv_rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(csv_rows)

    print("\n" + "=" * 65)
    print("CONFORMAL COMPARISON COMPLETED")
    print("=" * 65)

    print("\nJSON saved:", RESULT_FILE)
    print("CSV saved:", CSV_FILE)

    print(
        "\nNOTE: Test-set comparisons are exploratory."
    )


if __name__ == "__main__":
    main()
