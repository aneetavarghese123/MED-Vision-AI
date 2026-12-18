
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


# ==============================================
# CONFIGURATION
# ==============================================

BASE_DIR = Path(__file__).resolve().parent

FEATURE_DIR = BASE_DIR / "features"
CHECKPOINT_DIR = BASE_DIR / "checkpoints"
RESULT_DIR = BASE_DIR / "results"

RESULT_DIR.mkdir(parents=True, exist_ok=True)

CHECKPOINT_FILE = (
    CHECKPOINT_DIR / "best_biomedclip_classifier.pth"
)

CALIBRATION_FILE = (
    FEATURE_DIR / "calibration_biomedclip_classification.pt"
)

TEST_FILE = (
    FEATURE_DIR / "test_biomedclip_classification.pt"
)

OUTPUT_FILE = (
    RESULT_DIR / "biomedclip_conformal_results.json"
)

DEVICE = torch.device("cpu")
torch.set_num_threads(4)

CLASS_NAMES = ["NORMAL", "PNEUMONIA"]


# ==============================================
# CLASSIFIER
# ==============================================

class BioMedCLIPClassifier(nn.Module):

    def __init__(self, input_dim=512, hidden_dim=128):

        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, 2)
        )

    def forward(self, x):
        return self.network(x)


# ==============================================
# LOAD DATA
# ==============================================

def load_features(path):

    data = torch.load(
        path,
        map_location="cpu",
        weights_only=True
    )

    features = data["image_features"].float()
    labels = data["labels"].long()

    return features, labels


def load_model():

    checkpoint = torch.load(
        CHECKPOINT_FILE,
        map_location="cpu",
        weights_only=True
    )

    model = BioMedCLIPClassifier(
        input_dim=checkpoint["input_dim"],
        hidden_dim=checkpoint["hidden_dim"]
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.to(DEVICE)
    model.eval()

    return model


# ==============================================
# PROBABILITIES
# ==============================================

def get_probabilities(model, features):

    with torch.inference_mode():

        logits = model(features.to(DEVICE))

        probabilities = torch.softmax(
            logits,
            dim=1
        )

    return probabilities.cpu().numpy()


# ==============================================
# SPLIT CONFORMAL
# ==============================================

def conformal_quantile(scores, alpha):

    n = len(scores)

    level = math.ceil(
        (n + 1) * (1 - alpha)
    ) / n

    if level > 1:
        return 1.0

    sorted_scores = np.sort(scores)

    index = math.ceil(
        (n + 1) * (1 - alpha)
    ) - 1

    index = min(max(index, 0), n - 1)

    return float(sorted_scores[index])


def evaluate_conformal(
    calibration_probs,
    calibration_labels,
    test_probs,
    test_labels,
    alpha
):

    # Nonconformity = 1 - probability
    # assigned to the true class.
    calibration_scores = (
        1 - calibration_probs[
            np.arange(len(calibration_labels)),
            calibration_labels
        ]
    )

    threshold = conformal_quantile(
        calibration_scores,
        alpha
    )

    # Include each class whose nonconformity
    # score is below the calibrated threshold.
    prediction_sets = (
        (1 - test_probs) <= threshold
    )

    # Ensure no empty sets: this is a conservative
    # enlargement of the original conformal sets.
    empty_rows = ~prediction_sets.any(axis=1)

    prediction_sets[
        empty_rows,
        np.argmax(test_probs[empty_rows], axis=1)
    ] = True

    covered = prediction_sets[
        np.arange(len(test_labels)),
        test_labels
    ]

    set_sizes = prediction_sets.sum(axis=1)

    return {
        "target_coverage": float(1 - alpha),
        "empirical_coverage": float(
            np.mean(covered)
        ),
        "average_set_size": float(
            np.mean(set_sizes)
        ),
        "singleton_rate": float(
            np.mean(set_sizes == 1)
        ),
        "two_class_rate": float(
            np.mean(set_sizes == 2)
        ),
        "threshold": threshold,
        "normal_coverage": float(
            np.mean(covered[test_labels == 0])
        ),
        "pneumonia_coverage": float(
            np.mean(covered[test_labels == 1])
        )
    }


# ==============================================
# MAIN
# ==============================================

def main():

    print("=" * 60)
    print("BIOMEDCLIP SPLIT CONFORMAL PREDICTION")
    print("=" * 60)

    model = load_model()

    cal_features, cal_labels = load_features(
        CALIBRATION_FILE
    )

    test_features, test_labels = load_features(
        TEST_FILE
    )

    print("\nCalibration images:", len(cal_labels))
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

    predictions = np.argmax(
        test_probs,
        axis=1
    )

    # Test evaluation: execute only after the
    # model and conformal method are finalized.
    metrics = {
        "accuracy": float(
            accuracy_score(test_y, predictions)
        ),
        "precision": float(
            precision_score(
                test_y, predictions, zero_division=0
            )
        ),
        "recall": float(
            recall_score(
                test_y, predictions, zero_division=0
            )
        ),
        "f1": float(
            f1_score(
                test_y, predictions, zero_division=0
            )
        ),
        "auroc": float(
            roc_auc_score(test_y, test_probs[:, 1])
        ),
        "confusion_matrix": confusion_matrix(
            test_y,
            predictions,
            labels=[0, 1]
        ).tolist()
    }

    print("\nFINAL TEST CLASSIFICATION METRICS")

    for key, value in metrics.items():
        print(key, ":", value)

    results = {
        "model": "BioMedCLIP image-only classifier",
        "calibration_samples": len(cal_y),
        "test_samples": len(test_y),
        "test_metrics": metrics,
        "conformal": {}
    }

    for alpha in [0.10, 0.05]:

        result = evaluate_conformal(
            cal_probs,
            cal_y,
            test_probs,
            test_y,
            alpha
        )

        results["conformal"][str(alpha)] = result

        print("\n" + "-" * 45)
        print("TARGET COVERAGE:", 1 - alpha)

        for key, value in result.items():
            print(key, ":", round(value, 6))

    with open(
        OUTPUT_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            results,
            file,
            indent=4
        )

    print("\nResults saved:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
