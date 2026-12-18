
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    roc_auc_score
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
    CHECKPOINT_DIR / "best_biomedclip_classifier.pth"
)

CALIBRATION_FILE = (
    FEATURE_DIR / "calibration_biomedclip_classification.pt"
)

TEST_FILE = (
    FEATURE_DIR / "test_biomedclip_classification.pt"
)

JSON_FILE = (
    RESULT_DIR / "randomized_aps_results.json"
)

CSV_FILE = (
    RESULT_DIR / "randomized_aps_results.csv"
)

DEVICE = torch.device("cpu")
torch.set_num_threads(4)

SEED = 42
ALPHAS = [0.10, 0.05]
ECE_BINS = 15

# Keep False for calibration-only diagnostics.
# True evaluates the previously examined test set.
RUN_EXPLORATORY_TEST = False


# ============================================================
# MODEL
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
# LOAD DATA
# ============================================================

def load_features(path):

    if not path.exists():
        raise FileNotFoundError(path)

    data = torch.load(
        path,
        map_location="cpu",
        weights_only=True
    )

    features = data["image_features"].float()
    labels = data["labels"].long()

    if features.ndim != 2 or features.shape[1] != 512:
        raise ValueError("Expected 512-dimensional features.")

    if len(features) != len(labels):
        raise ValueError("Feature/label count mismatch.")

    return features, labels.numpy()


def load_model():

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

    model.eval()

    print("Loaded checkpoint epoch:", checkpoint["epoch"])

    return model


def get_probabilities(model, features):

    outputs = []

    with torch.inference_mode():

        for start in range(0, len(features), 128):

            batch = features[start:start + 128]

            logits = model(batch)

            probabilities = torch.softmax(
                logits.double(),
                dim=1
            )

            outputs.append(
                probabilities.numpy()
            )

    probabilities = np.concatenate(outputs, axis=0)

    if not np.isfinite(probabilities).all():
        raise ValueError("Invalid probabilities.")

    return probabilities


# ============================================================
# FINITE-SAMPLE QUANTILE
# ============================================================

def conformal_quantile(scores, alpha):

    n = len(scores)

    k = math.ceil((n + 1) * (1 - alpha))

    if k > n:
        return float("inf")

    return float(np.sort(scores)[k - 1])


# ============================================================
# RANDOMIZED APS
# ============================================================

def randomized_aps_scores(probabilities, uniforms):

    """
    Randomized APS score for every candidate class:

    score(class) =
        sum(probabilities of higher-ranked classes)
        + U * probability(class)

    U is Uniform(0, 1).

    The same U is used for all candidate classes
    within a given image.
    """

    order = np.argsort(
        -probabilities,
        axis=1,
        kind="stable"
    )

    sorted_probs = np.take_along_axis(
        probabilities,
        order,
        axis=1
    )

    cumulative = np.cumsum(
        sorted_probs,
        axis=1,
        dtype=np.float64
    )

    previous = cumulative - sorted_probs

    sorted_scores = (
        previous
        + uniforms[:, None] * sorted_probs
    )

    scores = np.empty_like(
        probabilities,
        dtype=np.float64
    )

    np.put_along_axis(
        scores,
        order,
        sorted_scores,
        axis=1
    )

    return scores


# ============================================================
# PREDICTION SET METRICS
# ============================================================

def evaluate_sets(sets, labels):

    n = len(labels)

    covered = sets[
        np.arange(n),
        labels
    ]

    sizes = sets.sum(axis=1)

    result = {
        "empirical_coverage": float(covered.mean()),
        "average_set_size": float(sizes.mean()),
        "empty_set_count": int(np.sum(sizes == 0)),
        "singleton_count": int(np.sum(sizes == 1)),
        "two_class_count": int(np.sum(sizes == 2)),
        "empty_set_rate": float(np.mean(sizes == 0)),
        "singleton_rate": float(np.mean(sizes == 1)),
        "two_class_rate": float(np.mean(sizes == 2))
    }

    for class_id, name in [
        (0, "normal"),
        (1, "pneumonia")
    ]:

        mask = labels == class_id

        result[name + "_coverage"] = float(
            covered[mask].mean()
        )

    return result


# ============================================================
# EXPECTED CALIBRATION ERROR
# ============================================================

def calculate_ece(probabilities, labels, bins=15):

    predictions = probabilities.argmax(axis=1)

    confidences = probabilities.max(axis=1)

    correct = (predictions == labels).astype(float)

    edges = np.linspace(0.0, 1.0, bins + 1)

    ece = 0.0

    for i in range(bins):

        if i == bins - 1:
            mask = (
                (confidences >= edges[i])
                & (confidences <= edges[i + 1])
            )
        else:
            mask = (
                (confidences >= edges[i])
                & (confidences < edges[i + 1])
            )

        if not np.any(mask):
            continue

        bin_accuracy = correct[mask].mean()
        bin_confidence = confidences[mask].mean()

        ece += (
            mask.mean()
            * abs(bin_accuracy - bin_confidence)
        )

    return float(ece)


# ============================================================
# DATASET DIAGNOSTICS
# ============================================================

def dataset_diagnostics(probabilities, labels):

    predictions = probabilities.argmax(axis=1)

    return {
        "accuracy": float(
            accuracy_score(labels, predictions)
        ),
        "auroc": float(
            roc_auc_score(
                labels,
                probabilities[:, 1]
            )
        ),
        "ece_15_bins": calculate_ece(
            probabilities,
            labels,
            ECE_BINS
        ),
        "brier_score": float(
            brier_score_loss(
                labels,
                probabilities[:, 1]
            )
        ),
        "mean_max_probability": float(
            probabilities.max(axis=1).mean()
        )
    }


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 65)
    print("RANDOMIZED APS CONFORMAL PREDICTION")
    print("=" * 65)

    model = load_model()

    cal_features, cal_labels = load_features(
        CALIBRATION_FILE
    )

    cal_probs = get_probabilities(
        model,
        cal_features
    )

    print("\nCalibration images:", len(cal_labels))

    print("\nCALIBRATION PROBABILITY DIAGNOSTICS")

    cal_diagnostics = dataset_diagnostics(
        cal_probs,
        cal_labels
    )

    for key, value in cal_diagnostics.items():
        print(f"{key}: {value:.6f}")

    # Separate deterministic random streams.
    cal_rng = np.random.default_rng(SEED)
    cal_uniforms = cal_rng.uniform(
        0.0,
        1.0,
        len(cal_labels)
    )

    cal_scores_all = randomized_aps_scores(
        cal_probs,
        cal_uniforms
    )

    cal_true_scores = cal_scores_all[
        np.arange(len(cal_labels)),
        cal_labels
    ]

    print("\nCALIBRATION SCORE DIAGNOSTICS")

    print(
        "Minimum score:",
        repr(float(cal_true_scores.min()))
    )

    print(
        "Median score:",
        repr(float(np.median(cal_true_scores)))
    )

    print(
        "Maximum score:",
        repr(float(cal_true_scores.max()))
    )

    results = {
        "method": "Randomized APS",
        "seed": SEED,
        "evaluation_type": (
            "Calibration diagnostics; optional "
            "exploratory test evaluation"
        ),
        "calibration_samples": len(cal_labels),
        "calibration_diagnostics": cal_diagnostics,
        "results": []
    }

    rows = []

    if RUN_EXPLORATORY_TEST:

        test_features, test_labels = load_features(
            TEST_FILE
        )

        test_probs = get_probabilities(
            model,
            test_features
        )

        test_rng = np.random.default_rng(SEED + 1)

        test_uniforms = test_rng.uniform(
            0.0,
            1.0,
            len(test_labels)
        )

        test_scores_all = randomized_aps_scores(
            test_probs,
            test_uniforms
        )

        print("\nExploratory test images:", len(test_labels))

        results["test_diagnostics"] = (
            dataset_diagnostics(
                test_probs,
                test_labels
            )
        )

    for alpha in ALPHAS:

        threshold = conformal_quantile(
            cal_true_scores,
            alpha
        )

        print("\n" + "-" * 50)
        print("Target coverage:", 1 - alpha)
        print("Full-precision threshold:", repr(threshold))

        # In-sample calibration set diagnostics.
        calibration_sets = (
            cal_scores_all <= threshold
        )

        calibration_metrics = evaluate_sets(
            calibration_sets,
            cal_labels
        )

        print("\nCalibration set metrics:")

        for key, value in calibration_metrics.items():
            print(key, ":", value)

        record = {
            "method": "Randomized APS",
            "alpha": float(alpha),
            "target_coverage": float(1 - alpha),
            "threshold": float(threshold),
            "calibration": calibration_metrics
        }

        csv_record = {
            "method": "Randomized APS",
            "alpha": float(alpha),
            "target_coverage": float(1 - alpha),
            "threshold": float(threshold)
        }

        for key, value in calibration_metrics.items():
            csv_record["calibration_" + key] = value

        if RUN_EXPLORATORY_TEST:

            test_sets = (
                test_scores_all <= threshold
            )

            test_metrics = evaluate_sets(
                test_sets,
                test_labels
            )

            record["exploratory_test"] = test_metrics

            print("\nExploratory test metrics:")

            for key, value in test_metrics.items():
                print(key, ":", value)

            for key, value in test_metrics.items():
                csv_record["test_" + key] = value

        results["results"].append(record)
        rows.append(csv_record)

    with open(
        JSON_FILE,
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
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)

    print("\n" + "=" * 65)
    print("RANDOMIZED APS EXPERIMENT COMPLETED")
    print("=" * 65)

    print("\nJSON saved:", JSON_FILE)
    print("CSV saved:", CSV_FILE)

    if not RUN_EXPLORATORY_TEST:
        print(
            "\nTest evaluation was skipped "
            "to avoid further test-set reuse."
        )

if __name__ == "__main__":
    main()
