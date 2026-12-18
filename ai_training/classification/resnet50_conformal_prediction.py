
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

PROJECT_ROOT = Path(__file__).resolve().parents[2]

BASE_DIR = PROJECT_ROOT / "ai_training" / "classification"

FEATURE_DIR = BASE_DIR / "features"

CHECKPOINT_DIR = BASE_DIR / "checkpoints"

RESULT_DIR = BASE_DIR / "results"

RESULT_DIR.mkdir(parents=True, exist_ok=True)

CHECKPOINT_FILE = (
    CHECKPOINT_DIR / "best_resnet50_classifier.pth"
)

JSON_FILE = (
    RESULT_DIR / "resnet50_conformal_results.json"
)

CSV_FILE = (
    RESULT_DIR / "resnet50_conformal_results.csv"
)

DEVICE = torch.device("cpu")

MODEL_NAME = "ResNet50-ImageNet1K-V2"

CLASS_NAMES = ["NORMAL", "PNEUMONIA"]

INPUT_DIM = 2048

TARGET_COVERAGES = [0.90, 0.95]

METHODS = [
    "LAC",
    "APS",
    "Randomized_APS"
]

RUN_EXPLORATORY_TEST = False

BATCH_SIZE = 64

SEED = 42

torch.manual_seed(SEED)

torch.set_num_threads(4)


# ============================================================
# CLASSIFIER ARCHITECTURE
# ============================================================

class ResNet50Classifier(nn.Module):

    def __init__(
        self,
        input_dim,
        hidden_dim,
        num_classes,
        dropout
    ):

        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(input_dim, hidden_dim),

            nn.ReLU(),

            nn.Dropout(dropout),

            nn.Linear(hidden_dim, num_classes)

        )

    def forward(self, x):

        return self.network(x)


# ============================================================
# LOAD CHECKPOINT
# ============================================================

def load_model():

    print("\nLoading ResNet50 classifier...")

    checkpoint = torch.load(

        CHECKPOINT_FILE,

        map_location="cpu",

        weights_only=True

    )

    if checkpoint["input_dim"] != INPUT_DIM:

        raise ValueError("Incorrect input dimension.")

    if checkpoint["hidden_dim"] != 128:

        raise ValueError("Incorrect hidden dimension.")

    if checkpoint["num_classes"] != 2:

        raise ValueError("Incorrect number of classes.")

    if list(checkpoint["class_names"]) != CLASS_NAMES:

        raise ValueError("Incorrect class order.")

    if checkpoint["model_name"] != MODEL_NAME:

        raise ValueError("Incorrect encoder name.")

    model = ResNet50Classifier(

        input_dim=checkpoint["input_dim"],

        hidden_dim=checkpoint["hidden_dim"],

        num_classes=checkpoint["num_classes"],

        dropout=checkpoint.get("dropout", 0.3)

    ).to(DEVICE)

    model.load_state_dict(

        checkpoint["model_state_dict"],

        strict=True

    )

    model.eval()

    print("Checkpoint loaded successfully.")

    print("Best epoch:", checkpoint["epoch"])

    print("Class names:", CLASS_NAMES)

    print("Model architecture:")

    print(model)

    return model, checkpoint


# ============================================================
# LOAD FEATURES
# ============================================================

def load_features(split, checkpoint):

    expected_counts = {

        "train": 3327,

        "validation": 713,

        "calibration": 713,

        "test": 618

    }

    file_path = (

        FEATURE_DIR

        / f"{split}_resnet50_classification.pt"

    )

    data = torch.load(

        file_path,

        map_location="cpu",

        weights_only=True

    )

    features = data["image_features"].float()

    labels = data["labels"].long()

    expected_count = expected_counts[split]

    if features.shape != (
        expected_count,
        INPUT_DIM
    ):

        raise ValueError(
            f"{split}: Incorrect feature shape."
        )

    if labels.shape != (expected_count,):

        raise ValueError(
            f"{split}: Incorrect label shape."
        )

    if not torch.isfinite(features).all():

        raise ValueError("Non-finite features detected.")

    if not torch.isin(
        labels,
        torch.tensor([0, 1])
    ).all():

        raise ValueError("Invalid class labels.")

    if data["split"] != split:

        raise ValueError("Incorrect split metadata.")

    if data["model_name"] != MODEL_NAME:

        raise ValueError("Incorrect encoder.")

    if list(data["class_names"]) != CLASS_NAMES:

        raise ValueError("Incorrect class order.")

    if data["preprocessing"] != checkpoint["preprocessing"]:

        raise ValueError("Preprocessing mismatch.")

    if len(data["patient_ids"]) != expected_count:

        raise ValueError("Group metadata count mismatch.")

    norms = features.norm(dim=1)

    if not torch.allclose(

        norms,

        torch.ones_like(norms),

        atol=1e-5

    ):

        raise ValueError("Feature normalization mismatch.")

    print("\nLoaded:", file_path.name)

    print("Feature shape:", features.shape)

    print("Label shape:", labels.shape)

    print("NORMAL:", int((labels == 0).sum()))

    print("PNEUMONIA:", int((labels == 1).sum()))

    return features, labels, set(data["patient_ids"])


# ============================================================
# VERIFY GROUP SEPARATION
# ============================================================

def verify_group_separation(groups):

    splits = list(groups.keys())

    print("\nChecking inferred patient group separation...")

    for i in range(len(splits)):

        for j in range(i + 1, len(splits)):

            first = splits[i]

            second = splits[j]

            overlap = groups[first] & groups[second]

            print(

                f"{first}/{second} group overlap:",

                len(overlap)

            )

            if overlap:

                raise ValueError(
                    "Cross-split group overlap detected."
                )


# ============================================================
# PREDICT PROBABILITIES
# ============================================================

def predict_probabilities(model, features):

    probabilities = []

    model.eval()

    with torch.inference_mode():

        for start in range(
            0,
            len(features),
            BATCH_SIZE
        ):

            batch = features[
                start:start + BATCH_SIZE
            ].to(DEVICE)

            logits = model(batch)

            probs = torch.softmax(

                logits.double(),

                dim=1

            )

            probabilities.append(
                probs.cpu()
            )

    probabilities = torch.cat(
        probabilities,
        dim=0
    )

    if not torch.isfinite(probabilities).all():

        raise ValueError(
            "Non-finite probabilities detected."
        )

    return probabilities


# ============================================================
# EXPECTED CALIBRATION ERROR
# ============================================================

def calculate_ece(probabilities, labels, n_bins=15):

    confidences, predictions = probabilities.max(dim=1)

    correct = predictions.eq(labels).double()

    boundaries = torch.linspace(

        0.0,

        1.0,

        n_bins + 1,

        dtype=torch.float64

    )

    ece = 0.0

    for i in range(n_bins):

        lower = boundaries[i]

        upper = boundaries[i + 1]

        if i == 0:

            mask = (

                (confidences >= lower)

                & (confidences <= upper)

            )

        else:

            mask = (

                (confidences > lower)

                & (confidences <= upper)

            )

        if mask.any():

            bin_accuracy = correct[mask].mean().item()

            bin_confidence = (
                confidences[mask].mean().item()
            )

            bin_fraction = mask.double().mean().item()

            ece += (

                abs(bin_accuracy - bin_confidence)

                * bin_fraction

            )

    return float(ece)


# ============================================================
# CLASSIFICATION METRICS
# ============================================================

def classification_metrics(probabilities, labels):

    predictions = probabilities.argmax(dim=1)

    y_true = labels.numpy()

    y_pred = predictions.numpy()

    y_prob = probabilities[:, 1].numpy()

    matrix = confusion_matrix(

        y_true,

        y_pred,

        labels=[0, 1]

    )

    tn, fp, fn, tp = matrix.ravel()

    specificity = tn / (tn + fp)

    brier_score = np.mean(

        (y_prob - y_true) ** 2

    )

    return {

        "accuracy": float(
            accuracy_score(y_true, y_pred)
        ),

        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, y_pred)
        ),

        "precision": float(
            precision_score(
                y_true,
                y_pred,
                zero_division=0
            )
        ),

        "recall": float(
            recall_score(
                y_true,
                y_pred,
                zero_division=0
            )
        ),

        "specificity": float(specificity),

        "f1_score": float(
            f1_score(
                y_true,
                y_pred,
                zero_division=0
            )
        ),

        "auroc": float(
            roc_auc_score(y_true, y_prob)
        ),

        "ece_15_bins": calculate_ece(
            probabilities,
            labels
        ),

        "brier_score": float(brier_score),

        "mean_max_probability": float(

            probabilities.max(dim=1).values.mean()

        ),

        "confusion_matrix": matrix.tolist()

    }


# ============================================================
# CONFORMAL NONCONFORMITY SCORES
# ============================================================

def calculate_scores(
    probabilities,
    method,
    seed=42
):

    probabilities = probabilities.double()

    # --------------------------------------------------------
    # LAC
    # --------------------------------------------------------

    if method == "LAC":

        return 1.0 - probabilities

    # --------------------------------------------------------
    # APS AND RANDOMIZED APS
    # --------------------------------------------------------

    if method not in [
        "APS",
        "Randomized_APS"
    ]:

        raise ValueError(
            f"Unknown conformal method: {method}"
        )

    sorted_indices = torch.argsort(

        probabilities,

        dim=1,

        descending=True,

        stable=True

    )

    sorted_probs = torch.gather(

        probabilities,

        dim=1,

        index=sorted_indices

    )

    cumulative_probs = torch.cumsum(

        sorted_probs,

        dim=1

    )

    # Avoid floating-point artifacts at total probability 1.

    cumulative_probs[:, -1] = 1.0

    if method == "APS":

        sorted_scores = cumulative_probs

    else:

        previous_cumulative = torch.cat(

            [

                torch.zeros_like(
                    sorted_probs[:, :1]
                ),

                cumulative_probs[:, :-1]

            ],

            dim=1

        )

        generator = torch.Generator()

        generator.manual_seed(seed)

        random_values = torch.rand(

            (len(probabilities), 1),

            generator=generator,

            dtype=torch.float64

        )

        sorted_scores = (

            previous_cumulative

            + random_values * sorted_probs

        )

    scores = torch.zeros_like(probabilities)

    scores.scatter_(

        dim=1,

        index=sorted_indices,

        src=sorted_scores

    )

    return scores.clamp(0.0, 1.0)


# ============================================================
# FINITE-SAMPLE CONFORMAL QUANTILE
# ============================================================

def conformal_quantile(
    true_scores,
    target_coverage
):

    n = len(true_scores)

    rank = math.ceil(

        (n + 1) * target_coverage

    )

    if rank > n:

        return 1.0

    sorted_scores = torch.sort(
        true_scores
    ).values

    threshold = sorted_scores[rank - 1].item()

    return float(threshold)


# ============================================================
# EVALUATE PREDICTION SETS
# ============================================================

def evaluate_prediction_sets(
    scores,
    labels,
    threshold,
    method,
    target_coverage,
    split
):

    prediction_sets = scores <= threshold

    row_indices = torch.arange(
        len(labels)
    )

    covered = prediction_sets[
        row_indices,
        labels
    ]

    set_sizes = prediction_sets.sum(dim=1)

    empty_mask = set_sizes == 0

    singleton_mask = set_sizes == 1

    both_mask = set_sizes == 2

    normal_mask = labels == 0

    pneumonia_mask = labels == 1

    singleton_accuracy = None

    if singleton_mask.any():

        singleton_accuracy = float(

            covered[singleton_mask].double().mean()

        )

    return {

        "method": method,

        "split": split,

        "target_coverage": target_coverage,

        "threshold": float(threshold),

        "samples": len(labels),

        "empirical_coverage": float(
            covered.double().mean()
        ),

        "average_set_size": float(
            set_sizes.double().mean()
        ),

        "empty_sets": int(
            empty_mask.sum()
        ),

        "singleton_sets": int(
            singleton_mask.sum()
        ),

        "both_class_sets": int(
            both_mask.sum()
        ),

        "empty_set_rate": float(
            empty_mask.double().mean()
        ),

        "singleton_rate": float(
            singleton_mask.double().mean()
        ),

        "both_class_rate": float(
            both_mask.double().mean()
        ),

        "singleton_accuracy": singleton_accuracy,

        "normal_coverage": float(

            covered[normal_mask].double().mean()

        ),

        "pneumonia_coverage": float(

            covered[pneumonia_mask].double().mean()

        )

    }


# ============================================================
# DISPLAY RESULTS
# ============================================================

def print_result(result):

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
# SAVE RESULTS
# ============================================================

def save_results(summary, rows):

    with open(

        JSON_FILE,

        "w",

        encoding="utf-8"

    ) as file:

        json.dump(

            summary,

            file,

            indent=4,

            allow_nan=False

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


# ============================================================
# MAIN FUNCTION
# ============================================================

def main():

    print("=" * 60)

    print("RESNET50 CONFORMAL PREDICTION")

    print("=" * 60)

    print("Device:", DEVICE)

    print("Methods:", METHODS)

    print("Target coverages:", TARGET_COVERAGES)

    model, checkpoint = load_model()

    # --------------------------------------------------------
    # LOAD TRAINING AND VALIDATION GROUP INFORMATION
    # --------------------------------------------------------

    groups = {}

    for split in ["train", "validation"]:

        features, labels, split_groups = load_features(

            split,

            checkpoint

        )

        groups[split] = split_groups

        del features

        del labels

    # --------------------------------------------------------
    # LOAD CALIBRATION DATA
    # --------------------------------------------------------

    cal_features, cal_labels, cal_groups = load_features(

        "calibration",

        checkpoint

    )

    groups["calibration"] = cal_groups

    test_probabilities = None

    test_labels = None

    test_metrics = None

    if RUN_EXPLORATORY_TEST:

        test_features, test_labels, test_groups = load_features(

            "test",

            checkpoint

        )

        groups["test"] = test_groups

    verify_group_separation(groups)

    # --------------------------------------------------------
    # CALIBRATION PROBABILITIES
    # --------------------------------------------------------

    cal_probabilities = predict_probabilities(

        model,

        cal_features

    )

    cal_metrics = classification_metrics(

        cal_probabilities,

        cal_labels

    )

    print("\n" + "=" * 60)

    print("CALIBRATION CLASSIFICATION METRICS")

    print("=" * 60)

    print(json.dumps(cal_metrics, indent=4))

    # --------------------------------------------------------
    # OPTIONAL EXPLORATORY TEST
    # --------------------------------------------------------

    if RUN_EXPLORATORY_TEST:

        test_probabilities = predict_probabilities(

            model,

            test_features

        )

        test_metrics = classification_metrics(

            test_probabilities,

            test_labels

        )

        print("\nEXPLORATORY TEST METRICS")

        print(json.dumps(test_metrics, indent=4))

    # --------------------------------------------------------
    # CONFORMAL EXPERIMENTS
    # --------------------------------------------------------

    results = []

    thresholds = {}

    for method in METHODS:

        print("\n" + "=" * 60)

        print("METHOD:", method)

        print("=" * 60)

        cal_scores = calculate_scores(

            cal_probabilities,

            method,

            seed=SEED

        )

        true_scores = cal_scores[

            torch.arange(len(cal_labels)),

            cal_labels

        ]

        print(

            "Minimum calibration score:",

            true_scores.min().item()

        )

        print(

            "Median calibration score:",

            true_scores.median().item()

        )

        print(

            "Maximum calibration score:",

            true_scores.max().item()

        )

        thresholds[method] = {}

        if RUN_EXPLORATORY_TEST:

            test_scores = calculate_scores(

                test_probabilities,

                method,

                seed=SEED + 1

            )

        for target in TARGET_COVERAGES:

            threshold = conformal_quantile(

                true_scores,

                target

            )

            thresholds[method][str(target)] = threshold

            calibration_result = evaluate_prediction_sets(

                cal_scores,

                cal_labels,

                threshold,

                method,

                target,

                "calibration"

            )

            results.append(calibration_result)

            print_result(calibration_result)

            if RUN_EXPLORATORY_TEST:

                test_result = evaluate_prediction_sets(

                    test_scores,

                    test_labels,

                    threshold,

                    method,

                    target,

                    "test"

                )

                results.append(test_result)

                print_result(test_result)

    # --------------------------------------------------------
    # SUMMARY
    # --------------------------------------------------------

    summary = {

        "model": "ResNet50 frozen image encoder + MLP",

        "encoder": MODEL_NAME,

        "classifier_architecture": "2048 -> 128 -> 2",

        "checkpoint": str(CHECKPOINT_FILE),

        "checkpoint_epoch": checkpoint["epoch"],

        "class_names": CLASS_NAMES,

        "calibration_samples": len(cal_labels),

        "calibration_metrics": cal_metrics,

        "test_evaluated": RUN_EXPLORATORY_TEST,

        "test_metrics": test_metrics,

        "methods": METHODS,

        "target_coverages": TARGET_COVERAGES,

        "thresholds": thresholds,

        "random_seed": SEED,

        "preprocessing": checkpoint["preprocessing"],

        "conformal_results": results,

        "calibration_coverage_note": (

            "Calibration coverage is an in-sample diagnostic. "

            "Marginal coverage guarantees require exchangeability."

        )

    }

    save_results(summary, results)

    print("\n" + "=" * 60)

    print("RESNET50 CONFORMAL PREDICTION COMPLETED")

    print("=" * 60)

    print("JSON results:", JSON_FILE)

    print("CSV results:", CSV_FILE)

    if not RUN_EXPLORATORY_TEST:

        print("\nTest evaluation skipped.")

    print("Calibration coverage is an in-sample diagnostic.")

    print("Existing model checkpoints preserved.")


if __name__ == "__main__":

    main()
