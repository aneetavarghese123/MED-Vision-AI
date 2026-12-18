import sys
import secrets
from pathlib import Path

import numpy as np
import torch


BASE_DIR = Path(__file__).resolve().parent.parent

CLASSIFICATION_DIR = (
    BASE_DIR / "ai_training" / "classification"
)

PROBABILITY_DIR = (
    CLASSIFICATION_DIR
    / "results"
    / "framework_probabilities"
)

if str(CLASSIFICATION_DIR) not in sys.path:
    sys.path.insert(0, str(CLASSIFICATION_DIR))


from calibrate_mapie import evaluate_mapie
from calibrate_torchcp import evaluate_torchcp

from resnet50_conformal_prediction import (
    calculate_scores,
    conformal_quantile
)


CLASS_NAMES = ["NORMAL", "PNEUMONIA"]

TARGET_COVERAGES = [0.90, 0.95]

MODELS = {
    "biomedclip": "BioMedCLIP",
    "medclip": "Matched MedCLIP",
    "resnet50": "ResNet50",
    "densenet121": "DenseNet121"
}

SEED = 42


# ============================================================
# LOAD CALIBRATION DATA
# ============================================================

def load_calibration_data(model_key):

    file_path = (
        PROBABILITY_DIR
        / f"{model_key}_probabilities.npz"
    )

    if not file_path.is_file():
        raise FileNotFoundError(file_path)

    with np.load(file_path, allow_pickle=False) as data:

        probabilities = np.asarray(
            data["calibration_probabilities"],
            dtype=np.float64
        )

        labels = np.asarray(
            data["calibration_labels"],
            dtype=np.int64
        )

        class_names = data["class_names"].tolist()

    if probabilities.shape != (713, 2):
        raise ValueError(
            "Invalid calibration probability shape."
        )

    if labels.shape != (713,):
        raise ValueError(
            "Invalid calibration label shape."
        )

    if class_names != CLASS_NAMES:
        raise ValueError("Class order mismatch.")

    if not np.isfinite(probabilities).all():
        raise ValueError("Invalid probabilities.")

    if np.any(probabilities < 0) or np.any(probabilities > 1):
        raise ValueError("Invalid probability range.")

    if not np.allclose(probabilities.sum(axis=1), 1):
        raise ValueError(
            "Calibration probabilities must sum to one."
        )

    if not np.isin(labels, [0, 1]).all():
        raise ValueError("Invalid calibration labels.")

    return probabilities, labels


# ============================================================
# VALIDATE LIVE PROBABILITIES
# ============================================================

def validate_probabilities(probabilities):

    probabilities = np.asarray(
        probabilities,
        dtype=np.float64
    )

    if probabilities.shape != (2,):
        raise ValueError(
            "Expected two class probabilities."
        )

    if not np.isfinite(probabilities).all():
        raise ValueError("Invalid probabilities.")

    if np.any(probabilities < 0) or np.any(probabilities > 1):
        raise ValueError("Invalid probability range.")

    if not np.isclose(probabilities.sum(), 1):
        raise ValueError(
            "Probabilities must sum to one."
        )

    return probabilities.reshape(1, 2)


# ============================================================
# FORMAT PREDICTION SET
# ============================================================

def format_prediction_set(
    prediction_set,
    method,
    target_coverage
):

    prediction_set = np.asarray(
        prediction_set,
        dtype=bool
    ).reshape(-1)

    if prediction_set.shape != (2,):
        raise ValueError(
            "Invalid prediction set shape."
        )

    selected_classes = [
        CLASS_NAMES[index]
        for index in range(2)
        if prediction_set[index]
    ]

    set_size = len(selected_classes)

    if set_size == 0:

        uncertainty = "Empty prediction set"

    elif set_size == 1:

        uncertainty = "Single-class prediction set"

    else:

        uncertainty = "Ambiguous prediction set"

    return {
        "method": method,

        "target_coverage": round(
            target_coverage * 100, 2
        ),

        "prediction_set": selected_classes,

        "set_size": set_size,

        "uncertainty": uncertainty,

        "display_set": (
            ", ".join(selected_classes)
            if selected_classes
            else "EMPTY"
        )
    }


# ============================================================
# RANDOMIZED APS
# ============================================================

def evaluate_randomized_aps(
    calibration_probabilities,
    calibration_labels,
    live_scores,
    target_coverage
):

    # Convert calibration probabilities to PyTorch tensor

    calibration_tensor = torch.as_tensor(
        calibration_probabilities,
        dtype=torch.float64,
        device="cpu"
    )

    # Convert calibration labels to PyTorch tensor

    label_tensor = torch.as_tensor(
        calibration_labels,
        dtype=torch.long,
        device="cpu"
    )

    # Calculate calibration scores

    with torch.inference_mode():

        calibration_scores = calculate_scores(
            calibration_tensor,
            "Randomized_APS",
            seed=SEED
        )

        # Select scores corresponding to actual classes

        true_scores = calibration_scores[
            torch.arange(len(label_tensor)),
            label_tensor
        ]

        # Calculate conformal threshold

        threshold = conformal_quantile(
            true_scores,
            target_coverage
        )

    threshold = float(threshold)

    # Generate prediction set

    prediction_set = np.asarray(
        live_scores,
        dtype=np.float64
    ) <= threshold

    return prediction_set, threshold


# ============================================================
# CONFORMAL PREDICTION FOR ONE MODEL
# ============================================================

def predict_conformal_sets(model_key, probabilities):

    if model_key not in MODELS:
        raise ValueError(
            "Unknown classification model."
        )

    # Validate uploaded image probabilities

    live_probabilities = validate_probabilities(
        probabilities
    )

    # Load existing calibration data

    calibration_probabilities, calibration_labels = (
        load_calibration_data(model_key)
    )

    # Convert live probabilities to PyTorch tensor

    live_tensor = torch.as_tensor(
        live_probabilities,
        dtype=torch.float64,
        device="cpu"
    )

    # Generate Randomized APS scores
    # Reuse the same scores for both coverage levels

    with torch.inference_mode():

        live_scores = calculate_scores(
            live_tensor,
            "Randomized_APS",
            seed=secrets.randbits(32)
        )

    # Convert PyTorch tensor back to NumPy

    live_scores = (
        live_scores.detach()
        .cpu()
        .numpy()
    )

    if live_scores.shape != (1, 2):
        raise ValueError(
            "Invalid Randomized APS score shape."
        )

    if not np.isfinite(live_scores).all():
        raise ValueError(
            "Invalid Randomized APS scores."
        )

    results = []

    for target_coverage in TARGET_COVERAGES:

        # ====================================================
        # MAPIE - LAC
        # ====================================================

        mapie_set = evaluate_mapie(
            calibration_probabilities,
            calibration_labels,
            live_probabilities,
            target_coverage
        )

        mapie_result = format_prediction_set(
            mapie_set[0],
            "MAPIE - LAC",
            target_coverage
        )

        # ====================================================
        # TORCHCP - THR
        # ====================================================

        torchcp_set, torchcp_threshold = evaluate_torchcp(
            calibration_probabilities,
            calibration_labels,
            live_probabilities,
            target_coverage
        )

        torchcp_result = format_prediction_set(
            torchcp_set[0],
            "TorchCP - THR",
            target_coverage
        )

        torchcp_result["threshold"] = float(
            torchcp_threshold
        )

        # ====================================================
        # RANDOMIZED APS
        # ====================================================

        aps_set, aps_threshold = evaluate_randomized_aps(
            calibration_probabilities,
            calibration_labels,
            live_scores,
            target_coverage
        )

        aps_result = format_prediction_set(
            aps_set[0],
            "Randomized APS",
            target_coverage
        )

        aps_result["threshold"] = float(
            aps_threshold
        )

        # ====================================================
        # FRAMEWORK AGREEMENT
        # ====================================================

        framework_agreement = (
            mapie_result["prediction_set"]
            == torchcp_result["prediction_set"]
        )

        # ====================================================
        # COMBINE RESULTS
        # ====================================================

        results.append({

            "target_coverage": round(
                target_coverage * 100, 2
            ),

            "mapie": mapie_result,

            "torchcp": torchcp_result,

            "randomized_aps": aps_result,

            "framework_agreement": framework_agreement

        })

    return {

        "model_key": model_key,

        "model": MODELS[model_key],

        "calibration_samples": len(
            calibration_labels
        ),

        "results": results

    }


# ============================================================
# CONFORMAL PREDICTION FOR ALL FOUR MODELS
# ============================================================

def evaluate_all_models(comparison_result):

    results = []

    for model in comparison_result["models"]:

        conformal_result = predict_conformal_sets(
            model["model_key"],
            model["original"]["probabilities"]
        )

        conformal_result["predicted_class"] = (
            model["original"]["predicted_class"]
        )

        conformal_result["confidence"] = float(
            model["original"]["confidence"]
        )

        results.append(conformal_result)

    return {

        "total_models": len(results),

        "total_methods": 3,

        "target_coverages": [90, 95],

        "total_evaluations": (
            len(results) * 3 * len(TARGET_COVERAGES)
        ),

        "models": results,

        "disclaimer": (
            "Target coverage is a population-level "
            "statistical objective, not an individual "
            "diagnostic confidence guarantee. "
            "Coverage may decrease under distribution shift. "
            "This system is a research prototype and is "
            "not intended for clinical diagnosis."
        )

    }