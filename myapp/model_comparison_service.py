import json
import logging
import subprocess
import tempfile
import sys

from pathlib import Path
from threading import Lock

import numpy as np

from PIL import Image, UnidentifiedImageError


BASE_DIR = Path(__file__).resolve().parent.parent

INFERENCE_SCRIPT = (
    BASE_DIR
    / "ai_training"
    / "classification"
    / "multimodel_inference.py"
)

MAIN_PYTHON = Path(sys.executable)

MEDCLIP_PYTHON = (
    BASE_DIR
    / "venv_medclip"
    / "Scripts"
    / "python.exe"
)

MODELS = {
    "biomedclip": "BioMedCLIP",
    "medclip": "Matched MedCLIP",
    "resnet50": "ResNet50",
    "densenet121": "DenseNet121"
}

CLASS_NAMES = ["NORMAL", "PNEUMONIA"]

CORRUPTIONS = [
    "gaussian_noise",
    "gaussian_blur",
    "brightness",
    "contrast"
]

logger = logging.getLogger(__name__)

model_lock = Lock()


# ============================================================
# VALIDATE UPLOADED IMAGE
# ============================================================

def validate_uploaded_image(uploaded_image):

    if not uploaded_image:

        raise ValueError(
            "Please select a chest X-ray image."
        )

    if uploaded_image.size > 10 * 1024 * 1024:

        raise ValueError(
            "Image size must not exceed 10 MB."
        )

    try:

        uploaded_image.seek(0)

        with Image.open(uploaded_image) as image:

            if image.format not in ["PNG", "JPEG"]:

                raise ValueError(
                    "Only PNG and JPEG images are supported."
                )

            if image.width * image.height > 20000000:

                raise ValueError(
                    "Image resolution is too large."
                )

            suffix = (
                ".png"
                if image.format == "PNG"
                else ".jpg"
            )

            image.verify()

    except (
        UnidentifiedImageError,
        OSError,
        Image.DecompressionBombError
    ):

        raise ValueError(
            "Please upload a valid PNG or JPEG image."
        )

    finally:

        uploaded_image.seek(0)

    return suffix


# ============================================================
# SELECT PYTHON ENVIRONMENT
# ============================================================

def get_python_executable(model_key):

    if model_key == "medclip":

        python_exe = MEDCLIP_PYTHON

    else:

        python_exe = MAIN_PYTHON

    if not python_exe.is_file():

        raise FileNotFoundError(
            f"Python environment not found: {python_exe}"
        )

    return python_exe


# ============================================================
# RUN INDIVIDUAL MODEL
# ============================================================

def run_model(
    model_key,
    image_path,
    output_path,
    include_corruptions=False
):

    python_exe = get_python_executable(model_key)

    command = [

        str(python_exe),

        str(INFERENCE_SCRIPT),

        "--model",

        model_key,

        "--image",

        str(image_path),

        "--output",

        str(output_path)

    ]

    if include_corruptions:

        command.append("--corruptions")

    print("\nStarting:", MODELS[model_key])

    process = subprocess.run(

        command,

        cwd=str(BASE_DIR),

        capture_output=True,

        text=True,

        encoding="utf-8",

        errors="replace",

        timeout=900

    )

    if process.returncode != 0:

        logger.error(
            "%s inference failed:\n%s",
            MODELS[model_key],
            process.stderr
        )

        raise RuntimeError(
            f"{MODELS[model_key]} inference failed. "
            "Check the server terminal."
        )

    if not output_path.is_file():

        raise RuntimeError(
            "Model result file was not generated."
        )

    with open(
        output_path,
        "r",
        encoding="utf-8"
    ) as file:

        result = json.load(file)

    if result["model_key"] != model_key:

        raise ValueError("Model result mismatch.")

    if include_corruptions:

        expected = {
            (corruption, severity)
            for corruption in CORRUPTIONS
            for severity in [1, 2, 3]
        }

        actual = {
            (item["corruption"], item["severity"])
            for item in result["corruptions"]
        }

        if (
            len(result["corruptions"]) != 12
            or actual != expected
        ):

            raise ValueError(
                "Incomplete corruption results."
            )

    print("Completed:", MODELS[model_key])

    return result


# ============================================================
# CALCULATE MODEL CONSENSUS
# ============================================================

def calculate_consensus(predictions):

    probabilities = np.asarray(

        [
            prediction["probabilities"]
            for prediction in predictions
        ],

        dtype=np.float64

    )

    if probabilities.shape != (4, 2):

        raise ValueError(
            "Expected predictions from four models."
        )

    if not np.isfinite(probabilities).all():

        raise ValueError("Invalid probability values.")

    if (
        np.any(probabilities < 0)
        or np.any(probabilities > 1)
    ):

        raise ValueError("Invalid probability range.")

    if not np.allclose(
        probabilities.sum(axis=1),
        1.0
    ):

        raise ValueError(
            "Probabilities must sum to one."
        )

    predicted_indices = probabilities.argmax(axis=1)

    votes = np.bincount(

        predicted_indices,

        minlength=2

    )

    normal_votes = int(votes[0])

    pneumonia_votes = int(votes[1])

    agreement = float(
        votes.max() / 4 * 100
    )

    if normal_votes == pneumonia_votes:

        majority_prediction = "UNDECIDED"

        consensus_type = "Tie"

    else:

        majority_prediction = CLASS_NAMES[
            int(votes.argmax())
        ]

        if agreement == 100:

            consensus_type = "Unanimous"

        else:

            consensus_type = "Majority"

    mean_probabilities = probabilities.mean(axis=0)

    pairwise_agreement = (

        predicted_indices[:, None]
        == predicted_indices[None, :]

    ).astype(int) * 100

    return {

        "normal_votes": normal_votes,

        "pneumonia_votes": pneumonia_votes,

        "agreement_percentage": agreement,

        "consensus_type": consensus_type,

        "majority_prediction": majority_prediction,

        "soft_voting_prediction": CLASS_NAMES[
            int(mean_probabilities.argmax())
        ],

        "mean_normal_probability": round(
            float(mean_probabilities[0] * 100),
            4
        ),

        "mean_pneumonia_probability": round(
            float(mean_probabilities[1] * 100),
            4
        ),

        "pairwise_agreement":
            pairwise_agreement.tolist()

    }


# ============================================================
# CORRUPTION CONSENSUS
# ============================================================

def calculate_corruption_consensus(model_results):

    original_predictions = [

        model_results[key]["original"]

        for key in MODELS

    ]

    original_consensus = calculate_consensus(
        original_predictions
    )

    conditions = [

        {
            "corruption": "clean",
            "severity": 0,
            **original_consensus,
            "agreement_change": 0.0,
            "majority_changed": False
        }

    ]

    for corruption in CORRUPTIONS:

        for severity in [1, 2, 3]:

            predictions = []

            for model_key in MODELS:

                result = model_results[model_key]

                item = next(

                    item

                    for item in result["corruptions"]

                    if item["corruption"] == corruption

                    and item["severity"] == severity

                )

                predictions.append(
                    item["prediction"]
                )

            consensus = calculate_consensus(
                predictions
            )

            conditions.append({

                "corruption": corruption,

                "severity": severity,

                **consensus,

                "agreement_change": (

                    consensus["agreement_percentage"]

                    - original_consensus[
                        "agreement_percentage"
                    ]

                ),

                "majority_changed": (

                    consensus["majority_prediction"]

                    != original_consensus[
                        "majority_prediction"
                    ]

                )

            })

    return conditions


# ============================================================
# MODEL-WISE CORRUPTION SUMMARY
# ============================================================

def calculate_corruption_summary(model_results):

    summaries = []

    for model_key in MODELS:

        result = model_results[model_key]

        conditions = result["corruptions"]

        drops = [

            item["comparison"]["probability_drop"]

            for item in conditions

        ]

        label_changes = sum(

            item["comparison"]["label_changed"]

            for item in conditions

        )

        stability = (

            1 - label_changes / len(conditions)

        ) * 100

        summaries.append({

            "model": result["model"],

            "original_class":
                result["original"]["predicted_class"],

            "original_confidence":
                result["original"]["confidence"],

            "total_conditions": len(conditions),

            "mean_probability_drop": round(
                float(np.mean(drops)),
                4
            ),

            "maximum_probability_drop": round(
                float(np.max(drops)),
                4
            ),

            "label_changes": int(label_changes),

            "prediction_stability": round(
                stability,
                4
            )

        })

    return summaries


# ============================================================
# MAIN DJANGO SERVICE
# ============================================================

def compare_uploaded_image(
    uploaded_image,
    include_corruptions=False
):

    suffix = validate_uploaded_image(
        uploaded_image
    )

    if not INFERENCE_SCRIPT.is_file():

        raise FileNotFoundError(
            "Multi-model inference script not found."
        )

    model_results = {}

    with model_lock:

        with tempfile.TemporaryDirectory() as temp_dir:

            temp_dir = Path(temp_dir)

            image_path = temp_dir / (
                "input" + suffix
            )

            uploaded_image.seek(0)

            try:

                with open(image_path, "wb") as file:

                    for chunk in uploaded_image.chunks():

                        file.write(chunk)

            finally:

                uploaded_image.seek(0)

            for model_key in MODELS:

                output_path = temp_dir / (
                    model_key + ".json"
                )

                result = run_model(

                    model_key,

                    image_path,

                    output_path,

                    include_corruptions

                )

                model_results[model_key] = result

    original_predictions = [

        model_results[key]["original"]

        for key in MODELS

    ]

    consensus = calculate_consensus(
        original_predictions
    )

    response = {

        "total_models": len(MODELS),

        "model_names": list(MODELS.values()),

        "models": list(model_results.values()),

        "primary_prediction":
            model_results["medclip"]["original"],

        "consensus": consensus,

        "corruption_enabled": include_corruptions,

        "corruption_summary": [],

        "corruption_consensus": [],

        "disclaimer": (
            "Research prototype only. "
            "Not intended for clinical diagnosis."
        )

    }

    if include_corruptions:

        response["corruption_summary"] = (
            calculate_corruption_summary(
                model_results
            )
        )

        response["corruption_consensus"] = (
            calculate_corruption_consensus(
                model_results
            )
        )

    return response