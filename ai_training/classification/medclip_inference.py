import sys
import json
import secrets
from pathlib import Path

import torch
import torch.nn as nn

from PIL import Image

from extract_medclip_features import (
    load_model,
    preprocess_image,
    encode_images
)


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

CHECKPOINT_FILE = (
    BASE_DIR
    / "checkpoints"
    / "best_medclip_matched_classifier.pth"
)

CONFORMAL_FILE = (
    BASE_DIR
    / "results"
    / "corruption_robustness_v1"
    / "medclip_robustness_results.json"
)

DEVICE = torch.device("cpu")

CLASS_NAMES = ["NORMAL", "PNEUMONIA"]

torch.set_num_threads(4)


# ============================================================
# CLASSIFICATION MODEL
# ============================================================

class MedCLIPClassifier(nn.Module):

    def __init__(self):

        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 2)
        )

    def forward(self, x):

        return self.network(x)


# ============================================================
# LOAD CLASSIFIER
# ============================================================

def load_classifier():

    checkpoint = torch.load(
        CHECKPOINT_FILE,
        map_location=DEVICE,
        weights_only=False
    )

    model = MedCLIPClassifier().to(DEVICE)

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    model.eval()

    return model


# ============================================================
# LOAD CONFORMAL THRESHOLDS
# ============================================================

def load_thresholds():

    with open(
        CONFORMAL_FILE,
        "r",
        encoding="utf-8"
    ) as file:

        data = json.load(file)

    return data["thresholds"]["Randomized_APS"]


# ============================================================
# RANDOMIZED APS
# ============================================================

def calculate_randomized_aps_scores(probabilities):

    sorted_probs, sorted_indices = torch.sort(
        probabilities,
        descending=True,
        stable=True
    )

    cumulative_probs = torch.cumsum(
        sorted_probs,
        dim=0
    )

    previous_probs = (
        cumulative_probs - sorted_probs
    )

    # Independent random value for each prediction.
    random_value = (
        secrets.randbits(53) / (2 ** 53)
    )

    sorted_scores = (
        previous_probs
        + random_value * sorted_probs
    )

    scores = torch.zeros_like(probabilities)

    scores.scatter_(
        0,
        sorted_indices,
        sorted_scores
    )

    return scores.clamp(0, 1)


# ============================================================
# GENERATE CONFORMAL PREDICTION SET
# ============================================================

def generate_prediction_set(
    scores,
    threshold,
    target
):

    prediction_set = []

    for index, class_name in enumerate(CLASS_NAMES):

        if scores[index].item() <= threshold:

            prediction_set.append(class_name)

    set_size = len(prediction_set)

    if set_size == 0:

        status = "Empty prediction set"

        interpretation = (
            "No class was included by the conformal method."
        )

    elif set_size == 1:

        status = "Single-class prediction set"

        interpretation = (
            "One class was included. "
            "This does not establish diagnostic certainty."
        )

    else:

        status = "Ambiguous prediction set"

        interpretation = (
            "Both classes were included. "
            "The model cannot confidently distinguish them."
        )

    return {
        "method": "Randomized APS",
        "target_coverage": target,
        "threshold": threshold,
        "prediction_set": prediction_set,
        "set_size": set_size,
        "status": status,
        "interpretation": interpretation
    }


# ============================================================
# CLASSIFY UPLOADED IMAGE
# ============================================================

def classify_image(image_path):

    image_path = Path(image_path)

    if not image_path.is_file():

        raise FileNotFoundError(
            "Input image does not exist."
        )

    print("Loading MedCLIP encoder...")

    vision_model = load_model()

    print("Loading trained classifier...")

    classifier = load_classifier()

    print("Loading calibrated thresholds...")

    thresholds = load_thresholds()

    print("Preprocessing image...")

    with Image.open(image_path) as image:

        if image.format not in ["PNG", "JPEG"]:

            raise ValueError(
                "Only PNG and JPEG images are supported."
            )

        if image.width * image.height > 20000000:

            raise ValueError(
                "Image resolution is too large."
            )

        processed_image = preprocess_image(image)

    print("Extracting MedCLIP features...")

    with torch.inference_mode():

        features = encode_images(
            [processed_image],
            vision_model
        )

        features = features.to(DEVICE)

        logits = classifier(features)

        probabilities = torch.softmax(
            logits.double(),
            dim=1
        )[0].cpu()

    if not torch.isfinite(probabilities).all():

        raise ValueError(
            "Invalid classification probabilities."
        )

    predicted_index = int(
        torch.argmax(probabilities).item()
    )

    predicted_class = CLASS_NAMES[predicted_index]

    confidence = float(
        probabilities[predicted_index].item()
    )

    print("Calculating conformal prediction sets...")

    scores = calculate_randomized_aps_scores(
        probabilities
    )

    conformal_90 = generate_prediction_set(
        scores,
        float(thresholds["0.9"]),
        90
    )

    conformal_95 = generate_prediction_set(
        scores,
        float(thresholds["0.95"]),
        95
    )

    result = {
        "model": "Matched MedCLIP",

        "predicted_class": predicted_class,

        "confidence": round(
            confidence * 100,
            4
        ),

        "normal_probability": round(
            probabilities[0].item() * 100,
            4
        ),

        "pneumonia_probability": round(
            probabilities[1].item() * 100,
            4
        ),

        "conformal_90": conformal_90,

        "conformal_95": conformal_95,

        "research_metrics": {
            "clean_accuracy": 94.4984,
            "mean_corruption_accuracy": 91.5858,
            "mean_severe_accuracy": 89.1181,
            "mean_corrupted_coverage_90": 88.6327,
            "mean_corrupted_coverage_95": 92.4353
        },

        "disclaimer": (
            "Research prototype only. "
            "Classification probabilities are not "
            "diagnostic certainty. Conformal coverage "
            "is not guaranteed under distribution shift. "
            "Not intended for clinical diagnosis."
        )
    }

    return result


# ============================================================
# MAIN
# ============================================================

def main():

    if len(sys.argv) not in [2, 3]:

        print(
            "Usage: python medclip_inference.py "
            "<image_path> [output_json]"
        )

        sys.exit(1)

    image_path = sys.argv[1]

    result = classify_image(image_path)

    if len(sys.argv) == 3:

        output_path = Path(sys.argv[2])

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        with open(
            output_path,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                result,
                file,
                indent=4,
                allow_nan=False
            )

    print("\n" + "=" * 60)
    print("MEDCLIP CLASSIFICATION RESULT")
    print("=" * 60)

    print(
        json.dumps(
            result,
            indent=4,
            allow_nan=False
        )
    )

    print("\nInference completed successfully.")


if __name__ == "__main__":

    main()