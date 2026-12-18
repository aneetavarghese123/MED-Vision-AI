import argparse
import json
import hashlib

from pathlib import Path

import torch

from PIL import Image

from classification_corruption_robustness import (
    MODEL_CONFIG,
    CLASS_NAMES,
    CORRUPTIONS,
    load_classifier,
    load_encoder,
    predict_probabilities,
    apply_corruption
)


BASE_DIR = Path(__file__).resolve().parent

torch.set_num_threads(4)


# ============================================================
# LOAD IMAGE
# ============================================================

def load_image(image_path):

    with Image.open(image_path) as image:

        if image.format not in ["PNG", "JPEG"]:
            raise ValueError("Only PNG and JPEG are supported.")

        if image.width * image.height > 20000000:
            raise ValueError("Image resolution is too large.")

        return image.copy()


# ============================================================
# FORMAT PREDICTION
# ============================================================

def format_prediction(probabilities):

    probabilities = probabilities.detach().cpu().double()

    if probabilities.shape != (2,):
        raise ValueError("Invalid probability shape.")

    if not torch.isfinite(probabilities).all():
        raise ValueError("Invalid probabilities.")

    predicted_index = int(probabilities.argmax().item())

    return {

        "predicted_class": CLASS_NAMES[predicted_index],

        "predicted_index": predicted_index,

        "confidence": round(
            probabilities[predicted_index].item() * 100,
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

        "probabilities": probabilities.tolist()

    }


# ============================================================
# PREDICT IMAGE
# ============================================================

def predict_image(image, encoder, classifier):

    with torch.inference_mode():

        features = encoder([image])

        probabilities = predict_probabilities(
            classifier,
            features
        )[0]

    return format_prediction(probabilities)


# ============================================================
# COMPARE ORIGINAL AND CORRUPTED PREDICTIONS
# ============================================================

def compare_predictions(original, corrupted):

    original_index = original["predicted_index"]

    original_probability = (
        original["probabilities"][original_index] * 100
    )

    corrupted_probability = (
        corrupted["probabilities"][original_index] * 100
    )

    return {

        "original_class": original["predicted_class"],

        "corrupted_class": corrupted["predicted_class"],

        "original_class_probability": round(
            original_probability, 4
        ),

        "corrupted_original_class_probability": round(
            corrupted_probability, 4
        ),

        "probability_change": round(
            corrupted_probability - original_probability,
            4
        ),

        "probability_drop": round(
            original_probability - corrupted_probability,
            4
        ),

        "label_changed": (
            original["predicted_class"]
            != corrupted["predicted_class"]
        )

    }


# ============================================================
# MODEL INFERENCE
# ============================================================

def run_inference(
    model_key,
    image_path,
    include_corruptions=False
):

    image_path = Path(image_path)

    if not image_path.is_file():
        raise FileNotFoundError(image_path)

    image = load_image(image_path)

    image_id = hashlib.sha256(
        image_path.read_bytes()
    ).hexdigest()

    model_name = MODEL_CONFIG[model_key]["name"]

    print("Loading model:", model_name)

    encoder = load_encoder(model_key)

    classifier, checkpoint = load_classifier(model_key)

    print("Predicting original image...")

    original = predict_image(
        image,
        encoder,
        classifier
    )

    result = {

        "model_key": model_key,

        "model": model_name,

        "checkpoint_epoch": int(checkpoint["epoch"]),

        "original": original,

        "corruptions": []

    }

    # ========================================================
    # CORRUPTION ROBUSTNESS
    # ========================================================

    if include_corruptions:

        for corruption, settings in CORRUPTIONS.items():

            for severity in range(1, len(settings) + 1):

                print(
                    "Evaluating:",
                    corruption,
                    "Severity:",
                    severity
                )

                corrupted_image = apply_corruption(
                    image,
                    corruption,
                    severity,
                    image_id
                )

                corrupted_prediction = predict_image(
                    corrupted_image,
                    encoder,
                    classifier
                )

                comparison = compare_predictions(
                    original,
                    corrupted_prediction
                )

                result["corruptions"].append({

                    "corruption": corruption,

                    "severity": severity,

                    "setting": settings[severity - 1],

                    "prediction": corrupted_prediction,

                    "comparison": comparison

                })

    result["disclaimer"] = (
        "Research prototype only. "
        "Not intended for clinical diagnosis."
    )

    return result


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        required=True,
        choices=list(MODEL_CONFIG.keys())
    )

    parser.add_argument(
        "--image",
        required=True
    )

    parser.add_argument(
        "--output",
        required=True
    )

    parser.add_argument(
        "--corruptions",
        action="store_true"
    )

    args = parser.parse_args()

    result = run_inference(
        args.model,
        args.image,
        args.corruptions
    )

    output_path = Path(args.output)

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

    print("INFERENCE COMPLETED")

    print("=" * 60)

    print(json.dumps(
        result["original"],
        indent=4
    ))

    print(
        "Corruption conditions:",
        len(result["corruptions"])
    )

    print("Results saved:", output_path)


if __name__ == "__main__":

    main()