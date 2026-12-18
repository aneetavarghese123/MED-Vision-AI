
import argparse
import csv
import gc
import hashlib
import json
import time

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from PIL import Image, ImageEnhance, ImageFilter
from tqdm import tqdm

import resnet50_conformal_prediction as conformal


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

BASE_DIR = PROJECT_ROOT / "ai_training" / "classification"

FEATURE_DIR = BASE_DIR / "features"

CHECKPOINT_DIR = BASE_DIR / "checkpoints"

RESULT_DIR = BASE_DIR / "results" / "corruption_robustness_v1"

METADATA_FILE = (
    BASE_DIR / "processed" / "classification_metadata.csv"
)

RESULT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cpu")

BATCH_SIZE = 2

SEED = 42

CLASS_NAMES = ["NORMAL", "PNEUMONIA"]

TARGET_COVERAGES = [0.90, 0.95]

METHODS = ["LAC", "APS", "Randomized_APS"]

torch.manual_seed(SEED)

torch.set_num_threads(4)


MODEL_CONFIG = {

    "biomedclip": {
        "checkpoint": "best_biomedclip_classifier.pth",
        "feature_dim": 512,
        "name": "BioMedCLIP"
    },

    "medclip": {
        "checkpoint": "best_medclip_matched_classifier.pth",
        "feature_dim": 512,
        "name": "Matched MedCLIP"
    },

    "resnet50": {
        "checkpoint": "best_resnet50_classifier.pth",
        "feature_dim": 2048,
        "name": "ResNet50"
    },

    "densenet121": {
        "checkpoint": "best_densenet121_classifier.pth",
        "feature_dim": 1024,
        "name": "DenseNet121"
    }

}


CORRUPTIONS = {

    "gaussian_noise": [5, 15, 30],

    "gaussian_blur": [1, 2, 4],

    "brightness": [0.8, 0.6, 0.4],

    "contrast": [0.8, 0.6, 0.4]

}


# ============================================================
# CLASSIFIER
# ============================================================

class PneumoniaClassifier(nn.Module):

    def __init__(self, input_dim):

        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(input_dim, 128),

            nn.ReLU(),

            nn.Dropout(0.3),

            nn.Linear(128, 2)

        )

    def forward(self, x):

        return self.network(x)


# ============================================================
# LOAD CLASSIFIER
# ============================================================

def load_classifier(model_key):

    config = MODEL_CONFIG[model_key]

    checkpoint_path = (
        CHECKPOINT_DIR / config["checkpoint"]
    )

    checkpoint = torch.load(

        checkpoint_path,

        map_location="cpu",

        weights_only=True

    )

    if checkpoint["input_dim"] != config["feature_dim"]:

        raise ValueError("Checkpoint dimension mismatch.")

    if checkpoint["hidden_dim"] != 128:

        raise ValueError("Hidden dimension mismatch.")

    if checkpoint["num_classes"] != 2:

        raise ValueError("Incorrect number of classes.")

    if list(checkpoint["class_names"]) != CLASS_NAMES:

        raise ValueError("Class order mismatch.")

    classifier = PneumoniaClassifier(
        config["feature_dim"]
    ).to(DEVICE)

    classifier.load_state_dict(

        checkpoint["model_state_dict"],

        strict=True

    )

    classifier.eval()

    print("\nClassifier loaded:", config["name"])

    print("Best epoch:", checkpoint["epoch"])

    return classifier, checkpoint


# ============================================================
# LOAD IMAGE ENCODER
# ============================================================

def load_encoder(model_key):

    if model_key == "biomedclip":

        import extract_biomedclip_features as extractor

        model, preprocess = extractor.load_model()

        def encode(images):

            batch = torch.stack([

                preprocess(image.convert("RGB"))

                for image in images

            ]).to(DEVICE)

            features = model.encode_image(batch)

            return F.normalize(
                features.float(),
                dim=-1
            ).cpu()

        return encode

    elif model_key == "medclip":

        import extract_medclip_features as extractor

        model = extractor.load_model()

        def encode(images):

            tensors = [

                extractor.preprocess_image(image)

                for image in images

            ]

            return extractor.encode_images(
                tensors,
                model
            ).float().cpu()

        return encode

    elif model_key == "resnet50":

        import extract_resnet50_features as extractor

        model = extractor.load_model()

        preprocess = extractor.TRANSFORM

        def encode(images):

            batch = torch.stack([

                preprocess(image.convert("RGB"))

                for image in images

            ]).to(DEVICE)

            return F.normalize(

                model(batch).float(),

                dim=-1

            ).cpu()

        return encode

    elif model_key == "densenet121":

        import extract_densenet121_features as extractor

        model = extractor.load_model()

        preprocess = extractor.TRANSFORM

        def encode(images):

            batch = torch.stack([

                preprocess(image.convert("RGB"))

                for image in images

            ]).to(DEVICE)

            return F.normalize(

                model(batch).float(),

                dim=-1

            ).cpu()

        return encode

    raise ValueError("Unknown model.")


# ============================================================
# METADATA
# ============================================================

def resolve_path(value):

    path = Path(str(value))

    if not path.is_absolute():

        path = PROJECT_ROOT / path

    return path.resolve()


def load_metadata():

    metadata = pd.read_csv(

        METADATA_FILE,

        dtype={
            "patient_id": str,
            "sha256": str
        }

    )

    expected_counts = {

        "train": 3327,

        "validation": 713,

        "calibration": 713,

        "test": 618

    }

    required_columns = [

        "image_path",

        "label",

        "split",

        "patient_id",

        "sha256"

    ]

    if metadata[required_columns].isna().any().any():

        raise ValueError("Missing metadata values.")

    if metadata["split"].value_counts().to_dict() != expected_counts:

        raise ValueError("Dataset split count mismatch.")

    if metadata["sha256"].duplicated().any():

        raise ValueError("Duplicate image hashes detected.")

    if not metadata["label"].isin([0, 1]).all():

        raise ValueError("Invalid labels.")

    groups = metadata.groupby(
        "patient_id"
    )["split"].nunique()

    if (groups > 1).any():

        raise ValueError("Cross-split inferred group overlap.")

    calibration = metadata[

        metadata["split"] == "calibration"

    ].reset_index(drop=True)

    test = metadata[

        metadata["split"] == "test"

    ].reset_index(drop=True)

    print("\nMetadata verification completed.")

    print("Calibration images:", len(calibration))

    print("Test images:", len(test))

    print("Cross-split inferred group overlap: 0")

    return calibration, test


# ============================================================
# LOAD AND VERIFY CLEAN FEATURES
# ============================================================

def load_saved_features(model_key, split, metadata):

    path = (

        FEATURE_DIR

        / f"{split}_{model_key}_classification.pt"

    )

    data = torch.load(

        path,

        map_location="cpu",

        weights_only=True

    )

    features = data["image_features"].float()

    labels = data["labels"].long()

    expected_dim = MODEL_CONFIG[model_key]["feature_dim"]

    if features.shape != (len(metadata), expected_dim):

        raise ValueError("Saved feature shape mismatch.")

    if not torch.isfinite(features).all():

        raise ValueError("Invalid saved features.")

    if data["split"] != split:

        raise ValueError("Saved split mismatch.")

    expected_labels = torch.tensor(

        metadata["label"].tolist(),

        dtype=torch.long

    )

    if not torch.equal(labels, expected_labels):

        raise ValueError("Label alignment mismatch.")

    saved_paths = [

        resolve_path(path)

        for path in data["image_paths"]

    ]

    expected_paths = [

        resolve_path(path)

        for path in metadata["image_path"]

    ]

    if saved_paths != expected_paths:

        raise ValueError("Image order mismatch.")

    norms = features.norm(dim=1)

    if not torch.allclose(

        norms,

        torch.ones_like(norms),

        atol=1e-5

    ):

        raise ValueError("Feature normalization mismatch.")

    print("Verified:", path.name)

    return features, labels


# ============================================================
# DETERMINISTIC IMAGE CORRUPTION
# ============================================================

def image_seed(image_id, corruption, severity):

    value = (

        f"{SEED}|{image_id}|"

        f"{corruption}|{severity}"

    )

    digest = hashlib.sha256(
        value.encode("utf-8")
    ).digest()

    return int.from_bytes(

        digest[:8],

        byteorder="little"

    )


def apply_corruption(
    image,
    corruption,
    severity,
    image_id
):

    if corruption == "clean":

        return image.copy()

    if corruption not in CORRUPTIONS:

        raise ValueError("Unknown corruption.")

    if severity not in [1, 2, 3]:

        raise ValueError("Invalid severity.")

    parameter = CORRUPTIONS[
        corruption
    ][severity - 1]

    # Apply identical grayscale corruption to every encoder.

    image = image.convert("L")

    # --------------------------------------------------------
    # GAUSSIAN NOISE
    # --------------------------------------------------------

    if corruption == "gaussian_noise":

        rng = np.random.default_rng(

            image_seed(

                image_id,

                corruption,

                severity

            )

        )

        array = np.asarray(

            image,

            dtype=np.float32

        )

        noise = rng.normal(

            loc=0.0,

            scale=parameter,

            size=array.shape

        ).astype(np.float32)

        corrupted = np.clip(

            array + noise,

            0,

            255

        ).astype(np.uint8)

        return Image.fromarray(corrupted)

    # --------------------------------------------------------
    # GAUSSIAN BLUR
    # --------------------------------------------------------

    elif corruption == "gaussian_blur":

        return image.filter(

            ImageFilter.GaussianBlur(
                radius=parameter
            )

        )

    # --------------------------------------------------------
    # BRIGHTNESS
    # --------------------------------------------------------

    elif corruption == "brightness":

        return ImageEnhance.Brightness(

            image

        ).enhance(parameter)

    # --------------------------------------------------------
    # CONTRAST
    # --------------------------------------------------------

    elif corruption == "contrast":

        return ImageEnhance.Contrast(

            image

        ).enhance(parameter)

    raise ValueError("Unsupported corruption.")


# ============================================================
# VERIFY CLEAN ENCODER REPRODUCIBILITY
# ============================================================

def verify_encoder(
    encode,
    metadata,
    saved_features
):

    print("\nVerifying original encoder preprocessing...")

    sample_count = min(8, len(metadata))

    similarities = []

    with torch.inference_mode():

        for start in range(
            0,
            sample_count,
            BATCH_SIZE
        ):

            images = []

            end = min(
                start + BATCH_SIZE,
                sample_count
            )

            for index in range(start, end):

                row = metadata.iloc[index]

                path = resolve_path(
                    row["image_path"]
                )

                with Image.open(path) as image:

                    images.append(image.copy())

            current_features = encode(images)

            original_features = saved_features[
                start:end
            ]

            similarity = F.cosine_similarity(

                current_features,

                original_features,

                dim=1

            )

            similarities.extend(
                similarity.tolist()
            )

    minimum_similarity = min(similarities)

    print(

        "Minimum clean feature agreement:",

        minimum_similarity

    )

    if not np.isfinite(similarities).all():

        raise ValueError("Invalid encoder agreement.")

    if minimum_similarity < 0.999:

        raise ValueError(

            "Encoder preprocessing differs from saved features."

        )

    print("CLEAN ENCODER VERIFICATION PASSED.")


# ============================================================
# EXTRACT CORRUPTED FEATURES
# ============================================================

def extract_corrupted_features(
    model_key,
    encode,
    metadata,
    corruption,
    severity
):

    all_features = []

    expected_dim = MODEL_CONFIG[
        model_key
    ]["feature_dim"]

    with torch.inference_mode():

        for start in tqdm(

            range(0, len(metadata), BATCH_SIZE),

            desc=f"{model_key} {corruption} S{severity}"

        ):

            batch = metadata.iloc[
                start:start + BATCH_SIZE
            ]

            images = []

            for _, row in batch.iterrows():

                path = resolve_path(
                    row["image_path"]
                )

                with Image.open(path) as image:

                    corrupted = apply_corruption(

                        image,

                        corruption,

                        severity,

                        row["sha256"]

                    )

                images.append(corrupted)

            features = encode(images)

            if features.shape != (
                len(batch),
                expected_dim
            ):

                raise ValueError("Corrupted feature shape mismatch.")

            if not torch.isfinite(features).all():

                raise ValueError("Non-finite features detected.")

            norms = features.norm(dim=1)

            if not torch.allclose(

                norms,

                torch.ones_like(norms),

                atol=1e-5

            ):

                raise ValueError("Invalid feature normalization.")

            all_features.append(features.cpu())

            del images

    features = torch.cat(
        all_features,
        dim=0
    )

    if len(features) != len(metadata):

        raise ValueError("Feature count mismatch.")

    return features


# ============================================================
# PREDICT PROBABILITIES
# ============================================================

def predict_probabilities(classifier, features):

    all_probabilities = []

    with torch.inference_mode():

        for start in range(
            0,
            len(features),
            64
        ):

            batch = features[
                start:start + 64
            ].to(DEVICE)

            logits = classifier(batch)

            probabilities = torch.softmax(

                logits.double(),

                dim=1

            )

            all_probabilities.append(
                probabilities.cpu()
            )

    probabilities = torch.cat(

        all_probabilities,

        dim=0

    )

    if not torch.isfinite(probabilities).all():

        raise ValueError("Invalid probabilities.")

    return probabilities


# ============================================================
# CALIBRATE ON CLEAN DATA ONLY
# ============================================================

def calculate_thresholds(probabilities, labels):

    thresholds = {}

    print("\nCalculating fixed clean calibration thresholds...")

    for method in METHODS:

        scores = conformal.calculate_scores(

            probabilities,

            method,

            seed=SEED

        )

        true_scores = scores[

            torch.arange(len(labels)),

            labels

        ]

        thresholds[method] = {}

        for target in TARGET_COVERAGES:

            threshold = conformal.conformal_quantile(

                true_scores,

                target

            )

            thresholds[method][str(target)] = threshold

            print(

                method,

                f"{target * 100:.0f}%",

                f"threshold={threshold:.12f}"

            )

    return thresholds


# ============================================================
# EVALUATE ONE CONDITION
# ============================================================

def evaluate_condition(
    model_key,
    probabilities,
    labels,
    thresholds,
    corruption,
    severity
):

    metrics = conformal.classification_metrics(

        probabilities,

        labels

    )

    classification_result = {

        "model": model_key,

        "corruption": corruption,

        "severity": severity,

        "samples": len(labels),

        **metrics

    }

    conformal_results = []

    for method in METHODS:

        scores = conformal.calculate_scores(

            probabilities,

            method,

            seed=SEED + 1

        )

        for target in TARGET_COVERAGES:

            threshold = thresholds[
                method
            ][str(target)]

            result = conformal.evaluate_prediction_sets(

                scores,

                labels,

                threshold,

                method,

                target,

                "test"

            )

            result["model"] = model_key

            result["corruption"] = corruption

            result["severity"] = severity

            conformal_results.append(result)

    return {

        "classification": classification_result,

        "conformal": conformal_results

    }


# ============================================================
# SAVE JSON ATOMICALLY
# ============================================================

def save_json(path, data):

    temporary_file = path.with_suffix(".json.tmp")

    with open(

        temporary_file,

        "w",

        encoding="utf-8"

    ) as file:

        json.dump(

            data,

            file,

            indent=4,

            allow_nan=False

        )

    temporary_file.replace(path)


# ============================================================
# SAVE CSV
# ============================================================

def save_csv(path, rows):

    if not rows:

        return

    temporary_file = path.with_suffix(".csv.tmp")

    with open(

        temporary_file,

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

    temporary_file.replace(path)


# ============================================================
# EXPERIMENT FINGERPRINT
# ============================================================

def file_hash(path):

    digest = hashlib.sha256()

    with open(path, "rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):

            digest.update(block)

    return digest.hexdigest()


def experiment_signature(model_key):

    paths = [

        Path(__file__).resolve(),

        BASE_DIR / "resnet50_conformal_prediction.py",

        BASE_DIR / f"extract_{model_key}_features.py",

        METADATA_FILE,

        CHECKPOINT_DIR / MODEL_CONFIG[
            model_key
        ]["checkpoint"],

        FEATURE_DIR / f"calibration_{model_key}_classification.pt",

        FEATURE_DIR / f"test_{model_key}_classification.pt"

    ]

    hashes = {

        str(path): file_hash(path)

        for path in paths

    }

    settings = {

        "files": hashes,

        "seed": SEED,

        "corruptions": CORRUPTIONS,

        "methods": METHODS,

        "target_coverages": TARGET_COVERAGES,

        "torch_version": str(torch.__version__)

    }

    return hashlib.sha256(

        json.dumps(

            settings,

            sort_keys=True

        ).encode("utf-8")

    ).hexdigest()


# ============================================================
# LOAD PREVIOUS RESULTS
# ============================================================

def load_previous_results(path, signature):

    if not path.exists():

        return []

    with open(

        path,

        "r",

        encoding="utf-8"

    ) as file:

        data = json.load(file)

    if data["experiment_signature"] != signature:

        raise ValueError(

            "Experiment configuration changed. "

            "Use a new results directory instead of mixing runs."

        )

    return data["conditions"]


# ============================================================
# DISPLAY RESULTS
# ============================================================

def print_condition(result):

    metrics = result["classification"]

    print("\n" + "-" * 60)

    print("Model:", metrics["model"])

    print("Corruption:", metrics["corruption"])

    print("Severity:", metrics["severity"])

    print(

        "Accuracy:",

        f"{metrics['accuracy'] * 100:.4f}%"

    )

    print(

        "AUROC:",

        f"{metrics['auroc'] * 100:.4f}%"

    )

    print(

        "ECE:",

        f"{metrics['ece_15_bins'] * 100:.4f}%"

    )

    print(

        "Brier score:",

        f"{metrics['brier_score']:.6f}"

    )

    for row in result["conformal"]:

        print(

            row["method"],

            f"Target={row['target_coverage'] * 100:.0f}%",

            f"Coverage={row['empirical_coverage'] * 100:.4f}%",

            f"Set size={row['average_set_size']:.4f}"

        )

    print("-" * 60)


# ============================================================
# SAVE MODEL RESULTS
# ============================================================

def save_model_results(
    model_key,
    results,
    thresholds,
    signature,
    checkpoint
):

    json_path = (

        RESULT_DIR

        / f"{model_key}_robustness_results.json"

    )

    classification_path = (

        RESULT_DIR

        / f"{model_key}_classification_robustness.csv"

    )

    conformal_path = (

        RESULT_DIR

        / f"{model_key}_conformal_robustness.csv"

    )

    classification_rows = [

        result["classification"]

        for result in results

    ]

    conformal_rows = [

        row

        for result in results

        for row in result["conformal"]

    ]

    save_json(

        json_path,

        {

            "model": model_key,

            "checkpoint_epoch": checkpoint["epoch"],

            "experiment_signature": signature,

            "evaluation_type": "exploratory_test",

            "calibration_samples": 713,

            "test_samples": 618,

            "corruption_settings": CORRUPTIONS,

            "thresholds": thresholds,

            "completed_conditions": len(results),

            "conditions": results

        }

    )

    save_csv(

        classification_path,

        classification_rows

    )

    save_csv(

        conformal_path,

        conformal_rows

    )

    print("\nProgress saved:", json_path)

    print("Completed conditions:", len(results), "/ 13")


# ============================================================
# MAIN EXPERIMENT
# ============================================================

def run_experiment(model_key, smoke_test):

    start_time = time.time()

    print("=" * 65)

    print("CLASSIFICATION CORRUPTION ROBUSTNESS")

    print("=" * 65)

    print("Model:", MODEL_CONFIG[model_key]["name"])

    print("Device:", DEVICE)

    print("Batch size:", BATCH_SIZE)

    print("Smoke test:", smoke_test)

    calibration_metadata, test_metadata = load_metadata()

    classifier, checkpoint = load_classifier(model_key)

    calibration_features, calibration_labels = (

        load_saved_features(

            model_key,

            "calibration",

            calibration_metadata

        )

    )

    test_features, test_labels = load_saved_features(

        model_key,

        "test",

        test_metadata

    )

    # --------------------------------------------------------
    # FIXED CLEAN CALIBRATION
    # --------------------------------------------------------

    calibration_probabilities = predict_probabilities(

        classifier,

        calibration_features

    )

    thresholds = calculate_thresholds(

        calibration_probabilities,

        calibration_labels

    )

    del calibration_features

    gc.collect()

    # --------------------------------------------------------
    # LOAD IMAGE ENCODER
    # --------------------------------------------------------

    encode = load_encoder(model_key)

    # Verify on calibration images, not test images.

    verification_features, _ = load_saved_features(

        model_key,

        "calibration",

        calibration_metadata

    )

    verify_encoder(

        encode,

        calibration_metadata,

        verification_features

    )

    del verification_features

    gc.collect()

    # --------------------------------------------------------
    # SMOKE TEST
    # --------------------------------------------------------

    if smoke_test:

        sample_metadata = calibration_metadata.iloc[
            :4
        ].reset_index(drop=True)

        for corruption in CORRUPTIONS:

            features = extract_corrupted_features(

                model_key,

                encode,

                sample_metadata,

                corruption,

                1

            )

            probabilities = predict_probabilities(

                classifier,

                features

            )

            print(

                corruption,

                "PASSED",

                probabilities.shape

            )

        print("\nSMOKE TEST COMPLETED SUCCESSFULLY.")

        print("No test metrics or robustness results saved.")

        return

    # --------------------------------------------------------
    # RESUME PREVIOUS EXPERIMENT
    # --------------------------------------------------------

    signature = experiment_signature(model_key)

    result_file = (

        RESULT_DIR

        / f"{model_key}_robustness_results.json"

    )

    results = load_previous_results(

        result_file,

        signature

    )

    completed = {

        (

            result["classification"]["corruption"],

            result["classification"]["severity"]

        )

        for result in results

    }

    conditions = [("clean", 0)]

    for corruption in CORRUPTIONS:

        for severity in [1, 2, 3]:

            conditions.append(

                (corruption, severity)

            )

    # --------------------------------------------------------
    # RUN ALL CONDITIONS
    # --------------------------------------------------------

    for corruption, severity in conditions:

        if (corruption, severity) in completed:

            print(

                "\nSkipping completed condition:",

                corruption,

                severity

            )

            continue

        condition_start = time.time()

        print("\n" + "=" * 65)

        print("CORRUPTION:", corruption)

        print("SEVERITY:", severity)

        print("=" * 65)

        if corruption == "clean":

            features = test_features

        else:

            features = extract_corrupted_features(

                model_key,

                encode,

                test_metadata,

                corruption,

                severity

            )

        probabilities = predict_probabilities(

            classifier,

            features

        )

        result = evaluate_condition(

            model_key,

            probabilities,

            test_labels,

            thresholds,

            corruption,

            severity

        )

        result["classification"]["execution_minutes"] = (

            time.time() - condition_start

        ) / 60

        results.append(result)

        print_condition(result)

        save_model_results(

            model_key,

            results,

            thresholds,

            signature,

            checkpoint

        )

        del features

        del probabilities

        gc.collect()

    # --------------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------------

    print("\n" + "=" * 65)

    print("CORRUPTION ROBUSTNESS COMPLETED")

    print("=" * 65)

    print("Model:", model_key)

    print("Completed conditions:", len(results))

    print("Classification experiments:", len(results))

    print(

        "Conformal experiments:",

        sum(

            len(result["conformal"])

            for result in results

        )

    )

    print(

        "Execution time:",

        round((time.time() - start_time) / 60, 2),

        "minutes"

    )

    print("Results directory:", RESULT_DIR)

    print("Existing checkpoints preserved.")

    print("Existing clean features preserved.")

    print("Clean calibration thresholds remained fixed.")

    print("No retraining performed.")

    print("Evaluation is exploratory, not clinical validation.")


# ============================================================
# COMMAND LINE ARGUMENTS
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(

        "--model",

        required=True,

        choices=list(MODEL_CONFIG.keys())

    )

    parser.add_argument(

        "--smoke-test",

        action="store_true"

    )

    args = parser.parse_args()

    run_experiment(

        args.model,

        args.smoke_test

    )


if __name__ == "__main__":

    main()
