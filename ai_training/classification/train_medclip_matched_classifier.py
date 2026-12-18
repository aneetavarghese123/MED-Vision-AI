
import json
import random

import numpy as np
import torch

import train_biomedclip_classifier as trainer


# =====================================================
# CONFIGURATION
# =====================================================

BASE_DIR = trainer.BASE_DIR

FEATURE_DIR = BASE_DIR / "features"
CHECKPOINT_DIR = BASE_DIR / "checkpoints"
RESULT_DIR = BASE_DIR / "results"

TRAIN_FILE = (
    FEATURE_DIR / "train_medclip_classification.pt"
)

VALIDATION_FILE = (
    FEATURE_DIR / "validation_medclip_classification.pt"
)

BEST_MODEL_FILE = (
    CHECKPOINT_DIR / "best_medclip_matched_classifier.pth"
)

RESULT_FILE = (
    RESULT_DIR / "medclip_matched_validation_results.json"
)

SEED = 42

EXPECTED_CLASS_NAMES = ["NORMAL", "PNEUMONIA"]


# =====================================================
# VERIFY MATCHED DATASETS
# =====================================================

def verify_datasets():

    print("\nVerifying matched datasets...")

    patient_groups = {}

    for split, expected_count in [
        ("train", 3327),
        ("validation", 713)
    ]:

        biomedclip_file = (
            FEATURE_DIR
            / f"{split}_biomedclip_classification.pt"
        )

        medclip_file = (
            FEATURE_DIR
            / f"{split}_medclip_classification.pt"
        )

        biomedclip = torch.load(
            biomedclip_file,
            map_location="cpu",
            weights_only=True
        )

        medclip = torch.load(
            medclip_file,
            map_location="cpu",
            weights_only=True
        )

        for name, data in [
            ("BioMedCLIP", biomedclip),
            ("MedCLIP", medclip)
        ]:

            features = data["image_features"]

            labels = data["labels"]

            if features.shape != (expected_count, 512):

                raise ValueError(
                    f"{name}: Invalid {split} feature shape."
                )

            if labels.shape != (expected_count,):

                raise ValueError(
                    f"{name}: Invalid label shape."
                )

            if not torch.isfinite(features).all():

                raise ValueError(
                    f"{name}: Non-finite features."
                )

            if "class_names" in data:

                if list(data["class_names"]) != EXPECTED_CLASS_NAMES:

                    raise ValueError(
                        f"{name}: Incorrect class order."
                    )

        if not torch.equal(
            biomedclip["labels"],
            medclip["labels"]
        ):

            raise ValueError(
                f"{split}: Label order does not match."
            )

        if "image_paths" in biomedclip:

            from pathlib import Path

            bio_paths = [
                Path(str(path)).resolve()
                for path in biomedclip["image_paths"]
            ]

            med_paths = [
                Path(str(path)).resolve()
                for path in medclip["image_paths"]
            ]

            if bio_paths != med_paths:

                raise ValueError(
                    f"{split}: Image paths do not match."
                )

            print(f"{split}: Image order verified.")

        else:

            print(
                f"{split}: BioMedCLIP image paths unavailable. "
                "Only label alignment verified."
            )

        if "patient_ids" in biomedclip:

            if list(biomedclip["patient_ids"]) != list(
                medclip["patient_ids"]
            ):

                raise ValueError(
                    f"{split}: Patient group order mismatch."
                )

        patient_groups[split] = set(
            medclip["patient_ids"]
        )

        print(f"\nSplit: {split}")

        print("BioMedCLIP:", biomedclip["image_features"].shape)

        print("MedCLIP:", medclip["image_features"].shape)

        print("Label alignment: MATCH")

        print("Samples:", expected_count)

    overlap = (
        patient_groups["train"]
        & patient_groups["validation"]
    )

    print("\nTraining/validation group overlap:", len(overlap))

    if overlap:

        raise ValueError(
            "Training and validation group overlap detected."
        )

    print("\nDataset verification completed.")


# =====================================================
# MAIN TRAINING
# =====================================================

def main():

    print("=" * 65)

    print("MATCHED MEDCLIP CLASSIFIER TRAINING")

    print("=" * 65)

    verify_datasets()

    # -------------------------------------------------
    # REUSE THE EXACT BIOMEDCLIP TRAINING IMPLEMENTATION
    # -------------------------------------------------

    trainer.TRAIN_FILE = TRAIN_FILE

    trainer.VALIDATION_FILE = VALIDATION_FILE

    trainer.BEST_MODEL_FILE = BEST_MODEL_FILE

    trainer.RESULT_FILE = RESULT_FILE

    # -------------------------------------------------
    # RESET RANDOM SEEDS
    # -------------------------------------------------

    random.seed(SEED)

    np.random.seed(SEED)

    torch.manual_seed(SEED)

    torch.set_num_threads(4)

    # -------------------------------------------------
    # DISPLAY MATCHED CONFIGURATION
    # -------------------------------------------------

    print("\nMatched configuration")

    print("Device:", trainer.DEVICE)

    print("Input dimension:", trainer.INPUT_DIM)

    print("Hidden dimension:", trainer.HIDDEN_DIM)

    print("Output classes:", trainer.NUM_CLASSES)

    print("Epochs:", trainer.EPOCHS)

    print("Batch size:", trainer.BATCH_SIZE)

    print("Learning rate:", trainer.LEARNING_RATE)

    print("Weight decay:", trainer.WEIGHT_DECAY)

    print("Patience:", trainer.PATIENCE)

    print("Seed:", SEED)

    # -------------------------------------------------
    # TRAIN MATCHED CLASSIFIER
    # -------------------------------------------------

    print(
        "\nReusing BioMedCLIP training implementation "
        "with MedCLIP features."
    )

    trainer.main()

    # -------------------------------------------------
    # UPDATE RESULT METADATA
    # -------------------------------------------------

    with open(
        RESULT_FILE,
        "r",
        encoding="utf-8"
    ) as file:

        results = json.load(file)

    results["model"] = (
        "MedCLIP frozen image encoder + matched MLP"
    )

    results["encoder"] = "MedCLIP-ViT"

    results["comparison_type"] = (
        "Matched classifier architecture"
    )

    results["training_configuration"] = {

        "input_dim": trainer.INPUT_DIM,

        "hidden_dim": trainer.HIDDEN_DIM,

        "num_classes": trainer.NUM_CLASSES,

        "dropout": 0.3,

        "epochs": trainer.EPOCHS,

        "batch_size": trainer.BATCH_SIZE,

        "learning_rate": trainer.LEARNING_RATE,

        "weight_decay": trainer.WEIGHT_DECAY,

        "patience": trainer.PATIENCE,

        "optimizer": "AdamW",

        "loss": "Weighted CrossEntropyLoss",

        "scheduler": None,

        "model_selection": "Validation AUROC",

        "seed": SEED

    }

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

    # -------------------------------------------------
    # FINAL RESULTS
    # -------------------------------------------------

    print("\n" + "=" * 65)

    print("MATCHED MEDCLIP TRAINING COMPLETED")

    print("=" * 65)

    print("Best epoch:", results["best_epoch"])

    print("\nValidation metrics:")

    print(
        json.dumps(
            results["validation_metrics"],
            indent=4
        )
    )

    print("\nMatched checkpoint:", BEST_MODEL_FILE)

    print("Matched results:", RESULT_FILE)

    print("\nOriginal MedCLIP checkpoint preserved.")

    print("Original BioMedCLIP checkpoint preserved.")

    print("Calibration and test data were not used.")


if __name__ == "__main__":

    main()
