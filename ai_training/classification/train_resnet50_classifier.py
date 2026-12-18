
import json
import random
import time

from pathlib import Path

import numpy as np
import torch

import train_biomedclip_classifier as trainer


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

BASE_DIR = PROJECT_ROOT / "ai_training" / "classification"

FEATURE_DIR = BASE_DIR / "features"

CHECKPOINT_DIR = BASE_DIR / "checkpoints"

RESULT_DIR = BASE_DIR / "results"

CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

RESULT_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_FILE = (
    FEATURE_DIR / "train_resnet50_classification.pt"
)

VALIDATION_FILE = (
    FEATURE_DIR / "validation_resnet50_classification.pt"
)

BEST_MODEL_FILE = (
    CHECKPOINT_DIR / "best_resnet50_classifier.pth"
)

RESULT_FILE = (
    RESULT_DIR / "resnet50_validation_results.json"
)

INPUT_DIM = 2048

HIDDEN_DIM = 128

NUM_CLASSES = 2

CLASS_NAMES = ["NORMAL", "PNEUMONIA"]

MODEL_NAME = "ResNet50-ImageNet1K-V2"

SEED = 42

DEVICE = torch.device("cpu")


# ============================================================
# VERIFY DATASETS
# ============================================================

def verify_datasets():

    print("\nVerifying ResNet50 feature datasets...")

    patient_groups = {}

    preprocessing = None

    for split, expected_count, expected_classes in [

        ("train", 3327, [944, 2383]),

        ("validation", 713, [202, 511])

    ]:

        resnet_file = (

            FEATURE_DIR
            / f"{split}_resnet50_classification.pt"

        )

        biomedclip_file = (

            FEATURE_DIR
            / f"{split}_biomedclip_classification.pt"

        )

        resnet_data = torch.load(

            resnet_file,

            map_location="cpu",

            weights_only=True

        )

        biomedclip_data = torch.load(

            biomedclip_file,

            map_location="cpu",

            weights_only=True

        )

        features = resnet_data["image_features"]

        labels = resnet_data["labels"]

        # ----------------------------------------------------
        # FEATURE VALIDATION
        # ----------------------------------------------------

        if features.shape != (
            expected_count,
            INPUT_DIM
        ):

            raise ValueError(
                f"{split}: Invalid feature shape."
            )

        if labels.shape != (expected_count,):

            raise ValueError(
                f"{split}: Invalid label shape."
            )

        if not torch.isfinite(features).all():

            raise ValueError(
                f"{split}: Non-finite features detected."
            )

        if not torch.isin(
            labels,
            torch.tensor([0, 1])
        ).all():

            raise ValueError(
                f"{split}: Invalid class labels."
            )

        if resnet_data["model_name"] != MODEL_NAME:

            raise ValueError(
                f"{split}: Incorrect encoder."
            )

        if resnet_data["split"] != split:

            raise ValueError(
                f"{split}: Incorrect split metadata."
            )

        if list(resnet_data["class_names"]) != CLASS_NAMES:

            raise ValueError(
                f"{split}: Incorrect class order."
            )

        # ----------------------------------------------------
        # CLASS DISTRIBUTION
        # ----------------------------------------------------

        class_counts = [

            int((labels == 0).sum()),

            int((labels == 1).sum())

        ]

        if class_counts != expected_classes:

            raise ValueError(
                f"{split}: Class distribution mismatch."
            )

        # ----------------------------------------------------
        # FEATURE NORMALIZATION
        # ----------------------------------------------------

        norms = features.norm(dim=1)

        if not torch.allclose(

            norms,

            torch.ones_like(norms),

            atol=1e-5

        ):

            raise ValueError(
                f"{split}: Feature normalization mismatch."
            )

        # ----------------------------------------------------
        # VERIFY ALIGNMENT WITH BIOMEDCLIP
        # ----------------------------------------------------

        if not torch.equal(

            labels,

            biomedclip_data["labels"]

        ):

            raise ValueError(
                f"{split}: Label alignment mismatch."
            )

        resnet_paths = [

            Path(str(path)).resolve()

            for path in resnet_data["image_paths"]

        ]

        if "image_paths" in biomedclip_data:

            bio_paths = [

                Path(str(path)).resolve()

                for path in biomedclip_data["image_paths"]

            ]

            if resnet_paths != bio_paths:

                raise ValueError(
                    f"{split}: Image order mismatch."
                )

            print(f"{split}: Image order verified.")

        else:

            print(
                f"{split}: BioMedCLIP image paths unavailable."
            )

        if len(resnet_data["patient_ids"]) != expected_count:

            raise ValueError(
                f"{split}: Group metadata count mismatch."
            )

        if "patient_ids" in biomedclip_data:

            if list(resnet_data["patient_ids"]) != list(
                biomedclip_data["patient_ids"]
            ):

                raise ValueError(
                    f"{split}: Group alignment mismatch."
                )

        patient_groups[split] = set(
            resnet_data["patient_ids"]
        )

        # ----------------------------------------------------
        # VERIFY PREPROCESSING
        # ----------------------------------------------------

        if preprocessing is None:

            preprocessing = resnet_data["preprocessing"]

        elif preprocessing != resnet_data["preprocessing"]:

            raise ValueError(
                "Training/validation preprocessing mismatch."
            )

        # ----------------------------------------------------
        # DISPLAY SUMMARY
        # ----------------------------------------------------

        print("\nSplit:", split)

        print("Feature shape:", features.shape)

        print("Label shape:", labels.shape)

        print("NORMAL:", class_counts[0])

        print("PNEUMONIA:", class_counts[1])

        print("Mean feature norm:", norms.mean().item())

        print("Label alignment: MATCH")

        del resnet_data

        del biomedclip_data

    # --------------------------------------------------------
    # CHECK CROSS-SPLIT GROUP OVERLAP
    # --------------------------------------------------------

    overlap = (

        patient_groups["train"]

        & patient_groups["validation"]

    )

    print(
        "\nTraining/validation inferred group overlap:",
        len(overlap)
    )

    if overlap:

        raise ValueError(
            "Training/validation group overlap detected."
        )

    print("\nDataset verification completed.")

    return preprocessing


# ============================================================
# MAIN TRAINING
# ============================================================

def main():

    start_time = time.time()

    print("=" * 65)

    print("RESNET50 PNEUMONIA CLASSIFIER TRAINING")

    print("=" * 65)

    preprocessing = verify_datasets()

    # --------------------------------------------------------
    # REUSE EXISTING TRAINING IMPLEMENTATION
    # --------------------------------------------------------

    trainer.TRAIN_FILE = TRAIN_FILE

    trainer.VALIDATION_FILE = VALIDATION_FILE

    trainer.BEST_MODEL_FILE = BEST_MODEL_FILE

    trainer.RESULT_FILE = RESULT_FILE

    trainer.INPUT_DIM = INPUT_DIM

    trainer.HIDDEN_DIM = HIDDEN_DIM

    trainer.NUM_CLASSES = NUM_CLASSES

    trainer.DEVICE = DEVICE

    trainer.EPOCHS = 100

    trainer.BATCH_SIZE = 64

    trainer.LEARNING_RATE = 0.001

    trainer.WEIGHT_DECAY = 0.0001

    trainer.PATIENCE = 15

    # --------------------------------------------------------
    # RESET RANDOM SEEDS
    # --------------------------------------------------------

    random.seed(SEED)

    np.random.seed(SEED)

    torch.manual_seed(SEED)

    torch.set_num_threads(4)

    # --------------------------------------------------------
    # DISPLAY CONFIGURATION
    # --------------------------------------------------------

    print("\nTraining configuration")

    print("Encoder:", MODEL_NAME)

    print("Device:", DEVICE)

    print("Input dimension:", INPUT_DIM)

    print("Hidden dimension:", HIDDEN_DIM)

    print("Output classes:", NUM_CLASSES)

    print("Epochs:", trainer.EPOCHS)

    print("Batch size:", trainer.BATCH_SIZE)

    print("Learning rate:", trainer.LEARNING_RATE)

    print("Weight decay:", trainer.WEIGHT_DECAY)

    print("Patience:", trainer.PATIENCE)

    print("Seed:", SEED)

    trainable_parameters = (

        INPUT_DIM * HIDDEN_DIM

        + HIDDEN_DIM

        + HIDDEN_DIM * NUM_CLASSES

        + NUM_CLASSES

    )

    print(
        "Trainable classifier parameters:",
        trainable_parameters
    )

    # --------------------------------------------------------
    # TRAIN CLASSIFIER
    # --------------------------------------------------------

    print(
        "\nReusing BioMedCLIP training implementation "
        "with ResNet50 features."
    )

    trainer.main()

    # --------------------------------------------------------
    # UPDATE CHECKPOINT METADATA
    # --------------------------------------------------------

    checkpoint = torch.load(

        BEST_MODEL_FILE,

        map_location="cpu",

        weights_only=True

    )

    checkpoint["model_name"] = MODEL_NAME

    checkpoint["preprocessing"] = preprocessing

    checkpoint["dropout"] = 0.3

    checkpoint["positive_class_index"] = 1

    checkpoint["encoder_frozen"] = True

    checkpoint["trainable_parameters"] = (
        trainable_parameters
    )

    temporary_file = BEST_MODEL_FILE.with_suffix(
        ".pth.tmp"
    )

    torch.save(

        checkpoint,

        temporary_file

    )

    temporary_file.replace(BEST_MODEL_FILE)

    # --------------------------------------------------------
    # UPDATE RESULTS
    # --------------------------------------------------------

    with open(

        RESULT_FILE,

        "r",

        encoding="utf-8"

    ) as file:

        results = json.load(file)

    results["model"] = (
        "ResNet50 frozen image encoder + MLP"
    )

    results["encoder"] = MODEL_NAME

    results["encoder_frozen"] = True

    results["classifier_architecture"] = (
        "2048 -> 128 -> 2"
    )

    results["trainable_parameters"] = (
        trainable_parameters
    )

    results["preprocessing"] = preprocessing

    results["training_configuration"] = {

        "input_dim": INPUT_DIM,

        "hidden_dim": HIDDEN_DIM,

        "num_classes": NUM_CLASSES,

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

    elapsed_minutes = (
        time.time() - start_time
    ) / 60

    results["execution_time_minutes"] = (
        elapsed_minutes
    )

    with open(

        RESULT_FILE,

        "w",

        encoding="utf-8"

    ) as file:

        json.dump(

            results,

            file,

            indent=4,

            allow_nan=False

        )

    # --------------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------------

    print("\n" + "=" * 65)

    print("RESNET50 CLASSIFIER TRAINING COMPLETED")

    print("=" * 65)

    print("Best epoch:", results["best_epoch"])

    print("\nValidation metrics:")

    print(

        json.dumps(

            results["validation_metrics"],

            indent=4

        )

    )

    print(

        "\nExecution time:",

        f"{elapsed_minutes:.2f} minutes"

    )

    print("\nCheckpoint:", BEST_MODEL_FILE)

    print("Results:", RESULT_FILE)

    print("\nExisting BioMedCLIP checkpoint preserved.")

    print("Existing MedCLIP checkpoints preserved.")

    print("Calibration and test data were not used.")


if __name__ == "__main__":

    main()
