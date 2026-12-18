
import json

import torch

import train_resnet50_classifier as trainer


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = trainer.BASE_DIR

FEATURE_DIR = BASE_DIR / "features"

CHECKPOINT_DIR = BASE_DIR / "checkpoints"

RESULT_DIR = BASE_DIR / "results"

TRAIN_FILE = (
    FEATURE_DIR
    / "train_densenet121_classification.pt"
)

VALIDATION_FILE = (
    FEATURE_DIR
    / "validation_densenet121_classification.pt"
)

BEST_MODEL_FILE = (
    CHECKPOINT_DIR
    / "best_densenet121_classifier.pth"
)

RESULT_FILE = (
    RESULT_DIR
    / "densenet121_validation_results.json"
)

INPUT_DIM = 1024

HIDDEN_DIM = 128

NUM_CLASSES = 2

MODEL_NAME = "DenseNet121-ImageNet1K-V1"

CLASS_NAMES = ["NORMAL", "PNEUMONIA"]

DEVICE = torch.device("cpu")

SEED = 42


# ============================================================
# VERIFY DENSENET121 DATASETS
# ============================================================

def verify_datasets():

    print("\nVerifying DenseNet121 feature datasets...")

    groups = {}

    preprocessing = None

    expected_counts = {

        "train": 3327,

        "validation": 713

    }

    expected_classes = {

        "train": [944, 2383],

        "validation": [202, 511]

    }

    for split in ["train", "validation"]:

        dense_file = (

            FEATURE_DIR

            / f"{split}_densenet121_classification.pt"

        )

        bio_file = (

            FEATURE_DIR

            / f"{split}_biomedclip_classification.pt"

        )

        dense_data = torch.load(

            dense_file,

            map_location="cpu",

            weights_only=True

        )

        bio_data = torch.load(

            bio_file,

            map_location="cpu",

            weights_only=True

        )

        features = dense_data["image_features"]

        labels = dense_data["labels"]

        expected_count = expected_counts[split]

        # ----------------------------------------------------
        # VERIFY FEATURE SHAPE
        # ----------------------------------------------------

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

            raise ValueError(
                f"{split}: Non-finite features detected."
            )

        if not torch.isin(
            labels,
            torch.tensor([0, 1])
        ).all():

            raise ValueError(
                f"{split}: Invalid labels."
            )

        # ----------------------------------------------------
        # VERIFY MODEL METADATA
        # ----------------------------------------------------

        if dense_data["model_name"] != MODEL_NAME:

            raise ValueError("Incorrect encoder name.")

        if dense_data["split"] != split:

            raise ValueError("Incorrect split.")

        if list(dense_data["class_names"]) != CLASS_NAMES:

            raise ValueError("Incorrect class order.")

        # ----------------------------------------------------
        # VERIFY CLASS DISTRIBUTION
        # ----------------------------------------------------

        class_counts = [

            int((labels == 0).sum()),

            int((labels == 1).sum())

        ]

        if class_counts != expected_classes[split]:

            raise ValueError(
                f"{split}: Class distribution mismatch."
            )

        # ----------------------------------------------------
        # VERIFY FEATURE NORMALIZATION
        # ----------------------------------------------------

        norms = features.norm(dim=1)

        if not torch.allclose(

            norms,

            torch.ones_like(norms),

            atol=1e-5

        ):

            raise ValueError(
                f"{split}: Feature normalization failed."
            )

        # ----------------------------------------------------
        # VERIFY LABEL ALIGNMENT
        # ----------------------------------------------------

        if not torch.equal(

            labels,

            bio_data["labels"]

        ):

            raise ValueError(
                f"{split}: Label alignment mismatch."
            )

        # ----------------------------------------------------
        # VERIFY IMAGE ORDER
        # ----------------------------------------------------

        from pathlib import Path

        dense_paths = [

            Path(str(path)).resolve()

            for path in dense_data["image_paths"]

        ]

        if len(dense_paths) != expected_count:

            raise ValueError(
                f"{split}: Image path count mismatch."
            )

        if "image_paths" in bio_data:

            bio_paths = [

                Path(str(path)).resolve()

                for path in bio_data["image_paths"]

            ]

            if dense_paths != bio_paths:

                raise ValueError(
                    f"{split}: Image order mismatch."
                )

            print(f"{split}: Image order verified.")

        else:

            print(
                f"{split}: BioMedCLIP image paths unavailable."
            )

        # ----------------------------------------------------
        # VERIFY GROUP ALIGNMENT
        # ----------------------------------------------------

        if len(dense_data["patient_ids"]) != expected_count:

            raise ValueError(
                f"{split}: Group count mismatch."
            )

        if "patient_ids" in bio_data:

            if list(dense_data["patient_ids"]) != list(
                bio_data["patient_ids"]
            ):

                raise ValueError(
                    f"{split}: Group alignment mismatch."
                )

        groups[split] = set(
            dense_data["patient_ids"]
        )

        # ----------------------------------------------------
        # VERIFY PREPROCESSING
        # ----------------------------------------------------

        if preprocessing is None:

            preprocessing = dense_data["preprocessing"]

        elif preprocessing != dense_data["preprocessing"]:

            raise ValueError(
                "Training/validation preprocessing mismatch."
            )

        # ----------------------------------------------------
        # DISPLAY RESULTS
        # ----------------------------------------------------

        print("\nSplit:", split)

        print("Feature shape:", features.shape)

        print("Label shape:", labels.shape)

        print("NORMAL:", class_counts[0])

        print("PNEUMONIA:", class_counts[1])

        print("Mean feature norm:", norms.mean().item())

        print("Label alignment: MATCH")

        del dense_data

        del bio_data

    # --------------------------------------------------------
    # VERIFY CROSS-SPLIT GROUP SEPARATION
    # --------------------------------------------------------

    overlap = (

        groups["train"]

        & groups["validation"]

    )

    print(

        "\nTraining/validation inferred group overlap:",

        len(overlap)

    )

    if overlap:

        raise ValueError(
            "Cross-split group overlap detected."
        )

    print("\nDataset verification completed.")

    return preprocessing


# ============================================================
# MAIN TRAINING
# ============================================================

def main():

    print("=" * 65)

    print("DENSENET121 PNEUMONIA CLASSIFIER TRAINING")

    print("=" * 65)

    # --------------------------------------------------------
    # CONFIGURE EXISTING TRAINING WRAPPER
    # --------------------------------------------------------

    trainer.TRAIN_FILE = TRAIN_FILE

    trainer.VALIDATION_FILE = VALIDATION_FILE

    trainer.BEST_MODEL_FILE = BEST_MODEL_FILE

    trainer.RESULT_FILE = RESULT_FILE

    trainer.INPUT_DIM = INPUT_DIM

    trainer.HIDDEN_DIM = HIDDEN_DIM

    trainer.NUM_CLASSES = NUM_CLASSES

    trainer.MODEL_NAME = MODEL_NAME

    trainer.CLASS_NAMES = CLASS_NAMES

    trainer.DEVICE = DEVICE

    trainer.SEED = SEED

    trainer.verify_datasets = verify_datasets

    # --------------------------------------------------------
    # TRAIN CLASSIFIER
    # --------------------------------------------------------

    trainer.main()

    # --------------------------------------------------------
    # UPDATE RESULT METADATA
    # --------------------------------------------------------

    with open(

        RESULT_FILE,

        "r",

        encoding="utf-8"

    ) as file:

        results = json.load(file)

    results["model"] = (
        "DenseNet121 frozen image encoder + MLP"
    )

    results["encoder"] = MODEL_NAME

    results["classifier_architecture"] = (
        "1024 -> 128 -> 2"
    )

    results["encoder_frozen"] = True

    results["trainable_parameters"] = (

        INPUT_DIM * HIDDEN_DIM

        + HIDDEN_DIM

        + HIDDEN_DIM * NUM_CLASSES

        + NUM_CLASSES

    )

    temporary_file = RESULT_FILE.with_suffix(
        ".json.tmp"
    )

    with open(

        temporary_file,

        "w",

        encoding="utf-8"

    ) as file:

        json.dump(

            results,

            file,

            indent=4,

            allow_nan=False

        )

    temporary_file.replace(RESULT_FILE)

    # --------------------------------------------------------
    # VERIFY SAVED CHECKPOINT
    # --------------------------------------------------------

    checkpoint = torch.load(

        BEST_MODEL_FILE,

        map_location="cpu",

        weights_only=True

    )

    if checkpoint["input_dim"] != INPUT_DIM:

        raise ValueError(
            "Saved checkpoint input dimension mismatch."
        )

    if checkpoint["model_name"] != MODEL_NAME:

        raise ValueError(
            "Saved checkpoint encoder mismatch."
        )

    if checkpoint["hidden_dim"] != HIDDEN_DIM:

        raise ValueError(
            "Saved checkpoint hidden dimension mismatch."
        )

    if list(checkpoint["class_names"]) != CLASS_NAMES:

        raise ValueError(
            "Saved checkpoint class order mismatch."
        )

    # --------------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------------

    print("\n" + "=" * 65)

    print("DENSENET121 CLASSIFIER TRAINING COMPLETED")

    print("=" * 65)

    print("Encoder:", MODEL_NAME)

    print("Best epoch:", results["best_epoch"])

    print(
        "Classifier architecture:",
        results["classifier_architecture"]
    )

    print(
        "Trainable parameters:",
        results["trainable_parameters"]
    )

    print("\nValidation metrics:")

    print(

        json.dumps(

            results["validation_metrics"],

            indent=4

        )

    )

    print("\nCheckpoint:", BEST_MODEL_FILE)

    print("Results:", RESULT_FILE)

    print("\nExisting ResNet50 checkpoint preserved.")

    print("Existing BioMedCLIP checkpoint preserved.")

    print("Existing MedCLIP checkpoints preserved.")

    print("Calibration and test data were not used.")


if __name__ == "__main__":

    main()
