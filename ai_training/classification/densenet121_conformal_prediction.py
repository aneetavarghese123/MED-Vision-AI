
import json

import torch

import resnet50_conformal_prediction as conformal


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = conformal.BASE_DIR

FEATURE_DIR = BASE_DIR / "features"

CHECKPOINT_DIR = BASE_DIR / "checkpoints"

RESULT_DIR = BASE_DIR / "results"

CHECKPOINT_FILE = (
    CHECKPOINT_DIR
    / "best_densenet121_classifier.pth"
)

JSON_FILE = (
    RESULT_DIR
    / "densenet121_conformal_results.json"
)

CSV_FILE = (
    RESULT_DIR
    / "densenet121_conformal_results.csv"
)

DEVICE = torch.device("cpu")

MODEL_NAME = "DenseNet121-ImageNet1K-V1"

INPUT_DIM = 1024

CLASS_NAMES = ["NORMAL", "PNEUMONIA"]

TARGET_COVERAGES = [0.90, 0.95]

METHODS = [
    "LAC",
    "APS",
    "Randomized_APS"
]

RUN_EXPLORATORY_TEST = False

SEED = 42

torch.manual_seed(SEED)

torch.set_num_threads(4)


# ============================================================
# LOAD DENSENET121 FEATURES
# ============================================================

def load_features(split, checkpoint):

    expected_counts = {

        "train": 3327,

        "validation": 713,

        "calibration": 713,

        "test": 618

    }

    expected_classes = {

        "train": [944, 2383],

        "validation": [202, 511],

        "calibration": [202, 511],

        "test": [231, 387]

    }

    file_path = (

        FEATURE_DIR

        / f"{split}_densenet121_classification.pt"

    )

    data = torch.load(

        file_path,

        map_location="cpu",

        weights_only=True

    )

    features = data["image_features"].float()

    labels = data["labels"].long()

    expected_count = expected_counts[split]

    # --------------------------------------------------------
    # VERIFY FEATURE SHAPE
    # --------------------------------------------------------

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
            "Non-finite features detected."
        )

    if not torch.isin(
        labels,
        torch.tensor([0, 1])
    ).all():

        raise ValueError(
            "Invalid class labels."
        )

    # --------------------------------------------------------
    # VERIFY METADATA
    # --------------------------------------------------------

    if data["split"] != split:

        raise ValueError(
            "Incorrect split metadata."
        )

    if data["model_name"] != MODEL_NAME:

        raise ValueError(
            "Incorrect encoder name."
        )

    if list(data["class_names"]) != CLASS_NAMES:

        raise ValueError(
            "Incorrect class order."
        )

    if data["preprocessing"] != checkpoint["preprocessing"]:

        raise ValueError(
            "Preprocessing mismatch."
        )

    if len(data["patient_ids"]) != expected_count:

        raise ValueError(
            "Group metadata count mismatch."
        )

    if len(data["image_paths"]) != expected_count:

        raise ValueError(
            "Image path count mismatch."
        )

    # --------------------------------------------------------
    # VERIFY CLASS DISTRIBUTION
    # --------------------------------------------------------

    class_counts = [

        int((labels == 0).sum()),

        int((labels == 1).sum())

    ]

    if class_counts != expected_classes[split]:

        raise ValueError(
            "Class distribution mismatch."
        )

    # --------------------------------------------------------
    # VERIFY FEATURE NORMALIZATION
    # --------------------------------------------------------

    norms = features.norm(dim=1)

    if not torch.allclose(

        norms,

        torch.ones_like(norms),

        atol=1e-5

    ):

        raise ValueError(
            "Feature normalization mismatch."
        )

    # --------------------------------------------------------
    # DISPLAY DATASET SUMMARY
    # --------------------------------------------------------

    print("\nLoaded:", file_path.name)

    print("Feature shape:", features.shape)

    print("Label shape:", labels.shape)

    print("NORMAL:", class_counts[0])

    print("PNEUMONIA:", class_counts[1])

    print("Mean feature norm:", norms.mean().item())

    return features, labels, set(data["patient_ids"])


# ============================================================
# MAIN FUNCTION
# ============================================================

def main():

    print("=" * 65)

    print("DENSENET121 CONFORMAL PREDICTION")

    print("=" * 65)

    # --------------------------------------------------------
    # CONFIGURE EXISTING CONFORMAL IMPLEMENTATION
    # --------------------------------------------------------

    conformal.CHECKPOINT_FILE = CHECKPOINT_FILE

    conformal.JSON_FILE = JSON_FILE

    conformal.CSV_FILE = CSV_FILE

    conformal.DEVICE = DEVICE

    conformal.MODEL_NAME = MODEL_NAME

    conformal.INPUT_DIM = INPUT_DIM

    conformal.CLASS_NAMES = CLASS_NAMES

    conformal.METHODS = METHODS

    conformal.TARGET_COVERAGES = TARGET_COVERAGES

    conformal.RUN_EXPLORATORY_TEST = RUN_EXPLORATORY_TEST

    conformal.SEED = SEED

    conformal.load_features = load_features

    # --------------------------------------------------------
    # RUN CONFORMAL PREDICTION
    # --------------------------------------------------------

    conformal.main()

    # --------------------------------------------------------
    # UPDATE DENSENET121 RESULT METADATA
    # --------------------------------------------------------

    with open(

        JSON_FILE,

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

    results["trainable_parameters"] = 131458

    temporary_file = JSON_FILE.with_suffix(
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

    temporary_file.replace(JSON_FILE)

    # --------------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------------

    print("\n" + "=" * 65)

    print("DENSENET121 CONFORMAL PREDICTION COMPLETED")

    print("=" * 65)

    print("Encoder:", MODEL_NAME)

    print(
        "Classifier architecture:",
        results["classifier_architecture"]
    )

    print(
        "Best checkpoint epoch:",
        results["checkpoint_epoch"]
    )

    print("\nCalibration metrics:")

    print(

        json.dumps(

            results["calibration_metrics"],

            indent=4

        )

    )

    print("\nJSON results:", JSON_FILE)

    print("CSV results:", CSV_FILE)

    print("\nExisting ResNet50 results preserved.")

    print("Existing BioMedCLIP results preserved.")

    print("Existing MedCLIP results preserved.")

    if not RUN_EXPLORATORY_TEST:

        print("Test evaluation skipped.")

    print(
        "Calibration coverage is an in-sample diagnostic."
    )


if __name__ == "__main__":

    main()
