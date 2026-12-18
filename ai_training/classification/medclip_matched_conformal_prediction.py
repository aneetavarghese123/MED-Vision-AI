
import torch
import torch.nn as nn

import medclip_conformal_prediction as conformal


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = conformal.BASE_DIR

CHECKPOINT_FILE = (
    BASE_DIR
    / "checkpoints"
    / "best_medclip_matched_classifier.pth"
)

JSON_FILE = (
    BASE_DIR
    / "results"
    / "medclip_matched_conformal_results.json"
)

CSV_FILE = (
    BASE_DIR
    / "results"
    / "medclip_matched_conformal_results.csv"
)

DEVICE = torch.device("cpu")

CLASS_NAMES = ["NORMAL", "PNEUMONIA"]


# ============================================================
# MATCHED CLASSIFIER ARCHITECTURE
# ============================================================

class MatchedMedCLIPClassifier(nn.Module):

    def __init__(
        self,
        input_dim,
        hidden_dim,
        num_classes
    ):

        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(input_dim, hidden_dim),

            nn.ReLU(),

            nn.Dropout(0.3),

            nn.Linear(hidden_dim, num_classes)

        )

    def forward(self, x):

        return self.network(x)


# ============================================================
# LOAD MATCHED CLASSIFIER
# ============================================================

def load_matched_model():

    print("\nLoading matched MedCLIP classifier...")

    checkpoint = torch.load(

        CHECKPOINT_FILE,

        map_location=DEVICE,

        weights_only=True

    )

    model = MatchedMedCLIPClassifier(

        input_dim=checkpoint["input_dim"],

        hidden_dim=checkpoint["hidden_dim"],

        num_classes=checkpoint["num_classes"]

    ).to(DEVICE)

    model.load_state_dict(

        checkpoint["model_state_dict"],

        strict=True

    )

    model.eval()

    if list(checkpoint["class_names"]) != CLASS_NAMES:

        raise ValueError("Incorrect class order.")

    # The original matched checkpoint does not store
    # preprocessing metadata. Recover it from the
    # training feature file.

    train_file = (

        BASE_DIR
        / "features"
        / "train_medclip_classification.pt"

    )

    train_data = torch.load(

        train_file,

        map_location=DEVICE,

        weights_only=True

    )

    checkpoint["preprocessing"] = (
        train_data["preprocessing"]
    )

    del train_data

    print("Checkpoint loaded successfully.")

    print("Best epoch:", checkpoint["epoch"])

    print("Class names:", checkpoint["class_names"])

    print("Model architecture:")

    print(model)

    return model, checkpoint


# ============================================================
# VERIFY CALIBRATION GROUPS
# ============================================================

def verify_calibration_groups():

    feature_dir = BASE_DIR / "features"

    groups = {}

    for split in [
        "train",
        "validation",
        "calibration"
    ]:

        data = torch.load(

            feature_dir
            / f"{split}_medclip_classification.pt",

            map_location="cpu",

            weights_only=True

        )

        groups[split] = set(data["patient_ids"])

        del data

    for split in ["train", "validation"]:

        overlap = (
            groups[split]
            & groups["calibration"]
        )

        print(
            f"{split}/calibration group overlap:",
            len(overlap)
        )

        if overlap:

            raise ValueError(
                "Calibration group overlap detected."
            )


# ============================================================
# MAIN FUNCTION
# ============================================================

def main():

    print("=" * 60)

    print("MATCHED MEDCLIP CONFORMAL PREDICTION")

    print("=" * 60)

    verify_calibration_groups()

    # Reuse the existing conformal implementation.

    conformal.CHECKPOINT_FILE = CHECKPOINT_FILE

    conformal.JSON_FILE = JSON_FILE

    conformal.CSV_FILE = CSV_FILE

    conformal.load_model = load_matched_model

    conformal.RUN_EXPLORATORY_TEST = False

    conformal.main()

    # Update the model name in the saved results.

    import json

    with open(
        JSON_FILE,
        "r",
        encoding="utf-8"
    ) as file:

        results = json.load(file)

    results["model"] = (
        "MedCLIP-ViT + matched MLP"
    )

    results["classifier_architecture"] = (
        "512 -> 128 -> 2"
    )

    results["comparison_type"] = (
        "Matched classifier architecture"
    )

    with open(
        JSON_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            results,
            file,
            indent=4,
            allow_nan=False
        )

    print("\n" + "=" * 60)

    print("MATCHED MEDCLIP CONFORMAL COMPLETED")

    print("=" * 60)

    print("JSON results:", JSON_FILE)

    print("CSV results:", CSV_FILE)

    print("\nOriginal conformal results preserved.")

    print("Test evaluation skipped.")


if __name__ == "__main__":

    main()
