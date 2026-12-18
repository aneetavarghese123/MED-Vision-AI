
import time
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from PIL import Image
from tqdm import tqdm

from torch.utils.data import Dataset, DataLoader

from torchvision.models import (
    resnet50,
    ResNet50_Weights
)


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

BASE_DIR = PROJECT_ROOT / "ai_training" / "classification"

METADATA_FILE = (
    BASE_DIR
    / "processed"
    / "classification_metadata.csv"
)

FEATURE_DIR = BASE_DIR / "features"

PRETRAINED_DIR = PROJECT_ROOT / "pretrained" / "torch"

FEATURE_DIR.mkdir(parents=True, exist_ok=True)

PRETRAINED_DIR.mkdir(parents=True, exist_ok=True)

torch.hub.set_dir(str(PRETRAINED_DIR))

DEVICE = torch.device("cpu")

BATCH_SIZE = 2

NUM_WORKERS = 0

FEATURE_DIM = 2048

CLASS_NAMES = ["NORMAL", "PNEUMONIA"]

MODEL_NAME = "ResNet50-ImageNet1K-V2"

SPLITS = [
    "train",
    "validation",
    "calibration",
    "test"
]

EXPECTED_COUNTS = {
    "train": 3327,
    "validation": 713,
    "calibration": 713,
    "test": 618
}

EXPECTED_CLASS_COUNTS = {
    "train": [944, 2383],
    "validation": [202, 511],
    "calibration": [202, 511],
    "test": [231, 387]
}

SKIP_EXISTING = True

TEST_ONLY = False

torch.set_num_threads(4)

torch.manual_seed(42)


# ============================================================
# IMAGE PREPROCESSING
# ============================================================

WEIGHTS = ResNet50_Weights.IMAGENET1K_V2

TRANSFORM = WEIGHTS.transforms()

PREPROCESSING = {
    "color_mode": "RGB",
    "resize_size": list(TRANSFORM.resize_size),
    "crop_size": list(TRANSFORM.crop_size),
    "mean": list(TRANSFORM.mean),
    "std": list(TRANSFORM.std),
    "interpolation": TRANSFORM.interpolation.value,
    "antialias": TRANSFORM.antialias,
    "feature_normalization": "L2"
}


# ============================================================
# RESOLVE IMAGE PATH
# ============================================================

def resolve_image_path(image_path):

    path = Path(str(image_path))

    if not path.is_absolute():

        path = PROJECT_ROOT / path

    return path.resolve()


# ============================================================
# LOAD AND VERIFY METADATA
# ============================================================

def load_metadata():

    if not METADATA_FILE.exists():

        raise FileNotFoundError(METADATA_FILE)

    metadata = pd.read_csv(
        METADATA_FILE,
        dtype={
            "patient_id": str,
            "sha256": str
        }
    )

    required_columns = [

        "image_path",

        "image_filename",

        "label",

        "class_name",

        "split",

        "patient_id",

        "sha256"

    ]

    for column in required_columns:

        if column not in metadata.columns:

            raise ValueError(
                f"Missing metadata column: {column}"
            )

    if metadata[required_columns].isna().any().any():

        raise ValueError(
            "Missing values detected in metadata."
        )

    if len(metadata) != sum(EXPECTED_COUNTS.values()):

        raise ValueError(
            "Unexpected total dataset size."
        )

    if metadata["sha256"].duplicated().any():

        raise ValueError(
            "Duplicate image hashes detected."
        )

    if set(metadata["split"]) != set(SPLITS):

        raise ValueError("Unexpected dataset splits.")

    print("\nMetadata loaded successfully.")

    print("Total images:", len(metadata))

    print("\nDataset distribution:")

    print(
        metadata.groupby(
            ["split", "class_name"]
        ).size()
    )

    for split in SPLITS:

        split_data = metadata[
            metadata["split"] == split
        ]

        if len(split_data) != EXPECTED_COUNTS[split]:

            raise ValueError(
                f"Unexpected {split} sample count."
            )

        if not split_data["label"].isin([0, 1]).all():

            raise ValueError(
                f"Invalid labels in {split}."
            )

        expected_names = split_data["label"].map({
            0: "NORMAL",
            1: "PNEUMONIA"
        })

        if not expected_names.eq(
            split_data["class_name"]
        ).all():

            raise ValueError(
                f"Class name mismatch in {split}."
            )

        actual_counts = [

            int((split_data["label"] == 0).sum()),

            int((split_data["label"] == 1).sum())

        ]

        if actual_counts != EXPECTED_CLASS_COUNTS[split]:

            raise ValueError(
                f"Class distribution mismatch in {split}."
            )

    group_counts = metadata.groupby(
        "patient_id"
    )["split"].nunique()

    overlapping_groups = int(
        (group_counts > 1).sum()
    )

    print(
        "\nCross-split inferred patient group overlap:",
        overlapping_groups
    )

    if overlapping_groups:

        raise ValueError(
            "Cross-split group overlap detected."
        )

    return metadata


# ============================================================
# DATASET
# ============================================================

class ChestXRayDataset(Dataset):

    def __init__(self, metadata):

        self.metadata = metadata.reset_index(
            drop=True
        )

    def __len__(self):

        return len(self.metadata)

    def __getitem__(self, index):

        row = self.metadata.iloc[index]

        image_path = resolve_image_path(
            row["image_path"]
        )

        if not image_path.exists():

            raise FileNotFoundError(image_path)

        with Image.open(image_path) as image:

            image = image.convert("RGB")

            image_tensor = TRANSFORM(image)

        label = int(row["label"])

        patient_id = str(row["patient_id"])

        return {

            "image": image_tensor,

            "label": label,

            "image_path": str(image_path),

            "patient_id": patient_id

        }


# ============================================================
# LOAD PRETRAINED RESNET50
# ============================================================

def load_model():

    print("\nLoading pretrained ResNet50...")

    print("Weights:", WEIGHTS)

    print("Cache directory:", torch.hub.get_dir())

    model = resnet50(
        weights=WEIGHTS
    )

    # Remove ImageNet classification layer.

    model.fc = nn.Identity()

    model = model.to(DEVICE)

    model.eval()

    # Freeze all encoder parameters.

    for parameter in model.parameters():

        parameter.requires_grad = False

    print("\nResNet50 loaded successfully.")

    print("Feature dimension:", FEATURE_DIM)

    print("Device:", DEVICE)

    print("Trainable parameters:", sum(

        p.numel()

        for p in model.parameters()

        if p.requires_grad

    ))

    return model


# ============================================================
# VERIFY REAL IMAGE INFERENCE
# ============================================================

def test_real_image(model, metadata):

    print("\n" + "=" * 60)

    print("REAL IMAGE INFERENCE TEST")

    print("=" * 60)

    train_data = metadata[
        metadata["split"] == "train"
    ]

    dataset = ChestXRayDataset(
        train_data
    )

    sample = dataset[0]

    image_tensor = sample["image"].unsqueeze(0)

    image_tensor = image_tensor.to(DEVICE)

    print("Image:", sample["image_path"])

    print("Input shape:", image_tensor.shape)

    with torch.inference_mode():

        features = model(image_tensor)

        features = F.normalize(
            features,
            p=2,
            dim=1
        )

    print("Feature shape:", features.shape)

    print("Feature norm:", features.norm(dim=1).item())

    print(
        "All features finite:",
        torch.isfinite(features).all().item()
    )

    if features.shape != (1, FEATURE_DIM):

        raise ValueError(
            "Unexpected feature dimensions."
        )

    if not torch.isfinite(features).all():

        raise ValueError(
            "Non-finite features detected."
        )

    if not torch.allclose(

        features.norm(dim=1),

        torch.ones(1),

        atol=1e-5

    ):

        raise ValueError(
            "Feature normalization failed."
        )

    print("\nREAL IMAGE TEST PASSED.")


# ============================================================
# VALIDATE SAVED FEATURES
# ============================================================

def validate_features(data, split, split_metadata):

    features = data["image_features"]

    labels = data["labels"]

    expected_count = EXPECTED_COUNTS[split]

    if features.shape != (
        expected_count,
        FEATURE_DIM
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
            f"{split}: Invalid feature values."
        )

    expected_labels = torch.tensor(

        split_metadata["label"].tolist(),

        dtype=torch.long

    )

    if not torch.equal(labels, expected_labels):

        raise ValueError(
            f"{split}: Label alignment mismatch."
        )

    expected_paths = [

        str(resolve_image_path(path))

        for path in split_metadata["image_path"]

    ]

    if list(data["image_paths"]) != expected_paths:

        raise ValueError(
            f"{split}: Image order mismatch."
        )

    if list(data["patient_ids"]) != list(
        split_metadata["patient_id"].astype(str)
    ):

        raise ValueError(
            f"{split}: Patient group mismatch."
        )

    if data["split"] != split:

        raise ValueError("Incorrect saved split.")

    if data["model_name"] != MODEL_NAME:

        raise ValueError("Incorrect encoder name.")

    if data["preprocessing"] != PREPROCESSING:

        raise ValueError("Preprocessing mismatch.")

    if list(data["class_names"]) != CLASS_NAMES:

        raise ValueError("Class order mismatch.")

    norms = features.norm(dim=1)

    if not torch.allclose(

        norms,

        torch.ones_like(norms),

        atol=1e-5

    ):

        raise ValueError(
            f"{split}: Feature normalization mismatch."
        )


# ============================================================
# EXTRACT FEATURES FOR ONE SPLIT
# ============================================================

def extract_split(model, metadata, split):

    output_file = (

        FEATURE_DIR

        / f"{split}_resnet50_classification.pt"

    )

    split_metadata = metadata[

        metadata["split"] == split

    ].reset_index(drop=True)

    print("\n" + "=" * 60)

    print("EXTRACTING SPLIT:", split.upper())

    print("=" * 60)

    print("Images:", len(split_metadata))

    # --------------------------------------------------------
    # SKIP ALREADY COMPLETED SPLITS
    # --------------------------------------------------------

    if SKIP_EXISTING and output_file.exists():

        existing = torch.load(

            output_file,

            map_location="cpu",

            weights_only=True

        )

        validate_features(
            existing,
            split,
            split_metadata
        )

        print("Existing feature file verified.")

        print("Skipping:", output_file)

        return

    # --------------------------------------------------------
    # CREATE DATA LOADER
    # --------------------------------------------------------

    dataset = ChestXRayDataset(
        split_metadata
    )

    loader = DataLoader(

        dataset,

        batch_size=BATCH_SIZE,

        shuffle=False,

        num_workers=NUM_WORKERS,

        pin_memory=False

    )

    all_features = []

    all_labels = []

    all_paths = []

    all_patient_ids = []

    start_time = time.time()

    # --------------------------------------------------------
    # FEATURE EXTRACTION
    # --------------------------------------------------------

    with torch.inference_mode():

        for batch in tqdm(

            loader,

            desc=f"ResNet50 {split}",

            total=len(loader)

        ):

            images = batch["image"].to(DEVICE)

            features = model(images)

            features = F.normalize(

                features,

                p=2,

                dim=1

            )

            if not torch.isfinite(features).all():

                raise ValueError(
                    "Non-finite features detected."
                )

            all_features.append(
                features.cpu().float()
            )

            all_labels.append(
                batch["label"].cpu().long()
            )

            all_paths.extend(
                batch["image_path"]
            )

            all_patient_ids.extend(
                batch["patient_id"]
            )

    # --------------------------------------------------------
    # COMBINE FEATURES
    # --------------------------------------------------------

    image_features = torch.cat(
        all_features,
        dim=0
    )

    labels = torch.cat(
        all_labels,
        dim=0
    )

    data = {

        "image_features": image_features,

        "labels": labels,

        "image_paths": all_paths,

        "patient_ids": all_patient_ids,

        "split": split,

        "model_name": MODEL_NAME,

        "feature_dim": FEATURE_DIM,

        "normalized": True,

        "class_names": CLASS_NAMES,

        "preprocessing": PREPROCESSING

    }

    # --------------------------------------------------------
    # VERIFY FEATURES BEFORE SAVING
    # --------------------------------------------------------

    validate_features(
        data,
        split,
        split_metadata
    )

    # --------------------------------------------------------
    # SAVE FEATURES
    # --------------------------------------------------------

    temporary_file = output_file.with_suffix(
        ".pt.tmp"
    )

    torch.save(
        data,
        temporary_file
    )

    temporary_file.replace(output_file)

    elapsed_minutes = (
        time.time() - start_time
    ) / 60

    print("\nFeature extraction completed.")

    print("Split:", split)

    print("Feature shape:", image_features.shape)

    print("Label shape:", labels.shape)

    print(
        "NORMAL:",
        int((labels == 0).sum())
    )

    print(
        "PNEUMONIA:",
        int((labels == 1).sum())
    )

    print(
        "Mean feature norm:",
        image_features.norm(dim=1).mean().item()
    )

    print(
        "Execution time:",
        f"{elapsed_minutes:.2f} minutes"
    )

    print("Saved:", output_file)


# ============================================================
# MAIN FUNCTION
# ============================================================

def main():

    start_time = time.time()

    print("=" * 60)

    print("RESNET50 CLASSIFICATION FEATURE EXTRACTION")

    print("=" * 60)

    print("Device:", DEVICE)

    print("Batch size:", BATCH_SIZE)

    print("Feature dimension:", FEATURE_DIM)

    print("CPU threads:", torch.get_num_threads())

    print("Preprocessing:", PREPROCESSING)

    metadata = load_metadata()

    model = load_model()

    test_real_image(
        model,
        metadata
    )

    if TEST_ONLY:

        print("\nTest-only mode completed.")

        return

    for split in SPLITS:

        extract_split(

            model,

            metadata,

            split

        )

    total_time = (
        time.time() - start_time
    ) / 60

    print("\n" + "=" * 60)

    print("RESNET50 FEATURE EXTRACTION COMPLETED")

    print("=" * 60)

    for split in SPLITS:

        print(

            FEATURE_DIR

            / f"{split}_resnet50_classification.pt"

        )

    print(
        "\nTotal execution time:",
        f"{total_time:.2f} minutes"
    )

    print(
        "\nNo classifier training or test evaluation performed."
    )


if __name__ == "__main__":

    main()
