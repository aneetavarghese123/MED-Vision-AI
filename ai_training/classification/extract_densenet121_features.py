
import time

import torch
import torch.nn as nn

from torchvision.models import (
    densenet121,
    DenseNet121_Weights
)

import extract_resnet50_features as extractor


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = extractor.PROJECT_ROOT

BASE_DIR = extractor.BASE_DIR

FEATURE_DIR = extractor.FEATURE_DIR

PRETRAINED_DIR = extractor.PRETRAINED_DIR

DEVICE = torch.device("cpu")

BATCH_SIZE = 2

FEATURE_DIM = 1024

MODEL_NAME = "DenseNet121-ImageNet1K-V1"

CLASS_NAMES = ["NORMAL", "PNEUMONIA"]

SKIP_EXISTING = True

TEST_ONLY = False

torch.set_num_threads(4)

torch.manual_seed(42)

torch.hub.set_dir(str(PRETRAINED_DIR))


# ============================================================
# IMAGE PREPROCESSING
# ============================================================

WEIGHTS = DenseNet121_Weights.IMAGENET1K_V1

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
# LOAD PRETRAINED DENSENET121
# ============================================================

def load_model():

    print("\nLoading pretrained DenseNet121...")

    print("Weights:", WEIGHTS)

    print("Cache directory:", torch.hub.get_dir())

    model = densenet121(
        weights=WEIGHTS
    )

    # Remove the original ImageNet classification layer.
    # The remaining network returns 1024 features.

    model.classifier = nn.Identity()

    model = model.to(DEVICE)

    model.eval()

    # Freeze all encoder parameters.

    for parameter in model.parameters():

        parameter.requires_grad = False

    print("\nDenseNet121 loaded successfully.")

    print("Feature dimension:", FEATURE_DIM)

    print("Device:", DEVICE)

    print(
        "Trainable parameters:",
        sum(
            p.numel()
            for p in model.parameters()
            if p.requires_grad
        )
    )

    return model


# ============================================================
# EXTRACT ONE SPLIT
# ============================================================

def extract_split(model, metadata, split):

    output_file = (

        FEATURE_DIR

        / f"{split}_densenet121_classification.pt"

    )

    split_metadata = metadata[

        metadata["split"] == split

    ].reset_index(drop=True)

    print("\n" + "=" * 60)

    print("EXTRACTING SPLIT:", split.upper())

    print("=" * 60)

    print("Images:", len(split_metadata))

    # --------------------------------------------------------
    # VERIFY AND SKIP EXISTING FILES
    # --------------------------------------------------------

    if SKIP_EXISTING and output_file.exists():

        existing = torch.load(

            output_file,

            map_location="cpu",

            weights_only=True

        )

        extractor.validate_features(

            existing,

            split,

            split_metadata

        )

        print("Existing DenseNet121 features verified.")

        print("Skipping:", output_file)

        return

    # --------------------------------------------------------
    # CREATE DATA LOADER
    # --------------------------------------------------------

    from torch.utils.data import DataLoader

    from tqdm import tqdm

    import torch.nn.functional as F

    dataset = extractor.ChestXRayDataset(
        split_metadata
    )

    loader = DataLoader(

        dataset,

        batch_size=BATCH_SIZE,

        shuffle=False,

        num_workers=0,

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

            desc=f"DenseNet121 {split}",

            total=len(loader)

        ):

            images = batch["image"].to(DEVICE)

            features = model(images)

            features = F.normalize(

                features,

                p=2,

                dim=1

            )

            if features.shape[1] != FEATURE_DIM:

                raise ValueError(
                    "Unexpected feature dimension."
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
    # VALIDATE BEFORE SAVING
    # --------------------------------------------------------

    extractor.validate_features(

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

    print("=" * 65)

    print("DENSENET121 CLASSIFICATION FEATURE EXTRACTION")

    print("=" * 65)

    print("Device:", DEVICE)

    print("Batch size:", BATCH_SIZE)

    print("Feature dimension:", FEATURE_DIM)

    print("CPU threads:", torch.get_num_threads())

    print("Preprocessing:", PREPROCESSING)

    # --------------------------------------------------------
    # CONFIGURE SHARED EXTRACTION FUNCTIONS
    # --------------------------------------------------------

    extractor.DEVICE = DEVICE

    extractor.FEATURE_DIM = FEATURE_DIM

    extractor.MODEL_NAME = MODEL_NAME

    extractor.CLASS_NAMES = CLASS_NAMES

    extractor.TRANSFORM = TRANSFORM

    extractor.PREPROCESSING = PREPROCESSING

    # --------------------------------------------------------
    # LOAD METADATA AND MODEL
    # --------------------------------------------------------

    metadata = extractor.load_metadata()

    model = load_model()

    # --------------------------------------------------------
    # REAL IMAGE TEST
    # --------------------------------------------------------

    extractor.test_real_image(

        model,

        metadata

    )

    if TEST_ONLY:

        print("\nTest-only mode completed.")

        return

    # --------------------------------------------------------
    # EXTRACT ALL SPLITS
    # --------------------------------------------------------

    for split in extractor.SPLITS:

        extract_split(

            model,

            metadata,

            split

        )

    total_time = (

        time.time() - start_time

    ) / 60

    print("\n" + "=" * 65)

    print("DENSENET121 FEATURE EXTRACTION COMPLETED")

    print("=" * 65)

    for split in extractor.SPLITS:

        print(

            FEATURE_DIR

            / f"{split}_densenet121_classification.pt"

        )

    print(

        "\nTotal execution time:",

        f"{total_time:.2f} minutes"

    )

    print("\nExisting ResNet50 features preserved.")

    print("Existing BioMedCLIP features preserved.")

    print("Existing MedCLIP features preserved.")

    print("No classifier training or test evaluation performed.")


if __name__ == "__main__":

    main()
