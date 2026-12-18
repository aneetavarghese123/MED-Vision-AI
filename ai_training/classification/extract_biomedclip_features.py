
import csv
from pathlib import Path

import torch
import open_clip

from PIL import Image, ImageFile
from tqdm import tqdm


# ==================================================
# CONFIGURATION
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

METADATA_FILE = (
    PROJECT_ROOT
    / "ai_training"
    / "classification"
    / "processed"
    / "classification_metadata.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "ai_training"
    / "classification"
    / "features"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_NAME = (
    "hf-hub:microsoft/"
    "BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
)

DEVICE = torch.device("cpu")

BATCH_SIZE = 4

torch.set_num_threads(4)

ImageFile.LOAD_TRUNCATED_IMAGES = False


# ==================================================
# LOAD METADATA
# ==================================================

def load_metadata():

    with open(
        METADATA_FILE,
        "r",
        encoding="utf-8",
        newline=""
    ) as file:

        reader = csv.DictReader(file)
        records = list(reader)

    return records


# ==================================================
# LOAD MODEL
# ==================================================

def load_model():

    print("\nLoading BioMedCLIP...")

    model, preprocess = (
        open_clip.create_model_from_pretrained(
            MODEL_NAME
        )
    )

    model = model.to(DEVICE)
    model.eval()

    for parameter in model.parameters():
        parameter.requires_grad = False

    print("BioMedCLIP loaded successfully.")

    return model, preprocess


# ==================================================
# EXTRACT FEATURES
# ==================================================

def extract_split(
    split_name,
    records,
    model,
    preprocess
):

    split_records = [
        record for record in records
        if record["split"] == split_name
    ]

    print("\n" + "=" * 55)
    print("EXTRACTING:", split_name.upper())
    print("Images:", len(split_records))
    print("=" * 55)

    if not split_records:
        raise ValueError(
            f"No images found for {split_name}"
        )

    features = []
    labels = []
    image_paths = []

    with torch.inference_mode():

        for start in tqdm(
            range(0, len(split_records), BATCH_SIZE),
            desc=split_name
        ):

            batch_records = split_records[
                start:start + BATCH_SIZE
            ]

            images = []

            for record in batch_records:

                path = Path(record["image_path"])

                with Image.open(path) as image:
                    image = image.convert("RGB")
                    tensor = preprocess(image)

                images.append(tensor)

            image_batch = torch.stack(images)
            image_batch = image_batch.to(DEVICE)

            image_features = model.encode_image(
                image_batch
            )

            image_features = (
                image_features.float()
            )

            image_features = (
                torch.nn.functional.normalize(
                    image_features,
                    dim=-1
                )
            )

            features.append(
                image_features.cpu()
            )

            labels.extend(
                int(record["label"])
                for record in batch_records
            )

            image_paths.extend(
                record["image_path"]
                for record in batch_records
            )

    features = torch.cat(features, dim=0)

    labels = torch.tensor(
        labels,
        dtype=torch.long
    )

    output_file = (
        OUTPUT_DIR
        / f"{split_name}_biomedclip_classification.pt"
    )

    torch.save(
        {
            "image_features": features,
            "labels": labels,
            "image_paths": image_paths,
            "split": split_name,
            "model_name": MODEL_NAME
        },
        output_file
    )

    print("\nSaved:", output_file)
    print("Feature shape:", features.shape)
    print("Label shape:", labels.shape)


# ==================================================
# MAIN
# ==================================================

def main():

    print("=" * 60)
    print("BIOMEDCLIP PNEUMONIA FEATURE EXTRACTION")
    print("=" * 60)

    if not METADATA_FILE.exists():
        raise FileNotFoundError(
            f"Metadata not found: {METADATA_FILE}"
        )

    records = load_metadata()

    print("\nTotal metadata records:", len(records))

    model, preprocess = load_model()

    splits = [
        "train",
        "validation",
        "calibration",
        "test"
    ]

    for split in splits:

        extract_split(
            split,
            records,
            model,
            preprocess
        )

    print("\n" + "=" * 60)
    print("ALL BIOMEDCLIP FEATURES EXTRACTED")
    print("=" * 60)


if __name__ == "__main__":
    main()
