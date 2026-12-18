
import torch
import open_clip
import pandas as pd

from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import torch.nn.functional as F


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

torch.set_num_threads(4)

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_NAME = (
    "hf-hub:microsoft/"
    "BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
)

METADATA_PATH = (
    PROJECT_ROOT
    / "dataset"
    / "IU_Chest_XRay"
    / "processed"
    / "metadata.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "ai_training"
    / "features"
)

BATCH_SIZE = 4
NUM_WORKERS = 0
DEVICE = "cpu"


# --------------------------------------------------
# DATASET
# --------------------------------------------------

class IUChestXRayFeatureDataset(Dataset):

    def __init__(self, split, transform):

        self.data = pd.read_csv(METADATA_PATH)

        self.data = self.data[
            (self.data["split"] == split)
            & self.data["image_path"].notna()
            & self.data["impression"].notna()
        ].copy()

        self.data["impression"] = (
            self.data["impression"]
            .fillna("")
            .astype(str)
            .str.strip()
        )

        self.data = self.data[
            self.data["impression"] != ""
        ].reset_index(drop=True)

        self.transform = transform

        print(
            f"{split.upper()} usable image-report pairs:",
            len(self.data)
        )

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):

        row = self.data.iloc[index]

        image_path = PROJECT_ROOT / str(row["image_path"])

        if not image_path.exists():
            raise FileNotFoundError(
                f"Image not found: {image_path}"
            )

        image = Image.open(image_path).convert("RGB")

        image = self.transform(image)

        return {
            "image": image,
            "text": str(row["impression"]),
            "report_id": str(row["report_id"]),
            "image_filename": str(row["image_filename"])
        }


# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

def load_model():

    print("\nLoading BioMedCLIP...")

    model, _, preprocess_val = (
        open_clip.create_model_and_transforms(
            MODEL_NAME,
            device=DEVICE
        )
    )

    tokenizer = open_clip.get_tokenizer(MODEL_NAME)

    model.eval()

    for parameter in model.parameters():
        parameter.requires_grad = False

    print("BioMedCLIP loaded successfully.")

    return model, preprocess_val, tokenizer


# --------------------------------------------------
# FEATURE EXTRACTION
# --------------------------------------------------

def extract_features(model, dataset, tokenizer, split):

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS
    )

    image_features_list = []
    text_features_list = []

    report_ids = []
    image_filenames = []
    impressions = []

    print(f"\nExtracting {split} features...")

    with torch.inference_mode():

        for batch in tqdm(loader):

            images = batch["image"].to(DEVICE)

            texts = list(batch["text"])

            tokens = tokenizer(texts).to(DEVICE)

            image_features = model.encode_image(images)

            text_features = model.encode_text(tokens)

            image_features = F.normalize(
                image_features.float(),
                dim=-1
            )

            text_features = F.normalize(
                text_features.float(),
                dim=-1
            )

            if not torch.isfinite(image_features).all():
                raise ValueError(
                    "Non-finite image features detected."
                )

            if not torch.isfinite(text_features).all():
                raise ValueError(
                    "Non-finite text features detected."
                )

            image_features_list.append(
                image_features.cpu()
            )

            text_features_list.append(
                text_features.cpu()
            )

            report_ids.extend(batch["report_id"])

            image_filenames.extend(batch["image_filename"])

            impressions.extend(texts)

    image_features = torch.cat(
        image_features_list,
        dim=0
    )

    text_features = torch.cat(
        text_features_list,
        dim=0
    )

    return {
        "image_features": image_features,
        "text_features": text_features,
        "report_ids": report_ids,
        "image_filenames": image_filenames,
        "impressions": impressions
    }


# --------------------------------------------------
# SAVE FEATURES
# --------------------------------------------------

def save_features(features, split):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        OUTPUT_DIR
        / f"{split}_biomedclip_features.pt"
    )

    save_data = {
        "image_features": features["image_features"],
        "text_features": features["text_features"],
        "report_ids": features["report_ids"],
        "image_filenames": features["image_filenames"],
        "impressions": features["impressions"],
        "model_name": MODEL_NAME,
        "split": split,
        "embedding_dimension": 512
    }

    torch.save(save_data, output_path)

    print("\nFeatures saved successfully!")

    print("Output:", output_path)

    print(
        "Image feature shape:",
        features["image_features"].shape
    )

    print(
        "Text feature shape:",
        features["text_features"].shape
    )


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    if not METADATA_PATH.exists():
        raise FileNotFoundError(
            f"Metadata file not found: {METADATA_PATH}"
        )

    model, preprocess_val, tokenizer = load_model()

    train_dataset = IUChestXRayFeatureDataset(
        split="train",
        transform=preprocess_val
    )

    if len(train_dataset) == 0:
        raise ValueError(
            "No usable training records found."
        )

    features = extract_features(
        model,
        train_dataset,
        tokenizer,
        "train"
    )

    save_features(
        features,
        "train"
    )

    print("\n========== EXTRACTION SUMMARY ==========")

    print(
        "Total image-report pairs:",
        len(features["report_ids"])
    )

    print(
        "Unique reports:",
        len(set(features["report_ids"]))
    )

    print(
        "Image embedding dimension:",
        features["image_features"].shape[1]
    )

    print(
        "Text embedding dimension:",
        features["text_features"].shape[1]
    )

    print("\nTraining feature extraction completed.")


if __name__ == "__main__":
    main()
