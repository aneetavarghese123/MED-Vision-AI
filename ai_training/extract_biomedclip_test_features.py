
import torch
import open_clip
import pandas as pd
import torch.nn.functional as F

from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm


# ============================================================
# CONFIGURATION
# ============================================================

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

TEST_CSV_PATH = (
    PROJECT_ROOT
    / "dataset"
    / "IU_Chest_XRay"
    / "processed"
    / "test.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "ai_training"
    / "features"
)

OUTPUT_PATH = (
    OUTPUT_DIR
    / "test_biomedclip_features.pt"
)

BATCH_SIZE = 4
NUM_WORKERS = 0
DEVICE = "cpu"


# ============================================================
# TEST DATASET
# ============================================================

class IUChestXRayTestDataset(Dataset):

    def __init__(self, transform):

        if not METADATA_PATH.exists():
            raise FileNotFoundError(
                f"Metadata not found: {METADATA_PATH}"
            )

        if not TEST_CSV_PATH.exists():
            raise FileNotFoundError(
                f"Test CSV not found: {TEST_CSV_PATH}"
            )

        self.data = pd.read_csv(METADATA_PATH)

        required_columns = [
            "image_path",
            "image_filename",
            "report_id",
            "impression",
            "split"
        ]

        for column in required_columns:

            if column not in self.data.columns:
                raise ValueError(
                    f"Missing metadata column: {column}"
                )

        # Select only test records.
        self.data = self.data[
            self.data["split"] == "test"
        ].copy()

        raw_count = len(self.data)

        # Remove missing impressions.
        self.data = self.data[
            self.data["image_path"].notna()
            & self.data["impression"].notna()
            & self.data["report_id"].notna()
        ].copy()

        # Clean impression text.
        self.data["impression"] = (
            self.data["impression"]
            .astype(str)
            .str.strip()
        )

        # Remove empty impressions.
        self.data = self.data[
            self.data["impression"] != ""
        ].reset_index(drop=True)

        self.transform = transform

        if len(self.data) == 0:
            raise ValueError(
                "No usable test image-report pairs found."
            )

        print("\nTEST DATASET")
        print("----------------------------------------")
        print("Raw test records:", raw_count)
        print("Usable image-report pairs:", len(self.data))
        print(
            "Excluded records:",
            raw_count - len(self.data)
        )
        print(
            "Unique reports:",
            self.data["report_id"].nunique()
        )
        print(
            "Unique image filenames:",
            self.data["image_filename"].nunique()
        )

        # Ensure every record belongs to test.
        if not (self.data["split"] == "test").all():
            raise ValueError(
                "Unexpected non-test record detected."
            )

        # Check image filenames.
        if self.data["image_filename"].duplicated().any():
            raise ValueError(
                "Duplicate image filenames found in test data."
            )

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):

        row = self.data.iloc[index]

        image_path = PROJECT_ROOT / str(
            row["image_path"]
        )

        if not image_path.exists():
            raise FileNotFoundError(
                f"Image not found: {image_path}"
            )

        try:

            with Image.open(image_path) as original_image:

                image = original_image.convert("RGB")

                image = self.transform(image)

        except Exception as error:

            raise RuntimeError(
                f"Unable to process image: {image_path}"
            ) from error

        return {
            "image": image,
            "text": str(row["impression"]),
            "report_id": str(row["report_id"]),
            "image_filename": str(row["image_filename"])
        }


# ============================================================
# LOAD BIOMEDCLIP
# ============================================================

def load_model():

    print("\nLoading BioMedCLIP...")

    model, _, preprocess_val = (
        open_clip.create_model_and_transforms(
            MODEL_NAME,
            device=DEVICE
        )
    )

    tokenizer = open_clip.get_tokenizer(
        MODEL_NAME
    )

    model.eval()

    for parameter in model.parameters():
        parameter.requires_grad = False

    print("BioMedCLIP loaded successfully.")

    print("Device:", DEVICE)
    print("Model:", MODEL_NAME)

    return model, preprocess_val, tokenizer


# ============================================================
# EXTRACT TEST FEATURES
# ============================================================

def extract_features(
    model,
    dataset,
    tokenizer
):

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=False,
        drop_last=False
    )

    image_features_list = []
    text_features_list = []

    report_ids = []
    image_filenames = []
    impressions = []

    print("\nExtracting TEST features...")

    with torch.inference_mode():

        for batch in tqdm(loader):

            images = batch["image"].to(DEVICE)

            texts = list(batch["text"])

            tokens = tokenizer(texts).to(DEVICE)

            image_features = model.encode_image(
                images
            )

            text_features = model.encode_text(
                tokens
            )

            image_features = F.normalize(
                image_features.float(),
                dim=-1
            )

            text_features = F.normalize(
                text_features.float(),
                dim=-1
            )

            if not torch.isfinite(
                image_features
            ).all():

                raise ValueError(
                    "Non-finite image features detected."
                )

            if not torch.isfinite(
                text_features
            ).all():

                raise ValueError(
                    "Non-finite text features detected."
                )

            image_features_list.append(
                image_features.cpu()
            )

            text_features_list.append(
                text_features.cpu()
            )

            report_ids.extend(
                batch["report_id"]
            )

            image_filenames.extend(
                batch["image_filename"]
            )

            impressions.extend(
                texts
            )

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


# ============================================================
# VALIDATE FEATURES
# ============================================================

def validate_features(features):

    print("\nVALIDATING TEST FEATURES")
    print("----------------------------------------")

    image_features = features["image_features"]

    text_features = features["text_features"]

    count = len(features["report_ids"])

    if image_features.shape != (count, 512):
        raise ValueError(
            f"Unexpected image feature shape: "
            f"{image_features.shape}"
        )

    if text_features.shape != (count, 512):
        raise ValueError(
            f"Unexpected text feature shape: "
            f"{text_features.shape}"
        )

    if len(features["image_filenames"]) != count:
        raise ValueError(
            "Image filename count mismatch."
        )

    if len(features["impressions"]) != count:
        raise ValueError(
            "Impression count mismatch."
        )

    if not torch.isfinite(image_features).all():
        raise ValueError(
            "Invalid image feature values."
        )

    if not torch.isfinite(text_features).all():
        raise ValueError(
            "Invalid text feature values."
        )

    image_norms = image_features.norm(
        dim=-1
    )

    text_norms = text_features.norm(
        dim=-1
    )

    if not torch.allclose(
        image_norms,
        torch.ones_like(image_norms),
        atol=1e-4
    ):
        raise ValueError(
            "Image features are not normalized."
        )

    if not torch.allclose(
        text_norms,
        torch.ones_like(text_norms),
        atol=1e-4
    ):
        raise ValueError(
            "Text features are not normalized."
        )

    print("Image feature shape:", image_features.shape)
    print("Text feature shape:", text_features.shape)

    print(
        "Unique reports:",
        len(set(features["report_ids"]))
    )

    print(
        "Unique images:",
        len(set(features["image_filenames"]))
    )

    print("All values finite: True")
    print("Image features normalized: True")
    print("Text features normalized: True")


# ============================================================
# SAVE TEST FEATURES
# ============================================================

def save_features(features):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Protect an existing test feature file.
    if OUTPUT_PATH.exists():
        raise FileExistsError(
            "Test feature file already exists. "
            "It will not be overwritten:\n"
            f"{OUTPUT_PATH}"
        )

    save_data = {

        "image_features":
            features["image_features"],

        "text_features":
            features["text_features"],

        "report_ids":
            features["report_ids"],

        "image_filenames":
            features["image_filenames"],

        "impressions":
            features["impressions"],

        "model_name":
            MODEL_NAME,

        "split":
            "test",

        "embedding_dimension":
            512
    }

    torch.save(
        save_data,
        OUTPUT_PATH
    )

    print("\nTEST FEATURES SAVED")
    print("----------------------------------------")
    print("Output:", OUTPUT_PATH)

    print(
        "Image features:",
        features["image_features"].shape
    )

    print(
        "Text features:",
        features["text_features"].shape
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n========================================")
    print(" BIOMEDCLIP TEST FEATURE EXTRACTION")
    print("========================================")

    print("\nThe calibration and training splits")
    print("will not be accessed by this script.")

    if OUTPUT_PATH.exists():

        raise FileExistsError(
            "Test feature file already exists. "
            "Stopping to protect existing results:\n"
            f"{OUTPUT_PATH}"
        )

    model, preprocess_val, tokenizer = load_model()

    dataset = IUChestXRayTestDataset(
        transform=preprocess_val
    )

    features = extract_features(
        model,
        dataset,
        tokenizer
    )

    validate_features(features)

    save_features(features)

    print("\n========================================")
    print(" TEST EXTRACTION COMPLETED")
    print("========================================")

    print(
        "Total image-report pairs:",
        len(features["report_ids"])
    )

    print(
        "Unique reports:",
        len(set(features["report_ids"]))
    )

    print(
        "Embedding dimension:",
        features["image_features"].shape[1]
    )


if __name__ == "__main__":
    main()
