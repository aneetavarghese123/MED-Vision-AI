
import re
import torch
import open_clip
import pandas as pd

from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import torch.nn.functional as F


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_NAME = (
    "hf-hub:microsoft/"
    "BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
)

METADATA_FILE = (
    PROJECT_ROOT
    / "dataset"
    / "IU_Chest_XRay"
    / "processed"
    / "metadata.csv"
)

FEATURE_DIR = (
    PROJECT_ROOT
    / "ai_training"
    / "features"
)

OUTPUT_FILE = (
    FEATURE_DIR
    / "calibration_biomedclip_features.pt"
)

SPLIT_NAME = "calibration"

DEVICE = "cpu"

BATCH_SIZE = 4
NUM_WORKERS = 0

EMBEDDING_DIMENSION = 512

torch.set_num_threads(4)


# ============================================================
# TEXT NORMALIZATION
# ============================================================

def normalize_impression(value):

    if pd.isna(value):
        return ""

    value = str(value).lower().strip()
    value = re.sub(r"\s+", " ", value)

    return value


# ============================================================
# DATASET
# ============================================================

class CalibrationDataset(Dataset):

    def __init__(self, dataframe):

        self.dataframe = dataframe.reset_index(
            drop=True
        )

    def __len__(self):

        return len(self.dataframe)

    def __getitem__(self, index):

        row = self.dataframe.iloc[index]

        image_path = (
            PROJECT_ROOT / str(row["image_path"])
        )

        if not image_path.exists():

            raise FileNotFoundError(
                f"Image not found: {image_path}"
            )

        image = Image.open(
            image_path
        ).convert("RGB")

        return (
            image,
            str(row["impression"]),
            str(row["report_id"]),
            str(row["image_filename"])
        )


# ============================================================
# LOAD CALIBRATION METADATA
# ============================================================

def load_calibration_metadata():

    print("\nLoading dataset metadata...")

    if not METADATA_FILE.exists():

        raise FileNotFoundError(
            f"Metadata file not found: {METADATA_FILE}"
        )

    dataframe = pd.read_csv(
        METADATA_FILE
    )

    print(
        "Metadata columns:",
        list(dataframe.columns)
    )

    required_columns = [
        "split",
        "image_path",
        "impression",
        "report_id",
        "image_filename"
    ]

    for column in required_columns:

        if column not in dataframe.columns:

            raise ValueError(
                f"Required column missing: {column}"
            )

    print(
        "Total metadata rows:",
        len(dataframe)
    )

    print("\nSplit distribution:")

    print(
        dataframe["split"].value_counts(
            dropna=False
        ).to_string()
    )

    # Select only calibration records.
    dataframe = dataframe[
        dataframe["split"].astype(str).str.strip()
        == SPLIT_NAME
    ].copy()

    # Normalize impression text.
    dataframe["impression"] = (
        dataframe["impression"].apply(
            normalize_impression
        )
    )

    # Remove records with missing required metadata.
    dataframe = dataframe.dropna(
        subset=[
            "image_path",
            "report_id",
            "image_filename"
        ]
    )

    # Remove empty impressions.
    dataframe = dataframe[
        dataframe["impression"] != ""
    ].copy()

    dataframe["report_id"] = (
        dataframe["report_id"].astype(str)
    )

    dataframe["image_filename"] = (
        dataframe["image_filename"].astype(str)
    )

    dataframe["image_path"] = (
        dataframe["image_path"].astype(str)
    )

    dataframe = dataframe.reset_index(
        drop=True
    )

    if len(dataframe) == 0:

        raise ValueError(
            "No usable calibration records found."
        )

    # Check image files before loading the model.
    print("\nChecking calibration image paths...")

    missing_images = []

    for relative_path in dataframe["image_path"]:

        full_path = (
            PROJECT_ROOT / relative_path
        )

        if not full_path.exists():

            missing_images.append(
                str(full_path)
            )

    if missing_images:

        raise FileNotFoundError(
            f"{len(missing_images)} calibration images "
            f"are missing. First missing image: "
            f"{missing_images[0]}"
        )

    print(
        "\nUsable calibration image-report pairs:",
        len(dataframe)
    )

    print(
        "Unique calibration reports:",
        dataframe["report_id"].nunique()
    )

    print(
        "Unique calibration images:",
        dataframe["image_filename"].nunique()
    )

    return dataframe


# ============================================================
# LOAD BIOMEDCLIP
# ============================================================

def load_biomedclip():

    print("\nLoading BioMedCLIP...")

    model, _, preprocess = (
        open_clip.create_model_and_transforms(
            MODEL_NAME,
            device=DEVICE
        )
    )

    tokenizer = open_clip.get_tokenizer(
        MODEL_NAME
    )

    model = model.to(DEVICE)

    model.eval()

    # Keep the pretrained encoder frozen.
    for parameter in model.parameters():

        parameter.requires_grad = False

    print(
        "BioMedCLIP loaded successfully."
    )

    return model, preprocess, tokenizer


# ============================================================
# COLLATE FUNCTION
# ============================================================

def calibration_collate(batch):

    images = []
    impressions = []
    report_ids = []
    image_filenames = []

    for (
        image,
        impression,
        report_id,
        image_filename
    ) in batch:

        images.append(image)
        impressions.append(impression)
        report_ids.append(report_id)
        image_filenames.append(image_filename)

    return (
        images,
        impressions,
        report_ids,
        image_filenames
    )


# ============================================================
# FEATURE EXTRACTION
# ============================================================

def extract_features(
    model,
    preprocess,
    tokenizer,
    dataframe
):

    dataset = CalibrationDataset(
        dataframe
    )

    dataloader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        collate_fn=calibration_collate
    )

    image_feature_list = []
    text_feature_list = []

    report_ids = []
    image_filenames = []
    impressions = []

    print("\nExtracting calibration features...")

    with torch.inference_mode():

        for (
            images,
            batch_impressions,
            batch_report_ids,
            batch_filenames
        ) in tqdm(
            dataloader,
            desc="Calibration feature extraction"
        ):

            # -----------------------------------------------
            # IMAGE PREPROCESSING
            # -----------------------------------------------

            image_tensors = torch.stack([
                preprocess(image)
                for image in images
            ]).to(DEVICE)

            # -----------------------------------------------
            # TEXT TOKENIZATION
            # -----------------------------------------------

            text_tokens = tokenizer(
                batch_impressions
            ).to(DEVICE)

            # -----------------------------------------------
            # IMAGE ENCODER
            # -----------------------------------------------

            image_features = model.encode_image(
                image_tensors
            )

            # -----------------------------------------------
            # TEXT ENCODER
            # -----------------------------------------------

            text_features = model.encode_text(
                text_tokens
            )

            image_features = image_features.float()

            text_features = text_features.float()

            # -----------------------------------------------
            # NORMALIZATION
            # -----------------------------------------------

            image_features = F.normalize(
                image_features,
                p=2,
                dim=1
            )

            text_features = F.normalize(
                text_features,
                p=2,
                dim=1
            )

            image_feature_list.append(
                image_features.cpu()
            )

            text_feature_list.append(
                text_features.cpu()
            )

            report_ids.extend(
                batch_report_ids
            )

            image_filenames.extend(
                batch_filenames
            )

            impressions.extend(
                batch_impressions
            )

    if not image_feature_list:

        raise ValueError(
            "No calibration features were extracted."
        )

    image_features = torch.cat(
        image_feature_list,
        dim=0
    )

    text_features = torch.cat(
        text_feature_list,
        dim=0
    )

    # -----------------------------------------------
    # VALIDATION
    # -----------------------------------------------

    if image_features.shape[1] != EMBEDDING_DIMENSION:

        raise ValueError(
            "Unexpected image embedding dimension."
        )

    if text_features.shape[1] != EMBEDDING_DIMENSION:

        raise ValueError(
            "Unexpected text embedding dimension."
        )

    if not torch.isfinite(image_features).all():

        raise ValueError(
            "Invalid values in image features."
        )

    if not torch.isfinite(text_features).all():

        raise ValueError(
            "Invalid values in text features."
        )

    if not (
        len(image_features)
        == len(text_features)
        == len(report_ids)
        == len(image_filenames)
        == len(impressions)
    ):

        raise ValueError(
            "Extracted feature and metadata lengths do not match."
        )

    print("\nFeature extraction completed.")

    print(
        "Image features:",
        tuple(image_features.shape)
    )

    print(
        "Text features:",
        tuple(text_features.shape)
    )

    return {
        "image_features": image_features,
        "text_features": text_features,
        "report_ids": report_ids,
        "image_filenames": image_filenames,
        "impressions": impressions,
        "model_name": MODEL_NAME,
        "split": SPLIT_NAME,
        "embedding_dimension": EMBEDDING_DIMENSION
    }


# ============================================================
# SAVE FEATURES
# ============================================================

def save_features(features):

    FEATURE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    torch.save(
        features,
        OUTPUT_FILE
    )

    print("\nCalibration features saved:")

    print(OUTPUT_FILE)


# ============================================================
# VERIFY SAVED FEATURES
# ============================================================

def verify_saved_features():

    print(
        "\nVerifying saved calibration features..."
    )

    data = torch.load(
        OUTPUT_FILE,
        map_location="cpu",
        weights_only=False
    )

    print(
        "Keys:",
        list(data.keys())
    )

    print(
        "Split:",
        data["split"]
    )

    print(
        "Image features:",
        data["image_features"].shape
    )

    print(
        "Text features:",
        data["text_features"].shape
    )

    print(
        "Image-report pairs:",
        len(data["report_ids"])
    )

    print(
        "Unique reports:",
        len(set(data["report_ids"]))
    )

    print(
        "Unique images:",
        len(set(data["image_filenames"]))
    )

    print(
        "Image features finite:",
        bool(
            torch.isfinite(
                data["image_features"]
            ).all()
        )
    )

    print(
        "Text features finite:",
        bool(
            torch.isfinite(
                data["text_features"]
            ).all()
        )
    )

    if data["split"] != SPLIT_NAME:

        raise ValueError(
            "Saved feature split is not calibration."
        )

    if data["image_features"].shape != data["text_features"].shape:

        raise ValueError(
            "Image and text feature shapes do not match."
        )

    if data["image_features"].shape[1] != EMBEDDING_DIMENSION:

        raise ValueError(
            "Saved embedding dimension is incorrect."
        )

    print(
        "\nCalibration feature verification successful."
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n==============================================")
    print("BIOMEDCLIP CALIBRATION FEATURE EXTRACTION")
    print("==============================================")

    print("Device:", DEVICE)

    print("Model:", MODEL_NAME)

    print("Batch size:", BATCH_SIZE)

    # Load only calibration records.
    dataframe = load_calibration_metadata()

    # Load frozen pretrained BioMedCLIP.
    model, preprocess, tokenizer = load_biomedclip()

    # Extract embeddings.
    features = extract_features(
        model,
        preprocess,
        tokenizer,
        dataframe
    )

    # Save embeddings.
    save_features(
        features
    )

    # Verify saved file.
    verify_saved_features()

    print("\n==============================================")
    print("CALIBRATION EXTRACTION COMPLETED")
    print("==============================================")


if __name__ == "__main__":
    main()
