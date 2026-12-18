
import gc
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from PIL import Image
from tqdm import tqdm

from medclip import (
    MedCLIPModel,
    MedCLIPVisionModelViT,
    constants
)


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CLASSIFICATION_DIR = (
    PROJECT_ROOT / "ai_training" / "classification"
)

METADATA_FILE = (
    CLASSIFICATION_DIR
    / "processed"
    / "classification_metadata.csv"
)

FEATURE_DIR = CLASSIFICATION_DIR / "features"

CHECKPOINT_FILE = (
    PROJECT_ROOT
    / "pretrained"
    / "medclip-vit"
    / "pytorch_model.bin"
)

FEATURE_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cpu")

BATCH_SIZE = 2
IMAGE_SIZE = 224
FEATURE_DIM = 512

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

# Use official MedCLIP normalization constants.

IMAGE_MEAN = np.asarray(
    constants.IMG_MEAN,
    dtype=np.float32
).reshape(-1)

IMAGE_STD = np.asarray(
    constants.IMG_STD,
    dtype=np.float32
).reshape(-1)

torch.set_num_threads(4)
torch.manual_seed(42)

# Set True to test one real image without
# starting the complete feature extraction.

TEST_ONLY = False


# ============================================================
# LOAD PRETRAINED MEDCLIP
# ============================================================

def load_model():

    print("\nInitializing MedCLIP ViT...")

    model = MedCLIPModel(
        vision_cls=MedCLIPVisionModelViT
    )

    print("Loading pretrained checkpoint on CPU...")

    state_dict = torch.load(
        CHECKPOINT_FILE,
        map_location=DEVICE,
        weights_only=True
    )

    obsolete_key = (
        "text_model.model.embeddings.position_ids"
    )

    if (
        obsolete_key in state_dict
        and obsolete_key not in model.state_dict()
    ):

        state_dict.pop(obsolete_key)

        print("Removed obsolete position_ids buffer.")

    model.load_state_dict(
        state_dict,
        strict=True
    )

    del state_dict

    # Retain only the pretrained image encoder.

    vision_model = model.vision_model

    del model

    vision_model.to(DEVICE)
    vision_model.eval()

    for parameter in vision_model.parameters():

        parameter.requires_grad = False

    gc.collect()

    print("Pretrained MedCLIP loaded successfully.")

    return vision_model


# ============================================================
# RESOLVE IMAGE PATH
# ============================================================

def resolve_image_path(value):

    image_path = Path(str(value))

    if not image_path.is_absolute():

        image_path = PROJECT_ROOT / image_path

    if not image_path.is_file():

        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    return image_path


# ============================================================
# MEDCLIP IMAGE PREPROCESSING
# ============================================================

def preprocess_image(image):

    # --------------------------------------------------------
    # STEP 1: GRAYSCALE CONVERSION
    # --------------------------------------------------------

    image = image.convert("L")

    # --------------------------------------------------------
    # STEP 2: BLACK SQUARE PADDING
    # --------------------------------------------------------

    width, height = image.size

    square_size = max(
        IMAGE_SIZE,
        width,
        height
    )

    padded_image = Image.new(
        "L",
        (square_size, square_size),
        color=0
    )

    left = (square_size - width) // 2
    top = (square_size - height) // 2

    padded_image.paste(
        image,
        (left, top)
    )

    # --------------------------------------------------------
    # STEP 3: BICUBIC RESIZING
    # --------------------------------------------------------

    resized_image = padded_image.resize(
        (IMAGE_SIZE, IMAGE_SIZE),
        resample=Image.Resampling.BICUBIC
    )

    # The image is already 224 x 224,
    # so a 224 x 224 center crop has no effect.

    # --------------------------------------------------------
    # STEP 4: CONVERT PIXELS TO FLOAT32
    # --------------------------------------------------------

    image_array = np.asarray(
        resized_image,
        dtype=np.float32
    )

    image_array = image_array / 255.0

    # --------------------------------------------------------
    # STEP 5: ADD CHANNEL DIMENSION
    # --------------------------------------------------------

    image_array = image_array[None, :, :]

    # --------------------------------------------------------
    # STEP 6: OFFICIAL MEDCLIP NORMALIZATION
    # --------------------------------------------------------

    if len(IMAGE_MEAN) != 1 or len(IMAGE_STD) != 1:

        raise ValueError(
            "Unexpected MedCLIP normalization constants."
        )

    image_array = (
        image_array - IMAGE_MEAN[0]
    ) / IMAGE_STD[0]

    # --------------------------------------------------------
    # STEP 7: CONVERT TO PYTORCH TENSOR
    # --------------------------------------------------------

    image_tensor = torch.from_numpy(
        np.ascontiguousarray(image_array)
    ).float()

    if image_tensor.shape != (
        1,
        IMAGE_SIZE,
        IMAGE_SIZE
    ):

        raise ValueError(
            f"Invalid image shape: {image_tensor.shape}"
        )

    if not torch.isfinite(image_tensor).all():

        raise ValueError(
            "Invalid preprocessed image values."
        )

    return image_tensor


# ============================================================
# LOAD AND PREPROCESS IMAGE
# ============================================================

def load_image(image_path):

    with Image.open(image_path) as image:

        image_tensor = preprocess_image(image)

    return image_tensor


# ============================================================
# EXTRACT IMAGE EMBEDDINGS
# ============================================================

def encode_images(images, vision_model):

    pixel_values = torch.stack(
        images,
        dim=0
    ).to(DEVICE)

    with torch.inference_mode():

        # Direct CPU-compatible vision encoder.
        # MedCLIP internally repeats grayscale channels.

        features = vision_model(
            pixel_values,
            project=True
        )

        features = F.normalize(
            features,
            p=2,
            dim=-1
        )

    if features.ndim != 2:

        raise ValueError(
            f"Invalid feature shape: {features.shape}"
        )

    if features.shape[1] != FEATURE_DIM:

        raise ValueError(
            f"Unexpected feature dimension: {features.shape}"
        )

    if not torch.isfinite(features).all():

        raise ValueError(
            "Non-finite image features detected."
        )

    return features.cpu()


# ============================================================
# VERIFY REAL IMAGE PREPROCESSING
# ============================================================

def verify_preprocessing(metadata, vision_model):

    print("\n" + "=" * 60)
    print("REAL IMAGE PREPROCESSING TEST")
    print("=" * 60)

    row = metadata[
        metadata["split"] == "train"
    ].iloc[0]

    image_path = resolve_image_path(
        row["image_path"]
    )

    with Image.open(image_path) as image:

        print("Image:", image_path.name)
        print("Original image size:", image.size)
        print("Original image mode:", image.mode)

        image_tensor = preprocess_image(image)

    print(
        "MedCLIP image mean:",
        IMAGE_MEAN.tolist()
    )

    print(
        "MedCLIP image std:",
        IMAGE_STD.tolist()
    )

    print(
        "Processed image shape:",
        image_tensor.unsqueeze(0).shape
    )

    print(
        "Processed image minimum:",
        image_tensor.min().item()
    )

    print(
        "Processed image maximum:",
        image_tensor.max().item()
    )

    features = encode_images(
        [image_tensor],
        vision_model
    )

    print("Feature shape:", features.shape)

    print(
        "Feature norm:",
        torch.linalg.vector_norm(
            features,
            dim=-1
        ).tolist()
    )

    print(
        "All features finite:",
        torch.isfinite(features).all().item()
    )

    print("\nReal image preprocessing test passed.")


# ============================================================
# EXTRACT FEATURES FOR ONE SPLIT
# ============================================================

def extract_split(metadata, split, vision_model):

    print("\n" + "=" * 60)
    print(f"EXTRACTING {split.upper()} FEATURES")
    print("=" * 60)

    split_data = metadata[
        metadata["split"] == split
    ].reset_index(drop=True)

    total_images = len(split_data)

    print("Total images:", total_images)

    if total_images != EXPECTED_COUNTS[split]:

        raise ValueError(
            f"Unexpected image count for {split}: "
            f"{total_images}"
        )

    output_file = (
        FEATURE_DIR
        / f"{split}_medclip_classification.pt"
    )

    all_features = []
    all_labels = []
    all_image_paths = []
    all_patient_ids = []

    start_time = time.time()

    for start in tqdm(
        range(0, total_images, BATCH_SIZE),
        desc=f"MedCLIP {split}"
    ):

        batch_data = split_data.iloc[
            start:start + BATCH_SIZE
        ]

        images = []
        labels = []
        image_paths = []
        patient_ids = []

        for _, row in batch_data.iterrows():

            image_path = resolve_image_path(
                row["image_path"]
            )

            image_tensor = load_image(
                image_path
            )

            images.append(image_tensor)

            labels.append(
                int(row["label"])
            )

            image_paths.append(
                str(image_path)
            )

            patient_ids.append(
                str(row["patient_id"])
            )

        batch_features = encode_images(
            images,
            vision_model
        )

        if len(batch_features) != len(labels):

            raise ValueError(
                "Batch feature and label count mismatch."
            )

        all_features.append(batch_features)

        all_labels.extend(labels)

        all_image_paths.extend(image_paths)

        all_patient_ids.extend(patient_ids)

        del images
        del batch_features

    # --------------------------------------------------------
    # COMBINE FEATURES
    # --------------------------------------------------------

    image_features = torch.cat(
        all_features,
        dim=0
    )

    labels = torch.tensor(
        all_labels,
        dtype=torch.long
    )

    if image_features.shape != (
        total_images,
        FEATURE_DIM
    ):

        raise ValueError(
            "Feature shape mismatch."
        )

    if len(labels) != total_images:

        raise ValueError(
            "Label count mismatch."
        )

    if not torch.isfinite(image_features).all():

        raise ValueError(
            "Invalid extracted features."
        )

    feature_norms = torch.linalg.vector_norm(
        image_features,
        dim=1
    )

    if not torch.allclose(
        feature_norms,
        torch.ones_like(feature_norms),
        atol=1e-5
    ):

        raise ValueError(
            "Feature normalization check failed."
        )

    # --------------------------------------------------------
    # SAVE FEATURES
    # --------------------------------------------------------

    save_data = {

        "image_features": image_features,

        "labels": labels,

        "image_paths": all_image_paths,

        "patient_ids": all_patient_ids,

        "split": split,

        "model_name": "MedCLIP-ViT",

        "feature_dim": FEATURE_DIM,

        "normalized": True,

        "class_names": [
            "NORMAL",
            "PNEUMONIA"
        ],

        "preprocessing": {

            "image_size": IMAGE_SIZE,

            "grayscale": True,

            "square_padding": True,

            "padding_value": 0,

            "interpolation": "bicubic",

            "image_mean": IMAGE_MEAN.tolist(),

            "image_std": IMAGE_STD.tolist()
        }
    }

    temporary_file = output_file.with_suffix(
        ".tmp"
    )

    torch.save(
        save_data,
        temporary_file
    )

    temporary_file.replace(output_file)

    elapsed_time = time.time() - start_time

    print("\nFeature extraction completed.")

    print("Split:", split)

    print(
        "Image feature shape:",
        image_features.shape
    )

    print(
        "Label shape:",
        labels.shape
    )

    print(
        "NORMAL images:",
        (labels == 0).sum().item()
    )

    print(
        "PNEUMONIA images:",
        (labels == 1).sum().item()
    )

    print(
        "Mean feature norm:",
        feature_norms.mean().item()
    )

    print(
        "Execution time:",
        round(elapsed_time / 60, 2),
        "minutes"
    )

    print("Saved to:", output_file)

    del all_features
    del image_features
    del labels
    del save_data

    gc.collect()


# ============================================================
# MAIN FUNCTION
# ============================================================

def main():

    print("=" * 60)
    print("MEDCLIP CLASSIFICATION FEATURE EXTRACTION")
    print("=" * 60)

    print("Device:", DEVICE)
    print("Batch size:", BATCH_SIZE)
    print("Feature dimension:", FEATURE_DIM)
    print("PyTorch:", torch.__version__)

    print("Image mean:", IMAGE_MEAN.tolist())
    print("Image std:", IMAGE_STD.tolist())

    if not METADATA_FILE.exists():

        raise FileNotFoundError(
            METADATA_FILE
        )

    if not CHECKPOINT_FILE.exists():

        raise FileNotFoundError(
            CHECKPOINT_FILE
        )

    print("\nLoading classification metadata...")

    metadata = pd.read_csv(
        METADATA_FILE
    )

    required_columns = [
        "image_path",
        "label",
        "split",
        "patient_id"
    ]

    for column in required_columns:

        if column not in metadata.columns:

            raise ValueError(
                f"Missing metadata column: {column}"
            )

    if metadata[required_columns].isna().any().any():

        raise ValueError(
            "Missing required metadata values."
        )

    if not metadata["label"].isin([0, 1]).all():

        raise ValueError(
            "Unexpected class labels."
        )

    if metadata["split"].value_counts().to_dict() != EXPECTED_COUNTS:

        raise ValueError(
            "Dataset split counts do not match."
        )

    print("Total dataset images:", len(metadata))

    print("\nDataset split counts:")

    print(
        metadata["split"].value_counts()
    )

    vision_model = load_model()

    verify_preprocessing(
        metadata,
        vision_model
    )

    if TEST_ONLY:

        print("\nTEST COMPLETED SUCCESSFULLY.")
        print("Full feature extraction skipped.")

        return

    total_start_time = time.time()

    for split in SPLITS:

        extract_split(
            metadata,
            split,
            vision_model
        )

    total_time = (
        time.time() - total_start_time
    )

    print("\n" + "=" * 60)
    print("ALL MEDCLIP FEATURES EXTRACTED SUCCESSFULLY")
    print("=" * 60)

    print(
        "Total execution time:",
        round(total_time / 60, 2),
        "minutes"
    )

    print("\nOutput files:")

    for split in SPLITS:

        print(
            FEATURE_DIR
            / f"{split}_medclip_classification.pt"
        )


if __name__ == "__main__":

    main()
