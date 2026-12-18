
import torch
import open_clip
import pandas as pd

from pathlib import Path
from PIL import Image
import torch.nn.functional as F


# --------------------------------------------------
# BASIC CONFIGURATION
# --------------------------------------------------

torch.set_num_threads(4)

MODEL_NAME = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"

PROJECT_ROOT = Path(__file__).resolve().parents[1]

METADATA_PATH = (
    PROJECT_ROOT
    / "dataset"
    / "IU_Chest_XRay"
    / "processed"
    / "metadata.csv"
)

DEVICE = "cpu"


# --------------------------------------------------
# LOAD BIOMEDCLIP
# --------------------------------------------------

print("Loading BioMedCLIP...")
print("Device:", DEVICE)

model, preprocess_train, preprocess_val = (
    open_clip.create_model_and_transforms(
        MODEL_NAME,
        device=DEVICE
    )
)

tokenizer = open_clip.get_tokenizer(MODEL_NAME)

model.eval()

for parameter in model.parameters():
    parameter.requires_grad = False

print("\nBioMedCLIP loaded successfully!")


# --------------------------------------------------
# FIND A REAL IU CHEST X-RAY IMAGE
# --------------------------------------------------

print("\nLoading IU Chest X-Ray dataset...")

if not METADATA_PATH.exists():
    raise FileNotFoundError(
        f"Metadata file not found: {METADATA_PATH}"
    )

metadata = pd.read_csv(METADATA_PATH)

required_columns = ["image_path", "split"]

for column in required_columns:
    if column not in metadata.columns:
        raise ValueError(
            f"Required column missing from metadata: {column}"
        )

train_data = metadata[
    (metadata["split"] == "train")
    & metadata["image_path"].notna()
]

selected_image = None

for relative_path in train_data["image_path"]:
    image_path = PROJECT_ROOT / str(relative_path)

    if image_path.exists():
        selected_image = image_path
        break

if selected_image is None:
    raise FileNotFoundError(
        "No existing training image was found in metadata.csv"
    )

print("Selected image:", selected_image.name)

image = Image.open(selected_image).convert("RGB")


# --------------------------------------------------
# IMAGE PREPROCESSING
# --------------------------------------------------

print("\nApplying BioMedCLIP validation preprocessing...")

image_tensor = preprocess_val(image).unsqueeze(0)

print("Image tensor shape:", image_tensor.shape)
print("Image tensor dtype:", image_tensor.dtype)


# --------------------------------------------------
# TEXT INPUT
# --------------------------------------------------

sample_text = [
    "Chest X-ray showing no acute cardiopulmonary abnormality."
]

tokens = tokenizer(sample_text)


# --------------------------------------------------
# EXTRACT IMAGE AND TEXT FEATURES
# --------------------------------------------------

print("\nExtracting image and text features...")

with torch.inference_mode():

    image_features = model.encode_image(image_tensor)

    text_features = model.encode_text(tokens)

    image_features = F.normalize(
        image_features,
        dim=-1
    )

    text_features = F.normalize(
        text_features,
        dim=-1
    )

    similarity = (
        image_features @ text_features.T
    )


# --------------------------------------------------
# VALIDATION RESULTS
# --------------------------------------------------

print("\n========== BIOMEDCLIP IMAGE TEST ==========")

print("Image feature shape:", image_features.shape)

print("Text feature shape:", text_features.shape)

print(
    "Image features finite:",
    torch.isfinite(image_features).all().item()
)

print(
    "Text features finite:",
    torch.isfinite(text_features).all().item()
)

print(
    "Cosine similarity:",
    similarity.item()
)

print(
    "Image feature dimension:",
    image_features.shape[-1]
)

print(
    "Text feature dimension:",
    text_features.shape[-1]
)

print(
    "Model device:",
    next(model.parameters()).device
)

print("\nBioMedCLIP image and text feature test completed.")
