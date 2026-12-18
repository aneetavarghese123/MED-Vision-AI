
from pathlib import Path

import torch
import torch.nn.functional as F

from medclip import (
    MedCLIPModel,
    MedCLIPVisionModelViT
)


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CHECKPOINT_FILE = (
    PROJECT_ROOT
    / "pretrained"
    / "medclip-vit"
    / "pytorch_model.bin"
)

DEVICE = torch.device("cpu")

torch.set_num_threads(4)


# ============================================================
# MODEL VERIFICATION
# ============================================================

print("=" * 60)
print("MEDCLIP CPU MODEL VERIFICATION")
print("=" * 60)

print("\nDevice:", DEVICE)
print("PyTorch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
print("Checkpoint:", CHECKPOINT_FILE)


# ============================================================
# CHECK PRETRAINED FILE
# ============================================================

if not CHECKPOINT_FILE.exists():
    raise FileNotFoundError(
        f"Checkpoint not found: {CHECKPOINT_FILE}"
    )

print("\nCheckpoint found successfully.")

print(
    "Checkpoint size:",
    round(CHECKPOINT_FILE.stat().st_size / (1024 * 1024), 2),
    "MB"
)


# ============================================================
# INITIALIZE MEDCLIP MODEL
# ============================================================

print("\nInitializing MedCLIP ViT...")

model = MedCLIPModel(
    vision_cls=MedCLIPVisionModelViT
)

print("Model initialized successfully.")


# ============================================================
# LOAD CHECKPOINT ON CPU
# ============================================================

print("\nLoading pretrained checkpoint on CPU...")

state_dict = torch.load(
    CHECKPOINT_FILE,
    map_location=DEVICE,
    weights_only=True
)


# ============================================================
# FIX POSITION IDS COMPATIBILITY
# ============================================================

obsolete_key = (
    "text_model.model.embeddings.position_ids"
)

if (
    obsolete_key in state_dict
    and obsolete_key not in model.state_dict()
):

    state_dict.pop(obsolete_key)

    print("Removed obsolete position_ids buffer.")


# ============================================================
# LOAD PRETRAINED MODEL WEIGHTS
# ============================================================

model.load_state_dict(
    state_dict,
    strict=True
)

del state_dict

model.to(DEVICE)
model.eval()

print("\nPretrained MedCLIP ViT loaded successfully on CPU")


# ============================================================
# TEST IMAGE ENCODER
# ============================================================

print("\nTesting image encoder...")

dummy_image = torch.zeros(
    1,
    3,
    224,
    224,
    device=DEVICE
)

with torch.inference_mode():

    # Call the vision encoder directly to avoid
    # MedCLIP's internal CUDA-specific encode_image method.

    image_features = model.vision_model(
        dummy_image
    )

    image_features = F.normalize(
        image_features,
        p=2,
        dim=-1
    )


# ============================================================
# VERIFY EXTRACTED FEATURES
# ============================================================

if not torch.isfinite(image_features).all():
    raise ValueError(
        "Non-finite image features detected."
    )

print("\nImage encoder executed successfully.")

print("Input shape:", dummy_image.shape)

print("Output shape:", image_features.shape)

print("Feature dimension:", image_features.shape[-1])

print("Feature device:", image_features.device)

print(
    "Feature norm:",
    torch.linalg.vector_norm(
        image_features,
        dim=-1
    ).tolist()
)

print(
    "All features finite:",
    torch.isfinite(image_features).all().item()
)


# ============================================================
# COMPLETION
# ============================================================

print("\n" + "=" * 60)
print("MEDCLIP MODEL VERIFICATION COMPLETED")
print("=" * 60)
