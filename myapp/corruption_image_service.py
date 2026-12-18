import sys
import base64
import hashlib

from pathlib import Path
from io import BytesIO

from PIL import Image


BASE_DIR = Path(__file__).resolve().parent.parent

CLASSIFICATION_DIR = (
    BASE_DIR / "ai_training" / "classification"
)

if str(CLASSIFICATION_DIR) not in sys.path:
    sys.path.insert(0, str(CLASSIFICATION_DIR))


from classification_corruption_robustness import (
    apply_corruption,
    CORRUPTIONS
)


CORRUPTION_NAMES = {
    "gaussian_noise": "Gaussian Noise",
    "gaussian_blur": "Gaussian Blur",
    "brightness": "Reduced Brightness",
    "contrast": "Reduced Contrast"
}


SEVERITY_NAMES = {
    1: "Mild",
    2: "Moderate",
    3: "Severe"
}


# ============================================================
# CONVERT IMAGE INTO BASE64
# ============================================================

def image_to_base64(image):

    preview = image.copy()

    preview.thumbnail((512, 512))

    buffer = BytesIO()

    preview.save(buffer, format="PNG")

    encoded_image = base64.b64encode(
        buffer.getvalue()
    ).decode("utf-8")

    return "data:image/png;base64," + encoded_image


# ============================================================
# GENERATE CORRUPTION IMAGES
# ============================================================

def generate_corruption_images(uploaded_image):

    if uploaded_image is None:
        raise ValueError("Please upload an image.")

    if uploaded_image.size > 10 * 1024 * 1024:
        raise ValueError("Image size exceeds 10 MB.")

    uploaded_image.seek(0)

    image_bytes = uploaded_image.read()

    uploaded_image.seek(0)

    # Use the same image hash as the inference worker

    image_id = hashlib.sha256(
        image_bytes
    ).hexdigest()

    # Load and validate the original image

    with Image.open(BytesIO(image_bytes)) as source:

        if source.format not in ["PNG", "JPEG"]:
            raise ValueError(
                "Only PNG and JPEG images are supported."
            )

        if source.width * source.height > 20000000:
            raise ValueError(
                "Image resolution is too large."
            )

        original_image = source.copy()

    # Original image

    original = {
        "name": "Original Image",
        "corruption": "clean",
        "severity": 0,
        "severity_name": "Original",
        "image": image_to_base64(original_image)
    }

    corruption_groups = []

    total_corrupted_images = 0

    # Generate all corruption conditions

    for corruption, settings in CORRUPTIONS.items():

        images = []

        for severity in range(1, len(settings) + 1):

            corrupted_image = apply_corruption(
                original_image,
                corruption,
                severity,
                image_id
            )

            images.append({

                "corruption": corruption,

                "name": CORRUPTION_NAMES[corruption],

                "severity": severity,

                "severity_name": (
                    SEVERITY_NAMES[severity]
                ),

                "setting": settings[severity - 1],

                "image": image_to_base64(
                    corrupted_image
                )

            })

            total_corrupted_images += 1

        corruption_groups.append({

            "corruption": corruption,

            "name": CORRUPTION_NAMES[corruption],

            "images": images

        })

    return {

        "original": original,

        "corruption_groups": corruption_groups,

        "total_corruption_types": len(
            corruption_groups
        ),

        "total_corrupted_images": (
            total_corrupted_images
        ),

        "total_images": (
            total_corrupted_images + 1
        )

    }