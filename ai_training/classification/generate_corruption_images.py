from pathlib import Path

import numpy as np

from PIL import Image, ImageFilter, ImageEnhance


# ==========================================
# PROJECT CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

IMAGE_PATH = (
    PROJECT_ROOT
    / "dataset"
    / "classification_dataset"
    / "chest_xray"
    / "test"
    / "PNEUMONIA"
    / "person100_bacteria_475.jpeg"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "myapp"
    / "static"
    / "corruption_images"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# LOAD ORIGINAL IMAGE
# ==========================================

image = Image.open(IMAGE_PATH).convert("L")

image.save(OUTPUT_DIR / "original.png")

print("Original image saved.")


# ==========================================
# GAUSSIAN NOISE
# ==========================================

noise_levels = [5, 15, 30]

rng = np.random.default_rng(42)

for severity, sigma in enumerate(noise_levels, start=1):

    image_array = np.array(image, dtype=np.float32)

    noise = rng.normal(
        0,
        sigma,
        image_array.shape
    )

    noisy_array = image_array + noise

    noisy_array = np.clip(
        noisy_array,
        0,
        255
    ).astype(np.uint8)

    noisy_image = Image.fromarray(noisy_array)

    noisy_image.save(
        OUTPUT_DIR / f"noise_{severity}.png"
    )

    print(f"Gaussian Noise - Severity {severity} saved")


# ==========================================
# GAUSSIAN BLUR
# ==========================================

blur_levels = [1, 2, 4]

for severity, radius in enumerate(blur_levels, start=1):

    blurred_image = image.filter(
        ImageFilter.GaussianBlur(radius=radius)
    )

    blurred_image.save(
        OUTPUT_DIR / f"blur_{severity}.png"
    )

    print(f"Gaussian Blur - Severity {severity} saved")


# ==========================================
# BRIGHTNESS
# ==========================================

brightness_levels = [0.8, 0.6, 0.4]

for severity, factor in enumerate(brightness_levels, start=1):

    brightness_image = ImageEnhance.Brightness(
        image
    ).enhance(factor)

    brightness_image.save(
        OUTPUT_DIR / f"brightness_{severity}.png"
    )

    print(f"Brightness - Severity {severity} saved")


# ==========================================
# CONTRAST
# ==========================================

contrast_levels = [0.8, 0.6, 0.4]

for severity, factor in enumerate(contrast_levels, start=1):

    contrast_image = ImageEnhance.Contrast(
        image
    ).enhance(factor)

    contrast_image.save(
        OUTPUT_DIR / f"contrast_{severity}.png"
    )

    print(f"Contrast - Severity {severity} saved")


# ==========================================
# COMPLETION
# ==========================================

print("\n======================================")
print("CORRUPTION IMAGE GENERATION COMPLETED")
print("======================================")

print("Total images generated: 13")

print("Output directory:", OUTPUT_DIR)