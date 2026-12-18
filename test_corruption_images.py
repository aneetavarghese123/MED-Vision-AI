import argparse
import base64

from pathlib import Path

from django.core.files.uploadedfile import (
    SimpleUploadedFile
)

from myapp.corruption_image_service import (
    generate_corruption_images
)


parser = argparse.ArgumentParser()

parser.add_argument(
    "--image",
    required=True
)

args = parser.parse_args()

image_path = Path(args.image)

if not image_path.is_file():
    raise FileNotFoundError(image_path)


uploaded_image = SimpleUploadedFile(
    image_path.name,
    image_path.read_bytes()
)


result = generate_corruption_images(
    uploaded_image
)


print("\n" + "=" * 60)

print("CORRUPTION IMAGE GENERATION")

print("=" * 60)


print(
    "Original image:",
    result["original"]["name"]
)


for group in result["corruption_groups"]:

    print("\nCORRUPTION:", group["name"])

    for image in group["images"]:

        print(
            "Severity:",
            image["severity_name"],
            "| Setting:",
            image["setting"]
        )


# Verify image count

assert result["total_corrupted_images"] == 12

assert result["total_images"] == 13


# Save previews for visual verification

OUTPUT_DIR = (
    Path(__file__).resolve().parent
    / "ai_training"
    / "classification"
    / "results"
    / "live_inference"
    / "corruption_previews"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


def save_preview(image_data, filename):

    encoded_data = image_data.split(",", 1)[1]

    image_bytes = base64.b64decode(encoded_data)

    output_path = OUTPUT_DIR / filename

    output_path.write_bytes(image_bytes)


save_preview(
    result["original"]["image"],
    "original.png"
)


for group in result["corruption_groups"]:

    for image in group["images"]:

        filename = (
            f'{image["corruption"]}_'
            f'{image["severity"]}.png'
        )

        save_preview(
            image["image"],
            filename
        )


print("\n" + "=" * 60)

print("CORRUPTION IMAGE SERVICE TEST PASSED")

print("=" * 60)

print(
    "Corruption types:",
    result["total_corruption_types"]
)

print(
    "Corrupted images:",
    result["total_corrupted_images"]
)

print(
    "Total images:",
    result["total_images"]
)

print(
    "Preview images saved:",
    OUTPUT_DIR
)