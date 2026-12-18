import os
import json
import argparse

from pathlib import Path

import django

os.environ.setdefault(
    "DJANGO_SETTINGS_MODULE",
    "medical_project.settings"
)

django.setup()

from django.core.files.uploadedfile import SimpleUploadedFile

from myapp.model_comparison_service import (
    compare_uploaded_image
)


parser = argparse.ArgumentParser()

parser.add_argument("--image", required=True)

parser.add_argument(
    "--corruptions",
    action="store_true"
)

args = parser.parse_args()

image_path = Path(args.image)

uploaded_image = SimpleUploadedFile(

    image_path.name,

    image_path.read_bytes()

)

result = compare_uploaded_image(

    uploaded_image,

    include_corruptions=args.corruptions

)

print("\nMODEL COMPARISON COMPLETED\n")

for model in result["models"]:

    prediction = model["original"]

    print(

        model["model"],

        prediction["predicted_class"],

        prediction["confidence"]

    )

print("\nCONSENSUS:")

print(json.dumps(
    result["consensus"],
    indent=4
))

if args.corruptions:

    print("\nCORRUPTION SUMMARY:")

    print(json.dumps(
        result["corruption_summary"],
        indent=4
    ))

    print(
        "Consensus conditions:",
        len(result["corruption_consensus"])
    )

print("\nSERVICE TEST PASSED")