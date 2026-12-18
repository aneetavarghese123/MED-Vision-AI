import json
import shutil
import time
import uuid

from pathlib import Path
from django.conf import settings
from django.core.files import File

from .model_comparison_service import validate_uploaded_image
from .corruption_image_service import image_to_base64

from PIL import Image


STORAGE_ROOT = Path(settings.ANALYSIS_STORAGE_ROOT)

SESSION_KEY = "current_xray_analysis"

MAX_AGE = settings.ANALYSIS_SESSION_MAX_AGE


# Create storage directory

STORAGE_ROOT.mkdir(parents=True, exist_ok=True)


# Get current analysis directory

def get_analysis_directory(request):

    analysis_id = request.session.get(SESSION_KEY)

    if not analysis_id:
        return None

    try:
        analysis_id = uuid.UUID(analysis_id).hex

    except (ValueError, TypeError):
        request.session.pop(SESSION_KEY, None)
        return None

    directory = STORAGE_ROOT / analysis_id

    if not directory.is_dir():

        request.session.pop(SESSION_KEY, None)

        return None

    return directory


# Read current image information

def get_current_image(request):

    directory = get_analysis_directory(request)

    if directory is None:
        return None

    metadata_path = directory / "metadata.json"

    if not metadata_path.exists():
        return None

    with open(metadata_path, "r", encoding="utf-8") as file:

        metadata = json.load(file)

    last_accessed = metadata.get("last_accessed", 0)

    if time.time() - last_accessed > MAX_AGE:

        remove_current_image(request)

        return None

    image_path = directory / metadata["stored_name"]

    if not image_path.is_file():
        return None

    # Update last accessed time

    metadata["last_accessed"] = time.time()

    with open(metadata_path, "w", encoding="utf-8") as file:

        json.dump(metadata, file, indent=4)

    return {

        "analysis_id": directory.name,

        "image_name": metadata["image_name"],

        "image_path": image_path,

        "uploaded_at": metadata["uploaded_at"]

    }


# Remove previous image and results

def remove_current_image(request):

    directory = get_analysis_directory(request)

    if directory is not None:

        shutil.rmtree(directory)

    request.session.pop(SESSION_KEY, None)

    request.session.modified = True


# Save newly uploaded X-ray

def save_uploaded_image(request, uploaded_image):

    # Validate using existing validation service

    suffix = validate_uploaded_image(uploaded_image)

    analysis_id = uuid.uuid4().hex

    directory = STORAGE_ROOT / analysis_id

    directory.mkdir(parents=True, exist_ok=False)

    stored_name = "xray" + suffix

    image_path = directory / stored_name

    try:

        uploaded_image.seek(0)

        with open(image_path, "wb") as file:

            for chunk in uploaded_image.chunks():

                file.write(chunk)

        uploaded_image.seek(0)

        current_time = time.time()

        metadata = {

            "analysis_id": analysis_id,

            "image_name": uploaded_image.name,

            "stored_name": stored_name,

            "uploaded_at": current_time,

            "last_accessed": current_time

        }

        metadata_path = directory / "metadata.json"

        with open(metadata_path, "w", encoding="utf-8") as file:

            json.dump(metadata, file, indent=4)

        # Remove old analysis only after new image is saved

        remove_current_image(request)

        # Store new analysis reference

        request.session[SESSION_KEY] = analysis_id

        request.session.modified = True

        return get_current_image(request)

    except Exception:

        shutil.rmtree(directory, ignore_errors=True)

        raise


# Get current image preview

def get_current_image_preview(request):

    current_image = get_current_image(request)

    if current_image is None:
        return None

    with Image.open(current_image["image_path"]) as image:

        return image_to_base64(image)


# Open current image for AI services

def open_current_image(request):

    current_image = get_current_image(request)

    if current_image is None:

        raise ValueError(
            "Please upload an X-ray image from the dashboard."
        )

    image_file = open(
        current_image["image_path"],
        "rb"
    )

    return File(
        image_file,
        name=current_image["image_name"]
    )


# Allowed cached analysis results

RESULT_TYPES = [

    "classification",

    "conformal",

    "retrieval",

    "robustness"

]


# Save analysis result

def save_analysis_result(request, result_type, result):

    if result_type not in RESULT_TYPES:

        raise ValueError("Invalid analysis result type.")

    current_image = get_current_image(request)

    if current_image is None:

        raise ValueError("No active X-ray image.")

    directory = get_analysis_directory(request)

    result_path = directory / f"{result_type}.json"

    temporary_path = directory / (
        f"{result_type}_{uuid.uuid4().hex}.tmp"
    )

    try:

        with open(temporary_path, "w", encoding="utf-8") as file:

            json.dump(
                result,
                file,
                indent=4,
                allow_nan=False
            )

        temporary_path.replace(result_path)

    finally:

        if temporary_path.exists():

            temporary_path.unlink()

    return result


# Read previously saved analysis result

def get_analysis_result(request, result_type):

    if result_type not in RESULT_TYPES:

        raise ValueError("Invalid analysis result type.")

    current_image = get_current_image(request)

    if current_image is None:
        return None

    directory = get_analysis_directory(request)

    result_path = directory / f"{result_type}.json"

    if not result_path.exists():
        return None

    with open(result_path, "r", encoding="utf-8") as file:

        return json.load(file)


# Check which analyses are completed

def get_analysis_status(request):

    status = {

        "classification": False,

        "conformal": False,

        "retrieval": False,

        "robustness": False

    }

    current_image = get_current_image(request)

    if current_image is None:
        return status

    directory = get_analysis_directory(request)

    for result_type in RESULT_TYPES:

        result_path = directory / f"{result_type}.json"

        status[result_type] = result_path.is_file()

    return status


# Common image information for all pages

def get_analysis_context(request):

    current_image = get_current_image(request)

    if current_image is None:

        return {

            "has_image": False,

            "image_name": None,

            "image_preview": None,

            "analysis_status": get_analysis_status(request)

        }

    return {

        "has_image": True,

        "image_name": current_image["image_name"],

        "image_preview": get_current_image_preview(request),

        "analysis_status": get_analysis_status(request)

    }


# Delete expired analysis workspaces

def cleanup_expired_analyses():

    current_time = time.time()

    removed_count = 0

    for directory in STORAGE_ROOT.iterdir():

        if not directory.is_dir():
            continue

        try:

            uuid.UUID(directory.name)

        except ValueError:

            continue

        metadata_path = directory / "metadata.json"

        if not metadata_path.exists():
            continue

        try:

            with open(
                metadata_path,
                "r",
                encoding="utf-8"
            ) as file:

                metadata = json.load(file)

            last_accessed = metadata.get(
                "last_accessed",
                0
            )

            if current_time - last_accessed > MAX_AGE:

                shutil.rmtree(directory)

                removed_count += 1

        except (OSError, ValueError):

            continue

    return removed_count