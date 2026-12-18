import json
import subprocess
import tempfile
import logging

from pathlib import Path
from threading import Lock


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

PYTHON_EXE = (
    BASE_DIR
    / "venv_medclip"
    / "Scripts"
    / "python.exe"
)

INFERENCE_SCRIPT = (
    BASE_DIR
    / "ai_training"
    / "classification"
    / "medclip_inference.py"
)

logger = logging.getLogger(__name__)

classification_lock = Lock()


# ============================================================
# CLASSIFICATION SERVICE
# ============================================================

def classify_uploaded_image(uploaded_image):

    if not PYTHON_EXE.is_file():

        raise FileNotFoundError(
            "MedCLIP Python environment not found."
        )

    if not INFERENCE_SCRIPT.is_file():

        raise FileNotFoundError(
            "MedCLIP inference script not found."
        )

    suffix = Path(uploaded_image.name).suffix.lower()

    if suffix not in [".png", ".jpg", ".jpeg"]:

        raise ValueError(
            "Only PNG and JPEG images are supported."
        )

    if uploaded_image.size > 10 * 1024 * 1024:

        raise ValueError(
            "Image size must not exceed 10 MB."
        )

    with classification_lock:

        with tempfile.TemporaryDirectory() as temp_dir:

            temp_dir = Path(temp_dir)

            image_path = temp_dir / ("input" + suffix)

            output_path = temp_dir / "result.json"

            # Save uploaded image temporarily.

            uploaded_image.seek(0)

            with open(image_path, "wb") as file:

                for chunk in uploaded_image.chunks():

                    file.write(chunk)

            uploaded_image.seek(0)

            # Execute MedCLIP using its own environment.

            command = [
                str(PYTHON_EXE),
                str(INFERENCE_SCRIPT),
                str(image_path),
                str(output_path)
            ]

            print("Starting MedCLIP classification...")

            process = subprocess.run(
                command,
                cwd=str(BASE_DIR),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=600
            )

            if process.returncode != 0:

                logger.error(
                    "MedCLIP inference failed:\n%s",
                    process.stderr
                )

                raise RuntimeError(
                    "MedCLIP classification failed. "
                    "Check the server terminal."
                )

            if not output_path.is_file():

                raise RuntimeError(
                    "Classification result was not generated."
                )

            with open(
                output_path,
                "r",
                encoding="utf-8"
            ) as file:

                result = json.load(file)

            print("MedCLIP classification completed.")

            return result