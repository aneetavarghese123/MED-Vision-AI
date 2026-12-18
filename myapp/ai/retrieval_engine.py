
from pathlib import Path
import json
import threading

import open_clip
import torch
import torch.nn.functional as F
from PIL import Image


# ============================================================
# PROJECT PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

FEATURE_PATH = (
    BASE_DIR
    / "ai_training"
    / "features"
    / "train_biomedclip_features.pt"
)

CONFORMAL_PATH = (
    BASE_DIR
    / "ai_training"
    / "results"
    / "conformal_reference_support.json"
)

MODEL_NAME = (
    "hf-hub:microsoft/"
    "BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
)

DEVICE = "cpu"

IMAGE_CENTERING_ALPHA = 1.0
TEXT_CENTERING_ALPHA = 0.5

TOP_K = 5

# ============================================================
# CACHED OBJECTS
# ============================================================

_model = None
_preprocess = None

_reference_features = None
_reference_reports = None

_image_mean = None

_conformal_thresholds = None

_model_lock = threading.Lock()


# ============================================================
# LOAD TRAINING REFERENCE DATABASE
# ============================================================

def _load_feature_database():

    if not FEATURE_PATH.exists():
        raise FileNotFoundError(
            f"Training feature file not found: {FEATURE_PATH}"
        )

    data = torch.load(
        FEATURE_PATH,
        map_location=DEVICE,
        weights_only=False
    )

    image_features = data["image_features"].float()
    text_features = data["text_features"].float()

    report_ids = data["report_ids"]
    impressions = data["impressions"]

    image_filenames = data.get(
        "image_filenames",
        []
    )

    if len(report_ids) != len(text_features):
        raise ValueError(
            "Report IDs and text features do not match."
        )

    if len(impressions) != len(report_ids):
        raise ValueError(
            "Impressions and report IDs do not match."
        )

    if len(image_features) == 0:
        raise ValueError(
            "Training image features are empty."
        )

    if not torch.isfinite(image_features).all():
        raise ValueError(
            "Invalid training image features found."
        )

    if not torch.isfinite(text_features).all():
        raise ValueError(
            "Invalid training text features found."
        )

    # Same training image mean used during calibration.
    image_mean = image_features.mean(dim=0)

    unique_reports = {}
    unique_text_features = []

    for index, report_id in enumerate(report_ids):

        report_key = str(report_id)

        if report_key in unique_reports:
            continue

        impression = str(
            impressions[index]
        ).strip()

        if not impression:
            continue

        unique_reports[report_key] = {
            "report_id": report_key,
            "impression": impression,
            "image_filename": (
                str(image_filenames[index])
                if index < len(image_filenames)
                else ""
            )
        }

        unique_text_features.append(
            text_features[index]
        )

    if not unique_text_features:
        raise ValueError(
            "No usable training reference reports found."
        )

    unique_text_features = torch.stack(
        unique_text_features
    )

    # Same unique-report text mean used during calibration.
    text_mean = unique_text_features.mean(dim=0)

    centered_text = (
        unique_text_features
        - TEXT_CENTERING_ALPHA * text_mean
    )

    centered_text = F.normalize(
        centered_text,
        dim=-1
    )

    return (
        image_mean,
        centered_text,
        list(unique_reports.values())
    )


# ============================================================
# LOAD CONFORMAL THRESHOLDS
# ============================================================

def _load_conformal_thresholds():

    if not CONFORMAL_PATH.exists():
        raise FileNotFoundError(
            "Conformal calibration file not found. "
            f"Expected: {CONFORMAL_PATH}"
        )

    with open(
        CONFORMAL_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        data = json.load(file)

    thresholds = data.get("thresholds", {})

    threshold_90 = thresholds.get("0.1", {}).get(
        "nonconformity_threshold"
    )

    threshold_95 = thresholds.get("0.05", {}).get(
        "nonconformity_threshold"
    )

    if threshold_90 is None or threshold_95 is None:
        raise ValueError(
            "90% or 95% conformal threshold is missing. "
            "Run the calibration script again."
        )

    threshold_90 = float(threshold_90)
    threshold_95 = float(threshold_95)

    if not (
        0 <= threshold_90 <= 2
        and 0 <= threshold_95 <= 2
    ):
        raise ValueError(
            "Invalid conformal thresholds in calibration file."
        )

    return {
        "90": threshold_90,
        "95": threshold_95
    }


# ============================================================
# LOAD MODEL AND DATABASE ONCE
# ============================================================

def _load_model_and_database():

    global _model
    global _preprocess
    global _reference_features
    global _reference_reports
    global _image_mean
    global _conformal_thresholds

    if (
        _model is not None
        and _reference_features is not None
        and _conformal_thresholds is not None
    ):
        return

    with _model_lock:

        if (
            _model is not None
            and _reference_features is not None
            and _conformal_thresholds is not None
        ):
            return

        (
            image_mean,
            reference_features,
            reference_reports
        ) = _load_feature_database()

        conformal_thresholds = (
            _load_conformal_thresholds()
        )

        model, _, preprocess = (
            open_clip.create_model_and_transforms(
                MODEL_NAME,
                device=DEVICE
            )
        )

        model.eval()

        _model = model
        _preprocess = preprocess

        _image_mean = image_mean

        _reference_features = reference_features
        _reference_reports = reference_reports

        _conformal_thresholds = conformal_thresholds


# ============================================================
# RETRIEVE SIMILAR REPORTS AND CONFORMAL SUPPORT
# ============================================================

def retrieve_similar_reports(
    uploaded_image,
    top_k=TOP_K
):

    _load_model_and_database()

    # Read uploaded X-ray.
    image = Image.open(
        uploaded_image
    ).convert("RGB")

    image_tensor = (
        _preprocess(image)
        .unsqueeze(0)
        .to(DEVICE)
    )

    with torch.inference_mode():

        # Extract BioMedCLIP image embedding.
        image_features = _model.encode_image(
            image_tensor
        )

        image_features = image_features.float()

        if not torch.isfinite(image_features).all():
            raise ValueError(
                "The model generated invalid image features."
            )

        # Apply the same image centering as calibration.
        centered_image = (
            image_features
            - IMAGE_CENTERING_ALPHA * _image_mean
        )

        centered_image = F.normalize(
            centered_image,
            dim=-1
        )

        # Similarity against the fixed training reference pool.
        similarities = (
            centered_image @ _reference_features.T
        ).squeeze(0)

    if not torch.isfinite(similarities).all():
        raise ValueError(
            "The model produced invalid similarity values."
        )

    similarities = similarities.clamp(
        min=-1.0,
        max=1.0
    )

    # --------------------------------------------------------
    # CONFORMAL REFERENCE SUPPORT
    # --------------------------------------------------------

    best_similarity = float(
        similarities.max().item()
    )

    nonconformity_score = (
        1.0 - best_similarity
    )

    threshold_90 = _conformal_thresholds["90"]
    threshold_95 = _conformal_thresholds["95"]

    minimum_similarity_90 = (
        1.0 - threshold_90
    )

    minimum_similarity_95 = (
        1.0 - threshold_95
    )

    reference_set_size_90 = int(
        (
            similarities >= minimum_similarity_90
        ).sum().item()
    )

    reference_set_size_95 = int(
        (
            similarities >= minimum_similarity_95
        ).sum().item()
    )

    support_90 = (
        nonconformity_score <= threshold_90
    )

    support_95 = (
        nonconformity_score <= threshold_95
    )

    conformal_support = {
        "best_similarity": round(
            best_similarity,
            4
        ),

        "nonconformity_score": round(
            nonconformity_score,
            4
        ),

        "support_90": support_90,

        "support_95": support_95,

        "threshold_90": round(
            threshold_90,
            6
        ),

        "threshold_95": round(
            threshold_95,
            6
        ),

        "minimum_similarity_90": round(
            minimum_similarity_90,
            6
        ),

        "minimum_similarity_95": round(
            minimum_similarity_95,
            6
        ),

        "reference_set_size_90": (
            reference_set_size_90
        ),

        "reference_set_size_95": (
            reference_set_size_95
        ),

        "total_reference_reports": len(
            _reference_reports
        )
    }

    # --------------------------------------------------------
    # TOP-K REPORT RETRIEVAL
    # --------------------------------------------------------

    top_k = max(
        1,
        min(
            int(top_k),
            len(_reference_reports)
        )
    )

    scores, indices = torch.topk(
        similarities,
        k=top_k
    )

    results = []

    for score, index in zip(
        scores.tolist(),
        indices.tolist()
    ):

        report = _reference_reports[index]

        results.append({
            "rank": len(results) + 1,
            "report_id": report["report_id"],
            "impression": report["impression"],
            "similarity": round(
                float(score),
                4
            )
        })

    return {
        "results": results,
        "conformal_support": conformal_support
    }
