
import csv
import json
import random
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import open_clip

from PIL import Image, ImageEnhance, ImageFilter
from tqdm import tqdm


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

FEATURE_DIR = PROJECT_ROOT / "ai_training" / "features"
CHECKPOINT_DIR = PROJECT_ROOT / "ai_training" / "checkpoints"
RESULT_DIR = PROJECT_ROOT / "ai_training" / "results"

IMAGE_DIR = (
    PROJECT_ROOT
    / "dataset"
    / "IU_Chest_XRay"
    / "images"
)

METADATA_FILE = (
    PROJECT_ROOT
    / "dataset"
    / "IU_Chest_XRay"
    / "processed"
    / "metadata.csv"
)

TEST_FEATURE_FILE = (
    FEATURE_DIR / "test_biomedclip_features.pt"
)

MULTIPOSITIVE_CHECKPOINT = (
    CHECKPOINT_DIR / "best_retrieval_multipositive.pth"
)

SYMMETRIC_CHECKPOINT = (
    CHECKPOINT_DIR / "best_retrieval_reportid_symmetric.pth"
)

JSON_OUTPUT = (
    RESULT_DIR / "unified_corruption_robustness_test.json"
)

CSV_OUTPUT = (
    RESULT_DIR / "unified_corruption_robustness_test.csv"
)

MODEL_NAME = (
    "hf-hub:microsoft/"
    "BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

BATCH_SIZE = 16
SEED = 42

torch.set_num_threads(4)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# ============================================================
# CORRUPTION SETTINGS
# ============================================================

CORRUPTIONS = {
    "gaussian_noise": {
        1: 5.0,
        2: 15.0,
        3: 30.0
    },

    "gaussian_blur": {
        1: 0.5,
        2: 1.0,
        3: 2.0
    },

    "brightness": {
        1: 0.8,
        2: 0.6,
        3: 0.4
    },

    "contrast": {
        1: 0.8,
        2: 0.6,
        3: 0.4
    }
}


# ============================================================
# RETRIEVAL MODEL ARCHITECTURE
# ============================================================

class ProjectionHead(nn.Module):

    def __init__(self):

        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(512, 256),
            nn.GELU(),
            nn.Linear(256, 512)
        )

        self.residual_scale = nn.Parameter(
            torch.tensor(0.1)
        )

        nn.init.zeros_(self.network[2].weight)
        nn.init.zeros_(self.network[2].bias)

    def forward(self, x):

        projected = (
            x
            + self.residual_scale * self.network(x)
        )

        return F.normalize(projected, dim=1)


class RetrievalModel(nn.Module):

    def __init__(self):

        super().__init__()

        self.image_projection = ProjectionHead()
        self.text_projection = ProjectionHead()

    def forward(self, images, texts):

        image_features = self.image_projection(images)
        text_features = self.text_projection(texts)

        return image_features, text_features


# ============================================================
# TEXT NORMALIZATION
# ============================================================

def normalize_impression(text):

    text = str(text).lower()

    text = re.sub(
        r"[^a-z0-9]+",
        " ",
        text
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    ).strip()

    return text


# ============================================================
# GENERAL VALIDATION
# ============================================================

def validate_feature_tensor(name, tensor):

    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a PyTorch tensor.")

    if tensor.ndim != 2:
        raise ValueError(
            f"{name} must be a 2D tensor. "
            f"Received shape: {tuple(tensor.shape)}"
        )

    if tensor.shape[1] != 512:
        raise ValueError(
            f"{name} must have 512 dimensions. "
            f"Received: {tensor.shape[1]}"
        )

    if not torch.isfinite(tensor).all():
        raise ValueError(
            f"{name} contains NaN or infinite values."
        )


# ============================================================
# LOAD TEST FEATURES
# ============================================================

def load_test_features():

    print("\nLoading test feature file...")

    if not TEST_FEATURE_FILE.exists():
        raise FileNotFoundError(TEST_FEATURE_FILE)

    data = torch.load(
        TEST_FEATURE_FILE,
        map_location="cpu",
        weights_only=False
    )

    required_keys = [
        "image_features",
        "text_features",
        "report_ids",
        "impressions"
    ]

    for key in required_keys:

        if key not in data:
            raise KeyError(
                f"Missing key in test feature file: {key}"
            )

    images = data["image_features"].float()
    texts = data["text_features"].float()

    validate_feature_tensor("image_features", images)
    validate_feature_tensor("text_features", texts)

    report_ids = [
        str(value)
        for value in data["report_ids"]
    ]

    impressions = [
        normalize_impression(value)
        for value in data["impressions"]
    ]

    if not (
        len(images)
        == len(texts)
        == len(report_ids)
        == len(impressions)
    ):
        raise ValueError(
            "Test feature counts do not match."
        )

    if any(not value for value in report_ids):
        raise ValueError("Empty report ID found.")

    if any(not value for value in impressions):
        raise ValueError("Empty impression found.")

    images = F.normalize(images, dim=1)
    texts = F.normalize(texts, dim=1)

    image_filenames = data.get("image_filenames")

    if image_filenames is not None:

        image_filenames = [
            Path(str(value)).name
            for value in image_filenames
        ]

        if len(image_filenames) != len(images):
            raise ValueError(
                "image_filenames count does not match image features."
            )

    print("Test images:", len(images))
    print("Feature dimension:", images.shape[1])
    print("Unique report IDs:", len(set(report_ids)))
    print(
        "Unique normalized impressions:",
        len(set(impressions))
    )

    return {
        "images": images,
        "texts": texts,
        "report_ids": report_ids,
        "impressions": impressions,
        "image_filenames": image_filenames
    }


# ============================================================
# BUILD RAW IMAGE INDEX
# ============================================================

def build_image_index():

    print("\nIndexing raw image directory...")

    if not IMAGE_DIR.exists():
        raise FileNotFoundError(
            f"Image directory not found: {IMAGE_DIR}"
        )

    image_index = {}

    for path in IMAGE_DIR.rglob("*"):

        if not path.is_file():
            continue

        key = path.name.lower()

        if key in image_index:
            raise ValueError(
                f"Duplicate image filename found: {path.name}"
            )

        image_index[key] = path.resolve()

    if not image_index:
        raise FileNotFoundError(
            "No images found in the image directory."
        )

    print("Indexed raw images:", len(image_index))

    return image_index


# ============================================================
# RESOLVE IMAGE PATH
# ============================================================

def resolve_image_path(row, image_index):

    raw_path = str(row["image_path"]).strip()

    filename = Path(
        str(row["image_filename"])
    ).name

    candidates = []

    supplied_path = Path(raw_path)

    if supplied_path.is_absolute():
        candidates.append(supplied_path)

    candidates.append(PROJECT_ROOT / supplied_path)
    candidates.append(IMAGE_DIR / filename)

    for candidate in candidates:

        candidate = candidate.resolve()

        if candidate.exists() and candidate.is_file():
            return candidate

    indexed_path = image_index.get(
        filename.lower()
    )

    if indexed_path is not None and indexed_path.exists():
        return indexed_path

    raise FileNotFoundError(
        f"Cannot locate raw image: {filename}\n"
        f"Metadata image_path: {raw_path}"
    )


# ============================================================
# LOAD AND ALIGN RAW TEST IMAGES
# ============================================================

def load_test_metadata(features):

    print("\nLoading test metadata...")

    if not METADATA_FILE.exists():
        raise FileNotFoundError(METADATA_FILE)

    metadata = pd.read_csv(METADATA_FILE)

    required_columns = [
        "image_path",
        "image_filename",
        "report_id",
        "impression",
        "split"
    ]

    for column in required_columns:

        if column not in metadata.columns:
            raise KeyError(
                f"Metadata column missing: {column}"
            )

    test_metadata = metadata[
        metadata["split"].astype(str).str.lower() == "test"
    ].copy()

    test_metadata["impression"] = (
        test_metadata["impression"]
        .fillna("")
        .astype(str)
    )

    test_metadata = test_metadata[
        test_metadata["impression"].str.strip() != ""
    ].copy()

    test_metadata["image_filename"] = (
        test_metadata["image_filename"]
        .astype(str)
        .apply(lambda value: Path(value).name)
    )

    test_metadata.reset_index(
        drop=True,
        inplace=True
    )

    if features["image_filenames"] is not None:

        metadata_by_filename = {}

        for _, row in test_metadata.iterrows():

            filename = row["image_filename"]

            if filename in metadata_by_filename:
                raise ValueError(
                    f"Duplicate metadata filename: {filename}"
                )

            metadata_by_filename[filename] = row

        aligned_rows = []

        for filename in features["image_filenames"]:

            if filename not in metadata_by_filename:
                raise ValueError(
                    "Feature filename missing from metadata: "
                    + filename
                )

            aligned_rows.append(
                metadata_by_filename[filename]
            )

        test_metadata = pd.DataFrame(
            aligned_rows
        ).reset_index(drop=True)

    if len(test_metadata) != len(features["images"]):

        raise ValueError(
            "Metadata and feature counts do not match. "
            f"Metadata={len(test_metadata)}, "
            f"Features={len(features['images'])}"
        )

    metadata_report_ids = [
        str(value)
        for value in test_metadata["report_id"]
    ]

    metadata_impressions = [
        normalize_impression(value)
        for value in test_metadata["impression"]
    ]

    if metadata_report_ids != features["report_ids"]:
        raise ValueError(
            "Report ID ordering mismatch between metadata "
            "and test features."
        )

    if metadata_impressions != features["impressions"]:
        raise ValueError(
            "Impression ordering mismatch between metadata "
            "and test features."
        )

    image_index = build_image_index()

    image_paths = []

    for _, row in tqdm(
        test_metadata.iterrows(),
        total=len(test_metadata),
        desc="Resolving image paths"
    ):

        image_paths.append(
            resolve_image_path(row, image_index)
        )

    print("Aligned raw test images:", len(image_paths))
    print("Metadata and feature ordering verified.")

    return image_paths


# ============================================================
# BUILD UNIQUE REPORT CANDIDATES
# ============================================================

def build_report_candidates(features):

    print("\nBuilding unique report candidates...")

    report_to_index = {}

    candidate_features = []
    candidate_ids = []
    candidate_impressions = []

    for index, report_id in enumerate(
        features["report_ids"]
    ):

        if report_id not in report_to_index:

            report_to_index[report_id] = len(candidate_ids)

            candidate_features.append(
                features["texts"][index]
            )

            candidate_ids.append(report_id)

            candidate_impressions.append(
                features["impressions"][index]
            )

        else:

            candidate_index = report_to_index[report_id]

            if (
                candidate_impressions[candidate_index]
                != features["impressions"][index]
            ):
                raise ValueError(
                    "One report ID has multiple normalized impressions: "
                    + report_id
                )

    candidate_features = torch.stack(candidate_features)

    print("Unique report candidates:", len(candidate_ids))

    return {
        "features": candidate_features,
        "report_ids": candidate_ids,
        "impressions": candidate_impressions
    }


# ============================================================
# APPLY IMAGE CORRUPTIONS
# ============================================================

def apply_corruption(
    image,
    corruption_name,
    severity,
    image_index
):

    parameters = CORRUPTIONS[corruption_name][severity]

    if corruption_name == "gaussian_noise":

        image_array = np.asarray(
            image
        ).astype(np.float32)

        rng = np.random.default_rng(
            SEED
            + image_index * 1009
            + severity * 100000
        )

        noise = rng.normal(
            loc=0.0,
            scale=parameters,
            size=image_array.shape
        )

        noisy_image = np.clip(
            image_array + noise,
            0,
            255
        ).astype(np.uint8)

        return Image.fromarray(noisy_image)

    if corruption_name == "gaussian_blur":

        return image.filter(
            ImageFilter.GaussianBlur(
                radius=parameters
            )
        )

    if corruption_name == "brightness":

        return ImageEnhance.Brightness(
            image
        ).enhance(parameters)

    if corruption_name == "contrast":

        return ImageEnhance.Contrast(
            image
        ).enhance(parameters)

    raise ValueError(
        f"Unknown corruption: {corruption_name}"
    )


# ============================================================
# LOAD BIOMEDCLIP IMAGE ENCODER
# ============================================================

def load_biomedclip():

    print("\nLoading BioMedCLIP image encoder...")

    model, _, preprocess_val = (
        open_clip.create_model_and_transforms(
            MODEL_NAME,
            device=DEVICE
        )
    )

    model.eval()

    for parameter in model.parameters():
        parameter.requires_grad = False

    print("BioMedCLIP loaded successfully.")

    return model, preprocess_val


# ============================================================
# EXTRACT FEATURES FROM CORRUPTED IMAGES
# ============================================================

def extract_corrupted_features(
    image_paths,
    corruption_name,
    severity,
    model,
    preprocess_val
):

    print(
        f"\nExtracting {corruption_name}, "
        f"severity {severity}"
    )

    all_features = []

    total_images = len(image_paths)

    with torch.inference_mode():

        for start in tqdm(
            range(0, total_images, BATCH_SIZE),
            desc=f"{corruption_name}-S{severity}"
        ):

            end = min(
                start + BATCH_SIZE,
                total_images
            )

            batch_images = []

            for image_index in range(start, end):

                image_path = image_paths[image_index]

                with Image.open(image_path) as source:
                    image = source.convert("RGB")

                image = apply_corruption(
                    image,
                    corruption_name,
                    severity,
                    image_index
                )

                processed = preprocess_val(image)

                batch_images.append(processed)

            batch_tensor = torch.stack(
                batch_images
            ).to(DEVICE)

            image_features = model.encode_image(
                batch_tensor
            )

            image_features = F.normalize(
                image_features.float(),
                dim=1
            )

            all_features.append(
                image_features.cpu()
            )

            del batch_tensor
            del image_features

    all_features = torch.cat(
        all_features,
        dim=0
    )

    if len(all_features) != total_images:
        raise ValueError(
            "Corrupted feature count does not match test image count."
        )

    return all_features


# ============================================================
# LOAD RETRIEVAL CHECKPOINTS
# ============================================================

def load_retrieval_checkpoint(checkpoint_path):

    if not checkpoint_path.exists():
        raise FileNotFoundError(checkpoint_path)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=False
    )

    if "model_state_dict" not in checkpoint:
        raise KeyError(
            f"model_state_dict missing: {checkpoint_path}"
        )

    model = RetrievalModel().to(DEVICE)

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    model.eval()

    return model, checkpoint.get("epoch", "Unknown")


# ============================================================
# PROJECT FEATURES IN BATCHES
# ============================================================

def project_features(features, projection_model, projection_type):

    projected_batches = []

    with torch.inference_mode():

        for start in range(0, len(features), 256):

            batch = features[
                start:start + 256
            ].to(DEVICE)

            if projection_type == "image":
                projected = projection_model.image_projection(batch)

            elif projection_type == "text":
                projected = projection_model.text_projection(batch)

            else:
                raise ValueError("Invalid projection type.")

            projected_batches.append(
                projected.cpu()
            )

    return torch.cat(projected_batches, dim=0)


# ============================================================
# PREPARE ALL RETRIEVAL MODELS
# ============================================================

def prepare_retrieval_models(candidates):

    print("\nPreparing retrieval models...")

    models = {}

    models["Original BioMedCLIP"] = {
        "model": None,
        "text_features": candidates["features"],
        "epoch": None
    }

    print("\nLoading multi-positive checkpoint...")

    multipositive_model, multipositive_epoch = (
        load_retrieval_checkpoint(
            MULTIPOSITIVE_CHECKPOINT
        )
    )

    multipositive_text = project_features(
        candidates["features"],
        multipositive_model,
        "text"
    )

    models["Multi-positive"] = {
        "model": multipositive_model,
        "text_features": multipositive_text,
        "epoch": multipositive_epoch
    }

    print("\nLoading report-ID symmetric checkpoint...")

    symmetric_model, symmetric_epoch = (
        load_retrieval_checkpoint(
            SYMMETRIC_CHECKPOINT
        )
    )

    symmetric_text = project_features(
        candidates["features"],
        symmetric_model,
        "text"
    )

    models["Report-ID symmetric"] = {
        "model": symmetric_model,
        "text_features": symmetric_text,
        "epoch": symmetric_epoch
    }

    print("\nAll retrieval models prepared.")

    return models


# ============================================================
# PROJECT IMAGE FEATURES
# ============================================================

def get_model_image_features(
    image_features,
    model_information
):

    model = model_information["model"]

    if model is None:

        return F.normalize(
            image_features,
            dim=1
        )

    return project_features(
        image_features,
        model,
        "image"
    )


# ============================================================
# CALCULATE RETRIEVAL METRICS
# ============================================================

def calculate_retrieval_metrics(
    image_features,
    text_features,
    image_report_ids,
    candidate_report_ids,
    image_impressions,
    candidate_impressions
):

    if image_features.shape[1] != text_features.shape[1]:
        raise ValueError(
            "Image and text feature dimensions do not match."
        )

    similarity = image_features @ text_features.T

    rankings = torch.argsort(
        similarity,
        dim=1,
        descending=True
    )

    exact_ranks = []
    impression_ranks = []

    for query_index in range(len(image_report_ids)):

        ranked_indices = rankings[query_index].tolist()

        ranked_report_ids = [
            candidate_report_ids[index]
            for index in ranked_indices
        ]

        ranked_impressions = [
            candidate_impressions[index]
            for index in ranked_indices
        ]

        query_report_id = image_report_ids[query_index]
        query_impression = image_impressions[query_index]

        exact_positions = [
            rank + 1
            for rank, candidate_id in enumerate(ranked_report_ids)
            if candidate_id == query_report_id
        ]

        impression_positions = [
            rank + 1
            for rank, candidate_impression in enumerate(ranked_impressions)
            if candidate_impression == query_impression
        ]

        if not exact_positions:
            raise ValueError(
                f"No exact report candidate for query {query_index}."
            )

        if not impression_positions:
            raise ValueError(
                f"No matching impression candidate for query {query_index}."
            )

        exact_ranks.append(min(exact_positions))
        impression_ranks.append(min(impression_positions))

    def summarize(ranks):

        rank_tensor = torch.tensor(
            ranks,
            dtype=torch.float32
        )

        return {
            "Recall@1": round(
                (rank_tensor <= 1).float().mean().item() * 100,
                4
            ),

            "Recall@5": round(
                (rank_tensor <= 5).float().mean().item() * 100,
                4
            ),

            "Recall@10": round(
                (rank_tensor <= 10).float().mean().item() * 100,
                4
            ),

            "MRR": round(
                (1.0 / rank_tensor).mean().item(),
                6
            ),

            "Median_Rank": round(
                rank_tensor.median().item(),
                4
            ),

            "Mean_Rank": round(
                rank_tensor.mean().item(),
                4
            )
        }

    return {
        "exact_report_id": summarize(exact_ranks),

        "same_normalized_impression": summarize(
            impression_ranks
        )
    }


# ============================================================
# EVALUATE ONE CONDITION
# ============================================================

def evaluate_condition(
    condition_name,
    corruption_name,
    severity,
    raw_image_features,
    models,
    features,
    candidates,
    result_rows,
    all_results
):

    print("\nEvaluating condition:", condition_name)

    condition_results = {}

    for model_name, model_information in models.items():

        print("Model:", model_name)

        model_images = get_model_image_features(
            raw_image_features,
            model_information
        )

        metrics = calculate_retrieval_metrics(
            image_features=model_images,
            text_features=model_information["text_features"],
            image_report_ids=features["report_ids"],
            candidate_report_ids=candidates["report_ids"],
            image_impressions=features["impressions"],
            candidate_impressions=candidates["impressions"]
        )

        condition_results[model_name] = metrics

        for relevance_name, relevance_metrics in metrics.items():

            result_rows.append({
                "condition": condition_name,
                "corruption": corruption_name,
                "severity": severity,
                "model": model_name,
                "relevance": relevance_name,
                "Recall@1": relevance_metrics["Recall@1"],
                "Recall@5": relevance_metrics["Recall@5"],
                "Recall@10": relevance_metrics["Recall@10"],
                "MRR": relevance_metrics["MRR"],
                "Median_Rank": relevance_metrics["Median_Rank"],
                "Mean_Rank": relevance_metrics["Mean_Rank"]
            })

        print(
            "  Exact report-ID R@10:",
            metrics["exact_report_id"]["Recall@10"],
            "%"
        )

        print(
            "  Same-impression R@10:",
            metrics["same_normalized_impression"]["Recall@10"],
            "%"
        )

        del model_images

    all_results[condition_name] = {
        "corruption": corruption_name,
        "severity": severity,
        "models": condition_results
    }


# ============================================================
# CALCULATE ROBUSTNESS RETENTION
# ============================================================

def calculate_retention(all_results):

    clean_results = all_results["clean"]

    retention_results = {}

    for condition_name, condition_data in all_results.items():

        if condition_name == "clean":
            continue

        retention_results[condition_name] = {}

        for model_name, metrics in condition_data["models"].items():

            retention_results[condition_name][model_name] = {}

            for relevance_name in [
                "exact_report_id",
                "same_normalized_impression"
            ]:

                clean_r10 = clean_results["models"][model_name][
                    relevance_name
                ]["Recall@10"]

                corrupted_r10 = metrics[relevance_name]["Recall@10"]

                if clean_r10 > 0:

                    retention = (
                        corrupted_r10 / clean_r10
                    ) * 100

                else:
                    retention = None

                retention_results[condition_name][model_name][
                    relevance_name
                ] = {
                    "clean_R@10": clean_r10,
                    "corrupted_R@10": corrupted_r10,

                    "retention_percentage": (
                        round(retention, 4)
                        if retention is not None
                        else None
                    ),

                    "change_percentage_points": round(
                        corrupted_r10 - clean_r10,
                        4
                    )
                }

    return retention_results


# ============================================================
# SAVE CSV
# ============================================================

def save_csv(rows):

    fieldnames = [
        "condition",
        "corruption",
        "severity",
        "model",
        "relevance",
        "Recall@1",
        "Recall@5",
        "Recall@10",
        "MRR",
        "Median_Rank",
        "Mean_Rank"
    ]

    with open(
        CSV_OUTPUT,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(rows)

    print("\nCSV saved:", CSV_OUTPUT)


# ============================================================
# PRINT SUMMARY
# ============================================================

def print_summary(all_results):

    print("\n")
    print("=" * 85)
    print("CORRUPTION ROBUSTNESS SUMMARY - EXACT REPORT-ID R@10")
    print("=" * 85)

    model_names = [
        "Original BioMedCLIP",
        "Multi-positive",
        "Report-ID symmetric"
    ]

    print(
        f"{'Condition':30s}"
        f"{'Original':>16s}"
        f"{'Multi-positive':>18s}"
        f"{'Symmetric':>18s}"
    )

    print("-" * 85)

    for condition_name, condition_data in all_results.items():

        values = []

        for model_name in model_names:

            value = condition_data["models"][model_name][
                "exact_report_id"
            ]["Recall@10"]

            values.append(value)

        print(
            f"{condition_name:30s}"
            f"{values[0]:15.4f}%"
            f"{values[1]:17.4f}%"
            f"{values[2]:17.4f}%"
        )


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n" + "=" * 65)
    print("MEDICAL IMAGE CORRUPTION ROBUSTNESS")
    print("=" * 65)

    print("Device:", DEVICE)
    print("Batch size:", BATCH_SIZE)

    RESULT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------------
    # LOAD TEST FEATURES
    # --------------------------------------------------------

    features = load_test_features()

    # --------------------------------------------------------
    # ALIGN RAW TEST IMAGES
    # --------------------------------------------------------

    image_paths = load_test_metadata(features)

    # --------------------------------------------------------
    # BUILD UNIQUE REPORT CANDIDATES
    # --------------------------------------------------------

    candidates = build_report_candidates(features)

    # --------------------------------------------------------
    # LOAD RETRIEVAL MODELS
    # --------------------------------------------------------

    retrieval_models = prepare_retrieval_models(
        candidates
    )

    # --------------------------------------------------------
    # LOAD BIOMEDCLIP
    # --------------------------------------------------------

    biomedclip, preprocess_val = load_biomedclip()

    result_rows = []
    all_results = {}

    # --------------------------------------------------------
    # CLEAN REFERENCE
    # --------------------------------------------------------

    print("\nEvaluating clean test images...")

    evaluate_condition(
        condition_name="clean",
        corruption_name="none",
        severity=0,
        raw_image_features=features["images"],
        models=retrieval_models,
        features=features,
        candidates=candidates,
        result_rows=result_rows,
        all_results=all_results
    )

    # --------------------------------------------------------
    # CORRUPTION EXPERIMENTS
    # --------------------------------------------------------

    total_conditions = sum(
        len(levels)
        for levels in CORRUPTIONS.values()
    )

    condition_number = 0

    for corruption_name, severity_levels in CORRUPTIONS.items():

        for severity in severity_levels:

            condition_number += 1

            condition_name = (
                f"{corruption_name}_severity_{severity}"
            )

            print("\n")
            print("=" * 65)
            print(
                f"CONDITION {condition_number}/{total_conditions}"
            )
            print(condition_name)
            print("=" * 65)

            corrupted_features = extract_corrupted_features(
                image_paths=image_paths,
                corruption_name=corruption_name,
                severity=severity,
                model=biomedclip,
                preprocess_val=preprocess_val
            )

            evaluate_condition(
                condition_name=condition_name,
                corruption_name=corruption_name,
                severity=severity,
                raw_image_features=corrupted_features,
                models=retrieval_models,
                features=features,
                candidates=candidates,
                result_rows=result_rows,
                all_results=all_results
            )

            del corrupted_features

            # Save progress after every completed condition.
            save_csv(result_rows)

            with open(
                JSON_OUTPUT,
                "w",
                encoding="utf-8"
            ) as file:

                json.dump(
                    {
                        "evaluation_split": "test",
                        "completed_conditions": all_results,
                        "completed_condition_count": len(all_results)
                    },
                    file,
                    indent=4
                )

    # --------------------------------------------------------
    # ROBUSTNESS RETENTION
    # --------------------------------------------------------

    retention_results = calculate_retention(
        all_results
    )

    # --------------------------------------------------------
    # PRINT SUMMARY
    # --------------------------------------------------------

    print_summary(all_results)

    # --------------------------------------------------------
    # SAVE FINAL CSV
    # --------------------------------------------------------

    save_csv(result_rows)

    # --------------------------------------------------------
    # SAVE FINAL JSON
    # --------------------------------------------------------

    final_results = {
        "experiment": (
            "Medical image corruption robustness "
            "for image-to-report retrieval"
        ),

        "evaluation_split": "test",

        "device": str(DEVICE),

        "seed": SEED,

        "test_information": {
            "test_images": len(features["images"]),

            "unique_report_candidates": len(
                candidates["report_ids"]
            ),

            "unique_normalized_impressions": len(
                set(features["impressions"])
            )
        },

        "corruption_configurations": CORRUPTIONS,

        "checkpoint_information": {
            "multi_positive": {
                "path": str(MULTIPOSITIVE_CHECKPOINT),
                "epoch": retrieval_models[
                    "Multi-positive"
                ]["epoch"]
            },

            "report_id_symmetric": {
                "path": str(SYMMETRIC_CHECKPOINT),
                "epoch": retrieval_models[
                    "Report-ID symmetric"
                ]["epoch"]
            }
        },

        "evaluation_method": {
            "retrieval_direction": "image_to_report",

            "candidate_strategy": (
                "First text embedding per unique test report ID"
            ),

            "baseline": (
                "Original BioMedCLIP image and text embeddings"
            ),

            "trained_models": (
                "Corrupted image embeddings are passed through "
                "their corresponding trained image projection heads. "
                "Clean report candidate embeddings are passed through "
                "their corresponding text projection heads."
            ),

            "clean_reference": (
                "Saved clean test image features"
            ),

            "corruption_generation": (
                "Corruptions are applied to raw test images before "
                "BioMedCLIP preprocessing and image encoding."
            ),

            "relevance_definitions": {
                "exact_report_id": (
                    "A retrieved report is relevant when its report ID "
                    "matches the query image report ID."
                ),

                "same_normalized_impression": (
                    "A retrieved report is relevant when its normalized "
                    "impression text matches the query impression."
                )
            }
        },

        "condition_results": all_results,

        "robustness_retention": retention_results,

        "csv_output": str(CSV_OUTPUT)
    }

    with open(
        JSON_OUTPUT,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            final_results,
            file,
            indent=4
        )

    # --------------------------------------------------------
    # FINISH
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("CORRUPTION ROBUSTNESS COMPLETED")
    print("=" * 65)

    print("\nCSV:", CSV_OUTPUT)
    print("JSON:", JSON_OUTPUT)

    print("\nTotal conditions:", len(all_results))
    print("Total CSV rows:", len(result_rows))

    print("\nAll source images and model checkpoints remain unchanged.")


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()
