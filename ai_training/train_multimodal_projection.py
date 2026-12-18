
import json
import random
import re
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

FEATURE_DIR = BASE_DIR / "ai_training" / "features"
CHECKPOINT_DIR = BASE_DIR / "ai_training" / "checkpoints"
RESULT_DIR = BASE_DIR / "ai_training" / "results"

TRAIN_FILE = FEATURE_DIR / "train_biomedclip_features.pt"
VALIDATION_FILE = FEATURE_DIR / "validation_biomedclip_features.pt"

BEST_MODEL_FILE = (
    CHECKPOINT_DIR / "best_stable_multimodal_projection.pth"
)

LAST_MODEL_FILE = (
    CHECKPOINT_DIR / "last_stable_multimodal_projection.pth"
)

RESULT_FILE = (
    RESULT_DIR / "stable_multimodal_projection_validation.json"
)

DEVICE = "cpu"

EPOCHS = 60
PATIENCE = 12

LEARNING_RATE = 0.00001
WEIGHT_DECAY = 0.00001

TEMPERATURE = 0.07
ALIGNMENT_WEIGHT = 2.0

INPUT_DIM = 512
HIDDEN_DIM = 256

RESIDUAL_SCALE = 0.1

SEED = 42

torch.set_num_threads(4)


# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_seed():

    random.seed(SEED)
    torch.manual_seed(SEED)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)


# ============================================================
# TEXT NORMALIZATION
# ============================================================

def normalize_impression(text):

    if text is None:
        return ""

    text = str(text).lower().strip()
    text = re.sub(r"\s+", " ", text)

    return text


# ============================================================
# LOAD FEATURES
# ============================================================

def load_features(file_path, split_name):

    print(f"\nLoading {split_name} features...")

    if not file_path.exists():

        raise FileNotFoundError(
            f"Feature file not found:\n{file_path}"
        )

    data = torch.load(
        file_path,
        map_location=DEVICE,
        weights_only=False
    )

    image_features = data["image_features"].float()
    text_features = data["text_features"].float()

    report_ids = [
        str(value) for value in data["report_ids"]
    ]

    impressions = [
        normalize_impression(value)
        for value in data["impressions"]
    ]

    total = len(report_ids)

    if not (
        len(image_features)
        == len(text_features)
        == len(impressions)
        == total
    ):

        raise ValueError(
            f"{split_name} feature and metadata lengths do not match."
        )

    if total == 0:
        raise ValueError(f"No {split_name} features found.")

    if any(not value for value in impressions):

        raise ValueError(
            f"Empty impressions found in {split_name}."
        )

    if not torch.isfinite(image_features).all():
        raise ValueError("Invalid image features found.")

    if not torch.isfinite(text_features).all():
        raise ValueError("Invalid text features found.")

    if image_features.shape[1] != INPUT_DIM:
        raise ValueError("Unexpected image embedding dimension.")

    if text_features.shape[1] != INPUT_DIM:
        raise ValueError("Unexpected text embedding dimension.")

    image_features = F.normalize(
        image_features,
        p=2,
        dim=1
    )

    text_features = F.normalize(
        text_features,
        p=2,
        dim=1
    )

    print("Total pairs:", total)
    print("Unique reports:", len(set(report_ids)))
    print("Unique impressions:", len(set(impressions)))

    return (
        image_features,
        text_features,
        report_ids,
        impressions
    )


# ============================================================
# UNIQUE IMPRESSION CANDIDATES
# ============================================================

def create_unique_impression_candidates(
    text_features,
    impressions
):

    impression_mapping = {}

    for index, impression in enumerate(impressions):

        if impression not in impression_mapping:
            impression_mapping[impression] = index

    unique_impressions = list(impression_mapping.keys())

    selected_indices = [
        impression_mapping[impression]
        for impression in unique_impressions
    ]

    unique_text_features = text_features[selected_indices]

    print("\nUnique training impression candidates:")
    print(len(unique_impressions))

    return unique_text_features, unique_impressions


# ============================================================
# TRAINING POSITIVE MATRIX
# ============================================================

def build_training_positive_matrix(
    image_impressions,
    unique_impressions
):

    impression_to_index = {
        impression: index
        for index, impression in enumerate(unique_impressions)
    }

    positive_matrix = torch.zeros(
        len(image_impressions),
        len(unique_impressions),
        dtype=torch.bool
    )

    for image_index, impression in enumerate(image_impressions):

        candidate_index = impression_to_index.get(impression)

        if candidate_index is None:

            raise ValueError(
                "Training impression has no positive candidate."
            )

        positive_matrix[image_index, candidate_index] = True

    if not positive_matrix.any(dim=1).all():
        raise ValueError("An image has no positive text candidate.")

    if not positive_matrix.any(dim=0).all():
        raise ValueError("A text candidate has no positive image.")

    print("\nTraining positive matrix:")
    print(tuple(positive_matrix.shape))

    return positive_matrix


# ============================================================
# RESIDUAL PROJECTION HEAD
# ============================================================

class ProjectionHead(nn.Module):

    def __init__(self):

        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(INPUT_DIM, HIDDEN_DIM),

            nn.GELU(),

            nn.Linear(HIDDEN_DIM, INPUT_DIM)
        )

        # Start with an identity-like projection.
        # The adapter initially contributes zero.

        final_layer = self.network[-1]

        nn.init.zeros_(final_layer.weight)
        nn.init.zeros_(final_layer.bias)

    def forward(self, features):

        residual = self.network(features)

        projected = (
            features + RESIDUAL_SCALE * residual
        )

        projected = F.normalize(
            projected,
            p=2,
            dim=1
        )

        return projected


# ============================================================
# MULTIMODAL PROJECTION MODEL
# ============================================================

class MultimodalProjectionModel(nn.Module):

    def __init__(self):

        super().__init__()

        self.image_projection = ProjectionHead()
        self.text_projection = ProjectionHead()

    def forward(self, image_features, text_features):

        image_embeddings = self.image_projection(
            image_features
        )

        text_embeddings = self.text_projection(
            text_features
        )

        return image_embeddings, text_embeddings


# ============================================================
# MULTI-POSITIVE CONTRASTIVE LOSS
# ============================================================

def multi_positive_contrastive_loss(
    similarity_matrix,
    positive_matrix
):

    positive_matrix = positive_matrix.to(
        similarity_matrix.device
    )

    if not positive_matrix.any(dim=1).all():
        raise ValueError("An image query has no positive candidate.")

    if not positive_matrix.any(dim=0).all():
        raise ValueError("A text query has no positive candidate.")

    # Image-to-text.

    image_log_denominator = torch.logsumexp(
        similarity_matrix,
        dim=1
    )

    image_positive_logits = similarity_matrix.masked_fill(
        ~positive_matrix,
        float("-inf")
    )

    image_log_numerator = torch.logsumexp(
        image_positive_logits,
        dim=1
    )

    image_loss = (
        image_log_denominator - image_log_numerator
    ).mean()

    # Text-to-image.

    text_log_denominator = torch.logsumexp(
        similarity_matrix,
        dim=0
    )

    text_positive_logits = similarity_matrix.masked_fill(
        ~positive_matrix,
        float("-inf")
    )

    text_log_numerator = torch.logsumexp(
        text_positive_logits,
        dim=0
    )

    text_loss = (
        text_log_denominator - text_log_numerator
    ).mean()

    total_loss = (
        image_loss + text_loss
    ) / 2.0

    return total_loss, image_loss, text_loss


# ============================================================
# UNIQUE REPORT CANDIDATES
# ============================================================

def create_unique_report_candidates(
    text_features,
    report_ids,
    impressions
):

    report_mapping = {}

    for index, report_id in enumerate(report_ids):

        if report_id not in report_mapping:

            report_mapping[report_id] = {
                "index": index,
                "impression": impressions[index]
            }

    unique_report_ids = list(report_mapping.keys())

    selected_indices = [
        report_mapping[report_id]["index"]
        for report_id in unique_report_ids
    ]

    unique_text_features = text_features[selected_indices]

    unique_impressions = [
        report_mapping[report_id]["impression"]
        for report_id in unique_report_ids
    ]

    return (
        unique_text_features,
        unique_report_ids,
        unique_impressions
    )


# ============================================================
# RETRIEVAL POSITIVE MATRIX
# ============================================================

def build_retrieval_positive_matrix(
    query_report_ids,
    query_impressions,
    candidate_report_ids,
    candidate_impressions,
    impression_equivalent=False
):

    positive_matrix = torch.zeros(
        len(query_report_ids),
        len(candidate_report_ids),
        dtype=torch.bool
    )

    for query_index in range(len(query_report_ids)):

        for candidate_index in range(len(candidate_report_ids)):

            same_report = (
                query_report_ids[query_index]
                == candidate_report_ids[candidate_index]
            )

            same_impression = (
                query_impressions[query_index]
                == candidate_impressions[candidate_index]
            )

            is_positive = same_report

            if impression_equivalent and same_impression:
                is_positive = True

            positive_matrix[
                query_index,
                candidate_index
            ] = is_positive

    if not positive_matrix.any(dim=1).all():

        raise ValueError(
            "A retrieval query has no positive candidate."
        )

    return positive_matrix


# ============================================================
# RETRIEVAL METRICS
# ============================================================

def calculate_metrics(
    similarity_matrix,
    positive_matrix
):

    rankings = torch.argsort(
        similarity_matrix,
        dim=1,
        descending=True,
        stable=True
    )

    ranks = []

    for query_index in range(len(rankings)):

        ordered_positives = positive_matrix[
            query_index
        ][rankings[query_index]]

        positive_positions = torch.where(
            ordered_positives
        )[0]

        if len(positive_positions) == 0:

            raise ValueError(
                "No positive retrieval match found."
            )

        best_rank = int(
            positive_positions[0].item()
        ) + 1

        ranks.append(best_rank)

    total_queries = len(ranks)

    metrics = {}

    for k in [1, 5, 10]:

        recall = sum(
            rank <= k for rank in ranks
        ) / total_queries

        metrics[f"Recall@{k}"] = round(
            recall * 100,
            4
        )

    metrics["MRR"] = round(
        sum(1.0 / rank for rank in ranks)
        / total_queries,
        6
    )

    metrics["Median_Rank"] = float(
        torch.tensor(
            ranks,
            dtype=torch.float32
        ).median().item()
    )

    metrics["Mean_Rank"] = round(
        sum(ranks) / total_queries,
        4
    )

    metrics["Total_Queries"] = total_queries

    metrics["Total_Candidates"] = int(
        similarity_matrix.shape[1]
    )

    return metrics


# ============================================================
# EVALUATE BOTH RETRIEVAL DIRECTIONS
# ============================================================

def evaluate_embeddings(
    image_embeddings,
    text_embeddings,
    report_ids,
    impressions
):

    (
        unique_report_text,
        unique_report_ids,
        unique_report_impressions
    ) = create_unique_report_candidates(
        text_embeddings,
        report_ids,
        impressions
    )

    # Image-to-report.

    image_to_report_similarity = (
        image_embeddings @ unique_report_text.T
    )

    image_strict_positive = build_retrieval_positive_matrix(
        report_ids,
        impressions,
        unique_report_ids,
        unique_report_impressions,
        impression_equivalent=False
    )

    image_equivalent_positive = build_retrieval_positive_matrix(
        report_ids,
        impressions,
        unique_report_ids,
        unique_report_impressions,
        impression_equivalent=True
    )

    # Report-to-image.

    report_to_image_similarity = (
        unique_report_text @ image_embeddings.T
    )

    report_strict_positive = build_retrieval_positive_matrix(
        unique_report_ids,
        unique_report_impressions,
        report_ids,
        impressions,
        impression_equivalent=False
    )

    report_equivalent_positive = build_retrieval_positive_matrix(
        unique_report_ids,
        unique_report_impressions,
        report_ids,
        impressions,
        impression_equivalent=True
    )

    return {

        "image_to_report": {

            "strict_report_matching": calculate_metrics(
                image_to_report_similarity,
                image_strict_positive
            ),

            "impression_equivalent_matching": calculate_metrics(
                image_to_report_similarity,
                image_equivalent_positive
            )
        },

        "report_to_image": {

            "strict_report_matching": calculate_metrics(
                report_to_image_similarity,
                report_strict_positive
            ),

            "impression_equivalent_matching": calculate_metrics(
                report_to_image_similarity,
                report_equivalent_positive
            )
        }
    }


# ============================================================
# EVALUATE MODEL
# ============================================================

def evaluate_model(model, validation_data):

    (
        image_features,
        text_features,
        report_ids,
        impressions
    ) = validation_data

    model.eval()

    with torch.inference_mode():

        image_embeddings = model.image_projection(
            image_features
        )

        text_embeddings = model.text_projection(
            text_features
        )

        results = evaluate_embeddings(
            image_embeddings,
            text_embeddings,
            report_ids,
            impressions
        )

    return results


# ============================================================
# BASELINE METRIC EXTRACTION
# ============================================================

def get_four_recall_values(results):

    return [

        results["image_to_report"][
            "strict_report_matching"
        ]["Recall@10"],

        results["report_to_image"][
            "strict_report_matching"
        ]["Recall@10"],

        results["image_to_report"][
            "impression_equivalent_matching"
        ]["Recall@10"],

        results["report_to_image"][
            "impression_equivalent_matching"
        ]["Recall@10"]
    ]


def improves_without_regression(candidate, baseline):

    candidate_values = get_four_recall_values(candidate)
    baseline_values = get_four_recall_values(baseline)

    no_regression = all(
        new_value >= old_value
        for new_value, old_value in zip(
            candidate_values,
            baseline_values
        )
    )

    actual_improvement = any(
        new_value > old_value
        for new_value, old_value in zip(
            candidate_values,
            baseline_values
        )
    )

    return no_regression and actual_improvement


# ============================================================
# SAVE CHECKPOINT
# ============================================================

def save_checkpoint(
    model,
    optimizer,
    epoch,
    validation_results,
    file_path
):

    checkpoint = {

        "epoch": epoch,

        "model_state_dict": model.state_dict(),

        "optimizer_state_dict": optimizer.state_dict(),

        "validation_results": validation_results,

        "input_dim": INPUT_DIM,

        "hidden_dim": HIDDEN_DIM,

        "residual_scale": RESIDUAL_SCALE,

        "temperature": TEMPERATURE,

        "alignment_weight": ALIGNMENT_WEIGHT,

        "model_name": (
            "BioMedCLIP with identity-initialized residual "
            "multimodal projection heads"
        )
    }

    torch.save(checkpoint, file_path)


# ============================================================
# PRINT RESULTS
# ============================================================

def print_results(title, results):

    print("\n" + "=" * 55)
    print(title)
    print("=" * 55)

    for direction in [
        "image_to_report",
        "report_to_image"
    ]:

        print("\n" + direction.upper())

        for matching_type in [
            "strict_report_matching",
            "impression_equivalent_matching"
        ]:

            print("\n", matching_type)

            metrics = results[direction][matching_type]

            for key, value in metrics.items():

                print(f"{key}: {value}")


# ============================================================
# MAIN TRAINING
# ============================================================

def main():

    set_seed()

    CHECKPOINT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    RESULT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\n============================================")
    print(" STABLE MULTIMODAL PROJECTION TRAINING")
    print("============================================")

    print("Device:", DEVICE)
    print("Epochs:", EPOCHS)
    print("Learning rate:", LEARNING_RATE)
    print("Temperature:", TEMPERATURE)
    print("Alignment weight:", ALIGNMENT_WEIGHT)

    # --------------------------------------------------------
    # Load training features.
    # --------------------------------------------------------

    (
        train_images,
        train_texts,
        train_report_ids,
        train_impressions
    ) = load_features(
        TRAIN_FILE,
        "training"
    )

    # --------------------------------------------------------
    # Load validation features.
    # --------------------------------------------------------

    validation_data = load_features(
        VALIDATION_FILE,
        "validation"
    )

    # --------------------------------------------------------
    # Unique impression candidates.
    # --------------------------------------------------------

    (
        unique_train_texts,
        unique_train_impressions
    ) = create_unique_impression_candidates(
        train_texts,
        train_impressions
    )

    train_positive_matrix = build_training_positive_matrix(
        train_impressions,
        unique_train_impressions
    ).to(DEVICE)

    # --------------------------------------------------------
    # Initialize model.
    # --------------------------------------------------------

    model = MultimodalProjectionModel().to(DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    print("\nTrainable parameters:")

    print(
        sum(
            parameter.numel()
            for parameter in model.parameters()
            if parameter.requires_grad
        )
    )

    # --------------------------------------------------------
    # Evaluate original BioMedCLIP baseline.
    # --------------------------------------------------------

    print("\nEvaluating original BioMedCLIP baseline...")

    baseline_results = evaluate_embeddings(
        validation_data[0],
        validation_data[1],
        validation_data[2],
        validation_data[3]
    )

    print_results(
        "ORIGINAL BIOMEDCLIP BASELINE",
        baseline_results
    )

    # --------------------------------------------------------
    # Initial residual model is identity-like.
    # Save it as the starting best checkpoint.
    # --------------------------------------------------------

    best_results = evaluate_model(
        model,
        validation_data
    )

    best_epoch = 0
    patience_counter = 0

    save_checkpoint(
        model,
        optimizer,
        0,
        best_results,
        BEST_MODEL_FILE
    )

    history = []

    print("\n============================================")
    print(" STARTING TRAINING")
    print("============================================")

    for epoch in range(1, EPOCHS + 1):

        model.train()

        optimizer.zero_grad()

        image_embeddings = model.image_projection(
            train_images
        )

        text_embeddings = model.text_projection(
            unique_train_texts
        )

        similarity_matrix = (
            image_embeddings @ text_embeddings.T
        ) / TEMPERATURE

        contrastive_loss, image_loss, text_loss = (
            multi_positive_contrastive_loss(
                similarity_matrix,
                train_positive_matrix
            )
        )

        # Preserve the original BioMedCLIP embedding directions.

        image_alignment_loss = (
            1.0 - F.cosine_similarity(
                image_embeddings,
                train_images,
                dim=1
            )
        ).mean()

        text_alignment_loss = (
            1.0 - F.cosine_similarity(
                text_embeddings,
                unique_train_texts,
                dim=1
            )
        ).mean()

        alignment_loss = (
            image_alignment_loss + text_alignment_loss
        ) / 2.0

        total_loss = (
            contrastive_loss
            + ALIGNMENT_WEIGHT * alignment_loss
        )

        if not torch.isfinite(total_loss):

            raise ValueError(
                "Training loss became invalid."
            )

        total_loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=0.5
        )

        optimizer.step()

        # ----------------------------------------------------
        # Validation.
        # ----------------------------------------------------

        validation_results = evaluate_model(
            model,
            validation_data
        )

        epoch_record = {

            "epoch": epoch,

            "total_loss": float(total_loss.item()),

            "contrastive_loss": float(
                contrastive_loss.item()
            ),

            "image_loss": float(image_loss.item()),

            "text_loss": float(text_loss.item()),

            "alignment_loss": float(alignment_loss.item()),

            "validation_results": validation_results
        }

        history.append(epoch_record)

        print("\n--------------------------------------------")
        print(f"Epoch [{epoch}/{EPOCHS}]")

        print(
            "Total loss:",
            round(total_loss.item(), 6)
        )

        print(
            "Contrastive loss:",
            round(contrastive_loss.item(), 6)
        )

        print(
            "Alignment loss:",
            round(alignment_loss.item(), 6)
        )

        print(
            "Image-to-report impression Recall@10:",
            validation_results["image_to_report"][
                "impression_equivalent_matching"
            ]["Recall@10"]
        )

        print(
            "Report-to-image impression Recall@10:",
            validation_results["report_to_image"][
                "impression_equivalent_matching"
            ]["Recall@10"]
        )

        # ----------------------------------------------------
        # Accept a checkpoint only when all four Recall@10
        # metrics are at least as good as the original baseline,
        # and at least one metric improves.
        # ----------------------------------------------------

        if improves_without_regression(
            validation_results,
            baseline_results
        ):

            current_values = get_four_recall_values(
                validation_results
            )

            best_values = get_four_recall_values(
                best_results
            )

            if all(
                new_value >= old_value
                for new_value, old_value in zip(
                    current_values,
                    best_values
                )
            ) and any(
                new_value > old_value
                for new_value, old_value in zip(
                    current_values,
                    best_values
                )
            ):

                best_results = validation_results
                best_epoch = epoch
                patience_counter = 0

                save_checkpoint(
                    model,
                    optimizer,
                    epoch,
                    validation_results,
                    BEST_MODEL_FILE
                )

                print("Improved checkpoint saved.")

            else:

                patience_counter += 1

                print(
                    "No improvement over best checkpoint:",
                    patience_counter,
                    "/",
                    PATIENCE
                )

        else:

            patience_counter += 1

            print(
                "Candidate did not improve all baseline metrics:",
                patience_counter,
                "/",
                PATIENCE
            )

        # ----------------------------------------------------
        # Save latest checkpoint separately.
        # ----------------------------------------------------

        save_checkpoint(
            model,
            optimizer,
            epoch,
            validation_results,
            LAST_MODEL_FILE
        )

        if patience_counter >= PATIENCE:

            print("\nEarly stopping activated.")
            break

    # ========================================================
    # FINAL BEST CHECKPOINT EVALUATION
    # ========================================================

    print("\nLoading best stable checkpoint...")

    best_checkpoint = torch.load(
        BEST_MODEL_FILE,
        map_location=DEVICE,
        weights_only=False
    )

    model.load_state_dict(
        best_checkpoint["model_state_dict"]
    )

    final_results = evaluate_model(
        model,
        validation_data
    )

    print_results(
        "FINAL BEST STABLE PROJECTION RESULTS",
        final_results
    )

    # ========================================================
    # SAVE RESULTS
    # ========================================================

    final_output = {

        "model": (
            "BioMedCLIP with identity-initialized residual "
            "multimodal projection heads"
        ),

        "device": DEVICE,

        "evaluation_split": "validation",

        "training_method": (
            "Symmetric multi-positive contrastive learning "
            "with embedding-alignment regularization"
        ),

        "training_matching": (
            "One representative text embedding per unique "
            "normalized impression"
        ),

        "evaluation_matching": {

            "strict_report_matching": (
                "Only images and reports with the same report ID "
                "are positive matches"
            ),

            "impression_equivalent_matching": (
                "Same report ID or identical normalized impression "
                "are positive matches"
            )
        },

        "baseline_results": baseline_results,

        "final_results": final_results,

        "best_epoch": best_epoch,

        "best_checkpoint": str(BEST_MODEL_FILE),

        "last_checkpoint": str(LAST_MODEL_FILE),

        "training_history": history
    }

    with open(
        RESULT_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            final_output,
            file,
            indent=4
        )

    print("\n============================================")
    print(" TRAINING COMPLETED")
    print("============================================")

    print("\nBest epoch:", best_epoch)

    if best_epoch == 0:

        print(
            "No trained checkpoint improved all baseline "
            "Recall@10 metrics."
        )

        print(
            "The selected checkpoint therefore retains "
            "the identity-like starting projection."
        )

    print("\nBest checkpoint:")
    print(BEST_MODEL_FILE)

    print("\nLatest checkpoint:")
    print(LAST_MODEL_FILE)

    print("\nResults:")
    print(RESULT_FILE)


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()
