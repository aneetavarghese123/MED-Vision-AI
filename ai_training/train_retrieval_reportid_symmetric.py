
import json
import re
import time
from pathlib import Path
from collections import defaultdict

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

BEST_CHECKPOINT = (
    CHECKPOINT_DIR / "best_retrieval_reportid_symmetric.pth"
)

LAST_CHECKPOINT = (
    CHECKPOINT_DIR / "last_retrieval_reportid_symmetric.pth"
)

RESULT_FILE = (
    RESULT_DIR / "retrieval_reportid_symmetric_validation.json"
)

EPOCHS = 50
BATCH_SIZE = 64
LEARNING_RATE = 0.0001
WEIGHT_DECAY = 0.0001
TEMPERATURE = 0.07
PATIENCE = 10

DEVICE = torch.device("cpu")

torch.manual_seed(42)
torch.set_num_threads(4)


# ============================================================
# MODEL
# Compatible with the previous projection-head architecture
# ============================================================

class ProjectionHead(nn.Module):

    def __init__(self):

        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(512, 256),
            nn.GELU(),
            nn.Linear(256, 512)
        )

        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

        self.residual_scale = nn.Parameter(
            torch.tensor(0.1)
        )

    def forward(self, x):

        output = (
            x + self.residual_scale * self.network(x)
        )

        return F.normalize(output, dim=1)


class RetrievalModel(nn.Module):

    def __init__(self):

        super().__init__()

        self.image_projection = ProjectionHead()
        self.text_projection = ProjectionHead()

    def forward(self, images, texts):

        image_embeddings = self.image_projection(images)
        text_embeddings = self.text_projection(texts)

        return image_embeddings, text_embeddings


# ============================================================
# TEXT NORMALIZATION
# Used only for secondary evaluation
# ============================================================

def normalize_impression(text):

    if text is None:
        return ""

    text = str(text).lower().strip()

    text = re.sub(
        r"[^a-z0-9\s]",
        " ",
        text
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text.strip()


# ============================================================
# FEATURE LOADING
# ============================================================

def load_features(file_path):

    if not file_path.exists():
        raise FileNotFoundError(
            f"Missing feature file: {file_path}"
        )

    data = torch.load(
        file_path,
        map_location="cpu",
        weights_only=False
    )

    required = [
        "image_features",
        "text_features",
        "report_ids",
        "impressions"
    ]

    for key in required:

        if key not in data:
            raise KeyError(
                f"{key} missing from {file_path.name}"
            )

    images = torch.as_tensor(
        data["image_features"],
        dtype=torch.float32
    )

    texts = torch.as_tensor(
        data["text_features"],
        dtype=torch.float32
    )

    report_ids = [
        str(x) for x in data["report_ids"]
    ]

    impressions = [
        str(x) for x in data["impressions"]
    ]

    if not (
        len(images)
        == len(texts)
        == len(report_ids)
        == len(impressions)
    ):
        raise ValueError(
            f"Feature length mismatch in {file_path.name}"
        )

    if images.ndim != 2 or texts.ndim != 2:
        raise ValueError(
            "Image and text features must be 2-dimensional."
        )

    if images.shape[1] != 512 or texts.shape[1] != 512:
        raise ValueError(
            "Expected 512-dimensional BioMedCLIP features."
        )

    if not torch.isfinite(images).all():
        raise ValueError(
            f"Non-finite image features in {file_path.name}"
        )

    if not torch.isfinite(texts).all():
        raise ValueError(
            f"Non-finite text features in {file_path.name}"
        )

    images = F.normalize(images, dim=1)
    texts = F.normalize(texts, dim=1)

    normalized_impressions = []

    for i, impression in enumerate(impressions):

        normalized = normalize_impression(impression)

        if not normalized:
            normalized = f"__missing_impression_{i}__"

        normalized_impressions.append(normalized)

    return {
        "image_features": images,
        "text_features": texts,
        "report_ids": report_ids,
        "impressions": impressions,
        "normalized_impressions": normalized_impressions
    }


# ============================================================
# BUILD UNIQUE REPORT CANDIDATES
# ============================================================

def build_report_candidates(data):

    report_to_index = {}

    candidate_texts = []
    candidate_report_ids = []
    candidate_impressions = []

    for i, report_id in enumerate(data["report_ids"]):

        if report_id not in report_to_index:

            report_to_index[report_id] = len(
                candidate_texts
            )

            candidate_texts.append(
                data["text_features"][i]
            )

            candidate_report_ids.append(report_id)

            candidate_impressions.append(
                data["normalized_impressions"][i]
            )

    image_report_indices = torch.tensor(
        [
            report_to_index[report_id]
            for report_id in data["report_ids"]
        ],
        dtype=torch.long
    )

    candidate_texts = torch.stack(candidate_texts)

    return (
        candidate_texts,
        candidate_report_ids,
        candidate_impressions,
        image_report_indices
    )


# ============================================================
# REPORT ID MULTI-POSITIVE CONTRASTIVE LOSS
# ============================================================

def multi_positive_loss(logits, positive_mask):

    positive_mask = positive_mask.bool()

    valid_rows = positive_mask.any(dim=1)

    if not valid_rows.any():

        raise ValueError(
            "No positive pairs found in the current batch."
        )

    logits = logits[valid_rows]
    positive_mask = positive_mask[valid_rows]

    all_scores = torch.logsumexp(
        logits,
        dim=1
    )

    positive_scores = logits.masked_fill(
        ~positive_mask,
        float("-inf")
    )

    positive_scores = torch.logsumexp(
        positive_scores,
        dim=1
    )

    return (
        all_scores - positive_scores
    ).mean()


# ============================================================
# SYMMETRIC TRAINING LOSS
# ============================================================

def calculate_training_loss(
    image_embeddings,
    text_embeddings,
    batch_report_indices
):

    number_of_reports = text_embeddings.shape[0]

    # Each unique report has one candidate text embedding.

    report_indices = torch.arange(
        number_of_reports,
        dtype=torch.long
    )

    # --------------------------------------------------------
    # IMAGE -> REPORT
    # --------------------------------------------------------

    image_to_report_logits = (
        image_embeddings @ text_embeddings.T
    ) / TEMPERATURE

    image_to_report_mask = (
        batch_report_indices.unsqueeze(1)
        == report_indices.unsqueeze(0)
    )

    loss_image_to_report = multi_positive_loss(
        image_to_report_logits,
        image_to_report_mask
    )

    # --------------------------------------------------------
    # REPORT -> IMAGE
    # --------------------------------------------------------

    report_to_image_logits = (
        text_embeddings @ image_embeddings.T
    ) / TEMPERATURE

    report_to_image_mask = (
        report_indices.unsqueeze(1)
        == batch_report_indices.unsqueeze(0)
    )

    loss_report_to_image = multi_positive_loss(
        report_to_image_logits,
        report_to_image_mask
    )

    # Equal weight for both directions.

    total_loss = (
        loss_image_to_report
        + loss_report_to_image
    ) / 2

    return (
        total_loss,
        loss_image_to_report.detach().item(),
        loss_report_to_image.detach().item()
    )


# ============================================================
# RETRIEVAL METRICS
# ============================================================

def calculate_metrics(
    similarities,
    query_report_ids,
    query_impressions,
    candidate_report_ids,
    candidate_impressions
):

    ranks_exact = []
    ranks_impression = []

    for i in range(similarities.shape[0]):

        ranking = torch.argsort(
            similarities[i],
            descending=True
        ).tolist()

        exact_rank = None
        impression_rank = None

        for rank, candidate_index in enumerate(
            ranking,
            start=1
        ):

            if (
                exact_rank is None
                and candidate_report_ids[candidate_index]
                == query_report_ids[i]
            ):
                exact_rank = rank

            if (
                impression_rank is None
                and candidate_impressions[candidate_index]
                == query_impressions[i]
            ):
                impression_rank = rank

            if (
                exact_rank is not None
                and impression_rank is not None
            ):
                break

        if exact_rank is None:
            raise ValueError(
                f"Missing exact positive for query {i}"
            )

        if impression_rank is None:
            raise ValueError(
                f"Missing impression positive for query {i}"
            )

        ranks_exact.append(exact_rank)
        ranks_impression.append(impression_rank)

    def summarize(ranks):

        total = len(ranks)

        rank_tensor = torch.tensor(
            ranks,
            dtype=torch.float32
        )

        return {
            "Recall@1": round(
                sum(r <= 1 for r in ranks) / total * 100,
                4
            ),

            "Recall@5": round(
                sum(r <= 5 for r in ranks) / total * 100,
                4
            ),

            "Recall@10": round(
                sum(r <= 10 for r in ranks) / total * 100,
                4
            ),

            "MRR": round(
                sum(1.0 / r for r in ranks) / total,
                6
            ),

            "Median_Rank": round(
                float(rank_tensor.median()),
                4
            ),

            "Mean_Rank": round(
                float(rank_tensor.mean()),
                4
            ),

            "Total_Queries": total
        }

    return {
        "exact_report_id": summarize(ranks_exact),

        "same_normalized_impression": summarize(
            ranks_impression
        )
    }


# ============================================================
# VALIDATION IN BOTH DIRECTIONS
# ============================================================

@torch.no_grad()
def evaluate_model(model, validation_data):

    model.eval()

    (
        candidate_texts,
        candidate_report_ids,
        candidate_impressions,
        _
    ) = build_report_candidates(validation_data)

    image_embeddings = model.image_projection(
        validation_data["image_features"]
    )

    report_embeddings = model.text_projection(
        candidate_texts
    )

    # --------------------------------------------------------
    # IMAGE -> REPORT
    # --------------------------------------------------------

    image_to_report_scores = (
        image_embeddings @ report_embeddings.T
    )

    image_to_report_metrics = calculate_metrics(
        image_to_report_scores,
        validation_data["report_ids"],
        validation_data["normalized_impressions"],
        candidate_report_ids,
        candidate_impressions
    )

    # --------------------------------------------------------
    # REPORT -> IMAGE
    # --------------------------------------------------------

    report_to_image_scores = (
        report_embeddings @ image_embeddings.T
    )

    report_to_image_metrics = calculate_metrics(
        report_to_image_scores,
        candidate_report_ids,
        candidate_impressions,
        validation_data["report_ids"],
        validation_data["normalized_impressions"]
    )

    return {
        "image_to_report": image_to_report_metrics,
        "report_to_image": report_to_image_metrics
    }


# ============================================================
# CHECKPOINT SELECTION
# ============================================================

def calculate_selection_score(metrics):

    image_r10 = metrics[
        "image_to_report"
    ]["exact_report_id"]["Recall@10"]

    report_r10 = metrics[
        "report_to_image"
    ]["exact_report_id"]["Recall@10"]

    return (image_r10 + report_r10) / 2


# ============================================================
# CHECKPOINT CREATION
# ============================================================

def create_checkpoint(
    epoch,
    model,
    optimizer,
    validation_metrics,
    selection_score
):

    return {
        "epoch": epoch,

        "model_state_dict": model.state_dict(),

        "optimizer_state_dict": optimizer.state_dict(),

        "validation_metrics": validation_metrics,

        "selection_score": selection_score,

        "config": {
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "temperature": TEMPERATURE,
            "weight_decay": WEIGHT_DECAY,
            "positive_matching": "exact_report_id",
            "loss": "symmetric_multi_positive_contrastive"
        }
    }


# ============================================================
# PRINT METRICS
# ============================================================

def print_metrics(title, metrics):

    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)

    for direction, direction_metrics in metrics.items():

        print("\n", direction.upper())

        for metric_name, values in direction_metrics.items():

            print("\n", metric_name)

            print(
                "Recall@1:",
                values["Recall@1"],
                "%"
            )

            print(
                "Recall@5:",
                values["Recall@5"],
                "%"
            )

            print(
                "Recall@10:",
                values["Recall@10"],
                "%"
            )

            print(
                "MRR:",
                values["MRR"]
            )

            print(
                "Median rank:",
                values["Median_Rank"]
            )

            print(
                "Mean rank:",
                values["Mean_Rank"]
            )


# ============================================================
# MAIN TRAINING
# ============================================================

def main():

    CHECKPOINT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    RESULT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\n============================================")
    print(" REPORT-ID SYMMETRIC CONTRASTIVE TRAINING")
    print("============================================")

    # --------------------------------------------------------
    # LOAD DATA
    # --------------------------------------------------------

    print("\nLoading training features...")

    train_data = load_features(TRAIN_FILE)

    print("Loading validation features...")

    validation_data = load_features(VALIDATION_FILE)

    (
        train_candidate_texts,
        train_candidate_ids,
        train_candidate_impressions,
        image_report_indices
    ) = build_report_candidates(train_data)

    train_images = train_data["image_features"]

    print("\nDataset information")
    print("--------------------------------------------")

    print("Training images:", len(train_images))

    print(
        "Unique training reports:",
        len(train_candidate_ids)
    )

    print(
        "Training impressions:",
        len(set(train_candidate_impressions))
    )

    print(
        "Validation images:",
        len(validation_data["image_features"])
    )

    print(
        "Validation reports:",
        len(set(validation_data["report_ids"]))
    )

    # --------------------------------------------------------
    # MODEL AND OPTIMIZER
    # --------------------------------------------------------

    print("\nBuilding model...")

    model = RetrievalModel().to(DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    # --------------------------------------------------------
    # INITIAL VALIDATION
    # --------------------------------------------------------

    print("\nEvaluating initial model...")

    baseline_metrics = evaluate_model(
        model,
        validation_data
    )

    print_metrics(
        "INITIAL VALIDATION",
        baseline_metrics
    )

    best_score = calculate_selection_score(
        baseline_metrics
    )

    best_epoch = 0
    patience_counter = 0

    history = []

    initial_checkpoint = create_checkpoint(
        0,
        model,
        optimizer,
        baseline_metrics,
        best_score
    )

    torch.save(
        initial_checkpoint,
        BEST_CHECKPOINT
    )

    torch.save(
        initial_checkpoint,
        LAST_CHECKPOINT
    )

    # --------------------------------------------------------
    # TRAINING LOOP
    # --------------------------------------------------------

    print("\nStarting training...\n")

    for epoch in range(1, EPOCHS + 1):

        model.train()

        start_time = time.time()

        permutation = torch.randperm(
            len(train_images)
        )

        total_loss = 0.0
        total_image_loss = 0.0
        total_report_loss = 0.0

        total_batches = 0

        for start in range(
            0,
            len(permutation),
            BATCH_SIZE
        ):

            batch_indices = permutation[
                start:start + BATCH_SIZE
            ]

            batch_images = train_images[
                batch_indices
            ]

            batch_report_indices = image_report_indices[
                batch_indices
            ]

            # ------------------------------------------------
            # IMAGE EMBEDDINGS
            # ------------------------------------------------

            image_embeddings = model.image_projection(
                batch_images
            )

            # ------------------------------------------------
            # ALL UNIQUE REPORT EMBEDDINGS
            # ------------------------------------------------

            text_embeddings = model.text_projection(
                train_candidate_texts
            )

            # ------------------------------------------------
            # SYMMETRIC REPORT-ID LOSS
            # ------------------------------------------------

            loss, image_loss, report_loss = (
                calculate_training_loss(
                    image_embeddings,
                    text_embeddings,
                    batch_report_indices
                )
            )

            # ------------------------------------------------
            # OPTIMIZATION
            # ------------------------------------------------

            optimizer.zero_grad()

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0
            )

            optimizer.step()

            total_loss += loss.item()
            total_image_loss += image_loss
            total_report_loss += report_loss

            total_batches += 1

        average_loss = (
            total_loss / max(total_batches, 1)
        )

        average_image_loss = (
            total_image_loss / max(total_batches, 1)
        )

        average_report_loss = (
            total_report_loss / max(total_batches, 1)
        )

        # ----------------------------------------------------
        # VALIDATION
        # ----------------------------------------------------

        validation_metrics = evaluate_model(
            model,
            validation_data
        )

        selection_score = calculate_selection_score(
            validation_metrics
        )

        image_r10 = validation_metrics[
            "image_to_report"
        ]["exact_report_id"]["Recall@10"]

        report_r10 = validation_metrics[
            "report_to_image"
        ]["exact_report_id"]["Recall@10"]

        image_impression_r10 = validation_metrics[
            "image_to_report"
        ]["same_normalized_impression"]["Recall@10"]

        report_impression_r10 = validation_metrics[
            "report_to_image"
        ]["same_normalized_impression"]["Recall@10"]

        elapsed = time.time() - start_time

        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"Loss: {average_loss:.5f} | "
            f"I2R Loss: {average_image_loss:.5f} | "
            f"R2I Loss: {average_report_loss:.5f} | "
            f"I2R R@10: {image_r10:.4f}% | "
            f"R2I R@10: {report_r10:.4f}% | "
            f"Same-imp I2R: {image_impression_r10:.4f}% | "
            f"Same-imp R2I: {report_impression_r10:.4f}% | "
            f"Score: {selection_score:.4f} | "
            f"Time: {elapsed:.1f}s"
        )

        history.append({
            "epoch": epoch,
            "loss": average_loss,
            "image_to_report_loss": average_image_loss,
            "report_to_image_loss": average_report_loss,
            "selection_score": selection_score,
            "validation_metrics": validation_metrics
        })

        # ----------------------------------------------------
        # SAVE LATEST CHECKPOINT
        # ----------------------------------------------------

        checkpoint = create_checkpoint(
            epoch,
            model,
            optimizer,
            validation_metrics,
            selection_score
        )

        torch.save(
            checkpoint,
            LAST_CHECKPOINT
        )

        # ----------------------------------------------------
        # SAVE BEST CHECKPOINT
        # ----------------------------------------------------

        if selection_score > best_score:

            best_score = selection_score
            best_epoch = epoch

            patience_counter = 0

            torch.save(
                checkpoint,
                BEST_CHECKPOINT
            )

            print(
                "  Best symmetric checkpoint saved."
            )

        else:

            patience_counter += 1

        # ----------------------------------------------------
        # EARLY STOPPING
        # ----------------------------------------------------

        if patience_counter >= PATIENCE:

            print(
                f"\nEarly stopping at epoch {epoch}."
            )

            break

    # --------------------------------------------------------
    # LOAD BEST MODEL
    # --------------------------------------------------------

    print("\nLoading best checkpoint...")

    best_checkpoint = torch.load(
        BEST_CHECKPOINT,
        map_location=DEVICE,
        weights_only=False
    )

    model.load_state_dict(
        best_checkpoint["model_state_dict"]
    )

    final_metrics = evaluate_model(
        model,
        validation_data
    )

    print_metrics(
        "BEST MODEL VALIDATION",
        final_metrics
    )

    # --------------------------------------------------------
    # SAVE RESULTS
    # --------------------------------------------------------

    results = {
        "experiment": "report_id_symmetric_contrastive",

        "best_epoch": best_epoch,

        "best_selection_score": best_score,

        "baseline_validation": baseline_metrics,

        "final_validation": final_metrics,

        "history": history,

        "notes": [
            "Positive pairs are matched using exact report IDs.",
            "Different report IDs are treated as negatives.",
            "Image-to-report and report-to-image losses have equal weight.",
            "Multiple images from the same report are valid positives.",
            "Checkpoint selection uses mean exact Recall@10 across both directions.",
            "Same-normalized-impression retrieval is evaluated separately.",
            "Validation candidates are unique reports from the validation split.",
            "The test set is not used for training or checkpoint selection."
        ]
    }

    with open(
        RESULT_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            results,
            file,
            indent=4
        )

    # --------------------------------------------------------
    # FINAL OUTPUT
    # --------------------------------------------------------

    print("\n============================================")
    print(" REPORT-ID SYMMETRIC TRAINING COMPLETED")
    print("============================================")

    print("Best epoch:", best_epoch)

    print(
        "Best selection score:",
        round(best_score, 4)
    )

    print("\nBest checkpoint:")
    print(BEST_CHECKPOINT)

    print("\nLatest checkpoint:")
    print(LAST_CHECKPOINT)

    print("\nResults:")
    print(RESULT_FILE)


if __name__ == "__main__":

    main()
