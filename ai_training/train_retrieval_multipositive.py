
import json
import re
import time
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

BEST_CHECKPOINT = CHECKPOINT_DIR / "best_retrieval_multipositive.pth"
LAST_CHECKPOINT = CHECKPOINT_DIR / "last_retrieval_multipositive.pth"

RESULT_FILE = RESULT_DIR / "retrieval_multipositive_validation.json"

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
            x
            + self.residual_scale * self.network(x)
        )

        return F.normalize(output, dim=1)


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

    if text is None:
        return ""

    text = str(text).lower().strip()

    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text)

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

        # Do not treat missing impressions as identical positives.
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

            candidate_report_ids.append(
                report_id
            )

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

    candidate_texts = torch.stack(
        candidate_texts
    )

    return (
        candidate_texts,
        candidate_report_ids,
        candidate_impressions,
        image_report_indices
    )


# ============================================================
# MULTI-POSITIVE CONTRASTIVE LOSS
# ============================================================

def multi_positive_loss(logits, positive_mask):

    positive_mask = positive_mask.bool()

    # A candidate may not have a positive match in the
    # current mini-batch. Skip those rows instead of stopping.

    valid_rows = positive_mask.any(dim=1)

    if not valid_rows.any():

        raise ValueError(
            "No positive image-report pairs found in this batch."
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
# TRAINING LOSS
# ============================================================

def calculate_training_loss(
    image_embeddings,
    text_embeddings,
    image_impressions,
    text_impressions
):

    # Image-to-text multi-positive contrastive loss.

    image_text_logits = (
        image_embeddings @ text_embeddings.T
    ) / TEMPERATURE

    image_text_positive = torch.tensor(
        [
            [
                image_imp == text_imp
                for text_imp in text_impressions
            ]
            for image_imp in image_impressions
        ],
        dtype=torch.bool
    )

    loss_image_text = multi_positive_loss(
        image_text_logits,
        image_text_positive
    )

    # Text-to-image loss.
    # Some report candidates will not have a positive image
    # in this mini-batch, so the loss skips those rows.

    text_image_logits = (
        text_embeddings @ image_embeddings.T
    ) / TEMPERATURE

    text_image_positive = image_text_positive.T

    loss_text_image = multi_positive_loss(
        text_image_logits,
        text_image_positive
    )

    return (
        loss_image_text + loss_text_image
    ) / 2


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
    ranks_semantic = []

    for i in range(similarities.shape[0]):

        ranking = torch.argsort(
            similarities[i],
            descending=True
        ).tolist()

        exact_rank = None
        semantic_rank = None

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
                semantic_rank is None
                and candidate_impressions[candidate_index]
                == query_impressions[i]
            ):
                semantic_rank = rank

            if (
                exact_rank is not None
                and semantic_rank is not None
            ):
                break

        if exact_rank is not None:
            ranks_exact.append(exact_rank)

        if semantic_rank is not None:
            ranks_semantic.append(semantic_rank)

    def summarize(ranks):

        total = len(query_report_ids)

        if not ranks:

            return {
                "Recall@1": 0.0,
                "Recall@5": 0.0,
                "Recall@10": 0.0,
                "MRR": 0.0,
                "Median_Rank": None,
                "Mean_Rank": None,
                "Matched_Queries": 0,
                "Total_Queries": total
            }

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

            "Matched_Queries": len(ranks),
            "Total_Queries": total
        }

    return {
        "exact_report_id": summarize(ranks_exact),

        "same_normalized_impression": summarize(
            ranks_semantic
        )
    }


# ============================================================
# VALIDATION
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

    image_features = model.image_projection(
        validation_data["image_features"]
    )

    text_features = model.text_projection(
        candidate_texts
    )

    similarities = (
        image_features @ text_features.T
    )

    metrics = calculate_metrics(
        similarities,
        validation_data["report_ids"],
        validation_data["normalized_impressions"],
        candidate_report_ids,
        candidate_impressions
    )

    return metrics


# ============================================================
# CHECKPOINT CREATION
# ============================================================

def create_checkpoint(
    epoch,
    model,
    optimizer,
    validation_metrics
):

    return {
        "epoch": epoch,

        "model_state_dict": model.state_dict(),

        "optimizer_state_dict": optimizer.state_dict(),

        "validation_metrics": validation_metrics,

        "config": {
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "temperature": TEMPERATURE,
            "weight_decay": WEIGHT_DECAY
        }
    }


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
    print(" DUPLICATE-AWARE MULTI-POSITIVE TRAINING")
    print("============================================\n")

    # --------------------------------------------------------
    # LOAD DATA
    # --------------------------------------------------------

    print("Loading training features...")

    train_data = load_features(
        TRAIN_FILE
    )

    print("Loading validation features...")

    validation_data = load_features(
        VALIDATION_FILE
    )

    (
        train_candidate_texts,
        train_candidate_ids,
        train_candidate_impressions,
        image_report_indices
    ) = build_report_candidates(
        train_data
    )

    train_images = train_data["image_features"]

    train_candidate_texts = F.normalize(
        train_candidate_texts,
        dim=1
    )

    image_impressions = (
        train_data["normalized_impressions"]
    )

    print("\nDataset information")
    print("--------------------------------------------")

    print(
        "Training images:",
        len(train_images)
    )

    print(
        "Unique training report IDs:",
        len(train_candidate_ids)
    )

    print(
        "Unique normalized training impressions:",
        len(set(train_candidate_impressions))
    )

    print(
        "Validation images:",
        len(validation_data["image_features"])
    )

    print(
        "Unique validation report IDs:",
        len(set(validation_data["report_ids"]))
    )

    print(
        "Unique validation impressions:",
        len(set(validation_data["normalized_impressions"]))
    )

    # --------------------------------------------------------
    # BUILD MODEL
    # --------------------------------------------------------

    print("\nBuilding model...")

    model = RetrievalModel().to(DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    # --------------------------------------------------------
    # BASELINE VALIDATION
    # --------------------------------------------------------

    print("\nEvaluating initial model...")

    baseline_metrics = evaluate_model(
        model,
        validation_data
    )

    print(
        json.dumps(
            baseline_metrics,
            indent=4
        )
    )

    best_semantic_r10 = (
        baseline_metrics[
            "same_normalized_impression"
        ]["Recall@10"]
    )

    best_epoch = 0
    patience_counter = 0

    history = []

    # Save the initial model to the new experiment's
    # checkpoint path. This prevents loading an old
    # checkpoint if no epoch improves validation.

    initial_checkpoint = create_checkpoint(
        0,
        model,
        optimizer,
        baseline_metrics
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

            batch_texts = train_candidate_texts[
                batch_report_indices
            ]

            batch_image_impressions = [
                image_impressions[i]
                for i in batch_indices.tolist()
            ]

            batch_text_impressions = [
                train_candidate_impressions[i]
                for i in batch_report_indices.tolist()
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

            all_text_embeddings = model.text_projection(
                train_candidate_texts
            )

            # ------------------------------------------------
            # IMAGE-TO-TEXT AND TEXT-TO-IMAGE LOSS
            # ------------------------------------------------

            loss = calculate_training_loss(
                image_embeddings,
                all_text_embeddings,
                batch_image_impressions,
                train_candidate_impressions
            )

            # ------------------------------------------------
            # BATCH TEXT-TO-IMAGE LOSS
            # ------------------------------------------------

            batch_text_embeddings = model.text_projection(
                batch_texts
            )

            batch_similarity = (
                batch_text_embeddings @ image_embeddings.T
            ) / TEMPERATURE

            batch_positive_mask = torch.tensor(
                [
                    [
                        text_imp == image_imp
                        for image_imp in batch_image_impressions
                    ]
                    for text_imp in batch_text_impressions
                ],
                dtype=torch.bool
            )

            loss_batch_text_image = multi_positive_loss(
                batch_similarity,
                batch_positive_mask
            )

            loss = (
                loss + loss_batch_text_image
            ) / 2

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
            total_batches += 1

        average_loss = (
            total_loss / max(total_batches, 1)
        )

        # ----------------------------------------------------
        # VALIDATION
        # ----------------------------------------------------

        validation_metrics = evaluate_model(
            model,
            validation_data
        )

        exact = validation_metrics[
            "exact_report_id"
        ]

        semantic = validation_metrics[
            "same_normalized_impression"
        ]

        elapsed = time.time() - start_time

        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"Loss: {average_loss:.5f} | "
            f"Exact R@10: {exact['Recall@10']:.4f}% | "
            f"Same-impression R@10: "
            f"{semantic['Recall@10']:.4f}% | "
            f"Time: {elapsed:.1f}s"
        )

        history.append({
            "epoch": epoch,
            "loss": round(average_loss, 6),
            "exact_report_id": exact,
            "same_normalized_impression": semantic
        })

        # ----------------------------------------------------
        # SAVE LATEST CHECKPOINT
        # ----------------------------------------------------

        checkpoint = create_checkpoint(
            epoch,
            model,
            optimizer,
            validation_metrics
        )

        torch.save(
            checkpoint,
            LAST_CHECKPOINT
        )

        # ----------------------------------------------------
        # SAVE BEST CHECKPOINT
        # ----------------------------------------------------

        current_semantic_r10 = semantic[
            "Recall@10"
        ]

        if current_semantic_r10 > best_semantic_r10:

            best_semantic_r10 = current_semantic_r10

            best_epoch = epoch

            patience_counter = 0

            torch.save(
                checkpoint,
                BEST_CHECKPOINT
            )

            print(
                "  Best checkpoint saved."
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

    # ========================================================
    # LOAD BEST MODEL
    # ========================================================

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

    # ========================================================
    # SAVE RESULTS
    # ========================================================

    results = {
        "experiment": (
            "duplicate_aware_multi_positive_contrastive"
        ),

        "best_epoch": best_epoch,

        "best_validation_same_impression_recall_at_10": (
            best_semantic_r10
        ),

        "baseline_validation": baseline_metrics,

        "final_validation": final_metrics,

        "history": history,

        "notes": [
            (
                "Training positives include reports "
                "with matching normalized impressions."
            ),
            (
                "Exact report ID and same-impression "
                "retrieval are reported separately."
            ),
            (
                "Same-impression retrieval is a semantic "
                "proxy, not diagnostic accuracy."
            ),
            (
                "Validation candidates are unique report "
                "IDs from the validation split."
            ),
            (
                "Rows without positive candidates in a "
                "mini-batch are excluded from that loss."
            )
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

    # ========================================================
    # FINAL OUTPUT
    # ========================================================

    print("\n============================================")
    print(" MULTI-POSITIVE TRAINING COMPLETED")
    print("============================================")

    print(
        "\nBest epoch:",
        best_epoch
    )

    print(
        "\nBaseline validation results:"
    )

    print(
        json.dumps(
            baseline_metrics,
            indent=4
        )
    )

    print(
        "\nFinal validation results:"
    )

    print(
        json.dumps(
            final_metrics,
            indent=4
        )
    )

    print(
        "\nSaved best checkpoint:"
    )

    print(
        BEST_CHECKPOINT
    )

    print(
        "\nSaved latest checkpoint:"
    )

    print(
        LAST_CHECKPOINT
    )

    print(
        "\nSaved training results:"
    )

    print(
        RESULT_FILE
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()
