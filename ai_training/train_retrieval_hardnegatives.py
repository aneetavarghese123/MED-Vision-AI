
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

INITIAL_CHECKPOINT = (
    CHECKPOINT_DIR / "best_retrieval_multipositive.pth"
)

BEST_CHECKPOINT = (
    CHECKPOINT_DIR / "best_retrieval_hardnegatives.pth"
)

LAST_CHECKPOINT = (
    CHECKPOINT_DIR / "last_retrieval_hardnegatives.pth"
)

RESULT_FILE = (
    RESULT_DIR / "retrieval_hardnegatives_validation.json"
)

EPOCHS = 50
BATCH_SIZE = 64

LEARNING_RATE = 0.00002
WEIGHT_DECAY = 0.0001
TEMPERATURE = 0.07

IMAGE_TO_TEXT_HARD_K = 32
TEXT_TO_IMAGE_HARD_K = 16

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
            x + self.residual_scale * self.network(x)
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
# LOAD FEATURES
# ============================================================

def load_features(file_path):

    if not file_path.exists():
        raise FileNotFoundError(
            f"Feature file not found: {file_path}"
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
            f"Feature length mismatch: {file_path.name}"
        )

    if images.ndim != 2 or texts.ndim != 2:
        raise ValueError(
            "Features must be two-dimensional."
        )

    if images.shape[1] != 512 or texts.shape[1] != 512:
        raise ValueError(
            "Expected 512-dimensional features."
        )

    if not torch.isfinite(images).all():
        raise ValueError("Image features contain invalid values.")

    if not torch.isfinite(texts).all():
        raise ValueError("Text features contain invalid values.")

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
# UNIQUE REPORT CANDIDATES
# ============================================================

def build_report_candidates(data):

    report_to_index = {}

    candidate_texts = []
    candidate_report_ids = []
    candidate_impressions = []

    for i, report_id in enumerate(data["report_ids"]):

        if report_id not in report_to_index:

            report_to_index[report_id] = len(candidate_texts)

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

    return (
        torch.stack(candidate_texts),
        candidate_report_ids,
        candidate_impressions,
        image_report_indices
    )


# ============================================================
# BUILD POSITIVE MASK
# ============================================================

def build_positive_mask(
    query_impressions,
    candidate_impressions
):

    return torch.tensor(
        [
            [
                query_imp == candidate_imp
                for candidate_imp in candidate_impressions
            ]
            for query_imp in query_impressions
        ],
        dtype=torch.bool
    )


# ============================================================
# HARD NEGATIVE CONTRASTIVE LOSS
# ============================================================

def hard_negative_loss(
    logits,
    positive_mask,
    hard_k
):

    positive_mask = positive_mask.bool()

    if logits.shape != positive_mask.shape:
        raise ValueError(
            "Logits and positive mask dimensions do not match."
        )

    # Every query must have at least one positive candidate.

    valid_positive_rows = positive_mask.any(dim=1)

    if not valid_positive_rows.any():
        raise ValueError(
            "No positive candidates found in this batch."
        )

    # Exclude rows without positives.

    logits = logits[valid_positive_rows]
    positive_mask = positive_mask[valid_positive_rows]

    # Select only non-positive candidates as negatives.

    negative_mask = ~positive_mask

    negative_counts = negative_mask.sum(dim=1)

    # Keep only rows having at least one negative.

    valid_negative_rows = negative_counts > 0

    if not valid_negative_rows.any():
        return logits.sum() * 0.0

    logits = logits[valid_negative_rows]
    positive_mask = positive_mask[valid_negative_rows]
    negative_mask = negative_mask[valid_negative_rows]

    # Positive log-sum-exp.

    positive_logits = logits.masked_fill(
        ~positive_mask,
        float("-inf")
    )

    positive_scores = torch.logsumexp(
        positive_logits,
        dim=1
    )

    # Hard negative selection.

    negative_logits = logits.masked_fill(
        ~negative_mask,
        float("-inf")
    )

    available_negatives = negative_mask.sum(dim=1)

    k = min(
        hard_k,
        int(available_negatives.min().item())
    )

    if k < 1:
        return logits.sum() * 0.0

    hard_negative_scores = torch.topk(
        negative_logits,
        k=k,
        dim=1
    ).values

    # Denominator contains positives and selected hard negatives.

    combined_scores = torch.cat(
        [
            positive_logits,
            hard_negative_scores
        ],
        dim=1
    )

    denominator = torch.logsumexp(
        combined_scores,
        dim=1
    )

    return (
        denominator - positive_scores
    ).mean()


# ============================================================
# BIDIRECTIONAL TRAINING LOSS
# ============================================================

def calculate_training_loss(
    image_embeddings,
    all_text_embeddings,
    batch_text_embeddings,
    batch_image_impressions,
    all_text_impressions
):

    # --------------------------------------------------------
    # IMAGE TO ALL UNIQUE REPORTS
    # --------------------------------------------------------

    image_text_logits = (
        image_embeddings @ all_text_embeddings.T
    ) / TEMPERATURE

    image_text_positive = build_positive_mask(
        batch_image_impressions,
        all_text_impressions
    )

    loss_image_text = hard_negative_loss(
        image_text_logits,
        image_text_positive,
        IMAGE_TO_TEXT_HARD_K
    )

    # --------------------------------------------------------
    # BATCH TEXT TO BATCH IMAGES
    # --------------------------------------------------------

    text_image_logits = (
        batch_text_embeddings @ image_embeddings.T
    ) / TEMPERATURE

    text_image_positive = build_positive_mask(
        batch_image_impressions,
        batch_image_impressions
    )

    loss_text_image = hard_negative_loss(
        text_image_logits,
        text_image_positive,
        TEXT_TO_IMAGE_HARD_K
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

    image_embeddings = model.image_projection(
        validation_data["image_features"]
    )

    text_embeddings = model.text_projection(
        candidate_texts
    )

    similarities = (
        image_embeddings @ text_embeddings.T
    )

    return calculate_metrics(
        similarities,
        validation_data["report_ids"],
        validation_data["normalized_impressions"],
        candidate_report_ids,
        candidate_impressions
    )


# ============================================================
# LOAD PREVIOUS BEST CHECKPOINT
# ============================================================

def load_initial_model(model):

    if not INITIAL_CHECKPOINT.exists():

        raise FileNotFoundError(
            "Multi-positive checkpoint not found: "
            f"{INITIAL_CHECKPOINT}"
        )

    checkpoint = torch.load(
        INITIAL_CHECKPOINT,
        map_location=DEVICE,
        weights_only=False
    )

    if "model_state_dict" not in checkpoint:

        raise KeyError(
            "model_state_dict missing from initial checkpoint."
        )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    print(
        "Loaded starting checkpoint:",
        INITIAL_CHECKPOINT
    )

    print(
        "Starting checkpoint epoch:",
        checkpoint.get("epoch", "Unknown")
    )


# ============================================================
# SAVE CHECKPOINT
# ============================================================

def save_checkpoint(
    epoch,
    model,
    optimizer,
    metrics
):

    return {
        "epoch": epoch,

        "model_state_dict": model.state_dict(),

        "optimizer_state_dict": optimizer.state_dict(),

        "validation_metrics": metrics,

        "config": {
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "temperature": TEMPERATURE,
            "weight_decay": WEIGHT_DECAY,
            "image_to_text_hard_k": IMAGE_TO_TEXT_HARD_K,
            "text_to_image_hard_k": TEXT_TO_IMAGE_HARD_K
        },

        "initial_checkpoint": str(INITIAL_CHECKPOINT)
    }


# ============================================================
# MAIN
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
    print(" HARD-NEGATIVE MULTI-POSITIVE TRAINING")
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

    train_impressions = (
        train_data["normalized_impressions"]
    )

    print("\nDataset information")
    print("--------------------------------------------")

    print(
        "Training images:",
        len(train_images)
    )

    print(
        "Training report candidates:",
        len(train_candidate_ids)
    )

    print(
        "Unique training impressions:",
        len(set(train_candidate_impressions))
    )

    print(
        "Validation images:",
        len(validation_data["image_features"])
    )

    print(
        "Validation report candidates:",
        len(set(validation_data["report_ids"]))
    )

    # --------------------------------------------------------
    # BUILD MODEL
    # --------------------------------------------------------

    print("\nBuilding model...")

    model = RetrievalModel().to(DEVICE)

    load_initial_model(model)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    # --------------------------------------------------------
    # INITIAL VALIDATION
    # --------------------------------------------------------

    print("\nEvaluating starting model...")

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

    best_exact_r10 = baseline_metrics[
        "exact_report_id"
    ]["Recall@10"]

    best_semantic_r10 = baseline_metrics[
        "same_normalized_impression"
    ]["Recall@10"]

    best_epoch = 0
    patience_counter = 0

    history = []

    # Save the starting checkpoint as the initial best.
    # If fine-tuning does not improve validation,
    # this preserves the original multi-positive model.

    initial_saved = save_checkpoint(
        0,
        model,
        optimizer,
        baseline_metrics
    )

    torch.save(
        initial_saved,
        BEST_CHECKPOINT
    )

    torch.save(
        initial_saved,
        LAST_CHECKPOINT
    )

    # --------------------------------------------------------
    # TRAINING
    # --------------------------------------------------------

    print("\nStarting hard-negative training...\n")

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
                train_impressions[i]
                for i in batch_indices.tolist()
            ]

            batch_text_impressions = [
                train_candidate_impressions[i]
                for i in batch_report_indices.tolist()
            ]

            # ------------------------------------------------
            # PROJECT IMAGE FEATURES
            # ------------------------------------------------

            image_embeddings = model.image_projection(
                batch_images
            )

            # ------------------------------------------------
            # PROJECT ALL UNIQUE REPORT CANDIDATES
            # ------------------------------------------------

            all_text_embeddings = model.text_projection(
                train_candidate_texts
            )

            # ------------------------------------------------
            # PROJECT BATCH REPORTS
            # ------------------------------------------------

            batch_text_embeddings = model.text_projection(
                batch_texts
            )

            # ------------------------------------------------
            # HARD NEGATIVE LOSS
            # ------------------------------------------------

            loss = calculate_training_loss(
                image_embeddings,
                all_text_embeddings,
                batch_text_embeddings,
                batch_image_impressions,
                train_candidate_impressions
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

        checkpoint = save_checkpoint(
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
        # CHECKPOINT SELECTION
        # ----------------------------------------------------

        current_exact_r10 = exact["Recall@10"]
        current_semantic_r10 = semantic["Recall@10"]

        # Primary metric: exact report ID Recall@10.
        # Secondary metric: same-impression Recall@10.

        improved = (
            current_exact_r10 > best_exact_r10
            or (
                current_exact_r10 == best_exact_r10
                and current_semantic_r10 > best_semantic_r10
            )
        )

        if improved:

            best_exact_r10 = current_exact_r10
            best_semantic_r10 = current_semantic_r10

            best_epoch = epoch
            patience_counter = 0

            torch.save(
                checkpoint,
                BEST_CHECKPOINT
            )

            print("  Best checkpoint saved.")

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
        "experiment": "hard_negative_multi_positive_contrastive",

        "starting_checkpoint": str(INITIAL_CHECKPOINT),

        "best_epoch": best_epoch,

        "baseline_validation": baseline_metrics,

        "final_validation": final_metrics,

        "best_exact_recall_at_10": best_exact_r10,

        "best_same_impression_recall_at_10": best_semantic_r10,

        "history": history,

        "notes": [
            "Initialized from the best multi-positive checkpoint.",
            "Uses dynamically selected hard negative report candidates.",
            "Reports with matching normalized impressions remain positives.",
            "Checkpoint selection uses validation exact Recall@10.",
            "Same-impression retrieval is a text-matching proxy, not diagnostic accuracy.",
            "The untouched test set is not used during training or checkpoint selection."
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
    print(" HARD-NEGATIVE TRAINING COMPLETED")
    print("============================================")

    print(
        "\nBest epoch:",
        best_epoch
    )

    print("\nStarting validation:")

    print(
        json.dumps(
            baseline_metrics,
            indent=4
        )
    )

    print("\nFinal validation:")

    print(
        json.dumps(
            final_metrics,
            indent=4
        )
    )

    print("\nBest checkpoint:")
    print(BEST_CHECKPOINT)

    print("\nLatest checkpoint:")
    print(LAST_CHECKPOINT)

    print("\nResults:")
    print(RESULT_FILE)


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()
