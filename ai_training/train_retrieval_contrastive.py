
import json
import random
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

FEATURE_DIR = BASE_DIR / "ai_training" / "features"
CHECKPOINT_DIR = BASE_DIR / "ai_training" / "checkpoints"
RESULT_DIR = BASE_DIR / "ai_training" / "results"

TRAIN_FILE = FEATURE_DIR / "train_biomedclip_features.pt"
VALIDATION_FILE = FEATURE_DIR / "validation_biomedclip_features.pt"

BEST_MODEL_FILE = CHECKPOINT_DIR / "best_retrieval_contrastive.pth"
LAST_MODEL_FILE = CHECKPOINT_DIR / "last_retrieval_contrastive.pth"
RESULT_FILE = RESULT_DIR / "retrieval_contrastive_validation.json"

DEVICE = "cpu"

SEED = 42
EPOCHS = 50
BATCH_SIZE = 64
LEARNING_RATE = 0.0001
WEIGHT_DECAY = 0.0001
TEMPERATURE = 0.07
PATIENCE = 10

INPUT_DIM = 512
HIDDEN_DIM = 256

torch.set_num_threads(4)


# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_seed():
    random.seed(SEED)
    torch.manual_seed(SEED)


# ============================================================
# LOAD FEATURES
# ============================================================

def load_features(path, name):

    print(f"\nLoading {name}...")

    if not path.exists():
        raise FileNotFoundError(path)

    data = torch.load(
        path,
        map_location="cpu",
        weights_only=False
    )

    images = data["image_features"].float()
    texts = data["text_features"].float()

    report_ids = [str(x) for x in data["report_ids"]]
    impressions = [
        str(x).strip().lower()
        for x in data["impressions"]
    ]

    if not (
        len(images)
        == len(texts)
        == len(report_ids)
        == len(impressions)
    ):
        raise ValueError(f"{name}: feature lengths do not match.")

    if images.ndim != 2 or texts.ndim != 2:
        raise ValueError(f"{name}: invalid feature dimensions.")

    if images.shape[1] != INPUT_DIM or texts.shape[1] != INPUT_DIM:
        raise ValueError(f"{name}: expected 512-dimensional features.")

    if not torch.isfinite(images).all():
        raise ValueError(f"{name}: invalid image features.")

    if not torch.isfinite(texts).all():
        raise ValueError(f"{name}: invalid text features.")

    images = F.normalize(images, dim=1)
    texts = F.normalize(texts, dim=1)

    print("Image pairs:", len(images))
    print("Unique report IDs:", len(set(report_ids)))
    print("Unique impressions:", len(set(impressions)))

    return images, texts, report_ids, impressions


# ============================================================
# UNIQUE REPORT CANDIDATES
# ============================================================

def create_candidates(texts, report_ids):

    mapping = {}

    for index, report_id in enumerate(report_ids):

        if report_id not in mapping:
            mapping[report_id] = index

    candidate_ids = list(mapping.keys())

    indices = torch.tensor(
        [mapping[x] for x in candidate_ids],
        dtype=torch.long
    )

    candidate_texts = texts[indices]

    return candidate_texts, candidate_ids


# ============================================================
# PROJECTION MODEL
# ============================================================

class ProjectionHead(nn.Module):

    def __init__(self):

        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(INPUT_DIM, HIDDEN_DIM),
            nn.GELU(),
            nn.Linear(HIDDEN_DIM, INPUT_DIM)
        )

        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

        self.residual_scale = nn.Parameter(
            torch.tensor(0.1)
        )

    def forward(self, x):

        output = x + self.residual_scale * self.network(x)

        return F.normalize(output, dim=1)


class RetrievalModel(nn.Module):

    def __init__(self):

        super().__init__()

        self.image_projection = ProjectionHead()
        self.text_projection = ProjectionHead()

    def forward(self, images, texts):

        return (
            self.image_projection(images),
            self.text_projection(texts)
        )


# ============================================================
# MULTI-POSITIVE CONTRASTIVE LOSS
# ============================================================

def contrastive_loss(logits, positive_mask):

    positive_mask = positive_mask.bool()

    if not positive_mask.any(dim=1).all():
        raise ValueError("A query has no positive candidate.")

    log_denominator = torch.logsumexp(logits, dim=1)

    positive_logits = logits.masked_fill(
        ~positive_mask,
        float("-inf")
    )

    log_numerator = torch.logsumexp(
        positive_logits,
        dim=1
    )

    return (log_denominator - log_numerator).mean()


# ============================================================
# BUILD BATCH POSITIVES
# ============================================================

def build_positive_mask(batch_report_ids, candidate_report_ids):

    return torch.tensor(
        [
            [
                query_id == candidate_id
                for candidate_id in candidate_report_ids
            ]
            for query_id in batch_report_ids
        ],
        dtype=torch.bool
    )


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(similarity, positive_mask):

    rankings = torch.argsort(
        similarity,
        dim=1,
        descending=True,
        stable=True
    )

    ranks = []

    for i in range(len(rankings)):

        ranked_positive = positive_mask[i][rankings[i]]

        positions = torch.where(ranked_positive)[0]

        if len(positions) == 0:
            raise ValueError("Validation query has no positive report.")

        ranks.append(int(positions[0]) + 1)

    total = len(ranks)

    result = {}

    for k in (1, 5, 10):

        result[f"Recall@{k}"] = round(
            100.0 * sum(rank <= k for rank in ranks) / total,
            4
        )

    result["MRR"] = round(
        sum(1.0 / rank for rank in ranks) / total,
        6
    )

    result["Median_Rank"] = float(
        torch.tensor(ranks).median().item()
    )

    result["Mean_Rank"] = round(
        sum(ranks) / total,
        4
    )

    result["Total_Queries"] = total
    result["Total_Candidates"] = int(similarity.shape[1])

    return result


# ============================================================
# VALIDATION
# ============================================================

@torch.inference_mode()
def evaluate_validation(model, validation_data):

    images, texts, report_ids, impressions = validation_data

    candidate_texts, candidate_ids = create_candidates(
        texts,
        report_ids
    )

    model.eval()

    image_embeddings = model.image_projection(images)
    text_embeddings = model.text_projection(candidate_texts)

    similarity = image_embeddings @ text_embeddings.T

    positive_mask = build_positive_mask(
        report_ids,
        candidate_ids
    )

    return calculate_metrics(
        similarity,
        positive_mask
    )


# ============================================================
# BASELINE
# ============================================================

def evaluate_baseline(validation_data):

    images, texts, report_ids, impressions = validation_data

    candidate_texts, candidate_ids = create_candidates(
        texts,
        report_ids
    )

    similarity = images @ candidate_texts.T

    positive_mask = build_positive_mask(
        report_ids,
        candidate_ids
    )

    return calculate_metrics(
        similarity,
        positive_mask
    )


# ============================================================
# SAVE CHECKPOINT
# ============================================================

def save_checkpoint(model, optimizer, epoch, metrics, path):

    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "validation_metrics": metrics,
            "input_dim": INPUT_DIM,
            "hidden_dim": HIDDEN_DIM,
            "temperature": TEMPERATURE
        },
        path
    )


# ============================================================
# MAIN
# ============================================================

def main():

    set_seed()

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    print("\n========================================")
    print(" MINI-BATCH CONTRASTIVE RETRIEVAL TRAINING")
    print("========================================")

    train_images, train_texts, train_ids, train_impressions = (
        load_features(TRAIN_FILE, "training")
    )

    validation_data = load_features(
        VALIDATION_FILE,
        "validation"
    )

    # One candidate per unique training report.
    train_candidates, train_candidate_ids = create_candidates(
        train_texts,
        train_ids
    )

    candidate_lookup = {
        report_id: index
        for index, report_id in enumerate(train_candidate_ids)
    }

    train_target_indices = torch.tensor(
        [candidate_lookup[report_id] for report_id in train_ids],
        dtype=torch.long
    )

    dataset = TensorDataset(
        train_images,
        train_target_indices
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        drop_last=False,
        num_workers=0
    )

    model = RetrievalModel().to(DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=3
    )

    baseline_metrics = evaluate_baseline(validation_data)

    print("\nOriginal BioMedCLIP validation baseline:")
    print(json.dumps(baseline_metrics, indent=4))

    best_recall = baseline_metrics["Recall@10"]
    best_epoch = 0
    patience_counter = 0

    history = []

    for epoch in range(1, EPOCHS + 1):

        model.train()

        running_loss = 0.0
        batches = 0

        for batch_images, batch_targets in loader:

            batch_images = batch_images.to(DEVICE)
            batch_targets = batch_targets.to(DEVICE)

            optimizer.zero_grad()

            image_embeddings = model.image_projection(
                batch_images
            )

            text_embeddings = model.text_projection(
                train_candidates
            )

            logits = (
                image_embeddings @ text_embeddings.T
            ) / TEMPERATURE

            positive_mask = F.one_hot(
                batch_targets,
                num_classes=len(train_candidates)
            ).bool()

            loss = contrastive_loss(
                logits,
                positive_mask
            )

            if not torch.isfinite(loss):
                raise ValueError("Training loss is not finite.")

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0
            )

            optimizer.step()

            running_loss += loss.item()
            batches += 1

        average_loss = running_loss / max(batches, 1)

        validation_metrics = evaluate_validation(
            model,
            validation_data
        )

        current_recall = validation_metrics["Recall@10"]

        scheduler.step(current_recall)

        record = {
            "epoch": epoch,
            "training_loss": average_loss,
            "validation_metrics": validation_metrics,
            "learning_rate": optimizer.param_groups[0]["lr"]
        }

        history.append(record)

        print("\n----------------------------------------")
        print(f"Epoch {epoch}/{EPOCHS}")
        print("Training loss:", round(average_loss, 6))
        print("Validation Recall@1:", validation_metrics["Recall@1"])
        print("Validation Recall@5:", validation_metrics["Recall@5"])
        print("Validation Recall@10:", current_recall)
        print("Validation MRR:", validation_metrics["MRR"])

        if current_recall > best_recall:

            best_recall = current_recall
            best_epoch = epoch
            patience_counter = 0

            save_checkpoint(
                model,
                optimizer,
                epoch,
                validation_metrics,
                BEST_MODEL_FILE
            )

            print("New best validation checkpoint saved.")

        else:

            patience_counter += 1

            print(
                "No Recall@10 improvement:",
                patience_counter,
                "/",
                PATIENCE
            )

        save_checkpoint(
            model,
            optimizer,
            epoch,
            validation_metrics,
            LAST_MODEL_FILE
        )

        if patience_counter >= PATIENCE:

            print("\nEarly stopping.")
            break

    # Load the best model. If training did not improve the
    # baseline, preserve the original identity-like model.
    if BEST_MODEL_FILE.exists():

        checkpoint = torch.load(
            BEST_MODEL_FILE,
            map_location=DEVICE,
            weights_only=False
        )

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

    final_metrics = evaluate_validation(
        model,
        validation_data
    )

    output = {
        "model": "BioMedCLIP mini-batch contrastive projection",
        "evaluation_split": "validation",
        "validation_candidate_pool": "unique validation reports",
        "training_pairs": len(train_images),
        "training_unique_reports": len(train_candidate_ids),
        "baseline_metrics": baseline_metrics,
        "final_metrics": final_metrics,
        "best_epoch": best_epoch,
        "epochs_completed": len(history),
        "best_checkpoint": str(BEST_MODEL_FILE),
        "training_history": history,
        "interpretation": (
            "Held-out paired retrieval performance. "
            "Not diagnostic accuracy and not evaluation against "
            "the Django training reference library."
        )
    }

    with open(RESULT_FILE, "w", encoding="utf-8") as file:
        json.dump(output, file, indent=4)

    print("\n========================================")
    print("TRAINING COMPLETED")
    print("========================================")

    print("Best epoch:", best_epoch)
    print("\nBaseline:")
    print(json.dumps(baseline_metrics, indent=4))

    print("\nFinal validation:")
    print(json.dumps(final_metrics, indent=4))

    print("\nCheckpoint:", BEST_MODEL_FILE)
    print("Results:", RESULT_FILE)


if __name__ == "__main__":
    main()
