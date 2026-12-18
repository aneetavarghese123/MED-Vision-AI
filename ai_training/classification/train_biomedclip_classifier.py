
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, TensorDataset

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)


# =====================================================
# CONFIGURATION
# =====================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

BASE_DIR = (
    PROJECT_ROOT
    / "ai_training"
    / "classification"
)

FEATURE_DIR = BASE_DIR / "features"
CHECKPOINT_DIR = BASE_DIR / "checkpoints"
RESULT_DIR = BASE_DIR / "results"

CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_FILE = (
    FEATURE_DIR / "train_biomedclip_classification.pt"
)

VALIDATION_FILE = (
    FEATURE_DIR / "validation_biomedclip_classification.pt"
)

BEST_MODEL_FILE = (
    CHECKPOINT_DIR / "best_biomedclip_classifier.pth"
)

RESULT_FILE = (
    RESULT_DIR / "biomedclip_validation_results.json"
)

DEVICE = torch.device("cpu")

EPOCHS = 100
BATCH_SIZE = 64
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.0001
PATIENCE = 15

INPUT_DIM = 512
HIDDEN_DIM = 128
NUM_CLASSES = 2

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(4)


# =====================================================
# CLASSIFICATION MODEL
# =====================================================

class BioMedCLIPClassifier(nn.Module):

    def __init__(self):

        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(INPUT_DIM, HIDDEN_DIM),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(HIDDEN_DIM, NUM_CLASSES)
        )

    def forward(self, x):

        return self.network(x)


# =====================================================
# LOAD FEATURES
# =====================================================

def load_features(file_path):

    if not file_path.exists():
        raise FileNotFoundError(
            f"Feature file missing: {file_path}"
        )

    data = torch.load(
        file_path,
        map_location="cpu",
        weights_only=True
    )

    features = data["image_features"].float()
    labels = data["labels"].long()

    if features.ndim != 2:
        raise ValueError("Invalid feature dimensions.")

    if features.shape[1] != INPUT_DIM:
        raise ValueError("Expected 512-dimensional features.")

    if len(features) != len(labels):
        raise ValueError("Feature and label counts differ.")

    if not torch.isfinite(features).all():
        raise ValueError("Non-finite features detected.")

    if not torch.isin(
        labels,
        torch.tensor([0, 1])
    ).all():
        raise ValueError("Unexpected class labels.")

    return features, labels


# =====================================================
# EVALUATION
# =====================================================

def evaluate(model, loader, criterion):

    model.eval()

    total_loss = 0.0
    all_labels = []
    all_predictions = []
    all_probabilities = []

    with torch.inference_mode():

        for features, labels in loader:

            features = features.to(DEVICE)
            labels = labels.to(DEVICE)

            logits = model(features)

            loss = criterion(logits, labels)

            probabilities = torch.softmax(
                logits,
                dim=1
            )

            predictions = torch.argmax(
                probabilities,
                dim=1
            )

            total_loss += (
                loss.item() * len(labels)
            )

            all_labels.extend(
                labels.cpu().tolist()
            )

            all_predictions.extend(
                predictions.cpu().tolist()
            )

            all_probabilities.extend(
                probabilities[:, 1].cpu().tolist()
            )

    average_loss = total_loss / len(loader.dataset)

    accuracy = accuracy_score(
        all_labels,
        all_predictions
    )

    precision = precision_score(
        all_labels,
        all_predictions,
        zero_division=0
    )

    recall = recall_score(
        all_labels,
        all_predictions,
        zero_division=0
    )

    f1 = f1_score(
        all_labels,
        all_predictions,
        zero_division=0
    )

    auc = roc_auc_score(
        all_labels,
        all_probabilities
    )

    matrix = confusion_matrix(
        all_labels,
        all_predictions,
        labels=[0, 1]
    )

    return {
        "loss": float(average_loss),
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "auroc": float(auc),
        "confusion_matrix": matrix.tolist()
    }


# =====================================================
# TRAINING
# =====================================================

def main():

    print("=" * 65)
    print("BIOMEDCLIP PNEUMONIA CLASSIFIER TRAINING")
    print("=" * 65)

    print("\nLoading saved features...")

    train_features, train_labels = load_features(
        TRAIN_FILE
    )

    val_features, val_labels = load_features(
        VALIDATION_FILE
    )

    print("Training features:", train_features.shape)
    print("Validation features:", val_features.shape)

    print("\nTraining class distribution:")
    print(
        "NORMAL:",
        int((train_labels == 0).sum())
    )
    print(
        "PNEUMONIA:",
        int((train_labels == 1).sum())
    )

    train_dataset = TensorDataset(
        train_features,
        train_labels
    )

    val_dataset = TensorDataset(
        val_features,
        val_labels
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    model = BioMedCLIPClassifier().to(DEVICE)

    # Class weights compensate for imbalance.
    class_counts = torch.bincount(
        train_labels,
        minlength=NUM_CLASSES
    ).float()

    if (class_counts == 0).any():
        raise ValueError("A training class is missing.")

    class_weights = (
        len(train_labels)
        / (NUM_CLASSES * class_counts)
    )

    criterion = nn.CrossEntropyLoss(
        weight=class_weights.to(DEVICE)
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    best_auc = -1.0
    best_epoch = 0
    patience_counter = 0

    print("\nClass weights:", class_weights.tolist())
    print("\nStarting training...\n")

    for epoch in range(1, EPOCHS + 1):

        model.train()

        running_loss = 0.0

        for features, labels in train_loader:

            features = features.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()

            logits = model(features)

            loss = criterion(
                logits,
                labels
            )

            loss.backward()

            optimizer.step()

            running_loss += (
                loss.item() * len(labels)
            )

        train_loss = (
            running_loss / len(train_dataset)
        )

        metrics = evaluate(
            model,
            val_loader,
            criterion
        )

        print(
            f"Epoch {epoch:03d}/{EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {metrics['loss']:.4f} | "
            f"Accuracy: {metrics['accuracy']:.4f} | "
            f"F1: {metrics['f1']:.4f} | "
            f"AUROC: {metrics['auroc']:.4f}"
        )

        if metrics["auroc"] > best_auc + 1e-6:

            best_auc = metrics["auroc"]
            best_epoch = epoch
            patience_counter = 0

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch,
                    "validation_metrics": metrics,
                    "input_dim": INPUT_DIM,
                    "hidden_dim": HIDDEN_DIM,
                    "num_classes": NUM_CLASSES,
                    "class_names": [
                        "NORMAL",
                        "PNEUMONIA"
                    ]
                },
                BEST_MODEL_FILE
            )

            print("  Best model saved.")

        else:

            patience_counter += 1

        if patience_counter >= PATIENCE:

            print("\nEarly stopping triggered.")
            break

    print("\n" + "=" * 65)
    print("TRAINING COMPLETED")
    print("=" * 65)

    print("Best epoch:", best_epoch)
    print("Best validation AUROC:", round(best_auc, 6))

    # Reload the best model before final validation.
    checkpoint = torch.load(
        BEST_MODEL_FILE,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    final_metrics = evaluate(
        model,
        val_loader,
        criterion
    )

    print("\nBEST VALIDATION METRICS")
    print("-" * 45)

    for key in [
        "accuracy",
        "precision",
        "recall",
        "f1",
        "auroc"
    ]:

        print(
            f"{key.upper():12s}: "
            f"{final_metrics[key]:.4f}"
        )

    print("\nConfusion matrix:")
    print(
        np.array(
            final_metrics["confusion_matrix"]
        )
    )

    # Detailed report for the saved best checkpoint.
    model.eval()

    all_true = []
    all_pred = []

    with torch.inference_mode():

        for features, labels in val_loader:

            logits = model(features.to(DEVICE))

            predictions = logits.argmax(dim=1)

            all_true.extend(labels.tolist())
            all_pred.extend(predictions.cpu().tolist())

    print("\nClassification report:")

    print(
        classification_report(
            all_true,
            all_pred,
            labels=[0, 1],
            target_names=[
                "NORMAL",
                "PNEUMONIA"
            ],
            zero_division=0
        )
    )

    results = {
        "model": "BioMedCLIP frozen image encoder + MLP",
        "best_epoch": best_epoch,
        "training_samples": len(train_dataset),
        "validation_samples": len(val_dataset),
        "validation_metrics": final_metrics,
        "checkpoint": str(BEST_MODEL_FILE)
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

    print("\nModel saved:", BEST_MODEL_FILE)
    print("Results saved:", RESULT_FILE)

    print("\nCalibration and test data were not used.")


if __name__ == "__main__":
    main()
