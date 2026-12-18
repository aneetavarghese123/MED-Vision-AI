
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import TensorDataset, DataLoader

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    balanced_accuracy_score
)


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

FEATURE_DIR = BASE_DIR / "features"
CHECKPOINT_DIR = BASE_DIR / "checkpoints"
RESULT_DIR = BASE_DIR / "results"

TRAIN_FILE = FEATURE_DIR / "train_medclip_classification.pt"

VALIDATION_FILE = (
    FEATURE_DIR / "validation_medclip_classification.pt"
)

BEST_CHECKPOINT = (
    CHECKPOINT_DIR / "best_medclip_classifier.pth"
)

LAST_CHECKPOINT = (
    CHECKPOINT_DIR / "last_medclip_classifier.pth"
)

RESULT_FILE = (
    RESULT_DIR / "medclip_classifier_validation.json"
)

HISTORY_FILE = (
    RESULT_DIR / "medclip_classifier_training_history.json"
)

CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cpu")

INPUT_DIM = 512
HIDDEN_DIM_1 = 256
HIDDEN_DIM_2 = 128
NUM_CLASSES = 2

EPOCHS = 100
BATCH_SIZE = 64
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.0001
DROPOUT = 0.3
PATIENCE = 15
SEED = 42

torch.set_num_threads(4)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


# ============================================================
# CLASSIFICATION MODEL
# ============================================================

class MedCLIPClassifier(nn.Module):

    def __init__(self):

        super().__init__()

        self.classifier = nn.Sequential(

            nn.Linear(INPUT_DIM, HIDDEN_DIM_1),

            nn.LayerNorm(HIDDEN_DIM_1),

            nn.ReLU(),

            nn.Dropout(DROPOUT),

            nn.Linear(HIDDEN_DIM_1, HIDDEN_DIM_2),

            nn.LayerNorm(HIDDEN_DIM_2),

            nn.ReLU(),

            nn.Dropout(DROPOUT),

            nn.Linear(HIDDEN_DIM_2, NUM_CLASSES)

        )

    def forward(self, x):

        return self.classifier(x)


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

    features = data["image_features"].float()
    labels = data["labels"].long()

    class_names = data["class_names"]

    if features.ndim != 2 or features.shape[1] != INPUT_DIM:

        raise ValueError("Invalid feature dimensions.")

    if labels.ndim != 1 or len(features) != len(labels):

        raise ValueError("Feature and label mismatch.")

    if not torch.isfinite(features).all():

        raise ValueError("Features contain NaN or infinity.")

    if not torch.all((labels >= 0) & (labels < NUM_CLASSES)):

        raise ValueError("Invalid class labels.")

    if len(class_names) != NUM_CLASSES:

        raise ValueError("Invalid number of classes.")

    print("\nLoaded:", file_path.name)

    print("Feature shape:", features.shape)
    print("Label shape:", labels.shape)
    print("Class names:", class_names)

    for index, name in enumerate(class_names):

        count = (labels == index).sum().item()

        print(f"{name}: {count}")

    return features, labels, data


# ============================================================
# EVALUATION
# ============================================================

def evaluate(
    model,
    loader,
    criterion,
    class_names,
    positive_index
):

    model.eval()

    total_loss = 0.0
    total_samples = 0

    all_labels = []
    all_predictions = []
    all_probabilities = []

    with torch.no_grad():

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

            total_loss += loss.item() * labels.size(0)

            total_samples += labels.size(0)

            all_labels.extend(
                labels.cpu().numpy()
            )

            all_predictions.extend(
                predictions.cpu().numpy()
            )

            all_probabilities.extend(
                probabilities[:, positive_index]
                .cpu()
                .numpy()
            )

    all_labels = np.array(all_labels)
    all_predictions = np.array(all_predictions)
    all_probabilities = np.array(all_probabilities)

    binary_labels = (
        all_labels == positive_index
    ).astype(int)

    binary_predictions = (
        all_predictions == positive_index
    ).astype(int)

    cm = confusion_matrix(
        binary_labels,
        binary_predictions,
        labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()

    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0
        else 0.0
    )

    metrics = {

        "loss": total_loss / total_samples,

        "accuracy": float(
            accuracy_score(
                all_labels,
                all_predictions
            )
        ),

        "balanced_accuracy": float(
            balanced_accuracy_score(
                all_labels,
                all_predictions
            )
        ),

        "precision": float(
            precision_score(
                binary_labels,
                binary_predictions,
                zero_division=0
            )
        ),

        "recall": float(
            recall_score(
                binary_labels,
                binary_predictions,
                zero_division=0
            )
        ),

        "specificity": float(specificity),

        "f1_score": float(
            f1_score(
                binary_labels,
                binary_predictions,
                zero_division=0
            )
        ),

        "auroc": float(
            roc_auc_score(
                binary_labels,
                all_probabilities
            )
        ),

        "confusion_matrix": cm.tolist(),

        "classification_report": classification_report(
            all_labels,
            all_predictions,
            labels=list(range(NUM_CLASSES)),
            target_names=class_names,
            output_dict=True,
            zero_division=0
        )

    }

    return metrics


# ============================================================
# MAIN TRAINING
# ============================================================

def main():

    start_time = time.time()

    print("=" * 60)
    print("MEDCLIP CLASSIFIER TRAINING")
    print("=" * 60)

    print("Device:", DEVICE)
    print("Input dimension:", INPUT_DIM)
    print("Epochs:", EPOCHS)
    print("Batch size:", BATCH_SIZE)
    print("Learning rate:", LEARNING_RATE)

    # --------------------------------------------------------
    # LOAD TRAINING AND VALIDATION FEATURES
    # --------------------------------------------------------

    train_features, train_labels, train_data = load_features(
        TRAIN_FILE
    )

    val_features, val_labels, val_data = load_features(
        VALIDATION_FILE
    )

    class_names = train_data["class_names"]

    if class_names != val_data["class_names"]:

        raise ValueError(
            "Training and validation class names do not match."
        )

    normalized_names = [
        str(name).strip().upper()
        for name in class_names
    ]

    if set(normalized_names) != {"NORMAL", "PNEUMONIA"}:

        raise ValueError(
            f"Unexpected class names: {class_names}"
        )

    positive_index = normalized_names.index("PNEUMONIA")

    print("\nPositive class: PNEUMONIA")
    print("Positive class index:", positive_index)

    # --------------------------------------------------------
    # PATIENT LEAKAGE CHECK
    # --------------------------------------------------------

    train_patients = set(train_data["patient_ids"])
    val_patients = set(val_data["patient_ids"])

    patient_overlap = train_patients.intersection(
        val_patients
    )

    print("\nPatient leakage check")
    print("Training patients:", len(train_patients))
    print("Validation patients:", len(val_patients))
    print("Overlapping patients:", len(patient_overlap))

    if patient_overlap:

        raise ValueError(
            "Patient overlap detected between "
            "training and validation datasets."
        )

    # --------------------------------------------------------
    # CREATE DATA LOADERS
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # CLASS WEIGHTS
    # --------------------------------------------------------

    class_counts = torch.bincount(
        train_labels,
        minlength=NUM_CLASSES
    ).float()

    if torch.any(class_counts == 0):

        raise ValueError(
            "Training dataset is missing a class."
        )

    if len(torch.unique(val_labels)) != NUM_CLASSES:

        raise ValueError(
            "Validation dataset is missing a class."
        )

    class_weights = (
        len(train_labels)
        / (NUM_CLASSES * class_counts)
    )

    print("\nClass weights:")

    for index, name in enumerate(class_names):

        print(
            name,
            round(class_weights[index].item(), 6)
        )

    # --------------------------------------------------------
    # INITIALIZE MODEL
    # --------------------------------------------------------

    model = MedCLIPClassifier().to(DEVICE)

    criterion = nn.CrossEntropyLoss(
        weight=class_weights.to(DEVICE)
    )

    validation_criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=5,
        min_lr=0.000001
    )

    print("\nClassifier architecture:")
    print(model)

    total_parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print("Trainable parameters:", total_parameters)

    # --------------------------------------------------------
    # TRAINING LOOP
    # --------------------------------------------------------

    best_auroc = -1.0
    best_epoch = 0

    patience_counter = 0

    history = []

    print("\n" + "=" * 60)
    print("STARTING TRAINING")
    print("=" * 60)

    for epoch in range(1, EPOCHS + 1):

        model.train()

        running_loss = 0.0
        correct = 0
        total = 0

        for features, labels in train_loader:

            features = features.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()

            logits = model(features)

            loss = criterion(logits, labels)

            loss.backward()

            optimizer.step()

            predictions = torch.argmax(
                logits,
                dim=1
            )

            running_loss += (
                loss.item() * labels.size(0)
            )

            correct += (
                predictions == labels
            ).sum().item()

            total += labels.size(0)

        train_loss = running_loss / total
        train_accuracy = correct / total

        # ----------------------------------------------------
        # VALIDATION
        # ----------------------------------------------------

        val_metrics = evaluate(
            model,
            val_loader,
            validation_criterion,
            class_names,
            positive_index
        )

        val_auroc = val_metrics["auroc"]

        scheduler.step(val_auroc)

        current_lr = optimizer.param_groups[0]["lr"]

        epoch_result = {

            "epoch": epoch,

            "train_loss": train_loss,

            "train_accuracy": train_accuracy,

            "validation_loss": val_metrics["loss"],

            "validation_accuracy": val_metrics["accuracy"],

            "validation_precision": val_metrics["precision"],

            "validation_recall": val_metrics["recall"],

            "validation_f1": val_metrics["f1_score"],

            "validation_auroc": val_auroc,

            "learning_rate": current_lr

        }

        history.append(epoch_result)

        print(
            f"Epoch [{epoch:03d}/{EPOCHS}] | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_accuracy * 100:.2f}% | "
            f"Val Acc: "
            f"{val_metrics['accuracy'] * 100:.2f}% | "
            f"F1: "
            f"{val_metrics['f1_score'] * 100:.2f}% | "
            f"AUROC: {val_auroc * 100:.2f}%"
        )

        # ----------------------------------------------------
        # SAVE CHECKPOINT
        # ----------------------------------------------------

        checkpoint = {

            "epoch": epoch,

            "model_state_dict": model.state_dict(),

            "optimizer_state_dict": optimizer.state_dict(),

            "scheduler_state_dict": scheduler.state_dict(),

            "input_dim": INPUT_DIM,

            "hidden_dim_1": HIDDEN_DIM_1,

            "hidden_dim_2": HIDDEN_DIM_2,

            "num_classes": NUM_CLASSES,

            "dropout": DROPOUT,

            "class_names": class_names,

            "positive_class_index": positive_index,

            "class_weights": class_weights,

            "model_name": train_data["model_name"],

            "preprocessing": train_data["preprocessing"],

            "validation_metrics": val_metrics

        }

        torch.save(
            checkpoint,
            LAST_CHECKPOINT
        )

        if val_auroc > best_auroc + 1e-6:

            best_auroc = val_auroc
            best_epoch = epoch

            patience_counter = 0

            torch.save(
                checkpoint,
                BEST_CHECKPOINT
            )

            print(
                "  Best MedCLIP classifier saved."
            )

        else:

            patience_counter += 1

            print(
                f"  Early stopping counter: "
                f"{patience_counter}/{PATIENCE}"
            )

        with open(
            HISTORY_FILE,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                history,
                file,
                indent=4
            )

        if patience_counter >= PATIENCE:

            print("\nEarly stopping activated.")

            break

    # --------------------------------------------------------
    # LOAD BEST CLASSIFIER
    # --------------------------------------------------------

    print("\nLoading best MedCLIP classifier...")

    best_checkpoint = torch.load(
        BEST_CHECKPOINT,
        map_location=DEVICE,
        weights_only=False
    )

    model.load_state_dict(
        best_checkpoint["model_state_dict"]
    )

    final_metrics = evaluate(
        model,
        val_loader,
        validation_criterion,
        class_names,
        positive_index
    )

    execution_time = (
        time.time() - start_time
    ) / 60

    # --------------------------------------------------------
    # SAVE FINAL VALIDATION RESULTS
    # --------------------------------------------------------

    final_results = {

        "model": "MedCLIP + MLP Classifier",

        "best_epoch": best_epoch,

        "training_samples": len(train_labels),

        "validation_samples": len(val_labels),

        "feature_dimension": INPUT_DIM,

        "class_names": class_names,

        "positive_class": "PNEUMONIA",

        "execution_time_minutes": execution_time,

        "validation_metrics": final_metrics

    }

    with open(
        RESULT_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            final_results,
            file,
            indent=4
        )

    # --------------------------------------------------------
    # PRINT FINAL RESULTS
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("FINAL MEDCLIP VALIDATION RESULTS")
    print("=" * 60)

    print("Best epoch:", best_epoch)

    print(
        f"Accuracy: "
        f"{final_metrics['accuracy'] * 100:.4f}%"
    )

    print(
        f"Balanced Accuracy: "
        f"{final_metrics['balanced_accuracy'] * 100:.4f}%"
    )

    print(
        f"Precision: "
        f"{final_metrics['precision'] * 100:.4f}%"
    )

    print(
        f"Recall (Sensitivity): "
        f"{final_metrics['recall'] * 100:.4f}%"
    )

    print(
        f"Specificity: "
        f"{final_metrics['specificity'] * 100:.4f}%"
    )

    print(
        f"F1 Score: "
        f"{final_metrics['f1_score'] * 100:.4f}%"
    )

    print(
        f"AUROC: "
        f"{final_metrics['auroc'] * 100:.4f}%"
    )

    print("\nConfusion Matrix:")
    print("Rows: Actual NORMAL, PNEUMONIA")
    print("Columns: Predicted NORMAL, PNEUMONIA")

    print(
        np.array(final_metrics["confusion_matrix"])
    )

    print("\nExecution time:")

    print(
        f"{execution_time:.2f} minutes"
    )

    print("\nBest checkpoint:")
    print(BEST_CHECKPOINT)

    print("\nLast checkpoint:")
    print(LAST_CHECKPOINT)

    print("\nValidation results:")
    print(RESULT_FILE)

    print("\nTraining history:")
    print(HISTORY_FILE)

    print("\n" + "=" * 60)
    print("MEDCLIP CLASSIFIER TRAINING COMPLETED")
    print("=" * 60)


if __name__ == "__main__":

    main()
