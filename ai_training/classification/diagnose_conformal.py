
from pathlib import Path
import math

import numpy as np
import torch
import torch.nn as nn


BASE_DIR = Path(__file__).resolve().parent

FEATURE_FILE = (
    BASE_DIR / "features"
    / "calibration_biomedclip_classification.pt"
)

CHECKPOINT_FILE = (
    BASE_DIR / "checkpoints"
    / "best_biomedclip_classifier.pth"
)


class BioMedCLIPClassifier(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 2)
        )

    def forward(self, x):
        return self.network(x)


def conformal_threshold(scores, alpha):

    n = len(scores)

    k = math.ceil((n + 1) * (1 - alpha))

    if k > n:
        return float("inf")

    return float(np.sort(scores)[k - 1])


def main():

    data = torch.load(
        FEATURE_FILE,
        map_location="cpu",
        weights_only=True
    )

    checkpoint = torch.load(
        CHECKPOINT_FILE,
        map_location="cpu",
        weights_only=True
    )

    model = BioMedCLIPClassifier()

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    features = data["image_features"].float()
    labels = data["labels"].long().numpy()

    with torch.inference_mode():

        logits = model(features)

        probabilities = torch.softmax(
            logits,
            dim=1
        ).numpy()

    scores = 1 - probabilities[
        np.arange(len(labels)),
        labels
    ]

    predictions = probabilities.argmax(axis=1)

    print("=" * 55)
    print("BIOMEDCLIP CONFORMAL CALIBRATION DIAGNOSTICS")
    print("=" * 55)

    print("\nCalibration images:", len(labels))

    print(
        "Calibration accuracy:",
        round(float(np.mean(predictions == labels)), 4)
    )

    for alpha in [0.10, 0.05]:

        threshold = conformal_threshold(
            scores,
            alpha
        )

        # Do not replace empty sets with argmax.
        prediction_sets = (
            (1 - probabilities) <= threshold
        )

        sizes = prediction_sets.sum(axis=1)

        covered = prediction_sets[
            np.arange(len(labels)),
            labels
        ]

        print("\n" + "-" * 45)
        print("Target coverage:", 1 - alpha)
        print("Threshold:", round(threshold, 6))

        print(
            "Calibration coverage:",
            round(float(covered.mean()), 4)
        )

        print(
            "Empty sets:",
            int(np.sum(sizes == 0))
        )

        print(
            "Singleton sets:",
            int(np.sum(sizes == 1))
        )

        print(
            "Two-class sets:",
            int(np.sum(sizes == 2))
        )

        print(
            "Average set size:",
            round(float(sizes.mean()), 4)
        )

        for class_id, class_name in enumerate(
            ["NORMAL", "PNEUMONIA"]
        ):

            mask = labels == class_id

            print(
                class_name + " coverage:",
                round(
                    float(covered[mask].mean()),
                    4
                )
            )


if __name__ == "__main__":
    main()
