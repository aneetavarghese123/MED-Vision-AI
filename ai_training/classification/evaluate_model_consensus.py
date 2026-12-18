import json
import csv
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

INPUT_DIR = BASE_DIR / "results" / "framework_probabilities"

OUTPUT_DIR = BASE_DIR / "results" / "model_consensus"

GRAPH_DIR = OUTPUT_DIR / "graphs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
GRAPH_DIR.mkdir(parents=True, exist_ok=True)


MODELS = {
    "biomedclip": "BioMedCLIP",
    "medclip": "Matched MedCLIP",
    "resnet50": "ResNet50",
    "densenet121": "DenseNet121"
}


COLORS = [
    "#2563eb",
    "#059669",
    "#ea580c",
    "#9333ea"
]


# ============================================================
# LOAD AND VERIFY MODEL PROBABILITIES
# ============================================================

def load_probabilities():

    all_probabilities = []

    reference_labels = None
    reference_ids = None

    for model_key, model_name in MODELS.items():

        path = INPUT_DIR / f"{model_key}_probabilities.npz"

        if not path.exists():
            raise FileNotFoundError(f"Missing file: {path}")

        with np.load(path, allow_pickle=False) as data:

            probabilities = data["test_probabilities"]
            labels = data["test_labels"]
            image_ids = data["test_ids"]
            class_names = data["class_names"]

        if list(class_names) != ["NORMAL", "PNEUMONIA"]:
            raise ValueError("Class ordering mismatch.")

        if probabilities.shape != (618, 2):
            raise ValueError("Unexpected probability shape.")

        if labels.shape != (618,):
            raise ValueError("Unexpected label shape.")

        if not np.isin(labels, [0, 1]).all():
            raise ValueError("Invalid class labels.")

        if image_ids.shape != (618,):
            raise ValueError("Unexpected image ID shape.")

        if len(np.unique(image_ids)) != 618:
            raise ValueError("Duplicate image IDs found.")

        if not np.isfinite(probabilities).all():
            raise ValueError("Invalid probabilities.")

        if np.any(probabilities < 0):
            raise ValueError("Negative probabilities found.")

        if np.any(probabilities > 1):
            raise ValueError("Probability greater than one.")

        if not np.allclose(probabilities.sum(axis=1), 1.0):
            raise ValueError("Probabilities do not sum to one.")

        if reference_labels is None:

            reference_labels = labels
            reference_ids = image_ids

        else:

            if not np.array_equal(reference_labels, labels):
                raise ValueError("Label alignment mismatch.")

            if not np.array_equal(reference_ids, image_ids):
                raise ValueError("Image alignment mismatch.")

        all_probabilities.append(probabilities)

        print(
            model_name,
            "verified:",
            probabilities.shape
        )

    return (
        np.stack(all_probabilities),
        reference_labels,
        reference_ids
    )


# ============================================================
# SAVE GRAPH FUNCTION
# ============================================================

def save_graph(filename):

    plt.tight_layout()

    plt.savefig(
        GRAPH_DIR / filename,
        dpi=300,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close()

    print("Graph saved:", filename)


# ============================================================
# MAIN CONSENSUS EVALUATION
# ============================================================

def main():

    print("=" * 70)
    print("MEDICAL VISION LANGUAGE MODEL CONSENSUS EVALUATION")
    print("=" * 70)

    probabilities, labels, image_ids = load_probabilities()

    names = list(MODELS.values())

    predictions = probabilities.argmax(axis=2)

    model_count = len(names)

    sample_count = len(labels)

    print("\nTotal models:", model_count)
    print("Total test images:", sample_count)


    # ========================================================
    # INDIVIDUAL MODEL ACCURACY
    # ========================================================

    individual_accuracy = (
        predictions == labels[None, :]
    ).mean(axis=1) * 100


    # ========================================================
    # PAIRWISE MODEL AGREEMENT
    # ========================================================

    agreement_matrix = np.zeros(
        (model_count, model_count)
    )

    for i in range(model_count):

        for j in range(model_count):

            agreement_matrix[i, j] = (
                predictions[i] == predictions[j]
            ).mean() * 100


    # ========================================================
    # MODEL CONSENSUS VOTING
    # ========================================================

    pneumonia_votes = (
        predictions == 1
    ).sum(axis=0)

    normal_votes = model_count - pneumonia_votes

    maximum_votes = np.maximum(
        normal_votes,
        pneumonia_votes
    )

    agreement_percentage = (
        maximum_votes / model_count
    ) * 100

    unanimous = maximum_votes == 4

    majority = maximum_votes == 3

    tied = maximum_votes == 2

    unanimous_count = int(unanimous.sum())

    majority_count = int(majority.sum())

    tied_count = int(tied.sum())

    mean_agreement = float(
        agreement_percentage.mean()
    )


    # ========================================================
    # HARD MAJORITY VOTING
    # ========================================================

    majority_predictions = (
        pneumonia_votes > normal_votes
    ).astype(int)

    non_tied = ~tied

    majority_accuracy = None

    if non_tied.any():

        majority_accuracy = float(
            (
                majority_predictions[non_tied]
                == labels[non_tied]
            ).mean() * 100
        )

    decision_rate = float(
        non_tied.mean() * 100
    )


    # ========================================================
    # SOFT VOTING
    # ========================================================

    mean_probabilities = probabilities.mean(axis=0)

    soft_predictions = mean_probabilities.argmax(axis=1)

    soft_accuracy = float(
        (soft_predictions == labels).mean() * 100
    )


    # ========================================================
    # GRAPH 1: PAIRWISE CONSENSUS HEATMAP
    # ========================================================

    plt.figure(figsize=(10, 8))

    plt.imshow(
        agreement_matrix,
        cmap="YlGnBu",
        vmin=0,
        vmax=100
    )

    plt.colorbar(
        label="Model Agreement (%)"
    )

    plt.xticks(
        range(model_count),
        names,
        rotation=25,
        ha="right"
    )

    plt.yticks(
        range(model_count),
        names
    )

    for i in range(model_count):

        for j in range(model_count):

            value = agreement_matrix[i, j]

            plt.text(
                j,
                i,
                f"{value:.2f}%",
                ha="center",
                va="center",
                color="white" if value > 70 else "black",
                fontweight="bold",
                fontsize=12
            )

    plt.title(
        "Pairwise Classification Model Consensus",
        fontsize=16,
        fontweight="bold",
        pad=20
    )

    save_graph("01_consensus_heatmap.png")


    # ========================================================
    # GRAPH 2: CONSENSUS DISTRIBUTION
    # ========================================================

    categories = [
        "Unanimous (4/4)",
        "Majority (3/4)",
        "Tie (2/4)"
    ]

    counts = [
        unanimous_count,
        majority_count,
        tied_count
    ]

    plt.figure(figsize=(10, 6))

    bars = plt.bar(
        categories,
        counts,
        color=[
            "#059669",
            "#2563eb",
            "#dc2626"
        ],
        width=0.55
    )

    for bar, count in zip(bars, counts):

        percentage = count / sample_count * 100

        plt.text(
            bar.get_x() + bar.get_width() / 2,
            count + sample_count * 0.01,
            f"{count}\n({percentage:.2f}%)",
            ha="center",
            fontweight="bold"
        )

    plt.ylim(0, sample_count * 1.15)

    plt.ylabel("Number of Test Images")

    plt.xlabel("Consensus Category")

    plt.title(
        "Classification Model Consensus Distribution",
        fontsize=15,
        fontweight="bold"
    )

    plt.grid(axis="y", alpha=0.2)

    save_graph("02_consensus_distribution.png")


    # ========================================================
    # GRAPH 3: CONSENSUS THRESHOLD LINE GRAPH
    # ========================================================

    thresholds = [50, 75, 100]

    agreement_rates = [

        float(
            (agreement_percentage >= threshold).mean()
            * 100
        )

        for threshold in thresholds

    ]

    plt.figure(figsize=(10, 6))

    plt.plot(
        thresholds,
        agreement_rates,
        marker="o",
        linewidth=3,
        markersize=10,
        color="#059669",
        label="Model Consensus"
    )

    for x, y in zip(thresholds, agreement_rates):

        plt.annotate(
            f"{y:.2f}%",
            (x, y),
            textcoords="offset points",
            xytext=(0, 12),
            ha="center",
            fontweight="bold"
        )

    plt.xticks(
        thresholds,
        ["50% (2/4)", "75% (3/4)", "100% (4/4)"]
    )

    plt.ylim(0, 110)

    plt.xlabel("Minimum Model Agreement")

    plt.ylabel("Percentage of Test Images (%)")

    plt.title(
        "Model Consensus Threshold Analysis",
        fontsize=15,
        fontweight="bold"
    )

    plt.legend()

    plt.grid(alpha=0.25)

    save_graph("03_consensus_line_graph.png")


    # ========================================================
    # GRAPH 4: INDIVIDUAL VS SOFT VOTING ACCURACY
    # ========================================================

    accuracy_names = names + ["Soft Voting"]

    accuracy_values = (
        individual_accuracy.tolist()
        + [soft_accuracy]
    )

    plt.figure(figsize=(12, 7))

    bars = plt.bar(
        accuracy_names,
        accuracy_values,
        color=COLORS + ["#0f766e"],
        width=0.65
    )

    for bar, value in zip(bars, accuracy_values):

        plt.text(
            bar.get_x() + bar.get_width() / 2,
            value + 1,
            f"{value:.2f}%",
            ha="center",
            fontweight="bold"
        )

    plt.ylim(0, 110)

    plt.ylabel("Test Accuracy (%)")

    plt.xlabel("Classification Model")

    plt.xticks(rotation=15)

    plt.title(
        "Individual Models vs Soft Voting Consensus",
        fontsize=16,
        fontweight="bold"
    )

    plt.grid(axis="y", alpha=0.2)

    save_graph("04_consensus_accuracy.png")


    # ========================================================
    # GRAPH 5: MODEL PROBABILITY COMPARISON LINE GRAPH
    # ========================================================

    # Sort test images by mean pneumonia probability.
    # This is not a time-series graph.

    order = np.argsort(
        mean_probabilities[:, 1]
    )

    plt.figure(figsize=(14, 7))

    for i, name in enumerate(names):

        plt.plot(
            probabilities[i, order, 1] * 100,
            label=name,
            color=COLORS[i],
            linewidth=1.4,
            alpha=0.8
        )

    plt.plot(
        mean_probabilities[order, 1] * 100,
        label="Mean Probability",
        color="black",
        linewidth=2.5,
        linestyle="--"
    )

    plt.axhline(
        y=50,
        color="red",
        linestyle=":",
        label="Decision Threshold (50%)"
    )

    plt.xlabel(
        "Test Images Sorted by Mean Pneumonia Probability"
    )

    plt.ylabel("Pneumonia Probability (%)")

    plt.ylim(0, 100)

    plt.title(
        "Classification Model Probability Comparison",
        fontsize=16,
        fontweight="bold"
    )

    plt.legend()

    plt.grid(alpha=0.2)

    save_graph("05_probability_comparison_line.png")


    # ========================================================
    # SAVE CONSENSUS SUMMARY JSON
    # ========================================================

    summary = {

        "evaluation_type": "clean_test_consensus",

        "total_models": model_count,

        "total_test_images": sample_count,

        "individual_accuracy": {

            name: float(accuracy)

            for name, accuracy in zip(
                names,
                individual_accuracy
            )

        },

        "pairwise_agreement": {

            names[i]: {

                names[j]: float(agreement_matrix[i, j])

                for j in range(model_count)

            }

            for i in range(model_count)

        },

        "unanimous_count": unanimous_count,

        "unanimous_percentage": float(
            unanimous.mean() * 100
        ),

        "majority_count": majority_count,

        "majority_percentage": float(
            majority.mean() * 100
        ),

        "tie_count": tied_count,

        "tie_percentage": float(
            tied.mean() * 100
        ),

        "mean_model_agreement": mean_agreement,

        "majority_voting_accuracy_non_tied": majority_accuracy,

        "majority_voting_evaluated_samples": int(
            non_tied.sum()
        ),

        "majority_voting_decision_rate": decision_rate,

        "soft_voting_accuracy": soft_accuracy,

        "consensus_thresholds": thresholds,

        "consensus_threshold_rates": agreement_rates

    }

    with open(
        OUTPUT_DIR / "consensus_summary.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
            allow_nan=False
        )


    # ========================================================
    # SAVE PAIRWISE AGREEMENT CSV
    # ========================================================

    with open(
        OUTPUT_DIR / "pairwise_agreement.csv",
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow(
            ["Model"] + names
        )

        for name, row in zip(
            names,
            agreement_matrix
        ):

            writer.writerow(
                [name] + row.tolist()
            )


    # ========================================================
    # SAVE INDIVIDUAL IMAGE CONSENSUS RESULTS
    # ========================================================

    class_names = [
        "NORMAL",
        "PNEUMONIA"
    ]

    with open(
        OUTPUT_DIR / "image_consensus_results.csv",
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([

            "image_id",

            "actual_label",

            "biomedclip_prediction",

            "medclip_prediction",

            "resnet50_prediction",

            "densenet121_prediction",

            "normal_votes",

            "pneumonia_votes",

            "agreement_percentage",

            "consensus_type",

            "majority_prediction",

            "soft_voting_prediction",

            "mean_normal_probability",

            "mean_pneumonia_probability",

            "soft_voting_correct"

        ])

        for i in range(sample_count):

            if unanimous[i]:

                consensus_type = "Unanimous"

            elif majority[i]:

                consensus_type = "Majority"

            else:

                consensus_type = "Tie"

            if tied[i]:

                majority_label = "UNDECIDED"

            else:

                majority_label = class_names[
                    majority_predictions[i]
                ]

            writer.writerow([

                image_ids[i],

                class_names[labels[i]],

                class_names[predictions[0, i]],

                class_names[predictions[1, i]],

                class_names[predictions[2, i]],

                class_names[predictions[3, i]],

                int(normal_votes[i]),

                int(pneumonia_votes[i]),

                float(agreement_percentage[i]),

                consensus_type,

                majority_label,

                class_names[soft_predictions[i]],

                float(mean_probabilities[i, 0]),

                float(mean_probabilities[i, 1]),

                int(soft_predictions[i] == labels[i])

            ])


    # ========================================================
    # DISPLAY FINAL RESULTS
    # ========================================================

    print("\n" + "=" * 70)
    print("INDIVIDUAL MODEL ACCURACY")
    print("=" * 70)

    for name, accuracy in zip(
        names,
        individual_accuracy
    ):

        print(f"{name}: {accuracy:.2f}%")

    print("\n" + "=" * 70)
    print("MODEL CONSENSUS RESULTS")
    print("=" * 70)

    print("Total test images:", sample_count)

    print(
        f"Unanimous predictions: "
        f"{unanimous_count} "
        f"({unanimous.mean() * 100:.2f}%)"
    )

    print(
        f"Majority predictions: "
        f"{majority_count} "
        f"({majority.mean() * 100:.2f}%)"
    )

    print(
        f"Tied predictions: "
        f"{tied_count} "
        f"({tied.mean() * 100:.2f}%)"
    )

    print(
        f"Mean model agreement: "
        f"{mean_agreement:.2f}%"
    )

    if majority_accuracy is not None:

        print(
            f"Majority voting accuracy "
            f"(non-tied images): "
            f"{majority_accuracy:.2f}%"
        )

    print(
        "Majority voting evaluated samples:",
        int(non_tied.sum())
    )

    print(
        f"Majority voting decision rate: "
        f"{decision_rate:.2f}%"
    )

    print(
        f"Soft voting accuracy: "
        f"{soft_accuracy:.2f}%"
    )

    print("\n" + "=" * 70)
    print("PAIRWISE AGREEMENT MATRIX")
    print("=" * 70)

    for i, name in enumerate(names):

        print("\n", name)

        for j, other_name in enumerate(names):

            print(
                f"  {other_name}: "
                f"{agreement_matrix[i, j]:.2f}%"
            )

    print("\nResults saved to:", OUTPUT_DIR)

    print("Graphs saved to:", GRAPH_DIR)

    print("\n" + "=" * 70)
    print("CONSENSUS EVALUATION COMPLETED SUCCESSFULLY")
    print("=" * 70)


if __name__ == "__main__":

    main()