import json
from pathlib import Path

import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent

RESULT_DIR = BASE_DIR / "results" / "live_inference"

MODELS = [
    "biomedclip",
    "medclip",
    "resnet50",
    "densenet121"
]

CLASS_NAMES = ["NORMAL", "PNEUMONIA"]

CORRUPTIONS = [
    "gaussian_noise",
    "gaussian_blur",
    "brightness",
    "contrast"
]

model_results = {}

rows = []

consensus_rows = []


# ============================================================
# LOAD MODEL RESULTS
# ============================================================

for model_key in MODELS:

    file_path = (
        RESULT_DIR / f"{model_key}_corruption.json"
    )

    if not file_path.exists():

        raise FileNotFoundError(file_path)

    with open(file_path, "r", encoding="utf-8") as file:

        data = json.load(file)

    if data["model_key"] != model_key:

        raise ValueError("Model key mismatch.")

    if len(data["corruptions"]) != 12:

        raise ValueError(
            "Expected 12 corruption conditions."
        )

    expected_conditions = {
        (corruption, severity)
        for corruption in CORRUPTIONS
        for severity in [1, 2, 3]
    }

    actual_conditions = {
        (item["corruption"], item["severity"])
        for item in data["corruptions"]
    }

    if actual_conditions != expected_conditions:

        raise ValueError("Corruption condition mismatch.")

    model_results[model_key] = data

    original = data["original"]

    print("\n" + "=" * 70)

    print("MODEL:", data["model"])

    print(
        "Original prediction:",
        original["predicted_class"]
    )

    print(
        "Original confidence:",
        original["confidence"]
    )

    print("=" * 70)

    for item in data["corruptions"]:

        comparison = item["comparison"]

        rows.append({

            "model": data["model"],

            "corruption": item["corruption"],

            "severity": item["severity"],

            "original_class":
                comparison["original_class"],

            "corrupted_class":
                comparison["corrupted_class"],

            "original_probability":
                comparison["original_class_probability"],

            "corrupted_probability":
                comparison[
                    "corrupted_original_class_probability"
                ],

            "probability_change":
                comparison["probability_change"],

            "probability_drop":
                comparison["probability_drop"],

            "label_changed":
                comparison["label_changed"]

        })


# ============================================================
# CORRUPTION COMPARISON
# ============================================================

df = pd.DataFrame(rows)

print("\nCOMPLETE CORRUPTION COMPARISON")

print(df.to_string(index=False))


# ============================================================
# MODEL-WISE SUMMARY
# ============================================================

summary = df.groupby("model").agg(

    total_conditions=("severity", "count"),

    mean_probability_drop=("probability_drop", "mean"),

    maximum_probability_drop=("probability_drop", "max"),

    label_changes=("label_changed", "sum")

).reset_index()


summary["prediction_stability"] = (

    1 - summary["label_changes"]
    / summary["total_conditions"]

) * 100


print("\n" + "=" * 70)

print("MODEL-WISE CORRUPTION SUMMARY")

print("=" * 70)

print(summary.to_string(index=False))


# ============================================================
# CONSENSUS CALCULATION
# ============================================================

def calculate_consensus(predictions):

    probabilities = np.array([

        prediction["probabilities"]

        for prediction in predictions

    ], dtype=np.float64)

    if probabilities.shape != (4, 2):

        raise ValueError("Invalid probability shape.")

    if not np.isfinite(probabilities).all():

        raise ValueError("Invalid probability values.")

    if np.any(probabilities < 0) or np.any(probabilities > 1):

        raise ValueError("Probabilities outside valid range.")

    if not np.allclose(probabilities.sum(axis=1), 1):

        raise ValueError("Probabilities must sum to one.")

    predicted_indices = probabilities.argmax(axis=1)

    votes = np.bincount(

        predicted_indices,

        minlength=2

    )

    normal_votes = int(votes[0])

    pneumonia_votes = int(votes[1])

    agreement = float(votes.max() / 4 * 100)

    if normal_votes == pneumonia_votes:

        majority_prediction = "UNDECIDED"

        consensus_type = "Tie"

    else:

        majority_prediction = CLASS_NAMES[
            int(votes.argmax())
        ]

        if agreement == 100:

            consensus_type = "Unanimous"

        else:

            consensus_type = "Majority"

    mean_probabilities = probabilities.mean(axis=0)

    return {

        "normal_votes": normal_votes,

        "pneumonia_votes": pneumonia_votes,

        "agreement_percentage": agreement,

        "consensus_type": consensus_type,

        "majority_prediction": majority_prediction,

        "soft_voting_prediction":
            CLASS_NAMES[int(mean_probabilities.argmax())],

        "mean_normal_probability":
            float(mean_probabilities[0] * 100),

        "mean_pneumonia_probability":
            float(mean_probabilities[1] * 100)

    }


# ============================================================
# ORIGINAL IMAGE CONSENSUS
# ============================================================

original_predictions = [

    model_results[model_key]["original"]

    for model_key in MODELS

]

original_consensus = calculate_consensus(
    original_predictions
)

consensus_rows.append({

    "corruption": "clean",

    "severity": 0,

    **original_consensus,

    "agreement_change": 0.0,

    "majority_changed": False

})


# ============================================================
# CORRUPTED IMAGE CONSENSUS
# ============================================================

for corruption in CORRUPTIONS:

    for severity in [1, 2, 3]:

        predictions = []

        for model_key in MODELS:

            data = model_results[model_key]

            condition = next(

                item

                for item in data["corruptions"]

                if item["corruption"] == corruption

                and item["severity"] == severity

            )

            predictions.append(
                condition["prediction"]
            )

        consensus = calculate_consensus(
            predictions
        )

        consensus_rows.append({

            "corruption": corruption,

            "severity": severity,

            **consensus,

            "agreement_change": (

                consensus["agreement_percentage"]

                - original_consensus[
                    "agreement_percentage"
                ]

            ),

            "majority_changed": (

                consensus["majority_prediction"]

                != original_consensus[
                    "majority_prediction"
                ]

            )

        })


# ============================================================
# CONSENSUS RESULTS
# ============================================================

consensus_df = pd.DataFrame(consensus_rows)

print("\n" + "=" * 70)

print("ORIGINAL IMAGE CONSENSUS")

print("=" * 70)

print(json.dumps(original_consensus, indent=4))


print("\n" + "=" * 70)

print("CORRUPTION CONSENSUS COMPARISON")

print("=" * 70)

print(consensus_df.to_string(index=False))


# ============================================================
# SAVE RESULTS
# ============================================================

df.to_csv(

    RESULT_DIR / "live_corruption_comparison.csv",

    index=False

)

summary.to_csv(

    RESULT_DIR / "live_corruption_summary.csv",

    index=False

)

consensus_df.to_csv(

    RESULT_DIR / "live_corruption_consensus.csv",

    index=False

)


print("\n" + "=" * 70)

print("LIVE ANALYSIS COMPLETED")

print("=" * 70)

print("Total models:", len(MODELS))

print("Total corruption evaluations:", len(df))

print("Consensus conditions:", len(consensus_df))

print("Results saved to:", RESULT_DIR)