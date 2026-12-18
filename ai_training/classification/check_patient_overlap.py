
import re
from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[2]

CSV_FILE = (
    BASE_DIR
    / "ai_training"
    / "classification"
    / "processed"
    / "classification_metadata.csv"
)

df = pd.read_csv(CSV_FILE)


def get_patient_id(filename):

    name = str(filename).lower()

    # Pneumonia filenames:
    # person1481_bacteria_3863.jpeg
    match = re.match(r"(person\d+)_", name)

    if match:
        return match.group(1)

    # Normal filenames:
    # NORMAL2-IM-0096-0001.jpeg
    match = re.match(
        r"(normal\d*-im-\d+)",
        name
    )

    if match:
        return match.group(1)

    return None


df["patient_id"] = df["image_filename"].apply(
    get_patient_id
)

print("\nPATIENT ID EXTRACTION")
print("-" * 50)

print("Total images:", len(df))
print("Identified:", df["patient_id"].notna().sum())
print("Unidentified:", df["patient_id"].isna().sum())

print("\nPATIENT OVERLAP CHECK")
print("-" * 50)

splits = [
    "train",
    "validation",
    "calibration",
    "test"
]

for i in range(len(splits)):

    for j in range(i + 1, len(splits)):

        split_a = splits[i]
        split_b = splits[j]

        ids_a = set(
            df.loc[
                df["split"] == split_a,
                "patient_id"
            ].dropna()
        )

        ids_b = set(
            df.loc[
                df["split"] == split_b,
                "patient_id"
            ].dropna()
        )

        overlap = ids_a.intersection(ids_b)

        print(
            f"{split_a} vs {split_b}: "
            f"{len(overlap)} overlapping IDs"
        )

        if overlap:
            print(
                "Examples:",
                sorted(overlap)[:10]
            )

print("\nCheck completed.")
print(
    "Filename-derived IDs are provisional "
    "and require verification."
)
