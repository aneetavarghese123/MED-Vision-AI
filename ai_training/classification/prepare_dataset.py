
import csv
import hashlib
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, UnidentifiedImageError


# =====================================================
# CONFIGURATION
# =====================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_ROOT = (
    PROJECT_ROOT
    / "dataset"
    / "classification_dataset"
    / "chest_xray"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "ai_training"
    / "classification"
    / "processed"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "classification_metadata.csv"
EXCLUDED_FILE = OUTPUT_DIR / "excluded_development_images.csv"

CLASSES = {
    "NORMAL": 0,
    "PNEUMONIA": 1
}

EXTENSIONS = {".jpg", ".jpeg", ".png"}

VALIDATION_RATIO = 0.15
CALIBRATION_RATIO = 0.15
SEED = 42

FIELDS = [
    "image_path",
    "image_filename",
    "label",
    "class_name",
    "original_split",
    "split",
    "patient_id",
    "sha256"
]


# =====================================================
# GROUP IDENTIFICATION
# =====================================================

def get_patient_id(filename, class_name):

    name = Path(filename).stem.lower()

    if class_name == "PNEUMONIA":

        match = re.match(r"^(person\d+)_", name)

        if match:
            return "pneumonia_" + match.group(1)

    if class_name == "NORMAL":

        # NORMAL2-IM-0096-0001
        match = re.match(
            r"^(normal\d*-im-\d+)(?:-|$)",
            name
        )

        if match:
            return match.group(1)

        # IM-0687-0001
        match = re.match(
            r"^(im-\d+)(?:-|$)",
            name
        )

        if match:
            return "normal_" + match.group(1)

    # Unknown format:
    # Use unique filename as a provisional group.
    return "unknown_" + class_name.lower() + "_" + name


# =====================================================
# FILE HASH
# =====================================================

def calculate_hash(path):

    sha = hashlib.sha256()

    with open(path, "rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):
            sha.update(chunk)

    return sha.hexdigest()


# =====================================================
# LOAD DATASET
# =====================================================

def load_split(split_name):

    records = []

    for class_name, label in CLASSES.items():

        folder = DATASET_ROOT / split_name / class_name

        if not folder.exists():
            raise FileNotFoundError(
                f"Missing folder: {folder}"
            )

        for path in sorted(folder.iterdir()):

            if not path.is_file():
                continue

            if path.suffix.lower() not in EXTENSIONS:
                continue

            try:

                with Image.open(path) as image:
                    image.verify()

                records.append({
                    "image_path": str(path.resolve()),
                    "image_filename": path.name,
                    "label": label,
                    "class_name": class_name,
                    "original_split": split_name,
                    "split": "",
                    "patient_id": get_patient_id(
                        path.name,
                        class_name
                    ),
                    "sha256": calculate_hash(path)
                })

            except (UnidentifiedImageError, OSError):

                print("Invalid image:", path)

    return records


# =====================================================
# REMOVE EXACT DUPLICATES
# =====================================================

def remove_duplicates(records):

    unique = []
    seen = {}
    duplicates = 0

    for record in records:

        digest = record["sha256"]

        if digest in seen:

            if seen[digest]["label"] != record["label"]:
                raise ValueError(
                    "Identical images have conflicting labels: "
                    + record["image_filename"]
                )

            duplicates += 1
            continue

        seen[digest] = record
        unique.append(record)

    print("Exact duplicates removed:", duplicates)

    return unique


# =====================================================
# GROUP-AWARE SPLITTING
# =====================================================

def split_class_groups(records, class_name):

    class_records = [
        row for row in records
        if row["class_name"] == class_name
    ]

    groups = defaultdict(list)

    for row in class_records:
        groups[row["patient_id"]].append(row)

    group_items = list(groups.items())

    rng = random.Random(SEED + CLASSES[class_name])

    rng.shuffle(group_items)

    # Place larger groups first to improve split balance.
    group_items.sort(
        key=lambda item: len(item[1]),
        reverse=True
    )

    total = len(class_records)

    targets = {
        "train": total * (
            1 - VALIDATION_RATIO - CALIBRATION_RATIO
        ),
        "validation": total * VALIDATION_RATIO,
        "calibration": total * CALIBRATION_RATIO
    }

    assignments = {
        "train": [],
        "validation": [],
        "calibration": []
    }

    counts = {
        "train": 0,
        "validation": 0,
        "calibration": 0
    }

    for group_id, images in group_items:

        # Choose the split with the greatest
        # remaining target capacity.
        chosen = max(
            counts,
            key=lambda split: (
                targets[split] - counts[split]
            )
        )

        for image in images:
            image["split"] = chosen

        assignments[chosen].extend(images)

        counts[chosen] += len(images)

    return assignments


# =====================================================
# SAVE CSV
# =====================================================

def save_csv(path, records):

    with open(
        path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=FIELDS
        )

        writer.writeheader()
        writer.writerows(records)


# =====================================================
# LEAKAGE CHECK
# =====================================================

def check_leakage(records):

    splits = [
        "train",
        "validation",
        "calibration",
        "test"
    ]

    print("\nGROUP OVERLAP CHECK")
    print("-" * 55)

    has_overlap = False

    for i in range(len(splits)):

        for j in range(i + 1, len(splits)):

            a = splits[i]
            b = splits[j]

            ids_a = {
                row["patient_id"]
                for row in records
                if row["split"] == a
            }

            ids_b = {
                row["patient_id"]
                for row in records
                if row["split"] == b
            }

            overlap = ids_a & ids_b

            print(
                f"{a} vs {b}: "
                f"{len(overlap)} overlapping groups"
            )

            if overlap:
                has_overlap = True
                print("Examples:", sorted(overlap)[:5])

    hashes = defaultdict(set)

    for row in records:
        hashes[row["sha256"]].add(row["split"])

    duplicate_leakage = sum(
        len(split_set) > 1
        for split_set in hashes.values()
    )

    print("\nExact duplicate leakage:", duplicate_leakage)

    if has_overlap or duplicate_leakage:
        raise ValueError(
            "Split leakage check failed."
        )


# =====================================================
# SUMMARY
# =====================================================

def show_summary(records):

    print("\nFINAL DATASET SUMMARY")
    print("-" * 65)

    for split in [
        "train",
        "validation",
        "calibration",
        "test"
    ]:

        subset = [
            row for row in records
            if row["split"] == split
        ]

        counts = Counter(
            row["class_name"]
            for row in subset
        )

        print(
            f"{split.upper():12s}"
            f"NORMAL: {counts['NORMAL']:5d}  "
            f"PNEUMONIA: {counts['PNEUMONIA']:5d}  "
            f"TOTAL: {len(subset):5d}"
        )

    print("\nTotal usable images:", len(records))


# =====================================================
# MAIN
# =====================================================

def main():

    print("=" * 65)
    print("GROUP-AWARE PNEUMONIA DATASET PREPROCESSING")
    print("=" * 65)

    print("\nLoading original dataset...")

    original_test = load_split("test")
    original_train = load_split("train")
    original_val = load_split("val")

    print("Original train:", len(original_train))
    print("Original val:", len(original_val))
    print("Original test:", len(original_test))

    # Test records are placed first so they are retained
    # when an exact duplicate occurs in development data.
    all_records = (
        original_test
        + original_train
        + original_val
    )

    unique_records = remove_duplicates(all_records)

    test_records = [
        row for row in unique_records
        if row["original_split"] == "test"
    ]

    development_records = [
        row for row in unique_records
        if row["original_split"] != "test"
    ]

    for row in test_records:
        row["split"] = "test"

    # Keep groups that occur in the original test
    # out of development splits.
    test_groups = {
        row["patient_id"]
        for row in test_records
    }

    excluded = [
        row for row in development_records
        if row["patient_id"] in test_groups
    ]

    development_records = [
        row for row in development_records
        if row["patient_id"] not in test_groups
    ]

    for row in excluded:
        row["split"] = "excluded_test_group_overlap"

    print("\nDevelopment images excluded due to")
    print("provisional test-group overlap:", len(excluded))

    print(
        "Remaining development images:",
        len(development_records)
    )

    # Split each class independently while keeping
    # filename-derived groups together.
    final_records = []

    for class_name in CLASSES:

        assignments = split_class_groups(
            development_records,
            class_name
        )

        for split_records in assignments.values():
            final_records.extend(split_records)

    final_records.extend(test_records)

    check_leakage(final_records)

    save_csv(OUTPUT_FILE, final_records)
    save_csv(EXCLUDED_FILE, excluded)

    show_summary(final_records)

    print("\nMetadata saved:", OUTPUT_FILE)
    print("Excluded records saved:", EXCLUDED_FILE)

    print("\nIMPORTANT:")
    print(
        "Patient IDs are inferred from filenames."
    )
    print(
        "Zero group overlap does not prove "
        "verified patient independence."
    )
    print(
        "Original test images remain held out."
    )

    print("\nPREPROCESSING COMPLETED")


if __name__ == "__main__":
    main()
