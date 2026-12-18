
from pathlib import Path
from collections import Counter
import pandas as pd
import xml.etree.ElementTree as ET


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

METADATA = (
    ROOT
    / "dataset"
    / "IU_Chest_XRay"
    / "processed"
    / "metadata.csv"
)

IMAGE_DIR = ROOT / "dataset" / "IU_Chest_XRay" / "images"

REPORT_DIR = (
    ROOT
    / "dataset"
    / "IU_Chest_XRay"
    / "reports"
    / "ecgen-radiology"
)


# ============================================================
# MAIN AUDIT
# ============================================================

def main():

    print("\n============================================")
    print("       MEDICAL DATASET METADATA AUDIT")
    print("============================================")

    if not METADATA.exists():
        print("\nERROR: metadata.csv not found:")
        print(METADATA)
        return

    df = pd.read_csv(METADATA).fillna("")

    required_columns = [
        "image_path",
        "image_filename",
        "report_id",
        "split",
        "impression",
        "parent_image_id"
    ]

    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        print("\nERROR: Missing metadata columns:")
        print(missing_columns)
        print("Available columns:", list(df.columns))
        return

    print("\n========== BASIC METADATA ==========")

    print("Total records:", len(df))
    print("Unique image paths:", df["image_path"].nunique())
    print("Unique filenames:", df["image_filename"].nunique())
    print("Unique report IDs:", df["report_id"].nunique())

    print("\n========== DUPLICATE IMAGE PATHS ==========")

    duplicate_paths = df[
        df.duplicated("image_path", keep=False)
    ]

    print("Duplicate path records:", len(duplicate_paths))

    if not duplicate_paths.empty:
        print(
            duplicate_paths[
                ["image_path", "report_id", "split"]
            ].head(30).to_string(index=False)
        )
    else:
        print("No duplicate image paths found.")

    print("\n========== DUPLICATE FILENAMES ==========")

    duplicate_names = df[
        df.duplicated("image_filename", keep=False)
    ]

    print("Duplicate filename records:", len(duplicate_names))

    if not duplicate_names.empty:
        print(
            duplicate_names[
                ["image_filename", "image_path", "report_id"]
            ].head(30).to_string(index=False)
        )
    else:
        print("No duplicate filenames found.")

    print("\n========== REPORT SPLIT CHECK ==========")

    report_splits = (
        df.groupby("report_id")["split"].nunique()
    )

    multi_split_reports = report_splits[report_splits > 1]

    print(
        "Reports appearing in multiple splits:",
        len(multi_split_reports)
    )

    if len(multi_split_reports) > 0:
        print(multi_split_reports.head(20).to_string())

    print("\n========== IMPRESSION DISTRIBUTION ==========")

    df["normalized_impression"] = (
        df["impression"]
        .astype(str)
        .str.lower()
        .str.strip()
    )

    print(
        "Unique impressions:",
        df["normalized_impression"].nunique()
    )

    print("\nMost frequent impressions:")

    print(
        df["normalized_impression"]
        .value_counts()
        .head(15)
        .to_string()
    )

    print("\n========== XML IMAGE ASSOCIATION CHECK ==========")

    xml_checked = 0
    missing_parent_ids = 0
    xml_parent_ids = []

    if REPORT_DIR.exists():

        for xml_file in REPORT_DIR.rglob("*.xml"):

            try:
                root = ET.parse(xml_file).getroot()

            except ET.ParseError:
                print("Invalid XML:", xml_file.name)
                continue

            report_element = root.find(".//uId")

            report_id = (
                report_element.attrib.get("id", "").strip()
                if report_element is not None
                else xml_file.stem
            )

            for element in root.findall(".//parentImage"):

                parent_id = element.attrib.get("id", "").strip()

                if parent_id:

                    xml_parent_ids.append(
                        (parent_id, report_id)
                    )

                    xml_checked += 1

        metadata_ids = set(
            df["parent_image_id"].astype(str)
        )

        missing_parent_ids = sum(
            1
            for parent_id, _ in xml_parent_ids
            if parent_id not in metadata_ids
        )

        parent_counts = Counter(
            parent_id
            for parent_id, _ in xml_parent_ids
        )

        duplicate_parent_ids = sum(
            1 for count in parent_counts.values()
            if count > 1
        )

        print("XML parent image identifiers:", xml_checked)

        print(
            "Identifiers absent from metadata:",
            missing_parent_ids
        )

        print(
            "Identifiers repeated in XML:",
            duplicate_parent_ids
        )

    else:
        print("WARNING: XML report directory not found:")
        print(REPORT_DIR)

    print("\n========== IMAGE FILE CHECK ==========")

    missing_images = []

    for image_path in df["image_path"]:

        if not image_path:
            missing_images.append(image_path)
            continue

        path = Path(str(image_path))

        if not path.is_absolute():
            path = ROOT / path

        if not path.exists():
            missing_images.append(str(image_path))

    print("Missing image files:", len(missing_images))

    if missing_images:
        print("First 20 missing image paths:")
        for path in missing_images[:20]:
            print(path)

    print("\n========== SPLIT SUMMARY ==========")

    split_summary = df.groupby("split").agg(
        images=("image_path", "count"),
        reports=("report_id", "nunique"),
        impressions=("normalized_impression", "nunique")
    )

    print(split_summary.to_string())

    print("\n============================================")
    print("             AUDIT COMPLETE")
    print("============================================")


if __name__ == "__main__":
    main()
