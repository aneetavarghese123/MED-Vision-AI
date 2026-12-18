
import csv
import random
import re
import xml.etree.ElementTree as ET

from pathlib import Path
from collections import defaultdict


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_ROOT = PROJECT_ROOT / "dataset" / "IU_Chest_XRay"

IMAGE_DIR = DATASET_ROOT / "images"
REPORT_DIR = DATASET_ROOT / "reports" / "ecgen-radiology"
OUTPUT_DIR = DATASET_ROOT / "processed"

RANDOM_SEED = 42


# --------------------------------------------------
# CREATE OUTPUT DIRECTORY
# --------------------------------------------------

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# EXTRACT XML TEXT
# --------------------------------------------------

def get_report_sections(xml_root):

    sections = {
        "comparison": "",
        "indication": "",
        "findings": "",
        "impression": ""
    }

    for element in xml_root.findall(".//AbstractText"):

        label = element.attrib.get("Label", "").strip().lower()

        text = " ".join("".join(element.itertext()).split())

        if label in sections:

            if sections[label]:
                sections[label] += " " + text
            else:
                sections[label] = text

    return sections


# --------------------------------------------------
# GET REPORT IDENTIFIER
# --------------------------------------------------

def get_report_id(xml_root, xml_path):

    uid = xml_root.find(".//uId")

    if uid is not None:

        report_id = uid.attrib.get("id", "").strip()

        if report_id:
            return report_id

    return xml_path.stem


# --------------------------------------------------
# MATCH XML IMAGE IDENTIFIER TO PNG
# --------------------------------------------------

def get_image_filename(parent_image_id, image_index):

    parent_image_id = parent_image_id.strip()

    # Original identifier may look like:
    # CXR1_1_IM-0001-3001

    # Actual filename may look like:
    # CXR1_IM-0001-3001.png

    match = re.match(
        r"^(CXR\d+)_\d+_(IM-.+)$",
        parent_image_id,
        re.IGNORECASE
    )

    candidates = [parent_image_id + ".png"]

    if match:

        corrected_name = (
            match.group(1) + "_" + match.group(2) + ".png"
        )

        candidates.append(corrected_name)

    for candidate in candidates:

        if candidate.lower() in image_index:

            return image_index[candidate.lower()]

    return None


# --------------------------------------------------
# GROUP-BASED DATASET SPLITTING
# --------------------------------------------------

def create_splits(records):

    groups = list(
        set(record["group_id"] for record in records)
    )

    random.seed(RANDOM_SEED)

    random.shuffle(groups)

    total_groups = len(groups)

    train_end = int(total_groups * 0.70)

    validation_end = train_end + int(total_groups * 0.10)

    calibration_end = validation_end + int(total_groups * 0.10)

    train_groups = set(groups[:train_end])

    validation_groups = set(
        groups[train_end:validation_end]
    )

    calibration_groups = set(
        groups[validation_end:calibration_end]
    )

    test_groups = set(
        groups[calibration_end:]
    )

    # Verify that no report group is shared.
    assert train_groups.isdisjoint(validation_groups)
    assert train_groups.isdisjoint(calibration_groups)
    assert train_groups.isdisjoint(test_groups)

    assert validation_groups.isdisjoint(calibration_groups)
    assert validation_groups.isdisjoint(test_groups)

    assert calibration_groups.isdisjoint(test_groups)

    for record in records:

        group_id = record["group_id"]

        if group_id in train_groups:
            record["split"] = "train"

        elif group_id in validation_groups:
            record["split"] = "validation"

        elif group_id in calibration_groups:
            record["split"] = "calibration"

        else:
            record["split"] = "test"

    return records


# --------------------------------------------------
# SAVE CSV
# --------------------------------------------------

def save_csv(records, filename):

    if not records:
        print("No records to save:", filename)
        return

    output_path = OUTPUT_DIR / filename

    fieldnames = list(records[0].keys())

    with open(
        output_path,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()

        writer.writerows(records)

    print("Saved:", output_path)


# --------------------------------------------------
# MAIN PREPROCESSING
# --------------------------------------------------

def main():

    print("\n======================================")
    print("IU CHEST X-RAY PREPROCESSING")
    print("======================================\n")

    if not IMAGE_DIR.exists():
        raise FileNotFoundError(
            f"Image directory not found: {IMAGE_DIR}"
        )

    if not REPORT_DIR.exists():
        raise FileNotFoundError(
            f"Report directory not found: {REPORT_DIR}"
        )

    image_files = list(
        IMAGE_DIR.rglob("*.png")
    )

    xml_files = list(
        REPORT_DIR.rglob("*.xml")
    )

    print("Total PNG images:", len(image_files))
    print("Total XML reports:", len(xml_files))

    if not image_files or not xml_files:
        raise RuntimeError(
            "Images or XML reports are missing."
        )

    # Create a case-insensitive image filename index.
    image_index = {
        image.name.lower(): image
        for image in image_files
    }

    records = []

    unmatched_reports = []

    matched_images = set()

    report_groups = defaultdict(int)

    # --------------------------------------------------
    # PROCESS XML REPORTS
    # --------------------------------------------------

    for index, xml_path in enumerate(xml_files, start=1):

        try:

            tree = ET.parse(xml_path)

            root = tree.getroot()

            report_id = get_report_id(root, xml_path)

            sections = get_report_sections(root)

            parent_images = root.findall(".//parentImage")

            if not parent_images:

                unmatched_reports.append({
                    "report_id": report_id,
                    "xml_path": str(xml_path),
                    "reason": "No parentImage elements"
                })

                continue

            matched_count = 0

            for parent_image in parent_images:

                parent_image_id = parent_image.attrib.get(
                    "id", ""
                )

                if not parent_image_id:
                    continue

                image_path = get_image_filename(
                    parent_image_id,
                    image_index
                )

                if image_path is None:

                    unmatched_reports.append({
                        "report_id": report_id,
                        "xml_path": str(xml_path),
                        "reason": (
                            "Image not found: " + parent_image_id
                        )
                    })

                    continue

                relative_image_path = image_path.relative_to(
                    PROJECT_ROOT
                ).as_posix()

                record = {
                    "image_path": relative_image_path,
                    "image_filename": image_path.name,
                    "report_id": report_id,
                    "study_id": report_id,

                    # No verified patient ID in the inspected XML.
                    "patient_id": "",

                    # All images from one report remain together.
                    "group_id": report_id,

                    "indication": sections["indication"],
                    "comparison": sections["comparison"],
                    "findings": sections["findings"],
                    "impression": sections["impression"],

                    "xml_path": xml_path.relative_to(
                        PROJECT_ROOT
                    ).as_posix(),

                    "parent_image_id": parent_image_id
                }

                records.append(record)

                matched_images.add(image_path.name.lower())

                report_groups[report_id] += 1

                matched_count += 1

            if matched_count == 0:

                unmatched_reports.append({
                    "report_id": report_id,
                    "xml_path": str(xml_path),
                    "reason": "No images matched"
                })

        except ET.ParseError as error:

            unmatched_reports.append({
                "report_id": xml_path.stem,
                "xml_path": str(xml_path),
                "reason": "XML parsing error: " + str(error)
            })

        except Exception as error:

            unmatched_reports.append({
                "report_id": xml_path.stem,
                "xml_path": str(xml_path),
                "reason": "Processing error: " + str(error)
            })

        if index % 500 == 0:

            print(
                f"Processed {index}/{len(xml_files)} XML reports"
            )

    # --------------------------------------------------
    # IDENTIFY UNMATCHED IMAGES
    # --------------------------------------------------

    unmatched_images = []

    for image_path in image_files:

        if image_path.name.lower() not in matched_images:

            unmatched_images.append({
                "image_filename": image_path.name,
                "image_path": image_path.relative_to(
                    PROJECT_ROOT
                ).as_posix()
            })

    # --------------------------------------------------
    # CHECK MATCHING RESULTS
    # --------------------------------------------------

    print("\n======================================")
    print("IMAGE-REPORT MATCHING RESULTS")
    print("======================================")

    print("Total images:", len(image_files))

    print("Total reports:", len(xml_files))

    print("Matched image records:", len(records))

    print("Matched report groups:", len(report_groups))

    print("Unmatched image files:", len(unmatched_images))

    print("Unmatched report entries:", len(unmatched_reports))

    if not records:
        raise RuntimeError(
            "No image-report matches found. Check XML identifiers."
        )

    # --------------------------------------------------
    # CREATE DATASET SPLITS
    # --------------------------------------------------

    records = create_splits(records)

    # --------------------------------------------------
    # SAVE COMPLETE METADATA
    # --------------------------------------------------

    save_csv(records, "metadata.csv")

    # --------------------------------------------------
    # SAVE INDIVIDUAL SPLITS
    # --------------------------------------------------

    split_names = [
        "train",
        "validation",
        "calibration",
        "test"
    ]

    for split_name in split_names:

        split_records = [
            record
            for record in records
            if record["split"] == split_name
        ]

        save_csv(
            split_records,
            split_name + ".csv"
        )

        print(
            f"{split_name.capitalize()} images:",
            len(split_records)
        )

    # --------------------------------------------------
    # SAVE UNMATCHED RECORDS
    # --------------------------------------------------

    if unmatched_images:

        save_csv(
            unmatched_images,
            "unmatched_images.csv"
        )

    if unmatched_reports:

        save_csv(
            unmatched_reports,
            "unmatched_reports.csv"
        )

    # --------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------

    print("\n======================================")
    print("PREPROCESSING COMPLETED")
    print("======================================")

    print("Processed metadata:", len(records))

    print("Output directory:", OUTPUT_DIR)

    print("\nImportant research notes:")

    print(
        "1. Images from the same report stay in one split."
    )

    print(
        "2. Patient-level separation is not verified."
    )

    print(
        "3. Findings and impression are report-derived text."
    )

    print(
        "4. Do not use findings or impression as input clinical text."
    )

    print(
        "5. These report sections are not independently verified diagnoses."
    )

    print("\nPreprocessing finished successfully.")


# --------------------------------------------------
# ENTRY POINT
# --------------------------------------------------

if __name__ == "__main__":

    main()
