
import json
import re
import csv
from pathlib import Path

import torch
import torch.nn.functional as F


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

FEATURE_DIR = BASE_DIR / "ai_training" / "features"
RESULT_DIR = BASE_DIR / "ai_training" / "results"

TRAIN_FILE = FEATURE_DIR / "train_biomedclip_features.pt"
TEST_FILE = FEATURE_DIR / "test_biomedclip_features.pt"

JSON_OUTPUT = RESULT_DIR / "final_test_retrieval_results.json"
CSV_OUTPUT = RESULT_DIR / "final_test_retrieval_results.csv"

DEVICE = "cpu"

# Locked using validation results only.
ALPHA_IMAGE = 1.0
ALPHA_TEXT = 0.5
CSLS_K = 20

torch.set_num_threads(4)


# ============================================================
# TEXT NORMALIZATION
# ============================================================

def normalize_impression(value):

    if value is None:
        return ""

    value = str(value).lower().strip()
    value = re.sub(r"\s+", " ", value)

    return value


# ============================================================
# LOAD FEATURES
# ============================================================

def load_features(file_path, expected_split):

    print(f"\nLoading {expected_split} features...")

    if not file_path.exists():
        raise FileNotFoundError(
            f"Feature file not found: {file_path}"
        )

    data = torch.load(
        file_path,
        map_location=DEVICE,
        weights_only=False
    )

    if data.get("split") != expected_split:
        raise ValueError(
            f"Expected {expected_split} features, "
            f"but received {data.get('split')}."
        )

    if data.get("embedding_dimension") != 512:
        raise ValueError("Unexpected embedding dimension.")

    image_features = data["image_features"].float()
    text_features = data["text_features"].float()

    report_ids = [
        str(value) for value in data["report_ids"]
    ]

    impressions = [
        normalize_impression(value)
        for value in data["impressions"]
    ]

    image_filenames = [
        str(value) for value in data["image_filenames"]
    ]

    total = len(report_ids)

    if not (
        len(image_features)
        == len(text_features)
        == len(impressions)
        == len(image_filenames)
        == total
    ):
        raise ValueError(
            "Feature and metadata lengths do not match."
        )

    if total == 0:
        raise ValueError("No feature records found.")

    if not torch.isfinite(image_features).all():
        raise ValueError("Invalid image embeddings.")

    if not torch.isfinite(text_features).all():
        raise ValueError("Invalid text embeddings.")

    image_features = F.normalize(
        image_features,
        p=2,
        dim=1
    )

    text_features = F.normalize(
        text_features,
        p=2,
        dim=1
    )

    print("Image-report pairs:", total)
    print("Unique reports:", len(set(report_ids)))
    print("Unique images:", len(set(image_filenames)))
    print(
        "Empty impressions:",
        sum(not value for value in impressions)
    )

    return {
        "image_features": image_features,
        "text_features": text_features,
        "report_ids": report_ids,
        "impressions": impressions,
        "image_filenames": image_filenames
    }


# ============================================================
# UNIQUE REPORT CANDIDATES
# ============================================================

def get_unique_report_indices(report_ids):

    mapping = {}

    for index, report_id in enumerate(report_ids):

        if report_id not in mapping:
            mapping[report_id] = index

    return list(mapping.values())


def create_unique_report_candidates(
    data,
    text_features=None
):

    if text_features is None:
        text_features = data["text_features"]

    selected_indices = get_unique_report_indices(
        data["report_ids"]
    )

    unique_report_ids = [
        data["report_ids"][index]
        for index in selected_indices
    ]

    unique_report_impressions = [
        data["impressions"][index]
        for index in selected_indices
    ]

    unique_report_text = text_features[
        selected_indices
    ]

    return (
        unique_report_text,
        unique_report_ids,
        unique_report_impressions
    )


# ============================================================
# TRAINING-ONLY CENTERING MEANS
# ============================================================

def calculate_training_means(train_data):

    print(
        "\nCalculating centering means from training data only..."
    )

    # Mean of all training image embeddings.
    image_mean = train_data["image_features"].mean(dim=0)

    # One representative text embedding per training report.
    unique_train_text, _, _ = create_unique_report_candidates(
        train_data
    )

    text_mean = unique_train_text.mean(dim=0)

    print(
        "Training image mean norm:",
        round(image_mean.norm().item(), 6)
    )

    print(
        "Training text mean norm:",
        round(text_mean.norm().item(), 6)
    )

    return image_mean, text_mean


# ============================================================
# INDEPENDENT CENTERING
# ============================================================

def apply_independent_centering(
    image_features,
    text_features,
    image_mean,
    text_mean
):

    centered_images = (
        image_features - ALPHA_IMAGE * image_mean
    )

    centered_texts = (
        text_features - ALPHA_TEXT * text_mean
    )

    centered_images = F.normalize(
        centered_images,
        p=2,
        dim=1
    )

    centered_texts = F.normalize(
        centered_texts,
        p=2,
        dim=1
    )

    return centered_images, centered_texts


# ============================================================
# STRICT AND IMPRESSION-EQUIVALENT POSITIVES
# ============================================================

def build_positive_matrices(
    query_report_ids,
    query_impressions,
    candidate_report_ids,
    candidate_impressions
):

    if len(query_report_ids) != len(query_impressions):
        raise ValueError(
            "Query report IDs and impressions have different lengths."
        )

    if len(candidate_report_ids) != len(candidate_impressions):
        raise ValueError(
            "Candidate report IDs and impressions have different lengths."
        )

    strict_matrix = torch.zeros(
        len(query_report_ids),
        len(candidate_report_ids),
        dtype=torch.bool
    )

    equivalent_matrix = torch.zeros_like(
        strict_matrix
    )

    candidate_report_map = {}
    candidate_impression_map = {}

    for index, report_id in enumerate(candidate_report_ids):

        candidate_report_map.setdefault(
            report_id,
            []
        ).append(index)

    for index, impression in enumerate(candidate_impressions):

        # Empty impressions must not create false equivalent matches.
        if impression:

            candidate_impression_map.setdefault(
                impression,
                []
            ).append(index)

    for query_index in range(len(query_report_ids)):

        query_report_id = query_report_ids[query_index]
        query_impression = query_impressions[query_index]

        report_matches = candidate_report_map.get(
            query_report_id,
            []
        )

        impression_matches = []

        if query_impression:

            impression_matches = candidate_impression_map.get(
                query_impression,
                []
            )

        # Strict report-level matches.
        for candidate_index in report_matches:

            strict_matrix[
                query_index,
                candidate_index
            ] = True

        # Impression-equivalent matches include strict matches.
        all_matches = set(
            report_matches + impression_matches
        )

        for candidate_index in all_matches:

            equivalent_matrix[
                query_index,
                candidate_index
            ] = True

    if not strict_matrix.any(dim=1).all():

        missing = int(
            (~strict_matrix.any(dim=1)).sum().item()
        )

        raise ValueError(
            f"{missing} queries have no strict report match."
        )

    if not equivalent_matrix.any(dim=1).all():

        missing = int(
            (~equivalent_matrix.any(dim=1)).sum().item()
        )

        raise ValueError(
            f"{missing} queries have no impression-equivalent match."
        )

    return strict_matrix, equivalent_matrix


# ============================================================
# CSLS
# ============================================================

def calculate_csls(similarity_matrix, k=20):

    if similarity_matrix.ndim != 2:
        raise ValueError(
            "CSLS expects a two-dimensional similarity matrix."
        )

    if k < 1:
        raise ValueError("CSLS k must be at least 1.")

    k_image = min(
        k,
        similarity_matrix.shape[1]
    )

    k_text = min(
        k,
        similarity_matrix.shape[0]
    )

    # Image-to-nearest-report density.
    image_density = similarity_matrix.topk(
        k_image,
        dim=1
    ).values.mean(dim=1)

    # Report-to-nearest-image density.
    text_density = similarity_matrix.topk(
        k_text,
        dim=0
    ).values.mean(dim=0)

    csls_matrix = (
        2.0 * similarity_matrix
        - image_density.unsqueeze(1)
        - text_density.unsqueeze(0)
    )

    return csls_matrix


# ============================================================
# RETRIEVAL METRICS
# ============================================================

def calculate_metrics(
    similarity_matrix,
    positive_matrix
):

    if similarity_matrix.ndim != 2:
        raise ValueError(
            "Similarity matrix must be two-dimensional."
        )

    if positive_matrix.ndim != 2:
        raise ValueError(
            "Positive matrix must be two-dimensional."
        )

    if similarity_matrix.shape != positive_matrix.shape:

        raise ValueError(
            "Similarity and positive matrix dimensions do not match. "
            f"Similarity: {tuple(similarity_matrix.shape)}, "
            f"Positive: {tuple(positive_matrix.shape)}"
        )

    if not torch.isfinite(similarity_matrix).all():
        raise ValueError(
            "Similarity matrix contains invalid values."
        )

    if not positive_matrix.any(dim=1).all():
        raise ValueError(
            "At least one query has no positive candidate."
        )

    rankings = torch.argsort(
        similarity_matrix,
        dim=1,
        descending=True,
        stable=True
    )

    ranks = []

    for query_index in range(len(rankings)):

        ordered_positives = positive_matrix[
            query_index
        ][rankings[query_index]]

        positions = torch.where(
            ordered_positives
        )[0]

        if len(positions) == 0:
            raise ValueError(
                f"Query {query_index} has no positive match."
            )

        # Rank of the first correct candidate.
        ranks.append(
            int(positions[0].item()) + 1
        )

    total_queries = len(ranks)

    metrics = {}

    for k in [1, 5, 10]:

        recall = sum(
            rank <= k for rank in ranks
        ) / total_queries

        metrics[f"R@{k}"] = round(
            recall * 100,
            4
        )

    metrics["MRR"] = round(
        sum(
            1.0 / rank for rank in ranks
        ) / total_queries,
        6
    )

    sorted_ranks = sorted(ranks)

    metrics["Median_Rank"] = float(
        torch.tensor(
            sorted_ranks,
            dtype=torch.float32
        ).median().item()
    )

    metrics["Mean_Rank"] = round(
        sum(ranks) / total_queries,
        4
    )

    metrics["Total_Queries"] = total_queries

    metrics["Total_Candidates"] = (
        similarity_matrix.shape[1]
    )

    # Candidate hubness: number of queries selecting
    # each candidate as their top-1 result.
    top1_indices = rankings[:, 0]

    top1_counts = torch.bincount(
        top1_indices,
        minlength=similarity_matrix.shape[1]
    )

    metrics["Top1_Hub_Max"] = int(
        top1_counts.max().item()
    )

    metrics["Top1_Hub_Percentage"] = round(
        top1_counts.max().item()
        / total_queries * 100,
        4
    )

    return metrics


# ============================================================
# EVALUATE ONE COSINE-BASED METHOD
# ============================================================

def evaluate_method(
    method_name,
    image_features,
    text_features,
    test_data
):

    print(
        f"\nEvaluating method: {method_name}"
    )

    (
        unique_report_text,
        unique_report_ids,
        unique_report_impressions
    ) = create_unique_report_candidates(
        test_data,
        text_features
    )

    report_ids = test_data["report_ids"]
    impressions = test_data["impressions"]

    # --------------------------------------------------------
    # IMAGE-TO-REPORT
    #
    # 750 image queries x 384 report candidates
    # --------------------------------------------------------

    image_to_report_similarity = (
        image_features @ unique_report_text.T
    )

    i2r_strict, i2r_equivalent = build_positive_matrices(
        report_ids,
        impressions,
        unique_report_ids,
        unique_report_impressions
    )

    if image_to_report_similarity.shape != i2r_strict.shape:

        raise ValueError(
            "Image-to-report dimensions do not match. "
            f"Similarity: {tuple(image_to_report_similarity.shape)}, "
            f"Positive: {tuple(i2r_strict.shape)}"
        )

    # --------------------------------------------------------
    # REPORT-TO-IMAGE
    #
    # 384 report queries x 750 image candidates
    # --------------------------------------------------------

    report_to_image_similarity = (
        unique_report_text @ image_features.T
    )

    r2i_strict, r2i_equivalent = build_positive_matrices(
        unique_report_ids,
        unique_report_impressions,
        report_ids,
        impressions
    )

    if report_to_image_similarity.shape != r2i_strict.shape:

        raise ValueError(
            "Report-to-image dimensions do not match. "
            f"Similarity: {tuple(report_to_image_similarity.shape)}, "
            f"Positive: {tuple(r2i_strict.shape)}"
        )

    results = {

        "image_to_report": {

            "strict_report_matching": calculate_metrics(
                image_to_report_similarity,
                i2r_strict
            ),

            "impression_equivalent_matching": calculate_metrics(
                image_to_report_similarity,
                i2r_equivalent
            )
        },

        "report_to_image": {

            "strict_report_matching": calculate_metrics(
                report_to_image_similarity,
                r2i_strict
            ),

            "impression_equivalent_matching": calculate_metrics(
                report_to_image_similarity,
                r2i_equivalent
            )
        }
    }

    return results


# ============================================================
# EVALUATE CENTERING + CSLS
# ============================================================

def evaluate_centering_csls(
    centered_images,
    centered_texts,
    test_data
):

    print(
        "\nEvaluating method: independent_centering_csls"
    )

    (
        unique_report_text,
        unique_report_ids,
        unique_report_impressions
    ) = create_unique_report_candidates(
        test_data,
        centered_texts
    )

    # Important:
    # Use unique report candidates, not all 750 image-level
    # text embeddings.
    #
    # Correct matrix shape: 750 x 384.

    image_to_report_similarity = (
        centered_images @ unique_report_text.T
    )

    print(
        "CSLS input similarity shape:",
        tuple(image_to_report_similarity.shape)
    )

    csls_similarity = calculate_csls(
        image_to_report_similarity,
        CSLS_K
    )

    report_ids = test_data["report_ids"]
    impressions = test_data["impressions"]

    # Image-to-report masks: 750 x 384.
    i2r_strict, i2r_equivalent = build_positive_matrices(
        report_ids,
        impressions,
        unique_report_ids,
        unique_report_impressions
    )

    # Report-to-image masks: 384 x 750.
    r2i_strict, r2i_equivalent = build_positive_matrices(
        unique_report_ids,
        unique_report_impressions,
        report_ids,
        impressions
    )

    # Transpose CSLS matrix for report-to-image retrieval.
    report_to_image_csls = csls_similarity.T

    if csls_similarity.shape != i2r_strict.shape:

        raise ValueError(
            "CSLS image-to-report dimension mismatch."
        )

    if report_to_image_csls.shape != r2i_strict.shape:

        raise ValueError(
            "CSLS report-to-image dimension mismatch."
        )

    results = {

        "image_to_report": {

            "strict_report_matching": calculate_metrics(
                csls_similarity,
                i2r_strict
            ),

            "impression_equivalent_matching": calculate_metrics(
                csls_similarity,
                i2r_equivalent
            )
        },

        "report_to_image": {

            "strict_report_matching": calculate_metrics(
                report_to_image_csls,
                r2i_strict
            ),

            "impression_equivalent_matching": calculate_metrics(
                report_to_image_csls,
                r2i_equivalent
            )
        }
    }

    return results


# ============================================================
# SAVE JSON RESULTS
# ============================================================

def save_json_results(results):

    with open(
        JSON_OUTPUT,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            results,
            file,
            indent=4
        )

    print(
        "\nJSON results saved:",
        JSON_OUTPUT
    )


# ============================================================
# SAVE CSV RESULTS
# ============================================================

def save_csv_results(results):

    csv_rows = []

    for method_name, method_results in results["methods"].items():

        for direction, direction_results in method_results.items():

            for matching_type, metrics in direction_results.items():

                row = {
                    "method": method_name,
                    "direction": direction,
                    "matching_type": matching_type
                }

                row.update(metrics)

                csv_rows.append(row)

    if not csv_rows:
        raise ValueError(
            "No evaluation results available for CSV."
        )

    with open(
        CSV_OUTPUT,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        fieldnames = list(
            csv_rows[0].keys()
        )

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(csv_rows)

    print(
        "CSV results saved:",
        CSV_OUTPUT
    )


# ============================================================
# PRINT FINAL SUMMARY
# ============================================================

def print_final_summary(all_results):

    print("\n==============================================")
    print("FINAL HELD-OUT TEST RESULTS")
    print("==============================================")

    print(
        f"{'METHOD':38s}"
        f"{'I2R R@10':>12s}"
        f"{'R2I R@10':>12s}"
        f"{'MEAN R@10':>13s}"
    )

    summary_rows = []

    for method_name, method_results in all_results["methods"].items():

        i2r_r10 = method_results[
            "image_to_report"
        ]["strict_report_matching"]["R@10"]

        r2i_r10 = method_results[
            "report_to_image"
        ]["strict_report_matching"]["R@10"]

        mean_r10 = (
            i2r_r10 + r2i_r10
        ) / 2.0

        summary_rows.append({
            "method": method_name,
            "i2r_strict_R@10": i2r_r10,
            "r2i_strict_R@10": r2i_r10,
            "mean_strict_R@10": round(
                mean_r10,
                4
            )
        })

        print(
            f"{method_name:38s}"
            f"{i2r_r10:12.4f}"
            f"{r2i_r10:12.4f}"
            f"{mean_r10:13.4f}"
        )

    all_results[
        "primary_strict_R10_summary"
    ] = summary_rows


# ============================================================
# MAIN
# ============================================================

def main():

    RESULT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\n==============================================")
    print("FINAL HELD-OUT TEST RETRIEVAL EVALUATION")
    print("==============================================")

    print("Device:", DEVICE)
    print("Image centering alpha:", ALPHA_IMAGE)
    print("Text centering alpha:", ALPHA_TEXT)
    print("CSLS k:", CSLS_K)

    # --------------------------------------------------------
    # LOAD TRAINING AND TEST FEATURES
    # --------------------------------------------------------

    train_data = load_features(
        TRAIN_FILE,
        "train"
    )

    test_data = load_features(
        TEST_FILE,
        "test"
    )

    # --------------------------------------------------------
    # CHECK SPLIT SEPARATION
    # --------------------------------------------------------

    train_report_ids = set(
        train_data["report_ids"]
    )

    test_report_ids = set(
        test_data["report_ids"]
    )

    overlap = train_report_ids.intersection(
        test_report_ids
    )

    if overlap:

        raise ValueError(
            "Training/test report overlap detected: "
            f"{len(overlap)}"
        )

    print(
        "\nTraining/test report overlap: 0"
    )

    # --------------------------------------------------------
    # CHECK UNIQUE TEST REPORT CANDIDATES
    # --------------------------------------------------------

    unique_test_indices = get_unique_report_indices(
        test_data["report_ids"]
    )

    print(
        "Test image queries:",
        len(test_data["report_ids"])
    )

    print(
        "Test unique report candidates:",
        len(unique_test_indices)
    )

    # --------------------------------------------------------
    # TRAINING-ONLY CENTERING MEANS
    # --------------------------------------------------------

    image_mean, text_mean = calculate_training_means(
        train_data
    )

    # --------------------------------------------------------
    # METHOD 1: ORIGINAL COSINE
    # --------------------------------------------------------

    original_results = evaluate_method(
        "original_cosine",
        test_data["image_features"],
        test_data["text_features"],
        test_data
    )

    # --------------------------------------------------------
    # APPLY INDEPENDENT CENTERING
    # --------------------------------------------------------

    centered_images, centered_texts = apply_independent_centering(
        test_data["image_features"],
        test_data["text_features"],
        image_mean,
        text_mean
    )

    # --------------------------------------------------------
    # METHOD 2: INDEPENDENT CENTERING + COSINE
    # --------------------------------------------------------

    centered_results = evaluate_method(
        "independent_centering_cosine",
        centered_images,
        centered_texts,
        test_data
    )

    # --------------------------------------------------------
    # METHOD 3: INDEPENDENT CENTERING + CSLS
    # --------------------------------------------------------

    csls_results = evaluate_centering_csls(
        centered_images,
        centered_texts,
        test_data
    )

    # --------------------------------------------------------
    # COMBINE RESULTS
    # --------------------------------------------------------

    all_results = {

        "experiment": (
            "Final held-out test retrieval evaluation"
        ),

        "split": "test",

        "test_image_report_pairs": len(
            test_data["report_ids"]
        ),

        "test_unique_reports": len(
            set(test_data["report_ids"])
        ),

        "test_unique_images": len(
            set(test_data["image_filenames"])
        ),

        "training_test_report_overlap": 0,

        "centering_means_source": (
            "training split only"
        ),

        "image_alpha": ALPHA_IMAGE,

        "text_alpha": ALPHA_TEXT,

        "csls_k": CSLS_K,

        "methods": {

            "original_cosine": original_results,

            "independent_centering_cosine": centered_results,

            "independent_centering_csls": csls_results
        }
    }

    # --------------------------------------------------------
    # PRINT SUMMARY
    # --------------------------------------------------------

    print_final_summary(
        all_results
    )

    # --------------------------------------------------------
    # SAVE RESULTS
    # --------------------------------------------------------

    save_json_results(
        all_results
    )

    save_csv_results(
        all_results
    )

    # --------------------------------------------------------
    # COMPLETION
    # --------------------------------------------------------

    print("\n==============================================")
    print("TEST EVALUATION COMPLETED")
    print("==============================================")

    print(
        "Test pairs:",
        len(test_data["report_ids"])
    )

    print(
        "Unique reports:",
        len(set(test_data["report_ids"]))
    )

    print(
        "\nJSON results:",
        JSON_OUTPUT
    )

    print(
        "\nCSV results:",
        CSV_OUTPUT
    )

    print(
        "\nIMPORTANT: These are held-out test results. "
        "Do not tune the methods using these results."
    )


if __name__ == "__main__":
    main()
