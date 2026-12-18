
import os
import json
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F


# ============================================================
# PATHS AND SETTINGS
# ============================================================

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

FEATURE_DIR = os.path.join(PROJECT_ROOT, "ai_training", "features")
RESULT_DIR = os.path.join(PROJECT_ROOT, "ai_training", "results")

TRAIN_FEATURES_PATH = os.path.join(
    FEATURE_DIR,
    "train_biomedclip_features.pt"
)

VALIDATION_FEATURES_PATH = os.path.join(
    FEATURE_DIR,
    "validation_biomedclip_features.pt"
)

os.makedirs(RESULT_DIR, exist_ok=True)

# Centering strengths:
# 0.0 = original embeddings
# Larger values subtract more of the training-set mean.
CENTERING_STRENGTHS = [0.0, 0.10, 0.25, 0.50, 0.75, 1.0]

# CSLS neighbourhood sizes.
# k=0 means ordinary cosine similarity.
CSLS_K_VALUES = [0, 1, 5, 10, 20]

TOP_K_VALUES = [1, 5, 10]

DEVICE = "cpu"


# ============================================================
# GENERAL HELPERS
# ============================================================

def load_feature_file(path):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Feature file not found:\n{path}"
        )

    data = torch.load(
        path,
        map_location=DEVICE,
        weights_only=False
    )

    required_keys = [
        "image_features",
        "text_features",
        "report_ids",
        "image_filenames",
        "impressions"
    ]

    for key in required_keys:
        if key not in data:
            raise KeyError(
                f"Missing key '{key}' in {path}"
            )

    image_features = data["image_features"].float()
    text_features = data["text_features"].float()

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

    report_ids = [str(x) for x in data["report_ids"]]
    image_filenames = [
        str(x) for x in data["image_filenames"]
    ]

    impressions = [
        normalize_impression(x)
        for x in data["impressions"]
    ]

    count = image_features.shape[0]

    if not (
        len(report_ids)
        == len(image_filenames)
        == len(impressions)
        == count
    ):
        raise ValueError(
            f"Metadata length mismatch in {path}"
        )

    if image_features.shape != text_features.shape:
        raise ValueError(
            f"Image/text feature shape mismatch in {path}"
        )

    if not torch.isfinite(image_features).all():
        raise ValueError("Non-finite image features found.")

    if not torch.isfinite(text_features).all():
        raise ValueError("Non-finite text features found.")

    return {
        "image_features": image_features,
        "text_features": text_features,
        "report_ids": report_ids,
        "image_filenames": image_filenames,
        "impressions": impressions,
        "model_name": data.get("model_name", "unknown"),
        "split": data.get("split", "unknown")
    }


def normalize_impression(value):
    if value is None:
        return ""

    if isinstance(value, float) and np.isnan(value):
        return ""

    # Only normalize whitespace.
    # Do not merge clinically different sentences.
    return " ".join(str(value).strip().split())


def create_unique_report_candidates(data):
    """
    Create one representative text embedding per report.

    Multiple images can belong to the same report.
    The first text embedding for each report is retained.
    """

    report_to_index = {}

    for index, report_id in enumerate(data["report_ids"]):
        if report_id not in report_to_index:
            report_to_index[report_id] = index

    selected_indices = list(report_to_index.values())

    unique_report_ids = [
        data["report_ids"][i]
        for i in selected_indices
    ]

    unique_impressions = [
        data["impressions"][i]
        for i in selected_indices
    ]

    unique_text_features = data["text_features"][
        selected_indices
    ]

    return {
        "text_features": unique_text_features,
        "report_ids": unique_report_ids,
        "impressions": unique_impressions,
        "selected_indices": selected_indices
    }


# ============================================================
# TRAINING-SET MEANS
# ============================================================

def calculate_training_means(train_data):
    """
    Calculate image mean from training images.

    Calculate text mean from unique training reports,
    avoiding extra weighting from reports with multiple images.
    """

    train_image_mean = train_data["image_features"].mean(
        dim=0,
        keepdim=True
    )

    unique_train_reports = create_unique_report_candidates(
        train_data
    )

    train_text_mean = unique_train_reports[
        "text_features"
    ].mean(
        dim=0,
        keepdim=True
    )

    return train_image_mean, train_text_mean


# ============================================================
# EMBEDDING CENTERING
# ============================================================

def center_embeddings(features, mean_vector, strength):
    """
    Subtract a controlled proportion of the training mean,
    then L2-normalize the resulting embeddings.
    """

    centered = features - strength * mean_vector

    centered = F.normalize(
        centered,
        p=2,
        dim=1
    )

    return centered


# ============================================================
# POSITIVE MATCH MATRICES
# ============================================================

def create_positive_masks(validation_data, report_candidates):
    """
    Image-to-report:
        Rows = validation images
        Columns = unique report candidates

    Report-to-image:
        Rows = unique report queries
        Columns = validation images

    Strict:
        Matching report ID only.

    Impression-equivalent:
        Same report ID OR identical normalized impression.
    """

    image_report_ids = validation_data["report_ids"]
    image_impressions = validation_data["impressions"]

    candidate_report_ids = report_candidates["report_ids"]
    candidate_impressions = report_candidates["impressions"]

    image_count = len(image_report_ids)
    report_count = len(candidate_report_ids)

    strict_i2r = np.zeros(
        (image_count, report_count),
        dtype=bool
    )

    equivalent_i2r = np.zeros(
        (image_count, report_count),
        dtype=bool
    )

    for i in range(image_count):
        for j in range(report_count):

            same_report = (
                image_report_ids[i]
                == candidate_report_ids[j]
            )

            same_impression = (
                image_impressions[i] != ""
                and image_impressions[i]
                == candidate_impressions[j]
            )

            strict_i2r[i, j] = same_report

            equivalent_i2r[i, j] = (
                same_report or same_impression
            )

    strict_r2i = strict_i2r.T
    equivalent_r2i = equivalent_i2r.T

    if not strict_i2r.any(axis=1).all():
        raise ValueError(
            "At least one image has no strict matching report."
        )

    if not strict_r2i.any(axis=1).all():
        raise ValueError(
            "At least one report has no strict matching image."
        )

    return {
        "strict_i2r": strict_i2r,
        "equivalent_i2r": equivalent_i2r,
        "strict_r2i": strict_r2i,
        "equivalent_r2i": equivalent_r2i
    }


# ============================================================
# COSINE SIMILARITY AND CSLS
# ============================================================

def calculate_similarity_matrix(image_features, text_features):
    return (
        image_features @ text_features.T
    ).cpu().numpy()


def apply_csls(similarity_matrix, k):
    """
    Cross-domain Similarity Local Scaling.

    For each image, calculate its average similarity
    to its k nearest report candidates.

    For each report, calculate its average similarity
    to its k nearest images.

    CSLS(i, t) = 2 * similarity(i, t)
                 - image_local_density(i)
                 - text_local_density(t)
    """

    if k == 0:
        return similarity_matrix

    image_count, text_count = similarity_matrix.shape

    k_image = min(k, text_count)
    k_text = min(k, image_count)

    image_neighbours = np.partition(
        similarity_matrix,
        text_count - k_image,
        axis=1
    )[:, -k_image:]

    text_neighbours = np.partition(
        similarity_matrix,
        image_count - k_text,
        axis=0
    )[-k_text:, :]

    image_density = image_neighbours.mean(
        axis=1,
        keepdims=True
    )

    text_density = text_neighbours.mean(
        axis=0,
        keepdims=True
    )

    return (
        2.0 * similarity_matrix
        - image_density
        - text_density
    )


# ============================================================
# RETRIEVAL METRICS
# ============================================================

def calculate_metrics(scores, positive_mask):
    """
    Each query's rank is the position of its first valid
    positive candidate.

    This supports multiple valid positives.
    """

    if scores.shape != positive_mask.shape:
        raise ValueError(
            "Score matrix and positive mask shapes differ."
        )

    if not positive_mask.any(axis=1).all():
        raise ValueError(
            "A query has no valid positive candidate."
        )

    rankings = np.argsort(
        -scores,
        axis=1
    )

    ordered_positive = np.take_along_axis(
        positive_mask,
        rankings,
        axis=1
    )

    first_positive_ranks = (
        np.argmax(ordered_positive, axis=1) + 1
    )

    metrics = {}

    for k in TOP_K_VALUES:
        recall = np.mean(
            first_positive_ranks <= k
        ) * 100.0

        metrics[f"recall_at_{k}"] = float(recall)

    metrics["mrr"] = float(
        np.mean(1.0 / first_positive_ranks)
    )

    metrics["median_rank"] = float(
        np.median(first_positive_ranks)
    )

    metrics["mean_rank"] = float(
        np.mean(first_positive_ranks)
    )

    metrics["query_count"] = int(
        len(first_positive_ranks)
    )

    metrics["candidate_count"] = int(
        scores.shape[1]
    )

    return metrics, rankings, first_positive_ranks


# ============================================================
# HUBNESS
# ============================================================

def calculate_hubness(rankings, direction, identifiers):
    """
    Count how often each candidate appears in the
    top-1, top-5 and top-10 positions.
    """

    candidate_count = len(identifiers)

    counts = {
        k: np.zeros(candidate_count, dtype=np.int64)
        for k in TOP_K_VALUES
    }

    for query_ranking in rankings:
        for k in TOP_K_VALUES:
            selected = query_ranking[:k]

            counts[k][selected] += 1

    rows = []

    for index, identifier in enumerate(identifiers):
        rows.append({
            "identifier": identifier,
            "top1_count": int(counts[1][index]),
            "top5_count": int(counts[5][index]),
            "top10_count": int(counts[10][index])
        })

    hubness_df = pd.DataFrame(rows)

    hubness_df = hubness_df.sort_values(
        ["top1_count", "top5_count", "top10_count"],
        ascending=False
    )

    result = {
        "direction": direction,
        "top1_max": int(counts[1].max()),
        "top5_max": int(counts[5].max()),
        "top10_max": int(counts[10].max())
    }

    return result, hubness_df


# ============================================================
# EXPERIMENT
# ============================================================

def main():
    print("=" * 65)
    print("BIOMEDCLIP RETRIEVAL CORRECTION EXPERIMENT")
    print("=" * 65)

    print("Device:", DEVICE)

    print("\nLoading training features...")
    train_data = load_feature_file(
        TRAIN_FEATURES_PATH
    )

    print("Training images:", len(train_data["report_ids"]))
    print("Training reports:", len(set(train_data["report_ids"])))

    print("\nLoading validation features...")
    validation_data = load_feature_file(
        VALIDATION_FEATURES_PATH
    )

    print("Validation images:", len(validation_data["report_ids"]))

    report_candidates = create_unique_report_candidates(
        validation_data
    )

    print(
        "Unique validation reports:",
        len(report_candidates["report_ids"])
    )

    print(
        "Unique validation impressions:",
        len(set(report_candidates["impressions"]))
    )

    print("\nCalculating training-set centering means...")

    image_mean, text_mean = calculate_training_means(
        train_data
    )

    print("Image mean shape:", tuple(image_mean.shape))
    print("Text mean shape:", tuple(text_mean.shape))

    masks = create_positive_masks(
        validation_data,
        report_candidates
    )

    image_identifiers = validation_data["image_filenames"]
    report_identifiers = report_candidates["report_ids"]

    results = []

    best_strict_score = -1.0
    best_configuration = None
    best_hubness_files = None

    for alpha in CENTERING_STRENGTHS:

        print("\n" + "=" * 65)
        print("CENTERING STRENGTH:", alpha)
        print("=" * 65)

        centered_images = center_embeddings(
            validation_data["image_features"],
            image_mean,
            alpha
        )

        centered_reports = center_embeddings(
            report_candidates["text_features"],
            text_mean,
            alpha
        )

        cosine_matrix = calculate_similarity_matrix(
            centered_images,
            centered_reports
        )

        for k in CSLS_K_VALUES:

            print(
                f"\nEvaluating centering={alpha}, CSLS k={k}"
            )

            scores = apply_csls(
                cosine_matrix,
                k
            )

            # Image-to-report
            i2r_strict, i2r_rankings, i2r_ranks = (
                calculate_metrics(
                    scores,
                    masks["strict_i2r"]
                )
            )

            i2r_equivalent, _, _ = calculate_metrics(
                scores,
                masks["equivalent_i2r"]
            )

            # Report-to-image
            r2i_scores = scores.T

            r2i_strict, r2i_rankings, r2i_ranks = (
                calculate_metrics(
                    r2i_scores,
                    masks["strict_r2i"]
                )
            )

            r2i_equivalent, _, _ = calculate_metrics(
                r2i_scores,
                masks["equivalent_r2i"]
            )

            # Hubness in both candidate spaces
            i2r_hubness, i2r_hub_df = calculate_hubness(
                i2r_rankings,
                "image_to_report",
                report_identifiers
            )

            r2i_hubness, r2i_hub_df = calculate_hubness(
                r2i_rankings,
                "report_to_image",
                image_identifiers
            )

            strict_recall_score = (
                i2r_strict["recall_at_10"]
                + r2i_strict["recall_at_10"]
            ) / 2.0

            result = {
                "centering_strength": alpha,
                "csls_k": k,

                "image_to_report_strict": i2r_strict,
                "image_to_report_impression_equivalent": i2r_equivalent,

                "report_to_image_strict": r2i_strict,
                "report_to_image_impression_equivalent": r2i_equivalent,

                "image_to_report_hubness": i2r_hubness,
                "report_to_image_hubness": r2i_hubness,

                "mean_strict_recall_at_10": float(
                    strict_recall_score
                )
            }

            results.append(result)

            print(
                "I2R strict R@1 / R@5 / R@10:",
                round(i2r_strict["recall_at_1"], 4),
                round(i2r_strict["recall_at_5"], 4),
                round(i2r_strict["recall_at_10"], 4)
            )

            print(
                "R2I strict R@1 / R@5 / R@10:",
                round(r2i_strict["recall_at_1"], 4),
                round(r2i_strict["recall_at_5"], 4),
                round(r2i_strict["recall_at_10"], 4)
            )

            print(
                "Mean strict R@10:",
                round(strict_recall_score, 4)
            )

            print(
                "I2R top-1 hub maximum:",
                i2r_hubness["top1_max"]
            )

            print(
                "R2I top-1 hub maximum:",
                r2i_hubness["top1_max"]
            )

            # Select only for validation comparison.
            # This does not establish final test performance.
            if strict_recall_score > best_strict_score:
                best_strict_score = strict_recall_score

                best_configuration = {
                    "centering_strength": alpha,
                    "csls_k": k,
                    "image_to_report_strict": i2r_strict,
                    "image_to_report_equivalent": i2r_equivalent,
                    "report_to_image_strict": r2i_strict,
                    "report_to_image_equivalent": r2i_equivalent,
                    "image_to_report_hubness": i2r_hubness,
                    "report_to_image_hubness": r2i_hubness
                }

                best_hubness_files = (
                    i2r_hub_df.copy(),
                    r2i_hub_df.copy()
                )

    # ========================================================
    # SAVE RESULTS
    # ========================================================

    json_path = os.path.join(
        RESULT_DIR,
        "retrieval_correction_experiment.json"
    )

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(
            {
                "experiment": "BioMedCLIP centering and CSLS",
                "training_mean_source": "training split only",
                "validation_split": "validation",
                "model_name": validation_data["model_name"],
                "number_of_configurations": len(results),
                "results": results,
                "best_validation_configuration": best_configuration
            },
            file,
            indent=4
        )

    # Flat CSV for easy comparison.
    flat_rows = []

    for result in results:
        row = {
            "centering_strength": result["centering_strength"],
            "csls_k": result["csls_k"],
            "mean_strict_recall_at_10": result[
                "mean_strict_recall_at_10"
            ]
        }

        for direction in [
            "image_to_report_strict",
            "image_to_report_impression_equivalent",
            "report_to_image_strict",
            "report_to_image_impression_equivalent"
        ]:
            for metric, value in result[direction].items():
                row[f"{direction}_{metric}"] = value

        row["i2r_top1_hub_max"] = result[
            "image_to_report_hubness"
        ]["top1_max"]

        row["i2r_top5_hub_max"] = result[
            "image_to_report_hubness"
        ]["top5_max"]

        row["i2r_top10_hub_max"] = result[
            "image_to_report_hubness"
        ]["top10_max"]

        row["r2i_top1_hub_max"] = result[
            "report_to_image_hubness"
        ]["top1_max"]

        row["r2i_top5_hub_max"] = result[
            "report_to_image_hubness"
        ]["top5_max"]

        row["r2i_top10_hub_max"] = result[
            "report_to_image_hubness"
        ]["top10_max"]

        flat_rows.append(row)

    results_df = pd.DataFrame(flat_rows)

    results_df = results_df.sort_values(
        [
            "mean_strict_recall_at_10",
            "image_to_report_strict_mrr",
            "report_to_image_strict_mrr"
        ],
        ascending=False
    )

    csv_path = os.path.join(
        RESULT_DIR,
        "retrieval_correction_experiment.csv"
    )

    results_df.to_csv(
        csv_path,
        index=False
    )

    # Save the best validation configuration's hub lists.
    if best_hubness_files is not None:
        i2r_hubs, r2i_hubs = best_hubness_files

        i2r_hubs.to_csv(
            os.path.join(
                RESULT_DIR,
                "retrieval_correction_best_i2r_hubs.csv"
            ),
            index=False
        )

        r2i_hubs.to_csv(
            os.path.join(
                RESULT_DIR,
                "retrieval_correction_best_r2i_hubs.csv"
            ),
            index=False
        )

    print("\n" + "=" * 65)
    print("EXPERIMENT COMPLETED")
    print("=" * 65)

    print("\nBest validation configuration:")
    print(
        json.dumps(
            best_configuration,
            indent=4
        )
    )

    print("\nTop 10 configurations:")
    print(
        results_df[
            [
                "centering_strength",
                "csls_k",
                "mean_strict_recall_at_10",
                "image_to_report_strict_recall_at_10",
                "report_to_image_strict_recall_at_10",
                "image_to_report_strict_mrr",
                "report_to_image_strict_mrr",
                "i2r_top1_hub_max",
                "r2i_top1_hub_max"
            ]
        ].head(10).to_string(index=False)
    )

    print("\nSaved files:")
    print(json_path)
    print(csv_path)

    print(
        os.path.join(
            RESULT_DIR,
            "retrieval_correction_best_i2r_hubs.csv"
        )
    )

    print(
        os.path.join(
            RESULT_DIR,
            "retrieval_correction_best_r2i_hubs.csv"
        )
    )

    print("\nOriginal feature files and model checkpoints were not modified.")


if __name__ == "__main__":
    main()
