import os
import json
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

# ============================================================
# PATHS AND CONFIGURATION
# ============================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

FEATURE_DIR = os.path.join(
    BASE_DIR,
    "ai_training",
    "features"
)

RESULTS_DIR = os.path.join(
    BASE_DIR,
    "ai_training",
    "results"
)

TRAIN_FEATURE_PATH = os.path.join(
    FEATURE_DIR,
    "train_biomedclip_features.pt"
)

VALIDATION_FEATURE_PATH = os.path.join(
    FEATURE_DIR,
    "validation_biomedclip_features.pt"
)

CSV_OUTPUT_PATH = os.path.join(
    RESULTS_DIR,
    "independent_centering_raw_means_experiment.csv"
)

JSON_OUTPUT_PATH = os.path.join(
    RESULTS_DIR,
    "independent_centering_raw_means_experiment.json"
)

DEVICE = "cpu"

IMAGE_ALPHAS = [0.0, 0.25, 0.5, 0.75, 1.0]
TEXT_ALPHAS = [0.0, 0.25, 0.5, 0.75, 1.0]
CSLS_VALUES = [0, 5, 10, 20]

TOP_K_VALUES = [1, 5, 10]


# ============================================================
# LOAD FEATURE FILES
# ============================================================

def load_feature_file(path, split_name):
    print()
    print("=" * 65)
    print(f"LOADING {split_name.upper()} FEATURES")
    print("=" * 65)

    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Feature file not found: {path}"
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

    image_features = torch.as_tensor(
        data["image_features"],
        dtype=torch.float32
    )

    text_features = torch.as_tensor(
        data["text_features"],
        dtype=torch.float32
    )

    report_ids = list(data["report_ids"])
    image_filenames = list(data["image_filenames"])
    impressions = list(data["impressions"])

    count = image_features.shape[0]

    if not (
            len(report_ids)
            == len(image_filenames)
            == len(impressions)
            == count
    ):
        raise ValueError(
            f"{split_name}: Feature metadata lengths do not match."
        )

    if text_features.shape[0] != count:
        raise ValueError(
            f"{split_name}: Image and text feature counts differ."
        )

    if image_features.shape[1] != text_features.shape[1]:
        raise ValueError(
            f"{split_name}: Image and text dimensions differ."
        )

    if not torch.isfinite(image_features).all():
        raise ValueError(
            f"{split_name}: Image features contain NaN or infinity."
        )

    if not torch.isfinite(text_features).all():
        raise ValueError(
            f"{split_name}: Text features contain NaN or infinity."
        )

    print("Image features:", tuple(image_features.shape))
    print("Text features:", tuple(text_features.shape))
    print("Image/report pairs:", count)
    print("Unique report IDs:", len(set(report_ids)))

    return {
        "image_features": image_features,
        "text_features": text_features,
        "report_ids": report_ids,
        "image_filenames": image_filenames,
        "impressions": impressions
    }


# ============================================================
# CREATE UNIQUE REPORT CANDIDATES
# ============================================================

def create_unique_reports(data):
    print()
    print("Creating unique report candidates...")

    report_indices = {}

    for index, report_id in enumerate(data["report_ids"]):

        if report_id not in report_indices:
            report_indices[report_id] = index

    selected_indices = list(report_indices.values())

    unique_features = data["text_features"][
        selected_indices
    ]

    unique_report_ids = [
        data["report_ids"][i]
        for i in selected_indices
    ]

    unique_impressions = [
        data["impressions"][i]
        for i in selected_indices
    ]

    print("Original image/report pairs:", len(data["report_ids"]))
    print("Unique report candidates:", len(unique_report_ids))

    return {
        "features": unique_features,
        "report_ids": unique_report_ids,
        "impressions": unique_impressions
    }


# ============================================================
# NORMALIZE IMPRESSION TEXT
# ============================================================

def normalize_impression(text):
    if text is None:
        return ""

    text = str(text).strip().lower()

    text = " ".join(text.split())

    return text


# ============================================================
# CALCULATE TRAINING MEANS
# ============================================================

def calculate_training_means(train_data, train_unique_reports):
    print()
    print("Calculating training-only mean vectors...")

    # Raw arithmetic mean of training image features.
    image_mean = train_data["image_features"].mean(
        dim=0
    )

    # Raw arithmetic mean of unique training report features.
    text_mean = train_unique_reports["features"].mean(
        dim=0
    )

    if not torch.isfinite(image_mean).all():
        raise ValueError(
            "Training image mean contains NaN or infinity."
        )

    if not torch.isfinite(text_mean).all():
        raise ValueError(
            "Training text mean contains NaN or infinity."
        )

    # IMPORTANT:
    # Do NOT normalize these mean vectors.
    # They must remain raw arithmetic means.
    #
    # Feature vectors will be normalized after centering.

    print("Image mean shape:", tuple(image_mean.shape))
    print("Text mean shape:", tuple(text_mean.shape))

    print(
        "Image mean vector norm:",
        round(image_mean.norm().item(), 6)
    )

    print(
        "Text mean vector norm:",
        round(text_mean.norm().item(), 6)
    )

    print("Mean vectors normalized: False")

    return image_mean, text_mean


# ============================================================
# APPLY INDEPENDENT CENTERING
# ============================================================

def apply_centering(features, mean_vector, alpha):
    corrected_features = (
            features - alpha * mean_vector.unsqueeze(0)
    )

    corrected_features = F.normalize(
        corrected_features,
        p=2,
        dim=1
    )

    if not torch.isfinite(corrected_features).all():
        raise ValueError(
            "Centered features contain NaN or infinity."
        )

    return corrected_features


# ============================================================
# BUILD POSITIVE MATCH MASKS
# ============================================================

def build_positive_masks(
        query_report_ids,
        candidate_report_ids,
        query_impressions,
        candidate_impressions
):
    strict_mask = torch.zeros(
        (
            len(query_report_ids),
            len(candidate_report_ids)
        ),
        dtype=torch.bool
    )

    equivalent_mask = torch.zeros_like(
        strict_mask
    )

    candidate_id_to_indices = {}

    for index, report_id in enumerate(candidate_report_ids):
        candidate_id_to_indices.setdefault(
            report_id,
            []
        ).append(index)

    candidate_impression_to_indices = {}

    for index, impression in enumerate(candidate_impressions):

        normalized = normalize_impression(impression)

        if normalized:
            candidate_impression_to_indices.setdefault(
                normalized,
                []
            ).append(index)

    for query_index, report_id in enumerate(query_report_ids):

        # Strict report-ID matches.
        matching_indices = candidate_id_to_indices.get(
            report_id,
            []
        )

        for candidate_index in matching_indices:
            strict_mask[
                query_index,
                candidate_index
            ] = True

        # Impression-equivalent matches.
        normalized_query_impression = normalize_impression(
            query_impressions[query_index]
        )

        if normalized_query_impression:

            equivalent_indices = (
                candidate_impression_to_indices.get(
                    normalized_query_impression,
                    []
                )
            )

            for candidate_index in equivalent_indices:
                equivalent_mask[
                    query_index,
                    candidate_index
                ] = True

    # Strict matches must always remain valid positives,
    # including reports with empty impressions.
    equivalent_mask = equivalent_mask | strict_mask

    return strict_mask, equivalent_mask


# ============================================================
# COVERAGE CHECK
# ============================================================

def check_positive_coverage(mask, name):
    query_count = mask.shape[0]

    covered_queries = mask.any(
        dim=1
    ).sum().item()

    print(
        f"{name}: {covered_queries}/{query_count} queries "
        f"have at least one positive candidate."
    )

    if covered_queries != query_count:
        missing = (
            (~mask.any(dim=1))
            .nonzero(as_tuple=True)[0]
            .tolist()
        )

        raise ValueError(
            f"{name}: Some queries have no positive candidates. "
            f"Missing query indices: {missing[:20]}"
        )


# ============================================================
# CSLS SCORING
# ============================================================

def calculate_csls_scores(similarity, k):
    if k == 0:
        return similarity

    query_count, candidate_count = similarity.shape

    effective_k = min(
        k,
        query_count,
        candidate_count
    )

    # Average top-k similarity for each query.
    query_neighbour_similarity = torch.topk(
        similarity,
        k=effective_k,
        dim=1
    ).values.mean(
        dim=1,
        keepdim=True
    )

    # Average top-k similarity for each candidate.
    candidate_neighbour_similarity = torch.topk(
        similarity,
        k=effective_k,
        dim=0
    ).values.mean(
        dim=0,
        keepdim=True
    )

    csls_scores = (
            2.0 * similarity
            - query_neighbour_similarity
            - candidate_neighbour_similarity
    )

    return csls_scores


# ============================================================
# RETRIEVAL METRICS
# ============================================================

def calculate_retrieval_metrics(scores, positive_mask, prefix):
    query_count, candidate_count = scores.shape

    if positive_mask.shape != scores.shape:
        raise ValueError(
            "Score matrix and positive mask dimensions differ."
        )

    check_positive_coverage(
        positive_mask,
        prefix
    )

    # Rank candidates in descending score order.
    ranked_indices = torch.argsort(
        scores,
        dim=1,
        descending=True
    )

    ranked_positive_mask = torch.gather(
        positive_mask,
        dim=1,
        index=ranked_indices
    )

    # First relevant result determines the query rank.
    first_positive_positions = (
        ranked_positive_mask.float()
        .argmax(dim=1)
    )

    ranks = first_positive_positions + 1

    ranks_float = ranks.float()

    results = {
        f"{prefix}_queries": int(query_count),
        f"{prefix}_candidates": int(candidate_count),
        f"{prefix}_MRR": float(
            (1.0 / ranks_float).mean().item()
        ),
        f"{prefix}_median_rank": float(
            ranks_float.median().item()
        ),
        f"{prefix}_mean_rank": float(
            ranks_float.mean().item()
        )
    }

    for k in TOP_K_VALUES:
        recall = (
                         ranks <= k
                 ).float().mean().item() * 100.0

        results[
            f"{prefix}_R@{k}"
        ] = float(recall)

    return results, ranked_indices


# ============================================================
# CROSS-MODAL HUBNESS
# ============================================================

def calculate_hubness(ranked_indices, prefix):
    query_count = ranked_indices.shape[0]
    candidate_count = ranked_indices.shape[1]

    results = {}

    for k in TOP_K_VALUES:
        top_k_indices = ranked_indices[
            :, :min(k, candidate_count)
        ]

        counts = torch.bincount(
            top_k_indices.reshape(-1),
            minlength=candidate_count
        )

        results[
            f"{prefix}_top{k}_hub_max"
        ] = int(counts.max().item())

        results[
            f"{prefix}_top{k}_hub_mean"
        ] = float(counts.float().mean().item())

    return results


# ============================================================
# EVALUATE ONE CONFIGURATION
# ============================================================

def evaluate_configuration(
        validation_data,
        validation_unique_reports,
        centered_images,
        centered_reports,
        image_alpha,
        text_alpha,
        csls_k
):
    # Image-to-report similarity.
    similarity = (
            centered_images
            @ centered_reports.T
    )

    if not torch.isfinite(similarity).all():
        raise ValueError(
            "Similarity matrix contains NaN or infinity."
        )

    scores = calculate_csls_scores(
        similarity,
        csls_k
    )

    # --------------------------------------------------------
    # Image-to-report masks
    # --------------------------------------------------------

    i2r_strict_mask, i2r_equivalent_mask = (
        build_positive_masks(
            validation_data["report_ids"],
            validation_unique_reports["report_ids"],
            validation_data["impressions"],
            validation_unique_reports["impressions"]
        )
    )

    # --------------------------------------------------------
    # Report-to-image masks
    # --------------------------------------------------------

    r2i_strict_mask, r2i_equivalent_mask = (
        build_positive_masks(
            validation_unique_reports["report_ids"],
            validation_data["report_ids"],
            validation_unique_reports["impressions"],
            validation_data["impressions"]
        )
    )

    # --------------------------------------------------------
    # Image-to-report metrics
    # --------------------------------------------------------

    i2r_strict_metrics, i2r_ranked = (
        calculate_retrieval_metrics(
            scores,
            i2r_strict_mask,
            "i2r_strict"
        )
    )

    i2r_equivalent_metrics, _ = (
        calculate_retrieval_metrics(
            scores,
            i2r_equivalent_mask,
            "i2r_equivalent"
        )
    )

    # --------------------------------------------------------
    # Report-to-image metrics
    # --------------------------------------------------------

    r2i_scores = scores.T

    r2i_strict_metrics, r2i_ranked = (
        calculate_retrieval_metrics(
            r2i_scores,
            r2i_strict_mask,
            "r2i_strict"
        )
    )

    r2i_equivalent_metrics, _ = (
        calculate_retrieval_metrics(
            r2i_scores,
            r2i_equivalent_mask,
            "r2i_equivalent"
        )
    )

    # --------------------------------------------------------
    # Hubness
    # --------------------------------------------------------

    i2r_hubness = calculate_hubness(
        i2r_ranked,
        "i2r"
    )

    r2i_hubness = calculate_hubness(
        r2i_ranked,
        "r2i"
    )

    # --------------------------------------------------------
    # Combine results
    # --------------------------------------------------------

    result = {
        "alpha_image": float(image_alpha),
        "alpha_text": float(text_alpha),
        "csls_k": int(csls_k)
    }

    result.update(i2r_strict_metrics)
    result.update(i2r_equivalent_metrics)

    result.update(r2i_strict_metrics)
    result.update(r2i_equivalent_metrics)

    result.update(i2r_hubness)
    result.update(r2i_hubness)

    result["mean_strict_R@10"] = (
                                         result["i2r_strict_R@10"]
                                         + result["r2i_strict_R@10"]
                                 ) / 2.0

    return result


# ============================================================
# MAIN EXPERIMENT
# ============================================================

def main():
    print()
    print("=" * 70)
    print("BIOMEDCLIP INDEPENDENT CENTERING EXPERIMENT")
    print("RAW ARITHMETIC MEANS")
    print("=" * 70)

    os.makedirs(
        RESULTS_DIR,
        exist_ok=True
    )

    # --------------------------------------------------------
    # Load data
    # --------------------------------------------------------

    train_data = load_feature_file(
        TRAIN_FEATURE_PATH,
        "training"
    )

    validation_data = load_feature_file(
        VALIDATION_FEATURE_PATH,
        "validation"
    )

    # --------------------------------------------------------
    # Create unique report candidates
    # --------------------------------------------------------

    train_unique_reports = create_unique_reports(
        train_data
    )

    validation_unique_reports = create_unique_reports(
        validation_data
    )

    # --------------------------------------------------------
    # Training-only means
    # --------------------------------------------------------

    image_mean, text_mean = calculate_training_means(
        train_data,
        train_unique_reports
    )

    # --------------------------------------------------------
    # Normalize original validation features
    # --------------------------------------------------------

    validation_images = F.normalize(
        validation_data["image_features"],
        p=2,
        dim=1
    )

    validation_reports = F.normalize(
        validation_unique_reports["features"],
        p=2,
        dim=1
    )

    # --------------------------------------------------------
    # Experiment configurations
    # --------------------------------------------------------

    total_configurations = (
            len(IMAGE_ALPHAS)
            * len(TEXT_ALPHAS)
            * len(CSLS_VALUES)
    )

    print()
    print("=" * 70)
    print("EXPERIMENT CONFIGURATION")
    print("=" * 70)

    print("Image alphas:", IMAGE_ALPHAS)
    print("Text alphas:", TEXT_ALPHAS)
    print("CSLS values:", CSLS_VALUES)
    print("Total configurations:", total_configurations)

    print()
    print("Image queries:", validation_images.shape[0])
    print("Report candidates:", validation_reports.shape[0])

    # --------------------------------------------------------
    # Run grid search
    # --------------------------------------------------------

    all_results = []

    configuration_number = 0

    for image_alpha in IMAGE_ALPHAS:

        centered_images = apply_centering(
            validation_images,
            image_mean,
            image_alpha
        )

        for text_alpha in TEXT_ALPHAS:

            centered_reports = apply_centering(
                validation_reports,
                text_mean,
                text_alpha
            )

            for csls_k in CSLS_VALUES:
                configuration_number += 1

                print()
                print("-" * 70)

                print(
                    f"Configuration "
                    f"{configuration_number}/{total_configurations}"
                )

                print("Image alpha:", image_alpha)
                print("Text alpha:", text_alpha)
                print("CSLS k:", csls_k)

                result = evaluate_configuration(
                    validation_data,
                    validation_unique_reports,
                    centered_images,
                    centered_reports,
                    image_alpha,
                    text_alpha,
                    csls_k
                )

                all_results.append(result)

                print(
                    "I2R strict R@10:",
                    round(result["i2r_strict_R@10"], 4)
                )

                print(
                    "R2I strict R@10:",
                    round(result["r2i_strict_R@10"], 4)
                )

                print(
                    "Mean strict R@10:",
                    round(result["mean_strict_R@10"], 4)
                )

                print(
                    "I2R top1 hub max:",
                    result["i2r_top1_hub_max"]
                )

                print(
                    "R2I top1 hub max:",
                    result["r2i_top1_hub_max"]
                )

    # --------------------------------------------------------
    # Convert results to DataFrame
    # --------------------------------------------------------

    results_df = pd.DataFrame(
        all_results
    )

    results_df = results_df.sort_values(
        by="mean_strict_R@10",
        ascending=False
    ).reset_index(
        drop=True
    )

    # --------------------------------------------------------
    # Save CSV
    # --------------------------------------------------------

    results_df.to_csv(
        CSV_OUTPUT_PATH,
        index=False
    )

    # --------------------------------------------------------
    # Save JSON
    # --------------------------------------------------------

    json_results = {
        "experiment": "Independent image and text centering",
        "feature_model": "BioMedCLIP",
        "device": DEVICE,
        "mean_calculation": "Raw arithmetic mean from training features",
        "mean_vectors_normalized": False,
        "feature_vectors_normalized_after_centering": True,
        "training_image_count": len(
            train_data["report_ids"]
        ),
        "training_unique_report_count": len(
            train_unique_reports["report_ids"]
        ),
        "validation_image_count": len(
            validation_data["report_ids"]
        ),
        "validation_unique_report_count": len(
            validation_unique_reports["report_ids"]
        ),
        "image_alphas": IMAGE_ALPHAS,
        "text_alphas": TEXT_ALPHAS,
        "csls_values": CSLS_VALUES,
        "total_configurations": total_configurations,
        "results": all_results
    }

    with open(
            JSON_OUTPUT_PATH,
            "w",
            encoding="utf-8"
    ) as file:

        json.dump(
            json_results,
            file,
            indent=4
        )

    # --------------------------------------------------------
    # Final summary
    # --------------------------------------------------------

    print()
    print("=" * 90)
    print("INDEPENDENT CENTERING EXPERIMENT RESULTS")
    print("=" * 90)

    display_columns = [
        "alpha_image",
        "alpha_text",
        "csls_k",
        "i2r_strict_R@1",
        "i2r_strict_R@5",
        "i2r_strict_R@10",
        "r2i_strict_R@1",
        "r2i_strict_R@5",
        "r2i_strict_R@10",
        "mean_strict_R@10",
        "i2r_top1_hub_max",
        "r2i_top1_hub_max"
    ]

    print(
        results_df[display_columns]
        .head(10)
        .to_string(index=False)
    )

    # --------------------------------------------------------
    # Best configuration
    # --------------------------------------------------------

    best_result = results_df.iloc[0]

    print()
    print("=" * 70)
    print("BEST CONFIGURATION")
    print("=" * 70)

    print(
        "Image alpha:",
        best_result["alpha_image"]
    )

    print(
        "Text alpha:",
        best_result["alpha_text"]
    )

    print(
        "CSLS k:",
        best_result["csls_k"]
    )

    print(
        "I2R strict R@10:",
        round(best_result["i2r_strict_R@10"], 4)
    )

    print(
        "R2I strict R@10:",
        round(best_result["r2i_strict_R@10"], 4)
    )

    print(
        "Mean strict R@10:",
        round(best_result["mean_strict_R@10"], 4)
    )

    print(
        "I2R top1 hub max:",
        int(best_result["i2r_top1_hub_max"])
    )

    print(
        "R2I top1 hub max:",
        int(best_result["r2i_top1_hub_max"])
    )

    # --------------------------------------------------------
    # Baseline comparison
    # --------------------------------------------------------

    baseline_rows = results_df[
        (results_df["alpha_image"] == 0.0)
        & (results_df["alpha_text"] == 0.0)
        & (results_df["csls_k"] == 0)
        ]

    if len(baseline_rows) == 1:
        baseline = baseline_rows.iloc[0]

        print()
        print("=" * 70)
        print("BASELINE COMPARISON")
        print("=" * 70)

        print(
            "Baseline I2R strict R@10:",
            round(baseline["i2r_strict_R@10"], 4)
        )

        print(
            "Best I2R strict R@10:",
            round(best_result["i2r_strict_R@10"], 4)
        )

        print(
            "Baseline R2I strict R@10:",
            round(baseline["r2i_strict_R@10"], 4)
        )

        print(
            "Best R2I strict R@10:",
            round(best_result["r2i_strict_R@10"], 4)
        )

        print(
            "Baseline mean strict R@10:",
            round(baseline["mean_strict_R@10"], 4)
        )

        print(
            "Best mean strict R@10:",
            round(best_result["mean_strict_R@10"], 4)
        )

    # --------------------------------------------------------
    # Output paths
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("EXPERIMENT COMPLETED")
    print("=" * 70)

    print("CSV results:")
    print(CSV_OUTPUT_PATH)

    print()
    print("JSON results:")
    print(JSON_OUTPUT_PATH)

    print()
    print("Original feature files were not modified.")
    print("Model checkpoints were not modified.")
    print("Calibration and test features were not used.")

    print()
    print("Mean vectors used raw arithmetic means.")
    print("No normalization was applied to the mean vectors.")


if __name__ == "__main__":
    main()
