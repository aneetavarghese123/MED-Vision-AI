import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from calibrate_mapie import evaluate_mapie
from calibrate_torchcp import evaluate_torchcp


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

INPUT_DIR = (

    BASE_DIR

    / "results"

    / "framework_probabilities"

)

OUTPUT_DIR = (

    BASE_DIR

    / "results"

    / "conformal_framework_comparison"

)

OUTPUT_DIR.mkdir(

    parents=True,

    exist_ok=True

)


MODELS = {

    "biomedclip": "BioMedCLIP",

    "medclip": "Matched MedCLIP",

    "resnet50": "ResNet50",

    "densenet121": "DenseNet121"

}


TARGET_COVERAGES = [

    0.90,

    0.95

]


CLASS_NAMES = [

    "NORMAL",

    "PNEUMONIA"

]


# ============================================================
# VALIDATE PROBABILITIES
# ============================================================

def validate_probabilities(

    probabilities,

    labels,

    image_ids,

    expected_count

):

    if probabilities.shape != (expected_count, 2):

        raise ValueError(

            f"Invalid probability shape: "

            f"{probabilities.shape}"

        )

    if labels.shape != (expected_count,):

        raise ValueError("Invalid label shape.")

    if image_ids.shape != (expected_count,):

        raise ValueError("Invalid image ID shape.")

    if not np.isfinite(probabilities).all():

        raise ValueError("Non-finite probabilities found.")

    if np.any(probabilities < 0):

        raise ValueError("Negative probabilities found.")

    if np.any(probabilities > 1):

        raise ValueError("Probability greater than one.")

    if not np.allclose(

        probabilities.sum(axis=1),

        1.0

    ):

        raise ValueError("Probabilities do not sum to one.")

    if not np.isin(labels, [0, 1]).all():

        raise ValueError("Invalid class labels.")

    if len(np.unique(image_ids)) != expected_count:

        raise ValueError("Duplicate image IDs found.")


# ============================================================
# LOAD MODEL DATA
# ============================================================

def load_model_data(model_key):

    file_path = (

        INPUT_DIR

        / f"{model_key}_probabilities.npz"

    )

    if not file_path.exists():

        raise FileNotFoundError(file_path)

    with np.load(

        file_path,

        allow_pickle=False

    ) as data:

        calibration_probabilities = data[

            "calibration_probabilities"

        ].astype(np.float64)

        calibration_labels = data[

            "calibration_labels"

        ].astype(np.int64)

        calibration_ids = data[

            "calibration_ids"

        ]

        test_probabilities = data[

            "test_probabilities"

        ].astype(np.float64)

        test_labels = data[

            "test_labels"

        ].astype(np.int64)

        test_ids = data[

            "test_ids"

        ]

        class_names = data[

            "class_names"

        ]

    if list(class_names) != CLASS_NAMES:

        raise ValueError("Class ordering mismatch.")

    validate_probabilities(

        calibration_probabilities,

        calibration_labels,

        calibration_ids,

        713

    )

    validate_probabilities(

        test_probabilities,

        test_labels,

        test_ids,

        618

    )

    overlap = np.intersect1d(

        calibration_ids,

        test_ids

    )

    if len(overlap) > 0:

        raise ValueError(

            "Calibration and test image overlap detected."

        )

    return {

        "calibration_probabilities":
            calibration_probabilities,

        "calibration_labels":
            calibration_labels,

        "calibration_ids":
            calibration_ids,

        "test_probabilities":
            test_probabilities,

        "test_labels":
            test_labels,

        "test_ids":
            test_ids

    }


# ============================================================
# CALCULATE CONFORMAL METRICS
# ============================================================

def calculate_metrics(

    prediction_sets,

    labels,

    probabilities

):

    sample_count = len(labels)

    covered = prediction_sets[

        np.arange(sample_count),

        labels

    ]

    set_sizes = prediction_sets.sum(axis=1)

    normal_mask = labels == 0

    pneumonia_mask = labels == 1

    normal_coverage = float(

        covered[normal_mask].mean()

    )

    pneumonia_coverage = float(

        covered[pneumonia_mask].mean()

    )

    point_predictions = probabilities.argmax(axis=1)

    classification_accuracy = float(

        (point_predictions == labels).mean()

    )

    return {

        "test_samples": sample_count,

        "classification_accuracy":
            classification_accuracy,

        "empirical_coverage":
            float(covered.mean()),

        "average_set_size":
            float(set_sizes.mean()),

        "normal_coverage":
            normal_coverage,

        "pneumonia_coverage":
            pneumonia_coverage,

        "empty_set_rate":
            float((set_sizes == 0).mean()),

        "singleton_rate":
            float((set_sizes == 1).mean()),

        "doubleton_rate":
            float((set_sizes == 2).mean()),

        "covered_samples":
            int(covered.sum()),

        "uncovered_samples":
            int((~covered).sum())

    }


# ============================================================
# REFERENCE LAC CALIBRATION
# ============================================================

def calculate_reference_threshold(

    probabilities,

    labels,

    target_coverage

):

    sample_count = len(labels)

    true_probabilities = probabilities[

        np.arange(sample_count),

        labels

    ]

    scores = 1.0 - true_probabilities

    rank = math.ceil(

        (sample_count + 1) * target_coverage

    )

    if rank > sample_count:

        return float("inf")

    sorted_scores = np.sort(scores)

    return float(sorted_scores[rank - 1])


# ============================================================
# CONVERT PREDICTION SET TO READABLE TEXT
# ============================================================

def set_to_text(prediction_set):

    selected_classes = [

        CLASS_NAMES[index]

        for index, included in enumerate(
            prediction_set
        )

        if included

    ]

    if not selected_classes:

        return "EMPTY"

    return " | ".join(selected_classes)


# ============================================================
# MAIN EVALUATION
# ============================================================

def main():

    print("=" * 75)

    print("MAPIE AND TORCHCP CONFORMAL FRAMEWORK COMPARISON")

    print("=" * 75)

    results = []

    agreement_results = []

    individual_results = []

    reference_data = None

    for model_key, model_name in MODELS.items():

        print("\n" + "=" * 75)

        print("MODEL:", model_name)

        print("=" * 75)

        data = load_model_data(model_key)

        if reference_data is None:

            reference_data = data

        else:

            for key in [

                "calibration_labels",

                "calibration_ids",

                "test_labels",

                "test_ids"

            ]:

                if not np.array_equal(

                    data[key],

                    reference_data[key]

                ):

                    raise ValueError(

                        f"Model alignment mismatch: {key}"

                    )

        cal_probs = data[

            "calibration_probabilities"

        ]

        cal_labels = data[

            "calibration_labels"

        ]

        test_probs = data[

            "test_probabilities"

        ]

        test_labels = data[

            "test_labels"

        ]

        test_ids = data[

            "test_ids"

        ]

        print("Calibration samples:", len(cal_labels))

        print("Test samples:", len(test_labels))

        for target in TARGET_COVERAGES:

            print(

                f"\nTARGET COVERAGE: {target * 100:.0f}%"

            )

            # Independent reference threshold for auditing.

            reference_threshold = (

                calculate_reference_threshold(

                    cal_probs,

                    cal_labels,

                    target

                )

            )

            reference_sets = (

                1.0 - test_probs

                <= reference_threshold

            )

            # =================================================
            # MAPIE
            # =================================================

            mapie_sets = evaluate_mapie(

                cal_probs,

                cal_labels,

                test_probs,

                target

            )

            # =================================================
            # TORCHCP
            # =================================================

            torchcp_sets, torchcp_threshold = (

                evaluate_torchcp(

                    cal_probs,

                    cal_labels,

                    test_probs,

                    target

                )

            )

            framework_sets = {

                "MAPIE": mapie_sets,

                "TorchCP": torchcp_sets

            }

            # =================================================
            # FRAMEWORK METRICS
            # =================================================

            for framework, prediction_sets in (

                framework_sets.items()

            ):

                metrics = calculate_metrics(

                    prediction_sets,

                    test_labels,

                    test_probs

                )

                metrics.update({

                    "model_key": model_key,

                    "model": model_name,

                    "framework": framework,

                    "method":

                        "LAC"

                        if framework == "MAPIE"

                        else "THR",

                    "target_coverage": target,

                    "calibration_samples":
                        len(cal_labels),

                    "coverage_gap":

                        metrics["empirical_coverage"]

                        - target,

                    "reference_threshold":
                        reference_threshold,

                    "reference_set_agreement":

                        float(

                            np.all(

                                prediction_sets

                                == reference_sets,

                                axis=1

                            ).mean()

                        )

                })

                if framework == "TorchCP":

                    metrics["framework_threshold"] = (

                        torchcp_threshold

                    )

                else:

                    metrics["framework_threshold"] = None

                results.append(metrics)

                print(f"\n{framework}")

                print(

                    "Empirical coverage:",

                    f"{metrics['empirical_coverage'] * 100:.2f}%"

                )

                print(

                    "Average set size:",

                    f"{metrics['average_set_size']:.4f}"

                )

                print(

                    "Normal coverage:",

                    f"{metrics['normal_coverage'] * 100:.2f}%"

                )

                print(

                    "Pneumonia coverage:",

                    f"{metrics['pneumonia_coverage'] * 100:.2f}%"

                )

                print(

                    "Reference set agreement:",

                    f"{metrics['reference_set_agreement'] * 100:.2f}%"

                )

            # =================================================
            # FRAMEWORK AGREEMENT
            # =================================================

            matching_sets = np.all(

                mapie_sets == torchcp_sets,

                axis=1

            )

            agreement = float(

                matching_sets.mean()

            )

            agreement_results.append({

                "model": model_name,

                "target_coverage": target,

                "matching_sets":

                    int(matching_sets.sum()),

                "different_sets":

                    int((~matching_sets).sum()),

                "framework_agreement": agreement

            })

            print(

                "\nMAPIE vs TorchCP agreement:",

                f"{agreement * 100:.2f}%"

            )

            print(

                "Reference threshold:",

                reference_threshold

            )

            print(

                "TorchCP threshold:",

                torchcp_threshold

            )

            # =================================================
            # INDIVIDUAL IMAGE RESULTS
            # =================================================

            for index in range(len(test_labels)):

                individual_results.append({

                    "model": model_name,

                    "target_coverage": target,

                    "image_id": str(test_ids[index]),

                    "actual_label":

                        CLASS_NAMES[test_labels[index]],

                    "normal_probability":

                        float(test_probs[index, 0]),

                    "pneumonia_probability":

                        float(test_probs[index, 1]),

                    "mapie_prediction_set":

                        set_to_text(mapie_sets[index]),

                    "torchcp_prediction_set":

                        set_to_text(torchcp_sets[index]),

                    "mapie_covered":

                        int(

                            mapie_sets[

                                index,

                                test_labels[index]

                            ]

                        ),

                    "torchcp_covered":

                        int(

                            torchcp_sets[

                                index,

                                test_labels[index]

                            ]

                        ),

                    "framework_agreement":

                        int(matching_sets[index])

                })

    # ========================================================
    # SAVE ALL RESULTS
    # ========================================================

    results_df = pd.DataFrame(results)

    agreement_df = pd.DataFrame(agreement_results)

    individual_df = pd.DataFrame(individual_results)

    results_df.to_csv(

        OUTPUT_DIR / "framework_comparison.csv",

        index=False

    )

    agreement_df.to_csv(

        OUTPUT_DIR / "framework_agreement.csv",

        index=False

    )

    individual_df.to_csv(

        OUTPUT_DIR / "individual_prediction_sets.csv",

        index=False

    )

    summary = {

        "evaluation_type":

            "clean_test_conformal_framework_comparison",

        "total_models": len(MODELS),

        "total_frameworks": 2,

        "calibration_samples": 713,

        "test_samples": 618,

        "target_coverages": TARGET_COVERAGES,

        "total_evaluations": len(results),

        "results": results,

        "framework_agreement": agreement_results

    }

    with open(

        OUTPUT_DIR / "framework_summary.json",

        "w",

        encoding="utf-8"

    ) as file:

        json.dump(

            summary,

            file,

            indent=4,

            allow_nan=False

        )

    print("\n" + "=" * 75)

    print("FINAL FRAMEWORK COMPARISON")

    print("=" * 75)

    display_columns = [

        "model",

        "framework",

        "target_coverage",

        "empirical_coverage",

        "average_set_size",

        "reference_set_agreement"

    ]

    print(

        results_df[display_columns].to_string(

            index=False

        )

    )

    print("\nTotal evaluations:", len(results))

    print("Results saved to:", OUTPUT_DIR)

    print("\nCONFORMAL EVALUATION COMPLETED SUCCESSFULLY")


if __name__ == "__main__":

    main()