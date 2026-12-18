import csv
import json

from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent

RESULT_DIR = (
    BASE_DIR
    / "ai_training"
    / "classification"
    / "results"
)

CLASSIFICATION_DIR = (
    RESULT_DIR / "final_classification_comparison"
)

FRAMEWORK_DIR = (
    RESULT_DIR / "conformal_framework_comparison"
)

CONSENSUS_DIR = (
    RESULT_DIR / "model_consensus"
)

GRAPH_DIR = (
    BASE_DIR
    / "myapp"
    / "static"
    / "research_graphs"
)


# ============================================================
# LOAD CSV FILE
# ============================================================

def load_csv(file_path):

    if not file_path.is_file():
        raise FileNotFoundError(file_path)

    with open(
        file_path,
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        return list(csv.DictReader(file))


# ============================================================
# LOAD JSON FILE
# ============================================================

def load_json(file_path):

    if not file_path.is_file():
        raise FileNotFoundError(file_path)

    with open(
        file_path,
        "r",
        encoding="utf-8"
    ) as file:

        return json.load(file)


# ============================================================
# RESEARCH GRAPH CONFIGURATION
# ============================================================

GRAPH_CONFIG = {

    "classification": [

        (
            "01_clean_classification_metrics.png",
            "Clean Classification Performance"
        ),

        (
            "02_clean_vs_corrupted_accuracy.png",
            "Clean vs Corrupted Accuracy"
        ),

        (
            "03_gaussian_noise_robustness.png",
            "Gaussian Noise Robustness"
        ),

        (
            "04_gaussian_blur_robustness.png",
            "Gaussian Blur Robustness"
        ),

        (
            "05_brightness_robustness.png",
            "Brightness Robustness"
        ),

        (
            "06_contrast_robustness.png",
            "Contrast Robustness"
        ),

        (
            "07_accuracy_degradation.png",
            "Accuracy Degradation"
        ),

        (
            "08_coverage_90.png",
            "Conformal Coverage at 90%"
        ),

        (
            "09_coverage_95.png",
            "Conformal Coverage at 95%"
        ),

        (
            "10_prediction_set_size.png",
            "Prediction Set Size"
        ),

        (
            "11_ece_comparison.png",
            "Expected Calibration Error"
        ),

        (
            "12_brier_score_comparison.png",
            "Brier Score Comparison"
        ),

        (
            "13_coverage_efficiency_tradeoff.png",
            "Coverage Efficiency Trade-off"
        ),

        (
            "14_classwise_coverage.png",
            "Class-wise Coverage"
        )

    ],

    "consensus": [

        (
            "01_consensus_heatmap.png",
            "Pairwise Model Agreement"
        ),

        (
            "02_consensus_distribution.png",
            "Consensus Distribution"
        ),

        (
            "03_consensus_line_graph.png",
            "Consensus Line Graph"
        ),

        (
            "04_consensus_accuracy.png",
            "Consensus Accuracy Comparison"
        ),

        (
            "05_probability_comparison_line.png",
            "Model Probability Comparison"
        )

    ],

    "frameworks": [

        (
            "01_framework_coverage_comparison.png",
            "MAPIE and TorchCP Coverage"
        ),

        (
            "02_coverage_90_line.png",
            "90% Coverage Comparison"
        ),

        (
            "03_coverage_95_line.png",
            "95% Coverage Comparison"
        ),

        (
            "04_prediction_set_size.png",
            "Framework Prediction Set Size"
        ),

        (
            "05_normal_class_coverage.png",
            "Normal Class Coverage"
        ),

        (
            "06_pneumonia_class_coverage.png",
            "Pneumonia Class Coverage"
        ),

        (
            "07_coverage_efficiency_scatter.png",
            "Coverage Efficiency Comparison"
        ),

        (
            "08_framework_agreement_heatmap.png",
            "Framework Agreement Heatmap"
        ),

        (
            "09_coverage_gap_line.png",
            "Coverage Gap Comparison"
        )

    ]

}


# ============================================================
# LOAD RESEARCH GRAPHS
# ============================================================

def load_research_graphs():

    graph_groups = []

    missing_graphs = []

    total_graphs = 0

    group_names = {

        "classification": (
            "Classification and Corruption Robustness"
        ),

        "consensus": (
            "Model Consensus Analysis"
        ),

        "frameworks": (
            "Conformal Framework Comparison"
        )

    }

    for category, graph_files in GRAPH_CONFIG.items():

        graphs = []

        for filename, title in graph_files:

            file_path = (
                GRAPH_DIR / category / filename
            )

            if not file_path.is_file():

                missing_graphs.append(
                    str(file_path)
                )

                continue

            graphs.append({

                "title": title,

                "filename": filename,

                "category": category,

                "static_path": (
                    f"research_graphs/"
                    f"{category}/{filename}"
                )

            })

            total_graphs += 1

        graph_groups.append({

            "category": category,

            "title": group_names[category],

            "graphs": graphs,

            "total_graphs": len(graphs)

        })

    return {

        "graph_groups": graph_groups,

        "total_graphs": total_graphs,

        "missing_graphs": missing_graphs

    }


# ============================================================
# CLASSIFICATION PERFORMANCE
# ============================================================

def load_classification_performance():

    return {

        "clean_comparison": load_csv(

            CLASSIFICATION_DIR
            / "clean_classification_comparison.csv"

        ),

        "robustness_summary": load_csv(

            CLASSIFICATION_DIR
            / "model_robustness_summary.csv"

        ),

        "corruption_comparison": load_csv(

            CLASSIFICATION_DIR
            / "corruption_wise_comparison.csv"

        ),

        "severity_comparison": load_csv(

            CLASSIFICATION_DIR
            / "severity_wise_comparison.csv"

        ),

        "severe_corruption_comparison": load_csv(

            CLASSIFICATION_DIR
            / "severe_corruption_comparison.csv"

        ),

        "all_classification_results": load_csv(

            CLASSIFICATION_DIR
            / "all_classification_results.csv"

        ),

        "summary": load_json(

            CLASSIFICATION_DIR
            / "final_comparison_summary.json"

        )

    }


# ============================================================
# CONFORMAL PERFORMANCE
# ============================================================

def load_conformal_performance():

    return {

        "clean_conformal_comparison": load_csv(

            CLASSIFICATION_DIR
            / "clean_conformal_comparison.csv"

        ),

        "robustness_summary": load_csv(

            CLASSIFICATION_DIR
            / "conformal_robustness_summary.csv"

        ),

        "severity_summary": load_csv(

            CLASSIFICATION_DIR
            / "conformal_severity_summary.csv"

        ),

        "severe_conformal_comparison": load_csv(

            CLASSIFICATION_DIR
            / "severe_conformal_comparison.csv"

        ),

        "all_conformal_results": load_csv(

            CLASSIFICATION_DIR
            / "all_conformal_results.csv"

        )

    }


# ============================================================
# MAPIE AND TORCHCP PERFORMANCE
# ============================================================

def load_framework_performance():

    return {

        "comparison": load_csv(

            FRAMEWORK_DIR
            / "framework_comparison.csv"

        ),

        "agreement": load_csv(

            FRAMEWORK_DIR
            / "framework_agreement.csv"

        ),

        "summary": load_json(

            FRAMEWORK_DIR
            / "framework_summary.json"

        )

    }


# ============================================================
# MODEL CONSENSUS PERFORMANCE
# ============================================================

def load_consensus_performance():

    return {

        "summary": load_json(

            CONSENSUS_DIR
            / "consensus_summary.json"

        ),

        "pairwise_agreement": load_csv(

            CONSENSUS_DIR
            / "pairwise_agreement.csv"

        )

    }


# ============================================================
# COMPLETE PERFORMANCE SERVICE
# ============================================================

def get_performance_data():

    classification = (
        load_classification_performance()
    )

    conformal = (
        load_conformal_performance()
    )

    frameworks = (
        load_framework_performance()
    )

    consensus = (
        load_consensus_performance()
    )

    graphs = load_research_graphs()

    return {

        "classification": classification,

        "conformal": conformal,

        "frameworks": frameworks,

        "consensus": consensus,

        "graphs": graphs,

        "total_models": 4,

        "total_frameworks": 2,

        "total_live_conformal_methods": 3,

        "total_corruption_types": 4,

        "total_corruption_conditions": 12,

        "calibration_samples": 713,

        "test_samples": 618,

        "target_coverages": [90, 95],

        "disclaimer": (

            "Performance metrics are based on "
            "previously evaluated research datasets. "
            "They do not guarantee individual "
            "diagnostic accuracy. This system is "
            "not intended for clinical diagnosis."

        )

    }