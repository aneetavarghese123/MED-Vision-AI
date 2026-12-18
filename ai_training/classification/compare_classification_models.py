
import json
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

INPUT_DIR = (
    BASE_DIR / "results" / "corruption_robustness_v1"
)

OUTPUT_DIR = (
    BASE_DIR / "results" / "final_classification_comparison"
)

GRAPH_DIR = OUTPUT_DIR / "graphs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
GRAPH_DIR.mkdir(parents=True, exist_ok=True)

MODELS = [
    "biomedclip",
    "medclip",
    "resnet50",
    "densenet121"
]

MODEL_NAMES = {
    "biomedclip": "BioMedCLIP",
    "medclip": "Matched MedCLIP",
    "resnet50": "ResNet50",
    "densenet121": "DenseNet121"
}

COLORS = {
    "biomedclip": "#2563EB",
    "medclip": "#16A34A",
    "resnet50": "#EA580C",
    "densenet121": "#9333EA"
}

CORRUPTIONS = [
    "gaussian_noise",
    "gaussian_blur",
    "brightness",
    "contrast"
]

METHODS = [
    "LAC",
    "APS",
    "Randomized_APS"
]

TARGETS = [0.90, 0.95]

CLASSIFICATION_METRICS = [
    "accuracy",
    "balanced_accuracy",
    "precision",
    "recall",
    "specificity",
    "f1_score",
    "auroc",
    "ece_15_bins",
    "brier_score",
    "mean_max_probability"
]

CONFORMAL_METRICS = [
    "empirical_coverage",
    "average_set_size",
    "empty_set_rate",
    "singleton_rate",
    "both_class_rate",
    "singleton_accuracy",
    "normal_coverage",
    "pneumonia_coverage"
]

EXPECTED_CONDITIONS = {
    ("clean", 0)
} | {
    (corruption, severity)
    for corruption in CORRUPTIONS
    for severity in [1, 2, 3]
}

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "figure.dpi": 120,
    "savefig.dpi": 300
})


# ============================================================
# LOAD AND VERIFY RESULTS
# ============================================================

def load_results():

    classification_frames = []
    conformal_frames = []

    print("\nLoading saved experiment results...")

    for model in MODELS:

        classification_file = (
            INPUT_DIR /
            f"{model}_classification_robustness.csv"
        )

        conformal_file = (
            INPUT_DIR /
            f"{model}_conformal_robustness.csv"
        )

        json_file = (
            INPUT_DIR /
            f"{model}_robustness_results.json"
        )

        for path in [
            classification_file,
            conformal_file,
            json_file
        ]:
            if not path.exists():
                raise FileNotFoundError(path)

        classification = pd.read_csv(
            classification_file
        )

        conformal = pd.read_csv(
            conformal_file
        )

        with open(json_file, "r", encoding="utf-8") as f:
            metadata = json.load(f)

        if len(classification) != 13:
            raise ValueError(
                f"{model}: expected 13 classification rows"
            )

        if len(conformal) != 78:
            raise ValueError(
                f"{model}: expected 78 conformal rows"
            )

        if len(metadata["conditions"]) != 13:
            raise ValueError(
                f"{model}: incomplete JSON results"
            )

        if not classification["model"].eq(model).all():
            raise ValueError("Classification model mismatch")

        if not conformal["model"].eq(model).all():
            raise ValueError("Conformal model mismatch")

        if not classification["samples"].eq(618).all():
            raise ValueError("Classification sample mismatch")

        if not conformal["samples"].eq(618).all():
            raise ValueError("Conformal sample mismatch")

        if not conformal["split"].eq("test").all():
            raise ValueError("Unexpected evaluation split")

        conditions = set(zip(
            classification["corruption"],
            classification["severity"]
        ))

        if conditions != EXPECTED_CONDITIONS:
            raise ValueError(
                f"{model}: incorrect corruption conditions"
            )

        expected_conformal = {
            (corruption, severity, method, target)
            for corruption, severity in EXPECTED_CONDITIONS
            for method in METHODS
            for target in TARGETS
        }

        actual_conformal = set(zip(
            conformal["corruption"],
            conformal["severity"],
            conformal["method"],
            conformal["target_coverage"]
        ))

        if actual_conformal != expected_conformal:
            raise ValueError(
                f"{model}: incorrect conformal conditions"
            )

        for metric in CLASSIFICATION_METRICS:

            values = classification[metric].to_numpy()

            if not np.isfinite(values).all():
                raise ValueError(
                    f"{model}: invalid {metric}"
                )

            if ((values < 0) | (values > 1)).any():
                raise ValueError(
                    f"{model}: invalid metric range"
                )

        for metric in [
            "empirical_coverage",
            "normal_coverage",
            "pneumonia_coverage",
            "empty_set_rate",
            "singleton_rate",
            "both_class_rate"
        ]:

            values = conformal[metric].to_numpy()

            if not np.isfinite(values).all():
                raise ValueError(
                    f"{model}: invalid {metric}"
                )

            if ((values < 0) | (values > 1)).any():
                raise ValueError(
                    f"{model}: invalid conformal range"
                )

        set_counts = (
            conformal["empty_sets"]
            + conformal["singleton_sets"]
            + conformal["both_class_sets"]
        )

        if not set_counts.eq(618).all():
            raise ValueError("Prediction set count mismatch")

        expected_size = (
            conformal["singleton_sets"]
            + 2 * conformal["both_class_sets"]
        ) / conformal["samples"]

        if not np.allclose(
            expected_size,
            conformal["average_set_size"],
            atol=1e-6
        ):
            raise ValueError("Prediction set size mismatch")

        # Verify fixed calibration thresholds
        for method in METHODS:
            for target in TARGETS:

                subset = conformal[
                    (conformal["method"] == method)
                    & (
                        conformal["target_coverage"]
                        == target
                    )
                ]

                thresholds = subset["threshold"].to_numpy()

                if not np.allclose(
                    thresholds,
                    thresholds[0],
                    rtol=0,
                    atol=1e-12
                ):
                    raise ValueError(
                        f"{model}: threshold changed"
                    )

        classification_frames.append(classification)
        conformal_frames.append(conformal)

        print(
            f"{MODEL_NAMES[model]}: "
            "13 classification rows, "
            "78 conformal rows - VERIFIED"
        )

    classification = pd.concat(
        classification_frames,
        ignore_index=True
    )

    conformal = pd.concat(
        conformal_frames,
        ignore_index=True
    )

    classification["model_name"] = (
        classification["model"].map(MODEL_NAMES)
    )

    conformal["model_name"] = (
        conformal["model"].map(MODEL_NAMES)
    )

    # Signed gap: negative means undercoverage
    conformal["coverage_gap"] = (
        conformal["empirical_coverage"]
        - conformal["target_coverage"]
    )

    conformal["absolute_coverage_gap"] = (
        conformal["coverage_gap"].abs()
    )

    conformal["coverage_shortfall"] = (
        -conformal["coverage_gap"]
    ).clip(lower=0)

    conformal["target_achieved"] = (
        conformal["empirical_coverage"]
        >= conformal["target_coverage"]
    )

    return classification, conformal


# ============================================================
# SAVE CSV
# ============================================================

def save_csv(data, filename):

    path = OUTPUT_DIR / filename

    data.to_csv(
        path,
        index=False
    )

    print("Saved:", path.name)


# ============================================================
# CLEAN CLASSIFICATION COMPARISON
# ============================================================

def clean_comparison(classification):

    clean = classification[
        classification["corruption"] == "clean"
    ].copy()

    columns = [
        "model",
        "model_name",
        "samples"
    ] + CLASSIFICATION_METRICS + [
        "confusion_matrix"
    ]

    clean = clean[columns]

    clean = clean.sort_values(
        "accuracy",
        ascending=False
    )

    save_csv(
        clean,
        "clean_classification_comparison.csv"
    )

    return clean


# ============================================================
# ROBUSTNESS SUMMARY
# ============================================================

def robustness_summary(classification):

    rows = []

    for model in MODELS:

        data = classification[
            classification["model"] == model
        ]

        clean = data[
            data["corruption"] == "clean"
        ].iloc[0]

        corrupted = data[
            data["severity"] > 0
        ]

        severe = data[
            data["severity"] == 3
        ]

        worst = corrupted.loc[
            corrupted["accuracy"].idxmin()
        ]

        row = {
            "model": model,
            "model_name": MODEL_NAMES[model],

            "clean_accuracy":
                float(clean["accuracy"]),

            "clean_auroc":
                float(clean["auroc"]),

            "clean_f1_score":
                float(clean["f1_score"]),

            "mean_corruption_accuracy":
                float(corrupted["accuracy"].mean()),

            "mean_severe_accuracy":
                float(severe["accuracy"].mean()),

            "mean_corruption_auroc":
                float(corrupted["auroc"].mean()),

            "mean_corruption_f1":
                float(corrupted["f1_score"].mean()),

            "mean_corruption_ece":
                float(corrupted["ece_15_bins"].mean()),

            "mean_corruption_brier":
                float(corrupted["brier_score"].mean()),

            "mean_accuracy_drop":
                float(
                    clean["accuracy"]
                    - corrupted["accuracy"].mean()
                ),

            "severe_accuracy_drop":
                float(
                    clean["accuracy"]
                    - severe["accuracy"].mean()
                ),

            "worst_corruption":
                worst["corruption"],

            "worst_severity":
                int(worst["severity"]),

            "worst_accuracy":
                float(worst["accuracy"]),

            "condition_execution_minutes":
                float(data["execution_minutes"].sum())
        }

        rows.append(row)

    summary = pd.DataFrame(rows)

    summary = summary.sort_values(
        "mean_corruption_accuracy",
        ascending=False
    )

    save_csv(
        summary,
        "model_robustness_summary.csv"
    )

    return summary


# ============================================================
# CORRUPTION-WISE COMPARISON
# ============================================================

def corruption_comparison(classification):

    corrupted = classification[
        classification["severity"] > 0
    ].copy()

    summary = corrupted.groupby(
        ["model", "model_name", "corruption"],
        as_index=False
    )[CLASSIFICATION_METRICS].mean()

    save_csv(
        summary,
        "corruption_wise_comparison.csv"
    )

    severity = corrupted.groupby(
        ["model", "model_name", "severity"],
        as_index=False
    )[CLASSIFICATION_METRICS].mean()

    save_csv(
        severity,
        "severity_wise_comparison.csv"
    )

    severe = corrupted[
        corrupted["severity"] == 3
    ]

    save_csv(
        severe,
        "severe_corruption_comparison.csv"
    )

    return summary, severity


# ============================================================
# CONFORMAL COMPARISON
# ============================================================

def conformal_comparison(conformal):

    clean = conformal[
        conformal["corruption"] == "clean"
    ].copy()

    save_csv(
        clean,
        "clean_conformal_comparison.csv"
    )

    corrupted = conformal[
        conformal["severity"] > 0
    ].copy()

    metrics = CONFORMAL_METRICS + [
        "coverage_gap",
        "absolute_coverage_gap",
        "coverage_shortfall",
        "target_achieved"
    ]

    summary = corrupted.groupby(
        [
            "model",
            "model_name",
            "method",
            "target_coverage"
        ],
        as_index=False
    )[metrics].mean()

    summary = summary.rename(columns={
        "target_achieved":
            "fraction_conditions_meeting_target"
    })

    save_csv(
        summary,
        "conformal_robustness_summary.csv"
    )

    severity = corrupted.groupby(
        [
            "model",
            "model_name",
            "method",
            "target_coverage",
            "severity"
        ],
        as_index=False
    )[metrics].mean()

    save_csv(
        severity,
        "conformal_severity_summary.csv"
    )

    severe = corrupted[
        corrupted["severity"] == 3
    ]

    save_csv(
        severe,
        "severe_conformal_comparison.csv"
    )

    return clean, summary, severity


# ============================================================
# SAVE GRAPH
# ============================================================

def save_graph(fig, filename):

    path = GRAPH_DIR / filename

    fig.tight_layout()

    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close(fig)

    print("Graph saved:", filename)


# ============================================================
# GRAPH 1: CLEAN CLASSIFICATION METRICS
# ============================================================

def plot_clean_metrics(clean):

    metrics = [
        "accuracy",
        "balanced_accuracy",
        "precision",
        "recall",
        "specificity",
        "f1_score",
        "auroc"
    ]

    labels = [
        "Accuracy",
        "Balanced Acc.",
        "Precision",
        "Recall",
        "Specificity",
        "F1-score",
        "AUROC"
    ]

    x = np.arange(len(metrics))
    width = 0.19

    fig, ax = plt.subplots(figsize=(13, 6))

    for i, model in enumerate(MODELS):

        row = clean[
            clean["model"] == model
        ].iloc[0]

        values = [
            row[metric] * 100
            for metric in metrics
        ]

        ax.bar(
            x + (i - 1.5) * width,
            values,
            width,
            label=MODEL_NAMES[model],
            color=COLORS[model]
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15)
    ax.set_ylim(0, 105)

    ax.set_ylabel("Performance (%)")
    ax.set_title("Clean Test Classification Performance")

    ax.legend()
    ax.grid(axis="y", alpha=0.2)

    save_graph(
        fig,
        "01_clean_classification_metrics.png"
    )


# ============================================================
# GRAPH 2: CLEAN VS CORRUPTED ACCURACY
# ============================================================

def plot_robustness(summary):

    summary = summary.set_index("model").loc[MODELS]

    x = np.arange(len(MODELS))
    width = 0.25

    fig, ax = plt.subplots(figsize=(11, 6))

    settings = [
        ("clean_accuracy", "Clean", "#2563EB"),
        (
            "mean_corruption_accuracy",
            "Mean corruption",
            "#16A34A"
        ),
        (
            "mean_severe_accuracy",
            "Mean severe corruption",
            "#EA580C"
        )
    ]

    for i, (column, label, color) in enumerate(settings):

        bars = ax.bar(
            x + (i - 1) * width,
            summary[column] * 100,
            width,
            label=label,
            color=color
        )

        ax.bar_label(
            bars,
            fmt="%.1f",
            fontsize=8,
            padding=2
        )

    ax.set_xticks(x)
    ax.set_xticklabels([
        MODEL_NAMES[m] for m in MODELS
    ])

    ax.set_ylim(0, 110)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Classification Corruption Robustness")

    ax.legend()
    ax.grid(axis="y", alpha=0.2)

    save_graph(
        fig,
        "02_clean_vs_corrupted_accuracy.png"
    )


# ============================================================
# GRAPHS 3-6: INDIVIDUAL CORRUPTION CURVES
# ============================================================

def plot_corruption_curves(classification):

    for index, corruption in enumerate(
        CORRUPTIONS,
        start=3
    ):

        fig, ax = plt.subplots(figsize=(9, 6))

        for model in MODELS:

            data = classification[
                classification["model"] == model
            ]

            clean = data[
                data["corruption"] == "clean"
            ]["accuracy"].iloc[0]

            corrupted = data[
                data["corruption"] == corruption
            ].sort_values("severity")

            values = [clean] + (
                corrupted["accuracy"].tolist()
            )

            ax.plot(
                [0, 1, 2, 3],
                np.array(values) * 100,
                marker="o",
                linewidth=2,
                color=COLORS[model],
                label=MODEL_NAMES[model]
            )

        ax.set_xticks([0, 1, 2, 3])

        ax.set_xticklabels([
            "Clean",
            "Severity 1",
            "Severity 2",
            "Severity 3"
        ])

        ax.set_ylim(0, 100)
        ax.set_ylabel("Accuracy (%)")

        ax.set_title(
            corruption.replace("_", " ").title()
            + " Robustness"
        )

        ax.legend()
        ax.grid(alpha=0.25)

        save_graph(
            fig,
            f"{index:02d}_{corruption}_robustness.png"
        )


# ============================================================
# GRAPH 7: ACCURACY DEGRADATION
# ============================================================

def plot_accuracy_drop(summary):

    summary = summary.set_index("model").loc[MODELS]

    fig, ax = plt.subplots(figsize=(9, 6))

    bars = ax.bar(
        [MODEL_NAMES[m] for m in MODELS],
        summary["mean_accuracy_drop"] * 100,
        color=[COLORS[m] for m in MODELS]
    )

    ax.bar_label(
        bars,
        fmt="%.2f",
        padding=3
    )

    ax.axhline(0, color="black", linewidth=0.8)

    ax.set_ylabel("Accuracy drop (percentage points)")
    ax.set_title("Mean Accuracy Degradation Under Corruption")
    ax.grid(axis="y", alpha=0.2)

    save_graph(
        fig,
        "07_accuracy_degradation.png"
    )


# ============================================================
# GRAPHS 8-9: CONFORMAL COVERAGE
# ============================================================

def plot_conformal_coverage(conformal):

    corrupted = conformal[
        conformal["severity"] > 0
    ]

    for index, target in enumerate(
        TARGETS,
        start=8
    ):

        fig, ax = plt.subplots(figsize=(11, 6))

        x = np.arange(len(MODELS))
        width = 0.25

        for i, method in enumerate(METHODS):

            values = []

            for model in MODELS:

                subset = corrupted[
                    (corrupted["model"] == model)
                    & (corrupted["method"] == method)
                    & (
                        corrupted["target_coverage"]
                        == target
                    )
                ]

                values.append(
                    subset["empirical_coverage"].mean()
                    * 100
                )

            bars = ax.bar(
                x + (i - 1) * width,
                values,
                width,
                label=method.replace("_", " ")
            )

            ax.bar_label(
                bars,
                fmt="%.1f",
                fontsize=8,
                padding=2
            )

        ax.axhline(
            target * 100,
            linestyle="--",
            color="red",
            label=f"Target {target * 100:.0f}%"
        )

        ax.set_xticks(x)
        ax.set_xticklabels([
            MODEL_NAMES[m] for m in MODELS
        ])

        ax.set_ylim(0, 110)
        ax.set_ylabel("Mean empirical coverage (%)")

        ax.set_title(
            f"Corrupted Test Coverage: "
            f"{target * 100:.0f}% Target"
        )

        ax.legend()
        ax.grid(axis="y", alpha=0.2)

        save_graph(
            fig,
            f"{index:02d}_coverage_{int(target * 100)}.png"
        )


# ============================================================
# GRAPH 10: PREDICTION SET SIZE
# ============================================================

def plot_set_size(conformal):

    data = conformal[
        (conformal["severity"] > 0)
        & (conformal["target_coverage"] == 0.95)
    ]

    x = np.arange(len(MODELS))
    width = 0.25

    fig, ax = plt.subplots(figsize=(11, 6))

    for i, method in enumerate(METHODS):

        values = []

        for model in MODELS:

            subset = data[
                (data["model"] == model)
                & (data["method"] == method)
            ]

            values.append(
                subset["average_set_size"].mean()
            )

        bars = ax.bar(
            x + (i - 1) * width,
            values,
            width,
            label=method.replace("_", " ")
        )

        ax.bar_label(
            bars,
            fmt="%.2f",
            fontsize=9,
            padding=2
        )

    ax.set_xticks(x)
    ax.set_xticklabels([
        MODEL_NAMES[m] for m in MODELS
    ])

    ax.set_ylim(0, 2.25)
    ax.set_ylabel("Average prediction set size")

    ax.set_title(
        "Conformal Prediction Set Efficiency "
        "(95% Target)"
    )

    ax.legend()
    ax.grid(axis="y", alpha=0.2)

    save_graph(
        fig,
        "10_prediction_set_size.png"
    )


# ============================================================
# GRAPHS 11-12: CALIBRATION METRICS
# ============================================================

def plot_calibration_metrics(classification):

    settings = [
        (
            "ece_15_bins",
            "Expected Calibration Error (%)",
            100,
            "11_ece_comparison.png"
        ),
        (
            "brier_score",
            "Brier Score",
            1,
            "12_brier_score_comparison.png"
        )
    ]

    for metric, label, scale, filename in settings:

        fig, ax = plt.subplots(figsize=(10, 6))

        for model in MODELS:

            data = classification[
                classification["model"] == model
            ]

            clean = data[
                data["severity"] == 0
            ][metric].iloc[0]

            values = [clean]

            for severity in [1, 2, 3]:

                values.append(
                    data[
                        data["severity"] == severity
                    ][metric].mean()
                )

            ax.plot(
                [0, 1, 2, 3],
                np.array(values) * scale,
                marker="o",
                linewidth=2,
                label=MODEL_NAMES[model],
                color=COLORS[model]
            )

        ax.set_xticks([0, 1, 2, 3])

        ax.set_xticklabels([
            "Clean",
            "Severity 1",
            "Severity 2",
            "Severity 3"
        ])

        ax.set_ylabel(label)
        ax.set_title(label + " Under Corruption")

        ax.legend()
        ax.grid(alpha=0.25)

        save_graph(fig, filename)


# ============================================================
# GRAPH 13: COVERAGE VS SET SIZE
# ============================================================

def plot_coverage_efficiency(conformal):

    data = conformal[
        (conformal["severity"] > 0)
        & (conformal["target_coverage"] == 0.95)
    ]

    markers = {
        "LAC": "o",
        "APS": "s",
        "Randomized_APS": "^"
    }

    fig, ax = plt.subplots(figsize=(12, 7))

    for model in MODELS:

        for method in METHODS:

            subset = data[
                (data["model"] == model)
                & (data["method"] == method)
            ]

            size = subset["average_set_size"].mean()

            coverage = (
                subset["empirical_coverage"].mean()
                * 100
            )

            ax.scatter(
                size,
                coverage,
                s=100,
                color=COLORS[model],
                marker=markers[method],
                label=(
                    MODEL_NAMES[model]
                    + " - "
                    + method.replace("_", " ")
                )
            )

    ax.axhline(
        95,
        linestyle="--",
        color="red",
        label="95% target"
    )

    ax.set_xlim(0, 2.15)
    ax.set_ylim(0, 105)

    ax.set_xlabel("Mean prediction set size")
    ax.set_ylabel("Mean empirical coverage (%)")

    ax.set_title(
        "Conformal Coverage-Efficiency Trade-off"
    )

    ax.legend(
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        fontsize=8
    )

    ax.grid(alpha=0.2)

    save_graph(
        fig,
        "13_coverage_efficiency_tradeoff.png"
    )


# ============================================================
# GRAPH 14: CLASS-WISE COVERAGE
# ============================================================

def plot_classwise_coverage(conformal):

    data = conformal[
        (conformal["severity"] > 0)
        & (conformal["target_coverage"] == 0.95)
        & (conformal["method"] == "Randomized_APS")
    ]

    normal = []
    pneumonia = []

    for model in MODELS:

        subset = data[
            data["model"] == model
        ]

        normal.append(
            subset["normal_coverage"].mean() * 100
        )

        pneumonia.append(
            subset["pneumonia_coverage"].mean() * 100
        )

    x = np.arange(len(MODELS))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.bar(
        x - width / 2,
        normal,
        width,
        label="NORMAL",
        color="#2563EB"
    )

    ax.bar(
        x + width / 2,
        pneumonia,
        width,
        label="PNEUMONIA",
        color="#EA580C"
    )

    ax.axhline(
        95,
        color="red",
        linestyle="--",
        label="Nominal target"
    )

    ax.set_xticks(x)
    ax.set_xticklabels([
        MODEL_NAMES[m] for m in MODELS
    ])

    ax.set_ylim(0, 105)
    ax.set_ylabel("Mean class-wise coverage (%)")

    ax.set_title(
        "Randomized APS Class-wise Coverage "
        "(95% Target)"
    )

    ax.legend()
    ax.grid(axis="y", alpha=0.2)

    save_graph(
        fig,
        "14_classwise_coverage.png"
    )


# ============================================================
# JSON SUMMARY
# ============================================================

def save_json_summary(
    clean,
    robustness,
    conformal_summary
):

    best_clean = clean.loc[
        clean["accuracy"].idxmax()
    ]

    best_robustness = robustness.loc[
        robustness["mean_corruption_accuracy"].idxmax()
    ]

    best_severe = robustness.loc[
        robustness["mean_severe_accuracy"].idxmax()
    ]

    lowest_ece = clean.loc[
        clean["ece_15_bins"].idxmin()
    ]

    lowest_brier = clean.loc[
        clean["brier_score"].idxmin()
    ]

    summary = {
        "evaluation_type": "exploratory_test",

        "number_of_models": 4,

        "test_images_per_condition": 618,

        "classification_experiments": 52,

        "conformal_experiments": 312,

        "conditions_per_model": 13,

        "best_clean_accuracy": {
            "model": best_clean["model_name"],
            "accuracy": float(best_clean["accuracy"])
        },

        "best_mean_corruption_accuracy": {
            "model": best_robustness["model_name"],
            "accuracy": float(
                best_robustness[
                    "mean_corruption_accuracy"
                ]
            )
        },

        "best_mean_severe_accuracy": {
            "model": best_severe["model_name"],
            "accuracy": float(
                best_severe["mean_severe_accuracy"]
            )
        },

        "lowest_clean_ece": {
            "model": lowest_ece["model_name"],
            "ece": float(lowest_ece["ece_15_bins"])
        },

        "lowest_clean_brier": {
            "model": lowest_brier["model_name"],
            "brier": float(lowest_brier["brier_score"])
        },

        "clean_classification": json.loads(
            clean.to_json(orient="records")
        ),

        "robustness_summary": json.loads(
            robustness.to_json(orient="records")
        ),

        "conformal_summary": json.loads(
            conformal_summary.to_json(
                orient="records"
            )
        ),

        "limitations": [
            "Previously inspected test dataset.",
            "Patient groups inferred from filenames.",
            "Synthetic corruption settings are not clinically validated.",
            "Conformal coverage is not guaranteed under distribution shift.",
            "Coverage must be interpreted together with prediction set size.",
            "Classification uses image-only inputs.",
            "Results do not establish clinical diagnostic validity."
        ]
    }

    path = OUTPUT_DIR / "final_comparison_summary.json"

    with open(path, "w", encoding="utf-8") as f:

        json.dump(
            summary,
            f,
            indent=4,
            allow_nan=False
        )

    print("\nJSON summary saved:", path.name)

    return summary


# ============================================================
# PRINT FINAL RESULTS
# ============================================================

def print_results(clean, robustness, conformal_summary):

    print("\n" + "=" * 90)
    print("CLEAN CLASSIFICATION COMPARISON")
    print("=" * 90)

    display = clean[[
        "model_name",
        "accuracy",
        "precision",
        "recall",
        "specificity",
        "f1_score",
        "auroc",
        "ece_15_bins"
    ]].copy()

    for column in display.columns[1:]:
        display[column] *= 100

    print(display.round(4).to_string(index=False))

    print("\n" + "=" * 90)
    print("CORRUPTION ROBUSTNESS COMPARISON")
    print("=" * 90)

    display = robustness[[
        "model_name",
        "clean_accuracy",
        "mean_corruption_accuracy",
        "mean_severe_accuracy",
        "mean_accuracy_drop",
        "worst_accuracy"
    ]].copy()

    for column in display.columns[1:]:
        display[column] *= 100

    print(display.round(4).to_string(index=False))

    print("\n" + "=" * 90)
    print("CONFORMAL ROBUSTNESS COMPARISON")
    print("=" * 90)

    display = conformal_summary[[
        "model_name",
        "method",
        "target_coverage",
        "empirical_coverage",
        "average_set_size",
        "coverage_gap",
        "fraction_conditions_meeting_target"
    ]].copy()

    for column in [
        "target_coverage",
        "empirical_coverage",
        "coverage_gap",
        "fraction_conditions_meeting_target"
    ]:
        display[column] *= 100

    print(display.round(4).to_string(index=False))


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("FINAL CLASSIFICATION MODEL COMPARISON")
    print("=" * 70)

    classification, conformal = load_results()

    print("\nTotal classification rows:", len(classification))
    print("Total conformal rows:", len(conformal))

    save_csv(
        classification,
        "all_classification_results.csv"
    )

    save_csv(
        conformal,
        "all_conformal_results.csv"
    )

    clean = clean_comparison(classification)

    robustness = robustness_summary(classification)

    corruption_comparison(classification)

    (
        clean_conformal,
        conformal_summary,
        conformal_severity
    ) = conformal_comparison(conformal)

    print("\nGenerating research graphs...")

    plot_clean_metrics(clean)

    plot_robustness(robustness)

    plot_corruption_curves(classification)

    plot_accuracy_drop(robustness)

    plot_conformal_coverage(conformal)

    plot_set_size(conformal)

    plot_calibration_metrics(classification)

    plot_coverage_efficiency(conformal)

    plot_classwise_coverage(conformal)

    summary = save_json_summary(
        clean,
        robustness,
        conformal_summary
    )

    print_results(
        clean,
        robustness,
        conformal_summary
    )

    print("\n" + "=" * 70)
    print("BEST OBSERVED MODEL RESULTS")
    print("=" * 70)

    print(
        "Best clean accuracy:",
        summary["best_clean_accuracy"]
    )

    print(
        "Best mean corruption accuracy:",
        summary["best_mean_corruption_accuracy"]
    )

    print(
        "Best severe corruption accuracy:",
        summary["best_mean_severe_accuracy"]
    )

    print(
        "Lowest clean ECE:",
        summary["lowest_clean_ece"]
    )

    print(
        "Lowest clean Brier:",
        summary["lowest_clean_brier"]
    )

    print("\n" + "=" * 70)
    print("FINAL COMPARISON COMPLETED SUCCESSFULLY")
    print("=" * 70)

    print("Classification experiments:", len(classification))
    print("Conformal experiments:", len(conformal))

    print(
        "CSV files:",
        len(list(OUTPUT_DIR.glob("*.csv")))
    )

    print(
        "Research graphs:",
        len(list(GRAPH_DIR.glob("*.png")))
    )

    print("Results directory:", OUTPUT_DIR)
    print("Graphs directory:", GRAPH_DIR)

    print("\nNo retraining performed.")
    print("Original experiment results preserved.")
    print("Evaluation is exploratory, not clinical validation.")


if __name__ == "__main__":
    main()
