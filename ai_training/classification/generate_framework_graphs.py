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

RESULT_DIR = (

    BASE_DIR

    / "results"

    / "conformal_framework_comparison"

)

GRAPH_DIR = RESULT_DIR / "graphs"

GRAPH_DIR.mkdir(

    parents=True,

    exist_ok=True

)

MODELS = [

    "BioMedCLIP",

    "Matched MedCLIP",

    "ResNet50",

    "DenseNet121"

]

FRAMEWORKS = [

    "MAPIE",

    "TorchCP"

]

COLORS = {

    "MAPIE": "#2563eb",

    "TorchCP": "#059669"

}

TARGETS = [

    0.90,

    0.95

]

plt.rcParams.update({

    "font.family": "DejaVu Sans",

    "font.size": 11,

    "axes.titlesize": 15,

    "axes.labelsize": 11,

    "axes.spines.top": False,

    "axes.spines.right": False

})


# ============================================================
# SAVE GRAPH
# ============================================================

def save_graph(fig, filename):

    fig.tight_layout()

    fig.savefig(

        GRAPH_DIR / filename,

        dpi=300,

        bbox_inches="tight",

        facecolor="white"

    )

    plt.close(fig)

    print("Graph saved:", filename)


# ============================================================
# GET MODEL VALUES IN FIXED ORDER
# ============================================================

def get_values(

    df,

    framework,

    target,

    metric

):

    selected = df[

        (df["framework"] == framework)

        & np.isclose(

            df["target_coverage"],

            target

        )

    ]

    selected = selected.set_index("model")

    return selected.loc[

        MODELS,

        metric

    ].to_numpy(dtype=float)


# ============================================================
# GROUPED BAR GRAPH
# ============================================================

def grouped_bar(

    df,

    metric,

    title,

    ylabel,

    filename,

    percentage=True,

    show_target=False

):

    fig, axes = plt.subplots(

        1,

        2,

        figsize=(15, 6)

    )

    x = np.arange(len(MODELS))

    width = 0.34

    for ax, target in zip(axes, TARGETS):

        for index, framework in enumerate(
            FRAMEWORKS
        ):

            values = get_values(

                df,

                framework,

                target,

                metric

            )

            if percentage:

                values = values * 100

            offset = (

                index - 0.5

            ) * width

            bars = ax.bar(

                x + offset,

                values,

                width,

                label=framework,

                color=COLORS[framework]

            )

            for bar, value in zip(bars, values):

                label = (

                    f"{value:.1f}%"

                    if percentage

                    else f"{value:.2f}"

                )

                ax.annotate(

                    label,

                    (

                        bar.get_x()

                        + bar.get_width() / 2,

                        bar.get_height()

                    ),

                    xytext=(0, 4),

                    textcoords="offset points",

                    ha="center",

                    fontsize=8

                )

        if show_target:

            ax.axhline(

                target * 100,

                color="#dc2626",

                linestyle="--",

                linewidth=1.8,

                label="Target coverage"

            )

        ax.set_xticks(x)

        ax.set_xticklabels(

            MODELS,

            rotation=20,

            ha="right"

        )

        ax.set_title(

            f"{target * 100:.0f}% Target Coverage"

        )

        ax.set_ylabel(ylabel)

        ax.set_ylim(

            0,

            112 if percentage else 2.25

        )

        ax.grid(

            axis="y",

            alpha=0.2

        )

        ax.legend(fontsize=9)

    fig.suptitle(

        title,

        fontsize=17,

        fontweight="bold"

    )

    save_graph(fig, filename)


# ============================================================
# COVERAGE LINE GRAPH
# ============================================================

def coverage_line(

    df,

    target,

    filename

):

    fig, ax = plt.subplots(

        figsize=(11, 6)

    )

    x = np.arange(len(MODELS))

    for framework in FRAMEWORKS:

        values = get_values(

            df,

            framework,

            target,

            "empirical_coverage"

        ) * 100

        ax.plot(

            x,

            values,

            color=COLORS[framework],

            marker=(

                "o"

                if framework == "MAPIE"

                else "s"

            ),

            linestyle=(

                "-"

                if framework == "MAPIE"

                else "--"

            ),

            linewidth=2.5,

            markersize=8,

            label=framework

        )

        for index, value in enumerate(values):

            ax.annotate(

                f"{value:.2f}%",

                (index, value),

                xytext=(

                    0,

                    12 if framework == "MAPIE" else -18

                ),

                textcoords="offset points",

                ha="center",

                color=COLORS[framework],

                fontsize=10

            )

    ax.axhline(

        target * 100,

        color="#dc2626",

        linestyle=":",

        linewidth=2,

        label="Target coverage"

    )

    ax.set_xticks(x)

    ax.set_xticklabels(MODELS)

    ax.set_ylim(0, 110)

    ax.set_ylabel("Empirical Coverage (%)")

    ax.set_xlabel("Classification Model")

    ax.set_title(

        f"Framework Coverage Comparison — "

        f"{target * 100:.0f}% Target",

        fontweight="bold"

    )

    ax.grid(alpha=0.2)

    ax.legend()

    save_graph(fig, filename)


# ============================================================
# MAIN GRAPH GENERATION
# ============================================================

def main():

    df = pd.read_csv(

        RESULT_DIR / "framework_comparison.csv"

    )

    agreement_df = pd.read_csv(

        RESULT_DIR / "framework_agreement.csv"

    )

    if len(df) != 16:

        raise ValueError(

            "Expected 16 framework evaluations."

        )

    if len(agreement_df) != 8:

        raise ValueError(

            "Expected 8 framework agreement evaluations."

        )

    # ========================================================
    # GRAPH 1: COVERAGE COMPARISON
    # ========================================================

    grouped_bar(

        df,

        "empirical_coverage",

        "MAPIE vs TorchCP Empirical Coverage",

        "Empirical Coverage (%)",

        "01_framework_coverage_comparison.png",

        show_target=True

    )

    # ========================================================
    # GRAPH 2: 90% COVERAGE LINE GRAPH
    # ========================================================

    coverage_line(

        df,

        0.90,

        "02_coverage_90_line.png"

    )

    # ========================================================
    # GRAPH 3: 95% COVERAGE LINE GRAPH
    # ========================================================

    coverage_line(

        df,

        0.95,

        "03_coverage_95_line.png"

    )

    # ========================================================
    # GRAPH 4: PREDICTION SET SIZE
    # ========================================================

    grouped_bar(

        df,

        "average_set_size",

        "Average Prediction Set Size",

        "Average Number of Classes",

        "04_prediction_set_size.png",

        percentage=False

    )

    # ========================================================
    # GRAPH 5: NORMAL CLASS COVERAGE
    # ========================================================

    grouped_bar(

        df,

        "normal_coverage",

        "Normal Class Coverage Comparison",

        "Normal Class Coverage (%)",

        "05_normal_class_coverage.png"

    )

    # ========================================================
    # GRAPH 6: PNEUMONIA CLASS COVERAGE
    # ========================================================

    grouped_bar(

        df,

        "pneumonia_coverage",

        "Pneumonia Class Coverage Comparison",

        "Pneumonia Class Coverage (%)",

        "06_pneumonia_class_coverage.png"

    )

    # ========================================================
    # GRAPH 7: COVERAGE EFFICIENCY SCATTER GRAPH
    # ========================================================

    fig, ax = plt.subplots(

        figsize=(11, 7)

    )

    for framework in FRAMEWORKS:

        for target in TARGETS:

            selected = df[

                (df["framework"] == framework)

                & np.isclose(

                    df["target_coverage"],

                    target

                )

            ]

            ax.scatter(

                selected["average_set_size"],

                selected["empirical_coverage"] * 100,

                s=110,

                marker=(

                    "o"

                    if target == 0.90

                    else "s"

                ),

                facecolors=(

                    COLORS[framework]

                    if framework == "MAPIE"

                    else "none"

                ),

                edgecolors=COLORS[framework],

                linewidths=2,

                label=(

                    f"{framework} "

                    f"({target * 100:.0f}%)"

                )

            )

            if framework == "MAPIE":

                for _, row in selected.iterrows():

                    ax.annotate(

                        row["model"],

                        (

                            row["average_set_size"],

                            row["empirical_coverage"] * 100

                        ),

                        xytext=(5, 7),

                        textcoords="offset points",

                        fontsize=8

                    )

    ax.axhline(

        90,

        color="#f59e0b",

        linestyle="--",

        alpha=0.7

    )

    ax.axhline(

        95,

        color="#dc2626",

        linestyle="--",

        alpha=0.7

    )

    ax.set_xlim(0, 2.1)

    ax.set_ylim(0, 105)

    ax.set_xlabel("Average Prediction Set Size")

    ax.set_ylabel("Empirical Coverage (%)")

    ax.set_title(

        "Conformal Coverage vs Prediction Set Efficiency",

        fontweight="bold"

    )

    ax.legend()

    ax.grid(alpha=0.2)

    save_graph(

        fig,

        "07_coverage_efficiency_scatter.png"

    )

    # ========================================================
    # GRAPH 8: FRAMEWORK AGREEMENT HEATMAP
    # ========================================================

    matrix = np.zeros(

        (len(MODELS), len(TARGETS))

    )

    for i, model in enumerate(MODELS):

        for j, target in enumerate(TARGETS):

            selected = agreement_df[

                (agreement_df["model"] == model)

                & np.isclose(

                    agreement_df["target_coverage"],

                    target

                )

            ]

            matrix[i, j] = (

                selected["framework_agreement"]

                .iloc[0] * 100

            )

    fig, ax = plt.subplots(

        figsize=(8, 6)

    )

    heatmap = ax.imshow(

        matrix,

        cmap="YlGnBu",

        vmin=0,

        vmax=100,

        aspect="auto"

    )

    fig.colorbar(

        heatmap,

        ax=ax,

        label="Identical Prediction Sets (%)"

    )

    ax.set_xticks([0, 1])

    ax.set_xticklabels(

        ["90% Target", "95% Target"]

    )

    ax.set_yticks(

        range(len(MODELS))

    )

    ax.set_yticklabels(MODELS)

    for i in range(len(MODELS)):

        for j in range(len(TARGETS)):

            value = matrix[i, j]

            ax.text(

                j,

                i,

                f"{value:.2f}%",

                ha="center",

                va="center",

                color=(

                    "white"

                    if value > 70

                    else "black"

                ),

                fontweight="bold",

                fontsize=12

            )

    ax.set_title(

        "MAPIE and TorchCP Prediction Set Agreement",

        fontweight="bold"

    )

    save_graph(

        fig,

        "08_framework_agreement_heatmap.png"

    )

    # ========================================================
    # GRAPH 9: COVERAGE GAP LINE GRAPH
    # ========================================================

    fig, axes = plt.subplots(

        1,

        2,

        figsize=(15, 6)

    )

    x = np.arange(len(MODELS))

    for ax, target in zip(axes, TARGETS):

        for framework in FRAMEWORKS:

            values = get_values(

                df,

                framework,

                target,

                "coverage_gap"

            ) * 100

            ax.plot(

                x,

                values,

                marker=(

                    "o"

                    if framework == "MAPIE"

                    else "s"

                ),

                linestyle=(

                    "-"

                    if framework == "MAPIE"

                    else "--"

                ),

                linewidth=2.5,

                color=COLORS[framework],

                label=framework

            )

        ax.axhline(

            0,

            color="#dc2626",

            linestyle=":"

        )

        ax.set_xticks(x)

        ax.set_xticklabels(

            MODELS,

            rotation=20,

            ha="right"

        )

        ax.set_title(

            f"{target * 100:.0f}% Target Coverage"

        )

        ax.set_ylabel(

            "Coverage Gap (Percentage Points)"

        )

        ax.grid(alpha=0.2)

        ax.legend()

    fig.suptitle(

        "Deviation from Target Conformal Coverage",

        fontweight="bold",

        fontsize=16

    )

    save_graph(

        fig,

        "09_coverage_gap_line.png"

    )

    print("\n" + "=" * 70)

    print("ALL FRAMEWORK GRAPHS GENERATED SUCCESSFULLY")

    print("=" * 70)

    print("Graph directory:", GRAPH_DIR)


if __name__ == "__main__":

    main()