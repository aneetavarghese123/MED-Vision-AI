
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

RESULTS_DIR = BASE_DIR / "results"

INPUT_FILE = RESULTS_DIR / "corruption_robustness_results.csv"

SUMMARY_FILE = RESULTS_DIR / "corruption_robustness_summary.csv"

DETAIL_FILE = RESULTS_DIR / "corruption_robustness_by_corruption.csv"

REPORT_FILE = RESULTS_DIR / "corruption_robustness_research_report.md"


# ============================================================
# METHOD INFORMATION
# ============================================================

METHODS = [
    "original_cosine",
    "independent_centering_cosine",
    "independent_centering_csls"
]

METHOD_NAMES = {
    "original_cosine": "Original BioMedCLIP Cosine",
    "independent_centering_cosine": "Independent Centering",
    "independent_centering_csls": "Independent Centering + CSLS"
}


# ============================================================
# LOAD DATA
# ============================================================

def load_results():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input CSV not found:\n{INPUT_FILE}"
        )

    data = pd.read_csv(INPUT_FILE)

    print("\n==========================================")
    print(" CORRUPTION ROBUSTNESS RESEARCH REPORT")
    print("==========================================")

    print("\nLoaded CSV:", INPUT_FILE)
    print("Total records:", len(data))

    required_columns = [
        "method",
        "corruption",
        "severity",
        "i2r_strict_R@10",
        "r2i_strict_R@10",
        "mean_strict_R@10",
        "i2r_top1_hub_max",
        "r2i_top1_hub_max"
    ]

    missing = [
        column for column in required_columns
        if column not in data.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    data["severity"] = pd.to_numeric(
        data["severity"],
        errors="coerce"
    )

    for column in required_columns[3:]:
        data[column] = pd.to_numeric(
            data[column],
            errors="coerce"
        )

    if data[required_columns].isnull().any().any():
        raise ValueError(
            "Missing or invalid values found in required columns."
        )

    unknown_methods = set(data["method"]) - set(METHODS)

    if unknown_methods:
        raise ValueError(
            f"Unexpected methods found: {unknown_methods}"
        )

    return data


# ============================================================
# DATA VALIDATION
# ============================================================

def validate_results(data):

    print("\nDATA VALIDATION")
    print("------------------------------------------")

    expected_records = 39

    print("Expected records:", expected_records)
    print("Actual records:", len(data))

    if len(data) != expected_records:
        print(
            "WARNING: Record count differs from "
            "the expected 39 records."
        )

    clean = data[data["corruption"] == "clean"]

    corrupted = data[data["corruption"] != "clean"]

    print("Clean records:", len(clean))
    print("Corrupted records:", len(corrupted))

    if len(clean) != 3:
        raise ValueError(
            "Expected exactly 3 clean records."
        )

    if len(corrupted) != 36:
        raise ValueError(
            "Expected exactly 36 corrupted records."
        )

    for method in METHODS:

        method_data = data[
            data["method"] == method
        ]

        if len(method_data) != 13:
            raise ValueError(
                f"{method} has {len(method_data)} records; "
                "expected 13."
            )

    print("All method and record-count checks passed.")


# ============================================================
# CLEAN AND CORRUPTED PERFORMANCE
# ============================================================

def calculate_method_summary(data):

    rows = []

    for method in METHODS:

        method_data = data[
            data["method"] == method
        ]

        clean = method_data[
            method_data["corruption"] == "clean"
        ]

        corrupted = method_data[
            method_data["corruption"] != "clean"
        ]

        clean_row = clean.iloc[0]

        clean_mean = clean_row["mean_strict_R@10"]

        corrupted_mean = corrupted[
            "mean_strict_R@10"
        ].mean()

        difference = corrupted_mean - clean_mean

        if clean_mean != 0:
            change_percent = (
                difference / clean_mean
            ) * 100
        else:
            change_percent = np.nan

        rows.append({

            "method": method,

            "method_name": METHOD_NAMES[method],

            "clean_i2r_R@10":
                clean_row["i2r_strict_R@10"],

            "clean_r2i_R@10":
                clean_row["r2i_strict_R@10"],

            "clean_mean_strict_R@10":
                clean_mean,

            "average_corrupted_i2r_R@10":
                corrupted["i2r_strict_R@10"].mean(),

            "average_corrupted_r2i_R@10":
                corrupted["r2i_strict_R@10"].mean(),

            "average_corrupted_mean_strict_R@10":
                corrupted_mean,

            "absolute_change_from_clean":
                difference,

            "percentage_change_from_clean":
                change_percent,

            "average_i2r_top1_hub_max":
                corrupted["i2r_top1_hub_max"].mean(),

            "average_r2i_top1_hub_max":
                corrupted["r2i_top1_hub_max"].mean(),

            "worst_corrupted_mean_strict_R@10":
                corrupted["mean_strict_R@10"].min(),

            "best_corrupted_mean_strict_R@10":
                corrupted["mean_strict_R@10"].max()

        })

    return pd.DataFrame(rows)


# ============================================================
# CORRUPTION-WISE COMPARISON
# ============================================================

def calculate_corruption_summary(data):

    corrupted = data[
        data["corruption"] != "clean"
    ]

    rows = []

    for corruption in sorted(
        corrupted["corruption"].unique()
    ):

        corruption_data = corrupted[
            corrupted["corruption"] == corruption
        ]

        for severity in sorted(
            corruption_data["severity"].unique()
        ):

            severity_data = corruption_data[
                corruption_data["severity"] == severity
            ]

            row = {
                "corruption": corruption,
                "severity": severity
            }

            for method in METHODS:

                method_row = severity_data[
                    severity_data["method"] == method
                ]

                if len(method_row) != 1:
                    raise ValueError(
                        f"Expected one record for "
                        f"{corruption}, severity {severity}, "
                        f"{method}."
                    )

                value = method_row.iloc[0][
                    "mean_strict_R@10"
                ]

                row[method] = value

            values = [
                row[method] for method in METHODS
            ]

            best_method = METHODS[
                int(np.argmax(values))
            ]

            row["best_method"] = best_method

            row["best_mean_strict_R@10"] = max(values)

            rows.append(row)

    return pd.DataFrame(rows)


# ============================================================
# WORST CORRUPTION ANALYSIS
# ============================================================

def calculate_worst_conditions(data):

    corrupted = data[
        data["corruption"] != "clean"
    ]

    rows = []

    for method in METHODS:

        method_data = corrupted[
            corrupted["method"] == method
        ]

        worst = method_data.loc[
            method_data["mean_strict_R@10"].idxmin()
        ]

        rows.append({

            "method": method,

            "worst_corruption": worst["corruption"],

            "worst_severity": int(worst["severity"]),

            "worst_mean_strict_R@10":
                worst["mean_strict_R@10"]

        })

    return pd.DataFrame(rows)


# ============================================================
# REPORT GENERATION
# ============================================================

def generate_report(
    data,
    summary,
    corruption_summary,
    worst_conditions
):

    lines = []

    def add(value=""):
        lines.append(str(value))

    add("# Corruption Robustness Experimental Report")

    add()

    add(
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
    )

    add()

    add("## 1. Experimental Overview")

    add()

    add(
        "This experiment evaluates the retrieval robustness "
        "of BioMedCLIP image and report embeddings under "
        "synthetic image corruption."
    )

    add()

    add("### Methods compared")

    add()

    for method in METHODS:
        add(f"- {METHOD_NAMES[method]}")

    add()

    add("### Experimental conditions")

    add()

    corruption_names = sorted(
        data[data["corruption"] != "clean"][
            "corruption"
        ].unique()
    )

    add("- Clean validation images")

    for corruption in corruption_names:
        add(f"- {corruption.replace('_', ' ').title()}")

    add()

    add(
        "The experiment contains 39 records: "
        "3 methods evaluated on one clean condition "
        "and 12 corrupted conditions."
    )

    add()

    add("## 2. Clean Validation Performance")

    add()

    add(
        "| Method | I2R R@10 | R2I R@10 | Mean Strict R@10 |"
    )

    add("|---|---:|---:|---:|")

    for _, row in summary.iterrows():

        add(
            f"| {row['method_name']} "
            f"| {row['clean_i2r_R@10']:.4f}% "
            f"| {row['clean_r2i_R@10']:.4f}% "
            f"| {row['clean_mean_strict_R@10']:.4f}% |"
        )

    add()

    add("## 3. Average Corruption Performance")

    add()

    add(
        "| Method | Average I2R R@10 | "
        "Average R2I R@10 | Average Mean Strict R@10 | "
        "Change from Clean |"
    )

    add("|---|---:|---:|---:|---:|")

    for _, row in summary.iterrows():

        add(
            f"| {row['method_name']} "
            f"| {row['average_corrupted_i2r_R@10']:.4f}% "
            f"| {row['average_corrupted_r2i_R@10']:.4f}% "
            f"| {row['average_corrupted_mean_strict_R@10']:.4f}% "
            f"| {row['percentage_change_from_clean']:+.2f}% |"
        )

    add()

    best_average = summary.loc[
        summary["average_corrupted_mean_strict_R@10"].idxmax()
    ]

    add(
        f"**Highest average corrupted retrieval performance:** "
        f"{best_average['method_name']} "
        f"({best_average['average_corrupted_mean_strict_R@10']:.4f}%)."
    )

    add()

    add(
        "The percentage change is calculated relative to "
        "the same method's clean validation performance. "
        "A negative value indicates a reduction."
    )

    add()

    add("## 4. Corruption-Wise Results")

    add()

    add(
        "| Corruption | Severity | Original | "
        "Independent Centering | Centering + CSLS | Best Method |"
    )

    add("|---|---:|---:|---:|---:|---|")

    for _, row in corruption_summary.iterrows():

        add(
            f"| {row['corruption']} "
            f"| {int(row['severity'])} "
            f"| {row['original_cosine']:.4f}% "
            f"| {row['independent_centering_cosine']:.4f}% "
            f"| {row['independent_centering_csls']:.4f}% "
            f"| {METHOD_NAMES[row['best_method']]} |"
        )

    add()

    add("## 5. Hubness Analysis")

    add()

    add(
        "The following values are the average maximum number "
        "of times a candidate appears as the top-1 result "
        "across corrupted validation queries."
    )

    add()

    add(
        "| Method | Average I2R Top-1 Hub Maximum | "
        "Average R2I Top-1 Hub Maximum |"
    )

    add("|---|---:|---:|")

    for _, row in summary.iterrows():

        add(
            f"| {row['method_name']} "
            f"| {row['average_i2r_top1_hub_max']:.2f} "
            f"| {row['average_r2i_top1_hub_max']:.2f} |"
        )

    add()

    add(
        "A lower hub maximum indicates that the most frequently "
        "selected candidate is returned by fewer queries. "
        "This is one hubness indicator, not a complete measure "
        "of retrieval quality."
    )

    add()

    add("## 6. Worst-Case Corruption Conditions")

    add()

    add(
        "| Method | Worst Corruption | Severity | "
        "Mean Strict R@10 |"
    )

    add("|---|---|---:|---:|")

    for _, row in worst_conditions.iterrows():

        add(
            f"| {METHOD_NAMES[row['method']]} "
            f"| {row['worst_corruption']} "
            f"| {row['worst_severity']} "
            f"| {row['worst_mean_strict_R@10']:.4f}% |"
        )

    add()

    noise = data[
        (data["corruption"] == "gaussian_noise") &
        (data["severity"] == 3)
    ]

    add("### Severe Gaussian noise")

    add()

    for _, row in noise.iterrows():

        add(
            f"- {METHOD_NAMES[row['method']]}: "
            f"{row['mean_strict_R@10']:.4f}% mean strict R@10."
        )

    add()

    add(
        "This condition is important because the correction "
        "methods do not outperform the original method under "
        "the strongest Gaussian noise condition."
    )

    add()

    add("## 7. Research Interpretation")

    add()

    add(
        "Independent centering achieves the highest average "
        "mean strict Recall@10 across the 12 synthetic "
        "corruption conditions in this validation experiment."
    )

    add()

    add(
        "Centering combined with CSLS reduces the top-1 hub "
        "maximum in several conditions, but its retrieval "
        "performance is not consistently higher than "
        "independent centering alone."
    )

    add()

    add(
        "The severe Gaussian noise results demonstrate that "
        "the retrieval corrections are not universally robust "
        "to every image corruption."
    )

    add()

    add("## 8. Limitations")

    add()

    add(
        "1. Results are based on the validation split, not "
        "the untouched test split."
    )

    add(
        "2. Corruptions are synthetic transformations and do "
        "not represent every real-world medical imaging "
        "acquisition problem."
    )

    add(
        "3. Recall@10 measures retrieval of the associated "
        "report among candidate reports. It does not measure "
        "diagnostic accuracy."
    )

    add(
        "4. The report impressions are reference text and "
        "weak labels, not independently verified clinical "
        "ground truth."
    )

    add(
        "5. Report-level separation was used. Patient-level "
        "separation has not been independently verified."
    )

    add(
        "6. Validation results were used to compare methods. "
        "The final test set must remain untouched until "
        "method selection is complete."
    )

    add(
        "7. These experiments do not establish conformal "
        "prediction coverage or clinical safety."
    )

    add()

    add("## 9. Next Research Steps")

    add()

    add(
        "1. Lock the retrieval correction method and all "
        "hyperparameters."
    )

    add(
        "2. Evaluate the selected method on the untouched "
        "test split."
    )

    add(
        "3. Use the separate calibration split to design "
        "and evaluate conformal prediction."
    )

    add(
        "4. Report retrieval performance, calibration "
        "coverage, set size, and corruption-specific "
        "limitations separately."
    )

    add()

    add("---")

    add(
        "End of report. All percentages refer to retrieval "
        "Recall@10 metrics, not diagnostic accuracy."
    )

    REPORT_FILE.write_text(
        "\n".join(lines),
        encoding="utf-8"
    )


# ============================================================
# MAIN
# ============================================================

def main():

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    data = load_results()

    validate_results(data)

    print("\nCalculating method summary...")

    summary = calculate_method_summary(data)

    print("Calculating corruption-wise comparison...")

    corruption_summary = calculate_corruption_summary(data)

    print("Calculating worst-case conditions...")

    worst_conditions = calculate_worst_conditions(data)

    summary.to_csv(
        SUMMARY_FILE,
        index=False
    )

    corruption_summary.to_csv(
        DETAIL_FILE,
        index=False
    )

    generate_report(
        data,
        summary,
        corruption_summary,
        worst_conditions
    )

    print("\n==========================================")
    print(" FINAL METHOD COMPARISON")
    print("==========================================")

    print(
        summary[
            [
                "method_name",
                "clean_mean_strict_R@10",
                "average_corrupted_mean_strict_R@10",
                "percentage_change_from_clean"
            ]
        ].to_string(index=False)
    )

    print("\n==========================================")
    print(" GENERATED FILES")
    print("==========================================")

    print("\n1.", SUMMARY_FILE)
    print("\n2.", DETAIL_FILE)
    print("\n3.", REPORT_FILE)

    print("\nResearch report generated successfully.")


if __name__ == "__main__":
    main()
