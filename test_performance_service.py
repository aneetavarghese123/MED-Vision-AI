from myapp.performance_service import (
    get_performance_data
)


result = get_performance_data()


print("\n" + "=" * 65)

print("PERFORMANCE SERVICE TEST")

print("=" * 65)


classification = result["classification"]

conformal = result["conformal"]

frameworks = result["frameworks"]

consensus = result["consensus"]

graphs = result["graphs"]


# ============================================================
# CLASSIFICATION RESULTS
# ============================================================

print("\nCLASSIFICATION PERFORMANCE")

print("-" * 65)

for row in classification["clean_comparison"]:

    print(row)


print(
    "\nClassification evaluation rows:",
    len(
        classification["all_classification_results"]
    )
)


# ============================================================
# CONFORMAL RESULTS
# ============================================================

print("\nCONFORMAL PERFORMANCE")

print("-" * 65)

print(
    "Conformal evaluation rows:",
    len(conformal["all_conformal_results"])
)


# ============================================================
# FRAMEWORK RESULTS
# ============================================================

print("\nFRAMEWORK PERFORMANCE")

print("-" * 65)

print(
    "Framework comparison rows:",
    len(frameworks["comparison"])
)

print(
    "Framework agreement rows:",
    len(frameworks["agreement"])
)


# ============================================================
# CONSENSUS RESULTS
# ============================================================

print("\nMODEL CONSENSUS")

print("-" * 65)

for key, value in consensus["summary"].items():

    print(key, ":", value)


# ============================================================
# RESEARCH GRAPHS
# ============================================================

print("\nRESEARCH GRAPHS")

print("-" * 65)

for group in graphs["graph_groups"]:

    print(
        group["title"],
        ":",
        group["total_graphs"]
    )


if graphs["missing_graphs"]:

    print("\nMISSING GRAPHS:")

    for graph in graphs["missing_graphs"]:

        print(graph)


# ============================================================
# VALIDATE RESULTS
# ============================================================

assert len(
    classification["clean_comparison"]
) == 4

assert len(
    classification["all_classification_results"]
) == 52

assert len(
    conformal["all_conformal_results"]
) == 312

assert len(
    frameworks["comparison"]
) == 16

assert len(
    frameworks["agreement"]
) == 8

assert graphs["total_graphs"] == 28

assert len(graphs["missing_graphs"]) == 0


# ============================================================
# FINAL OUTPUT
# ============================================================

print("\n" + "=" * 65)

print("PERFORMANCE SERVICE TEST PASSED")

print("=" * 65)

print("Total models:", result["total_models"])

print(
    "Calibration samples:",
    result["calibration_samples"]
)

print("Test samples:", result["test_samples"])

print(
    "Classification evaluations:",
    len(
        classification["all_classification_results"]
    )
)

print(
    "Conformal evaluations:",
    len(conformal["all_conformal_results"])
)

print(
    "Framework evaluations:",
    len(frameworks["comparison"])
)

print(
    "Total research graphs:",
    graphs["total_graphs"]
)