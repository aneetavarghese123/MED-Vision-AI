import json
from pathlib import Path

from myapp.conformal_service import evaluate_all_models


RESULT_DIR = (
    Path(__file__).resolve().parent
    / "ai_training"
    / "classification"
    / "results"
    / "live_inference"
)

MODELS = [
    "biomedclip",
    "medclip",
    "resnet50",
    "densenet121"
]

model_results = []

for model_key in MODELS:

    file_path = RESULT_DIR / f"{model_key}.json"

    with open(file_path, "r", encoding="utf-8") as file:

        model_results.append(json.load(file))


comparison_result = {
    "models": model_results
}

result = evaluate_all_models(comparison_result)


for model in result["models"]:

    print("\n" + "=" * 65)

    print("MODEL:", model["model"])

    print("Prediction:", model["predicted_class"])

    print("Confidence:", model["confidence"])

    print("Calibration samples:", model["calibration_samples"])

    print("=" * 65)

    for coverage in model["results"]:

        print(
            "\nTARGET COVERAGE:",
            coverage["target_coverage"]
        )

        for method in [
            "mapie",
            "torchcp",
            "randomized_aps"
        ]:

            prediction = coverage[method]

            print(
                prediction["method"],
                ":",
                prediction["display_set"]
            )

            print(
                "Set size:",
                prediction["set_size"]
            )

        print(
            "MAPIE and TorchCP agreement:",
            coverage["framework_agreement"]
        )


output_path = RESULT_DIR / "live_conformal_results.json"

with open(output_path, "w", encoding="utf-8") as file:

    json.dump(
        result,
        file,
        indent=4,
        allow_nan=False
    )


print("\n" + "=" * 65)

print("CONFORMAL SERVICE TEST COMPLETED")

print("=" * 65)

print("Total models:", result["total_models"])

print("Total methods:", result["total_methods"])

print("Total evaluations:", result["total_evaluations"])

print("Results saved:", output_path)