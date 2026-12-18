import gc
import numpy as np

from classification_corruption_robustness import (
    BASE_DIR,
    MODEL_CONFIG,
    CLASS_NAMES,
    load_metadata,
    load_classifier,
    load_saved_features,
    predict_probabilities
)


OUTPUT_DIR = BASE_DIR / "results" / "framework_probabilities"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def main():

    calibration_metadata, test_metadata = load_metadata()

    for model_key, config in MODEL_CONFIG.items():

        print("\n" + "=" * 60)
        print("MODEL:", config["name"])
        print("=" * 60)

        classifier, checkpoint = load_classifier(model_key)

        calibration_features, calibration_labels = (
            load_saved_features(
                model_key,
                "calibration",
                calibration_metadata
            )
        )

        test_features, test_labels = (
            load_saved_features(
                model_key,
                "test",
                test_metadata
            )
        )

        calibration_probabilities = predict_probabilities(
            classifier,
            calibration_features
        )

        test_probabilities = predict_probabilities(
            classifier,
            test_features
        )

        output_path = OUTPUT_DIR / f"{model_key}_probabilities.npz"

        np.savez_compressed(

            output_path,

            calibration_probabilities=(
                calibration_probabilities.numpy()
            ),

            calibration_labels=(
                calibration_labels.numpy()
            ),

            test_probabilities=(
                test_probabilities.numpy()
            ),

            test_labels=(
                test_labels.numpy()
            ),

            calibration_ids=(
                calibration_metadata["sha256"]
                .astype(str).to_numpy(dtype=str)
            ),

            test_ids=(
                test_metadata["sha256"]
                .astype(str).to_numpy(dtype=str)
            ),

            class_names=np.array(CLASS_NAMES)

        )

        print("Calibration shape:",
              calibration_probabilities.shape)

        print("Test shape:",
              test_probabilities.shape)

        print("Saved:", output_path)

        del classifier
        del checkpoint
        del calibration_features
        del test_features
        del calibration_probabilities
        del test_probabilities

        gc.collect()

    print("\n" + "=" * 60)
    print("ALL MODEL PROBABILITIES EXPORTED")
    print("=" * 60)


if __name__ == "__main__":

    main()