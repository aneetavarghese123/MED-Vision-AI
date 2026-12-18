import numpy as np
import torch

from torchcp.classification.predictor import SplitPredictor
from torchcp.classification.score import LAC


# ============================================================
# TORCHCP CALIBRATION AND PREDICTION
# ============================================================

def evaluate_torchcp(

    calibration_probabilities,

    calibration_labels,

    test_probabilities,

    target_coverage

):

    torch.manual_seed(42)

    calibration_tensor = torch.tensor(

        calibration_probabilities,

        dtype=torch.float64,

        device="cpu"

    )

    calibration_label_tensor = torch.tensor(

        calibration_labels,

        dtype=torch.long,

        device="cpu"

    )

    test_tensor = torch.tensor(

        test_probabilities,

        dtype=torch.float64,

        device="cpu"

    )

    # Identity transformation because the inputs
    # are already probabilities.

    score_function = LAC(

        score_type="identity"

    )

    predictor = SplitPredictor(

        score_function=score_function,

        model=None,

        temperature=1

    )

    alpha = round(

        1.0 - target_coverage,

        10

    )

    # Calculate the conformal threshold.

    with torch.inference_mode():

        predictor.calculate_threshold(

            calibration_tensor,

            calibration_label_tensor,

            alpha

        )

        prediction_sets = predictor.predict_with_logits(

            test_tensor

        )

    # Convert TorchCP prediction sets to NumPy.

    if isinstance(prediction_sets, torch.Tensor):

        prediction_sets = (

            prediction_sets

            .detach()

            .cpu()

            .numpy()

        )

        if not np.isin(
            prediction_sets,
            [0, 1]
        ).all():

            raise ValueError(
                "Unexpected TorchCP prediction set values."
            )

        prediction_sets = prediction_sets.astype(bool)

    elif isinstance(prediction_sets, list):

        # Support a list of class-index prediction sets.

        converted_sets = np.zeros(

            (len(test_probabilities), 2),

            dtype=bool

        )

        for index, selected_classes in enumerate(
            prediction_sets
        ):

            if isinstance(selected_classes, torch.Tensor):

                selected_classes = (
                    selected_classes.cpu().numpy()
                )

            for class_index in selected_classes:

                class_index = int(class_index)

                if class_index not in [0, 1]:

                    raise ValueError(
                        "Invalid prediction set class."
                    )

                converted_sets[index, class_index] = True

        prediction_sets = converted_sets

    else:

        raise TypeError(

            "Unexpected TorchCP output type: "

            + str(type(prediction_sets))

        )

    expected_shape = (

        len(test_probabilities),

        2

    )

    if prediction_sets.shape != expected_shape:

        raise ValueError(

            f"Unexpected TorchCP output shape: "

            f"{prediction_sets.shape}"

        )

    threshold = predictor.q_hat

    if isinstance(threshold, torch.Tensor):

        threshold = threshold.detach().cpu().item()

    return prediction_sets, float(threshold)