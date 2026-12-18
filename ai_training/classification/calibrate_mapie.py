import numpy as np

from sklearn.base import BaseEstimator, ClassifierMixin
from mapie.classification import SplitConformalClassifier


# ============================================================
# PROBABILITY CLASSIFIER WRAPPER
# ============================================================

class ProbabilityClassifier(ClassifierMixin, BaseEstimator):

    def fit(self, X, y):

        self.classes_ = np.array([0, 1])

        self.n_features_in_ = 2

        self.fitted_ = True

        return self

    def predict_proba(self, X):

        probabilities = np.asarray(
            X,
            dtype=np.float64
        )

        if probabilities.ndim != 2:
            raise ValueError("Expected a 2D probability array.")

        if probabilities.shape[1] != 2:
            raise ValueError("Expected two classes.")

        return probabilities

    def predict(self, X):

        return self.predict_proba(X).argmax(axis=1)


# ============================================================
# MAPIE CALIBRATION AND PREDICTION
# ============================================================

def evaluate_mapie(
    calibration_probabilities,
    calibration_labels,
    test_probabilities,
    target_coverage
):

    estimator = ProbabilityClassifier()

    # Initializes the probability adapter.
    # No neural network training is performed.

    estimator.fit(
        calibration_probabilities,
        calibration_labels
    )

    conformal_model = SplitConformalClassifier(

        estimator=estimator,

        confidence_level=target_coverage,

        conformity_score="lac",

        prefit=True,

        random_state=42

    )

    # Calibrate using calibration data only.

    conformal_model.conformalize(

        calibration_probabilities,

        calibration_labels

    )

    # Generate prediction sets for unseen test images.

    predictions, prediction_sets = (
        conformal_model.predict_set(
            test_probabilities
        )
    )

    prediction_sets = np.asarray(
        prediction_sets,
        dtype=bool
    )

    # MAPIE returns:
    # samples x classes x confidence levels

    if prediction_sets.ndim == 3:

        if prediction_sets.shape[2] != 1:

            raise ValueError(
                "Expected one coverage level."
            )

        prediction_sets = prediction_sets[:, :, 0]

    expected_shape = (
        len(test_probabilities),
        2
    )

    if prediction_sets.shape != expected_shape:

        raise ValueError(
            f"Unexpected MAPIE output shape: "
            f"{prediction_sets.shape}"
        )

    return prediction_sets