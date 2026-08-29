"""Prediction helpers shared by the public COMBSS estimators."""

import numpy as np


def selected_prediction_matrix(estimator, X):
    """Validate the input schema and return the stored support's columns."""
    if getattr(estimator, "final_model_", None) is None:
        raise RuntimeError(
            "This COMBSS fit has no final predictive model. Fit with a fixed "
            "`k` or validation data and use `refit='ridge'`."
        )
    if getattr(estimator, "subset_", None) is None:
        raise RuntimeError("This COMBSS fit has no selected support to predict with.")

    expected_names = getattr(estimator, "feature_names_in_", None)
    if expected_names is not None:
        if not hasattr(X, "columns"):
            raise ValueError(
                "The model was fitted with named columns; `X` must provide the "
                "same columns in the same order."
            )
        received_names = np.asarray(X.columns, dtype=object)
        if not np.array_equal(received_names, expected_names):
            raise ValueError(
                "Prediction columns must exactly match the training columns "
                "and their order."
            )

    X_array = np.asarray(X, dtype=float)
    if X_array.ndim != 2:
        raise ValueError("`X` must be a two-dimensional design matrix.")
    if X_array.shape[1] != estimator.n_features_in_:
        raise ValueError(
            f"`X` has {X_array.shape[1]} columns; the fitted model expects "
            f"{estimator.n_features_in_}."
        )
    return X_array[:, np.asarray(estimator.subset_, dtype=int)]


def predict_from_stored_model(estimator, X):
    """Predict without refitting or changing the stored estimator state."""
    X_selected = selected_prediction_matrix(estimator, X)
    return estimator.final_model_.predict(X_selected)


def predict_proba_from_stored_model(estimator, X):
    """Return class probabilities from the stored selected-support model."""
    if getattr(estimator, "family_", None) == "gaussian":
        raise AttributeError("Gaussian COMBSS models do not provide probabilities.")
    X_selected = selected_prediction_matrix(estimator, X)
    return estimator.final_model_.predict_proba(X_selected)


def decision_function_from_stored_model(estimator, X):
    """Return classification scores from the stored selected-support model."""
    if getattr(estimator, "family_", None) == "gaussian":
        raise AttributeError("Gaussian COMBSS models do not have decision scores.")
    X_selected = selected_prediction_matrix(estimator, X)
    return estimator.final_model_.decision_function(X_selected)
