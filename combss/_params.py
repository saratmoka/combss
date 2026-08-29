"""Shared public-parameter validation for the COMBSS estimators."""

import math
import numbers
import warnings


def resolve_lambda_selection(lambda_selection=None, lam_ridge=None):
    """Resolve the selection-ridge penalty and its deprecated alias.

    ``None`` is used internally to distinguish an omitted argument from an
    explicitly supplied zero.  The public default remains zero.
    """
    if lam_ridge is not None:
        warnings.warn(
            "`lam_ridge` is deprecated; use `lambda_selection` instead.",
            FutureWarning,
            stacklevel=3,
        )

    if lambda_selection is not None and lam_ridge is not None:
        if float(lambda_selection) != float(lam_ridge):
            raise ValueError(
                "`lambda_selection` and deprecated `lam_ridge` must agree "
                "when both are supplied."
            )

    value = (
        lambda_selection
        if lambda_selection is not None
        else lam_ridge if lam_ridge is not None else 0.0
    )
    if not isinstance(value, numbers.Real) or not math.isfinite(float(value)):
        raise ValueError("`lambda_selection` must be a finite numeric value.")
    if float(value) < 0:
        raise ValueError("`lambda_selection` must be non-negative.")
    return float(value)


def resolve_model_sizes(n, p, q=None, k=None, mandatory_features=None):
    """Validate path/fixed model sizes and return the sizes to select."""
    mandatory = [] if mandatory_features is None else mandatory_features
    if any(
        isinstance(value, bool) or not isinstance(value, numbers.Integral)
        for value in mandatory
    ):
        raise ValueError("`mandatory_features` must contain integer indices.")
    mandatory_count = len({int(value) for value in mandatory})

    if k is not None:
        if isinstance(k, bool) or not isinstance(k, numbers.Integral):
            raise ValueError("`k` must be an integer model size.")
        k = int(k)
        if k < 1 or k > min(n, p):
            raise ValueError("`k` must be between 1 and min(n, p).")

    if q is None:
        q = k if k is not None else min(n, p)
    if isinstance(q, bool) or not isinstance(q, numbers.Integral):
        raise ValueError("`q` must be an integer model size.")
    q = int(q)
    if q < 1 or q > p:
        raise ValueError("`q` must be between 1 and the number of predictors.")
    if k is not None and k > q:
        raise ValueError("`k` cannot exceed `q`.")
    if q < mandatory_count:
        raise ValueError(
            "`q` cannot be smaller than the number of mandatory features."
        )

    first_k = max(1, mandatory_count)
    support_sizes = [k] if k is not None else list(range(first_k, q + 1))
    return q, k, support_sizes


def reset_fitted_state(estimator):
    """Clear result attributes so repeated calls cannot retain stale state."""
    for name in (
        "subset_",
        "best_k_",
        "intercept_",
        "classes_",
        "final_model_",
        "lambda_refit_",
        "lambda_refit_min_",
        "lambda_refit_1se_",
        "C_refit_",
        "alpha_refit_",
        "refit_rule_",
        "refit_measure_",
        "cv_results_",
        "preprocessing_",
        "refit_results_by_k_",
    ):
        setattr(estimator, name, None)


def set_common_result_aliases(estimator, family):
    """Populate conventional fitted attributes without breaking old names."""
    estimator.family_ = family
    estimator.subset_list_ = getattr(estimator, "subset_list", None)
    estimator.subset_ = getattr(estimator, "subset", None)
    existing_best_k = getattr(estimator, "best_k_", None)
    estimator.best_k_ = (
        existing_best_k
        if existing_best_k is not None
        else int(len(estimator.subset_)) if estimator.subset_ is not None else None
    )
    defaults = {
        "intercept_": None,
        "classes_": None,
        "final_model_": None,
        "lambda_refit_": None,
        "lambda_refit_min_": None,
        "lambda_refit_1se_": None,
        "C_refit_": None,
        "alpha_refit_": None,
        "refit_rule_": None,
        "refit_measure_": None,
        "cv_results_": None,
        "preprocessing_": None,
    }
    for name, value in defaults.items():
        if not hasattr(estimator, name):
            setattr(estimator, name, value)
