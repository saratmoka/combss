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


def set_common_result_aliases(estimator, family):
    """Populate conventional fitted attributes without breaking old names."""
    estimator.family_ = family
    estimator.subset_list_ = getattr(estimator, "subset_list", None)
    estimator.subset_ = getattr(estimator, "subset", None)
    estimator.best_k_ = (
        int(len(estimator.subset_)) if estimator.subset_ is not None else None
    )
    estimator.intercept_ = None
    estimator.classes_ = None
    estimator.final_model_ = None
    estimator.lambda_refit_ = None
    estimator.lambda_refit_min_ = None
    estimator.lambda_refit_1se_ = None
    estimator.refit_rule_ = None
    estimator.refit_measure_ = None
    estimator.cv_results_ = None
    estimator.preprocessing_ = None

