"""Final selected-support GLM fitting and refit-lambda cross-validation."""

import math

import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, log_loss, mean_squared_error
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


DEFAULT_REFIT_LAMBDA_GRID = np.concatenate(
    ([0.0], np.logspace(-4, 1, 12))
)


def _unpenalized_logistic_value():
    """Return the spelling supported across scikit-learn >= 1.0."""
    version = tuple(
        int(part) for part in sklearn.__version__.split(".")[:2]
    )
    return None if version >= (1, 2) else "none"


def default_refit_measure(family):
    """Return the paper-compatible validation measure for a model family."""
    return "mse" if family == "gaussian" else "class"


def validate_refit_options(refit, lambda_refit, refit_rule, refit_measure, family):
    """Validate and normalise public final-refit options."""
    if refit == "ridge_cv":
        refit = "ridge"
    if refit not in ("ridge", "none"):
        raise ValueError("`refit` must be 'ridge', 'ridge_cv', or 'none'.")
    if refit_rule not in ("lambda.min", "lambda.1se"):
        raise ValueError("`refit_rule` must be 'lambda.min' or 'lambda.1se'.")
    if refit_measure is None:
        refit_measure = default_refit_measure(family)
    allowed_measures = ("mse", "deviance") if family == "gaussian" else (
        "class",
        "deviance",
    )
    if refit_measure not in allowed_measures:
        raise ValueError(
            f"`refit_measure` must be one of {allowed_measures} for {family}."
        )
    if lambda_refit is not None:
        if (
            not isinstance(lambda_refit, (int, float, np.number))
            or not math.isfinite(float(lambda_refit))
            or float(lambda_refit) < 0
        ):
            raise ValueError("`lambda_refit` must be non-negative or None.")
        lambda_refit = float(lambda_refit)
    return refit, lambda_refit, refit_rule, refit_measure


def _lambda_to_backend(lambda_refit, n_samples, family):
    """Map glmnet-style lambda units to the sklearn estimator parameter.

    The public objective uses a mean data-fit term plus
    ``lambda_refit / 2 * ||beta||^2``.  sklearn's Ridge therefore receives
    ``alpha = n * lambda_refit`` and LogisticRegression receives
    ``C = 1 / (n * lambda_refit)``.
    """
    if lambda_refit == 0:
        return None
    if family == "gaussian":
        return float(n_samples * lambda_refit)
    return float(1.0 / (n_samples * lambda_refit))


def _make_refit_pipeline(family, lambda_refit, n_samples, standardize):
    backend_value = _lambda_to_backend(lambda_refit, n_samples, family)
    if family == "gaussian":
        estimator = (
            LinearRegression()
            if lambda_refit == 0
            else Ridge(alpha=backend_value)
        )
    else:
        kwargs = {
            "solver": "lbfgs",
            "max_iter": 5000,
        }
        if family == "multinomial":
            kwargs["multi_class"] = "multinomial"
        if lambda_refit == 0:
            estimator = LogisticRegression(
                penalty=_unpenalized_logistic_value(),
                **kwargs,
            )
        else:
            estimator = LogisticRegression(
                penalty="l2",
                C=backend_value,
                **kwargs,
            )

    steps = []
    if standardize:
        steps.append(("scale", StandardScaler()))
    steps.append(("model", estimator))
    return Pipeline(steps), backend_value


def fit_refit_model(X, y, family, lambda_refit, standardize=True):
    """Fit one final predictive model at exactly ``lambda_refit``."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    if X.ndim != 2 or X.shape[1] < 1:
        raise ValueError("The selected-support matrix must have at least one column.")

    pipeline, backend_value = _make_refit_pipeline(
        family,
        float(lambda_refit),
        X.shape[0],
        standardize,
    )
    pipeline.fit(X, y)

    estimator = pipeline.named_steps["model"]
    if family == "gaussian":
        coef_scaled = np.asarray(estimator.coef_, dtype=float).reshape(1, -1)
        intercept_scaled = np.asarray([estimator.intercept_], dtype=float)
        classes = None
    else:
        coef_scaled = np.asarray(estimator.coef_, dtype=float)
        intercept_scaled = np.asarray(estimator.intercept_, dtype=float)
        classes = np.asarray(estimator.classes_)

    if standardize:
        scaler = pipeline.named_steps["scale"]
        means = np.asarray(scaler.mean_, dtype=float)
        scales = np.asarray(scaler.scale_, dtype=float)
    else:
        means = np.zeros(X.shape[1], dtype=float)
        scales = np.ones(X.shape[1], dtype=float)

    coef_raw = coef_scaled / scales[np.newaxis, :]
    intercept_raw = intercept_scaled - coef_raw @ means

    if family == "gaussian":
        coef_raw = coef_raw.ravel()
        intercept_raw = float(intercept_raw[0])
    elif family == "binomial":
        coef_raw = coef_raw.ravel()
        intercept_raw = float(intercept_raw[0])

    return {
        "final_model": pipeline,
        "coef_selected": coef_raw,
        "intercept": intercept_raw,
        "classes": classes,
        "preprocessing": {
            "standardize": bool(standardize),
            "mean": means,
            "scale": scales,
        },
        "C_refit": backend_value if family != "gaussian" else None,
        "alpha_refit": backend_value if family == "gaussian" else None,
    }


def _fold_splitter(y, family, n_folds, random_state):
    if int(n_folds) < 2:
        raise ValueError("`refit_n_folds` must be at least 2.")
    if family == "gaussian":
        n_splits = min(int(n_folds), len(y))
        if n_splits < 2:
            raise ValueError("At least two observations are required for refit CV.")
        return KFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    _, counts = np.unique(y, return_counts=True)
    n_splits = min(int(n_folds), int(np.min(counts)))
    if n_splits < 2:
        raise ValueError(
            "Every class needs at least two observations for stratified refit CV."
        )
    return StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state,
    )


def tune_refit_lambda(
    X,
    y,
    family,
    refit_rule="lambda.min",
    refit_measure=None,
    lambda_grid=None,
    n_folds=10,
    random_state=None,
    standardize=True,
):
    """Choose the final-model ridge penalty using training-only CV."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    refit_measure = refit_measure or default_refit_measure(family)
    grid = DEFAULT_REFIT_LAMBDA_GRID if lambda_grid is None else lambda_grid
    grid = np.unique(np.asarray(grid, dtype=float))
    if grid.ndim != 1 or grid.size == 0 or np.any(~np.isfinite(grid)):
        raise ValueError("`refit_lambda_grid` must contain finite numeric values.")
    if np.any(grid < 0):
        raise ValueError("`refit_lambda_grid` values must be non-negative.")

    splitter = _fold_splitter(y, family, n_folds, random_state)
    split_iter = list(
        splitter.split(X, y if family != "gaussian" else None)
    )
    all_classes = np.unique(y) if family != "gaussian" else None
    rows = []

    for lambda_value in grid:
        fold_errors = []
        for train_idx, valid_idx in split_iter:
            fitted = fit_refit_model(
                X[train_idx],
                y[train_idx],
                family,
                lambda_value,
                standardize=standardize,
            )
            model = fitted["final_model"]
            if family == "gaussian":
                pred = model.predict(X[valid_idx])
                error = mean_squared_error(y[valid_idx], pred)
            elif refit_measure == "class":
                pred = model.predict(X[valid_idx])
                error = 1.0 - accuracy_score(y[valid_idx], pred)
            else:
                prob = model.predict_proba(X[valid_idx])
                error = log_loss(y[valid_idx], prob, labels=all_classes)
            fold_errors.append(float(error))

        fold_errors = np.asarray(fold_errors, dtype=float)
        std_error = float(np.std(fold_errors, ddof=1)) if len(fold_errors) > 1 else 0.0
        rows.append(
            {
                "lambda": float(lambda_value),
                "mean_error": float(np.mean(fold_errors)),
                "std_error": std_error,
                "se": std_error / math.sqrt(len(fold_errors)),
                "n_folds": int(len(fold_errors)),
                "fold_errors": fold_errors.tolist(),
            }
        )

    results = pd.DataFrame(rows).sort_values("lambda").reset_index(drop=True)
    min_index = int(results["mean_error"].idxmin())
    lambda_min = float(results.loc[min_index, "lambda"])
    threshold = float(
        results.loc[min_index, "mean_error"] + results.loc[min_index, "se"]
    )
    eligible = results.loc[results["mean_error"] <= threshold, "lambda"]
    lambda_1se = float(eligible.max())
    selected = lambda_min if refit_rule == "lambda.min" else lambda_1se

    return {
        "lambda_refit": selected,
        "lambda_refit_min": lambda_min,
        "lambda_refit_1se": lambda_1se,
        "cv_results": results,
    }


def fit_selected_support(
    X,
    y,
    support,
    family,
    lambda_refit=None,
    refit_rule="lambda.min",
    refit_measure=None,
    refit_lambda_grid=None,
    refit_n_folds=10,
    random_state=None,
    standardize=True,
):
    """Tune if needed, then fit the selected-support final model."""
    X = np.asarray(X, dtype=float)
    support = np.asarray(support, dtype=int)
    X_selected = X[:, support]

    if lambda_refit is None:
        tuning = tune_refit_lambda(
            X_selected,
            y,
            family,
            refit_rule=refit_rule,
            refit_measure=refit_measure,
            lambda_grid=refit_lambda_grid,
            n_folds=refit_n_folds,
            random_state=random_state,
            standardize=standardize,
        )
        selected_lambda = tuning["lambda_refit"]
    else:
        selected_lambda = float(lambda_refit)
        tuning = {
            "lambda_refit": selected_lambda,
            "lambda_refit_min": None,
            "lambda_refit_1se": None,
            "cv_results": None,
        }

    fitted = fit_refit_model(
        X_selected,
        y,
        family,
        selected_lambda,
        standardize=standardize,
    )
    fitted.update(tuning)
    fitted["support"] = support
    return fitted


def expand_selected_coefficients(coef_selected, support, p, family):
    """Return coefficients in the documented full-predictor representation."""
    support = np.asarray(support, dtype=int)
    if family == "multinomial":
        coef_selected = np.asarray(coef_selected, dtype=float)
        full = np.zeros((coef_selected.shape[0], p), dtype=float)
        full[:, support] = coef_selected
        return full
    full = np.zeros(p, dtype=float)
    full[support] = np.asarray(coef_selected, dtype=float)
    return full


def apply_refit_result(estimator, fitted, p, refit_rule, refit_measure):
    """Attach one selected-support refit result to a public estimator."""
    estimator.final_model_ = fitted["final_model"]
    estimator.coef_ = expand_selected_coefficients(
        fitted["coef_selected"], fitted["support"], p, estimator.family_
    )
    estimator.intercept_ = fitted["intercept"]
    estimator.classes_ = fitted["classes"]
    estimator.preprocessing_ = fitted["preprocessing"]
    estimator.lambda_refit_ = fitted["lambda_refit"]
    estimator.lambda_refit_min_ = fitted["lambda_refit_min"]
    estimator.lambda_refit_1se_ = fitted["lambda_refit_1se"]
    estimator.C_refit_ = fitted["C_refit"]
    estimator.alpha_refit_ = fitted["alpha_refit"]
    estimator.refit_rule_ = refit_rule
    estimator.refit_measure_ = refit_measure
    estimator.cv_results_ = fitted["cv_results"]


def finalize_support_refit(
    estimator,
    X,
    y,
    supports,
    support_sizes,
    family,
    p,
    fixed_k=None,
    X_val=None,
    y_val=None,
    refit="ridge",
    lambda_refit=None,
    refit_rule="lambda.min",
    refit_measure=None,
    refit_lambda_grid=None,
    refit_n_folds=10,
    random_state=None,
    standardize=True,
    patience=None,
    min_k=1,
):
    """Choose a support when needed and attach its final predictive model."""
    refit, lambda_refit, refit_rule, refit_measure = validate_refit_options(
        refit,
        lambda_refit,
        refit_rule,
        refit_measure,
        family,
    )
    estimator.refit_ = refit
    estimator.refit_rule_ = refit_rule
    estimator.refit_measure_ = refit_measure
    estimator.refit_results_by_k_ = None

    supports = [np.asarray(s, dtype=int) for s in supports]
    support_sizes = [int(k) for k in support_sizes]
    if len(supports) != len(support_sizes):
        raise ValueError("Support values and support sizes must have equal length.")

    has_validation = X_val is not None or y_val is not None
    if has_validation and (X_val is None or y_val is None):
        raise ValueError("`X_val` and `y_val` must be supplied together.")
    if has_validation:
        X_val = np.asarray(X_val, dtype=float)
        y_val = np.asarray(y_val)

    if fixed_k is not None:
        if int(fixed_k) not in support_sizes:
            raise ValueError("The requested fixed `k` was not produced by selection.")
        candidate_indices = [support_sizes.index(int(fixed_k))]
    elif has_validation:
        candidate_indices = list(range(len(supports)))
    else:
        # Selection-path-only calls intentionally have no best model.
        return estimator

    if refit == "none":
        if fixed_k is None and has_validation:
            raise ValueError("Validation-based k selection requires a final refit model.")
        chosen_index = candidate_indices[0]
        estimator.subset = supports[chosen_index]
        estimator.subset_ = estimator.subset
        estimator.best_k_ = support_sizes[chosen_index]
        estimator.best_k = estimator.best_k_
        return estimator

    fitted_by_index = {}
    metric_values = []
    evaluated_indices = []
    best_metric = np.inf if family == "gaussian" else -np.inf
    no_improve = 0

    for index in candidate_indices:
        support = supports[index]
        fitted = fit_selected_support(
            X,
            y,
            support,
            family,
            lambda_refit=lambda_refit,
            refit_rule=refit_rule,
            refit_measure=refit_measure,
            refit_lambda_grid=refit_lambda_grid,
            refit_n_folds=refit_n_folds,
            random_state=random_state,
            standardize=standardize,
        )
        fitted_by_index[index] = fitted
        evaluated_indices.append(index)

        if has_validation:
            pred = fitted["final_model"].predict(X_val[:, support])
            if family == "gaussian":
                metric = float(mean_squared_error(y_val, pred))
                improved = metric < best_metric
            else:
                metric = float(accuracy_score(y_val, pred))
                improved = metric > best_metric
            metric_values.append(metric)
            if improved:
                best_metric = metric
                no_improve = 0
            else:
                no_improve += 1

            current_k = support_sizes[index]
            if (
                fixed_k is None
                and patience is not None
                and current_k >= min_k
                and no_improve >= patience
            ):
                break

    if has_validation:
        local_best = (
            int(np.argmin(metric_values))
            if family == "gaussian"
            else int(np.argmax(metric_values))
        )
        chosen_index = evaluated_indices[local_best]
        if family == "gaussian":
            estimator.mse = metric_values[local_best]
            estimator.mse_path = np.asarray(metric_values)
        else:
            estimator.accuracy = metric_values[local_best]
            estimator.accuracy_path = np.asarray(metric_values)

        if len(evaluated_indices) < len(supports):
            keep = len(evaluated_indices)
            estimator.subset_list = estimator.subset_list[:keep]
            estimator.subset_list_ = estimator.subset_list
            support_sizes = support_sizes[:keep]
            estimator.subset_sizes_ = np.asarray(support_sizes, dtype=int)
            if hasattr(estimator, "n_iters_"):
                estimator.n_iters_ = estimator.n_iters_[:keep]
    else:
        chosen_index = candidate_indices[0]

    estimator.subset = supports[chosen_index]
    estimator.subset_ = estimator.subset
    estimator.best_k_ = support_sizes[chosen_index]
    estimator.best_k = estimator.best_k_
    estimator.refit_results_by_k_ = {
        support_sizes[index]: fitted_by_index[index] for index in evaluated_indices
    }
    apply_refit_result(
        estimator,
        fitted_by_index[chosen_index],
        p,
        refit_rule,
        refit_measure,
    )
    return estimator
