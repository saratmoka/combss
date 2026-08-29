"""Cross-validation helpers for COMBSS.

``cross_validate`` is the recommended, leakage-free workflow: feature
selection is rerun inside every outer training fold before held-out scoring.

The older ``select_lambda`` helper is retained for compatibility. It selects
features once on the full data and is therefore deprecated for performance
estimation or model-size selection.

Workflow
--------
For each candidate lambda in a grid:
  1. Run COMBSS on the full training data -> selected features S_k for k = 1..q.
  2. For each k, evaluate S_k via LOOCV on the refit step:
       Classification  -- refit LogisticRegression on X[~i, S_k], predict X[i, S_k]
       Linear          -- exact hat-matrix shortcut (no per-fold loop required)
  3. LOOCV score for (lambda, k):
       Classification  -- loocv_acc  (fraction correct; higher is better)
       Linear          -- loocv_mse  (mean squared error; lower is better)

The best lambda is reported both overall (optimising mean LOOCV score across k)
and per-k (optimising LOOCV score for each individual k).

"""

import math
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss, mean_squared_error
import combss._opt_glm as oglm
from combss._refit import _fold_splitter, fit_selected_support
from combss.linear import model as LinearModel
from combss.logistic import model as LogisticModel
from combss.multinomial import model as MultinomialModel


# ================================================================
# Default lambda grid
# ================================================================

DEFAULT_LAMBDA_GRID = np.concatenate([[0.0], np.logspace(-3, 1, 10)])


# ================================================================
# LOOCV MSE for linear regression (exact hat-matrix shortcut)
# ================================================================

def loocv_mse_linear(X_sel, y, lambda_refit=0.0):
    """
    Exact leave-one-out MSE for linear regression via the hat-matrix identity.

    Uses the formula: e_i^{LOO} = (y_i - y_hat_i) / (1 - h_ii)
    where h_ii are the diagonal entries of the hat matrix.

    Cost O(n k^2) -- no per-fold loop required.

    Parameters
    ----------
    X_sel : ndarray (n, k)
        Columns restricted to selected features.
    y : ndarray (n,)
        Continuous response.
    lambda_refit : float
        Ridge penalty on slopes (0 = OLS); intercept is never penalised.

    Returns
    -------
    float : LOOCV mean squared error.
    """
    n = len(y)
    k = X_sel.shape[1]

    A = np.hstack([np.ones((n, 1)), X_sel])

    pen = np.zeros((k + 1, k + 1))
    if lambda_refit > 0.0:
        np.fill_diagonal(pen, 2.0 * lambda_refit * n)
        pen[0, 0] = 0.0

    M = np.linalg.solve(A.T @ A + pen, A.T)
    y_hat = A @ (M @ y)
    h_diag = np.einsum('ij,ji->i', A, M)

    residuals = y - y_hat
    denom = np.clip(1.0 - h_diag, 1e-10, None)
    return float(np.mean((residuals / denom) ** 2))


# ================================================================
# LOOCV accuracy for classification (logit / multinomial)
# ================================================================

def loocv_accuracy(X_sel, y, lambda_refit=0.0):
    """
    Leave-one-out cross-validation accuracy for classification.

    Parameters
    ----------
    X_sel : ndarray (n, k)
        Columns restricted to selected features.
    y : ndarray (n,)
        Class labels.
    lambda_refit : float
        Ridge penalty for the refit model (0 = unpenalised).

    Returns
    -------
    float : fraction of correctly predicted held-out labels.
    """
    n = len(y)
    classes = np.unique(y)
    n_correct = 0
    n_valid = 0

    for i in range(n):
        mask = np.ones(n, dtype=bool)
        mask[i] = False

        X_tr = X_sel[mask]
        y_tr = y[mask]
        X_te = X_sel[i:i + 1]
        y_te = y[i]

        if len(np.unique(y_tr)) < len(classes):
            continue

        if lambda_refit > 0:
            clf = LogisticRegression(
                penalty='l2', C=1.0 / (2.0 * lambda_refit),
                solver='lbfgs', max_iter=5000,
            )
        else:
            clf = LogisticRegression(
                penalty=None, solver='lbfgs', max_iter=5000,
            )

        try:
            clf.fit(X_tr, y_tr)
            n_correct += int(clf.predict(X_te)[0] == y_te)
            n_valid += 1
        except Exception:
            pass

    return n_correct / n_valid if n_valid > 0 else float('nan')


# ================================================================
# Main CV function
# ================================================================

def select_lambda(X, y, q, C=None,
                     lambda_grid=None,
                     Niter=50,
                     alpha=0.01,
                     model_type='multinomial',
                     inner_tol=1e-4,
                     lambda_refit=0.0,
                     verbose=True):
    """
    Select the ridge regularisation penalty via leave-one-out cross-validation.

    For each candidate ridge penalty in lambda_grid, COMBSS selects features
    for k = 1..q on the full data.  Each selected model is then evaluated by
    LOOCV on the refit step.

    Note: this lambda is a ridge penalty on the coefficients in the inner
    solver (lam_ridge in the model classes), NOT the sparsity penalty used
    in the original COMBSS method.

    Parameters
    ----------
    X : ndarray (n, p)
        Feature matrix (no intercept column).
    y : ndarray (n,)
        Response / labels:
        - {1, ..., C} for multinomial
        - {0, 1} for logit
        - real-valued for linear
    q : int
        Maximum subset size.
    C : int or None
        Number of classes (required for logit/multinomial; ignored for linear).
    lambda_grid : array-like or None
        Candidate ridge penalty values (default: [0] + logspace(-3, 1, 10)).
    Niter : int
        COMBSS homotopy iterations (default 50).
    alpha : float
        Frank-Wolfe step size (default 0.01).
    model_type : str
        ``'multinomial'``, ``'logit'``, or ``'linear'``.
    inner_tol : float
        Inner solver tolerance (default 1e-4).
    lambda_refit : float
        Ridge penalty for LOOCV refit (default 0).
    verbose : bool
        Print progress (default True).

    Returns
    -------
    best_lambda : float
        Lambda maximising mean LOOCV accuracy (classification) or
        minimising mean LOOCV MSE (linear).
    best_lambda_per_k : dict
        Best lambda for each k individually.
    results_df : DataFrame
        Columns: lambda, k, loocv_acc/loocv_mse, selected.
    """
    warnings.warn(
        "`select_lambda` selects features on the full data and is deprecated. "
        "Use `combss.cv.cross_validate` for leakage-free model-size selection.",
        FutureWarning,
        stacklevel=2,
    )
    if model_type in ('logit', 'multinomial') and C is None:
        raise ValueError("C (number of classes) is required for logit/multinomial.")

    if lambda_grid is None:
        lambda_grid = DEFAULT_LAMBDA_GRID
    lambda_grid = np.asarray(lambda_grid, dtype=float)

    is_linear = (model_type == 'linear')
    score_col = 'loocv_mse' if is_linear else 'loocv_acc'
    score_label = 'LOOCV MSE' if is_linear else 'LOOCV acc'

    n, p = X.shape
    X_fw = np.hstack([np.ones((n, 1)), X])

    rows = []

    for lam in lambda_grid:
        if verbose:
            print(f"\n{'=' * 55}")
            print(f"lambda = {lam:.5g}")
            print(f"{'=' * 55}")

        result = oglm.fw(
            X_fw, y,
            q=q,
            Niter=Niter,
            lam=lam,
            alpha=alpha,
            scale=True,
            model_type=model_type,
            C=C if C is not None else 2,
            inner_tol=inner_tol,
            verbose=False,
        )

        if verbose:
            print(f"  {'k':>3}  {score_label:>10}  selected features")
            print(f"  {'-' * 50}")

        for k in range(1, q + 1):
            feat_1idx = result.models[k - 1]
            feat_0idx = np.asarray(feat_1idx) - 1

            X_sel = X[:, feat_0idx]

            if is_linear:
                score = loocv_mse_linear(X_sel, y, lambda_refit=lambda_refit)
            else:
                score = loocv_accuracy(X_sel, y, lambda_refit=lambda_refit)

            rows.append({
                'lambda': lam,
                'k': k,
                score_col: score,
                'selected': sorted(feat_1idx.tolist()),
            })

            if verbose:
                print(f"  {k:>3}  {score:>10.4f}  {sorted(feat_1idx.tolist())}")

    results_df = pd.DataFrame(rows)

    if is_linear:
        best_lambda_per_k = {}
        for k in range(1, q + 1):
            sub = results_df[results_df['k'] == k]
            best_lambda_per_k[k] = float(sub.loc[sub[score_col].idxmin(), 'lambda'])
        mean_score = results_df.groupby('lambda')[score_col].mean()
        best_lambda = float(mean_score.idxmin())
    else:
        best_lambda_per_k = {}
        for k in range(1, q + 1):
            sub = results_df[results_df['k'] == k]
            best_lambda_per_k[k] = float(sub.loc[sub[score_col].idxmax(), 'lambda'])
        mean_score = results_df.groupby('lambda')[score_col].mean()
        best_lambda = float(mean_score.idxmax())

    if verbose:
        print(f"\n{'=' * 55}")
        print("Best lambda per k:")
        for k, lam in best_lambda_per_k.items():
            row = results_df[(results_df['lambda'] == lam) & (results_df['k'] == k)].iloc[0]
            print(f"  k={k:>2}  lambda={lam:.5g}  {score_label}={row[score_col]:.4f}"
                  f"  selected={row['selected']}")
        print(f"\nBest lambda overall (mean across k): {best_lambda:.5g}")
        print(f"{'=' * 55}")

    return best_lambda, best_lambda_per_k, results_df


def _resolve_cv_family(family):
    aliases = {
        "linear": "gaussian",
        "gaussian": "gaussian",
        "logit": "binomial",
        "logistic": "binomial",
        "binomial": "binomial",
        "multinomial": "multinomial",
    }
    try:
        return aliases[str(family).lower()]
    except KeyError as error:
        raise ValueError(
            "`family` must be 'gaussian', 'binomial', or 'multinomial'."
        ) from error


def _cv_model_class(family):
    return {
        "gaussian": LinearModel,
        "binomial": LogisticModel,
        "multinomial": MultinomialModel,
    }[family]


def _fit_selection_path(
    X,
    y,
    family,
    q,
    lambda_selection,
    Niter,
    alpha,
    scale,
    mandatory_features,
    inner_tol,
    verbose,
):
    estimator = _cv_model_class(family)()
    kwargs = dict(
        q=q,
        Niter=Niter,
        lambda_selection=lambda_selection,
        alpha=alpha,
        scale=scale,
        mandatory_features=mandatory_features,
        inner_tol=inner_tol,
        patience=None,
        refit="none",
        verbose=verbose,
    )
    if family == "gaussian":
        kwargs["method"] = "fw"
    estimator.fit(X, y, **kwargs)
    return estimator


def _outer_fold_error(fitted, X_valid, y_valid, family, measure):
    support = fitted["support"]
    model = fitted["final_model"]
    X_selected = X_valid[:, support]
    if family == "gaussian":
        return float(mean_squared_error(y_valid, model.predict(X_selected)))
    if measure == "class":
        return float(1.0 - accuracy_score(y_valid, model.predict(X_selected)))
    probability = model.predict_proba(X_selected)
    return float(log_loss(y_valid, probability, labels=np.unique(y_valid)))


def cross_validate(
    X,
    y,
    k_grid=None,
    q=None,
    family="gaussian",
    n_folds=5,
    selection_rule="min",
    cv_measure=None,
    lambda_selection=None,
    mandatory_features=None,
    Niter=25,
    alpha=0.01,
    scale=True,
    inner_tol=1e-4,
    refit="ridge",
    lambda_refit=None,
    refit_rule="lambda.min",
    refit_measure=None,
    refit_lambda_grid=None,
    refit_n_folds=10,
    random_state=None,
    standardize_refit=True,
    verbose=False,
):
    """Select model size with leakage-free nested cross-validation.

    COMBSS selection is rerun on each outer training fold.  For every
    candidate ``k``, the final-model ridge penalty is either the exact
    ``lambda_refit`` supplied by the caller or is tuned using only that outer
    training fold.  The held-out fold is used once for scoring.  After choosing
    ``k``, selection and final refitting are rerun on all observations.

    Parameters
    ----------
    X : array-like of shape (n_samples, n_features)
        Design matrix without an intercept column.
    y : array-like of shape (n_samples,)
        Continuous response or class labels.
    k_grid : array-like of int, optional
        Candidate total model sizes. Defaults to ``1, ..., q``.
    q : int, optional
        Largest candidate size when ``k_grid`` is omitted. Defaults to
        ``min(n, p)``.
    family : {'gaussian', 'binomial', 'multinomial'}
        Model family; ``linear``, ``logit``, and ``logistic`` are aliases.
    n_folds : int, default=5
        Number of outer folds. Classification folds are stratified.
    selection_rule : {'min', '1se'}, default='min'
        Choose minimum mean outer error, or the smallest ``k`` within one
        standard error of the minimum.
    cv_measure : {'mse', 'class', 'deviance'}, optional
        Outer-fold measure. Defaults to MSE for Gaussian and classification
        error for classification families.

    Other parameters are passed to COMBSS selection and selected-support
    refitting.

    Returns
    -------
    model
        A final fitted COMBSS estimator. ``best_k_``, ``outer_cv_results_``,
        ``outer_fold_results_``, and ``selection_rule_`` describe the nested
        CV selection.
    """
    family = _resolve_cv_family(family)
    if refit not in ("ridge", "ridge_cv"):
        raise ValueError("Nested CV requires `refit='ridge'` or 'ridge_cv'.")
    if selection_rule not in ("min", "1se"):
        raise ValueError("`selection_rule` must be 'min' or '1se'.")

    X_names = np.asarray(X.columns, dtype=object) if hasattr(X, "columns") else None
    X_array = np.asarray(X, dtype=float)
    y_array = np.asarray(y)
    if X_array.ndim != 2 or y_array.ndim != 1:
        raise ValueError("`X` must be 2D and `y` must be 1D.")
    if X_array.shape[0] != y_array.shape[0]:
        raise ValueError("`X` and `y` must have the same number of rows.")
    n, p = X_array.shape

    mandatory = [] if mandatory_features is None else mandatory_features
    mandatory_count = len({int(value) for value in mandatory})
    if k_grid is None:
        q = min(n, p) if q is None else q
        k_grid = np.arange(max(1, mandatory_count), int(q) + 1)
    else:
        k_grid = np.asarray(k_grid)
        if k_grid.ndim != 1 or k_grid.size == 0:
            raise ValueError("`k_grid` must contain at least one model size.")
        if np.any(k_grid != k_grid.astype(int)):
            raise ValueError("Every `k_grid` value must be an integer.")
        k_grid = k_grid.astype(int)
    k_grid = np.unique(k_grid)
    if np.any(k_grid < max(1, mandatory_count)) or np.any(k_grid > p):
        raise ValueError(
            "Every `k_grid` value must be feasible and include all mandatory features."
        )
    if q is not None and int(q) < int(np.max(k_grid)):
        raise ValueError("`q` cannot be smaller than the largest `k_grid` value.")
    q_path = int(np.max(k_grid))

    if cv_measure is None:
        cv_measure = "mse" if family == "gaussian" else "class"
    allowed = ("mse", "deviance") if family == "gaussian" else (
        "class",
        "deviance",
    )
    if cv_measure not in allowed:
        raise ValueError(f"`cv_measure` must be one of {allowed} for {family}.")

    splitter = _fold_splitter(y_array, family, n_folds, random_state)
    splits = list(splitter.split(
        X_array,
        y_array if family != "gaussian" else None,
    ))
    minimum_training_size = min(len(train) for train, _ in splits)
    if np.max(k_grid) > min(minimum_training_size, p):
        raise ValueError(
            "The largest `k_grid` value exceeds the size of an outer training fold."
        )

    fold_rows = []
    for fold_number, (train_index, valid_index) in enumerate(splits, start=1):
        X_train = X_array[train_index]
        y_train = y_array[train_index]
        X_valid = X_array[valid_index]
        y_valid = y_array[valid_index]
        path = _fit_selection_path(
            X_train,
            y_train,
            family,
            q_path,
            lambda_selection,
            Niter,
            alpha,
            scale,
            mandatory_features,
            inner_tol,
            False,
        )
        size_to_support = dict(zip(path.subset_sizes_, path.subset_list_))

        for k in k_grid:
            inner_seed = (
                None if random_state is None else int(random_state) + fold_number
            )
            fitted = fit_selected_support(
                X_train,
                y_train,
                size_to_support[int(k)],
                family,
                lambda_refit=lambda_refit,
                refit_rule=refit_rule,
                refit_measure=refit_measure,
                refit_lambda_grid=refit_lambda_grid,
                refit_n_folds=refit_n_folds,
                random_state=inner_seed,
                standardize=standardize_refit,
            )
            error = _outer_fold_error(
                fitted,
                X_valid,
                y_valid,
                family,
                cv_measure,
            )
            fold_rows.append({
                "fold": fold_number,
                "k": int(k),
                "error": error,
                "score": 1.0 - error if cv_measure == "class" else -error,
                "lambda_refit": fitted["lambda_refit"],
                "selected": fitted["support"].tolist(),
                "n_train": len(train_index),
                "n_valid": len(valid_index),
            })
        if verbose:
            print(f"Completed outer fold {fold_number}/{len(splits)}")

    fold_results = pd.DataFrame(fold_rows)
    summary_rows = []
    for k in k_grid:
        errors = fold_results.loc[fold_results["k"] == int(k), "error"].to_numpy()
        std_error = float(np.std(errors, ddof=1)) if len(errors) > 1 else 0.0
        summary_rows.append({
            "k": int(k),
            "mean_error": float(np.mean(errors)),
            "std_error": std_error,
            "se": std_error / math.sqrt(len(errors)),
            "n_folds": len(errors),
        })
    cv_results = pd.DataFrame(summary_rows).sort_values("k").reset_index(drop=True)
    min_index = int(cv_results["mean_error"].idxmin())
    if selection_rule == "min":
        best_k = int(cv_results.loc[min_index, "k"])
    else:
        threshold = float(
            cv_results.loc[min_index, "mean_error"] + cv_results.loc[min_index, "se"]
        )
        best_k = int(cv_results.loc[
            cv_results["mean_error"] <= threshold, "k"
        ].min())

    final_X = X if X_names is not None else X_array
    final_estimator = _cv_model_class(family)()
    final_kwargs = dict(
        k=best_k,
        q=max(q_path, best_k),
        Niter=Niter,
        lambda_selection=lambda_selection,
        alpha=alpha,
        scale=scale,
        mandatory_features=mandatory_features,
        inner_tol=inner_tol,
        patience=None,
        refit=refit,
        lambda_refit=lambda_refit,
        refit_rule=refit_rule,
        refit_measure=refit_measure,
        refit_lambda_grid=refit_lambda_grid,
        refit_n_folds=refit_n_folds,
        random_state=random_state,
        standardize_refit=standardize_refit,
        verbose=False,
    )
    if family == "gaussian":
        final_kwargs["method"] = "fw"
    final_estimator.fit(final_X, y_array, **final_kwargs)
    final_estimator.outer_cv_results_ = cv_results
    final_estimator.outer_fold_results_ = fold_results
    final_estimator.selection_rule_ = selection_rule
    final_estimator.cv_measure_ = cv_measure
    final_estimator.outer_n_folds_ = len(splits)
    return final_estimator


select_model = cross_validate
