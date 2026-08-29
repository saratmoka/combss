"""
combss.multinomial

Public module for best subset selection in multinomial logistic regression
via COMBSS.

Uses the Frank-Wolfe homotopy algorithm with Danskin's envelope gradient
and a warm-started sklearn L-BFGS-B inner solver for the baseline-category
multinomial model.
"""

import numpy as np
import combss._opt_glm as oglm
from combss._params import (
    resolve_lambda_selection,
    resolve_model_sizes,
    reset_fitted_state,
    set_common_result_aliases,
)
from combss._refit import finalize_support_refit
from combss._predict import (
    decision_function_from_stored_model,
    predict_from_stored_model,
    predict_proba_from_stored_model,
)


class model:
    """
    COMBSS model for best subset selection in multinomial logistic regression.

    Attributes
    ----------
    subset : ndarray or None
        Chosen predictor indices (0-indexed). Available for fixed-k or
        validation-selected fits.
    accuracy : float or None
        Validation accuracy for the best subset. Requires validation data.
    coef_ : ndarray or None
        Final coefficients (shape (C, p), zeros for unselected).
    lambda_selection_ : float
        Ridge penalty used only inside COMBSS selection.
    lambda_refit_ : float or None
        Exact ridge penalty used by the stored final model.
    final_model_ : sklearn Pipeline or None
        Stored model used by :meth:`predict` and :meth:`predict_proba`.
    subset_list : list
        Subsets for k = 1, ..., q (0-indexed). May be shorter if early
        stopping was triggered.
    """

    def __init__(self):
        pass

    def predict(self, X):
        """Predict classes from the stored final selected-support model."""
        return predict_from_stored_model(self, X)

    def predict_proba(self, X):
        """Predict class probabilities from the stored final model."""
        return predict_proba_from_stored_model(self, X)

    def decision_function(self, X):
        """Return class scores from the stored final model."""
        return decision_function_from_stored_model(self, X)

    def fit(self, X_train, y_train, X_val=None, y_val=None,
            q=None,
            C=None,
            Niter=25,
            lam_ridge=None,
            alpha=0.01,
            scale=True,
            verbose=True,
            mandatory_features=None,
            inner_tol=1e-4,
            patience=20,
            min_k=20,
            lambda_selection=None,
            k=None,
            refit='ridge',
            lambda_refit=None,
            refit_rule='lambda.min',
            refit_measure=None,
            refit_lambda_grid=None,
            refit_n_folds=10,
            random_state=None,
            standardize_refit=True):
        """
        Fit the COMBSS model for multinomial logistic regression.

        Parameters
        ----------
        X_train : ndarray (n, p)
            Training design matrix (no intercept column).
        y_train : ndarray (n,)
            Class labels in {1, ..., C}.
        X_val : ndarray (n_val, p), optional
            Validation design matrix. When provided, the best subset
            is selected by validation accuracy from the refitted models.
        y_val : ndarray (n_val,), optional
            Validation labels.
        q : int, optional
            Maximum subset size. Defaults to min(n, p).
        k : int, optional
            Exact total model size. Mandatory features count toward this size.
        C : int, optional
            Number of classes. If None, inferred from y_train.
        Niter : int
            Homotopy schedule length; each k receives ``2 * Niter`` updates.
        lam_ridge : float or None
            Deprecated alias for ``lambda_selection``.
        lambda_selection : float or None
            Ridge regularisation inside the COMBSS inner solver. The public
            default is 0; exact model size is controlled by ``k``.
        alpha : float
            Frank-Wolfe step size (default 0.01).
        scale : bool
            Column-normalise X before running (default True).
        verbose : bool
            Print progress (default True).
        mandatory_features : list or None
            1-indexed features to force into every model.
        inner_tol : float
            Inner solver convergence tolerance (default 1e-4).
        patience : int
            Early stopping patience (default 20). Stop if validation
            accuracy has not improved for this many consecutive k values.
            Only active when X_val/y_val are given. Set to None to disable.
        min_k : int
            Minimum k values to evaluate before early stopping can
            trigger (default 20). Capped so min_k + patience <= p.
        refit : {'ridge', 'ridge_cv', 'none'}
            Final selected-support model mode.
        lambda_refit : float or None
            Exact final ridge penalty, zero for unpenalised, or None for
            training-only tuning.
        refit_rule : {'lambda.min', 'lambda.1se'}
            Inner-CV penalty rule.
        refit_measure : {'class', 'deviance'} or None
            Inner-CV measure; defaults to ``class``.
        refit_lambda_grid : array-like or None
            Optional non-negative final-penalty grid.
        refit_n_folds : int
            Number of training-only refit folds.
        random_state : int or None
            Random seed for refit folds.
        standardize_refit : bool
            Standardize selected predictors within every final fit.
        """

        reset_fitted_state(self)
        lambda_selection_value = resolve_lambda_selection(
            lambda_selection=lambda_selection,
            lam_ridge=lam_ridge,
        )
        if hasattr(X_train, "columns"):
            self.feature_names_in_ = np.asarray(X_train.columns, dtype=object)
        elif hasattr(self, "feature_names_in_"):
            del self.feature_names_in_
        X_train = np.asarray(X_train, dtype=float)
        y_train = np.asarray(y_train)
        n, p = X_train.shape
        self.n_features_in_ = p
        q, k, support_sizes = resolve_model_sizes(
            n,
            p,
            q=q,
            k=k,
            mandatory_features=mandatory_features,
        )
        if C is None:
            C = len(np.unique(y_train))

        # Prepend intercept column
        X_fw = np.hstack([np.ones((n, 1)), X_train])

        result = oglm.fw(
            X_fw, y_train,
            q=q,
            Niter=Niter,
            lam=lambda_selection_value,
            alpha=alpha,
            scale=scale,
            verbose=verbose,
            mandatory_features=mandatory_features,
            model_type='multinomial',
            C=C,
            inner_tol=inner_tol,
            k_values=support_sizes,
        )

        self.subset_list = [np.asarray(m, dtype=int) - 1 for m in result.models]
        self.subset_sizes_ = np.asarray(support_sizes, dtype=int)
        self.n_iters_ = np.asarray(result.niters, dtype=int)

        self.lambda_selection_ = lambda_selection_value
        self.lambda_selection = lambda_selection_value
        self.lam_ridge = lambda_selection_value

        self.subset = None
        self.accuracy = None
        self.coef_ = None
        set_common_result_aliases(self, family='multinomial')
        finalize_support_refit(
            self,
            X_train,
            y_train,
            self.subset_list,
            support_sizes,
            family='multinomial',
            p=p,
            fixed_k=k,
            X_val=X_val,
            y_val=y_val,
            refit=refit,
            lambda_refit=lambda_refit,
            refit_rule=refit_rule,
            refit_measure=refit_measure,
            refit_lambda_grid=refit_lambda_grid,
            refit_n_folds=refit_n_folds,
            random_state=random_state,
            standardize=standardize_refit,
            patience=None if k is not None else patience,
            min_k=min_k,
        )
        return self
