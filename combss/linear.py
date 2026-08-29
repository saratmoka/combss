"""
combss.linear

Public module for best subset selection in linear regression via COMBSS.

Provides two methods:
- ``method='fw'`` (default, Frank-Wolfe): homotopy algorithm from the
  COMBSS-GLM framework (Mathur, Liquet, Muller & Moka, 2026). Uses a closed-form inner
  solver with Danskin's envelope gradient and auto-calibrated penalty schedule.
- ``method='original'``: Adam optimiser with dynamic lambda grid, as proposed
  in Moka et al. (2024). This is the implementation from combss versions <= 1.1.

Both methods are accessed through the ``model`` class.
"""

import numpy as np
import combss._opt_lm as olm
import combss._opt_glm as oglm
from combss._params import (
    resolve_lambda_selection,
    resolve_model_sizes,
    reset_fitted_state,
    set_common_result_aliases,
)
from combss._refit import finalize_support_refit
from combss._predict import predict_from_stored_model


class model:
    """
    COMBSS model for best subset selection in linear regression.

    Attributes
    ----------
    subset : ndarray or None
        Chosen predictor indices (0-indexed). Available for fixed-k or
        validation-selected fits.
    mse : float or None
        Validation MSE for the best subset. Requires validation data.
    coef_ : ndarray or None
        Final coefficients (length p, zeros for unselected). Available when a
        final model is fitted.
    subset_list : list
        Frank-Wolfe subsets for the requested model sizes, or original-method
        subsets across its lambda grid (0-indexed).
    lambda_selection_ : float
        Ridge penalty used only inside COMBSS selection.
    lambda_refit_ : float or None
        Exact ridge penalty used by the final predictive model.
    final_model_ : sklearn Pipeline or None
        Stored selected-support model used by :meth:`predict`.

    lambda_ : float
        Optimal selection lambda for ``method='original'``.
    lambda_list : list
        Selection lambda grid for ``method='original'``.
    """

    def __init__(self):
        pass

    def predict(self, X):
        """Predict from the stored final selected-support model."""
        return predict_from_stored_model(self, X)

    def fit(self, X_train, y_train, X_val=None, y_val=None,
            q=None,
            method='fw',
            # --- Frank-Wolfe method parameters ---
            Niter=25,
            lam_ridge=None,
            alpha=0.01,
            scale=True,
            verbose=True,
            mandatory_features=None,
            inner_tol=1e-4,
            patience=20,
            min_k=20,
            # --- Original method parameters ---
            nlam=50,
            t_init=[],
            scaling=True,
            tau=0.5,
            delta_frac=1,
            eta=0.001,
            gd_patience=10,
            gd_maxiter=1000,
            gd_tol=1e-5,
            cg_maxiter=None,
            cg_tol=1e-5,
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
        Fit the COMBSS model for linear regression.

        Parameters
        ----------
        X_train : ndarray (n_train, p)
            Training design matrix.
        y_train : ndarray (n_train,)
            Training response vector.
        X_val : ndarray (n_val, p), optional
            Validation design matrix. Required for method='original'.
            Optional for method='fw'; when provided, the best subset
            is selected by validation MSE from the refitted models.
        y_val : ndarray (n_val,), optional
            Validation response. Required for method='original'.
        q : int, optional
            Maximum subset size. Defaults to min(n, p).
        k : int, optional
            Exact total model size. Mandatory features count toward this size.
            A fixed-k fit creates a final model unless ``refit='none'``.
        method : str
            ``'fw'`` (default) for the Frank-Wolfe homotopy algorithm, or
            ``'original'`` for the Adam + dynamic lambda grid method.

        Frank-Wolfe method parameters (method='fw')
        -------------------------------------
        Niter : int
            Homotopy schedule length (default 25). COMBSS performs exactly
            ``2 * Niter`` Frank-Wolfe updates for each requested k.
        lam_ridge : float or None
            Deprecated alias for ``lambda_selection``.
        lambda_selection : float or None
            Ridge regularisation inside the COMBSS inner solver. The public
            default is 0. This does not determine sparsity; ``k`` does.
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
            Early stopping patience (default 20). When validation data is
            provided, stop if validation MSE has not improved for this many
            consecutive k values. Only active when X_val/y_val are given.
            Set to None to disable early stopping.
        min_k : int
            Minimum number of k values to evaluate before early stopping
            can trigger (default 20). Together with patience, the total
            k values evaluated is at least min(min_k + patience, q),
            capped by the evaluated model-size path.
        refit : {'ridge', 'ridge_cv', 'none'}
            Final selected-support model mode. ``ridge_cv`` is an alias for
            ``ridge``; use ``none`` for selection only.
        lambda_refit : float or None
            Final-model ridge penalty. A non-negative number is used exactly,
            zero requests an unpenalised fit, and None tunes using only the
            training data.
        refit_rule : {'lambda.min', 'lambda.1se'}
            Rule used when tuning ``lambda_refit`` (default ``lambda.min``).
        refit_measure : str or None
            Inner-CV measure. Defaults to ``mse`` for linear regression.
        refit_lambda_grid : array-like or None
            Optional non-negative candidate grid for refit tuning.
        refit_n_folds : int
            Number of training-only refit folds (default 10).
        random_state : int or None
            Random seed for refit folds.
        standardize_refit : bool
            Standardize selected predictors within every final fit.

        Original method parameters (method='original')
        -----------------------------------------------
        nlam : int
            Number of lambda values in the dynamic grid (default 50).
        t_init : array-like
            Initial t vector (default centre of hypercube).
        scaling : bool
            Enable feature scaling (default True).
        tau : float
            Threshold parameter (default 0.5).
        delta_frac : float
            n/delta in the objective function (default 1).
        eta : float
            Truncation parameter (default 0.001).
        gd_patience : int
            Patience for Adam termination (default 10).
        gd_maxiter : int
            Maximum Adam iterations (default 1000).
        gd_tol : float
            Adam convergence tolerance (default 1e-5).
        cg_maxiter : int or None
            Conjugate gradient max iterations (default n_train).
        cg_tol : float
            Conjugate gradient tolerance (default 1e-5).
        """

        reset_fitted_state(self)
        if method == 'fw':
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
                model_type='linear',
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
            self.mse = None
            self.coef_ = None
            set_common_result_aliases(self, family='gaussian')
            finalize_support_refit(
                self,
                X_train,
                y_train,
                self.subset_list,
                support_sizes,
                family='gaussian',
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

        elif method == 'original':
            if X_val is None or y_val is None:
                raise ValueError("X_val and y_val are required when method='original'.")

            print("Fitting the model ...")
            result = olm.bss(X_train, y_train, X_val, y_val,
                             t_init=t_init,
                             q=q,
                             scaling=scaling,
                             tau=tau,
                             delta_frac=delta_frac,
                             nlam=nlam,
                             eta=eta,
                             patience=gd_patience,
                             gd_maxiter=gd_maxiter,
                             gd_tol=gd_tol,
                             cg_maxiter=cg_maxiter,
                             cg_tol=cg_tol)
            print("Fitting is complete")
            self.subset = result["subset"]
            self.mse = result["mse"]
            self.coef_ = result["coef"]
            self.subset_list = result["subset_list"]
            self.lambda_list = result["lambda_list"]
            self.lambda_ = result["lambda"]

        else:
            raise ValueError(f"Unknown method '{method}'. Use 'fw' or 'original'.")

        if method == 'original':
            self.lambda_selection_ = None
            self.lambda_selection = None
            self.lam_ridge = None
        set_common_result_aliases(self, family='gaussian')
        return self
