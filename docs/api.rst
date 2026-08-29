API Reference
=============

.. contents:: Modules
   :local:

combss.linear
-------------

Best subset selection for linear regression.

Two methods are available:

- **Frank-Wolfe method** (``method='fw'``, default): Frank-Wolfe homotopy
  algorithm.  Sparsity is controlled by ``k`` (model size): COMBSS returns
  selected features for each ``k = 1, ..., q`` or can fit one exact ``k``.
  ``lambda_selection`` regularises only the inner selector; ``lambda_refit``
  controls the stored final predictive model.

- **Original method** (``method='original'``): Adam optimiser with a dynamic
  lambda grid, as proposed in Moka et al. (2024).  Sparsity is controlled by
  ``lambda``: a grid of lambda values is searched, and each lambda yields a
  different subset.  The best subset is selected by validation MSE.

.. autoclass:: combss.linear.model
   :members:
   :undoc-members:

combss.logistic
---------------

Best subset selection for binary logistic regression.

Uses the Frank-Wolfe homotopy algorithm with Danskin's envelope gradient and
a warm-started sklearn L-BFGS-B inner solver.

Labels ``y`` must be binary ``{0, 1}``.

.. autoclass:: combss.logistic.model
   :members:
   :undoc-members:

combss.multinomial
------------------

Best subset selection for multinomial logistic regression.

Uses the Frank-Wolfe homotopy algorithm with a baseline-category multinomial
model.  Labels ``y`` must be in ``{1, ..., C}``.

.. autoclass:: combss.multinomial.model
   :members:
   :undoc-members:

combss.cv
---------

Leakage-free nested cross-validation for model-size selection. COMBSS feature
selection is rerun inside every outer training fold, and the final model is
refit on all observations at the chosen size.

.. autofunction:: combss.cv.cross_validate

The historical full-data-selection helper remains available with a
deprecation warning:

.. autofunction:: combss.cv.select_lambda

.. autofunction:: combss.cv.loocv_mse_linear

.. autofunction:: combss.cv.loocv_accuracy

combss.metrics
--------------

Performance metrics for evaluating variable selection.

.. autofunction:: combss.metrics.performance_metrics

.. autofunction:: combss.metrics.binary_confusion_matrix
