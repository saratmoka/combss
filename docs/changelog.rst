Changelog
=========

Unreleased
----------

- Separated the inner selection penalty (``lambda_selection``) from the final
  predictive ridge penalty (``lambda_refit``); deprecated ``lam_ridge``.
- Added exact fixed-``k`` selection and made mandatory variables count toward
  the total model size.
- Corrected Frank-Wolfe execution to run ``2 * Niter`` updates.
- Added stored Gaussian, binomial, and multinomial final models, including
  ``lambda.min`` and ``lambda.1se`` training-only refit tuning.
- Added prediction from stored state with feature-schema validation.
- Added leakage-free nested model-size CV via
  :func:`combss.cv.cross_validate`; deprecated the historical leaky helper.

Version 2.0.0
-------------

- Added binary logistic regression (``combss.logistic``).
- Added multinomial logistic regression (``combss.multinomial``).
- Added Frank-Wolfe homotopy algorithm as the new default method for linear
  regression (``combss.linear.model.fit(method='fw')``).
- Added LOOCV-based ridge penalty selection (``combss.cv``).
- Original Adam + dynamic-lambda method remains available via
  ``combss.linear.model.fit(method='original')``.
- Added ``scikit-learn`` and ``pandas`` as dependencies.

Version 1.1.4
-------------

- Linear regression via Adam optimiser with dynamic lambda grid.
- Performance metrics for variable selection evaluation.
