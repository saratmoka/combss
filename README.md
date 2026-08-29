<img src="combss_logo.png" alt="COMBSS Logo" width="200" style="
    border-radius: 6px;
    box-shadow: 0 3px 6px rgba(0,0,0,0.1);
    filter: drop-shadow(0 2px 2px rgba(0,0,0,0.05));
">

# COMBSS: Best Subset Selection for Generalised Linear Models

[![PyPI version](https://img.shields.io/pypi/v/combss)](https://pypi.org/project/combss/)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://github.com/saratmoka/combss/blob/main/LICENSE)

Python implementation of **COMBSS** (Continuous Optimisation for Best Subset Selection) for generalised linear models. COMBSS reformulates the NP-hard discrete subset selection problem as a continuous optimisation over the hypercube [0,1]^p, making it scalable to high-dimensional settings with p >> n.

**Supported model types:**
- **Linear regression** (continuous response)
- **Binary logistic regression** (two-class classification)
- **Multinomial logistic regression** (multi-class, C > 2)

## References

> Moka, Liquet, Zhu & Muller (2024).
> [COMBSS: best subset selection via continuous optimization](https://link.springer.com/article/10.1007/s11222-024-10387-8).
> *Statistics and Computing*.

> Mathur, Liquet, Muller & Moka (2026).
> [Parsimonious Subset Selection for Generalized Linear Models with Biomedical Applications](https://arxiv.org/abs/2603.21952v1).
> *arXiv preprint*.

## Installation

```bash
pip install combss
```

## Quick Start

### Linear regression

```python
import combss
from sklearn.datasets import make_regression

X, y = make_regression(n_samples=1000, n_features=50, n_informative=5,
                       noise=0.1, random_state=42)

# Select exactly five variables, tune the final ridge penalty using only X/y,
# and store a final predictive model.
model = combss.linear.model().fit(
    X, y, k=5, lambda_refit=None, refit_rule="lambda.1se",
    random_state=42,
)

print("Selected subset:", model.subset_)
print("Final ridge penalty:", model.lambda_refit_)
pred = model.predict(X[:10])
```

To inspect a selection path without choosing a final model:

```python
model = combss.linear.model()
model.fit(X, y, q=10)

for k, feat in zip(model.subset_sizes_, model.subset_list_):
    print(f"k={k:2d}  features={feat.tolist()}")
```

Path-only fits intentionally have no `subset_`, `coef_`, or `final_model_`,
and cannot predict until a model size is chosen.

To use the original Adam + dynamic-lambda method from v1.x:

```python
from sklearn.model_selection import train_test_split

X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.3, random_state=42
)
model = combss.linear.model()
model.fit(X_train, y_train, X_val=X_val, y_val=y_val,
          q=10, method='original')

print("Best subset:", model.subset)
print("Validation MSE:", model.mse)
print("Optimal lambda:", model.lambda_)
```

### Binary logistic regression

```python
import combss

# X_train, X_val : (n, p) feature matrices
# y_train, y_val : binary labels {0, 1}

model = combss.logistic.model().fit(
    X_train, y_train, k=10, lambda_refit=0.05,
)

pred = model.predict(X_test)
prob = model.predict_proba(X_test)
```

### Multinomial logistic regression

```python
import combss
import numpy as np
import pandas as pd

# Example with the Khan SRBCT dataset (4 tumour classes, 2308 genes)
train = pd.read_csv('data/Khan_train.csv')
test  = pd.read_csv('data/Khan_test.csv')

y_train = train.iloc[:, 0].values.astype(int)
X_train = train.iloc[:, 1:].values.astype(float)
y_test  = test.iloc[:, 0].values.astype(int)
X_test  = test.iloc[:, 1:].values.astype(float)

C = len(np.unique(y_train))

model = combss.multinomial.model().fit(
    X_train, y_train, k=20, C=C, lambda_refit=None,
    refit_rule="lambda.1se", random_state=42,
)

print("Selected subset:", model.subset_)
prob = model.predict_proba(X_test)
```

### Leakage-free model-size selection

Use outer cross-validation when `k` is not known. Feature selection is rerun
inside every outer training fold; `lambda_refit=None` adds training-only inner
CV for the final ridge penalty:

```python
import combss

model = combss.cv.cross_validate(
    X_train, y_train,
    family="multinomial",
    k_grid=range(1, 16),
    n_folds=5,
    selection_rule="1se",
    lambda_refit=None,
    refit_rule="lambda.1se",
    random_state=42,
)

print(model.best_k_)
print(model.outer_cv_results_)
pred = model.predict(X_test)
```

`combss.cv.select_lambda` is retained for compatibility but warns because its
historical implementation selects features on the full data before LOOCV.

### Selection penalty versus refit penalty

- `lambda_selection` regularises the inner COMBSS optimisation. It does not
  determine sparsity; `k` does. Its default is `0`. `lam_ridge` is a deprecated
  alias for this parameter.
- `lambda_refit` regularises the final predictive model on the selected
  support. Supply a non-negative number for an exact value, `0` for an
  explicitly unpenalised fit, or `None` for training-only CV.

## API Reference

### `combss.linear.model`

Best subset selection for linear regression.

```python
model = combss.linear.model()
model.fit(X_train, y_train, q=10)                          # Selection path only
model.fit(X_train, y_train, k=5)                           # Fixed k + final refit
model.fit(X_train, y_train, X_val, y_val, q=10)            # Validation chooses k
model.fit(X_train, y_train, X_val, y_val, q=10,            # Original method
          method='original')
```

#### Frank-Wolfe method parameters (method='fw', default)

Sparsity is controlled by `k` (model size). If `k` is omitted, COMBSS returns
the path up to `q`; validation data or `combss.cv.cross_validate` can choose a
size. Mandatory features count toward the total `k`.

| Parameter | Default | Description |
|---|---|---|
| `q` | min(n,p) | Maximum subset size |
| `k` | None | Exact total model size; fixed-k fits create a final model |
| `Niter` | 25 | Homotopy schedule length; the algorithm runs `2 * Niter` updates |
| `lambda_selection` | 0 | Ridge penalty inside COMBSS selection |
| `lam_ridge` | None | Deprecated alias for `lambda_selection` |
| `refit` | `'ridge'` | Final-model mode; use `'none'` for selection only |
| `lambda_refit` | None | Exact final ridge penalty; 0 is unpenalised; None tunes by CV |
| `refit_rule` | `'lambda.min'` | Inner-CV choice: `'lambda.min'` or `'lambda.1se'` |
| `refit_measure` | family default | `mse`, `class`, or `deviance` |
| `refit_n_folds` | 10 | Training-only folds for final ridge tuning |
| `alpha` | 0.01 | Frank-Wolfe step size |
| `scale` | True | Column-normalise X |
| `mandatory_features` | None | 1-indexed features always included; counted in `k` |
| `inner_tol` | 1e-4 | Inner solver tolerance |
| `patience` | 20 | Early stopping: stop after this many k with no improvement. Requires validation data. Set to None to disable |
| `min_k` | 20 | Minimum k values before early stopping can trigger. Automatically disabled if min_k + patience > q |
| `verbose` | True | Print progress |

#### Original method parameters (method='original')

Sparsity is controlled by `lambda`: a grid of lambda values is searched, and each
lambda yields a different subset. The best subset is selected by validation MSE.

| Parameter | Default | Description |
|---|---|---|
| `q` | min(n,p) | Maximum subset size |
| `nlam` | 50 | Number of lambda values in dynamic grid |
| `scaling` | True | Enable feature scaling |
| `tau` | 0.5 | Threshold parameter |
| `delta_frac` | 1 | n/delta in objective function |
| `eta` | 0.001 | Truncation parameter |
| `gd_patience` | 10 | Patience for Adam termination |
| `gd_maxiter` | 1000 | Maximum Adam iterations |
| `gd_tol` | 1e-5 | Adam convergence tolerance |
| `cg_maxiter` | n | Conjugate gradient max iterations |
| `cg_tol` | 1e-5 | Conjugate gradient tolerance |

#### Output attributes — Frank-Wolfe method

| Attribute | Description |
|---|---|
| `subset_` | Chosen subset (0-indexed); available for fixed-k or validation fits |
| `best_k_` | Chosen total model size |
| `coef_` | Full-predictor coefficients with zeros for unselected variables |
| `intercept_` | Stored final-model intercept |
| `final_model_` | Stored selected-support prediction pipeline |
| `lambda_refit_` | Exact final-model penalty used |
| `cv_results_` | Inner refit-lambda CV results, or None for a fixed penalty |
| `mse` | Validation MSE for best subset. Requires validation data, otherwise None |
| `lambda_selection_` | Selection-only ridge penalty |
| `subset_list_` | Evaluated subsets; use `subset_sizes_` for their model sizes |

#### Output attributes — Original method

| Attribute | Description |
|---|---|
| `subset` | Best subset (0-indexed) |
| `coef_` | Regression coefficients (length p, zeros for unselected) |
| `mse` | Validation MSE for best subset |
| `lambda_` | Optimal lambda value |
| `subset_list` | List of subsets across the lambda grid (0-indexed) |
| `lambda_list` | Lambda grid values |

### `combss.logistic.model`

Best subset selection for binary logistic regression.

```python
model = combss.logistic.model()
model.fit(X_train, y_train, q=15)                          # Without validation
model.fit(X_train, y_train, X_val, y_val, q=15)            # With validation
```

Labels `y` must be binary {0, 1}. Parameters are the same as the Frank-Wolfe method
in `combss.linear.model`.

#### Output attributes

| Attribute | Description |
|---|---|
| `subset_` | Chosen subset (0-indexed) for fixed-k or validation fits |
| `best_k_` | Chosen total model size |
| `coef_` | Full-predictor logistic coefficients with unselected entries zero |
| `intercept_`, `classes_` | Stored final-model intercept and class order |
| `final_model_` | Stored selected-support prediction pipeline |
| `lambda_refit_` | Exact final ridge penalty used |
| `accuracy` | Validation accuracy for best subset. Requires validation data, otherwise None |
| `lambda_selection_` | Inner selection ridge penalty |
| `subset_list_`, `subset_sizes_` | Evaluated support path and corresponding sizes |

### `combss.multinomial.model`

Best subset selection for multinomial logistic regression.

```python
model = combss.multinomial.model()
model.fit(X_train, y_train, q=20, C=4)                     # Without validation
model.fit(X_train, y_train, X_val, y_val, q=20, C=4)       # With validation
```

Labels `y` must be in {1, ..., C}. Parameters are the same as the Frank-Wolfe method
in `combss.linear.model`, plus:

| Additional Parameter | Default | Description |
|---|---|---|
| `C` | inferred | Number of classes |

#### Output attributes

| Attribute | Description |
|---|---|
| `subset_` | Chosen subset (0-indexed) for fixed-k or validation fits |
| `best_k_` | Chosen total model size |
| `coef_` | Full `(C, p)` coefficient matrix with unselected columns zero |
| `intercept_`, `classes_` | Stored final-model intercepts and class order |
| `final_model_` | Stored selected-support prediction pipeline |
| `lambda_refit_` | Exact final ridge penalty used |
| `accuracy` | Validation accuracy for best subset. Requires validation data, otherwise None |
| `lambda_selection_` | Inner selection ridge penalty |
| `subset_list_`, `subset_sizes_` | Evaluated support path and corresponding sizes |

### `combss.cv.cross_validate`

Leakage-free nested model-size selection.

```python
model = combss.cv.cross_validate(
    X, y, k_grid=range(1, 11), family="gaussian",
    n_folds=5, selection_rule="1se", random_state=42,
)
```

The returned estimator is refit on all observations at `best_k_` and stores
fold-level results in `outer_fold_results_` and the aggregated model-size curve
in `outer_cv_results_`.

### `combss.metrics`

Performance metrics for variable selection evaluation.

```python
result = combss.metrics.performance_metrics(X, beta_true, beta_pred)
# result keys: pe, mcc, acc, sens, spec, f1, prec
```

## Algorithm Overview

The Frank-Wolfe homotopy algorithm operates as follows:

1. **Initialise** t = (k/p, ..., k/p) -- centroid of the k-sparse simplex T_k
2. **For i = 1, ..., 2N** (homotopy loop):
   - Set delta_i on a geometric schedule from delta_min to delta_max
   - Solve the ridge-penalised GLM inner problem at current t
   - Compute the Danskin gradient (no Hessian required)
   - Find the Frank-Wolfe vertex (k smallest gradient components)
   - Update: t <- (1 - alpha) t + alpha s
3. **Select** the k features with the largest final t values

The penalty schedule is auto-calibrated from the spectral norm of X, so no tuning is needed in practice.

## Intercept Handling

The intercept is handled internally and is not subject to selection. For the Frank-Wolfe method, an intercept column is prepended automatically. For the original method, the intercept is treated the same as other features.

## Dependencies

- Python 3.8+
- NumPy (>= 1.21.0)
- SciPy (>= 1.7.0)
- scikit-learn (>= 1.0.0)
- pandas (>= 1.3.0)

## Developers

- [Sarat Moka](https://github.com/saratmoka)
- [Anant Mathur](https://anantmathur44.github.io/)
- Hua Yang Hu

## Contributing

Contributions are welcome! Please open an issue or submit a pull request at [github.com/saratmoka/combss](https://github.com/saratmoka/combss).

## License

Apache 2.0
