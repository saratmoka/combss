Quick Start
===========

Linear regression
-----------------

With a fixed model size and a stored final ridge model:

.. code-block:: python

   import combss
   from sklearn.datasets import make_regression

   X, y = make_regression(n_samples=1000, n_features=50, n_informative=5,
                          noise=0.1, random_state=42)
   model = combss.linear.model().fit(
       X, y, k=5, lambda_refit=None,
       refit_rule="lambda.1se", random_state=42,
   )

   print("Selected subset:", model.subset_)
   print("Final ridge penalty:", model.lambda_refit_)
   prediction = model.predict(X[:10])

Without validation data (returns subset path only):

.. code-block:: python

   model = combss.linear.model()
   model.fit(X, y, q=10)

   for k, feat in zip(model.subset_sizes_, model.subset_list_):
       print(f"k={k:2d}  features={feat.tolist()}")

Path-only fits intentionally cannot predict. Use a fixed ``k``, validation
data, or :func:`combss.cv.cross_validate` to create a final model.

To use the original Adam + dynamic-lambda method from v1.x:

.. code-block:: python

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

Binary logistic regression
--------------------------

.. code-block:: python

   import combss

   # X_train, X_test : feature matrices
   # y_train : binary labels {0, 1}

   model = combss.logistic.model().fit(
       X_train, y_train, k=10, lambda_refit=0.05,
   )

   prediction = model.predict(X_test)
   probability = model.predict_proba(X_test)

Multinomial logistic regression
-------------------------------

.. code-block:: python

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
       X_train, y_train, k=20, C=C,
       lambda_refit=None, refit_rule="lambda.1se", random_state=42,
   )

   probability = model.predict_proba(X_test)

Leakage-free model-size selection
---------------------------------

When the model size is unknown, rerun selection inside every outer fold:

.. code-block:: python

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
   prediction = model.predict(X_test)

``lambda_selection`` affects only the COMBSS inner optimisation.
``lambda_refit`` affects only the final predictive model; use a number for an
exact value, zero for an unpenalised fit, or ``None`` for training-only tuning.
