import numpy as np
import pandas as pd
import pytest

from combss import linear, logistic, multinomial


def _fixed_support(monkeypatch, module, support=(1, 3)):
    class Result:
        models = [np.asarray(support, dtype=int)]
        niters = [2]

    monkeypatch.setattr(module.oglm, "fw", lambda *args, **kwargs: Result())


def test_linear_predict_uses_stored_selected_support_model(monkeypatch):
    _fixed_support(monkeypatch, linear)
    rng = np.random.RandomState(31)
    X = rng.normal(size=(40, 4))
    y = 2 * X[:, 0] - X[:, 2] + rng.normal(scale=0.1, size=40)
    fitted = linear.model().fit(
        X, y, k=2, Niter=1, lambda_refit=0.05, verbose=False
    )

    expected = fitted.final_model_.predict(X[:5, fitted.subset_])
    assert np.allclose(fitted.predict(X[:5]), expected)


@pytest.mark.parametrize("module, y", [
    (logistic, np.tile([0, 1], 24)),
    (multinomial, np.tile([1, 2, 3], 16)),
])
def test_classification_prediction_and_probabilities(monkeypatch, module, y):
    _fixed_support(monkeypatch, module)
    rng = np.random.RandomState(32)
    X = rng.normal(size=(48, 4))
    fitted = module.model().fit(
        X, y, k=2, Niter=1, lambda_refit=0.1, verbose=False
    )

    pred = fitted.predict(X[:6])
    probabilities = fitted.predict_proba(X[:6])
    assert pred.shape == (6,)
    assert probabilities.shape == (6, len(fitted.classes_))
    assert np.allclose(probabilities.sum(axis=1), 1.0)


def test_path_only_fit_cannot_predict(monkeypatch):
    class Result:
        models = [np.array([1]), np.array([1, 2])]
        niters = [2, 2]

    monkeypatch.setattr(linear.oglm, "fw", lambda *args, **kwargs: Result())
    fitted = linear.model().fit(
        np.arange(24.0).reshape(8, 3),
        np.arange(8.0),
        q=2,
        Niter=1,
        verbose=False,
    )
    with pytest.raises(RuntimeError, match="no final predictive model"):
        fitted.predict(np.ones((2, 3)))


def test_prediction_rejects_wrong_or_reordered_columns(monkeypatch):
    _fixed_support(monkeypatch, linear)
    rng = np.random.RandomState(33)
    X = pd.DataFrame(
        rng.normal(size=(30, 4)), columns=["a", "b", "c", "d"]
    )
    y = X["a"] - X["c"]
    fitted = linear.model().fit(
        X, y, k=2, Niter=1, lambda_refit=0.1, verbose=False
    )

    with pytest.raises(ValueError, match="exactly match"):
        fitted.predict(X[["b", "a", "c", "d"]])
    with pytest.raises(ValueError, match="named columns"):
        fitted.predict(X.to_numpy())


def test_prediction_rejects_wrong_column_count(monkeypatch):
    _fixed_support(monkeypatch, linear)
    X = np.arange(80.0).reshape(20, 4)
    fitted = linear.model().fit(
        X, X[:, 0], k=2, Niter=1, lambda_refit=0.1, verbose=False
    )
    with pytest.raises(ValueError, match="expects 4"):
        fitted.predict(np.ones((3, 3)))


def test_repeated_fit_does_not_retain_old_final_model(monkeypatch):
    def fake_fw(*args, **kwargs):
        sizes = kwargs["k_values"]

        class Result:
            models = [np.arange(1, size + 1) for size in sizes]
            niters = [2] * len(sizes)

        return Result()

    monkeypatch.setattr(linear.oglm, "fw", fake_fw)
    X = np.arange(80.0).reshape(20, 4)
    fitted = linear.model().fit(
        X, X[:, 0], k=1, Niter=1, lambda_refit=0.1, verbose=False
    )
    assert fitted.final_model_ is not None

    fitted.fit(X, X[:, 0], q=2, Niter=1, verbose=False)
    assert fitted.final_model_ is None
    assert fitted.best_k_ is None
