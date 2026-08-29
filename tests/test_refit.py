import numpy as np
import pytest

from combss import linear, logistic, multinomial
from combss._refit import (
    expand_selected_coefficients,
    fit_refit_model,
    tune_refit_lambda,
)


def test_fixed_gaussian_lambda_is_used_exactly():
    rng = np.random.RandomState(1)
    X = rng.normal(size=(40, 2))
    y = 2.0 * X[:, 0] - X[:, 1] + rng.normal(scale=0.2, size=40)
    fitted = fit_refit_model(X, y, "gaussian", lambda_refit=0.2)

    assert fitted["alpha_refit"] == 40 * 0.2
    assert fitted["C_refit"] is None
    assert fitted["coef_selected"].shape == (2,)


def test_fixed_multinomial_refit_stores_classes_and_backend_c():
    rng = np.random.RandomState(2)
    X = rng.normal(size=(60, 2))
    score = X[:, 0] - 0.5 * X[:, 1]
    y = np.where(score < -0.4, "a", np.where(score > 0.4, "c", "b"))
    fitted = fit_refit_model(X, y, "multinomial", lambda_refit=0.1)

    assert np.array_equal(fitted["classes"], np.array(["a", "b", "c"]))
    assert np.isclose(fitted["C_refit"], 1.0 / (60 * 0.1))
    assert fitted["coef_selected"].shape == (3, 2)


def test_refit_cv_stores_minimum_and_one_standard_error_candidates():
    rng = np.random.RandomState(3)
    X = rng.normal(size=(45, 2))
    y = 1.5 * X[:, 0] + rng.normal(size=45)
    tuned = tune_refit_lambda(
        X,
        y,
        "gaussian",
        refit_rule="lambda.1se",
        lambda_grid=[0.0, 0.01, 0.1, 1.0],
        n_folds=5,
        random_state=7,
    )

    assert tuned["lambda_refit"] == tuned["lambda_refit_1se"]
    assert tuned["lambda_refit_1se"] >= tuned["lambda_refit_min"]
    assert set(tuned["cv_results"].columns) >= {
        "lambda",
        "mean_error",
        "se",
    }


def test_coefficients_expand_to_full_predictor_space():
    expanded = expand_selected_coefficients(
        np.array([[1.0, 2.0], [3.0, 4.0]]),
        support=np.array([1, 3]),
        p=5,
        family="multinomial",
    )
    assert expanded.shape == (2, 5)
    assert np.all(expanded[:, [0, 2, 4]] == 0)


@pytest.mark.parametrize(
    "module,y,family,expected_shape",
    [
        (linear, np.linspace(-1.0, 1.0, 36), "gaussian", (4,)),
        (logistic, np.tile([0, 1], 18), "binomial", (4,)),
        (multinomial, np.tile(["a", "b", "c"], 12), "multinomial", (3, 4)),
    ],
)
def test_fixed_k_fits_and_stores_final_model(
    monkeypatch, module, y, family, expected_shape
):
    class Result:
        models = [np.array([1, 3])]
        niters = [2]

    monkeypatch.setattr(module.oglm, "fw", lambda *args, **kwargs: Result())
    rng = np.random.RandomState(8)
    X = rng.normal(size=(36, 4))

    fitted = module.model().fit(
        X,
        y,
        k=2,
        Niter=1,
        lambda_refit=0.1,
        verbose=False,
    )

    assert fitted.family_ == family
    assert fitted.best_k_ == 2
    assert fitted.subset_.tolist() == [0, 2]
    assert fitted.final_model_ is not None
    assert fitted.lambda_refit_ == 0.1
    assert fitted.coef_.shape == expected_shape
    if family == "multinomial":
        assert np.all(fitted.coef_[:, [1, 3]] == 0)
    else:
        assert np.all(fitted.coef_[[1, 3]] == 0)


def test_path_only_fit_does_not_invent_a_final_model(monkeypatch):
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

    assert fitted.subset_ is None
    assert fitted.best_k_ is None
    assert fitted.final_model_ is None
    assert fitted.subset_sizes_.tolist() == [1, 2]


def test_validation_selects_k_using_refitted_models(monkeypatch):
    class Result:
        models = [np.array([1]), np.array([1, 2])]
        niters = [2, 2]

    monkeypatch.setattr(linear.oglm, "fw", lambda *args, **kwargs: Result())
    rng = np.random.RandomState(9)
    X = rng.normal(size=(60, 3))
    y = 3.0 * X[:, 0] + rng.normal(scale=0.05, size=60)

    fitted = linear.model().fit(
        X[:40],
        y[:40],
        X_val=X[40:],
        y_val=y[40:],
        q=2,
        Niter=1,
        lambda_refit=0.0,
        patience=None,
        verbose=False,
    )

    assert fitted.best_k_ in (1, 2)
    assert fitted.mse == pytest.approx(np.min(fitted.mse_path))
    assert fitted.final_model_ is not None
