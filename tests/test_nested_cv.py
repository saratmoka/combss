import numpy as np
import pytest

from combss import cv


def _patch_deterministic_selector(monkeypatch, row_counts):
    def fake_fw(X, y, q, **kwargs):
        row_counts.append(X.shape[0])
        sizes = kwargs.get("k_values")
        if sizes is None:
            sizes = list(range(1, q + 1))

        class Result:
            models = [np.arange(1, int(k) + 1) for k in sizes]
            niters = [2 for _ in sizes]

        return Result()

    monkeypatch.setattr(cv.oglm, "fw", fake_fw)


def test_nested_cv_reruns_selection_inside_each_outer_fold(monkeypatch):
    row_counts = []
    _patch_deterministic_selector(monkeypatch, row_counts)
    rng = np.random.RandomState(51)
    X = rng.normal(size=(30, 3))
    y = 2.0 * X[:, 0]

    fitted = cv.cross_validate(
        X,
        y,
        k_grid=[1, 2],
        family="gaussian",
        n_folds=3,
        selection_rule="1se",
        Niter=1,
        lambda_refit=0.0,
        random_state=4,
        verbose=False,
    )

    assert row_counts == [20, 20, 20, 30]
    assert fitted.best_k_ == 1
    assert fitted.outer_cv_results_["k"].tolist() == [1, 2]
    assert len(fitted.outer_fold_results_) == 6
    assert fitted.final_model_ is not None
    assert fitted.predict(X[:3]).shape == (3,)


def test_nested_cv_honours_mandatory_features_in_candidate_sizes(monkeypatch):
    row_counts = []
    _patch_deterministic_selector(monkeypatch, row_counts)
    rng = np.random.RandomState(52)
    X = rng.normal(size=(24, 4))
    y = X[:, 0] - X[:, 1]

    with pytest.raises(ValueError, match="mandatory"):
        cv.cross_validate(
            X,
            y,
            k_grid=[1, 2],
            family="gaussian",
            mandatory_features=[1, 2],
            n_folds=3,
            Niter=1,
            lambda_refit=0.0,
        )


def test_legacy_select_lambda_warns_about_full_data_selection(monkeypatch):
    row_counts = []
    _patch_deterministic_selector(monkeypatch, row_counts)
    X = np.arange(24.0).reshape(8, 3)
    y = np.arange(8.0)

    with pytest.warns(FutureWarning, match="deprecated"):
        best, per_k, results = cv.select_lambda(
            X,
            y,
            q=1,
            lambda_grid=[0.0],
            Niter=1,
            model_type="linear",
            verbose=False,
        )

    assert best == 0.0
    assert per_k == {1: 0.0}
    assert len(results) == 1
