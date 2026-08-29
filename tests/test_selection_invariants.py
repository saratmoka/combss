import numpy as np
import pytest

import combss._opt_glm as oglm


def _patch_fast_logit(monkeypatch, counter):
    monkeypatch.setattr(
        oglm,
        "_calibrate",
        lambda *args, **kwargs: {
            "nu_max": 1.0,
            "delta_conc": 1.0,
            "delta_min": 0.1,
            "delta_max": 1.0,
        },
    )

    def gradient(t, *args, **kwargs):
        counter["calls"] += 1
        return np.arange(len(t), 0, -1, dtype=float)

    monkeypatch.setattr(oglm, "_grad_logit", gradient)


def test_frank_wolfe_runs_exactly_twice_niter(monkeypatch):
    counter = {"calls": 0}
    _patch_fast_logit(monkeypatch, counter)
    X = np.column_stack([np.ones(8), np.arange(32).reshape(8, 4)])
    y = np.array([0, 1] * 4)

    result = oglm.fw(
        X,
        y,
        q=1,
        Niter=3,
        scale=False,
        verbose=False,
        model_type="logit",
    )

    assert counter["calls"] == 6
    assert result.niters == [6]


def test_mandatory_features_count_toward_total_k(monkeypatch):
    counter = {"calls": 0}
    _patch_fast_logit(monkeypatch, counter)
    X = np.column_stack([np.ones(8), np.arange(32).reshape(8, 4)])
    y = np.array([0, 1] * 4)

    result = oglm.fw(
        X,
        y,
        q=4,
        k_values=[2, 3],
        mandatory_features=[1, 3],
        Niter=2,
        scale=False,
        verbose=False,
        model_type="logit",
    )

    assert result.models[0].tolist() == [1, 3]
    assert len(result.models[0]) == 2
    assert set([1, 3]).issubset(result.models[1])
    assert len(result.models[1]) == 3
    assert result.niters == [0, 4]


def test_k_smaller_than_mandatory_count_is_rejected():
    X = np.column_stack([np.ones(8), np.arange(32).reshape(8, 4)])
    y = np.array([0, 1] * 4)

    with pytest.raises(ValueError, match="smaller than"):
        oglm.fw(
            X,
            y,
            q=4,
            k_values=[1],
            mandatory_features=[1, 3],
            Niter=1,
            scale=False,
            verbose=False,
            model_type="logit",
        )

