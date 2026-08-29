import numpy as np
import pytest

from combss import linear
from combss._params import resolve_lambda_selection


def test_lambda_selection_defaults_to_zero():
    assert resolve_lambda_selection() == 0.0
    assert resolve_lambda_selection(lambda_selection=0.25) == 0.25


def test_lam_ridge_is_a_deprecated_alias():
    with pytest.warns(FutureWarning, match="deprecated"):
        assert resolve_lambda_selection(lam_ridge=0.25) == 0.25


def test_conflicting_selection_penalties_are_rejected():
    with pytest.warns(FutureWarning):
        with pytest.raises(ValueError, match="must agree"):
            resolve_lambda_selection(lambda_selection=0.1, lam_ridge=0.2)


def test_fit_returns_self_and_sets_compatibility_aliases(monkeypatch):
    class Result:
        models = [np.array([1])]
        niters = [1]

    monkeypatch.setattr(linear.oglm, "fw", lambda *args, **kwargs: Result())
    fitted = linear.model()
    returned = fitted.fit(
        np.ones((4, 1)),
        np.arange(4.0),
        q=1,
        Niter=1,
        lambda_selection=0.3,
        verbose=False,
    )

    assert returned is fitted
    assert fitted.lambda_selection_ == 0.3
    assert fitted.lam_ridge == 0.3
    assert fitted.subset_list_[0].tolist() == [0]
    assert fitted.subset_ is None

