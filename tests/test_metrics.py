"""Step 20: our metrics vs sklearn."""
import numpy as np
import pytest
from sklearn.metrics import (mean_absolute_error, mean_absolute_percentage_error,
                             mean_squared_error, r2_score)

from metrics.scores import score

rng = np.random.default_rng(20)
y_skew = rng.lognormal(1.0, 0.6, 500)
y_mixed = rng.normal(0.0, 2.0, 300)          # has negative targets
CASES = [
    (y_skew, y_skew + rng.normal(0, 0.5, 500)),
    (y_skew, np.full(500, np.median(y_skew))),
    (y_mixed, 0.8 * y_mixed + rng.normal(0, 1, 300)),
    (np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 3.0])),
]


@pytest.mark.parametrize("y, pred", CASES)
def test_matches_sklearn(y, pred):
    s = score(y, pred)
    expected = dict(rmse=np.sqrt(mean_squared_error(y, pred)),
                    mae=mean_absolute_error(y, pred),
                    r2=r2_score(y, pred),
                    mape=mean_absolute_percentage_error(y, pred))
    assert list(s) == ["rmse", "mae", "r2", "mape"]
    for key, value in expected.items():
        assert isinstance(s[key], float)
        assert s[key] == pytest.approx(value, rel=1e-10, abs=1e-12)


def test_constant_target_like_sklearn():
    y = np.full(4, 2.0)
    assert score(y, y)["r2"] == r2_score(y, y)
    assert score(y, y + 1)["r2"] == r2_score(y, y + 1)


def test_r2_and_rmse_rank_models_the_same():
    y = rng.lognormal(0.0, 0.8, 1000)
    preds = [np.full(y.size, y.mean()), np.full(y.size, np.median(y)), 0.5 * y,
             y + rng.normal(0, 0.3, y.size), 1.2 * y - 0.1]
    scores = [score(y, p) for p in preds]
    for s in scores:
        assert s["r2"] == pytest.approx(1 - s["rmse"] ** 2 / y.var())
    by_rmse = np.argsort([s["rmse"] for s in scores])
    by_r2 = np.argsort([-s["r2"] for s in scores])
    assert list(by_rmse) == list(by_r2)


def test_bad_shapes():
    with pytest.raises(ValueError):
        score([1.0, 2.0], [1.0])
