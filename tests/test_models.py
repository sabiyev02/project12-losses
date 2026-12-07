"""Reference checks for the Track 2 linear solvers."""

import numpy as np
import pytest
from scipy.optimize import minimize
from sklearn.linear_model import LinearRegression, QuantileRegressor

from models.fit import fit_linear
from models.squared import fit_squared


@pytest.mark.parametrize("method", ["normal", "lstsq"])
@pytest.mark.parametrize("weighted", [False, True])
def test_squared_matches_sklearn(method, weighted):
    rng = np.random.default_rng(12)
    X = rng.normal(size=(80, 3))
    y = 2.5 + X @ np.array([-1.0, 0.8, 2.0]) + rng.normal(size=80)
    weights = rng.random(80) if weighted else None
    reference = LinearRegression().fit(X, y, sample_weight=weights)
    expected = np.r_[reference.intercept_, reference.coef_]

    np.testing.assert_allclose(
        fit_squared(X, y, weights, method=method), expected, atol=1e-8, rtol=0,
    )
    np.testing.assert_allclose(
        fit_linear(X, y, "squared", weights), expected, atol=1e-8, rtol=0,
    )


def test_normal_equations_handle_collinear_features():
    x = np.arange(10.0)
    X = np.column_stack((x, 2 * x))
    y = 1.0 + 3.0 * x
    reference = LinearRegression().fit(X, y)
    expected = np.r_[reference.intercept_, reference.coef_]
    np.testing.assert_allclose(
        fit_squared(X, y, method="normal"), expected, atol=1e-8, rtol=0,
    )


@pytest.mark.parametrize("weighted", [False, True])
def test_lad_matches_sklearn(weighted):
    rng = np.random.default_rng(34)
    X = rng.normal(size=(51, 2))
    y = 2.0 + X @ np.array([1.5, -2.0]) + rng.lognormal(size=51)
    weights = rng.random(51) if weighted else None
    if weighted:
        weights[:3] = 0
    reference = QuantileRegressor(quantile=0.5, alpha=0, solver="highs")
    reference.fit(X, y, sample_weight=weights)
    expected = np.r_[reference.intercept_, reference.coef_]
    np.testing.assert_allclose(
        fit_linear(X, y, "absolute", weights), expected, atol=1e-8, rtol=0,
    )


def test_mape_matches_direct_minimization():
    X = np.arange(-3.0, 4.0).reshape(-1, 1)
    y = np.array([-4.4, -2.5, -1.2, 0.8, 2.1, 3.2, 7.0])

    def objective(coef):
        return np.mean(np.abs(y - (coef[0] + X @ coef[1:])) / np.abs(y))

    starting_point = fit_squared(X, y)
    reference = minimize(
        objective, starting_point, method="Nelder-Mead",
        options={"xatol": 1e-11, "fatol": 1e-12, "maxiter": 2000},
    )
    assert reference.success, reference.message
    actual = fit_linear(X, y, "mape")
    np.testing.assert_allclose(actual, reference.x, atol=1e-6, rtol=0)
    assert objective(actual) == pytest.approx(reference.fun, abs=1e-6)


def test_mape_prioritizes_small_targets_and_rejects_zero():
    X = np.empty((3, 0))
    y = np.array([-1e-7, 3.0, 9.0])
    assert fit_linear(X, y, "absolute")[0] == pytest.approx(3.0)
    assert fit_linear(X, y, "mape")[0] == pytest.approx(-1e-7, abs=1e-10)
    with pytest.raises(ValueError, match="zero targets"):
        fit_linear(X, [0.0, 3.0, 9.0], "mape")
