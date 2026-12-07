"""Reference checks for the Track 2 linear solvers."""

import numpy as np
import pytest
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
