"""Reference checks for the Track 2 linear solvers."""

import numpy as np
import pytest
from sklearn.linear_model import LinearRegression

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
