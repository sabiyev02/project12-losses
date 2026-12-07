"""Weighted least absolute deviations with an intercept."""

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csc_matrix, eye, hstack

from ._inputs import regression_data, regression_weights


def fit_absolute(X, y, sample_weight=None):
    """Return [intercept, slopes...] minimizing weighted absolute error."""
    X, y = regression_data(X, y)
    weights = regression_weights(sample_weight, y.size)
    keep = weights > 0
    X, y, weights = X[keep], y[keep], weights[keep]
    n, p = X.shape
    design = csc_matrix(np.column_stack((np.ones(n), X)))
    identity = eye(n, format="csc")

    # y = design @ beta + positive_residual - negative_residual.
    # Minimize the weighted sum of these two nonnegative residual parts.
    cost = np.r_[np.zeros(p + 1), weights, weights]
    result = linprog(
        cost,
        A_eq=hstack((design, identity, -identity), format="csc"),
        b_eq=y,
        bounds=[(None, None)] * (p + 1) + [(0, None)] * (2 * n),
        method="highs",
        options={"primal_feasibility_tolerance": 1e-9,
                 "dual_feasibility_tolerance": 1e-9},
    )
    if not result.success:
        raise RuntimeError(f"LAD linear program failed: {result.message}")
    return result.x[:p + 1]
