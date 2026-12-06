"""Input checks shared by the linear solvers."""

import numpy as np


def regression_data(X, y):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    if X.ndim != 2 or y.ndim != 1 or X.shape[0] != y.size or y.size == 0:
        raise ValueError("X must have shape (n, p) and y shape (n,), with n > 0")
    if not np.all(np.isfinite(X)) or not np.all(np.isfinite(y)):
        raise ValueError("X and y must contain only finite values")
    return X, y


def regression_weights(sample_weight, n):
    if sample_weight is None:
        return np.ones(n)

    weights = np.asarray(sample_weight, dtype=float)
    if (weights.shape != (n,) or not np.all(np.isfinite(weights))
            or np.any(weights < 0) or not np.any(weights > 0)):
        raise ValueError("sample_weight must have shape (n,) and contain finite, "
                         "nonnegative weights with at least one positive weight")
    # A common factor leaves the minimizer unchanged.
    return weights / weights.max()
