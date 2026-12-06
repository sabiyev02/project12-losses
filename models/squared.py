"""Linear least squares with an intercept."""

import numpy as np

from ._inputs import regression_data, regression_weights


def fit_squared(X, y, sample_weight=None, *, method="lstsq"):
    """Return [intercept, slopes...] using lstsq or the normal equations."""
    if method not in ("lstsq", "normal"):
        raise ValueError("method must be 'lstsq' or 'normal'")
    X, y = regression_data(X, y)
    weights = regression_weights(sample_weight, y.size)
    x_mean = np.average(X, axis=0, weights=weights)
    y_mean = np.average(y, weights=weights)
    root_weight = np.sqrt(weights)
    design = (X - x_mean) * root_weight[:, None]
    response = (y - y_mean) * root_weight

    if method == "normal" and design.shape[1]:
        gram = design.T @ design
        # Forming X'X squares the condition number. Use lstsq when the
        # normal system is singular or too ill-conditioned to solve reliably.
        if np.linalg.cond(gram) < 1 / np.sqrt(np.finfo(float).eps):
            slopes = np.linalg.solve(gram, design.T @ response)
            return np.r_[y_mean - x_mean @ slopes, slopes]

    slopes = np.linalg.lstsq(design, response, rcond=None)[0]
    return np.r_[y_mean - x_mean @ slopes, slopes]
