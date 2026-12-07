"""Linear MAPE as an inverse-target-weighted absolute loss."""

import numpy as np

from .absolute import fit_absolute


def fit_mape(X, y):
    """Return [intercept, slopes...] minimizing MAPE for nonzero targets."""
    y = np.asarray(y, dtype=float)
    magnitude = np.abs(y)
    if np.any(magnitude == 0):
        raise ValueError("MAPE is undefined for zero targets")

    with np.errstate(over="ignore"):
        weights = 1.0 / magnitude
    if np.any(np.isinf(weights)):
        # Keep proportional weights if a subnormal target overflows 1 / |y|.
        weights = magnitude.min() / magnitude
    return fit_absolute(X, y, sample_weight=weights)
