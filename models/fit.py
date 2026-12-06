import numpy as np
from sklearn.linear_model import QuantileRegressor

from .squared import fit_squared


def fit_linear(X, y, loss, sample_weight=None):
    """Fit a loss and return [intercept, slopes...] in team interface order."""
    if loss == "squared":
        return fit_squared(X, y, sample_weight)
    weights = 1.0 / np.abs(y) if loss == "mape" else sample_weight
    model = QuantileRegressor(quantile=0.5, alpha=0, solver="highs")
    model.fit(X, y, sample_weight=weights)
    return np.r_[model.intercept_, model.coef_]
