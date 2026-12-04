import numpy as np
from sklearn.linear_model import LinearRegression, QuantileRegressor

def fit_linear(X, y, loss, sample_weight=None):
    """STUB: sklearn stand-ins. Returns [intercept, slopes...]."""
    if loss == "squared":
        m = LinearRegression().fit(X, y, sample_weight=sample_weight)
    else:
        w = sample_weight
        if loss == "mape":                     # MAPE = absolute loss, weights 1/|y|
            w = 1.0 / np.abs(y)
        m = QuantileRegressor(quantile=0.5, alpha=0, solver="highs").fit(X, y, sample_weight=w)
    return np.r_[m.intercept_, m.coef_]
