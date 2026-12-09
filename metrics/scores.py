"""Step 20: RMSE, MAE, R2 and MAPE written with NumPy (checked against sklearn
in tests/test_metrics.py).

MAPE is a fraction (0.12 means 12%), the same as sklearn. Like sklearn, |y| in
the denominator is floored at machine epsilon so an exact zero does not crash.

Note on R2 and RMSE: R2 = 1 - MSE / Var(y_true), and Var(y_true) is the same
for every model scored on the same test set. So R2 only goes down when RMSE
goes up, and the two always rank models in the same order. R2 adds nothing
new when comparing models on one data set; it is only useful across data sets.
"""
import numpy as np

EPS = np.finfo(np.float64).eps


def _arrays(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float).ravel()
    y_pred = np.asarray(y_pred, dtype=float).ravel()
    if y_true.shape != y_pred.shape or y_true.size == 0:
        raise ValueError("y_true and y_pred must have the same length (> 0)")
    return y_true, y_pred


def rmse(y_true, y_pred):
    y_true, y_pred = _arrays(y_true, y_pred)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mae(y_true, y_pred):
    y_true, y_pred = _arrays(y_true, y_pred)
    return float(np.mean(np.abs(y_true - y_pred)))


def r2(y_true, y_pred):
    y_true, y_pred = _arrays(y_true, y_pred)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    if ss_tot == 0:
        # constant target: sklearn gives 1 for a perfect fit and 0 otherwise
        return 1.0 if ss_res == 0 else 0.0
    return float(1 - ss_res / ss_tot)


def mape(y_true, y_pred):
    y_true, y_pred = _arrays(y_true, y_pred)
    return float(np.mean(np.abs(y_true - y_pred) / np.maximum(np.abs(y_true), EPS)))


def score(y_true, y_pred):
    """All four metrics as plain floats."""
    return dict(rmse=rmse(y_true, y_pred), mae=mae(y_true, y_pred),
                r2=r2(y_true, y_pred), mape=mape(y_true, y_pred))
