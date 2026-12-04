import numpy as np
from sklearn.metrics import (mean_squared_error, mean_absolute_error,
                             r2_score, mean_absolute_percentage_error)

def score(y_true, y_pred):
    """STUB: sklearn versions. MAPE is a fraction, not a percentage."""
    return dict(rmse=float(np.sqrt(mean_squared_error(y_true, y_pred))),
                mae=float(mean_absolute_error(y_true, y_pred)),
                r2=float(r2_score(y_true, y_pred)),
                mape=float(mean_absolute_percentage_error(y_true, y_pred)))
