from .absolute import fit_absolute
from .mape import fit_mape
from .squared import fit_squared

def fit_linear(X, y, loss, sample_weight=None):
    """Fit a loss and return [intercept, slopes...] in team interface order."""
    if loss == "squared":
        return fit_squared(X, y, sample_weight)
    if loss == "absolute":
        return fit_absolute(X, y, sample_weight)
    if loss == "mape":
        if sample_weight is not None:
            raise ValueError("MAPE computes its own sample weights from y")
        return fit_mape(X, y)
    raise ValueError("loss must be 'squared', 'absolute' or 'mape'")
