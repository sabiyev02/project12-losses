"""Track 1 (Member 1): synthetic data generators and true answers.

Data model (team Step 3):   y = b0 + b1*x + (a + c*x) * eps
    m(x) = b0 + b1*x        (mean line, because E[eps] = 0)
    s(x) = a + c*x          (noise scale, must stay > 0 on the x range)

Interface (team Step 2):
    make_data(kind, n, params=None, seed=0) -> X, y, truth
    truth keys: mean, median, mape_opt (one value per row) + extras.
"""
import numpy as np
from scipy import stats

KINDS = ("symmetric", "skewed", "hetero", "outliers", "near_zero")

# Defaults. For "symmetric" and "skewed", a/b0 == c/b1, so the noise is
# proportional to the mean line. Then mean, median AND mape_opt are all
# exactly linear in x (see README). Override any key through `params`.
DEFAULTS = {
    "symmetric": dict(b0=2.0, b1=1.0, a=0.2, c=0.1, x_low=0.0, x_high=10.0),
    # skewed: b0, b1 are filled in so that y = (a + c*x) * L exactly,
    # L ~ LogNormal(0, sigma^2): the guide's lognormal check case.
    "skewed": dict(a=1.0, c=0.5, sigma=0.6, x_low=0.0, x_high=10.0),
    "hetero": dict(b0=5.0, b1=1.0, a=1.0, c=0.0, sigma=0.6, noise="lognormal",
                   x_low=0.0, x_high=10.0),
    "outliers": dict(b0=2.0, b1=1.0, a=0.2, c=0.1, frac=0.1, direction="high",
                     x_low=0.0, x_high=10.0),
    "near_zero": dict(b0=5.0, b1=1.0, a=1.0, c=0.0, shift=0.0, sigma=0.6,
                      noise="gaussian", x_low=0.0, x_high=10.0),
}


# ----------------------------------------------------------------- noise
class Noise:
    """Mean-zero noise eps with a known distribution."""

    def __init__(self, kind="gaussian", sigma=0.6):
        self.kind, self.sigma = kind, sigma
        self._shift = np.exp(sigma**2 / 2) if kind == "lognormal" else 0.0

    def sample(self, rng, n):
        if self.kind == "gaussian":
            return rng.standard_normal(n)
        return np.exp(self.sigma * rng.standard_normal(n)) - self._shift

    def ppf(self, u):
        z = stats.norm.ppf(u)
        return z if self.kind == "gaussian" else np.exp(self.sigma * z) - self._shift

    def cdf(self, e):
        if self.kind == "gaussian":
            return stats.norm.cdf(e)
        e = np.asarray(e, float)
        out = np.zeros_like(e)
        pos = e + self._shift > 0
        out[pos] = stats.norm.cdf(np.log(e[pos] + self._shift) / self.sigma)
        return out

    @property
    def median(self):
        return 0.0 if self.kind == "gaussian" else 1.0 - self._shift


# ------------------------------------------------------------ true answers
def weighted_median(values, weights):
    """Smallest v with (weight of values <= v) >= half of total weight."""
    order = np.argsort(values)
    v, w = values[order], weights[order]
    cw = np.cumsum(w)
    return v[np.searchsorted(cw, 0.5 * cw[-1])]


def _mape_shape(noise, k, m_grid=400_000):
    """g(k) = weighted median of (k + eps) with weights 1/|k + eps|.

    Uses a deterministic quantile grid of eps (u_i = (i - 0.5) / M), which
    is far more accurate than Monte Carlo with the same number of points.
    Because Y = s * (k + eps) with k = m/s, mape_opt = s * g(k).
    """
    u = (np.arange(m_grid) + 0.5) / m_grid
    eps = noise.ppf(u)                        # already sorted
    out = np.empty(len(k))
    for i, ki in enumerate(k):
        z = ki + eps
        cw = np.cumsum(1.0 / np.abs(z))
        j = np.searchsorted(cw, 0.5 * cw[-1])
        out[i] = z[j]
    return out


def true_answers(x, p, noise):
    """Mean, median and MAPE optimum of Y | x for every row."""
    m = p["b0"] + p["b1"] * x
    s = p["a"] + p["c"] * x
    if np.any(s <= 0):
        raise ValueError("noise scale a + c*x must be > 0 on the whole x range")
    k = m / s
    # g(k) is smooth, so evaluate it on a grid of k values and interpolate.
    k_grid = np.unique(k) if np.unique(k).size <= 50 else np.linspace(k.min(), k.max(), 200)
    g = np.interp(k, k_grid, _mape_shape(noise, k_grid))
    p_nonpos = noise.cdf(-k)                  # P(Y <= 0 | x)
    mape_opt = s * g
    # MAPE needs E[1/|Y|] finite; with real mass near 0 the optimum is meaningless.
    mape_opt = np.where(p_nonpos > 1e-6, np.nan, mape_opt)
    return dict(mean=m, median=m + s * noise.median, mape_opt=mape_opt,
                p_nonpos=p_nonpos)


def lognormal_optima(mu, sigma):
    """Closed form check case for Y ~ LogNormal(mu, sigma^2)."""
    return dict(mean=np.exp(mu + sigma**2 / 2), median=np.exp(mu),
                mape_opt=np.exp(mu - sigma**2))


def monte_carlo_answers(m, s, noise, n_draws=1_000_000, seed=123):
    """Monte Carlo estimate of the three optima for one row (used in tests)."""
    rng = np.random.default_rng(seed)
    y = m + s * noise.sample(rng, n_draws)
    return dict(mean=y.mean(), median=np.median(y),
                mape_opt=weighted_median(y, 1.0 / np.abs(y)))


# --------------------------------------------------------------- generator
def _params(kind, params):
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}")
    p = {**DEFAULTS[kind], **(params or {})}
    if kind == "skewed" and ("b0" not in p or "b1" not in p):
        shift = np.exp(p["sigma"] ** 2 / 2)   # E[L]
        p.setdefault("b0", p["a"] * shift)
        p.setdefault("b1", p["c"] * shift)
    if kind == "near_zero":                   # move the whole target toward 0
        p["b0"] = p["b0"] - p["shift"]
    return p


def make_data(kind, n, params=None, seed=0):
    """Return X (n, 1), y (n,), truth (dict of per-row arrays + info)."""
    p = _params(kind, params)
    rng = np.random.default_rng(seed)
    noise_kind = {"symmetric": "gaussian", "outliers": "gaussian",
                  "skewed": "lognormal"}.get(kind, p.get("noise", "gaussian"))
    noise = Noise(noise_kind, p.get("sigma", 0.6))

    x = rng.uniform(p["x_low"], p["x_high"], n)
    y = p["b0"] + p["b1"] * x + (p["a"] + p["c"] * x) * noise.sample(rng, n)
    truth = true_answers(x, p, noise)

    is_outlier = np.zeros(n, bool)
    if kind == "outliers" and p["frac"] > 0:
        # corrupt y only; truth stays the clean process
        idx = rng.choice(n, int(round(p["frac"] * n)), replace=False)
        is_outlier[idx] = True
        factor = (rng.uniform(5, 10, idx.size) if p["direction"] == "high"
                  else rng.uniform(0.02, 0.1, idx.size))
        y[idx] = y[idx] * factor
    truth["is_outlier"] = is_outlier
    truth["params"] = p
    truth["noise"] = noise_kind
    return x.reshape(-1, 1), y, truth


def true_coefs(kind, params=None, n_grid=2001):
    """Intercept and slope of each truth line (fit on a dense x grid).

    Also returns the max distance of each truth from its line: ~0 means the
    truth really is linear in x, so a linear model can hit it exactly.
    """
    p = _params(kind, params)
    noise_kind = {"symmetric": "gaussian", "outliers": "gaussian",
                  "skewed": "lognormal"}.get(kind, p.get("noise", "gaussian"))
    x = np.linspace(p["x_low"], p["x_high"], n_grid)
    t = true_answers(x, p, Noise(noise_kind, p.get("sigma", 0.6)))
    out = {}
    for key in ("mean", "median", "mape_opt"):
        if np.isnan(t[key]).any():
            out[key] = dict(b0=np.nan, b1=np.nan, max_nonlinearity=np.nan)
            continue
        b1, b0 = np.polyfit(x, t[key], 1)
        out[key] = dict(b0=b0, b1=b1,
                        max_nonlinearity=np.max(np.abs(t[key] - (b0 + b1 * x))))
    return out
