# Team interfaces and data design (Phase 0, Steps 2-3)

Project 12: what squared, absolute and percentage losses learn.
Every track codes against the contracts below. Change them only after the whole team agrees.

## Step 2: Interfaces

### `make_data(kind, n, params=None, seed=0) -> X, y, truth`
Owner: Member 1. File: `data/generators.py`.

- `kind`: `"symmetric"`, `"skewed"`, `"hetero"`, `"outliers"` or `"near_zero"`.
- `n`: number of rows. `params`: dict that overrides any default (see `DEFAULTS`).
  `seed`: integer; the same seed always gives the same data.
- `X`: NumPy array, shape `(n, 1)`. 2-D because sklearn expects it. No column of ones:
  each solver adds its own intercept.
- `y`: NumPy array, shape `(n,)`.
- `truth`: dict with these keys.

| Key | Type | Meaning |
| --- | --- | --- |
| `mean` | array (n,) | E[Y \| x] for each row, the squared-loss target |
| `median` | array (n,) | median(Y \| x) for each row, the absolute-loss target |
| `mape_opt` | array (n,) | MAPE optimum for each row; NaN where it is not defined |
| `p_nonpos` | array (n,) | P(Y <= 0 \| x), the chance a target is zero or negative |
| `is_outlier` | bool array (n,) | True for rows corrupted by the `outliers` generator |
| `params` | dict | every parameter actually used, defaults included |
| `noise` | str | `"gaussian"` or `"lognormal"` |

Helper: `true_coefs(kind, params)` returns the intercept `b0`, slope `b1` and
`max_nonlinearity` of each truth line (mean, median, mape_opt).

Main parameter for each stress test (used in Steps 22-24):

| Kind | Parameter | Typical range |
| --- | --- | --- |
| `hetero` | `c` (noise growth with x) | 0 to 1 |
| `outliers` | `frac` (share of rows corrupted), `direction` (`"high"` or `"low"`) | 0 to 0.2 |
| `near_zero` | `shift` (moves the mean line down toward 0) | 0 to 6 |

### `fit_linear(X, y, loss, sample_weight=None) -> coef`
Owner: Member 2. File: `models/` (stub now in `models/fit.py`).

- `loss`: `"squared"`, `"absolute"` or `"mape"`.
- `coef`: 1-D NumPy array `[intercept, slope_1, ..., slope_p]`,
  so `coef[0]` is b0 and `coef[1]` is b1.
- Prediction is always `coef[0] + X @ coef[1:]`.
- For `"mape"`, the solver uses `sample_weight = 1/|y|` itself; callers do not pass it.

### `score(y_true, y_pred) -> dict`
Owner: Member 3. File: `metrics/scores.py`.

- Returns `{"rmse": ..., "mae": ..., "r2": ..., "mape": ...}`, all plain Python floats.
- MAPE is a fraction (0.12), not a percentage (12.0), matching sklearn's
  `mean_absolute_percentage_error`.

### Shared conventions
- Run all code from the repo root; notebooks add `sys.path.insert(0, "..")`.
- Separate test sets: generate them with `seed + 10_000`.
- MLflow: `log_run` in `experiments/mlflow_utils.py`, backend `sqlite:///mlflow.db`.
  Run names `<kind>_n<n>_seed<seed>`; metric names `<loss>.<metric>` (for example `absolute.mae`).
- Real data: `data/real/clean.csv`, with 7 standardised features, then the target `CO`
  (untransformed), then `split` (`train` = 2011-2013, `test` = 2014-2015).
  The feature list is in `data/real/clean_meta.json`.

## Step 3: Data design

All synthetic data follows one formula:

    y = b0 + b1*x + (a + c*x) * eps,    x ~ Uniform(0, 10),    E[eps] = 0

with mean line m(x) = b0 + b1*x and noise scale s(x) = a + c*x (must stay > 0).

- **Mean and median are always straight lines.** E[Y | x] = m(x) and
  median(Y | x) = m(x) + s(x)*median(eps). Any gap between a fitted line and its truth
  therefore comes from the loss, not from a wrong model.
- **The MAPE optimum is a straight line only when a/b0 = c/b1**, meaning the noise is
  proportional to the mean line. It equals s(x)*g(m(x)/s(x)) for a fixed function g.
  The default `symmetric` and `skewed` settings satisfy this, so all three truths are
  exact lines there. **Use these defaults for the Step 19 theory check.**
- In `hetero` and `near_zero` the MAPE truth bends slightly (largest gap from a straight
  line: 0.010-0.022 for hetero, 0.039 for near_zero at shift 0). Compare MAPE fits with
  the best straight line from `true_coefs`, and call it an approximation in the report.
- **Check case:** default `skewed` data is y = (a + c*x)*L with L ~ LogNormal(0, sigma^2),
  so the optima are e^(sigma^2/2), 1 and e^(-sigma^2) times (a + c*x).
  For sigma = 0.6: 1.197, 1.000, 0.698.
- **Gaussian noise and MAPE:** a Gaussian has positive density at y = 0, so E[1/|Y|] is
  strictly infinite and the MAPE optimum exists only in practice. `mape_opt` is set to NaN
  wherever P(Y <= 0 | x) > 1e-6.

| Generator setting | Mean line | Median line | MAPE truth: largest gap from a line |
| --- | --- | --- | --- |
| `symmetric` (defaults) | 2.000 + 1.000x | 2.000 + 1.000x | 0 |
| `skewed` (defaults, sigma = 0.6) | 1.197 + 0.599x | 1.000 + 0.500x | 0 |
| `hetero`, c = 0 | 5.000 + 1.000x | 4.803 + 1.000x | 0.010 |
| `hetero`, c = 0.5 | 5.000 + 1.000x | 4.803 + 0.901x | 0.022 |
| `near_zero`, shift = 0 | 5.000 + 1.000x | 5.000 + 1.000x | 0.039 |

## Agreement

Each member confirms they have read this file and will code against it.

- [ ] Member 1: Suleyman Abiyev
- [ ] Member 2: Leyla Hasanzade
- [ ] Member 3: ____________
