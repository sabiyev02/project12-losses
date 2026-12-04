# Track 1 (Member 1) starter code

- data/generators.py      Steps 5-7: make_data(kind, n, params, seed) -> X, y, truth
- tests/test_generators.py Step 7 unit test: closed form vs Monte Carlo (10^6 draws)
- experiments/mlflow_utils.py  Step 8: log_run(run_name, params, metrics, figures)
- notebooks/demo.ipynb    Step 12: live demo (runs in about 1 second)

Run tests from the repo root:   python -m pytest tests -q
See MLflow runs:                mlflow ui --backend-store-uri sqlite:///mlflow.db

Kinds and their main params (defaults in DEFAULTS):
- symmetric  Gaussian noise. b0, b1, a, c
- skewed     shifted lognormal noise (mean 0). a, c, sigma (b0, b1 derived so y = (a+cx)*LogNormal(0, sigma^2))
- hetero     c = how fast noise grows with x (vary it from 0). noise = "lognormal" or "gaussian"
- outliers   frac = share of rows corrupted (y only), direction = "high" (x5-10) or "low" (x0.02-0.1)
- near_zero  shift = how far the mean line moves down toward 0

truth keys: mean, median, mape_opt (per row), p_nonpos (P(Y<=0|x)), is_outlier, params, noise.
mape_opt is NaN where P(Y<=0|x) > 1e-6, because MAPE's optimum is not defined there.
true_coefs(kind, params) gives each truth line's b0, b1 and how far it is from a straight line.

- data/preprocess.py      Step 11: raw.csv -> data/real/clean.csv (edit TARGET, DROP, TRAIN_YEARS)
- models/fit.py, metrics/scores.py  Step 4 stubs for Members 2 and 3 (sklearn stand-ins)


## Setup (once per laptop)
```powershell
git clone https://github.com/sabiyev02/project12-losses.git
cd project12-losses
python -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.venv\Scripts\Activate.ps1          # Mac: source .venv/bin/activate
python -m pip install -r requirements.txt ipykernel
python -m pytest tests -q           # should print: 15 passed
```