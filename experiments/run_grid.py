"""Step 21: experiment grid.

kind x level x n in {200, 1000, 5000} x 10 seeds. For every data set we fit
the three losses, score them on a separate test set (seed + 10_000, always
5000 rows so the metrics compare across n) and log the run with Step 8.

Run from the repo root:
    python -m experiments.run_grid              # with MLflow
    python -m experiments.run_grid --no-mlflow

Output: results/results.csv, one row per (kind, level, n, seed, loss) with the
fitted line, the true line of that loss's target and the four test metrics.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from data.generators import make_data, true_coefs
from metrics.scores import score
from models.fit import fit_linear

LOSSES = ("squared", "absolute", "mape")
TARGET = {"squared": "mean", "absolute": "median", "mape": "mape_opt"}
METRICS = ("rmse", "mae", "r2", "mape")
SIZES = (200, 1000, 5000)
SEEDS = range(10)
N_TEST = 5000
OUT = Path("results/results.csv")

LEVELS = {
    "symmetric": [{}],
    "skewed": [{"sigma": s} for s in (0.3, 0.6, 1.0)],
    "hetero": [{"c": c} for c in (0.0, 0.25, 0.5, 1.0)],
    "outliers": [{"frac": f, "direction": d}
                 for d in ("high", "low") for f in (0.0, 0.05, 0.1, 0.2)],
    "near_zero": [{"shift": s} for s in (0.0, 2.0, 4.0, 6.0)],
}


def setting_name(level):
    return ",".join(f"{k}={v}" for k, v in level.items()) or "default"


def run_one(kind, level, n, seed, truth, test):
    """Fit and score the three losses on one training set."""
    X, y, _ = make_data(kind, n, level, seed=seed)
    X_test, y_test = test
    rows = []
    for loss in LOSSES:
        try:
            coef = fit_linear(X, y, loss)
            metrics = score(y_test, coef[0] + X_test @ coef[1:])
        except (ValueError, RuntimeError) as err:
            # keep the grid going, the row is just NaN
            print(f"  failed: {kind} {setting_name(level)} n={n} seed={seed} {loss}: {err}")
            coef = [np.nan, np.nan]
            metrics = dict.fromkeys(METRICS, np.nan)
        target = truth[TARGET[loss]]
        rows.append(dict(kind=kind, setting=setting_name(level), **level, n=n,
                         seed=seed, loss=loss, b0=coef[0], b1=coef[1],
                         true_b0=target["b0"], true_b1=target["b1"], **metrics))
    return rows


def main(use_mlflow=True):
    if use_mlflow:
        from experiments.mlflow_utils import log_run

    rows = []
    start = time.time()
    for kind, levels in LEVELS.items():
        for level in levels:
            truth = true_coefs(kind, level)
            for seed in SEEDS:
                # the test set does not depend on n, so make it once per seed
                X_test, y_test, _ = make_data(kind, N_TEST, level, seed=seed + 10_000)
                for n in SIZES:
                    new_rows = run_one(kind, level, n, seed, truth, (X_test, y_test))
                    rows += new_rows
                    if use_mlflow:
                        log_run(f"{kind}_n{n}_seed{seed}",
                                params=dict(kind=kind, setting=setting_name(level),
                                            n=n, seed=seed, n_test=N_TEST, **level),
                                metrics={r["loss"]: {m: r[m] for m in METRICS}
                                         for r in new_rows},
                                tags={"track": "experiments", "step": "21"})
            print(f"{kind:10s} {setting_name(level):24s} {time.time() - start:6.0f}s")

    df = pd.DataFrame(rows)
    OUT.parent.mkdir(exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"saved {len(df)} rows to {OUT}")
    return df


if __name__ == "__main__":
    main(use_mlflow="--no-mlflow" not in sys.argv)
