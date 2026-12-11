"""Step 25: the Step 21 harness on the real data (data/real/clean.csv).

Target CO from the gas turbine data: positive and right-skewed, with a few values
very close to 0 (smallest 0.0004). The split is fixed by year: train 2011-2013,
test 2014-2015. To get seeds like in the synthetic grid, every run draws n rows
from the train years (n in {200, 1000, 5000}, 10 seeds), fits the three losses
on the 7 features and scores them on
  - the 2014-2015 test years: the main result, same columns as results.csv
  - the train-year rows that were not drawn ("hold_" columns). They come from the
    same years as the training rows, so if a finding holds here but not on the
    test years, the change between the years is the reason, not the loss.
Also saved for each run:
  - the MAPE weight diagnostics of the training rows (same as Step 24b) and the
    MAPE without the 1% smallest targets ("mape_trim"), to see how much of the
    score comes from targets close to 0
  - the mean prediction and the share of targets above the prediction, to check
    the MAPE < median < mean order seen on skewed data
  - log_sd, the sd of log(y / LAD prediction) on the held-out rows. If the noise
    were lognormal with this sigma, Step 24a says the MAPE line would sit about
    e^(-log_sd^2) times below the LAD line.

Run from the repo root:
    python -m experiments.run_real              # with MLflow
    python -m experiments.run_real --no-mlflow
Output: results/real_results.csv. In MLflow the test-year metrics are
<loss>.<metric> (as in Step 21) and the held-out ones <loss>.hold_<metric>.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.mape_study import weight_stats
from experiments.run_grid import LOSSES, METRICS, SEEDS, SIZES
from metrics.scores import score
from models.fit import fit_linear

DATA = Path("data/real/clean.csv")
META = Path("data/real/clean_meta.json")
OUT = Path("results/real_results.csv")
NAME = {"squared": "OLS", "absolute": "LAD", "mape": "MAPE"}
BEST = {"rmse": "min", "mae": "min", "r2": "max", "mape": "min"}


def load():
    meta = json.loads(META.read_text())
    df = pd.read_csv(DATA)
    feats, target = meta["features"], meta["target"]
    train, test = df[df.split == "train"], df[df.split == "test"]
    return (train[feats].to_numpy(), train[target].to_numpy(),
            test[feats].to_numpy(), test[target].to_numpy())


def trimmed_mape(y, pred):
    keep = y > np.quantile(y, 0.01)
    return np.mean(np.abs(y[keep] - pred[keep]) / y[keep])


def run_one(n, seed, data):
    X_all, y_all, X_test, y_test = data
    idx = np.random.default_rng(seed).permutation(len(y_all))
    X, y = X_all[idx[:n]], y_all[idx[:n]]
    X_hold, y_hold = X_all[idx[n:]], y_all[idx[n:]]
    coefs = {loss: fit_linear(X, y, loss) for loss in LOSSES}

    lad = coefs["absolute"][0] + X_hold @ coefs["absolute"][1:]
    ok = lad > 0
    info = dict(log_sd=np.std(np.log(y_hold[ok] / lad[ok])), **weight_stats(y))
    rows = []
    for loss, coef in coefs.items():
        row = dict(kind="real", setting="CO", n=n, seed=seed, loss=loss)
        for prefix, X_eval, y_eval in (("", X_test, y_test), ("hold_", X_hold, y_hold)):
            pred = coef[0] + X_eval @ coef[1:]
            row.update({prefix + k: v for k, v in score(y_eval, pred).items()})
            row[prefix + "mape_trim"] = trimmed_mape(y_eval, pred)
            row[prefix + "pred_mean"] = pred.mean()
            row[prefix + "share_above"] = np.mean(y_eval > pred)
        rows.append({**row, **info})
    return rows


def winner(part, col):
    means = part.groupby("loss")[col].mean()
    return means.idxmin() if BEST[col.replace("hold_", "")] == "min" else means.idxmax()


def check_findings(df, n=5000):
    """Print the n = 5000 summary and compare it with the synthetic findings."""
    part = df[df.n == n]
    for prefix, label in (("", "test years 2014-2015"), ("hold_", "held-out rows 2011-2013")):
        cols = [prefix + m for m in METRICS + ("mape_trim", "pred_mean", "share_above")]
        mean = part.groupby("loss")[cols].mean().loc[list(LOSSES)]
        std = part.groupby("loss")[cols].std().loc[list(LOSSES)]
        table = mean.round(3).astype(str) + " +/- " + std.round(3).astype(str)
        table.columns = [c.replace("hold_", "") for c in cols]
        print(f"\nn = {n}, scored on the {label} (mean +/- std over {part.seed.nunique()} seeds)")
        print(table.to_string())

    print("\nsynthetic finding                     test years   held-out rows")
    expected = (("rmse", "squared", "OLS has the lowest RMSE"), ("r2", "squared", "OLS has the highest R2"),
                ("mae", "absolute", "LAD has the lowest MAE"), ("mape", "mape", "MAPE has the lowest MAPE"))
    for col, loss, text in expected:
        got = [winner(part, prefix + col) for prefix in ("", "hold_")]
        print(f"{text:37s} " + "   ".join(f"{'yes' if g == loss else 'no (' + NAME[g] + ')':12s}"
                                           for g in got))
    for prefix in ("", "hold_"):
        order = part.groupby("loss")[prefix + "pred_mean"].mean().sort_values().index
        print(f"mean prediction order ({'test' if not prefix else 'held-out'}): "
              + " < ".join(NAME[l] for l in order))

    runs = part.drop_duplicates("seed")
    pred = part.pivot(index="seed", columns="loss", values="hold_pred_mean")
    ratio = pred["mape"] / pred["absolute"]
    s = runs.log_sd.mean()
    print(f"MAPE / LAD mean prediction on held-out rows: {ratio.mean():.3f} +/- {ratio.std():.3f}; "
          f"lognormal guess e^(-s^2) = {np.exp(-s ** 2):.3f} with s = {s:.3f}")
    print(f"MAPE weights on the training rows: top 1% hold {runs.top1_share.mean():.2f} "
          f"of the weight, ESS/n = {runs.ess_frac.mean():.4f}")


def main(use_mlflow=True):
    if use_mlflow:
        from experiments.mlflow_utils import log_run

    data = load()
    rows = []
    for n in SIZES:
        for seed in SEEDS:
            new_rows = run_one(n, seed, data)
            rows += new_rows
            if use_mlflow:
                log_run(f"real_n{n}_seed{seed}",
                        params=dict(kind="real", data=str(DATA), target="CO", n=n, seed=seed,
                                    n_test=len(data[3])),
                        metrics={r["loss"]: {p + m: r[p + m] for p in ("", "hold_") for m in METRICS}
                                 for r in new_rows},
                        tags={"track": "experiments", "step": "25"})
        print(f"n = {n} done")

    df = pd.DataFrame(rows)
    OUT.parent.mkdir(exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"saved {len(df)} rows to {OUT}")
    check_findings(df)
    return df


if __name__ == "__main__":
    main(use_mlflow="--no-mlflow" not in sys.argv)
