"""Step 26: "who wins" table, the main table of the report.

For every setting of the Step 21 grid and for the real data (Step 25), the best
loss under each metric: lowest RMSE, MAE and MAPE, highest R2. Only n = 5000
training rows, and every cell is the winner's mean +/- std over the 10 seeds.

Ties: on one seed the three fits are scored on the same test set, so they are
compared seed by seed. A loss wins alone only if it beats each other loss in at
least 9 of the 10 seeds (sign test, p < 0.05). Otherwise every loss that is not
beaten that clearly shares the cell.

Outlier settings come twice: scored on all test rows (the test set has the same
share of outliers as the training set, as in results.csv) and on the clean test
rows only (Step 23). frac = 0 is the same data as "symmetric" and is left out.

Needs results/results.csv (Step 21), results/outlier_study.csv (Step 23) and
results/real_results.csv (Step 25).
Run from the repo root:  python -m experiments.who_wins
Saves results/who_wins.csv and report/who_wins.md
"""
from pathlib import Path

import numpy as np
import pandas as pd

N = 5000
LOSSES = ("squared", "absolute", "mape")
METRICS = ("rmse", "mae", "r2", "mape")
HIGHER_IS_BETTER = {"r2"}
NAME = {"squared": "OLS", "absolute": "LAD", "mape": "MAPE"}
HEADER = {"rmse": "RMSE", "mae": "MAE", "r2": "R2", "mape": "MAPE"}
MIN_WINS = 9          # out of 10 seeds


def frac_label(row):
    return f"{row.direction}, {100 * row.frac:g}%"


def load():
    """All results at n = 5000 in one frame: data, setting, seed, loss + 4 metrics."""
    cols = ["setting", "seed", "loss"] + list(METRICS)
    grid = pd.read_csv("results/results.csv")
    grid = grid[grid.n == N]
    out = grid[(grid.kind == "outliers") & (grid.frac > 0)]
    out = out.assign(setting=out.apply(frac_label, axis=1))

    # same fits as the grid, scored again on the clean test rows only
    study = pd.read_csv("results/outlier_study.csv")
    study = study[np.isin(study.frac, out.frac.unique())]
    study = study.assign(setting=study.apply(frac_label, axis=1))
    check = study.merge(out, on=["setting", "seed", "loss"], suffixes=("", "_grid"))
    assert len(check) == len(study) and np.allclose(check.rmse, check.rmse_grid), \
        "outlier_study.csv and results.csv do not have the same fits"
    clean = study[cols[:3]].assign(**{m: study[f"clean_{m}"] for m in METRICS})

    real = pd.read_csv("results/real_results.csv")
    real = real[real.n == N].assign(setting=f"{N} rows from 2011-13")
    hold = real[cols[:3]].assign(**{m: real[f"hold_{m}"] for m in METRICS})

    parts = [grid[grid.kind == kind][cols].assign(data=kind)
             for kind in ("symmetric", "skewed", "hetero")]
    parts += [out[cols].assign(data="outliers, all test rows"),
              clean.assign(data="outliers, clean test rows"),
              grid[grid.kind == "near_zero"][cols].assign(data="near_zero"),
              real[cols].assign(data="real CO, test years 2014-15"),
              hold.assign(data="real CO, held-out rows 2011-13")]
    return pd.concat(parts, ignore_index=True)


def check_r2_rmse(df):
    """On one test set R2 = 1 - MSE / Var(y), so the RMSE and R2 winners must agree."""
    for (data, setting, seed), g in df.groupby(["data", "setting", "seed"]):
        g = g.set_index("loss")
        assert g.rmse.idxmin() == g.r2.idxmax(), (data, setting, seed)


def compare(values, metric):
    """values: seeds x losses for one setting and metric. Returns one row per loss."""
    sign = -1 if metric in HIGHER_IS_BETTER else 1
    mean = values.mean()
    best = (sign * mean).idxmin()
    out = []
    for loss in values.columns:
        beaten = int((sign * values[best] < sign * values[loss]).sum())
        out.append(dict(loss=loss, mean=mean[loss], std=values[loss].std(),
                        best=loss == best,
                        beaten_in=np.nan if loss == best else beaten,
                        wins=loss == best or beaten < MIN_WINS))
    return out


def who_wins(df):
    rows = []
    for (data, setting), g in df.groupby(["data", "setting"], sort=False):
        for metric in METRICS:
            values = g.pivot(index="seed", columns="loss", values=metric)[list(LOSSES)]
            for r in compare(values, metric):
                rows.append(dict(data=data, setting=setting, metric=metric, **r))
    return pd.DataFrame(rows)


def cell(part):
    best = part[part.best].iloc[0]
    winners = part[part.wins].sort_values("mean", ascending=part.metric.iloc[0] not in HIGHER_IS_BETTER)
    names = " = ".join(NAME[l] for l in winners.loss)
    return f"{names}: {best['mean']:.3f} +/- {best['std']:.3f}"


def markdown(table):
    lines = [
        "# Step 26: who wins",
        "",
        f"Best loss under each metric (OLS = squared loss, LAD = absolute loss, MAPE = MAPE loss), "
        f"n = {N} training rows, mean +/- std of the winner over 10 seeds. Lower is better for "
        "RMSE, MAE and MAPE, higher for R2. A loss wins alone only if it beats each other loss "
        f"in at least {MIN_WINS} of the 10 seeds on the same test set (sign test, p < 0.05); "
        "otherwise the losses that are not beaten that clearly share the cell, written A = B "
        "(best mean first).",
        "",
        "Outliers: \"all test rows\" is the test set of the grid, with the same share of outliers "
        "as the training set; \"clean test rows\" scores the same fits only on the rows that are "
        "not outliers. frac = 0 is the same data as symmetric and is left out. Real data: 5000 rows "
        "drawn from the train years 2011-2013 (Step 25), scored on the test years 2014-2015 and "
        "on the train-year rows that were not drawn.",
        "",
        "Same numbers in different rows are not a bug. near_zero only moves y by a constant, "
        "and skewed sigma=0.6 and hetero c=0.5 use the same random draws and differ only by a "
        "straight line. OLS and LAD absorb both, so their residuals do not change.",
        "",
        "| Data | Setting | " + " | ".join(HEADER[m] for m in METRICS) + " |",
        "| --- | --- | " + " | ".join("---" for _ in METRICS) + " |",
    ]
    for (data, setting), g in table.groupby(["data", "setting"], sort=False):
        cells = [cell(g[g.metric == m]) for m in METRICS]
        lines.append(f"| {data} | {setting} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main():
    df = load()
    check_r2_rmse(df)
    table = who_wins(df)
    Path("results").mkdir(exist_ok=True)
    table.to_csv("results/who_wins.csv", index=False)
    text = markdown(table)
    Path("report/who_wins.md").write_text(text)
    print(text)
    print("saved results/who_wins.csv and report/who_wins.md")


if __name__ == "__main__":
    main()
