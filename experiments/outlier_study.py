"""Step 23: outlier study.

Data: kind "outliers". The clean part is y = 2 + x + (0.2 + 0.1x) * eps with
Gaussian eps, then a share frac (epsilon in the guide) of the rows gets its y
multiplied by U(5, 10) ("high") or by U(0.02, 0.1) ("low"). Only y is changed and
the truth stays the clean process, so every fit is compared with the clean target
of its loss: mean = median = 2 + x, MAPE optimum about 1.98 + 0.99x.

What we expect:
- OLS follows the mean of the corrupted data. y * f has mean m(x) * E[f], so the
  OLS line is (1 - frac + frac * E[f]) times the clean line: the slope becomes
  1 + 6.5 frac for high outliers and 1 - 0.94 frac for low ones. No frac is safe.
- LAD only moves by a quantile shift, so it stays close to the clean line up to
  frac = 20% in both directions.
- MAPE weights each row by 1/|y|. A high outlier gets E[1/f] = 0.14 times the
  weight of a clean row, so high outliers hardly matter (3% of the weight at
  frac = 20%). A low outlier gets E[1/f] = ln(5) / 0.08 = 20 times the weight,
  so the outliers hold half of the total weight once frac = 1 / (1 + 20.1) = 4.7%.
  After that the weighted median is inside the outliers and the MAPE line drops
  to about 0.06 times the clean line.

Each fit is also scored on a separate test set (seed + 10_000, 5000 rows) twice:
on all rows (outliers included, the same as run_grid.py) and on the clean rows
only ("clean_" columns). Step 26 uses both.

Run from the repo root:  python -m experiments.outlier_study
Saves results/outlier_study.csv and report/fig_outlier_coef.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data.generators import make_data, true_coefs
from metrics.scores import score
from models.fit import fit_linear

FRACS = (0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.075, 0.1, 0.125, 0.15, 0.175, 0.2)
DIRECTIONS = ("high", "low")
FACTOR = {"high": (5.0, 10.0), "low": (0.02, 0.1)}   # y * U(lo, hi), see data/generators.py
N = 5000
N_TEST = 5000
SEEDS = range(10)
LOSSES = ("squared", "absolute", "mape")
TARGET = {"squared": "mean", "absolute": "median", "mape": "mape_opt"}
NAME = {"squared": "OLS", "absolute": "LAD", "mape": "MAPE"}
COLOR = {"squared": "C0", "absolute": "C1", "mape": "C2"}


def mean_factor(direction):
    lo, hi = FACTOR[direction]
    return (lo + hi) / 2


def mean_inverse_factor(direction):
    lo, hi = FACTOR[direction]
    return np.log(hi / lo) / (hi - lo)


def mape_breakdown(direction):
    """Outlier share where the outliers hold half of the 1/|y| weight."""
    return 1 / (1 + mean_inverse_factor(direction))


def collect():
    clean = true_coefs("outliers", {"frac": 0.0})
    rows = []
    for direction in DIRECTIONS:
        for frac in FRACS:
            level = {"frac": frac, "direction": direction}
            for seed in SEEDS:
                X, y, truth = make_data("outliers", N, level, seed=seed)
                X_test, y_test, test_truth = make_data("outliers", N_TEST, level, seed=seed + 10_000)
                ok = ~test_truth["is_outlier"]
                w = 1 / np.abs(y)
                share = w[truth["is_outlier"]].sum() / w.sum()
                for loss in LOSSES:
                    coef = fit_linear(X, y, loss)
                    pred = coef[0] + X_test @ coef[1:]
                    target = clean[TARGET[loss]]
                    row = dict(direction=direction, frac=frac, seed=seed, loss=loss,
                               b0=coef[0], b1=coef[1], true_b0=target["b0"],
                               true_b1=target["b1"], outlier_weight=share)
                    row.update(score(y_test, pred))
                    row.update({f"clean_{k}": v for k, v in score(y_test[ok], pred[ok]).items()})
                    rows.append(row)
            print(f"{direction:4s} frac = {frac:.3f} done")
    return pd.DataFrame(rows)


def plot_coef_error(df):
    """Fitted minus clean coefficient vs the outlier share, mean +/- std over seeds."""
    df = df.assign(err_b0=df.b0 - df.true_b0, err_b1=df.b1 - df.true_b1)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fine = np.linspace(0, max(FRACS), 100)
    for i, direction in enumerate(DIRECTIONS):
        groups = df[df.direction == direction].groupby(["loss", "frac"])
        for j, (col, clean_value) in enumerate((("err_b0", 2.0), ("err_b1", 1.0))):
            ax = axes[i, j]
            for loss in LOSSES:
                m = groups[col].mean()[loss]
                s = groups[col].std()[loss]
                ax.plot(100 * m.index, m.values, "o-", color=COLOR[loss], ms=4,
                        label=f"{NAME[loss]} fit")
                ax.fill_between(100 * m.index, m - s, m + s, color=COLOR[loss], alpha=0.2)
            # OLS goes to (1 - frac + frac * E[f]) times the clean line
            ax.plot(100 * fine, fine * (mean_factor(direction) - 1) * clean_value, "--",
                    color=COLOR["squared"], lw=1.2, label="OLS theory")
            if direction == "low":
                ax.axvline(100 * mape_breakdown(direction), color="gray", ls=":",
                           label="outliers hold 1/2 of MAPE weight")
            ax.axhline(0, color="black", lw=0.8)
            ax.set_xlabel("outlier share (%)")
        lo, hi = FACTOR[direction]
        axes[i, 0].set_ylabel(f"{direction} outliers (y x {lo:g}-{hi:g})\nfitted b0 - clean b0")
        axes[i, 1].set_ylabel("fitted b1 - clean b1")
    axes[0, 0].legend(fontsize=8)
    axes[1, 0].legend(fontsize=8)
    axes[0, 0].set_title("intercept error")
    axes[0, 1].set_title("slope error")
    fig.suptitle(f"Coefficient error vs outlier share (n = {N}, mean +/- std over {len(SEEDS)} seeds)")
    fig.tight_layout()
    return fig


def main():
    df = collect()
    Path("results").mkdir(exist_ok=True)
    df.to_csv("results/outlier_study.csv", index=False)

    for direction in DIRECTIONS:
        part = df[df.direction == direction]
        table = part.pivot_table(index="frac", columns="loss", values="b1")[list(LOSSES)]
        table.columns = [f"{NAME[l]} b1" for l in LOSSES]
        table["outlier weight"] = part.groupby("frac").outlier_weight.mean()
        print(f"\n{direction} outliers (clean slope 1, MAPE target slope 0.99), "
              f"MAPE breakdown at frac = {mape_breakdown(direction):.3f}")
        print(table.round(3).to_string())

    plot_coef_error(df).savefig("report/fig_outlier_coef.png", dpi=150, bbox_inches="tight")
    print("saved report/fig_outlier_coef.png")


if __name__ == "__main__":
    main()
