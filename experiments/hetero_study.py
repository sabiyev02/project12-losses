"""Step 22: heteroscedasticity study.

Data: kind "hetero", y = 5 + x + (1 + c*x) * eps, eps = shifted lognormal
(sigma 0.6, mean 0). The mean line is 5 + x for every c. The median and the
MAPE optimum depend on the noise scale, so once the noise grows with x (c > 0)
their slopes go down: median slope = 1 + c * median(eps) = 1 - 0.197c and the
MAPE slope falls even faster. OLS keeps tracking the true mean, while the LAD
and MAPE lines drift away from it (each one follows its own target).

The MAPE truth bends a little here (up to 0.18 away from a line at c = 1), so
its reference is the best straight line from true_coefs, i.e. an approximation.

Run from the repo root:  python -m experiments.hetero_study
Saves report/fig_hetero_lines.png, report/fig_hetero_slope.png and
results/hetero_study.csv
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data.generators import make_data, true_coefs
from models.fit import fit_linear

C_VALUES = np.round(np.linspace(0, 1, 11), 2)
C_SHOW = (0.0, 0.5, 1.0)
N = 5000
SEEDS = range(10)
LOSSES = ("squared", "absolute", "mape")
TARGET = {"squared": "mean", "absolute": "median", "mape": "mape_opt"}
NAME = {"squared": "OLS", "absolute": "LAD", "mape": "MAPE"}
TRUE_NAME = {"mean": "true mean", "median": "true median",
             "mape_opt": "true MAPE opt. (approx.)"}
COLOR = {"squared": "C0", "absolute": "C1", "mape": "C2"}


def collect():
    rows = []
    for c in C_VALUES:
        truth = true_coefs("hetero", {"c": c})
        for seed in SEEDS:
            X, y, _ = make_data("hetero", N, {"c": c}, seed=seed)
            for loss in LOSSES:
                b0, b1 = fit_linear(X, y, loss)
                rows.append(dict(c=c, seed=seed, loss=loss, b0=b0, b1=b1,
                                 target_b0=truth[TARGET[loss]]["b0"],
                                 target_b1=truth[TARGET[loss]]["b1"],
                                 mean_b1=truth["mean"]["b1"]))
        print(f"c = {c:.1f} done")
    return pd.DataFrame(rows)


def plot_lines():
    """Data, fitted lines (solid) and true lines (dashed) for a few c."""
    fig, axes = plt.subplots(1, len(C_SHOW), figsize=(15, 4.5))
    xs = np.array([0.0, 10.0])
    for ax, c in zip(axes, C_SHOW):
        X, y, _ = make_data("hetero", N, {"c": c}, seed=0)
        truth = true_coefs("hetero", {"c": c})
        ax.scatter(X[:1000, 0], y[:1000], s=4, color="gray", alpha=0.3)
        for loss in LOSSES:
            b0, b1 = fit_linear(X, y, loss)
            t = truth[TARGET[loss]]
            ax.plot(xs, b0 + b1 * xs, color=COLOR[loss], lw=2, label=f"{NAME[loss]} fit")
            ax.plot(xs, t["b0"] + t["b1"] * xs, "--", color=COLOR[loss], lw=1.5,
                    label=TRUE_NAME[TARGET[loss]])
        ax.set_ylim(np.percentile(y, 0.5) - 1, np.percentile(y, 98))
        ax.set_title(f"c = {c}")
        ax.set_xlabel("x")
    axes[0].set_ylabel("y")
    axes[0].legend(fontsize=8, loc="upper left")
    fig.suptitle("Hetero data (n = 5000, seed 0): fitted vs true lines")
    fig.tight_layout()
    return fig


def plot_slope_error(df):
    """Fitted slope minus the true mean slope (left) and minus its own target (right)."""
    df = df.assign(vs_mean=df.b1 - df.mean_b1, vs_own=df.b1 - df.target_b1)
    groups = df.groupby(["loss", "c"])
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for loss in LOSSES:
        for ax, col in zip(axes, ("vs_mean", "vs_own")):
            m = groups[col].mean()[loss]
            s = groups[col].std()[loss]
            ax.plot(m.index, m.values, "o-", color=COLOR[loss], ms=4, label=f"{NAME[loss]} fit")
            ax.fill_between(m.index, m - s, m + s, color=COLOR[loss], alpha=0.2)
        drift = (groups["target_b1"].first() - groups["mean_b1"].first())[loss]
        axes[0].plot(drift.index, drift.values, "--", color=COLOR[loss],
                     label=f"theory: {TRUE_NAME[TARGET[loss]]}")
    axes[0].set_title("fitted slope - true mean slope")
    axes[1].set_title("fitted slope - slope of its own target")
    for ax in axes:
        ax.axhline(0, color="black", lw=0.8)
        ax.set_xlabel("c (noise growth)")
    axes[0].set_ylabel("slope error")
    axes[0].legend(fontsize=8)
    fig.suptitle(f"Slope error vs c (n = {N}, mean +/- std over {len(SEEDS)} seeds)")
    fig.tight_layout()
    return fig


def main():
    df = collect()
    Path("results").mkdir(exist_ok=True)
    df.to_csv("results/hetero_study.csv", index=False)

    table = df.pivot_table(index="c", columns="loss", values="b1")[list(LOSSES)]
    table.columns = [f"{NAME[l]} b1" for l in LOSSES]
    targets = df.pivot_table(index="c", columns="loss", values="target_b1")
    table["true median b1"] = targets["absolute"]
    table["true MAPE b1"] = targets["mape"]
    print(table.round(3).to_string())

    plot_lines().savefig("report/fig_hetero_lines.png", dpi=150, bbox_inches="tight")
    plot_slope_error(df).savefig("report/fig_hetero_slope.png", dpi=150, bbox_inches="tight")
    print("saved report/fig_hetero_lines.png and report/fig_hetero_slope.png")


if __name__ == "__main__":
    main()
