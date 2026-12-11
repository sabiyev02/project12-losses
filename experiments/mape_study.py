"""Step 24: MAPE bias and near-zero study.

(a) Bias on skewed data. Kind "skewed": y = (1 + 0.5x) * L, L ~ LogNormal(0, sigma^2).
    The median line is 1 + 0.5x, the mean line is e^(sigma^2/2) times that and
    the MAPE optimum is e^(-sigma^2) times that (Track 2, lognormal check). So the
    MAPE line sits below the median line by the same factor e^(-sigma^2) at every x
    (0.70 at sigma = 0.6, 0.37 at sigma = 1). We compare fitted slopes, because
    the intercepts are noisier. The MAPE line also under-predicts most targets:
    P(Y > MAPE line) = P(L > e^(-sigma^2)) = Phi(sigma), against 1/2 for the median.

(b) Near-zero targets. Kind "near_zero": y = (5 - shift) + x + eps, Gaussian eps,
    x in [0, 10]. A larger shift moves the mean line down, more targets come close
    to 0 and their MAPE weights 1/|y| blow up. For every training set we measure
    how concentrated the weights are:
      top1_share  share of the total weight held by the 1% largest weights
      ess_frac    effective sample size (sum w)^2 / sum(w^2) divided by n
                  (1 if all weights are equal, about 1/n if one row has them all)
      p_nonpos    P(Y <= 0), averaged over the rows (from the generator)
    The generator gives a MAPE reference line only at shift 0. Gaussian noise has
    mass near 0, so the MAPE optimum is not defined (Track 2, Step 17) and mape_opt
    is NaN from shift 0.5 on. The fitted lines are compared with the true mean line
    5 - shift + x instead.
    Rule: the MAPE model is "unusable" once its mean test RMSE over the seeds is
    more than RMSE_LIMIT times the OLS test RMSE. Test MAPE is not used for this
    rule: near 0 it blows up for every model, also for OLS and LAD whose lines do
    not move at all.

Run from the repo root:  python -m experiments.mape_study
Saves results/mape_bias.csv, results/near_zero_study.csv,
report/fig_mape_bias.png and report/fig_near_zero.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm

from data.generators import make_data, true_coefs
from metrics.scores import score
from models.fit import fit_linear

SIGMAS = (0.2, 0.4, 0.6, 0.8, 1.0, 1.2)
SHIFTS = np.round(np.arange(0, 6.01, 0.5), 1)
RMSE_LIMIT = 1.5
N = 5000
N_TEST = 5000
SEEDS = range(10)
LOSSES = ("squared", "absolute", "mape")
TARGET = {"squared": "mean", "absolute": "median", "mape": "mape_opt"}
NAME = {"squared": "OLS", "absolute": "LAD", "mape": "MAPE"}
COLOR = {"squared": "C0", "absolute": "C1", "mape": "C2"}


def weight_stats(y):
    """How concentrated the MAPE weights 1/|y| are (also used in Step 25)."""
    w = 1 / np.abs(y)
    top = np.sort(w)[::-1][:max(1, len(w) // 100)]
    return dict(top1_share=top.sum() / w.sum(),
                ess_frac=w.sum() ** 2 / (w ** 2).sum() / len(w))


# ------------------------------------------------------------- (a) bias
def collect_bias():
    rows = []
    for sigma in SIGMAS:
        truth = true_coefs("skewed", {"sigma": sigma})
        for seed in SEEDS:
            X, y, _ = make_data("skewed", N, {"sigma": sigma}, seed=seed)
            X_test, y_test, _ = make_data("skewed", N_TEST, {"sigma": sigma}, seed=seed + 10_000)
            for loss in LOSSES:
                coef = fit_linear(X, y, loss)
                pred = coef[0] + X_test @ coef[1:]
                target = truth[TARGET[loss]]
                rows.append(dict(sigma=sigma, seed=seed, loss=loss, b0=coef[0], b1=coef[1],
                                 true_b0=target["b0"], true_b1=target["b1"],
                                 share_above=np.mean(y_test > pred)))
        print(f"sigma = {sigma:.1f} done")
    return pd.DataFrame(rows)


def slope_ratios(df):
    """OLS and MAPE slope divided by the LAD slope of the same data set."""
    b1 = df.pivot_table(index=["sigma", "seed"], columns="loss", values="b1")
    return pd.DataFrame({"squared": b1["squared"] / b1["absolute"],
                         "mape": b1["mape"] / b1["absolute"]})


def plot_bias(df):
    ratio = slope_ratios(df).groupby("sigma")
    fine = np.linspace(0, max(SIGMAS), 100)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    ax = axes[0]
    for loss, theory, text in (("squared", np.exp(fine ** 2 / 2), "e^(sigma^2/2)"),
                               ("mape", np.exp(-fine ** 2), "e^(-sigma^2)")):
        m, s = ratio[loss].mean(), ratio[loss].std()
        ax.errorbar(m.index, m.values, yerr=s.values, fmt="o", color=COLOR[loss], capsize=3,
                    label=f"{NAME[loss]} slope / LAD slope")
        ax.plot(fine, theory, "--", color=COLOR[loss], label=f"theory {text}")
    ax.axhline(1, color=COLOR["absolute"], lw=1, label="LAD (median line)")
    ax.set_title("fitted slope relative to the median line")
    ax.set_xlabel("sigma")
    ax.set_ylabel("slope ratio")
    ax.legend(fontsize=8)

    ax = axes[1]
    share = df.groupby(["loss", "sigma"]).share_above
    theory = {"squared": norm.cdf(-fine / 2), "absolute": np.full_like(fine, 0.5),
              "mape": norm.cdf(fine)}
    for loss in LOSSES:
        m, s = share.mean()[loss], share.std()[loss]
        ax.errorbar(m.index, m.values, yerr=s.values, fmt="o", color=COLOR[loss], capsize=3,
                    label=f"{NAME[loss]} fit")
        ax.plot(fine, theory[loss], "--", color=COLOR[loss])
    ax.set_title("share of test targets above the fitted line (dashed: theory)")
    ax.set_xlabel("sigma")
    ax.set_ylabel("share of y above prediction")
    ax.legend(fontsize=8)
    fig.suptitle(f"Skewed data: MAPE under-predicts (n = {N}, mean +/- std over {len(SEEDS)} seeds)")
    fig.tight_layout()
    return fig


# -------------------------------------------------------- (b) near zero
def collect_near_zero():
    rows = []
    for shift in SHIFTS:
        mean_line = true_coefs("near_zero", {"shift": shift})["mean"]
        for seed in SEEDS:
            X, y, truth = make_data("near_zero", N, {"shift": shift}, seed=seed)
            X_test, y_test, _ = make_data("near_zero", N_TEST, {"shift": shift}, seed=seed + 10_000)
            info = dict(p_nonpos=truth["p_nonpos"].mean(), **weight_stats(y))
            for loss in LOSSES:
                coef = fit_linear(X, y, loss)
                metrics = score(y_test, coef[0] + X_test @ coef[1:])
                rows.append(dict(shift=shift, seed=seed, loss=loss, b0=coef[0], b1=coef[1],
                                 mean_b0=mean_line["b0"], mean_b1=mean_line["b1"],
                                 **info, **metrics))
        print(f"shift = {shift:.1f} done")
    return pd.DataFrame(rows)


def near_zero_table(df):
    """One row per shift: weights, MAPE fit and test metrics."""
    wide = df.pivot_table(index=["shift", "seed"], columns="loss", values=["rmse", "mape", "b1"])
    per_shift = df[df.loss == "mape"].groupby("shift")
    table = per_shift[["p_nonpos", "top1_share", "ess_frac"]].mean()
    table["MAPE b1"] = per_shift.b1.mean()
    table["MAPE b1 std"] = per_shift.b1.std()
    for loss in LOSSES:
        table[f"test MAPE {NAME[loss]}"] = wide["mape"][loss].groupby("shift").median()
    table["RMSE MAPE/OLS"] = (wide["rmse"]["mape"] / wide["rmse"]["squared"]).groupby("shift").mean()
    return table


def first_unusable(table):
    bad = table.index[table["RMSE MAPE/OLS"] > RMSE_LIMIT]
    return bad.min() if len(bad) else None


def plot_near_zero(df, table):
    start = first_unusable(table)
    wide = df.pivot_table(index=["shift", "seed"], columns="loss", values=["rmse", "mape", "b1"])
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))

    ax = axes[0, 0]
    ax.plot(table.index, table.top1_share, "o-", color="C3", ms=4, label="weight held by top 1% of rows")
    ax.plot(table.index, table.ess_frac, "s-", color="C4", ms=4, label="effective sample size / n")
    ax.set_yscale("log")
    ax.set_title("MAPE weights 1/|y| on the training set")
    ax.legend(fontsize=8)

    ax = axes[0, 1]
    for loss in LOSSES:
        by_shift = wide["mape"][loss].groupby("shift")
        ax.plot(table.index, by_shift.median(), "o-", color=COLOR[loss], ms=4, label=f"{NAME[loss]} fit")
        ax.fill_between(table.index, by_shift.min(), by_shift.max(), color=COLOR[loss], alpha=0.15)
    ax.axhline(1, color="black", ls="--", lw=1, label="always predict 0 (MAPE = 1)")
    ax.set_yscale("log")
    ax.set_title("test MAPE (median, band = min to max over seeds)")
    ax.legend(fontsize=8)

    ax = axes[1, 0]
    for loss in LOSSES:
        by_shift = wide["b1"][loss].groupby("shift")
        m, s = by_shift.mean(), by_shift.std()
        ax.plot(m.index, m.values, "o-", color=COLOR[loss], ms=4, label=f"{NAME[loss]} fit")
        ax.fill_between(m.index, m - s, m + s, color=COLOR[loss], alpha=0.2)
    ax.axhline(1, color="black", ls="--", lw=1, label="true mean slope")
    ax.set_title("fitted slope (mean +/- std over seeds)")
    ax.legend(fontsize=8)

    ax = axes[1, 1]
    for loss in ("absolute", "mape"):
        ratio = (wide["rmse"][loss] / wide["rmse"]["squared"]).groupby("shift")
        ax.plot(table.index, ratio.mean(), "o-", color=COLOR[loss], ms=4, label=f"{NAME[loss]} fit")
        ax.fill_between(table.index, ratio.min(), ratio.max(), color=COLOR[loss], alpha=0.2)
    ax.axhline(RMSE_LIMIT, color="black", ls="--", lw=1, label=f"limit {RMSE_LIMIT}")
    ax.set_title("test RMSE / OLS test RMSE (mean, band = min to max)")
    ax.legend(fontsize=8)

    for ax in axes.flat:
        if start is not None:
            ax.axvspan(start - 0.25, max(SHIFTS) + 0.25, color="red", alpha=0.07)
        ax.set_xlabel("shift (mean line 5 - shift + x)")
    fig.suptitle(f"Near-zero targets (n = {N}, {len(SEEDS)} seeds); "
                 f"red area: MAPE model unusable (RMSE > {RMSE_LIMIT} x OLS)")
    fig.tight_layout()
    return fig


def main():
    Path("results").mkdir(exist_ok=True)

    bias = collect_bias()
    bias.to_csv("results/mape_bias.csv", index=False)
    ratio = slope_ratios(bias).groupby("sigma").mape
    share = bias[bias.loss == "mape"].groupby("sigma").share_above.mean()
    print(pd.DataFrame({"MAPE/LAD slope": ratio.mean(), "std": ratio.std(),
                        "e^(-sigma^2)": np.exp(-np.array(SIGMAS) ** 2),
                        "share above MAPE line": share,
                        "Phi(sigma)": norm.cdf(SIGMAS)}).round(3).to_string())
    plot_bias(bias).savefig("report/fig_mape_bias.png", dpi=150, bbox_inches="tight")

    near = collect_near_zero()
    near.to_csv("results/near_zero_study.csv", index=False)
    table = near_zero_table(near)
    print(table.to_string(float_format=lambda v: f"{v:.3g}"))
    start = first_unusable(table)
    if start is None:
        print(f"MAPE model never more than {RMSE_LIMIT} x OLS in RMSE")
    else:
        row = table.loc[start]
        print(f"MAPE model unusable from shift = {start}: P(Y <= 0) = {row.p_nonpos:.3g}, "
              f"top 1% weight share = {row.top1_share:.2f}, ESS/n = {row.ess_frac:.3g}")
    plot_near_zero(near, table).savefig("report/fig_near_zero.png", dpi=150, bbox_inches="tight")
    print("saved report/fig_mape_bias.png and report/fig_near_zero.png")


if __name__ == "__main__":
    main()
