"""Step 19: compare fitted lines with the Track 1 baseline references."""

import numpy as np

from data.generators import make_data, true_coefs
from models.fit import fit_linear

BASELINES = ("symmetric", "skewed")
SAMPLE_SIZES = (200, 1000, 5000)
SEEDS = range(5)
TRUTH_KEYS = {"squared": "mean", "absolute": "median", "mape": "mape_opt"}


def coefficient_table():
    """Return a Markdown table of estimates and Step 7 coefficient references."""
    lines = [
        "| Data | n | Loss | Mean fitted b₀ | Mean fitted b₁ | Step 7 b₀ | Step 7 b₁ | RMS line gap |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    x_grid = np.linspace(0, 10, 201)
    for kind in BASELINES:
        truth = true_coefs(kind)
        for n in SAMPLE_SIZES:
            fits = {loss: [] for loss in TRUTH_KEYS}
            for seed in SEEDS:
                X, y, _ = make_data(kind, n, seed=seed)
                for loss, estimates in fits.items():
                    estimates.append(fit_linear(X, y, loss))

            for loss, estimates in fits.items():
                target = truth[TRUTH_KEYS[loss]]
                true_intercept, true_slope = target["b0"], target["b1"]
                coefs = np.asarray(estimates)
                mean_intercept, mean_slope = coefs.mean(axis=0)
                delta = coefs - [true_intercept, true_slope]
                line_error = delta[:, :1] + delta[:, 1:] * x_grid
                rms_gap = np.sqrt(np.mean(line_error**2))
                label = "mape (proxy)" if (kind, loss) == ("symmetric", "mape") else loss
                lines.append(
                    f"| {kind} | {n} | {label} | {mean_intercept:.4f} | {mean_slope:.4f} | "
                    f"{true_intercept:.4f} | {true_slope:.4f} | {rms_gap:.4f} |"
                )
    return "\n".join(lines)


if __name__ == "__main__":
    print(coefficient_table())
