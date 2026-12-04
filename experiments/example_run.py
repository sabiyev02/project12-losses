import matplotlib
matplotlib.use("Agg")                       # save plots without opening a window
import matplotlib.pyplot as plt
from data.generators import make_data
from models.fit import fit_linear
from metrics.scores import score
from experiments.mlflow_utils import log_run

kind, n, seed, params = "skewed", 1000, 0, {"sigma": 0.6}
X, y, t = make_data(kind, n, params, seed=seed)
X_te, y_te, _ = make_data(kind, 5000, params, seed=seed + 10_000)   # separate test set

metrics, fig = {}, plt.figure()
for loss in ("squared", "absolute", "mape"):
    coef = fit_linear(X, y, loss)
    metrics[loss] = score(y_te, coef[0] + X_te @ coef[1:])
    plt.plot([0, 10], [coef[0], coef[0] + 10 * coef[1]], label=loss)
plt.legend()

run_id = log_run(f"{kind}_n{n}_seed{seed}",
                 params={"kind": kind, "n": n, "seed": seed, "gen": t["params"]},
                 metrics=metrics, figures={"fitted_lines": fig}, tags={"track": "experiments"})
print("logged run", run_id)