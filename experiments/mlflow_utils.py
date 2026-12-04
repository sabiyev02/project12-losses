"""Step 8: log one run (parameters, metrics, plots) to MLflow.

Usage:
    from experiments.mlflow_utils import log_run
    log_run("skewed_n1000_seed0", params={...}, metrics={...}, figures={"fit": fig})

See runs with:  mlflow ui --backend-store-uri sqlite:///mlflow.db   (then open localhost:5000)
"""
import json
import numbers

import mlflow

TRACKING_URI = "sqlite:///mlflow.db"   # local file; add mlflow.db and mlruns/ to .gitignore
EXPERIMENT = "project12_losses"


def _flat(d, prefix=""):
    """Flatten nested dicts: {"mae": {"lad": 1}} -> {"mae.lad": 1}."""
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flat(v, key + "."))
        else:
            out[key] = v
    return out


def log_run(run_name, params=None, metrics=None, figures=None, tags=None,
            experiment=EXPERIMENT, tracking_uri=TRACKING_URI):
    """Log one run and return its run_id.

    params  : dict, anything (non-scalars are stored as JSON strings)
    metrics : dict of numbers (nested dicts allowed); NaN/inf are skipped
    figures : dict name -> matplotlib Figure, saved as plots/<name>.png
    """
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment)
    with mlflow.start_run(run_name=run_name) as run:
        for k, v in _flat(params or {}).items():
            mlflow.log_param(k, v if isinstance(v, (str, numbers.Number)) else json.dumps(v, default=str))
        for k, v in _flat(metrics or {}).items():
            if isinstance(v, numbers.Number) and v == v and abs(v) != float("inf"):
                mlflow.log_metric(k, float(v))
        for name, fig in (figures or {}).items():
            mlflow.log_figure(fig, f"plots/{name}.png")
        if tags:
            mlflow.set_tags(tags)
        return run.info.run_id
