# Track 3 (Member 3): experiments

Steps 20-26. Run everything from the repo root with the venv active (setup in README_track1.md).

| Step | Code | Output |
| --- | --- | --- |
| 20 Metrics | metrics/scores.py, tests/test_metrics.py | `score(y_true, y_pred)` -> rmse, mae, r2, mape |
| 21 Experiment grid | experiments/run_grid.py | results/results.csv, MLflow runs `<kind>_n<n>_seed<seed>` |
| 22 Heteroscedasticity | experiments/hetero_study.py | results/hetero_study.csv, report/fig_hetero_lines.png, report/fig_hetero_slope.png |
| 23 Outliers | experiments/outlier_study.py | results/outlier_study.csv, report/fig_outlier_coef.png, report/outlier_study.md |
| 24 MAPE bias, near zero | experiments/mape_study.py | results/mape_bias.csv, results/near_zero_study.csv, report/fig_mape_bias.png, report/fig_near_zero.png, report/mape_study.md |
| 25 Real data | experiments/run_real.py | results/real_results.csv, MLflow runs `real_n<n>_seed<seed>`, report/real_data.md |
| 26 Who wins | experiments/who_wins.py | results/who_wins.csv, report/who_wins.md (main table) |

```
python -m pytest tests -q
python -m experiments.run_grid          # add --no-mlflow to skip MLflow
python -m experiments.hetero_study
python -m experiments.outlier_study
python -m experiments.mape_study
python -m experiments.run_real          # add --no-mlflow to skip MLflow
python -m experiments.who_wins          # needs results.csv, outlier_study.csv, real_results.csv
```

The grid uses n = 200, 1000 and 5000; the studies of Steps 22-24 use n = 5000. All use
10 seeds. Synthetic test sets are made with `seed + 10_000` (5000 rows); the real data
uses its year split (Step 25). Rerunning run_grid or run_real adds new MLflow runs next
to the old ones.

## Main findings

- Each loss learns its own target and wins its own metric. OLS goes to the mean, LAD to
  the median and MAPE to the 1/|y| weighted median. In the who-wins table each loss wins
  (or ties) its own metric in 86 of 104 cells. All 18 exceptions are cases where the test
  rows do not come from the same distribution as the training rows: the outlier fits scored
  on clean rows, and the real data scored on the later years. RMSE and R2 always pick the
  same winner, seed by seed (checked in who_wins.py, see the Step 20 note in metrics/scores.py).
- Heteroscedasticity (Step 22). The OLS slope stays at the mean slope for every c (1.008
  at c = 1). LAD and MAPE drift down with their targets (0.813 and 0.546 at c = 1, targets
  0.803 and about 0.53).
- Outliers (Step 23). OLS breaks in both directions (slope 2.30 with 20% high outliers,
  0.81 with 20% low ones). LAD holds (within 0.033 of the clean slope). MAPE ignores high
  outliers but collapses between 4% and 5% low outliers, where they start to hold half of
  the 1/|y| weight (theory 4.7%).
- MAPE bias (Step 24a). On lognormal data the fitted MAPE slope is e^(-sigma^2) times
  the LAD slope (within 0.004 for sigma = 0.2 to 1.2), and a share Phi(sigma) of the
  targets lies above the MAPE line (72.5% at sigma = 0.6).
- Near-zero targets (Step 24b). As the targets move toward 0, a few rows take over the
  MAPE weights (ESS/n from 0.88 down to 0.007) and the test MAPE of every model climbs to
  about 1, even for OLS and LAD whose lines do not move. The MAPE model itself degrades
  from shift 2.5-3 and becomes unusable at shift 5-5.5 (RMSE 1.47 and 1.93 times OLS), when
  the mean line reaches 0 inside the data and 4-7% of the targets are <= 0. The test MAPE
  alone does not show this.
- Real data (Step 25). On held-out rows from the training years every synthetic finding
  holds. On the official test years LAD beats OLS on RMSE and R2 (1.586 vs 1.716), because CO
  and several features shift between 2011-2013 and 2014-2015. A few CO values near 0 make
  every test MAPE close to 1 (0.45-0.53 without the 1% smallest targets).
- The test rows decide the winner (Step 26). If the test set has the same outliers as the
  training set, the broken fits still win (OLS on RMSE with high outliers, the collapsed MAPE
  line on MAPE with low outliers). On the clean rows LAD and MAPE win instead. The main table
  shows both.
