# Step 23: outlier study

Data: kind `outliers`, clean line y = 2 + x + (0.2 + 0.1x) * Gaussian noise, n = 5000,
10 seeds. A share of the rows has its y multiplied by 5-10 ("high") or by 0.02-0.1 ("low");
x is not changed. Errors are measured against the clean line of each loss (2 + x for OLS
and LAD, about 1.98 + 0.99x for MAPE). Code: experiments/outlier_study.py, results:
results/outlier_study.csv, figure: report/fig_outlier_coef.png.

Mean fitted slope (clean slope 1). "Outlier weight" is the share of the MAPE weights 1/|y|
that sits on the outlier rows.

| Outlier share | high: OLS | high: LAD | high: MAPE | high: outlier weight | low: OLS | low: LAD | low: MAPE | low: outlier weight |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0% | 1.002 | 1.002 | 0.991 | 0.000 | 1.002 | 1.002 | 0.991 | 0.000 |
| 1% | 1.059 | 1.004 | 0.992 | 0.001 | 0.993 | 1.001 | 0.967 | 0.173 |
| 2% | 1.135 | 1.005 | 0.992 | 0.003 | 0.982 | 0.999 | 0.933 | 0.289 |
| 3% | 1.215 | 1.006 | 0.991 | 0.004 | 0.970 | 0.997 | 0.894 | 0.375 |
| 4% | 1.229 | 1.008 | 0.992 | 0.006 | 0.968 | 0.997 | 0.875 | 0.457 |
| 5% | 1.336 | 1.009 | 0.993 | 0.007 | 0.953 | 0.995 | 0.077 | 0.509 |
| 10% | 1.626 | 1.016 | 0.993 | 0.015 | 0.912 | 0.988 | 0.063 | 0.693 |
| 20% | 2.295 | 1.033 | 0.995 | 0.034 | 0.815 | 0.969 | 0.051 | 0.835 |

- OLS breaks in both directions. It follows the mean of the corrupted data, which is
  (1 - share + share * E[factor]) times the clean line. That gives a slope of 1 + 6.5 * share
  for high outliers (2.30 at 20%) and 1 - 0.94 * share for low ones (0.81 at 20%). The fitted
  values sit on these theory lines (dashed in the figure). Even 1% of high outliers moves
  the slope by 0.06.
- LAD holds. Its slope stays within 0.033 of the clean slope up to 20% in both directions.
  The outliers only move it by a small quantile shift.
- MAPE depends on the direction. High outliers have large |y|, so they get small weights
  (3.4% of the total at 20%) and the MAPE line does not move. Low outliers get about 20 times
  the weight of a clean row. The MAPE line bends down slowly until 4% and then collapses between
  4% and 5% (slope 0.88 to 0.08), right where the outliers start to hold half of the
  weight. Theory: 1 / (1 + E[1/factor]) = 1 / (1 + 20.1) = 4.7%. After that the MAPE line runs
  through the outliers (about 0.06 times the clean line).
- Which test rows are used decides the winner. Scored on all test rows (outliers
  included, as in results.csv), OLS still has the best RMSE with 20% high outliers
  (20.4 against 22.5 for LAD). The collapsed MAPE line still has the best MAPE with 10% low
  outliers (0.89 against 1.84 for OLS and 1.98 for LAD). On the clean test rows both are
  by far the worst: OLS RMSE 9.88 against 0.76-0.80, MAPE-model MAPE 0.94 against 0.08-0.11.
  Step 26 shows both versions.
