# Step 25: real data run

Data: data/real/clean.csv (gas turbine CO, Step 11), 7 standardised features, target CO
left as it is. For every seed, n rows are drawn from the train years 2011-2013 and the
three losses are fitted on them. Each fit is scored on the test years 2014-2015
(14,535 rows) and on the train-year rows that were not drawn (17,191 rows for n = 5000).
Code: experiments/run_real.py, results: results/real_results.csv, MLflow runs
`real_n<n>_seed<seed>`. Numbers below are for n = 5000, mean +/- std over 10 seeds.

| Scored on | Loss | RMSE | MAE | R2 | MAPE | MAPE without the 1% smallest y | Mean prediction | Share of y above prediction |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| held-out rows 2011-13 | squared | **1.489 +/- 0.026** | 0.800 +/- 0.012 | **0.573 +/- 0.007** | 0.922 +/- 0.080 | 0.552 +/- 0.015 | 2.219 | 0.460 |
| held-out rows 2011-13 | absolute | 1.526 +/- 0.030 | **0.754 +/- 0.003** | 0.552 +/- 0.009 | 0.784 +/- 0.061 | 0.475 +/- 0.007 | 2.079 | 0.498 |
| held-out rows 2011-13 | mape | 1.734 +/- 0.031 | 0.914 +/- 0.028 | 0.421 +/- 0.018 | **0.579 +/- 0.017** | **0.452 +/- 0.027** | 1.522 | 0.759 |
| test years 2014-15 | squared | 1.716 +/- 0.093 | 1.137 +/- 0.069 | 0.384 +/- 0.068 | 0.957 +/- 0.013 | 0.525 +/- 0.030 | 2.083 | 0.599 |
| test years 2014-15 | absolute | **1.586 +/- 0.007** | **0.989 +/- 0.008** | **0.475 +/- 0.004** | 1.001 +/- 0.010 | 0.465 +/- 0.004 | 2.690 | 0.452 |
| test years 2014-15 | mape | 1.739 +/- 0.086 | 1.035 +/- 0.092 | 0.368 +/- 0.063 | **0.857 +/- 0.024** | **0.450 +/- 0.037** | 2.012 | 0.668 |

## Do the synthetic findings hold?

| Synthetic finding | Held-out rows 2011-13 | Test years 2014-15 |
| --- | --- | --- |
| Squared loss has the lowest RMSE and the highest R2 | holds | does not hold: LAD is better (RMSE 1.586 vs 1.716) |
| Absolute loss has the lowest MAE | holds | holds |
| MAPE loss has the lowest MAPE | holds | holds |
| On skewed data the mean predictions go MAPE < median < mean (Step 24a) | holds: 1.52 < 2.08 < 2.22 | does not hold: MAPE 2.01 < OLS 2.08 < LAD 2.69 |
| The MAPE line under-predicts most targets | holds: 76% of y above it (LAD 50%) | holds: 67% (LAD 45%) |
| The MAPE line is about e^(-sigma^2) times the median line | roughly: MAPE / LAD mean prediction 0.73 +/- 0.02, lognormal guess 0.71 with sigma = sd of log(y / LAD prediction) = 0.59 | not checked (different years) |
| Targets near 0 dominate the MAPE weights and the test MAPE (Step 24b) | holds: the 1% largest weights hold 27% of the total, ESS/n = 0.08 (close to synthetic near_zero at shift 3.5) | holds: without the 1% smallest CO values every test MAPE drops from 0.86-1.00 to 0.45-0.53 |

- On rows from the same years as the training rows every synthetic finding holds. Each
  loss wins its own metric, and the lines are in the order MAPE < median < mean.
- On the official test years OLS loses RMSE and R2 to LAD, and its scores change a lot from
  seed to seed (std 0.093 against 0.007 for LAD). CO is higher in 2014-2015 (mean 2.61 and
  median 1.96, against 2.21 and 1.52 in 2011-2013) and several features move by 0.2-0.35
  train standard deviations (AH, AFDP, TIT, TAT). The lines are fitted on 2011-2013 and
  have to extrapolate, so the ranking on RMSE comes from the change between years, not
  from the loss.
- The real target behaves like the synthetic near-zero case. A few CO values close to 0 carry
  a large part of the MAPE weight and of the test MAPE. That is why every model has a test
  MAPE near 1, and LAD (1.001) is even slightly worse than predicting 0 everywhere. The
  weights are about as concentrated as synthetic near_zero at shift 3.5. On the held-out rows
  the MAPE model's RMSE is 1.16 times that of OLS (1.734 / 1.489), close to the 1.17 found
  there. That puts it in the "degrading" zone of Step 24b, not the "unusable" one. Part of this
  gap also comes from the skew (Step 24a), not only from the near-zero values.
