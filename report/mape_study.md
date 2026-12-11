# Step 24: MAPE bias and near-zero targets

Code: experiments/mape_study.py. n = 5000, 10 seeds, separate test sets with 5000 rows.

## (a) MAPE under-predicts on skewed data

Data: kind `skewed`, y = (1 + 0.5x) * L with L ~ LogNormal(0, sigma^2). The median line is
1 + 0.5x and the MAPE optimum is e^(-sigma^2) times the median line (Track 2, lognormal check).
Results: results/mape_bias.csv, figure: report/fig_mape_bias.png.

| sigma | MAPE slope / LAD slope | e^(-sigma^2) | share of test y above the MAPE line | Phi(sigma) |
| ---: | ---: | ---: | ---: | ---: |
| 0.2 | 0.960 +/- 0.005 | 0.961 | 0.578 | 0.579 |
| 0.4 | 0.850 +/- 0.010 | 0.852 | 0.654 | 0.655 |
| 0.6 | 0.694 +/- 0.016 | 0.698 | 0.725 | 0.726 |
| 0.8 | 0.529 +/- 0.019 | 0.527 | 0.785 | 0.788 |
| 1.0 | 0.369 +/- 0.014 | 0.368 | 0.839 | 0.841 |
| 1.2 | 0.235 +/- 0.016 | 0.237 | 0.883 | 0.885 |

- The fitted MAPE line is e^(-sigma^2) times the LAD line. The fitted ratio is within 0.004
  of the formula at every sigma, and the gap is far smaller than the seed-to-seed std. At
  sigma = 0.6 the MAPE predictions are 30% below the median; at sigma = 1 they are 63% below.
- So MAPE under-predicts most targets: a share Phi(sigma) of the test targets lies above the
  MAPE line (72.5% at sigma = 0.6, 83.9% at sigma = 1), against 50% for LAD. OLS goes the other
  way: its line is e^(sigma^2/2) times the median line and only Phi(-sigma/2) of the targets
  lie above it (left and right panels of the figure).
- The reason is the weight 1/|y|: an over-prediction of a small y costs more percent than the
  same miss on a large y, so the MAPE optimum moves to the low side.

## (b) Near-zero targets

Data: kind `near_zero`, y = (5 - shift) + x + Gaussian noise (sd 1), x in [0, 10]. A larger
shift moves the mean line down, so more targets are close to 0 and their weights 1/|y|
blow up. The generator gives a MAPE reference line only at shift 0. Gaussian noise has mass
near 0, so the MAPE optimum is not defined (Track 2, Step 17). The lines are therefore
compared with the true mean line (slope 1). Results: results/near_zero_study.csv, figure:
report/fig_near_zero.png. Weights are measured on the training rows: the share of the total
weight held by the 1% largest weights, and the effective sample size
(sum w)^2 / sum(w^2) divided by n. Test MAPE is the median over seeds, because single
seeds jump when one test target is very close to 0.

| shift | P(Y <= 0) | top 1% weight share | ESS / n | MAPE slope (std) | test MAPE: OLS | LAD | MAPE | RMSE MAPE / OLS |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.0 | 5e-09 | 0.025 | 0.878 | 1.02 (0.007) | 0.091 | 0.091 | 0.090 | 1.01 |
| 0.5 | 7e-08 | 0.028 | 0.858 | 1.02 (0.007) | 0.097 | 0.097 | 0.096 | 1.01 |
| 1.0 | 7e-07 | 0.031 | 0.831 | 1.02 (0.007) | 0.105 | 0.105 | 0.104 | 1.01 |
| 1.5 | 6e-06 | 0.037 | 0.781 | 1.03 (0.007) | 0.115 | 0.115 | 0.113 | 1.01 |
| 2.0 | 4e-05 | 0.050 | 0.631 | 1.04 (0.009) | 0.129 | 0.129 | 0.126 | 1.02 |
| 2.5 | 0.0002 | 0.098 | 0.258 | 1.07 (0.027) | 0.149 | 0.149 | 0.145 | 1.04 |
| 3.0 | 0.0008 | 0.155 | 0.092 | 1.11 (0.027) | 0.218 | 0.219 | 0.195 | 1.08 |
| 3.5 | 0.003 | 0.244 | 0.062 | 1.17 (0.048) | 0.352 | 0.351 | 0.270 | 1.17 |
| 4.0 | 0.008 | 0.486 | 0.015 | 1.16 (0.020) | 0.462 | 0.463 | 0.328 | 1.16 |
| 4.5 | 0.020 | 0.547 | 0.009 | 1.08 (0.044) | 0.718 | 0.720 | 0.435 | 1.22 |
| 5.0 | 0.040 | 0.577 | 0.008 | 0.94 (0.123) | 0.810 | 0.796 | 1.056 | 1.47 |
| **5.5** | **0.070** | **0.581** | **0.007** | **0.75 (0.247)** | 0.924 | 0.924 | 0.814 | **1.93** |
| 6.0 | 0.109 | 0.613 | 0.007 | 0.49 (0.228) | 0.982 | 0.984 | 0.908 | 2.77 |

- The weights explode. At shift 0 the top 1% of the rows hold 2.5% of the weight and
  ESS/n = 0.88. Between shift 2.5 and 4 the share goes from 10% to 49% and ESS/n drops from
  0.26 to 0.015, so from shift 4 on fewer than 2% of the rows decide the MAPE fit.
- The test MAPE explodes for every model, not only for the MAPE model. The median goes
  from 0.09 at shift 0 to 0.98 for OLS at shift 6, the same as predicting 0 everywhere
  (MAPE = 1). Single seeds go much higher: at shift 3.5 one test set gives 772 for OLS and
  237 for the MAPE model. But the OLS and LAD lines do not move at all (slope 0.99-1.02 at
  every shift), so here the metric breaks, not the model.
- The MAPE model degrades from about shift 2.5-3. P(Y <= 0) is then only 0.02-0.08%, but
  ESS/n is already below 0.26. Between shift 2.5 and 4.5 its slope is 7-17% too steep and its
  RMSE is 4-22% worse than OLS.
- Where the MAPE model becomes unusable. Our rule: unusable means a mean test RMSE more
  than 1.5 times that of OLS. That happens from shift 5.5, where 7% of the targets are
  <= 0, the top 1% of the rows hold 58% of the weight and ESS/n = 0.007. There the slope is
  0.75 +/- 0.25, so it changes a lot from seed to seed, and the RMSE is 1.9 times that of OLS
  (2.8 at shift 6). The limit 1.5 is our choice, and shift 5.0 is just under it (1.47): with
  any limit between 1.22 and 1.47 the answer would be shift 5.0. At shift 5.0 the slope already varies by
  +/- 0.12 and the median test MAPE of the MAPE model (1.06) is worse than predicting 0. So
  the answer is shift 5-5.5: the MAPE model stops being usable when the mean line reaches 0
  inside the data range (at shift 5 it touches 0 at x = 0), that is, when a few percent of
  the targets are zero or negative.
- Its own metric does not show this. The MAPE model has the lowest median test MAPE at
  every shift except 5.0. Only its RMSE and its coefficients show that it broke.
- All weight numbers are for n = 5000. With more rows the smallest |y| gets smaller, so the
  weights get even more concentrated.
