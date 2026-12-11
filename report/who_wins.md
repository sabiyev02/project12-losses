# Step 26: who wins

Best loss under each metric (OLS = squared loss, LAD = absolute loss, MAPE = MAPE loss), n = 5000 training rows, mean +/- std of the winner over 10 seeds. Lower is better for RMSE, MAE and MAPE, higher for R2. A loss wins alone only if it beats each other loss in at least 9 of the 10 seeds on the same test set (sign test, p < 0.05); otherwise the losses that are not beaten that clearly share the cell, written A = B (best mean first).

Outliers: "all test rows" is the test set of the grid, with the same share of outliers as the training set; "clean test rows" scores the same fits only on the rows that are not outliers. frac = 0 is the same data as symmetric and is left out. Real data: 5000 rows drawn from the train years 2011-2013 (Step 25), scored on the test years 2014-2015 and on the train-year rows that were not drawn.

Same numbers in different rows are not a bug. near_zero only moves y by a constant, and skewed sigma=0.6 and hetero c=0.5 use the same random draws and differ only by a straight line. OLS and LAD absorb both, so their residuals do not change.

| Data | Setting | RMSE | MAE | R2 | MAPE |
| --- | --- | --- | --- | --- | --- |
| symmetric | default | OLS = LAD: 0.759 +/- 0.009 | OLS = LAD: 0.560 +/- 0.004 | OLS = LAD: 0.935 +/- 0.002 | MAPE: 0.081 +/- 0.001 |
| skewed | sigma=0.3 | OLS: 1.210 +/- 0.014 | LAD: 0.864 +/- 0.005 | OLS: 0.608 +/- 0.010 | MAPE: 0.236 +/- 0.002 |
| skewed | sigma=0.6 | OLS: 2.945 +/- 0.058 | LAD: 1.887 +/- 0.015 | OLS: 0.255 +/- 0.011 | MAPE: 0.453 +/- 0.005 |
| skewed | sigma=1.0 | OLS: 7.904 +/- 0.420 | LAD: 3.905 +/- 0.060 | OLS: 0.082 +/- 0.009 | MAPE: 0.686 +/- 0.009 |
| hetero | c=0.0 | OLS: 0.779 +/- 0.013 | LAD = MAPE: 0.538 +/- 0.006 | OLS: 0.932 +/- 0.003 | MAPE = LAD: 0.055 +/- 0.001 |
| hetero | c=0.25 | OLS: 1.838 +/- 0.033 | LAD: 1.213 +/- 0.009 | OLS: 0.711 +/- 0.009 | MAPE: 0.109 +/- 0.001 |
| hetero | c=0.5 | OLS: 2.945 +/- 0.058 | LAD: 1.887 +/- 0.015 | OLS: 0.489 +/- 0.012 | MAPE: 0.161 +/- 0.001 |
| hetero | c=1.0 | OLS: 5.179 +/- 0.108 | LAD: 3.237 +/- 0.029 | OLS: 0.236 +/- 0.011 | MAPE: 0.277 +/- 0.001 |
| outliers, all test rows | high, 5% | OLS: 11.070 +/- 0.332 | LAD: 2.804 +/- 0.076 | OLS: 0.103 +/- 0.003 | MAPE: 0.120 +/- 0.001 |
| outliers, all test rows | high, 10% | OLS: 15.234 +/- 0.321 | LAD: 5.034 +/- 0.099 | OLS: 0.086 +/- 0.006 | MAPE: 0.159 +/- 0.001 |
| outliers, all test rows | high, 20% | OLS: 20.402 +/- 0.229 | LAD: 9.491 +/- 0.110 | OLS: 0.093 +/- 0.004 | MAPE: 0.237 +/- 0.001 |
| outliers, all test rows | low, 5% | OLS: 1.713 +/- 0.033 | LAD: 0.860 +/- 0.011 | OLS: 0.721 +/- 0.012 | MAPE: 0.913 +/- 0.019 |
| outliers, all test rows | low, 10% | OLS: 2.248 +/- 0.036 | LAD: 1.156 +/- 0.012 | OLS: 0.576 +/- 0.011 | MAPE: 0.891 +/- 0.002 |
| outliers, all test rows | low, 20% | OLS: 2.928 +/- 0.024 | LAD: 1.742 +/- 0.017 | OLS: 0.391 +/- 0.010 | MAPE: 0.838 +/- 0.002 |
| outliers, clean test rows | high, 5% | LAD = MAPE: 0.762 +/- 0.011 | LAD = MAPE: 0.562 +/- 0.006 | LAD = MAPE: 0.935 +/- 0.002 | MAPE: 0.081 +/- 0.001 |
| outliers, clean test rows | high, 10% | MAPE: 0.762 +/- 0.007 | MAPE = LAD: 0.563 +/- 0.003 | MAPE: 0.935 +/- 0.002 | MAPE: 0.081 +/- 0.001 |
| outliers, clean test rows | high, 20% | MAPE: 0.760 +/- 0.011 | MAPE: 0.561 +/- 0.006 | MAPE: 0.935 +/- 0.002 | MAPE: 0.081 +/- 0.001 |
| outliers, clean test rows | low, 5% | LAD: 0.760 +/- 0.009 | LAD: 0.561 +/- 0.004 | LAD: 0.935 +/- 0.002 | LAD: 0.081 +/- 0.001 |
| outliers, clean test rows | low, 10% | LAD: 0.766 +/- 0.007 | LAD: 0.566 +/- 0.003 | LAD: 0.934 +/- 0.002 | LAD: 0.081 +/- 0.001 |
| outliers, clean test rows | low, 20% | LAD: 0.795 +/- 0.009 | LAD: 0.589 +/- 0.005 | LAD: 0.929 +/- 0.002 | LAD: 0.083 +/- 0.001 |
| near_zero | shift=0.0 | OLS: 1.000 +/- 0.008 | OLS = LAD: 0.798 +/- 0.006 | OLS: 0.893 +/- 0.003 | MAPE: 0.090 +/- 0.001 |
| near_zero | shift=2.0 | OLS: 1.000 +/- 0.008 | OLS = LAD: 0.798 +/- 0.006 | OLS: 0.893 +/- 0.003 | MAPE: 0.127 +/- 0.006 |
| near_zero | shift=4.0 | OLS: 1.000 +/- 0.008 | OLS = LAD: 0.798 +/- 0.006 | OLS: 0.893 +/- 0.003 | MAPE: 0.329 +/- 0.045 |
| near_zero | shift=6.0 | OLS: 1.000 +/- 0.008 | OLS = LAD: 0.798 +/- 0.006 | OLS: 0.893 +/- 0.003 | MAPE = OLS = LAD: 1.058 +/- 0.542 |
| real CO, test years 2014-15 | 5000 rows from 2011-13 | LAD: 1.586 +/- 0.007 | LAD = MAPE: 0.989 +/- 0.008 | LAD: 0.475 +/- 0.004 | MAPE: 0.857 +/- 0.024 |
| real CO, held-out rows 2011-13 | 5000 rows from 2011-13 | OLS: 1.489 +/- 0.026 | LAD: 0.754 +/- 0.003 | OLS: 0.573 +/- 0.007 | MAPE: 0.579 +/- 0.017 |
