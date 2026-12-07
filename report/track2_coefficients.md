# Step 19 — Fitted versus reference coefficients

For each baseline and sample size, fit the three losses to the same data for each of five seeds (0 through 4). The fitted columns average the resulting intercepts and slopes. The reference coefficients come from Track 1's `true_coefs`. The RMS line gap measures prediction differences between the individual fitted lines and the reference over 201 equally spaced feature values from 0 to 10, pooling squared differences across feature values and seeds. It is measured in target units.

| Data | n | Loss | Mean fitted b₀ | Mean fitted b₁ | Step 7 b₀ | Step 7 b₁ | RMS line gap |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| symmetric | 200 | squared | 1.9915 | 0.9962 | 2.0000 | 1.0000 | 0.0851 |
| symmetric | 200 | absolute | 1.9979 | 0.9907 | 2.0000 | 1.0000 | 0.1057 |
| symmetric | 200 | mape (proxy) | 1.9875 | 0.9770 | 1.9797 | 0.9898 | 0.1155 |
| symmetric | 1000 | squared | 1.9855 | 1.0022 | 2.0000 | 1.0000 | 0.0456 |
| symmetric | 1000 | absolute | 2.0021 | 0.9992 | 2.0000 | 1.0000 | 0.0391 |
| symmetric | 1000 | mape (proxy) | 1.9913 | 0.9882 | 1.9797 | 0.9898 | 0.0291 |
| symmetric | 5000 | squared | 2.0035 | 1.0005 | 2.0000 | 1.0000 | 0.0130 |
| symmetric | 5000 | absolute | 2.0083 | 1.0001 | 2.0000 | 1.0000 | 0.0120 |
| symmetric | 5000 | mape (proxy) | 1.9902 | 0.9886 | 1.9797 | 0.9898 | 0.0138 |
| skewed | 200 | squared | 1.1264 | 0.5983 | 1.1972 | 0.5986 | 0.3263 |
| skewed | 200 | absolute | 0.9936 | 0.4744 | 1.0000 | 0.5000 | 0.3000 |
| skewed | 200 | mape | 0.7882 | 0.3123 | 0.6977 | 0.3488 | 0.2335 |
| skewed | 1000 | squared | 1.1699 | 0.6002 | 1.1972 | 0.5986 | 0.1789 |
| skewed | 1000 | absolute | 1.0083 | 0.4974 | 1.0000 | 0.5000 | 0.1143 |
| skewed | 1000 | mape | 0.6816 | 0.3504 | 0.6977 | 0.3488 | 0.0867 |
| skewed | 5000 | squared | 1.2090 | 0.6000 | 1.1972 | 0.5986 | 0.0522 |
| skewed | 5000 | absolute | 1.0252 | 0.5003 | 1.0000 | 0.5000 | 0.0364 |
| skewed | 5000 | mape | 0.7073 | 0.3483 | 0.6977 | 0.3488 | 0.0437 |

## Findings

- For symmetric Gaussian data, squared and absolute error recover the same reference line, `2 + x`. The MAPE rows compare the empirical fits with Step 7's finite-grid proxy, approximately `1.9797 + 0.9898 x`. Under the untruncated Gaussian population, the density at zero makes the inverse moment infinite, and the exact population MAPE-optimal prediction is zero at every feature value. Agreement with the proxy at these sample sizes says how the empirical fits behave in this range.
- For the skewed baseline, the noise scale grows with the feature and the lognormal formulas give three different affine targets. At 5,000 rows the mean fitted slope is 0.6000 under squared error, 0.5003 under absolute error and 0.3483 under MAPE. These are close to the respective reference slopes of 0.5986, 0.5000 and 0.3488.
- The RMS line gap drops from 200 to 5,000 rows in all six comparisons across these five seeds. Individual coefficient estimates can still fluctuate with sample size.
