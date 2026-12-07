# Track 2 — Theory and linear models

The choice of loss determines the population quantity a point prediction targets. Squared error targets the mean, absolute error targets a median, and MAPE targets a median after reweighting observations by the inverse magnitude of the actual target.

## Step 13 — Squared error

For a scalar prediction $a$ and $\mathbb E[Y^2]<\infty$, write $m=\mathbb E[Y]$. Expanding the square and using $\mathbb E[Y-m]=0$ gives

$$
\mathbb E[(Y-a)^2]=\operatorname{Var}(Y)+(a-m)^2.
$$

The unique minimizer is $a=m$. For regression, minimize this risk under the conditional distribution of $Y$ at each $X=x$. The optimal prediction is $\mathbb E[Y\mid X=x]$. Linear least squares estimates this function when it is affine in the features. In general, its population solution is the best affine approximation to the conditional mean in squared error.

## Step 14 — Absolute error

Suppose $\mathbb E|Y|<\infty$. Let $F(a)=P(Y\le a)$ and $F(a^-)=P(Y<a)$. For a single observation, the derivative of $|Y-a|$ with respect to $a$ is $+1$ for $Y<a$, $-1$ for $Y>a$, and the subgradient at $Y=a$ is $[-1,1]$. The one-sided derivatives of the expected loss can be taken inside the expectation because the difference quotients are bounded by 1. They give

$$
\partial_a\mathbb E|Y-a|=[2F(a^-)-1,\;2F(a)-1].
$$

A convex function is minimized where its subgradient contains zero. Here that means $F(a^-)\le 1/2\le F(a)$, the definition of a median. The minimizers can form an interval. If $Y$ is equally likely to be 1 or 3, each $a\in[1,3]$ minimizes the risk. Conditionally on $X=x$, the same proof gives a conditional median. Least absolute deviations (LAD) estimates a conditional median when one lies in the affine model class. Squared and absolute loss allow zero and negative targets.

## Steps 15 and 16 — OLS and LAD solvers

- **Squared error.** Center the features and target using their weighted means. For centered data $X_c,y_c$ and diagonal weight matrix $W$, the normal equations are $(X_c^\top W X_c)\hat\beta=X_c^\top W y_c$. The default solver uses least squares on $W^{1/2}X_c,W^{1/2}y_c$ directly. The normal-equation path falls back to least squares for singular or poorly conditioned systems. Both recover the intercept as $\bar y_w-\bar x_w^\top\hat\beta$.
- **Absolute error.** With intercept-augmented design $D=[\mathbf 1,X]$, write the residual as $y-D\beta=u-v$, where $u,v\ge 0$. The linear program minimizes $\sum_i w_i(u_i+v_i)$ subject to this equality, with $\beta$ unrestricted. For a fixed $\beta$, the positive and negative residual parts achieve $u_i+v_i=|y_i-(D\beta)_i|$. Use unit weights for ordinary LAD.

## Step 17 — Mean absolute percentage error

Use the fractional form of MAPE, $R(a)=\mathbb E[|Y-a|/|Y|]$. Multiplying by 100 leaves the minimizers unchanged. Assume $P(Y=0)=0$ and $C=\mathbb E[1/|Y|]<\infty$. The second assumption makes the risk finite for every finite $a$ since $R(a)\le 1+|a|C$. Define a probability distribution $Q$ by

$$
Q(Y\in B)=\frac{\mathbb E[\mathbf 1_{\{Y\in B\}}/|Y|]}{C}.
$$

Now $R(a)=C\,\mathbb E_Q|Y-a|$, and $\mathbb E_Q|Y|=1/C$. The absolute-loss proof applies under $Q$. Every weighted median, characterized by $Q(Y<a)\le 1/2\le Q(Y\le a)$, minimizes MAPE. The regression target is the same weighted median within each conditional distribution for which the assumptions hold. If this conditional optimum is curved, a linear MAPE fit minimizes the original loss over lines and can miss the pointwise target.

Exact zeros make the usual MAPE ratio undefined. A negative target still gives a positive weight through $|Y|$. A loss written with a signed denominator outside the absolute value, $|Y-a|/Y$, instead gives negative weights on negative targets and loses the weighted-median argument. For example, with $Y=-1$ almost surely, this signed objective is unbounded below. With mixed signs, MAPE still measures error relative to the magnitude of each actual value. A prediction on the opposite side of zero incurs more than 100% error for that observation.

Small $|Y|$ values carry large weights. Even if no exact zero occurs, a continuous distribution with positive density near zero, such as a nondegenerate Gaussian, has $C=\infty$. In that case $R(0)=1$, and every $a\ne 0$ has infinite risk. On $0<|Y|<|a|/2$, the integrand is at least $|a|/(2|Y|)$, and the expectation of $1/|Y|$ diverges on this set. The normalized weighted distribution then fails to exist. A finite Gaussian sample usually permits a numerical MAPE fit, even though its Step 7 weighted reference has no corresponding nonzero population optimum.

### Lognormal check

Let $Z=\log Y\sim N(\mu,\sigma^2)$ with $\sigma>0$. Weighting by $1/Y=e^{-Z}$ tilts the density of $Z$ by $e^{-z}$, and $C=e^{-\mu+\sigma^2/2}$ is finite. Completing the square gives

$$
-z-\frac{(z-\mu)^2}{2\sigma^2}
=-\frac{(z-(\mu-\sigma^2))^2}{2\sigma^2}-\mu+\frac{\sigma^2}{2}.
$$

Thus $Z$ under $Q$ is $N(\mu-\sigma^2,\sigma^2)$. Its median is $\mu-\sigma^2$. Exponentiation preserves quantiles, so the MAPE-optimal prediction is $e^{\mu-\sigma^2}$. The mean and ordinary median are $e^{\mu+\sigma^2/2}$ and $e^\mu$, respectively. For $\sigma>0$, the order is MAPE optimum, median, mean. At $\sigma=0$, all three equal $e^\mu$.

## Step 18 — MAPE solver

Use the LAD solver with $w_i=1/|y_i|$. The public entry point is `fit_linear(X, y, loss, sample_weight=None)` in `models/fit.py`, and predictions use `coef[0] + X @ coef[1:]`. The MAPE branch computes its own weights and rejects exact zero targets.

## Step 19 — Theory versus fitted coefficients

The [coefficient comparison](report/track2_coefficients.md) uses the Step 7 baselines at 200, 1,000 and 5,000 rows and averages the fitted coefficients across five seeds. Run the comparison and the solver reference checks from the repository root.

```powershell
python -m experiments.check_loss_targets
python -m pytest tests -q
```

## Interpreting the metrics

| Metric | What it rewards on a common test set |
| --- | --- |
| RMSE | Low squared error. Large residuals have disproportionate influence. Taking the square root preserves the MSE ranking. |
| MAE | Low absolute error in target units. Each unit of residual magnitude contributes equally. |
| $R^2$ | Low squared error relative to the squared error of predicting the test-mean baseline. For a nonconstant common test target, $R^2=1-\mathrm{MSE}/\operatorname{Var}(Y_{\mathrm{test}})$ with variance computed using divisor $n$. Higher $R^2$ and lower RMSE always give the same ranking on that test set. |
| MAPE | Low absolute error relative to the magnitude of each actual target. The same absolute residual matters more when the actual value is small. |

At a fixed feature value, an extreme response can move the mean substantially. The median depends on the cumulative probability on either side, so a small fraction of extreme responses can have less effect on the median. MAPE gives large-magnitude responses relatively little weight and can be dominated by even a few responses approaching zero. Heteroscedasticity changes how spread and skew vary with the features. A changing noise scale leaves the conditional mean intact when noise is centered, while it can move the median if the noise median is nonzero and can change the shape of the MAPE target. Different losses can therefore prefer different lines. Sampling variability and the restriction to affine predictors also affect test-set rankings.
