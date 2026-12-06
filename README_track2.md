# Track 2 — Theory and linear models

The choice of loss determines the population quantity a point prediction targets. Squared error targets the mean, absolute error targets a median, and MAPE targets a median after reweighting observations by the inverse magnitude of the actual target.

## Step 13 — Squared error

For a scalar prediction $a$ and $\mathbb E[Y^2]<\infty$, write $m=\mathbb E[Y]$. Expanding the square and using $\mathbb E[Y-m]=0$ gives

$$
\mathbb E[(Y-a)^2]=\operatorname{Var}(Y)+(a-m)^2.
$$

The unique minimizer is $a=m$. For regression, minimize this risk under the conditional distribution of $Y$ at each $X=x$. The optimal prediction is $\mathbb E[Y\mid X=x]$. Linear least squares estimates this function when it is affine in the features. In general, its population solution is the best affine approximation to the conditional mean in squared error.
