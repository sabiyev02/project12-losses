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
