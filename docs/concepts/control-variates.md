# Control variates that keep the estimate unbiased

A {term}`control variate` is a quantity whose expectation is known exactly, here 0, and
that is correlated with the quantity being estimated. Subtracting a multiple of it
leaves the expectation unchanged and removes the part of the variance that the two
share. This page explains which control variates telescopic uses, why fitting their
weights on the same replicates would bias the estimate, and how cross-fitting avoids
that. The formulas are in [Theory](../theory.md#control-variates).

## Stein terms: functions whose expectation is 0

In one dimension, for a density $\pi$ on an interval $(a, b)$,

$$\mathbb E_\pi\bigl[(\log\pi)'(x)\bigr] = \int_a^b \pi'(x)\,dx = \pi(b) - \pi(a),$$

where the second step needs a density without a jump. It is 0 exactly when the density goes
to the same value at both ends, as one that goes to 0 at both does. Integrating by
parts in the same way gives, for a density that has no jump and goes to 0 at the edge of its
support, two such functions for each coordinate $j$:

$$\mathbb E_\pi\bigl[\partial_j \log\pi(x)\bigr] = 0, \qquad
\mathbb E_\pi\bigl[x_j\,\partial_j \log\pi(x) + 1\bigr] = 0.$$

These are the {term}`Stein terms <Stein term>` of coordinate $j$ (Assaraf & Caffarel
1999; Mira, Solgi & Imparato 2013). They need only the gradient of $\log\pi$, which is
known without the normalizing constant. Each replicate's signed measure $\hat\pi_r$
estimates each of them without bias, like any other expectation, so the vector $z_r$ of
these $2d$ estimates has expectation 0.

The estimate $a_r = \hat\pi_r(h)$ and the Stein terms $z_r$ come from the same atoms, so
their errors move together. On a Gaussian $\mathcal N(\mu, \Sigma)$,
$\nabla\log\pi(x) = -\Sigma^{-1}(x - \mu)$: a replicate whose atoms sit too far to one
side estimates the mean too far that way, and the gradient too far the other way, by a
matching amount. Since $x = \mu - \Sigma\nabla\log\pi(x)$, the adjusted estimate of the
mean has no Monte Carlo error at all. For smooth functions close to linear or quadratic,
most of the error goes.

## Why the weights are cross-fitted

The adjusted estimate is $a_r - z_r b$ for weights $b$. With $b$ fixed before the run,
its expectation is that of $a_r$, since $\mathbb E[z_r] = 0$. The weights that remove
the most variance are the regression coefficients of $a$ on $z$, which are not known in
advance. Fitted on the same replicates that they adjust, they depend on each $z_r$, so
$\mathbb E[z_r \hat b]$ is no longer 0, and the estimate is biased at any fixed number
of replicates: the kind of finite-sample bias that telescopic exists to avoid
([How initialization can bias MCMC](burn-in-bias.md)).

Cross-fitting keeps the estimate unbiased. The replicates are split into 4 folds, and
the replicates of each fold are adjusted with weights fitted on the other three. The
replicates are independent, so the Stein terms of a fold are independent of the weights
applied to them, and the adjustment keeps the expectation of every replicate. For each quantity being estimated, the fit compares the regression on the Stein
terms with a mean-only prediction. The comparison uses leave-one-out error within
the three training folds. If the regression fails to improve on the mean-only
prediction, the fourth fold receives zero adjustment for that quantity.

## The error bar

Each replicate helps fit the weights that adjust the other folds, so the adjusted
replicates are no longer independent, and their sample standard error would understate
the error. The {term}`jackknife` includes the error of the weights: it leaves out each
replicate in turn, refits the weights, recomputes the estimate, and measures how much
the estimates spread. It tends to overstate the error, most when there are few
replicates for the $2d + 1$ coefficients of each fit, so the interval is then wider than
it needs to be. Like the plain interval, it is valid as $R$ grows when the adjusted
values have a finite variance. Where they are heavy-tailed, it can cover less than its
level at a practical $R$, and less than the plain interval
([Error bars from replicates](error-bars.md)).

## When they help, and when they cannot be used

Control variates help most for smooth functions of the state, such as moments, on
targets close to Gaussian, where $h$ is close to the span of the Stein terms, and with
many more replicates than coefficients. They help little for a function that is far
from that span, such as a probability of a small region. Where the error comes from a
few replicates with heavy tails, which the `variance` note and the `tail` warning report, no
linear adjustment removes it, and the plain estimate is the safer choice.

The Stein terms have expectation 0 only when the density goes to 0 at the edge of its
support. A density that does not, such as a uniform prior, or a gamma density with
shape at most 1, breaks that identity. Declaring the bounds with `lower` and `upper`
([Declared bounds](../guide/log-density.md#declared-bounds)) runs the kernel on an
unbounded variable $u$, whose density includes the Jacobian of the map to $x$ and goes
to 0 at the ends: a uniform density on $(0, 1)$ becomes $e^u / (1 + e^u)^2$ for
$u = \log(x / (1 - x))$. The Stein terms are then taken in $u$.

The identity also needs a density without a jump, and the right gradient. At a jump the
gradient misses the jump's share, and the Stein terms do not average to 0. A kink, as at the
center of a Laplace density, is allowed. An error in the gradient acts as a jump does. The
kernels correct for it, so the chains and the plain estimates keep the right target, but
the control variates do not. For a standard normal density whose gradient is that of
$\mathcal N(0.01, 1)$, they move every replicate's mean to 0.01, with an error bar of 0.

So a run with enough replicates for control variates first checks the gradient. It draws 16
lines, each between two draws of the initial distribution that the replicates start from,
and compares the change of the log-density along each with the integral of the gradient
({class}`~telescopic.diagnostics.LineCheck`). Without a jump and with the right gradient the
two agree on every line. Where the two differ by more than the error of the comparison, the
estimates are plain, and where they also differ by more than 0.01 nats the run warns. The
estimates are also plain where a line meets a density of 0 or a gradient that is not finite,
and where more than half of the lines are too rough to compare. A passed check shows that no jump and no error was found
along these lines. A jump that cuts off 10% of the mass of the initial distribution shows
with probability 0.96, one that cuts off 5% with probability 0.80, and one that cuts off 2%
with probability 0.47. A jump that it missed moves the estimate, which the smaller error bar
does not show. `control_variates=False` gives the plain estimate, whose error bar does not rest on
the condition. The choice comes before the replicates and does not depend on them, which
keeps the estimate unbiased where the density is positive everywhere
([When the Stein terms have mean 0](../theory.md#when-the-stein-terms-have-mean-0)).

[Control variates](../guide/estimates.md#control-variates) in the estimates guide shows
when the estimates of a result take them, which is by default where this check passed and
the replicates are enough, their warnings and the cases where the estimates are
plain.
