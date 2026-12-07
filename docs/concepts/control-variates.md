# Control variates that keep the estimate unbiased

A {term}`control variate` is a quantity whose expectation is known exactly, here 0, and
that varies together with the quantity being estimated. Subtracting a multiple of it
leaves the expectation unchanged and removes the part of the variance that the two
share. This page explains which control variates telescopic uses, why fitting their
weights on the same replicates would bias the estimate, and how cross-fitting avoids
that. It uses the notation of [Theory](../theory.md#control-variates).

## Stein terms: functions whose expectation is 0

For a density $\pi$ that is continuously differentiable on its support and vanishes at
its edge, integration by parts gives, for each coordinate $j$,

$$\mathbb E_\pi\bigl[\partial_j \log\pi(x)\bigr] = 0, \qquad
\mathbb E_\pi\bigl[x_j\,\partial_j \log\pi(x) + 1\bigr] = 0.$$

These are the {term}`Stein terms <Stein term>` of the constant and the linear field in
coordinate $j$ (Assaraf & Caffarel 1999; Mira, Solgi & Imparato 2013). They need only
the gradient of $\log\pi$, which is known without the normalizing constant. Each
replicate's signed measure $\hat\pi_r$ gives an unbiased estimate of each of them, like
any other expectation, so the vector $z_r$ of these $2d$ estimates has expectation 0.

The estimate of $\pi(h)$ from replicate $r$, $a_r = \hat\pi_r(h)$, and its Stein terms
$z_r$ come from the same atoms, so they move together: a replicate whose atoms sit to
one side of the target has both. For $h(x) = x$ on a Gaussian, $x$ is an exact linear
combination of the Stein terms, so the adjusted estimate has no Monte Carlo error at
all; for smooth functions close to linear or quadratic, much of the error goes.

## Why the weights are cross-fitted

The adjusted estimate is $a_r - z_r\beta$ for weights $\beta$. With $\beta$ fixed before
the run, its expectation is that of $a_r$, since $\mathbb E[z_r] = 0$. The weights that
remove the most variance are the regression coefficients of $a$ on $z$, which are not
known in advance. Fitted on the same replicates that they adjust, they depend on each
$z_r$, so $\mathbb E[z_r\hat\beta]$ is no longer 0, and the estimate is biased at any
fixed number of replicates: exactly what the telescoping correction removes in the
first place ([Why burn-in biases MCMC](burn-in-bias.md)).

Cross-fitting keeps the estimate unbiased. The replicates are split into 4 folds, and
the replicates of each fold are adjusted with weights fitted on the other three. The
replicates are independent, so a fold's $z_r$ is independent of the weights applied to
it, and $\mathbb E[z_r\hat\beta^{(-f)}] = \mathbb E[z_r]\,\mathbb E[\hat\beta^{(-f)}] = 0$.
The adjusted estimate is therefore unbiased for $\pi(h)$ at any number of replicates, as
the plain one is, when no pair was censored.

## The error bar

Each replicate helps fit the weights that adjust the other folds, so the adjusted
replicates are no longer independent, and their sample standard error would understate
the error. The {term}`jackknife` counts the error of the weights: it recomputes the
estimate without each replicate in turn, the weights refitted, and measures how much it
moves. The jackknife overstates the variance (Efron & Stein 1981), most when $R$ is small
against the number of Stein terms, so the interval is then conservative. As for the
plain interval, it is valid as $R$ grows when the adjusted values have a finite
variance ([Error bars from replicates](error-bars.md)).

## When they help, and when they cannot be used

Control variates help most for smooth functions of the state, such as moments, on
targets close to Gaussian, where $h$ is close to the span of the Stein terms. They help
little for a function that is far from that span, such as a probability of a small
region, or where the error comes from a few replicates with heavy tails, which no
linear adjustment removes.

The Stein terms have expectation 0 only when the density vanishes at the edge of its
support. A density that does not, such as a uniform prior, or a gamma density with
shape at most 1, breaks that identity. Declaring the bounds with `lower` and `upper`
([Declared bounds](../guide/log-density.md#declared-bounds)) runs the kernel on an
unbounded scale, where the Stein terms are taken of the pulled-back density, which does
vanish at the edge.
[Control variates](../guide/estimates.md#control-variates) in the estimates guide shows
the function, its warnings and the cases where it returns the plain estimate.
