---
file_format: mystnb
kernelspec:
  name: python3
---

# Quickstart

[Install telescopic](install.md) before running the example.

## A first run

This example fits a straight line to data with Gaussian errors. It estimates the
posterior mean and Monte Carlo standard error for the slope and intercept. Supply a
log-density up to an additive constant and an initial distribution for the chains.

```{code-cell} python
import numpy as np
from scipy import optimize

import telescopic

rng = np.random.default_rng(0)
x = np.sort(10 * rng.random(50))
yerr = 0.1 + 0.5 * rng.random(50)
y = -0.9 * x + 4.3 + yerr * rng.normal(size=50)


def log_prob(theta, x, y, yerr):
    slope, intercept = theta
    return -0.5 * np.sum(((y - slope * x - intercept) / yerr) ** 2)
```

```{code-cell} python
:tags: [remove-cell]

import warnings

# The pages that reuse the line fit load these data from docs/_helpers/line_fit.py.
from line_fit import data

assert all(map(np.array_equal, (x, y, yerr), data()))
# Every kernel runs docs/notebook_startup.py, which prints a warning as its class and
# message.
assert warnings.formatwarning("m", UserWarning, "f.py", 1) == "UserWarning: m\n"
```

The initial distribution should be wider than the posterior and cover all its modes,
but not wider by orders of magnitude
([Initial distributions](../guide/initial-distribution.md#choosing-one)). A Gaussian ten times wider
than an optimizer's error bars suits a posterior with one mode:

```{code-cell} python
fit = optimize.minimize(lambda theta: -log_prob(theta, x, y, yerr), [0.0, 0.0])
init = telescopic.initial.Normal(mean=fit.x, cov=100 * fit.hess_inv)
result = telescopic.sample(
    log_prob, init, args=(x, y, yerr), names=["slope", "intercept"], rng=42
)
result.summary()
```

With no gradient, the automatic mode chose a random-walk kernel
([The automatic mode](../guide/kernels.md#the-automatic-mode)). Before the replicates,
`sample` ran two short pilots: four adaptive chains, which tuned its proposal, and 100
pairs, whose {term}`meeting times <meeting time>` chose `k`, the
lag and `m`. It then ran 100 replicates.

## Reading the summary

Each independent replicate runs a pair of coupled chains and uses their differences
before meeting to correct for initialization bias. [Coupled MCMC](../concepts/two-chains.md)
explains the pairing, and [Theory](../theory.md#guarantees-and-their-limits) gives the
conditions for unbiasedness.

The table has one row per parameter: the estimate of the posterior mean, which is
unbiased, with its standard error, and the standard deviation and the 16th, 50th and
84th percentiles, which are **{term}`consistent`**: they converge to the posterior's values as
the number of replicates grows, but are not unbiased at a fixed number. Below it are the
[configuration](../reference/result-fields.md#the-configuration), which says what the run used
and who chose it, the run's diagnostics and the warnings and notes that apply: [The summary](../reference/result-fields.md#the-summary)
defines each entry, and [Warnings and errors](../reference/warnings.md) says what each
warning means.

At the default of 100 replicates, the run checks whether one replicate
[dominates the estimated variance](../reference/warnings.md#one-replicate-dominating-the-variance-variance).
The separate check for heavy-tailed meeting times needs at least 500 replicates.
Pass `n_replicates=500` to enable it
([How many replicates](../guide/settings.md#how-many-replicates)).

## Any function, after the run

Each replicate is a signed measure, so any expectation can be estimated without running
again. For example, to estimate the posterior mean of the product of the slope and intercept:

```{code-cell} python
result.estimate(lambda t: t[:, 0] * t[:, 1])
```

The function maps points of shape `(n, d)` to values of shape `(n,)` or `(n, p)`.

## Next

- [Inspect a coupled run](../tutorials/how-it-works.md) to see exactly how one pair's
  paths contribute to its estimate.
- [Estimate posterior summaries](../guide/estimates.md) to choose an output for your model.
- [Read meeting times](../guide/meeting-times.md#distance-to-stationarity) to check
  how the chain approaches the target.
- [Configure a run for a slow log-density](../guide/settings.md#a-slow-log-density)
  to manage the cost of the tuning and meeting-time pilots.
