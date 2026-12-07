---
layout: home
file_format: mystnb
kernelspec:
  name: python3
---

# telescopic

:::{container} lede
**Unbiased Markov chain Monte Carlo from pairs of coupled chains.**

telescopic runs pairs of Markov chains under a coupling that makes the two chains meet,
and turns each pair into an unbiased estimate of expectations under the target. Averages
over independent pairs have error bars that are valid as the number of pairs grows, not
as the chains grow. [Theory](theory.md#guarantees-and-their-limits) states the conditions
and the limits.
:::

```{hero}
One coupled pair run by telescopic on a standard normal target with random-walk
Metropolis, drawn against time: *X*{sub}`t` in magenta and *Y*{sub}`t-1` in teal, as the
estimator pairs them with a lag of 1. The lines join at the meeting time, and one chain continues.
```

:::{container} routes
- [**I use emcee and want error bars I can trust**](start/coming-from-emcee.md)

  The same line fit with emcee and with telescopic, side by side.
- [**How can MCMC be unbiased?**](tutorials/how-it-works.md)

  One run taken apart: pairs that meet, and the correction that removes the bias.
- [**My chains do not meet**](guide/troubleshooting.md)

  Find the error or warning you see, its cause and what to change.
:::

This example estimates the mean of a correlated Gaussian, (0, 0), and the mean of the
product of its coordinates, 0.9.

```{code-cell} python
import numpy as np
import telescopic

cov = np.array([[1.0, 0.9], [0.9, 1.0]])
precision = np.linalg.inv(cov)

def log_prob(theta):
    return -0.5 * theta @ precision @ theta

init = telescopic.initial.Normal(mean=[0.0, 0.0], cov=4 * cov)
result = telescopic.sample(log_prob, init, rng=1)
print(result.estimate(lambda t: t))
print(result.estimate(lambda t: t[:, 0] * t[:, 1]))
```

```{toctree}
:hidden:
:caption: Start

start/what-it-does
start/is-it-right
start/install
start/quickstart
start/coming-from-emcee
```

```{toctree}
:hidden:
:caption: Concepts

concepts/burn-in-bias
concepts/two-chains
concepts/telescoping-correction
concepts/signed-measures
concepts/error-bars
concepts/meeting-times
concepts/shape
concepts/control-variates
```

```{toctree}
:hidden:
:caption: Tutorials

tutorials/how-it-works
tutorials/unbiased-on-average
tutorials/choosing-settings
tutorials/gradients
tutorials/gibbs
tutorials/failure-modes
```

```{toctree}
:hidden:
:caption: Gallery

gallery/radial-velocity
gallery/hierarchical-gibbs
gallery/jax-gradients
gallery/funnel
gallery/burn-in
```

```{toctree}
:hidden:
:caption: How-to guides

guide/log-density
guide/initial-distribution
guide/kernels
guide/step-size
guide/settings
guide/estimates
guide/plots
guide/save-load-merge
guide/meeting-times
guide/troubleshooting
guide/parallel
guide/faster
guide/custom-kernels
```

```{toctree}
:hidden:
:caption: Theory

theory
```

```{toctree}
:hidden:
:caption: Reference

api
reference/result-fields
reference/warnings
reference/glossary
reference/notation
reference/faq
citing
changelog
```

```{toctree}
:hidden:
:caption: Project

contributing
```
