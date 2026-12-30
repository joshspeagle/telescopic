---
layout: home
file_format: mystnb
kernelspec:
  name: python3
---

# telescopic

:::{container} lede
**Estimate posterior expectations with coupled MCMC.**

A finite MCMC run can retain some influence from where the chains started.
telescopic uses pairs of chains that can meet exactly to correct for that bias.
Independent pairs let you estimate the Monte Carlo standard error of a posterior
mean or probability. [What telescopic does](start/what-it-does.md) explains the
outputs and assumptions.
:::

:::{container} routes
- [**Run your first estimate**](start/quickstart.md)

  Fit a line and read the posterior summaries and Monte Carlo standard errors.
- [**Understand coupled MCMC**](concepts/two-chains.md)

  See how two chains can meet exactly while each follows its usual transition rule.
- [**Troubleshoot a run**](guide/troubleshooting.md)

  Interpret slow meetings, warnings, and unexpected estimates.
:::

```{hero}
Time runs from left to right. The solid chain $X$ has a one-step head start, so
the dashed chain $Y$ is shifted one step to align the states being compared.
The dot marks where those states first agree and the chains continue together.
```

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
start/install
start/quickstart
start/is-it-right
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
guide/test-suite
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
