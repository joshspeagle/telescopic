<p align="center">
  <a href="https://joshspeagle.com/telescopic/">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/joshspeagle/telescopic/main/docs/_themes/telescopic/static/brand/lockup-dark.svg">
      <img src="https://raw.githubusercontent.com/joshspeagle/telescopic/main/docs/_themes/telescopic/static/brand/lockup-light.svg" alt="telescopic" width="420">
    </picture>
  </a>
</p>

<p align="center"><em>Unbiased Markov chain Monte Carlo with coupled chains and telescoping sums.</em></p>

<p align="center">
  <a href="https://pypi.org/project/telescopic/"><img src="https://img.shields.io/pypi/v/telescopic" alt="PyPI version"></a>
  <a href="https://pypi.org/project/telescopic/"><img src="https://img.shields.io/pypi/pyversions/telescopic" alt="Python versions"></a>
  <a href="https://github.com/joshspeagle/telescopic/actions/workflows/ci.yml"><img src="https://github.com/joshspeagle/telescopic/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI"></a>
  <a href="https://joshspeagle.com/telescopic/coverage/"><img src="https://img.shields.io/endpoint?url=https%3A%2F%2Fjoshspeagle.com%2Ftelescopic%2Fcoverage.json" alt="Coverage"></a>
  <a href="https://joshspeagle.com/telescopic/"><img src="https://img.shields.io/badge/docs-joshspeagle.com%2Ftelescopic-blue" alt="Documentation"></a>
  <a href="https://github.com/joshspeagle/telescopic/blob/main/LICENSE"><img src="https://img.shields.io/pypi/l/telescopic" alt="License: MIT"></a>
</p>

<p align="center">
  <a href="https://joshspeagle.com/telescopic/">Documentation</a> ·
  <a href="https://joshspeagle.com/telescopic/start/quickstart.html">Quickstart</a> ·
  <a href="https://joshspeagle.com/telescopic/tutorials/how-it-works.html">Tutorials</a> ·
  <a href="https://joshspeagle.com/telescopic/api.html">API</a> ·
  <a href="https://joshspeagle.com/telescopic/citing.html">Citing</a>
</p>

telescopic estimates expectations under a target distribution, such as a posterior mean or
a probability. It draws the moves of two Markov chains jointly so they can meet at exactly
the same state. Differences before meeting correct for initialization bias under the
conditions below. Independent pairs can run in parallel, and their variation gives a Monte
Carlo standard error. [Coupled MCMC](https://joshspeagle.com/telescopic/concepts/two-chains.html)
explains the construction.

telescopic is written in Python on NumPy and SciPy. It is alpha software: the public
interface can still change between releases, and [`CHANGELOG.md`](CHANGELOG.md) lists the
changes.

## Installation

Install telescopic from PyPI:

```bash
pip install telescopic            # or pip install "telescopic[all]" for every extra
```

It needs Python 3.11 or newer, NumPy 1.26 or newer, SciPy 1.12 or newer and
threadpoolctl 3.1 or newer. The extras are `plot` (matplotlib), `progress` (tqdm),
`parallel` (cloudpickle, which sends functions defined in notebooks to worker
processes), `pandas` (summaries as data frames), `arviz` (chains exported to
ArviZ 1.0 or newer, which needs Python 3.12 and NumPy 2) and `all`.

## Example

The script below fits a straight line to data with Gaussian errors:

```python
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

# Start the chains from a Gaussian ten times wider than the best fit's errors.
fit = optimize.minimize(lambda theta: -log_prob(theta, x, y, yerr), [0.0, 0.0])
init = telescopic.initial.Normal(mean=fit.x, cov=100 * fit.hess_inv)
result = telescopic.sample(log_prob, init, args=(x, y, yerr), names=["slope", "intercept"],
                           rng=42)
print(result.summary())                      # unbiased means, standard errors, quantiles
result.estimate(lambda t: t[:, 0] * t[:, 1])  # any function, after the run
result.plot_tv_bound()                       # with the plot extra: distance from stationarity
```

`sample` chooses a kernel from the shape of the target (here, with no gradient given, a
random walk, which it tunes on pilot chains), chooses the burn-in, the lag and the
length of each run from the meeting times of pilot pairs, runs 100 replicates, and warns
when the run shows signs that its error bars are unreliable. The chains should start
wider than the posterior, but not by orders of magnitude
([Initial distributions](https://joshspeagle.com/telescopic/guide/initial-distribution.html#choosing-one)).
The [Quickstart](https://joshspeagle.com/telescopic/start/quickstart.html) explains this example, and the
[tutorials](https://joshspeagle.com/telescopic/tutorials/how-it-works.html) work through others.

## What it guarantees

Each replicate's estimate is unbiased for any burn-in, lag and run length, and every
initial distribution from which the chain converges, provided the coupling keeps each
chain's law, the chains stay together once they meet, and the meeting time has enough
moments. With finite variance, the error bars are valid as the number of replicates
grows. Coupling does not make the chains mix faster, and a run whose initial
distribution or tuned kernel misses a mode can be confidently wrong. The
[theory page](https://joshspeagle.com/telescopic/theory.html) states the conditions and the limits.

## Citing

If you use telescopic, please cite the software ([`CITATION.cff`](CITATION.cff)) and the
methods it implements, which [Citing](https://joshspeagle.com/telescopic/citing.html) lists.

## License

MIT.
