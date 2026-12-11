---
file_format: mystnb
kernelspec:
  name: python3
---

# Check unbiasedness across runs

This page continues [Inspect a coupled run](how-it-works.md), with its target $\mathcal N(0, 1)$,
its chains started from $\mathcal N(5, 1)$, its random-walk kernel and its settings
$k = 5$ and $m = 20$.

```{code-cell} python
:tags: [remove-cell]

import matplotlib.pyplot as plt
import numpy as np

import telescopic
from telescopic import engine


def log_prob(x):
    return -0.5 * x[:, 0] ** 2


target = telescopic.Target(log_prob, vectorize=True)
kernel = telescopic.kernels.RandomWalk(cov=[[1.0]])
init = telescopic.initial.Normal(mean=[5.0], cov=[1.0])
k, m = 5, 20
```

From a start five standard deviations away, a {term}`burn-in` of 5 steps is too short, and the
MCMC average is biased. The bias correction removes this bias on average. 4000 {term}`replicates <replicate>`
for each of two {term}`lags <lag>`, 1 and $k$, estimate the mean of the target, 0, by the
MCMC average of $X_k, \dots, X_m$ alone and by the full estimator, which adds the bias
correction:

```{code-cell} python
estimates = {}
for lag, seed in ((1, 2), (k, 3)):
    runs = engine.run(
        target, kernel, init, range(4000), k=k, m=m, lag=lag, rng=seed, keep_paths=True
    )
    mcmc = np.array([runs.paths[i][0][k : m + 1, 0].mean() for i in runs.index])
    full = telescopic.Result(runs).estimate(lambda x: x[:, 0]).replicates
    estimates[lag, "MCMC average"], estimates[lag, "Corrected"] = mcmc, full
errors = {key: v.std(ddof=1) / np.sqrt(len(v)) for key, v in estimates.items()}
```

The mean of each set of replicates, with two standard errors, and the replicates' own
spread for $L = k$:

```{code-cell} python
---
mystnb:
  image:
    alt: >-
      Top: the uncorrected averages lie to the right of zero and the corrected
      estimates' intervals cross zero. Bottom: a filled histogram for the narrow
      MCMC average and a wider outlined histogram for the corrected estimate.
  figure:
    caption: >-
      The top panel shows the means of 4,000 replicates and their two-standard-error
      bars for each estimator and lag. The vertical line marks the target mean of 0.
      The bottom panel shows individual estimates for $L = k$, between $-8$ and 6.
      Corrected estimates have a wider spread and a long left tail.
---
fig, (means, replicates) = plt.subplots(2, 1, figsize=(5.4, 4.4), layout="constrained")
for row, ((lag, name), values) in enumerate(estimates.items()):
    marker, color = ("o", "C0") if name == "MCMC average" else ("s", "C1")
    means.errorbar(
        values.mean(), row, xerr=2 * errors[lag, name], fmt=marker, color=color, capsize=3
    )
means.axvline(0, color="gray", linewidth=0.8)
means.set_yticks(range(4), [f"{name}, $L = {lag}$" for lag, name in estimates])
means.invert_yaxis()
means.set(xlabel="mean across replicates")

bins = np.linspace(-8, 6, 71)
counts, _ = np.histogram(estimates[k, "MCMC average"], bins=bins)
replicates.stairs(counts, bins, fill=True, color="C0", alpha=0.4, label="MCMC average")
counts, _ = np.histogram(estimates[k, "Corrected"], bins=bins)
replicates.stairs(counts, bins, color="C1", linewidth=1.7, label="Corrected")
replicates.axvline(0, color="gray", linewidth=0.8)
replicates.legend(loc="upper left")
replicates.set(xlabel=f"one replicate's estimate, $L = {k}$", ylabel="count");
```

```{code-cell} python
:tags: [remove-cell]

# The claims of the next paragraph.
z = {key: v.mean() / errors[key] for key, v in estimates.items()}
assert all(abs(z[lag, "MCMC average"]) > 10 for lag in (1, k))
assert all(abs(z[lag, "Corrected"]) < 2 for lag in (1, k))
assert errors[k, "Corrected"] < errors[1, "Corrected"]
assert estimates[k, "Corrected"].std() > estimates[k, "MCMC average"].std()
# The histograms' range holds nearly every replicate.
assert all(
    np.mean((-8 < estimates[k, name]) & (estimates[k, name] < 6)) > 0.99
    for name in ("MCMC average", "Corrected")
)
```

The MCMC average is many error bars from 0 with either lag, since the lag does not change
the law of $X$. The full estimator is within two error bars of 0 with both lags, and its
error bar is smaller with $L = k$. Its replicates spread more widely than those of the
MCMC average: the correction trades a bias for variance, which the replicates average
away.

[Choosing k, m and the lag](choosing-settings.md) uses pilot meeting times to
choose settings and compares their cost and variance.
