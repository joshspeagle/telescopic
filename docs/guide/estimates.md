---
file_format: mystnb
kernelspec:
  name: python3
---

# Estimate posterior summaries

{func}`telescopic.sample` and {meth}`telescopic.CoupledSampler.run` return a
{class}`telescopic.Result`. It stores each {term}`replicate`'s {term}`signed measure`, {term}`meeting time` and
cost, and the settings of the run, so every estimate is computed after the run.

The examples use a correlated Gaussian in two dimensions, whose moments are known
({func}`telescopic.examples.gaussian`), and 1000 replicates:

```{code-cell} python
import numpy as np
from scipy import stats

import telescopic
from telescopic import examples

gaussian = examples.gaussian(2)  # N(0, [[1, 0.9], [0.9, 1]]), started from N(0, 4I)
result = telescopic.sample(
    gaussian.log_prob, gaussian.initial, 1000, vectorize=True, rng=11
)
result
```

A result prints as one line of its settings: $R$, the dimension $d$, `k`, `m`, `lag`,
the number of {term}`censored pairs <censored pair>` and whether the run was interrupted.

```{code-cell} python
:tags: [remove-cell]

# The claims of the next paragraph.
assert 0 < result.diagnostics()["late_fraction"] < 0.05
```

A few of the {term}`pairs <pair>` met after `k + lag`, so a few replicates carry bias corrections.

## Expectations

{meth}`telescopic.Result.estimate` estimates $\pi(h)$ for a function `h` that maps
points of shape `(n, d)`, a read-only array, to real numbers or booleans of shape `(n,)`
or `(n, p)`; any other shape raises `ValueError`, and other values, such as `None` or
complex numbers, `TypeError`. It returns an {class}`telescopic.Estimate`: the mean of
the replicates' estimates (`value`), its `standard_error`, a confidence `interval` at
`level` (0.95 by default), an array of shape `(2,)` or `(2, p)` with the lower ends
first, and the replicates' estimates (`replicates`). The interval is the value plus or
minus the standard error times the quantile of Student's t with $R - 1$
degrees of freedom ([Theory](../theory.md#guarantees-and-their-limits)). It needs at least 2 replicates; with 1,
`estimate` raises `ValueError`. Here $E[x_0 x_1]$ is the covariance, 0.9:

```{code-cell} python
product = result.estimate(lambda x: x[:, 0] * x[:, 1])
product, product.interval
```

Values of shape `(n, p)` give `p` estimates at once, and a boolean function gives
probabilities. The exact $P(x_i > 1)$ is $1 - \Phi(1)$:

```{code-cell} python
result.estimate(lambda x: x > 1), stats.norm.sf(1)
```

An event that occurs at no atom gives 0 ± 0, and one that occurs at every atom 1 ± 0. The
interval then has no width and does not bound the probability.

{meth}`telescopic.Result.mean` is `estimate(lambda x: x)`. When the run had a gradient,
both take control variates ([Control variates](#control-variates)). The value is {term}`unbiased` for a
number of replicates fixed in advance
([How many replicates](settings.md#how-many-replicates)), and the interval is valid as
$R$ grows when the variance is finite
([Theory](../theory.md#guarantees-and-their-limits)).

## Covariances and variances

{meth}`telescopic.Result.cov` and {meth}`telescopic.Result.var` are unbiased estimates of
the covariance matrix and of the variances
([Theory](../theory.md#estimates-from-many-replicates)). A variance estimate can be
negative, and the covariance matrix need not be positive semi-definite; a start far
wider than the target can make them so
([Initial distributions](initial-distribution.md#choosing-one)):

```{code-cell} python
result.cov(), gaussian.cov
```

{meth}`telescopic.Result.std` returns $\sqrt{\max(0, \widehat{\mathrm{Var}})}$ for each
coordinate, which is {term}`consistent` but not unbiased:

```{code-cell} python
result.std()
```

## Quantiles and credible intervals

{meth}`telescopic.Result.quantile` returns quantiles of each coordinate under the pooled
signed measures of the replicates, shape `(d,)` for one level and `(len(q), d)` for
several. {meth}`telescopic.Result.credible_interval` returns the central credible
interval that holds a given `mass` of each marginal (0.68 by default): the quantiles at
$(1 - \mathrm{mass})/2$ and $(1 + \mathrm{mass})/2$, shape `(2, d)`. It describes the
spread of the target, where the `interval` of an estimate is a confidence interval for
an expectation. Quantiles and credible intervals are consistent as $R$ grows, not
unbiased, and come without standard errors; the method is on the
[theory page](../theory.md#estimates-from-many-replicates).

```{code-cell} python
result.quantile([0.05, 0.5, 0.95]), stats.norm.ppf([0.05, 0.5, 0.95])
```

```{code-cell} python
result.credible_interval(0.9)
```

Both take a function `h`, as `estimate` does, for the quantiles of a quantity derived
from the coordinates: those of its values at the {term}`atoms <atom>`, with each atom's weight divided
by $R$ (the quantiles of {func}`telescopic.estimators.weighted_quantile`). They have
shape `()` or `(p,)` for one level and `(len(q),)` or `(len(q), p)` for several, and the
credible interval has shape `(2,)` or `(2, p)`. The sum $x_0 + x_1$ is Gaussian, with a
variance equal to the sum of the entries of the covariance matrix:

```{code-cell} python
levels = [0.05, 0.5, 0.95]
(
    result.quantile(levels, lambda x: x[:, 0] + x[:, 1]),
    stats.norm.ppf(levels, scale=np.sqrt(gaussian.cov.sum())),
)
```

## Histograms

{meth}`telescopic.Result.histogram` returns the mass of each bin, its standard error and
the edges of the bins. The mass of a bin is the average over replicates of their signed
mass in it. The bins are half-open, $[a, b)$, except the last, which is closed, as in
`numpy.histogram`, so an atom on the upper edge of `range` is counted. It is unbiased
for a `range` fixed before the run, and it can be negative where few atoms fall and the
negative weights of the bias corrections outweigh the others. By default the bins span
the atoms, so the masses sum to 1, and since the atoms set the edges, every bin is
biased, the two outer ones by a term of order $1/R$:

```{code-cell} python
masses, errors, edges = result.histogram(0, bins=10)
masses, errors, bool(np.isclose(masses.sum(), 1))
```

A sequence of coordinates gives a joint histogram of shape `(bins,) * len(dims)`, whose
entry `[i, j]` is bin `i` of the first coordinate and bin `j` of the second. `range` sets
the outer edges, a pair per coordinate; atoms outside them fall in no bin:

```{code-cell} python
joint, joint_errors, (edges_0, edges_1) = result.histogram(
    [0, 1], bins=8, range=[(-3, 3), (-3, 3)]
)
joint.shape, joint.sum()
```

The masses are not densities: divide them by the widths of the bins, as
`plot_marginals` does.

## Control variates

When the gradient of the log-density is at hand, {meth}`~telescopic.Result.estimate`,
{meth}`~telescopic.Result.mean` and {meth}`~telescopic.Result.summary` first subtract
from each replicate's estimate a fitted multiple of its
{term}`Stein terms <Stein term>`, functions of the state whose expectation is 0. Each
quarter of the replicates is adjusted with weights fitted on the other three, which
keeps the estimate unbiased, and the interval uses the {term}`jackknife` standard error,
which includes the error of fitting the weights
([Control variates that keep the estimate unbiased](../concepts/control-variates.md)).
`control_variates=False` gives the plain estimate. The run above passed no gradient, so
its estimates are plain. A run that passes `grad` and holds at least $\max(10d, 40)$ replicates
checks it along 16 lines beforehand, and takes the control variates where it finds no jump of
the density and no error of the gradient:

```{code-cell} python
with_grad = telescopic.sample(
    gaussian.log_prob, gaussian.initial, 1000, grad=gaussian.grad, vectorize=True, rng=11
)
square = lambda x: x**2
plain = with_grad.estimate(square, control_variates=False)
adjusted = with_grad.estimate(square)
plain.standard_error, adjusted.standard_error
```

```{code-cell} python
:tags: [remove-cell]

# The claims of the next paragraph.
assert np.all(adjusted.standard_error < 0.7 * plain.standard_error)
assert np.all(with_grad.mean().standard_error < 1e-12)
```

On this Gaussian the standard errors of $\mathbb E[x_i^2]$ fall by more than 30%, and
the mean, a linear combination of the Stein terms, is exact up to rounding. The estimate
comes from the same replicates, and its `replicates` hold the adjusted values.

The smaller error bar rests on the condition that the density has no jump and the gradient
is right. The check of the run supports the condition and does not prove it. A jump that
cuts off a share $p$ of the mass of the initial distribution shows on at least one of the 16
lines with probability $1 - (1 - 2p(1 - p))^{16}$, which is 0.96 for 10% of the mass, 0.80 for
5% and 0.47 for 2%. A jump that no line crossed biases the estimate by an amount that the
smaller error bar does not show: 0.02 standard deviations of a normal target for the mean, where
its density is 1.5 times too high over the outer 2%. The configuration, which the summary prints, says
by how much the standard errors of the means shrank, so by how much they rest on the
condition. It also says where the control variates increased one of them, as they can with
heavy tails:

```{code-cell} python
print(with_grad.configuration["estimates"])
```

`control_variates=False` gives the plain estimate, whose interval does not rest on the condition.
Compare the two where the density may have an edge, such as a cut or a table lookup.

The Stein terms need the gradient at every atom. A kernel that evaluates gradients, such
as MALA or HMC, keeps the sums of its Stein terms for each replicate as it runs, $2d$
numbers per replicate, so the control variates cost no evaluation. Another kernel, such
as the random walk above, evaluates one log-density and one gradient for each run of
repeated atoms of the target given to {func}`~telescopic.sample` the first time an
estimate needs them; consecutive repeats of an atom, from rejected moves, share one.
Each fit has $2d + 1$ coefficients, so the gain needs many more replicates than that.

The estimates are plain in the cases below. The entry `estimates` of
[`result.configuration`](../reference/result-fields.md#the-configuration) gives the one that
applies in a sentence, and the summary prints it.

- The run passed no gradient, or `check_grad=False`, or the result was loaded from a file
  written before the check or from one whose kernel did not keep its Stein terms.
- The check of the gradient along lines found that the density jumps or that the gradient is
  wrong, met a density of 0 or a gradient that is not finite between two draws, or found
  more than half of its lines too rough to compare
  ([Checking the gradient](log-density.md#checking-the-gradient)). The run warns where the
  two sides differ by more than 0.01 nats on a line. A smaller difference, as from a solver of
  differential equations or a gradient that is approximate by design, turns the control
  variates off without a warning, since their error bar would not show its bias.
- The signed measure has fewer than $\max(10d, 40)$ replicates. Below that, fitting the $2d + 1$
  coefficients of each quarter costs more accuracy than it gains, and the test that the
  Stein terms average to 0 has little power.
- The run evaluated a log-density of $-\infty$, or
  [a finite penalty in its place](log-density.md#special-values), so that the density may
  not vanish at the edge of its support, which the Stein terms need; declaring the
  bounds ([Declared bounds](log-density.md#declared-bounds)) usually avoids this.
- The run took a gradient as 0 because it was not finite.
- One part of a merged or resumed run had no gradient, did not check it, or failed its check.
- A {class}`~telescopic.warps.Pullback` is nested inside another kernel, such as a
  mixture.

For an eligible run whose kernel does not compute gradients, the estimate can
evaluate gradients at its retained points. A quarter of the replicates is also left
unadjusted, without a warning, where one of the others, on which its weights are
fitted, holds more than half the sample variance of a Stein term: a mark of heavy
tails, where the adjusted interval covers less than the plain one. The choice depends
only on the other quarters, so the estimate stays unbiased.

They warn with an {class}`~telescopic.warnings.InputWarning` when the Stein terms of
some quarters do not average to 0, which leaves those quarters unadjusted. That happens
where the density has a jump that the check of the gradient missed, or where `max_iter`
stopped pairs before the chains had converged, which the warning then says. For a density
with a jump, pass `control_variates=False`. For a function with heavy tails,
such as $|x|$ under a Student-$t$ law with 3 degrees of freedom, their interval can
cover less than the plain one without a warning.

They suit smooth functions of the state, such as moments, on targets close to Gaussian
in the kernel's coordinates, with many more replicates than $2d$. They help little for
the probability of a small region, and not at all where a few heavy-tailed replicates
dominate the error, which the `variance` note and the `tail` warning report
([When they help](../concepts/control-variates.md#when-they-help-and-when-they-cannot-be-used)).
With a kernel that does not evaluate gradients, the evaluations at the atoms can cost as
much as the control variates save; pass `control_variates=False` where the run was
cheap per atom and the plain error is small enough.

{func}`telescopic.control_variates.control_variate_estimate` computes the same estimate
from as few as $2d + 3$ training replicates in each quarter, without the two conditions
on the replicates above, and warns where it falls back to the plain one. It also takes the
control variates after a failed check, with a warning that they can bias the estimate. It takes a {class}`telescopic.Target`
with the run's `args` and gradient, used only where the result holds no Stein terms, as
for a result loaded from a file of a run whose kernel did not evaluate gradients.

## Two sets of replicates

A run with `keep` ([Keeping a subset](settings.md#keeping-a-subset)) stores every
replicate's moments but the signed measures of the replicates of index below `keep`
only. {meth}`~telescopic.Result.mean`, {meth}`~telescopic.Result.var`,
{meth}`~telescopic.Result.std` and, up to 100 dimensions, {meth}`~telescopic.Result.cov`
come from all $R$ replicates. {meth}`~telescopic.Result.estimate`, the quantiles,
the credible intervals, the histograms and their plots, `measure`,
{meth}`~telescopic.Result.chains` and {meth}`~telescopic.Result.to_datatree` come from the `n_kept` kept replicates, and so
does `cov` above 100 dimensions, whose diagonal can then differ from `var`. Each set gives
unbiased estimates, or consistent ones for quantiles, with error bars from its own
replicates, and the summary names the replicates behind each column. The two sets are not
independent: an estimate from one combined with one from the other has no error bar of
its own.

## Signed measures

`result.measure` is a {class}`telescopic.SignedMeasure`: the `atoms`, of shape `(N, d)`,
their `weights`, and for each atom the position, from 0 to $R - 1$, of the `replicate` it
belongs to, in nondecreasing order, so that each replicate's atoms are consecutive. These
attributes are read-only views, without a copy, of the arrays the
measure was built from; those arrays, such as the ones of the replicates that
{func}`telescopic.engine.run` returns, stay writable, and telescopic never writes to
them. Each replicate's weights sum to 1. Its bias corrections add pairs of atoms
with weights of opposite signs ([Theory](../theory.md#signed-measures)), so an estimate
can fall outside the range of $h$:

```{code-cell} python
measure = result.measure
negative = measure.weights < 0
{
    "atoms": measure.atoms.shape,
    "weights sum to 1": bool(np.allclose(np.bincount(measure.replicate, measure.weights), 1)),
    "negative weights": int(negative.sum()),
    "replicates with negative weights": len(np.unique(measure.replicate[negative])),
}
```

{meth}`telescopic.SignedMeasure.per_replicate` returns each replicate's estimate
$\hat\pi_r(h)$, shape `(R,)` or `(R, p)`, for statistics of your own; an `Estimate`
holds the same values in `replicates`:

```{code-cell} python
second = measure.per_replicate(lambda x: x[:, 0] ** 2)
second.shape, np.array_equal(second, result.estimate(lambda x: x[:, 0] ** 2).replicates)
```
