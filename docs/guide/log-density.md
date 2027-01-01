---
file_format: mystnb
kernelspec:
  name: python3
---

# Write the log-density and constraints

A run needs two inputs: the log-density of the target, and the initial distribution from
which each {term}`pair` of chains starts ([Choose an initial distribution](initial-distribution.md)).

## The log-density

`log_prob(x, *args, **kwargs)` takes one point `x` of shape `(d,)` and returns its
log-density, up to an additive constant, as a float. The arguments `args` and `kwargs`
of {func}`telescopic.sample` are passed on to it: `args` is a tuple or a list, such as
`(data,)`, and any other `args`, such as an array, raises `TypeError`. With
`vectorize=True` it takes a batch of shape `(n, d)` and returns shape `(n,)`, so that a
step of many chains costs one call instead of one per point. An output whose shape
differs from the expected one only by axes of length 1, such as the shape `()` that
SciPy's `multivariate_normal.logpdf` returns for a batch of one point, is reshaped; a
function called point by point may return a float at some points and an array of one
element at others. Integers, booleans and real numbers held as objects, such as
`Fraction`s or `Decimal`s, convert to float64. Any other shape raises `ValueError`, as
does an output that is not numbers, such as `None` or emcee's `(log_prob, blobs)` tuple:
quantities derived from the parameters are computed after the run, with
{meth}`telescopic.Result.estimate`. A complex output whose imaginary part is exactly 0,
as complex-step derivatives give, counts as its real part; any other complex output
raises. telescopic computes in float64: a function that returns float32 values, as JAX
does unless `jax.config.update("jax_enable_x64", True)` is called first, rounds the
target, so it emits an `InputWarning`, once per target and naming the dtype. On a pool,
each worker process evaluates its own copy of the target and warns there, so the warning
appears in the workers' output rather than in this process, unless this process also
evaluates the target, as tuning does.

```{code-cell} python
import numpy as np
from scipy import stats

import telescopic


def log_prob(x, mean, sd):
    return -0.5 * np.sum(((x - mean) / sd) ** 2)


def log_prob_batch(x, mean, sd):
    return -0.5 * np.sum(((x - mean) / sd) ** 2, axis=1)


mean, sd = np.array([1.0, -2.0]), np.array([0.5, 2.0])
```

`grad` is the gradient of the log-density, with the same signature, returning shape
`(d,)`, or `(n, d)` with `vectorize=True`. MALA and HMC need it
([Kernels and couplings](kernels.md)). Both functions receive read-only arrays, so one
that writes to its input raises instead of corrupting the chains, and what they return is
copied, so one may reuse its output array from call to call.

{class}`telescopic.Target` holds these functions. {func}`telescopic.sample` and
{class}`telescopic.CoupledSampler` build one from their arguments; it is needed directly
only with the building blocks, such as kernels, the engine and
{func}`telescopic.testing.check_coupling`. Its `log_prob` takes a batch of shape
`(n, d)`, whether or not the function is vectorized, and counts the evaluations:

```{code-cell} python
points = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 1.0]])
one = telescopic.Target(log_prob, args=(mean, sd))
batch = telescopic.Target(
    log_prob_batch, kwargs={"mean": mean, "sd": sd}, vectorize=True
)
one.log_prob(points), batch.log_prob(points), one.n_log_prob
```

With `vectorize=True`, the kernels also compute their matrix products with BLAS, for a
batch of chains at once, so a {term}`replicate`'s results can differ by rounding with how the
replicates are batched, with the number of BLAS threads and with the type of CPU, and
through an acceptance or a meeting that the rounding moves, in its whole output; the
estimates agree within their error bars ([Parallel runs](parallel.md#reproducibility)).

## Automatic gradients

A `log_prob` written in JAX or torch needs no `grad`. When neither `grad` nor
`log_prob_and_grad` is passed, the sampler calls `log_prob` at draws of the
[initial distribution](initial-distribution.md). If it returns an array of JAX or torch, that library
differentiates it, and the run goes on as if the result had been passed as
`log_prob_and_grad`. The automatic mode then chooses among the kernels with gradients, and the
estimates can take [control variates](estimates.md#control-variates):

```python
import jax

jax.config.update("jax_enable_x64", True)  # float64, as telescopic computes


def log_prob(x):
    return -0.5 * jax.numpy.sum(x**2)


init = telescopic.initial.Normal(np.zeros(2), np.eye(2))
result = telescopic.sample(log_prob, init)
print(result.configuration["gradient"])
# from JAX
```

- **What `log_prob` must do.** It must return the library's array itself. A `float(...)`,
  `np.asarray(...)`, `.item()` or `.detach()` around the value hides how it was computed. Code in
  JAX must also accept the tracers of `jax.jit`, so it cannot branch on the values of `x`. Code in
  torch gets a float64 tensor in place of the NumPy array, which
  `torch.as_tensor(x)` passes on, and may return the number `-np.inf` outside the support.
- **Precision.** The gradient of JAX code follows its 64-bit mode, as `log_prob` does. When you
  turn the mode on after a run, JAX compiles the gradient again.
- **Compilation.** JAX compiles the function when the sampler is built, which can take minutes
  for code with a long Python loop. With `progress=True`, a line on stderr says when it starts.
- **Batches.** With `vectorize=True`, the gradient of row $i$ is that of the sum of the values
  with respect to row $i$, since each value depends on its own row alone. JAX compiles
  a function for each batch size, so batches are padded to a power of 2.
- **Pools.** JAX can crash or hang in a forked process, so no gradient is taken for JAX code on
  a pool whose workers may be forks ([Parallel runs](parallel.md#pickling-and-the-main-guard)).
- **What is checked.** The differentiated function must give the values of `log_prob` at 8 draws
  of the initial distribution and a finite gradient at 64. Nothing
  checks that the gradient is right. `stop_gradient`, `detach` or a rule of your own can make it
  wrong ([Checking the gradient](#checking-the-gradient)).
- **When there is none.** Where any of this fails, the run has no gradient, without a warning.
  [`result.configuration`](../reference/result-fields.md#the-configuration) and the summary say so
  and why.

telescopic never imports JAX or torch itself. NumPy code is not differentiated,
even in a process that has imported them. `grad=False` runs without a gradient, for example
where a gradient costs much more than the log-density, or where it is not finite at a few
points, which the 64 draws can miss. A chain that starts at such a point raises, and the error
names this option. The random walk evaluates the gradient at the atoms when an estimate first
needs control variates.

## The value and the gradient in one call

A function that computes the log-density and its gradient together, sharing the work of
the two, can be passed as `log_prob_and_grad` in place of `grad`. It takes the arguments
of `log_prob`, `args` and `kwargs` included, and returns a pair, the value first: the
value, a float, and the gradient, of shape `(d,)`, at one point, or with
`vectorize=True` the values of shape `(n,)` and the gradients of shape `(n, d)` of a
batch. JAX's `value_and_grad` returns them in this order; PyTorch's
`torch.func.grad_and_value` is documented to return the gradient first, so its pair
must be swapped. Wherever the chains of
MALA, HMC or a mixture with one of them need a gradient, it is called once, where with
`grad` the target calls `log_prob` and then `grad`. Passing both `grad` and
`log_prob_and_grad` raises `ValueError`.

`log_prob` is still needed, and its values must be those of `log_prob_and_grad`: the
evaluations that need no gradient call it, such as the steps of tuning's pilot chains.
Each part of the pair is checked and converted as the output of `log_prob` or `grad` is,
and an error names the part and the function. Where the value is `-inf`, the gradient
must still be real numbers of the gradient's shape, but its values are not used: states
there carry a gradient of 0, as with `grad`, so a placeholder such as zeros will do and
`None` raises. The counts of evaluations keep their meaning: each point counts in
`n_log_prob`, and in `n_grad` where its value is finite. For the Gaussian above, a
function written by hand computes the standardized point once for both:

```{code-cell} python
def log_prob_and_grad_batch(x, mean, sd):
    z = (x - mean) / sd
    return -0.5 * np.sum(z**2, axis=1), -z / sd


both = telescopic.Target(
    log_prob_batch,
    log_prob_and_grad=log_prob_and_grad_batch,
    args=(mean, sd),
    vectorize=True,
)
values, gradients = both.log_prob_and_grad(points)
values, gradients, both.n_log_prob, both.n_grad
```

What it saves depends on how much work the two functions share. On two regressions in 10
dimensions, a whole `sample` call with MALA or HMC, tuning included, made 0.51 to 0.73
times as many calls of the user's functions with `log_prob_and_grad`. On a linear
regression whose `log_prob` and `grad` repeated a third of their arithmetic, it took
0.70 to 0.82 times as long, the medians of five timed pairs of runs for each kernel and
form of the functions, every ratio of which was below 0.85. On a logistic regression
whose costly part, a logarithm or an exponential of each observation, is not shared,
the time ratios of three of the four configurations ranged across 1, so the saving of
calls did not show in the time there; MALA point by point took 0.905 times as long
(0.879 to 0.978).

With JAX, `log_prob` alone is enough ([Automatic gradients](#automatic-gradients)). To
compile the pair yourself, `jax.value_and_grad` gives such a function, for one point, and
`jax.vmap` of it one for a batch:

```python
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)  # float64, as telescopic computes


def log_prob_jax(x):
    return -0.5 * jnp.sum(x**2)


log_prob = jax.jit(jax.vmap(log_prob_jax))
log_prob_and_grad = jax.jit(jax.vmap(jax.value_and_grad(log_prob_jax)))
init = telescopic.initial.Normal(np.zeros(2), np.eye(2))
result = telescopic.sample(
    log_prob, init, log_prob_and_grad=log_prob_and_grad, vectorize=True, kernel="mala"
)
```

## Special values

- `-inf` means zero density. Every Metropolis test rejects a proposal there, so the
  log-density should return it outside the support. `result.n_outside_support` counts
  the values that were `-inf`.
- Do not return a large negative number, such as `-1e10`, in place of `-inf`. The gradient
  does not show the edge of the support, which would bias the
  [control variates](estimates.md#control-variates). A run with a gradient detects most
  such penalties: it counts a proposal in `n_outside_support`, and so takes the plain
  estimates, where the log-density is more than $10^5$ below its value at a typical start
  and the gradient does not explain the fall. A smaller penalty goes unnoticed, and so does
  any penalty in a run without a gradient.
- NaN and `+inf` raise `ValueError` with the point. There are two exceptions, where NaN
  counts as `-inf`: a point with a coordinate beyond $10^{100}$ in magnitude, which a
  trajectory of HMC that diverges reaches, and the proposals of dual averaging, which
  tunes a step size and whose first steps can be far too large.

SciPy returns NaN for a negative scale, so a model of 20 observations whose scale is not
restricted fails at the first chain that proposes one:

```{code-cell} python
y = np.random.default_rng(2).normal(1.0, 2.0, size=20)


def log_prob_unrestricted(theta, y):
    location, scale = theta
    return np.sum(stats.norm.logpdf(y, location, scale))


unrestricted = telescopic.Target(log_prob_unrestricted, args=(y,))
try:
    unrestricted.log_prob(np.array([[0.0, -1.0]]))
except ValueError as error:
    print(error)
```

Returning `-inf` outside the support fixes it:

```{code-cell} python
def log_prob_restricted(theta, y):
    location, scale = theta
    if scale <= 0:
        return -np.inf
    return np.sum(stats.norm.logpdf(y, location, scale))


restricted = telescopic.Target(log_prob_restricted, args=(y,))
restricted.log_prob(np.array([[0.0, 1.0], [0.0, -1.0]]))
```

For the gradient:

- Where the log-density is `-inf`, the gradient is not evaluated, so it may fail there.
  States there carry a gradient of 0, so MALA and HMC propose from them without drift.
- Where the log-density is finite, a gradient that is not finite raises `ValueError`
  with the point at the states that chains start from: a MALA chain could not leave such
  a start, since a move back is accepted only if the reverse proposal, which carries the
  full drift, could return. Tuning's step-size search starts its chains from the
  pilot's last states, not from the initial distribution, and takes it as 0 there, since
  only the step size depends on those chains. Elsewhere it is taken as 0 too, which
  keeps MALA and HMC exact but takes their drift away there. The pilot pairs and the
  replicates of a run that meet one warn, in this process as soon as they do and on a
  pool when the run ends, and `Result.n_grad_zeroed` counts the replicates' ones. Tuning
  does not warn: its search for a step size reaches far into the tails.
- Such a gradient costs nothing where the chains do not go, as with a mixture's
  responsibilities computed from densities, which underflow far in the tails. Where they
  go, it slows them, and HMC pairs that lose their drift over much of the target may not
  meet. A gradient computed in log space avoids both, such as responsibilities from
  `scipy.special.logsumexp`. In this process, `warnings.simplefilter("error",
  telescopic.InputWarning)` stops a run at the first such gradient after tuning.

The log-density must be deterministic: the same point must always give the same value.
Pairs meet when their states are equal, and a log-density estimated by simulation breaks
the {term}`couplings <coupling>`.

## Checking the gradient

telescopic takes the log-density and the gradient as you give them, and does not test them
before a run. A test at a few points would cost evaluations in every run, and could not show
that they are right elsewhere.

:::{warning}
**A wrong gradient or a jump in the density can give a wrong estimate with a tiny error bar, and
without a warning.** With a gradient and enough replicates, the estimates take
[control variates](estimates.md#control-variates) by default, which assume both a right gradient
and a density without a jump. On a standard normal density whose gradient is off by 0.01, they
give a mean of 0.01 with an error bar of 0. `control_variates=False` gives the plain
estimate, which needs neither.
:::

The chains themselves do not rest on the gradient. MALA and HMC keep the right target with a wrong
one, since their Metropolis tests correct any drift, but their pairs can take hundreds of times
longer to meet.

Common causes of a wrong gradient are a wrong sign, a factor left out, a term that only one of
`log_prob` and `grad` holds, such as the prior, and a `stop_gradient` or `detach` in code that
JAX or torch differentiates. With a `log_prob_and_grad` whose
value is not that of `log_prob`, MALA and HMC target the density of that value, and the random walk
that of `log_prob`. A jump comes from a hard cut, a table without
interpolation, or a prior that ends at a positive value. Declare such an end
with `lower` and `upper` ([Declared bounds](#declared-bounds)). A kink, as at the center of a
Laplace density, is allowed.

Compare a gradient that you wrote by hand with differences of the log-density before the first
run, at points spread as the target is:

```{code-cell} python
from scipy.optimize import approx_fprime


def log_prob_gaussian(x):
    return -0.5 * np.sum((x - 1.0) ** 2)


def grad_wrong_sign(x):
    return x - 1.0


for x in np.random.default_rng(0).normal(1.0, 1.0, size=(3, 2)):
    print(grad_wrong_sign(x), approx_fprime(x, log_prob_gaussian, 1e-6))
```

The estimates of a run do not show a small error. Here the gradient is off by 0.01 in each
coordinate:

```{code-cell} python
target = telescopic.examples.gaussian(2)
shifted = telescopic.sample(
    target.log_prob,
    target.initial,
    grad=lambda x: target.grad(x) + 0.01,
    vectorize=True,
    rng=0,
)
print("default:", shifted.mean())
print("plain:  ", shifted.mean(control_variates=False))
```

```{code-cell} python
:tags: [remove-cell]

# The claim of the next paragraph, whose gradient shifts the mean.
adjusted, plain = shifted.mean(), shifted.mean(control_variates=False)
assert np.all(adjusted.standard_error < 1e-10) and np.all(np.abs(adjusted.value) > 1e-3)
assert np.all(np.abs(plain.value) < 4 * plain.standard_error)
```

The true mean is 0. The default estimate is off by 0.019, which is 0.01 times the sum of a row of the
covariance, with an error bar at rounding. The plain estimate covers 0, and its error bar is as large
as that shift, so comparing the two would not show it either. Only the differences above do.

A run does report what it meets. It takes a gradient that is not finite as 0, with a warning, and its
estimates are then plain. They are also plain after a log-density of `-inf`, since the density may
then end at a positive value. Where the control variates do not average to 0 within their noise, as
with a large error of the gradient or a large jump, the estimates warn and leave out the
adjustment that failed. An error small beside that noise passes unseen, as the one above does.

## Constrained parameters

A kernel that proposes outside the support wastes those proposals, and near a bound MALA
and HMC follow a gradient that does not see it. Declaring the bounds, or writing the
log-density on an unconstrained scale, avoids both.

### Declared bounds

The arguments `lower` and `upper` of {func}`telescopic.sample` and
{class}`telescopic.CoupledSampler` declare a box $\ell < x < \upsilon$: one float for
every coordinate or one value per coordinate, with `-np.inf` or `np.inf` where there is
none. The kernel then runs on an unbounded scale $u$, with $x = \ell + \log(1 + e^u)$ for
a lower bound alone, $x = \upsilon - \log(1 + e^u)$ for an upper bound alone and
$x = \ell + (\upsilon - \ell)/(1 + e^{-u})$ for both, and the log-density of $u$ includes
the Jacobian of the map, so the estimates are of the target itself. Step sizes,
covariances and tuning act on $u$. The bounds must contain the support: bounds narrower
than it truncate the target to the box. A draw of the initial distribution on or outside
them is drawn again, which restricts the initial distribution to the box and leaves the
estimates unbiased. After 1,000 such draws in a row it raises `ValueError`, and so does an
array of points with one outside. A coordinate without a bound takes `-np.inf` or
`np.inf`. A large number in its place, such as $-10^{17}$, raises `ValueError` where it
costs the draws of the initial distribution their resolution. We sample the model of
[Special values](#special-values), whose scale is positive:

```{code-cell} python
result = telescopic.sample(
    log_prob_restricted, lambda g: [g.normal(0.0, 1.0), g.lognormal(0.5, 0.5)],
    n_replicates=100, args=(y,), lower=[-np.inf, 0.0], rng=3,
)
result.mean()
```

The chains store $x$ in float64, so a point within a rounding error of a bound other
than 0 lands on the bound, where the log-density of $u$ is $-\infty$ and proposals are
rejected. A target with mass that close to such a bound, such as a Beta(0.1, 0.1),
whose density piles up at 0 and 1, loses that mass and is better written on an
unconstrained scale, as below. A support that is not a box, such as a simplex or the
region where a matrix is positive definite, needs a warp of its own: a subclass of
{class}`telescopic.warps.Warp` run through {class}`telescopic.warps.Pullback`
([Choose a kernel](kernels.md#warps)).

### An unconstrained scale

A parameter with a bound, such as a scale $\sigma > 0$, can also be sampled through a
transform of your own, such as $s = \log\sigma$. The log-density of $s$ adds the
logarithm of the Jacobian $d\sigma/ds = \sigma$, which is $s$. The chains then never
reach a boundary, and every point of the initial distribution lies inside the support.
We sample the model above with flat priors on the location and the scale:

```{code-cell} python
def log_prob_log_scale(theta, y):
    location, log_scale = theta
    log_jacobian = log_scale
    return np.sum(stats.norm.logpdf(y, location, np.exp(log_scale))) + log_jacobian


init = telescopic.initial.Normal([0.0, 0.0], [1.0, 1.0])
result = telescopic.sample(
    log_prob_log_scale, init, args=(y,), names=["location", "log_scale"], rng=0
)
```

An expectation of $\sigma$ is an expectation of a function of $s$, so the same run gives
it:

```{code-cell} python
result.estimate(lambda t: np.exp(t[:, 1]))
```

[Quantiles and credible intervals](estimates.md#quantiles-and-credible-intervals) gives the quantiles of the
sampled coordinates and of derived quantities. To sample $\sigma$ itself instead, return
`-inf` where $\sigma \le 0$, as above, and draw the initial distribution inside the
support ([Choosing one](initial-distribution.md#choosing-one)).
