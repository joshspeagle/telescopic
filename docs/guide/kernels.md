---
file_format: mystnb
kernelspec:
  name: python3
---

# Choose a kernel

A kernel moves one chain and leaves the target invariant. Its {term}`coupling` moves a {term}`pair` of
chains so that each chain, on its own, moves by the kernel, and so that the two can
become equal ([Theory](../theory.md#coupled-chains)). Each kernel of
{mod}`telescopic.kernels` comes with its coupling. The argument `kernel` of
{func}`telescopic.sample` and {class}`telescopic.CoupledSampler` takes a kernel, or the
string that names it. In the coupling column, a **maximal** coupling makes two draws
equal with the largest probability that their two distributions allow. A
**reflection-maximal** coupling does so for two Gaussians with one covariance, and when
the draws differ, the offset of the second from its mean mirrors that of the first. A
**common** uniform, momentum or random number is one draw that both chains use:

| Kernel | String | Needs | Coupling | `tune` sets |
|---|---|---|---|---|
| `RandomWalk` | `"rwmh"` | log-density | reflection-maximal proposals, common uniform | `cov` |
| `MALA` | `"mala"` | log-density, gradient | reflection-maximal proposals, common uniform | `cov`, `step_size` |
| `TamedMALA` | none | log-density, gradient | reflection-maximal proposals, common uniform | `cov`, `step_size` |
| `HMC` | `"hmc"` | log-density, gradient | common step, momentum and uniform; reflection-maximal meeting step | `cov`, `step_size` |
| `Independence` | `"independence"` | log-density | common proposal and uniform | `proposal` |
| `Gibbs` | none | full conditionals | per block: maximal, {term}`common random numbers`, or both | nothing |
| `Mixture` | none | what its components need | common component | its components' parameters |
| `Auto` | `"auto"` | log-density; gradient for all but the random walk | that of the kernel it chooses | the kernel, its parameters and the initial distribution |

## Choosing a kernel

- **The automatic mode**, the default, inspects the target and chooses among the
  kernels below ([The automatic mode](#the-automatic-mode)). Name a kernel to choose it
  yourself.
- **The random walk** needs only the log-density and has no step size to tune.
- **MALA, TamedMALA and HMC** need the gradient, as `grad` or `log_prob_and_grad`, or
  [from JAX or torch](log-density.md#automatic-gradients). A step
  evaluates the log-density and the gradient once (MALA, TamedMALA) or `n_steps` times
  (HMC). Their automatic step sizes can fail to couple
  ([When the automatic step fails](step-size.md#when-the-automatic-step-fails)). A wrong gradient
  leaves the chains exact but slow, and makes the
  [control variates](estimates.md#control-variates) of the estimates wrong, which telescopic does
  not check ([Checking the gradient](log-density.md#checking-the-gradient)).
- **The independence kernel** suits a target that a Student-$t$ approximates well, such
  as a posterior close to Gaussian.
- **Gibbs** suits models whose full conditionals are known, such as conjugate
  hierarchical models.

Coupling does not make a kernel mix faster
([Theory](../theory.md#guarantees-and-their-limits)): a kernel that mixes slowly meets
slowly. To compare kernels on a target, compare their {term}`inefficiency`, the variance of a
{term}`replicate`'s estimate times the cost of a replicate ([Settings](settings.md#cost)).
[Gradients](../tutorials/gradients.md) compares the random walk, MALA and HMC on a
Gaussian.

## What makes meeting times heavy-tailed

Unbiasedness and valid error bars need {term}`meeting times <meeting time>` with a light
tail ([Theory](../theory.md#guarantees-and-their-limits)). These features of a target can
give a kernel meeting times without a geometric tail:

| Kernel | Heavy tails come from | Remedy |
|---|---|---|
| `RandomWalk` | a density with a pole; tails heavier than exponential, such as a Student-$t$'s (Mengersen & Tweedie 1996, in one dimension) | for a pole at an edge, `lower` or `upper`; for heavy tails, a `Mixture` with an `Independence` proposal whose tails are as heavy |
| `MALA` | a density with a pole; tails lighter than Gaussian, such as $e^{-x^4}$, or heavier than exponential (Roberts & Tweedie 1996) | for light tails, `TamedMALA` or `RandomWalk`; else as for `RandomWalk` |
| `TamedMALA` | as for `RandomWalk`, since its drift is bounded | as for `RandomWalk` |
| `HMC` | a density with a pole; tails lighter than Gaussian, where the leapfrog steps are unstable and rejected | as for `MALA` |
| `Independence` | weights $\pi/q$ without a bound (Mengersen & Tweedie 1996) | a proposal with heavier tails, such as a Student-$t$ ([Independence](#independence)) |

A pole is a point where the density has no bound, as at 0 for a Gamma density of shape below
1 or a chi-square density with 1 degree of freedom. A chain near it rejects almost every proposal, and
[Theory](../theory.md#guarantees-and-their-limits) bounds the meeting times from below.
With `lower=0` the chain moves on a scale where that density is bounded
([Declared bounds](log-density.md#declared-bounds)). A pole inside the support, or a tail
that no proposal matches, needs other coordinates, by a [warp](#warps) or in the model. A
funnel, whose neck holds chains for long, needs a warp too.
A `Mixture` keeps a geometric tail when one of its components meets with a
probability bounded above 0 from any two states ([Mixtures](#mixtures)). `Gibbs` has no such
condition here. Look at the tail of its meeting times.

## Tuning

Parameters left as `None` are tuned from four adaptive Metropolis chains, the
{term}`tuning pilot` ([Settings](settings.md)); parameters given are kept. Some
strategies of the automatic mode run no such chains
([The automatic mode](#the-automatic-mode)).
{meth}`telescopic.kernels.Kernel.tune` returns a tuned copy and the pilot's report. The
sampler calls it once, before anything else runs, and keeps the tuned kernel:

```{code-cell} python
import numpy as np
from scipy import stats

import telescopic
from telescopic import examples, kernels

gaussian = examples.gaussian(10)  # N(0, S), S_ij = 0.9^|i - j|, from N(0, 4I)
target = telescopic.Target(gaussian.log_prob, grad=gaussian.grad, vectorize=True)
tuned, report = kernels.HMC().tune(target, gaussian.initial, rng=0)
tuned
```

The four chains share one proposal covariance, and on a target with well-separated modes
they can all settle in one mode during their descent, before they reach it: on the
two-mode target of
[A tuned proposal that covers one mode](../tutorials/failure-modes.md#a-tuned-proposal-that-covers-one-mode),
started from $\mathcal N(0, 100I)$, in 15 of 20 runs in 10 dimensions and 18 of 20 in 32.
The tuned parameters then describe that mode alone, and the chains' $\hat R$ stays near
1, so the warning about disagreeing tuning chains
([Disagreeing tuning chains](../reference/warnings.md#disagreeing-tuning-chains-tuning)) is silent.

Setup of these runs: telescopic at commit d014ac1, Python 3.13.18, NumPy 2.5.4 and SciPy
1.18.1, `OMP_NUM_THREADS=1`, on an Intel Xeon processor at 2.10 GHz with 4 logical cores.

## Random walk

{class}`telescopic.kernels.RandomWalk` proposes $x' = x + \lambda Cz$, with $CC^\top$ =
`cov`, $\lambda$ = `scale` and $z \sim \mathcal N(0, I)$, and accepts when
$\log u < \log\pi(x') - \log\pi(x)$.

- `coupling="reflection"`, the default, draws the two proposals from the
  {term}`reflection-maximal coupling` of their Gaussians and decides both acceptances with one
  uniform, as in Jacob, O'Leary & Atchadé (2020) and O'Leary (2021). A coupled step
  evaluates the log-density at most twice per pair, once when the proposals coincide.
- `coupling="maximal"` uses the rejection {term}`maximal coupling` with independent residuals,
  whose {term}`meeting times <meeting time>` grow exponentially with the dimension (Jacob, O'Leary & Atchadé
  2020, §4.2); it is there for comparison.
- `coupling` also takes the coupling objects {class}`telescopic.couplings.Reflection()
  <telescopic.couplings.Reflection>` and {class}`telescopic.couplings.Maximal()
  <telescopic.couplings.Maximal>`, which give the same numbers as their names. The
  attribute `coupling` returns what was given and cannot be reassigned.
- `tune` sets `cov` to the covariance of the pilot chains. `scale` defaults to
  $2.38/\sqrt d$ and is not tuned. Roberts, Gelman & Gilks (1997) show that this scale,
  whose acceptance rate is 0.234, mixes fastest for a stationary chain on a product target
  as $d$ grows, a Gaussian one of covariance `cov` here. That is not a result on meeting
  times. The scale is used because pairs meet by large accepted steps too. The coupling
  makes proposals equal once the chains are within about one step of each other.

## MALA

{class}`telescopic.kernels.MALA` needs the gradient, passed or [automatic](log-density.md#automatic-gradients).
It proposes
$x' = x + \tfrac{\epsilon^2}{2}\Sigma\nabla\log\pi(x) + \epsilon Cz$, with
$\Sigma = CC^\top$ = `cov` and $\epsilon$ = `step_size`, and accepts by the
Metropolis-Hastings ratio, which includes the proposal densities.

- The coupled step draws the two proposals from the reflection-maximal coupling of their
  distributions, which share the covariance $\epsilon^2\Sigma$, and shares the uniform,
  as in Jacob, O'Leary & Atchadé (2020, §4.4). It is MALA's only coupling,
  {class}`telescopic.couplings.Reflection`.
- `tune` sets `cov` to the covariance of the pilot chains, then `step_size` by dual
  averaging toward an acceptance rate of 0.574, on four chains started from the pilot's
  last states. Roberts & Rosenthal (1998) show that this rate is optimal for the mixing of
  a stationary chain on a product target as $d$ grows. It is used here for the reason
  given for the random walk's scale.
- {func}`telescopic.tuning.scan_step_size` is an alternative to dual averaging when the
  covariance is given, for instance by {func}`telescopic.tuning.laplace_covariance`:
  `MALA(scan_step_size(MALA(cov=cov).with_step_size, target, init, cov, rng=0), cov=cov)`.
  It runs a few short coupled runs at each step size of a grid and scores how soon the
  pairs meet, how much closer their chains come, and how near their acceptance rate is
  to its target. Its weights are a heuristic, not a published method, and it sees only
  a few steps of each chain, so its step can be far from dual averaging's where meeting
  times have heavy tails; check the run's diagnostics.

{class}`telescopic.kernels.TamedMALA` is MALA with each coordinate $h_i$ of the whitened
drift $h = \epsilon C^\top\nabla\log\pi(x)$ replaced by $h_i/(1 + \alpha\lvert h_i\rvert)$,
which never exceeds $1/\alpha$ (`alpha`, default 0.5). The acceptance ratio uses the
tamed drift in both directions, so the kernel leaves the target invariant, and its
coupling, tuning and cost are MALA's.

- It keeps a very large gradient, such as near the neck of a funnel, from throwing the
  proposal far into the tails, where MALA rejects almost every proposal.
- It also shortens the drift where the gradient is small, so on a smooth target it
  takes smaller steps than MALA and costs more for the same precision: there MALA is
  the better choice.
- It does not make a funnel easy. On {func}`telescopic.examples.funnel` neither kernel
  converges geometrically: chains stick in the neck, a few replicates meet very late,
  and the error bars are not reliable at a practical number of replicates. Sample it
  through a warp instead ([Warps](#warps)), which the automatic mode finds on the
  funnel when the target has a gradient.

## HMC

{class}`telescopic.kernels.HMC` needs the gradient, passed or [automatic](log-density.md#automatic-gradients).
Each step applies one of two components,
chosen by a uniform:

- with probability $1 - \gamma$, $\gamma$ = `meeting_weight`, a leapfrog trajectory of
  `n_steps` steps, with `cov` as the inverse mass matrix. The size of its steps is
  drawn for each trajectory, uniformly between $(1 - j)\epsilon$ and $(1 + j)\epsilon$,
  with $\epsilon$ = `step_size` and $j$ = `jitter`, 0.5 by default; `jitter=0` gives
  the fixed step $\epsilon$;
- with probability $\gamma$, the meeting step: a random-walk step with proposal
  covariance $\sigma^2\Sigma$, $\sigma$ = `meeting_scale`.

Coupled chains take the same component. Their trajectories share the step, the
momentum and the uniform, which can bring the chains together but in general does not
make them equal. The jitter keeps a step from staying on a resonance of the leapfrog,
where trajectories with a fixed step do not bring the chains closer
([When the automatic step fails](step-size.md#when-the-automatic-step-fails)).
Each trajectory leaves the target invariant, and the step does not depend on the
state, so the jittered kernel does too. The meeting
step couples them by the reflection-maximal coupling, which can make them equal once
they are within about `meeting_scale` of each other in the coordinates that `cov`
whitens. This is the construction of Heng & Jacob (2019), whose meeting step is not
whitened and uses the rejection maximal coupling.

```{diagram} hmc-meeting
Two chains of {class}`telescopic.kernels.HMC` on a standard normal target in two
dimensions, with `cov` the identity, `jitter=0`, 5 leapfrog steps of 0.2 and
`meeting_scale=0.5`, where the default is 0.001, so that the meeting step can be
seen. $X$, in magenta, and $Y$, in teal, take three trajectories with the same
momentum, each drawn with its leapfrog points: the chains come closer at each one but do
not become equal. Then a meeting step, a random-walk step of scale $\sigma$ =
`meeting_scale` around each chain, drawn as dashed circles and coupled by the
reflection-maximal coupling, moves both chains to one point, in the ink of met chains.
The end of each trajectory and the point of the meeting are those of the package's
coupled step.
```

`tune` sets `cov` to the covariance of the pilot chains, then `step_size` by dual
averaging of the jittered trajectories alone toward an acceptance rate of 0.8. `n_steps`
defaults to $\lceil 1/\epsilon\rceil$, a trajectory of length about 1 in whitened
coordinates at the step $\epsilon$, and at most 1,000; the jitter leaves it fixed, so
the length of a trajectory varies between $1 - j$ and $1 + j$ times that.

## Independence

{class}`telescopic.kernels.Independence` proposes $x' \sim q$ whatever the current
state, and accepts when
$\log u < [\log\pi(x') - \log q(x')] - [\log\pi(x) - \log q(x)]$. The weight $\pi/q$
is 0 wherever $\pi$ is 0, even where $q$ is 0 too, so a chain at zero density accepts
any proposal of finite density, as the random walk does. A proposal where $q$ is 0 is
rejected, even where $\pi$ is not: `sample` drew a point that `log_density` gives no
mass, such as a draw clipped onto the edge of an open support.

- The coupled step gives both chains the same proposal and the same uniform, so a pair
  meets when both accept. It is a maximal coupling of the kernel (O'Leary, Wang & Jacob
  2021), {class}`telescopic.couplings.Shared`.
- The chains' states keep $\log q$ at their positions with the point at which it was
  computed, and use it only where that point is the position bit for bit, so that a
  chain moved by another kernel of a mixture gets a fresh value. A step and a coupled
  step evaluate `log_density` once, at the proposals and at the states without a valid
  value: usually $n$ rows, where without the cache they were $2n$ and $3n$. Where
  `log_density` gives a point the same value in any batch, as `MultivariateT` does, no
  number changes.
- The attribute `proposal` returns the distribution given and cannot be reassigned;
  tuning builds a new kernel.
- `proposal` is a {class}`telescopic.kernels.MultivariateT`, a Student-$t$ with location
  `mean`, scale matrix `cov` and `df` degrees of freedom, a positive integer (`df=None`
  gives a Gaussian). A proposal of your own has `sample(draws)` and `log_density(x)`,
  the normalized density of what `sample` draws, positive wherever `sample` can land; a
  `log_density` that returns NaN or `+inf` raises `ValueError` with the point.
- A {class}`telescopic.kernels.MixtureStudentT` mixes such components, one per mode, so
  that a target with several modes gets a proposal with mass on each; mixtures of
  Student-$t$ distributions are a standard proposal for multimodal targets (Oh & Berger
  1993; Ardia, Hoogerheide & van Dijk 2009). `MixtureStudentT.from_modes(target, modes)`
  builds one from a list of modes, such as an optimizer's results from several starts.
  Each component is centered at a mode, with the inverse negative Hessian of
  $\log\pi$ there, times `scale=1.25`, as its scale matrix, and its weight is the
  Laplace approximation of the mode's mass,
  $Z_j \propto \pi(m_j)\,\det(\Sigma_j)^{1/2}$, mixed with a uniform share
  `weight_floor=0.1` so that a mode the approximation underrates is still proposed.
  The Hessians come from central differences of the gradient, with a step proportional
  to $\max(1, |m_{ji}|)$; a target without a gradient, or a mode much narrower or
  wider than that along a coordinate, gives `covs` instead. A point where the negative
  Hessian is not positive definite to working precision, such as a saddle or a mode on
  the edge of the support, raises `ValueError`; a point on a slope does not, so the
  modes should come from an optimizer. The modes must be found before the run, from
  information independent of its random numbers: the estimates are then unbiased
  under the conditions of [Theory](../theory.md#guarantees-and-their-limits), and how well
  the proposal fits changes how fast pairs meet. A mode missing from the list gets only the tails of the other components.
- {func}`telescopic.tuning.find_modes` finds the modes to give `from_modes`: L-BFGS-B
  from several draws of the initial distribution, with each optimum kept as a mode
  when its negative Hessian is positive definite to working precision and it lies
  within half a standard deviation of the maximum by a local quadratic. It returns the modes in decreasing
  order of Laplace mass with their covariances,
  `modes, covs = find_modes(target, init, rng=0)`, ready for
  `MixtureStudentT.from_modes(target, modes, covs=covs)`. A mode that no start reaches
  is missed without a warning, so the starts should cover the region where modes may
  be. {func}`telescopic.tuning.laplace_covariance` gives the covariance at one mode.
  `MultivariateT` and `MixtureStudentT` have `rvs`, so the same mixture can also serve
  as the initial distribution.
- `tune` sets a Student-$t$ with 5 degrees of freedom, located at the pilot's mean, with
  the pilot's covariance as scale matrix. The report's `max_weight_ratio` is the largest
  weight $\pi/q$ among the pilot's states, relative to their median; a large value
  warns of long meeting times.
- A tuned proposal covers only the modes that the tuning chains reached. On a target with
  well-separated modes, both chains of a pair then accept proposals in that mode and
  meet within a few tens of steps, and the estimates can be confidently wrong, in some
  runs without any warning: fast meeting says nothing about a region the proposal does
  not cover
  ([A tuned proposal that covers one mode](../tutorials/failure-modes.md#a-tuned-proposal-that-covers-one-mode)).
  When the modes are known, give `proposal` explicitly so that it covers them all.

The proposal must be positive wherever the target is. The kernel never moves a chain to
where $q$ is 0, so, used alone, a proposal that misses part of the target's support
never reaches that part, and the estimates are biased from any start, without a
warning. On $\mathcal N(0, 1)$ with
a proposal uniform on $(-2, 2)$, 500 replicates started in $(-1, 1)$ estimate
$E[x^2] = 1$ as 0.778 with a standard error of 0.0093, which agrees within its error
with the value 0.774 of $\mathcal N(0, 1)$ restricted to $(-2, 2)$. A chain started
where the target is positive and the proposal is 0 rejects every proposal: started at
3, the same run reports $E[x] = 3$ with a standard error of 0. Inside a
{class}`telescopic.kernels.Mixture` with a kernel that reaches the rest of the support,
chains do arrive at such points: the independence component rejects every proposal from
there, which is the rule that keeps the target invariant, and the other kernel moves
them on.

When the weights $\pi/q$ are unbounded where $q$ is positive, no coupling gives the meeting
times a geometric tail, so the
proposal needs tails at least as heavy as the target's: with normalized weights at most
$W$, each coupled step meets with probability at least $1/W$
([Fitting the kernel to the target's shape](../concepts/shape.md#remedy-2-propose-from-a-fit-of-the-whole-target)). With unbounded weights the
sampler is not geometrically ergodic (Mengersen & Tweedie 1996): a chain that reaches a
point of weight $w$, for $\pi$ and $q$ normalized, stays there for $w$ steps or more on
average, and the mean of $\tau - L$ is at least the mean of $w(X_L)$. The replicates that carry the bias correction for the region where $\pi/q$ is
large are then too rare to occur in a run, and the variance of the estimates can be
infinite. A run usually gives that region too little mass, with error bars that are too
small and often without a warning.

On the target Exp(1), whose mean is 1, with a normal proposal $\mathcal N(1, 1)$
floored at 0, a chain stays for 51 steps on average at $x = 5$ and for 1,671 at
$x = 6$. Of 200 runs of 1,000 replicates started in $(0, 2)$, the median estimate of
the mean was 0.970, 72.5% of the estimates were more than two standard errors below 1
and none was that far above, and 142 runs raised no warning, 135 of them with an
estimate that low. With a Student-$t$ proposal with 3 degrees of freedom in place of the
normal, whose weights are bounded, the median was 0.999 and 1.5% of the estimates were
that low.

Setup of these runs: telescopic at commit d014ac1, Python 3.13.18, NumPy 2.5.4 and SciPy
1.18.1, `OMP_NUM_THREADS=1`, on an Intel Xeon processor at 2.10 GHz with 4 logical cores.

## Gibbs

{class}`telescopic.kernels.Gibbs` updates blocks of coordinates in turn, each drawn from
its full conditional. `conditional(x, b)` receives a read-only point `x` of shape `(d,)`
and a block number `b`, and returns the distribution of block `b` given the other
coordinates of `x`: an object with `rvs(random_state=...)` and a normalized `logpdf`, or
`logpmf`, such as a frozen SciPy distribution. `blocks` lists index arrays that
partition the coordinates `0, ..., d - 1`. The coupled step couples each block's two
conditionals:

- `coupling="maximal"`, the default: the rejection maximal coupling. With `eta` below 1
  both chains get one draw with probability at most `eta` where their conditionals
  differ, and the number of draws has the bounded variance of Atchadé & Jacob (2024,
  Algorithm 2).
- `coupling="crn"`: common random numbers. For a block of one coordinate whose two
  conditionals have `ppf`, one uniform goes through both. For any other block, each
  chain draws from its own conditional with `rvs`, from generators in the same state, so
  each keeps its conditional's law whatever its type. Common random numbers can bring
  the chains together, but in general do not make chains with continuous conditionals
  equal, except by rounding; `"two-scale"` adds the maximal coupling.
- `coupling="two-scale"`: common random numbers for pairs farther apart than `threshold`
  at the start of a sweep, and the maximal coupling for the others, as in Biswas,
  Bhattacharya, Jacob & Johndrow (2022).

Where the two chains agree on every coordinate outside a block, both get the same draw.

The sweeps must be able to reach the whole target from every start. A joint density that is
positive on the whole product of the blocks' ranges suffices. A Gibbs sampler of single
coordinates on two squares that share no coordinate value never leaves the square where it
starts. Its pairs can meet fast, the estimates describe that square alone, and no warning
fires. A {class}`~telescopic.kernels.Mixture` with a kernel that crosses, such as a random
walk with long steps, removes the problem where the log-density is known.

Under `"crn"`, the two draws of a block drawn with `rvs` are close when `rvs` reads a
fixed count of numbers from the generator and maps them smoothly in the conditional's
parameters. A normal block drawn as
`mean + np.linalg.cholesky(cov) @ random_state.standard_normal(k)`, or with
`random_state.multivariate_normal(mean, cov, method="cholesky")`, does: from
generators in the same state, draws of two normals of 3 coordinates whose covariances
differ in shape by 1% are 0.0056 apart on average, against 2.2 for independent draws.
NumPy's default method, a singular value decomposition of the covariance, which SciPy's
`multivariate_normal` calls, does not: its signs and order can change between nearby
covariances, so the same draws are 0.063 apart on average, and for covariances near a
multiple of the identity, 2.42 apart, as far as independent ones. In a robust
regression whose block of 3 coefficients has a normal conditional, pairs meet after a
median of 147.1 sweeps, averaged over 5 seeds, with NumPy's Cholesky method, as many as
with the Cholesky factor written out, and 205.4 with SciPy's `multivariate_normal`.

Setup of these runs: telescopic at commit 9be9024, Python 3.13.18, NumPy 2.5.4 and SciPy
1.18.1, `OMP_NUM_THREADS=1`, on an Intel Xeon processor at 2.10 GHz with 4 logical cores.

A Gibbs kernel needs no log-density, so `log_prob` can be `None`, and has nothing to
tune:

```{code-cell} python
rho = 0.8


def conditional(x, block):
    # One coordinate given the other: a standard bivariate normal, correlation rho.
    return stats.norm(rho * x[1 - block], np.sqrt(1 - rho**2))


gibbs = kernels.Gibbs(conditional, blocks=[[0], [1]])
init = telescopic.initial.Normal([0.0, 0.0], [4.0, 4.0])
sampler = telescopic.CoupledSampler(None, init, kernel=gibbs, rng=0)
np.quantile(sampler.meeting_times(), [0.5, 0.99])  # of 100 pilot pairs' meeting times
```

A sweep calls `conditional` once per chain and block, in Python, so building the
distributions can dominate its cost. A small class with only the methods used is faster
than a frozen SciPy distribution, as in {func}`telescopic.examples.pumps`. The class may
reuse memory: `conditional` can update and return one object, and `rvs` can fill one array.
Worked
example: [Gibbs](../tutorials/gibbs.md).

## Proposals and coupling objects

The random walk, MALA and the independence kernel are one Metropolis-Hastings kernel,
{class}`telescopic.kernels.MetropolisHastings`, with three proposals. Each proposal draws
$x' \sim q(\cdot \mid x)$ and gives the log acceptance ratio
$\log\pi(x') - \log\pi(x) + \log q(x \mid x') - \log q(x' \mid x)$, and a coupling
object draws the proposals of both chains of a pair. `MetropolisHastings(proposal,
coupling)` raises `ValueError` unless the coupling supports the proposal. The couplings
of {mod}`telescopic.couplings` support these proposals, matched by their exact class, so
that a subclass whose draws differ from its parent's is refused rather than coupled as
its parent:

| Coupling | Proposal | The kernel it gives |
|---|---|---|
| `Reflection()` | `RandomWalkProposal(factor, inverse)`: $x' = x + Bz$ | `RandomWalk` |
| `Maximal()` | `RandomWalkProposal(factor, inverse)` | `RandomWalk(coupling="maximal")` |
| `Reflection()` | `LangevinProposal(factor, inverse)`: $x' = x + B(h/2 + z)$, $h = B^\top\nabla\log\pi(x)$ | `MALA` |
| `Shared()` | `IndependenceProposal(distribution)`: $x' \sim q$ | `Independence` |

Here $B$ is a lower-triangular factor of the proposal covariance $BB^\top$, and `inverse`
is $B^{-1}$. These are the compositions with a published analysis (Jacob, O'Leary &
Atchadé 2020, §4.1, §4.4 and Algorithm 2; O'Leary, Wang & Jacob 2021). A kernel with a
proposal of another kind is written as a kernel of its own, with its own coupling
([Write a custom kernel](custom-kernels.md)).

```{code-cell} python
from telescopic import couplings

cov = np.eye(2)
chol = np.linalg.cholesky(cov)
walk = kernels.RandomWalkProposal(chol, np.linalg.inv(chol))
kernels.MetropolisHastings(walk, couplings.Maximal())
```

## Mixtures

{class}`telescopic.kernels.Mixture` applies at each step one of its `kernels`, chosen by
a uniform with probabilities `weights`. Coupled chains take the same component and its
coupling. The choice never depends on the states, which keeps each chain's moves those
of the mixture (Atchadé & Jacob 2024, §4.2). `tune` tunes the untuned components on one
pilot, and the start of the chains checks that every component works in their
dimension. HMC is a mixture of its trajectories and its meeting step. If a component with
weight $p$ makes a pair meet with probability at least $\varepsilon$ from any two states, as an
independence kernel with bounded weights does, the mixture makes the pair meet with
probability at least $p\,\varepsilon$ at each step.

## Warps

A target whose shape changes from place to place, such as a funnel whose width shrinks
exponentially along one coordinate, a hierarchical model whose effects narrow with their
scale, or a banana curved along a parabola, defeats a kernel
with one covariance: a step that suits the neck is too small for the mouth. A change of
variables $x = T(u)$ that straightens the shape lets the kernel run where the target is
close to Gaussian: in $u$ the target is
$\tilde\pi(u) = \pi(T(u))\,\lvert\det J_T(u)\rvert$. This is the non-centered
parameterization of hierarchical models (Papaspiliopoulos, Roberts & Sköld 2007), and
the map of transport-map MCMC (Parno & Marzouk 2018; Hoffman et al. 2019)
([Fitting the kernel to the target's shape](../concepts/shape.md)).

{class}`telescopic.warps.Pullback` wraps any kernel that evaluates the log-density, and
runs it on $\tilde\pi$; states, estimates and the target's evaluation counts stay in
$x$. It leaves $\pi$ invariant for any warp that is fixed before the run and whose image
holds all the mass of $\pi$ ([Theory](../theory.md#guarantees-and-their-limits)), and
chains that meet in $u$ meet in $x$ bit for bit; a warp that fits badly makes pairs meet
later.

- {class}`telescopic.warps.ExponentialScaleWarp` sets
  $x_j = s_j + e^{\gamma_j (u_c - s_c)} (u_j - s_j)$ for every coordinate $j$ other than the
  driver $c$. Neal's funnel, where $x_j \mid v \sim \mathcal N(0, e^{v})$, becomes a
  Gaussian with $\gamma_j = 1/2$.
- {class}`telescopic.warps.PolynomialShearWarp` adds to each coordinate $x_j$ a quadratic
  $a_{ji} u_i^2 + b_{ji} u_i$ in each of its parents $u_i$, in an acyclic graph; its
  Jacobian determinant is 1. The banana $x_1 \mid x_0 \sim \mathcal N(x_0^2, \sigma^2)$
  becomes a Gaussian.
- {class}`telescopic.warps.GaussianBlockWarp` is for a target whose coordinates other
  than one driver $x_D$ are jointly Gaussian given it, as the effects of a hierarchical
  model are given their scale. Given $x_D = v$, the block $x_R$ has mode $m(v)$ and
  precision $L(v)L(v)^\top$, with $L(v)$ lower triangular, and the warp sets
  $x_D = G(u_D)$ and $x_R = m(x_D) + L(x_D)^{-\top} u_R$, where $G$ maps a standard
  Gaussian to the marginal of $x_D$ by a monotone rational-quadratic spline (Gregory &
  Delbourgo 1982), inverted in closed form (Durkan et al. 2019). It is built from $m$, $L$
  and the log marginal density of $x_D$ at nodes on a grid of $v$, and interpolates
  between them. On such a target, the target in $u$ is the standard Gaussian to within
  the interpolation error, which the detector checks when it builds the warp. Neal's
  funnel is one, with $m(v) = 0$ and $L(v) = e^{-v/2} I$. An entry of $L$ that is zero
  at every node is neither stored nor used. When the precision of the block is sparse
  where the detector starts, as when its effects are independent given its global
  parameters, the detector orders the block by minimum degree so that $L$ stays sparse,
  and keeps that order if the factors stay in its pattern over the whole grid. A step
  then costs in proportion to the entries of $L$ rather than to $r^2$.
- {class}`telescopic.warps.LaplaceBlockWarp` is for a target whose other coordinates are
  close to Gaussian given a few drivers $\theta$, as the effects of a logistic
  regression are given their scales. It sets $\theta = G(u_D)$ and
  $x_R = m(\theta) + L(\theta)^{-\top} u_R$, with the same $m$ and $L$ as above: the mode
  of the block and the factor of its precision there, which is the Laplace approximation
  of the block at $\theta$. $G$ maps one driver at a time through the quantiles of its
  fitted distribution given those before it (the Rosenblatt transform). The warp
  interpolates $m$, $L$ and the marginal of $\theta$ between the nodes of a small grid. One grid
  serves up to four drivers. With `groups`, drivers that interact share a grid and the
  others have one each, so the number of nodes grows in proportion to the number of drivers.
  $m$, $\log L_{ii}$ and $L_{ij}/L_{jj}$ then add up the changes along all of them. With `add_precisions`, $L L^\top$ and
  $L L^\top m$ add up instead, which is exact at the nodes for groups of Gaussian effects that
  share a mean or data and have a scale each, where each axis of the grids moves the scales of
  one group only. The automatic mode takes the sum that fits better.
  The target in $u$ is close to the standard Gaussian where the block is close to Gaussian.
  A poor fit leaves the target of the kernel unchanged and makes pairs meet later. A fit that
  misses part of the mass, such as a second mode, can make pairs meet fast while the chains
  reach that part too rarely for a run to show it.
- {class}`telescopic.warps.BoxWarp` maps $\mathbb R^d$ onto a box, by a softplus for a
  coordinate with one bound and a logistic function for one with two. The `lower` and
  `upper` arguments of {func}`telescopic.sample` wrap the kernel in it
  ([Declared bounds](log-density.md#declared-bounds)).
- Four detectors look for these shapes from gradient evaluations and return a warp, or
  `None`. Call them before the run, on initial or pilot draws or on a mode and its
  negative Hessian, found with random numbers of their own. The estimates are then
  unbiased whatever they return, but for the case of the next point.
  {func}`~telescopic.warps.detect_exponential_warp` and
  {func}`~telescopic.warps.detect_polynomial_shear` probe every coordinate, with about
  $16d$ and $6d$ to $54d$ evaluations, and do not depend on the units of the coordinates.
  {func}`~telescopic.warps.detect_gaussian_block_warp` finds, from $n(2d + 1)$
  evaluations at $n$ points, a block of coordinates that is jointly Gaussian given one
  driver. It then builds the warp on a grid of the driver, from $d$ evaluations for each
  node, and returns `None` where no block is Gaussian to working precision or the
  driver's marginal density exceeds the warp's by more than 1 nat.
  {func}`~telescopic.warps.detect_laplace_block_warp` needs no exact Gaussian. It takes as
  drivers the coordinates that leave the others closest to Gaussian, finds the mode of the
  others at each node of the drivers' grid by Newton's method, and measures the fit with
  1,024 independent draws. It adds drivers, up to three, until 50% of the draws are
  effective, and returns the best warp found. Draws of a fit cannot show mass that the fit
  misses, so the detector also looks elsewhere. It returns `None` where an end of the grid
  leaves mass past it, as for a scale with a tail so long that Newton's method no longer
  finds the block's mode in it, and where the points lead to a second mode of the block or
  of the drivers.
- A Gaussian block warp can keep the chains from mass that lies beyond its grid. Its
  detector therefore returns `None`, with a
  {class}`~telescopic.warnings.ConvergenceWarning`, when more than $10^{-6}$ of the
  driver's mass lies beyond the part of the grid it checked. On the targets measured whose
  block is correlated given the driver, other kernels then gave 95% intervals for the
  driver that covered in at most 10% of runs. The warning names the remedy. Where the
  block's spread became too small for float64, write the model non-centered, with the block
  as a location plus a scale times standard coordinates. Where the driver's support ends,
  as for a scale $\tau > 0$, sample its logarithm or declare the edge with `lower` or
  `upper`.
- After the Gaussian block detector has built a grid, the automatic mode compares the run
  with the driver's marginal on it, and warns when the run misses it
  ([A missed reference marginal](../reference/warnings.md#a-missed-reference-marginal-marginal)).
- `tune` tunes the wrapped kernel in $u$, so the mean and covariance in its report are
  those of $u$.
- Start the chains where the warp makes the target close to Gaussian. On Neal's funnel,
  the default initial distribution of {func}`telescopic.examples.funnel` maps to points
  far out in $u$ wherever $v$ is negative, and the pilot pairs then fail to meet; drawing
  $u$ from a standard Gaussian and mapping it to $x$ works. In 6 dimensions, MALA in $x$
  from the default start stops with an error, because more than 1% of its pilot pairs
  never meet, while the run below chooses its settings and estimates $E[v^2] = 9$.

```{code-cell} python
import numpy as np
from telescopic import Target, examples, kernels, sample
from telescopic.warps import Pullback, detect_exponential_warp

example = examples.funnel(6)
target = Target(example.log_prob, grad=example.grad, vectorize=True)
generators = np.random.default_rng(0).spawn(32)
points = np.array([example.initial.rvs(random_state=g) for g in generators])
warp = detect_exponential_warp(target, points)
print(warp.driver, warp.gamma.round(3))


def start(rng):
    u = rng.standard_normal((1, 6)) * np.r_[3.0, np.ones(5)]
    return warp.u_to_x(u)[0]


result = sample(
    example.log_prob, start, grad=example.grad,
    kernel=Pullback(kernels.MALA(), warp), n_replicates=100, vectorize=True, rng=1,
)
result.estimate(lambda x: x[:, 0] ** 2)
```

A warning about the variance of the variance of $x_j$ can appear here: the variance of
$x_j$ is $E[e^v] = e^{9/2}$, and its estimates are heavy-tailed on any funnel, whatever
the kernel.

## Your own warp

A warp of your own is a subclass of {class}`telescopic.warps.Warp` with the dimension
`ndim` and four methods on batches of points, one per row: the map `u_to_x`, its inverse
`x_to_u`, the log-determinant `log_det_jacobian(u)`, of shape `(n,)`, and
`grad_x_to_grad_u(x, grad_x)`, which turns the gradient of $\log\pi$ into that of
$\log\tilde\pi$,

$$\nabla_u \log\tilde\pi(u) = J_T(u)^\top \nabla_x\log\pi(x)
+ \nabla_u \log\lvert\det J_T(u)\rvert.$$

The example is a hierarchical model of eight group means $y_j$ with known standard
errors $\sigma_j$, whose true means scatter around $\mu$ with standard deviation $\tau$.
With the true means integrated out, $y_j \sim \mathcal N(\mu, \sigma_j^2 + \tau^2)$. The
priors are $\mu \sim \mathcal N(0, 20^2)$ and, on $\tau > 0$, the half-normal of scale 10.
The warp samples $u = (\mu, \log\tau)$. Its Jacobian is diagonal, with entries 1 and
$\tau$, so its log-determinant is $\log\tau = u_1$:

```{code-cell} python
from telescopic.warps import Warp

y = np.array([11.2, 3.1, -4.6, 7.9, 14.8, 1.7, 6.3, -1.4])  # synthetic group means
sigma = np.array([2.0, 1.5, 3.0, 2.5, 2.0, 1.0, 1.5, 3.0])


def log_prob(x):  # x = (mu, tau), one per row; the density is 0 at tau <= 0
    mu, tau = x[:, 0], x[:, 1]
    variance = sigma**2 + tau[:, None] ** 2
    likelihood = -0.5 * np.sum((y - mu[:, None]) ** 2 / variance + np.log(variance), axis=1)
    prior = -0.5 * (mu / 20) ** 2 - 0.5 * (tau / 10) ** 2
    return np.where(tau > 0, likelihood + prior, -np.inf)


def grad(x):
    mu, tau = x[:, 0], x[:, 1]
    variance = sigma**2 + tau[:, None] ** 2
    z = (y - mu[:, None]) / variance
    d_mu = np.sum(z, axis=1) - mu / 20**2
    d_tau = tau * np.sum(z**2 - 1 / variance, axis=1) - tau / 10**2
    return np.column_stack([d_mu, d_tau])


class LogScale(Warp):
    ndim = 2

    def u_to_x(self, u):
        return np.column_stack([u[:, 0], np.exp(u[:, 1])])

    def x_to_u(self, x):
        return np.column_stack([x[:, 0], np.log(x[:, 1])])

    def log_det_jacobian(self, u):
        return u[:, 1].copy()

    def grad_x_to_grad_u(self, x, grad_x):
        return np.column_stack([grad_x[:, 0], grad_x[:, 1] * x[:, 1] + 1])
```

Check it before use. A wrong log-determinant makes the kernel sample another density, and
a wrong inverse starts its steps from other points: either biases the estimates, however
soon the pairs meet.
{func}`telescopic.testing.check_warp` compares the four methods with finite differences at
points $x$ that you give it, here draws of the start used below. With a target, it also
compares the gradient that the kernel will see:

```{code-cell} python
from telescopic.testing import check_warp

warp = LogScale()


def start(rng):  # drawn in u, and mapped to x
    u = rng.normal([[5.0, 2.0]], [[3.0, 0.3]])
    return warp.u_to_x(u)[0]


points = np.array([start(g) for g in np.random.default_rng(0).spawn(10)])
groups = Target(log_prob, grad=grad, vectorize=True)
check_warp(warp, points, target=groups).passed()
```

The report's `message` says what is wrong, by how much and at which point, as for a warp
whose log-determinant was forgotten:

```{code-cell} python
class Forgotten(LogScale):
    def log_det_jacobian(self, u):
        return np.zeros(len(u))


print(check_warp(Forgotten(), points).message)
```

The check cannot tell whether the map reaches the whole support, which you must know: a
map onto $\tau > 1$ passes, and gives estimates for the target restricted to $\tau > 1$.

Then wrap a kernel in the warp. The mixture below tunes both its components in $u$, and
the estimates are those of $x = (\mu, \tau)$:

```{code-cell} python
mixture = kernels.Mixture([kernels.MALA(), kernels.Independence()], [0.8, 0.2])
result = sample(
    log_prob, start, grad=grad, kernel=Pullback(mixture, warp),
    n_replicates=200, vectorize=True, rng=0,
)
result.mean()
```

```{code-cell} python
:tags: [remove-cell]

# The estimates against the posterior means by quadrature on a grid of (mu, log tau).
mus, log_taus = np.linspace(-40, 50, 901), np.linspace(-8, 5, 651)
grid = np.stack(np.meshgrid(mus, log_taus, indexing="ij"), axis=-1).reshape(-1, 2)
grid_x = warp.u_to_x(grid)
weights = np.exp(log_prob(grid_x) + warp.log_det_jacobian(grid) + 20)
exact = weights @ grid_x / weights.sum()
estimate = result.mean()
assert np.all(np.abs(estimate.value - exact) < 4 * estimate.standard_error), (estimate, exact)
assert np.all(estimate.standard_error < 0.1)

# The claims of the text on the check, and a start given as mapped draws.
assert check_warp(warp, points, target=groups).passed()
assert "log_det_jacobian gives 0" in check_warp(Forgotten(), points).message
drawn = telescopic.initial.Empirical(warp.u_to_x(np.random.default_rng(1).normal(2, 0.3, (50, 2))))
assert np.all(drawn.rvs(random_state=np.random.default_rng(2)) > 0)


class AboveOne(LogScale):  # tau = 1 + e^(u_1)
    def u_to_x(self, u):
        return super().u_to_x(u) + [0.0, 1.0]

    def x_to_u(self, x):
        return super().x_to_u(x - [0.0, 1.0])

    def grad_x_to_grad_u(self, x, grad_x):
        return super().grad_x_to_grad_u(x - [0.0, 1.0], grad_x)


assert check_warp(AboveOne(), points[points[:, 1] > 1]).passed()
```

The initial distribution of a run is always one of $x$. To start from a distribution of
$u$, map its draws forward, as `start` does, or give a set of mapped draws,
`telescopic.initial.Empirical(warp.u_to_x(u))`. Where the bounds of the support are the
only difficulty, `lower` and `upper` give a warp without writing one
([Declared bounds](log-density.md#declared-bounds)).

## The automatic mode

`kernel="auto"`, the default, is {class}`telescopic.auto.Auto` with its default
settings. It chooses the kernel and the initial distribution when the sampler tunes,
from the target's gradient at draws of the initial distribution given, tunes the
kernel as described below, and then hands it to the pipeline: the meeting-time pilot
and the choice of `k`. The table lists the possible values of `result.tuning.strategy`. With a gradient,
Auto first considers the applicable warp and mode-based strategies.

| Strategy | When | Kernel | Initial distribution |
|---|---|---|---|
| `random_walk` | the target has no gradient | `RandomWalk` | the one given |
| `warped_block` | in 2 or more dimensions, with no modes given, {func}`~telescopic.warps.detect_gaussian_block_warp` finds every coordinate but one jointly Gaussian given that one | `Pullback` of 0.85 MALA and 0.15 `Independence` | up to 640 warmup states of the tuned kernel |
| `warped_laplace` | otherwise in 2 or more dimensions, with no modes given, the search finds no mode, or one whose Gaussian fits poorly, and {func}`~telescopic.warps.detect_laplace_block_warp` finds the others close to Gaussian given one to three coordinates; or, after a warm-up, a second search finds them close to Gaussian given as many as it takes | `Pullback` of 0.5 MALA and 0.5 `Independence`, with a tenth of `HMC` without the warp where the fit is not close | up to 640 warmup states of the tuned kernel |
| `warped_exponential` | otherwise in 2 or more dimensions, with no modes given, the search finds no mode, or one whose Gaussian fits poorly, and {func}`~telescopic.warps.detect_exponential_warp` finds one funnel and no scale beside it | `Pullback` of 0.85 MALA and 0.15 `Independence`, through the exponential warp | up to 640 warmup states of the tuned kernel |
| `warped_shear` | otherwise in 2 or more dimensions, one mode, and {func}`~telescopic.warps.detect_polynomial_shear` finds a ridge there | `Pullback` of 0.85 MALA and 0.15 `Independence`, through the shear | up to 640 warmup states of the tuned kernel |
| `multimodal` | several modes, or one beside a funnel (below) | 0.55 MALA with the Laplace covariance of the largest mode, 0.45 `Independence` with a `MixtureStudentT` over the modes; beside a funnel, half of the steps through its exponential warp | a Gaussian mixture over the modes, at 1.25 times their Laplace covariances; beside a funnel, up to 640 warmup states |
| `unimodal` | one mode whose Gaussian fits: every warmup chain moves from it, or the Student-$t_4$ proposal fits well | 0.9 MALA with its Laplace covariance, 0.1 `Independence` with a Student-$t_4$ at the mode | a Gaussian at the mode, at 1.3 times its Laplace covariance |
| `pilot` | no warp, and no mode whose Gaussian is the target's shape | 0.68 `HMC`, in trajectories of two lengths, 0.17 MALA and 0.15 `Independence`, tuned from the end of a warm-up of Hamiltonian chains | up to 640 warmup states of the tuned kernel |

The strategy `warped_laplace` is for hierarchical models whose likelihood is not Gaussian,
such as a logistic regression with random effects, and for models with several
scales. It decides by the fit it measures: from independent draws of a fit, with importance
weights $w$, the effective share is $(\sum w)^2 / (n \sum w^2)$, which is 1 for an exact
fit. Auto looks for a Laplace block when the share of the one mode's Gaussian is below 0.5,
or when no mode was found, as in a hierarchical model whose density grows without bound as
a scale goes to 0. It uses the block's warp when its share exceeds both 0.2 and that of the
mode's Gaussian, unless the warp misses mass that this Gaussian has. The mean of $w$
estimates the mass where the draws land. A warp whose mean weight is more than $e$ times
smaller than that of the Gaussian is not used, or more than $e^3$ times smaller where the
Gaussian's share is at most 0.2 and its mean weight is noisy. The notes give the drivers and
the share, or why there is no warp. The share says
nothing about a region that the fit does not reach, such as a mode that the search missed.

A curved ridge with one mode, such as a banana, can take `warped_laplace` too, when the
Gaussian at its mode fits poorly. The shear is tried after it.

An exponential warp describes one funnel. Through it alone, the chains hardly reach another
mode or the neck of a second funnel. So Auto looks for it after the modes and the scales. With
several modes, or one mode beside a funnel's neck, it is used beside the kernel of the modes, in
half of the steps. Where another coordinate scales one that it leaves out, as in a second
funnel, it is used in this way too if the Gaussian at the mode hardly overlaps the target, and
otherwise not. Pairs can then take thousands of steps to meet, where a mode of little mass or the
neck of a deep funnel keeps a chain.

The strategy `pilot` is for a target on which the draws of the initial distribution show
neither a warp nor a mode whose Gaussian is the target's shape. Auto first runs a
warm-up of 16 uncoupled Hamiltonian Monte Carlo chains from these draws, of 320 iterations
with 1 to 32 leapfrog steps each. It costs about 84,000 gradient evaluations. While most of
the chains still climb in log-density at the end, as where the scales of a target differ
much, the number of iterations is doubled, up to 2,560 and 680,000 evaluations. Auto then
looks for a Laplace block again, now from the states of the warm-up and with as many
drivers as make its warp fit better. It uses the block's warp (`warped_laplace`) unless the warp
is a poor one and pairs of `pilot` meet soon. A warp is poor where a settled chain accepts less
than 0.01 of 1,024 independent draws of its fit. It is also poor where it fits a narrow peak
exactly and leaves out the rest of the mass around it, which its own draws cannot show but the
chains of the warm-up can: at least half of its draws are effective, and more than 1 in 16 of the
late states of the chains lie in such a place. Pairs meet soon where 7 in 8 of 16 pairs of the
kernel of `pilot` do within 1,000 gradient evaluations of each chain (of 0.85 MALA and 0.15
`Independence`, where the trajectories of that kernel would be longer than 20 leapfrog steps).
Where the fit of a Laplace block's warp is not close, in this search or the first, adaptive
Metropolis chains in $u$ also fit the mean and variance of each coordinate, and the kernel takes
them if its proposals are then accepted sooner, unless the chains were caught in a place of
little mass. A tenth of the steps are then Hamiltonian ones without the warp, which move a chain
where the warp fits
badly and its own steps are hardly ever accepted. Without such a warp it
uses `pilot`, whose pairs can meet late, and the notes say why there is none. For `pilot`, 32
more Hamiltonian chains run from the last states for 200 iterations, up to four times while
they disagree and each time less, and give its covariance and its independence proposal. The step sizes are
tuned to accept 0.95 of the trajectories and 0.9 of MALA's proposals, so that a chain still
moves where the target is steep. Where that takes more than 128 leapfrog steps, as at an
edge of the support that is not declared, the kernel is 0.85 MALA and 0.15 `Independence`,
tuned on the {term}`tuning pilot`, and a note says so. Where a funnel's neck is too narrow
for any of these steps, a pair can stay in it, and the run then ends with an error that says
the pairs did not meet: reparameterize the target. In one dimension, and with `detect_warps=False`, Auto uses `pilot`
without this search.

Four strategies run no adaptive Metropolis chains, but for the exceptions above and below,
and tune only MALA's step size, by dual averaging on four chains from the fitted initial
distribution. `multimodal` and `unimodal` take the covariance from the Laplace fit, and
`warped_block` and `warped_laplace` take $I$, since their target is close to
$\mathcal N(0, I)$ on the unwarped scale. Their `result.tuning` holds that
covariance as `cov` and its center as `mean`. Its `acceptance`, `rhat`, `n_steps` and
`initial_width` are `None`, so the warnings about disagreeing tuning chains and about a
start far wider than the target do not run. Beside a funnel, `multimodal` also runs the
adaptive Metropolis chains of the kernel through the warp, which its report leaves out. The
report of `pilot` describes its 32
Hamiltonian chains, with no `initial_width`. The other strategies tune on the
{term}`tuning pilot`, as a named kernel does.

Every strategy but `random_walk` then runs 32 warmup chains of the tuned kernel for 25
steps, or of its MALA component alone for `unimodal`. A chain that does not move in the last 19
steps shows that the start reaches places where the kernel's steps are not accepted, such as an
edge of the support. Unless its Student-$t_4$ proposal fits well, `unimodal` then gives way to
the warm-up of `pilot`, and `result.tuning.notes` say so. That costs more where the one mode
has a flat top or heavy tails, 3 to 12 times as many evaluations on most such targets tried,
and far less where the target has several funnels. The other strategies leave such chains out
of the start, with a note, and with a warning where the density at one of them is as high as
at a chain that moved; `multimodal` then starts from the last 20 states of the others ([Warnings of
tuning alone](../reference/warnings.md#warnings-of-tuning-alone)).

The pilot and production pairs start from the fitted initial distribution when Auto fits
one. The random-walk strategy keeps the supplied distribution. In either case,
`result.initial` holds the distribution used. Tuning uses separate random streams from
production, so the unbiasedness conditions apply conditional on the tuned kernel and
initial distribution ([Theory](../theory.md#guarantees-and-their-limits)). On a target
with bounded support, the Gaussian start of the `unimodal` and `multimodal` strategies can
reach where the density is zero; give `lower` and `upper` ([Declared
bounds](log-density.md#declared-bounds)), or, for a support that is not a box, name a
kernel. The modes are those that {func}`~telescopic.tuning.find_modes` reaches by L-BFGS-B
from 32 draws of the initial distribution given up to 8 dimensions, and from 16 in 16
dimensions or more. A basin that holds a tenth of the initial distribution gets none of
these draws with probability 0.03 from 32, and 0.19 from 16. Its mode is then missed,
often without a warning: the pairs meet within the modes found, and the estimates can be
confidently wrong ([Pairs that meet before the chains have explored the whole
target](troubleshooting.md#pairs-that-meet-before-the-chains-have-explored-the-whole-target)).
Give the modes you know, in the target's coordinates, as `Auto(modes=...)`; it keeps them,
adds the ones it finds, and fits a covariance at each from the gradient:

```{code-cell} python
from telescopic.auto import Auto

mixture = examples.mixture()  # modes at -4 and 4
narrow = telescopic.initial.Normal([10.0], [[1.0]])  # every start climbs to 4
for kernel in ("auto", Auto(modes=[[-4.0]])):
    result = telescopic.sample(
        mixture.log_prob, narrow, grad=mixture.grad, kernel=kernel,
        n_replicates=100, vectorize=True, rng=0,
    )
    estimate = result.mean()
    print(result.tuning.strategy, estimate.value.round(2), estimate.standard_error.round(2))
```

The first run finds only the mode at 4. Its estimate of the mean, whose true value is 0,
rests on the few replicates whose independence proposals happened to reach the mode at
$-4$, and the run warns that one replicate holds most of a variance. The second run
covers both modes, and its estimate is close to 0 with a small error bar.

Auto continues to the next applicable strategy when it finds no suitable warp.
It emits an {class}`~telescopic.warnings.InputWarning` when a strategy that it chose cannot be
used, as a warp that maps a draw to a non-finite point. It drops modes whose
curvature is extreme for the spread of the draws in a funnel, with a note, or with a warning
where no warp is then used. If the mode
search is left with no mode and none was given, Auto looks for a warp and then goes on to the
warm-up of `pilot`, with a note too. It warns where it uses the modes it found and most of the
optimizations ended at a point that is not a mode ([Warnings of tuning
alone](../reference/warnings.md#warnings-of-tuning-alone)). With `lower` or `upper`, it
works on the unbounded scale: it maps the modes there, and looks for the warps there, so a
hierarchical model whose scale is declared positive can run through a block warp.

`result.summary()` prints the strategy and tuning notes. When Auto tried a block detector,
the notes include the outcome, the reason for a rejection, and, for a warp it found, the
number of gradient evaluations. `result.n_log_prob` counts production evaluations.
A saved result keeps the strategy and the notes. A sampler that
resumes a run chooses again from its seed, which gives the same kernel; it raises if the kernel's class
differs from the run's, and warns if only its parameters do, or if it is given the run's
tuned kernel with another initial distribution than the fitted one.

`Auto(max_modes=...)` bounds the modes the search keeps, 6 by default. It keeps those of the
largest Laplace mass, warns when it leaves any out, and a note says where they are. It also
leaves out, with a note, a mode whose Laplace mass is below $e^{-(10 + d)}$ of the largest. The
margin of $d$ is there because that mass falls short of the true one for a skewed or
heavy-tailed mode, by about half a nat per dimension for a Cauchy or Student-$t$ density in
many dimensions. Where the largest is too large, as for a mode of little curvature, the mean
importance weight of 500 draws around the mode takes its place. A mode named in
`Auto(modes=...)` is always kept. With several modes no shear and no Laplace
block warp is looked for. Where all modes kept but one have a Laplace mass below $e^{-10}$ of the largest, a
note says so. `Auto(max_modes=1)` then keeps the largest alone and looks for these warps,
which can make the run more efficient. The run can then miss whatever mass the other modes
hold. `Auto(detect_warps=False)` skips the warps, as when a
detected warp fits the target poorly. A kernel named or given starts the pairs from the
initial distribution given.
