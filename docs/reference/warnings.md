---
file_format: mystnb
kernelspec:
  name: python3
---

# Warnings and errors

telescopic warns when a run's error bars may be unreliable.

```{code-cell} python
:tags: [remove-cell]

import warnings

import telescopic
from telescopic import examples
```

## Warnings

A run emits a
{class}`telescopic.ConvergenceWarning <telescopic.warnings.ConvergenceWarning>` for each
condition below that applies, except `variance`, which is a note, at the time this table gives:

| Warning | Emitted |
|---|---|
| `censored`, `late`, `tail`, `marginal` | when the run ends, about the result of all its {term}`replicates <replicate>` so far |
| `tuning`, `wide` | when the kernel is tuned, before any {term}`pair` runs |
| `slow` | when a pair passes the [threshold](#slow-pairs-slow) in this process, or when the run ends on a pool |

{meth}`telescopic.Result.check`
emits the warnings that apply to any result, and {func}`telescopic.diagnostics.issues`
returns them without warning, as a list of {class}`telescopic.diagnostics.Issue` with
the `kind` named in each heading below and a `message`, which ends with the remedy in a
few words. The list also holds the note
`variance`, which the summary shows and no run warns of. An empty list means only that none of them holds, not that the run is right.
They are heuristics, with thresholds set so that clean Gaussian runs at the default
settings rarely trigger them; the measured rates below show how often they fire
elsewhere.

### Censored pairs (`censored`)

**Trigger:** a pair reached `max_iter` without meeting. Without a cap, the default, every
pair runs until it meets. With `max_iter`, a pair still unmet when $t$ reaches it is
censored. Its {term}`meeting time` is `inf`, and its estimate stops there. The pair stays in
$R$ and in the {term}`signed measure` with the bias correction that it recorded up to the
cap. `result.n_censored` counts these pairs. **Meaning:** the estimates have the bias of one
chain after more than `max_iter - lag` steps
([Theory](../theory.md#a-cap-on-the-iterations)). It is negligible when the chain has
converged by then, which the run cannot establish, since its bounds on the
[distance to stationarity](../guide/meeting-times.md#distance-to-stationarity) can be too
low when pairs are censored. The error bars do not include it. A file saved by version 0.5.0 or
earlier holds no estimate of its censored pairs. A result loaded from it leaves them out, as
does any result merged with it, and the warning then says that they are excluded.
**Remedy:** a new sampler with a larger `max_iter`, or none; a sampler keeps the cap of
its first run. When {term}`censored pairs <censored pair>` started where the target density is zero, the warning
says how many and advises an initial distribution inside the support first: such a pair
may never meet, so a run without a cap could wait forever. When the pairs started from
the automatic mode's fitted initial distribution, it advises `lower` and `upper` or a
kernel named explicitly instead, or only the kernel when the bounds are already given
([The automatic mode](../guide/kernels.md#the-automatic-mode)).

### Late pairs (`late`)

**Trigger:** more than a quarter of the pairs are known to meet after `k + lag`
(`late_fraction` above 0.25). A pair censored before then does not count.
**Meaning:** `k` may be too small, so that many replicates carry bias corrections,
which make the variance high. **Remedy:** a new sampler with a larger `k` and another `rng`
([Settings](../guide/settings.md)). The same `rng` would repeat the replicates from which
the larger `k` was chosen, and the estimates would no longer be unbiased.

### One replicate dominating the variance (`variance`)

**Trigger:** one replicate's squared deviation from the mean exceeds both the sum of the
others' and 160 times their mean, in the estimate of some coordinate's mean or variance:
it holds more than half of the sample variance, and below 161 replicates more than
$160/(R + 159)$ of it, since with few replicates light tails alone often give one
replicate more than half. No share can exceed this below 14 replicates. On Gaussian
targets, the banana and the pump model's Gibbs sampler, at 10 to 100 replicates, it fired
in at most 2 of 400 runs of any one case and number of replicates.
`result.diagnostics()` reports the largest share as `variance_share`, the estimate that
holds it as `variance_share_of`, and the index of the replicate that holds it, which
the note names, as `variance_share_replicate`, whether or not the note appears.
**A note:** the summary shows it, `issues` lists it with `is_note` true, and no run warns of it,
since many right runs show it: on 207 runs of the Stan benchmark with it, 4.8% of the estimates
were more than 2 standard errors off, against 4.2% on the other runs of the same models.
**Meaning:** heavy tails or rare excursions can make the error bars unreliable. The largest
share falls to 0 as $R$ grows when the estimates have a finite variance, so at one $R$ the
note says that a rare, large replicate was drawn. When none was drawn, nothing says so, the
interval is short, and it is then the more likely to miss. A replicate
whose chain is still on its way to the target at `k` does this, as from a start far
wider than the target ([Initial distributions](../guide/initial-distribution.md#choosing-one)),
which the `wide` warning looks for ([A start far wider than the target](#a-start-far-wider-than-the-target-wide)), and so does a
replicate that found a mode that the others missed. **Remedy:** check the initial
distribution, and look for a mode that the other replicates missed, starting with the
one named; its row in the `replicates` of an estimate is its position in
`result.index`. The note looks at the first two moments of each coordinate only;
{func}`telescopic.diagnostics.variance_share` applied to
`result.estimate(h, control_variates=False).replicates` checks a function of your own.

### Heavy-tailed meeting times (`tail`)

**Trigger:** with at least 500 pairs that met, Hill's estimate of the {term}`tail index` of
$\tau - L + 1$ ({func}`telescopic.diagnostics.hill`), from the largest tenth of its
values, is below 2. `result.diagnostics()` reports it as `tail_index` whether or
not the warning fires. Ties among the earliest meeting times can leave the estimate
`nan` and the warning silent, and a heavy tail behind them undetected
({func}`telescopic.diagnostics.hill` gives the rule). The warning
also sees only a tail that shows up in the run: a heavy tail carried by well under one
pair in $R$, as with an independence proposal whose weights are unbounded
([Independence](../guide/kernels.md#independence)), leaves it silent.
Hill's estimate converges to the index of a tail that follows a power, when the share of
values it reads shrinks as $R$ grows. Here that share is fixed at a tenth, and the meeting
times of a kernel that works have a geometric tail, which has no index. For an exponential
tail the estimate tends to $1/(10\,E_1(\ln 10)) \approx 3.1$, with $E_1$ the exponential
integral. Read the number as a comparison with that value. Below 2, the largest tenth spreads
over more than one scale, by a power tail or by a slow second group of pairs, as between two
modes, whose variance is large and can be finite.
**Meaning:** unbiasedness needs moments of the meeting time, and valid error bars need a
finite variance of the estimates ([Theory](../theory.md#guarantees-and-their-limits)).
Meeting times with a polynomial tail can break both. A true tail index below 2 means an
infinite variance of the meeting times, the estimates may have one too, and then their
error bars are not reliable at any number of replicates. The threshold 2 is that of a
bounded function. The estimate of an $h$ whose moments of every order below $p$ are bounded
along the chain, for $p > 2$, has a finite variance if the index is above $2p/(p - 2)$. If
the chain has the tails of Student's t with 5 degrees of freedom, this is $10/3$ for the mean
and 10 for the second moment. These thresholds are for the true index. An estimate of 3.1
is what geometric meeting times give, and does not fall short of $10/3$. An index between 2
and its threshold gives no warning. **Remedy:** look at
the survival function of `plot_meeting_times`, whose tail is straight on its log scale for
geometric meeting times, in two straight pieces for two groups of pairs, and bends all the way
for a power tail; and at the kernel
([What makes meeting times
heavy-tailed](../guide/kernels.md#what-makes-meeting-times-heavy-tailed)).

### Disagreeing tuning chains (`tuning`)

**Trigger:** the chains that tuned the kernel disagree: their Gelman-Rubin $\hat R$
(`result.tuning.rhat`) exceeds $\sqrt 2$ in some coordinate, so their means spread more
widely than the chains themselves, or is NaN in some coordinate, where every chain sat
at one value; the warning names those coordinates. **Meaning:** an $\hat R$ above
$\sqrt 2$ says the chains sit in different modes of the target, or have not converged.
The value is where the variance of the four chains' means equals the variance within them.
$\hat R$ is made for independent, long chains, and these four adapt one shared covariance.
Chains that sample the target exceed $\sqrt 2$ in 5% of cases when each is worth 2.6
independent draws, so silence allows a pilot that has barely converged, which can cost speed
and leaves the estimates unbiased. On {func}`~telescopic.examples.pumps`, from its
default start, the warning fired in 17 of 20 runs, all with a right estimate.
Several modes can make some pairs take very long to meet, and pairs that never leave one mode
miss the others. A NaN says the pilot never moved in that coordinate, so the tuned
kernel's variance there is about $10^{-10}$ and its chains barely move in it either; this
happens where float64 cannot resolve the target's scale at the coordinate's values, such
as a scale of $10^3$ at $2^{70}$, where floats are $2^{18}$ apart. **Remedy:** for several
modes, unless the initial distribution already covers every mode, one that does ([Initial
distributions](../guide/initial-distribution.md#choosing-one)); for a NaN, a target
written in coordinates centered near 0, or the kernel's parameters given instead of tuned
([Kernels](../guide/kernels.md)). Chains that agree can still all sit in one mode, and the
warning is then silent ([Tuning](../guide/kernels.md#tuning)). Where a strategy of the
automatic mode runs no tuning chains, there is no such warning ([The automatic
mode](../guide/kernels.md#the-automatic-mode)).

### A start far wider than the target (`wide`)

**Trigger:** the tuning pilot's initial width, `result.tuning.initial_width`, how many
times wider than the target the initial distribution is
({attr}`telescopic.tuning.PilotRun.initial_width` defines it), exceeds 30. It costs no
evaluation of the target. The warning is emitted whenever tuning runs, from
{meth}`~telescopic.CoupledSampler.tune`, {meth}`~telescopic.CoupledSampler.meeting_times`
or the first {meth}`~telescopic.CoupledSampler.run`. {func}`telescopic.diagnostics.issues`
and {meth}`telescopic.Result.check` list it unless the run's `k` is larger than the `k`
that the meeting-time pilot's rule gave when the run's settings were fixed, or no such
pilot had run then: a larger `k` is its remedy. A kernel given with every parameter has
no tuning pilot, nor do some strategies of the automatic mode
([The automatic mode](../guide/kernels.md#the-automatic-mode)): the warning is then
silent. **Meaning:** the
automatic `k`, the 99% quantile of the pilot's meeting times, leaves about one pair in a
hundred meeting while its chain is still on its way to the target; from a start this
wide, those replicates can dominate the variance of the estimates
([Initial distributions](../guide/initial-distribution.md#choosing-one)). **Remedy:**
first a narrower initial distribution; failing that, a larger `k` given by hand; a
confirmation round of pilot pairs at lag `k` is an option, which does not always raise
`k` ([A start far wider than the target](../guide/settings.md#a-start-far-wider-than-the-target)).
A geometric mean reads a start that is far too wide in only a few of many coordinates
as moderately wide, and the warning can then stay silent; a start offset from the
target but no wider does not trigger it either.

### Slow pairs (`slow`)

**Trigger:** a pair still unmet after $\max(10^4, 10 \max(L, m))$ iterations; the
sampler names the replicate in one warning per run. **Meaning:** the meeting times may be
heavy-tailed, and the run waits for that pair: a first Ctrl-C starts no new replicate
but lets the pairs in progress finish, this one too, and a second stops the run without
a result ([Parallel runs](../guide/parallel.md#interrupting-a-run)). **Remedy:** look at the
kernel and the initial distribution. In the {term}`meeting-time pilot`, whose own cap is on
[Settings](../guide/settings.md#the-automatic-pipeline), the threshold is $10^4$.

### A missed reference marginal (`marginal`)

**Trigger:** the tuning report holds a reference marginal of one coordinate,
`result.tuning.marginal`, a tuple `(D, q, p)`: the coordinate's index, quantiles $q_k$ and
their probabilities $p_k = P(x_D < q_k)$ under the reference. The automatic mode sets it
to the Gaussian block detector's marginal of the driver whenever the detector grew its
grid, whether it then accepted the warp or not ([Warps](../guide/kernels.md#warps)),
unless the grid ends at the edge of the driver's support, where the mass up to the edge is
not known; a kernel given directly has none, and the warning is then silent. It fires when
the run's plain estimate of $P(x_D < q_k)$, without control variates, lies farther from
$p_k$ for some $k$ than the cutoff of the $t$ distribution with $R - 1$ degrees of freedom
whose two-sided tail is $2\Phi(-4) \approx 6.3 \times 10^{-5}$, the same $t$ distribution
that the estimates' intervals use: 4.38 standard errors at $R = 50$. When the $R$
replicates' estimates are all 0, whose standard error is 0, it fires when $(1 - p_k)^R$ is
below that tail; when they are all 1, when $p_k^R$ is. These are upper bounds on the
chance of that outcome for a correct run whose replicates' estimates lie in $[0, 1]$, as they
do when every pair meets by `k + lag`. An estimate in $[0, 1]$ of mean $p_k$ is positive with
probability at least $p_k$. Rare replicates with large corrections make the outcome more
likely, and a run without them has missed the region all the same. A run
of all-0 replicates can therefore fire at $p_k = 0.5$ only from $R = 14$, at 0.25 from
$R = 34$ and at 0.05 from $R = 189$. The warning names the coordinate, each quantile that
misses, its reference probability and the run's estimate. It costs no evaluation of the
target. **Meaning:** the run likely missed part of the coordinate's distribution, as when
no replicate reached a region of the target; the error bars of an estimate cannot show
such a miss. **Remedy:** look for the region that the replicates did not reach, and at the
kernel and the initial distribution ([Kernels](../guide/kernels.md), [Initial
distributions](../guide/initial-distribution.md#choosing-one)).

### Warnings of tuning alone

Tuning also emits these, a `ConvergenceWarning` each, which
{meth}`~telescopic.Result.check` and {func}`telescopic.diagnostics.issues` do not list:

- **Warmup chains that did not move.** Some of the 32 warmup chains of the automatic mode
  did not move in their last 19 steps, and the fitted initial distribution leaves them
  out. The tuned step is far too large where they sit, and the density there is as high as
  where some of the others move. If that region holds mass, the kernel rarely visits it and
  the error bars are too small.
  **Remedy:** the same estimate from another kernel, such as `kernel="rwmh"`, or from the
  model written in other coordinates.
- **A mode fitted far too wide.** The automatic mode found several modes, and around one of
  them the density is far narrower than its curvature at the maximum says, as for
  $\exp(-x^4)$ with a small quadratic term. The proposals there are almost never accepted,
  so the run can miss the mass of that mode. **Remedy:** a kernel and an initial distribution
  that cover it, such as `Independence` with a mixture of your own.
- **A funnel's neck was found and no warp is used.** The automatic mode dropped a mode of
  extreme curvature in a funnel's neck and runs without a warp, as with
  `Auto(detect_warps=False)`, with modes given, or where the warp
  cannot be used. Its chains can miss the neck's mass. **Remedy:** let it look for warps, or
  give a {class}`~telescopic.kernels.Pullback` of your own.
- **Most optimizations ended at no mode.** The automatic mode relies on the modes that it found,
  and more than half of the optimizations that looked for them ended at a point that is not a mode,
  away from all of them, as in the neck of a funnel. A part of the target may be missing. Where a warp
  or a warm-up serves in place of the modes, or fewer ended so, a note says it. **Remedy:** the
  modes that you know, as `Auto(modes=...)`, or the same estimate from another kernel.
- **A step size that collapsed.** The step size of MALA or HMC ended below 0.05 of the one
  that its tuning started from. HMC rejects a whole trajectory that crosses the edge of
  the support, so at an undeclared edge its step falls until few trajectories reach it,
  and each iteration takes many leapfrog steps. **Remedy:** declare the edge with `lower`
  and `upper` ([Declared bounds](../guide/log-density.md#declared-bounds)); without an
  edge, check the gradient and the kernel's `cov`.
- **Tuning chains that still widen.** The tuning chains, run in rounds from a start far
  narrower than the target
  ([The automatic pipeline](../guide/settings.md#the-automatic-pipeline)), still widened
  more than 10 times in the fourth. **Remedy:** draws as wide as the target, and a check
  that the target is proper.

## A run that warns

Running the banana target from its wide default start with `k`, `lag` and `m` set by hand triggers a warning and a note:

```{code-cell} python
banana = examples.banana()
short = telescopic.sample(
    banana.log_prob, banana.initial, vectorize=True, k=200, lag=200, m=2000, rng=0
)
```

```{code-cell} python
[issue.kind for issue in telescopic.diagnostics.issues(short)]
```

```{code-cell} python
:tags: [remove-cell]

# The claims of the next paragraph.
assert [issue.kind for issue in telescopic.diagnostics.issues(short)] == ["late", "variance"]
```

The warning says that `k` may be too small: more than a quarter of the pairs met after
`k + lag`. The note says that one replicate holds more than half of the variance of an estimate.

## Measured rates

Repeated runs measured how often each warning fires. All used vectorized
log-densities, and the first two targets `sample()`'s default settings:

- {func}`telescopic.examples.gaussian` in 10 dimensions, from $\mathcal N(0, 4I)$: no
  warning in 100 runs at $R = 100$ and 50 runs at $R = 500$.
- The banana ({func}`telescopic.examples.banana`) from $U[-5, 5]^2$: at $R = 100$, one
  replicate held more than half of the variance of an estimate in 37 of 200 runs.
  This count uses the historical half-variance threshold. For $E[x_0^2]$, the 95%
  intervals covered the truth in 95% of those runs and 97% of the other runs. At
  $R = 500$, the `variance` condition held in 4 of 50 runs and the tail warning in 14.
- The `wide` warning, over 200 tuning seeds of each case, with the random walk's
  tuning pilot. From the default starts of {func}`~telescopic.examples.gaussian` in 1,
  2, 10 and 50 dimensions, {func}`~telescopic.examples.banana`,
  {func}`~telescopic.examples.mixture`, {func}`~telescopic.examples.funnel` and
  {func}`~telescopic.examples.pumps`, and from the [Quickstart](../start/quickstart.md)'s
  start ten times wider than the line fit's posterior, it fired in none of 1,800 runs,
  whose largest initial width was 14.1 (the pump model). From starts
  $\mathcal N(\mu, w^2\Sigma)$, with the exact mean $\mu$ and covariance $\Sigma$ of the
  Gaussians in 1, 10 and 50 dimensions with correlation 0.9, the line fit and the
  banana, it fired in none of 1,000 runs at $w = 10$, whose largest width was 21.5, and in
  887 of 1,000 at $w = 100$: in every run on the four targets other than the banana, and in
  87 of 200 on the banana, whose tuning chains often had not converged, so that their
  spread was itself wide. The `tuning` warning fired in 112 of the 113 runs that the
  `wide` warning missed. The threshold of 30 was chosen from these runs and then
  checked on new seeds: on 500 runs each of the cases whose width had passed 10, it fired
  in none from the pump model's and the line fit's default starts and from the 10-fold
  starts of the Gaussians and the line fit, and in 1 of 500 from the banana's 10-fold
  start, whose width there reached 38.3; on 200 runs of each 100-fold start, in every
  run off the banana and in 69 of 200 on it, where the `tuning` warning fired in all but
  one of the others. These runs used telescopic at commit 2707eb9 and NumPy 2.5.3, on the
  machine below.
- The bimodal mixture of Jacob, O'Leary & Atchadé (2020, §5.1),
  {func}`telescopic.examples.mixture`, from $\mathcal N(10, 1)$, with a random walk of
  proposal variance 1, `k = 50`, `m = 500`, `lag = 1` and $R = 1000$: the 95% intervals
  of $P(x > 3)$ missed the truth in 33 of 50 runs, none of which warned. The 17 runs whose
  replicates found the other mode met the `variance` condition and their intervals
  covered the truth.
- The mixture $0.7\,\mathcal N(-6e_1, I) + 0.3\,\mathcal N(6e_1, I)$ in 10 and 32
  dimensions, from $\mathcal N(0, 100I)$, with
  `kernel=Mixture([RandomWalk(), Independence()], [0.8, 0.2])` tuned automatically and
  $R = 400$: the estimate of $P(x_0 < 0)$ lay more than 5 standard errors from 0.7 in 14
  of 20 runs in 10 dimensions and 18 of 20 in 32. Over these runs and others on the same
  target, with modes 24 apart or other seeds, the tuning warning fired on none of the 191
  runs whose estimate was wrong, only on runs whose estimate was right.
- The `marginal` warning, on 2,200 runs of `sample(..., 50)` with the automatic mode, on
  hierarchical normal-means models in 10 dimensions, centered and non-centered, with a
  half-normal prior on the scale $\tau$ and with that prior times $\tau^{-0.9}$, and on
  Neal's funnel ({func}`~telescopic.examples.funnel`) in 4 and 10 dimensions. On the
  centered model with the $\tau^{-0.9}$ factor, where the detector refused the warp for the
  mass past its grid and every fallback missed the left tail of $\log\tau$, it fired in
  200 of 200 runs, from replicates that were all 0. On the 1,998 runs that used the
  Gaussian block warp, it fired once, at 4.7 standard errors from a reference within
  $2 \times 10^{-5}$ of the exact marginal. The two runs elsewhere that fell back to
  another strategy missed the exact marginal by 7.7 and 5.9 standard errors, and both
  fired. The reference was within $5.1 \times 10^{-5}$ in probability of the exact
  marginal by quadrature where the warp was accepted, and within 0.0018 where it was
  refused for mass. These runs used telescopic at commit d505432 and NumPy 2.5.3, on the
  machine below.

Setup of these runs: telescopic at commit d014ac1, Python 3.13.18, NumPy 2.5.4 and SciPy
1.18.1, `OMP_NUM_THREADS=1`, on an Intel Xeon processor at 2.10 GHz with 4 logical cores.

## A run that never left one mode

The last two cases show the limit of every diagnostic here: a run whose pairs all met in
one mode cannot be detected from its own output, since nothing in its meeting times or
estimates shows the mode that no replicate visited. The remedy is an initial
distribution that covers every mode ([Initial distributions](../guide/initial-distribution.md#choosing-one)),
and a kernel that reaches every mode from it, which an automatically tuned
{class}`~telescopic.kernels.Independence` proposal may not
([Independence](../guide/kernels.md#independence)).
[When unbiased is not enough](../tutorials/failure-modes.md) works through such runs and
shows two checks that help, and a case where runs with different seeds all agree on a
wrong estimate.

## Warning classes

{class}`telescopic.TelescopicWarning <telescopic.warnings.TelescopicWarning>`, a subclass
of `UserWarning`, is the base class of telescopic's warnings. A
{class}`telescopic.ConvergenceWarning <telescopic.warnings.ConvergenceWarning>` says that
a result may be unreliable: the conditions above, and, among others, the Gaussian block
detector refusing a warp for the mass beyond its checked grid
([Warps](../guide/kernels.md#warps)). An
{class}`telescopic.InputWarning <telescopic.warnings.InputWarning>` says that an input is
legal but questionable: replicates or pilot pairs whose initial draws have zero target
density, gradients taken as 0 because they were not finite where the log-density is
([Special values](../guide/log-density.md#special-values)), a gradient that disagrees with differences of
the log-density when a sampler is built, or with its changes along a line, a `log_prob` and a
`log_prob_and_grad` that differ by more than a constant, or a check that could compare nothing
([Checking the gradient](../guide/log-density.md#checking-the-gradient)), a run that, with its
first estimates, would take more than 1 GB ([Settings](../guide/settings.md#memory-and-thinning)),
a resumed result whose kernel, given or tuned again, or whose fitted initial
distribution, differs from the result's
([Continuing a run](../guide/save-load-merge.md#continuing-a-run)), the automatic mode
falling back from a strategy that failed
([The automatic mode](../guide/kernels.md#the-automatic-mode)), and control variates
that cannot be used by {func}`~telescopic.control_variates.control_variate_estimate`,
which returns the plain estimate, that it takes although the check of the gradient failed,
that meet a gradient that is not finite at an atom,
or that leave some replicates unadjusted
([Control variates](../guide/estimates.md#control-variates)).
Each warning points at the line of your code that called telescopic.

The filters of the `warnings` module select them by class:
`warnings.simplefilter("ignore", telescopic.InputWarning)` silences the input warnings,
and `"error"` turns warnings into exceptions. Under such a filter, `sample` or `run`
raises at its first warning instead of returning its result:

```{code-cell} python
:tags: [wrap-output]

with warnings.catch_warnings():
    warnings.simplefilter("error", telescopic.ConvergenceWarning)
    try:
        telescopic.sample(
            banana.log_prob, banana.initial, vectorize=True, k=200, lag=200, m=2000, rng=0
        )
    except telescopic.ConvergenceWarning as error:
        print("raised:", error)
```

`check(strict=True)` raises a `RuntimeError` that lists every warning that applies, and leaves the
result in hand:

```{code-cell} python
:tags: [wrap-output]

try:
    short.check(strict=True)
except RuntimeError as error:
    print(error)
```
