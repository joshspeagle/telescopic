---
file_format: mystnb
kernelspec:
  name: python3
---

# Result and summary fields

```{code-cell} python
:tags: [remove-cell]

import telescopic
from telescopic import examples

gaussian = examples.gaussian(2)
result = telescopic.sample(
    gaussian.log_prob, gaussian.initial, 1000, vectorize=True, rng=11
)
```

## What a result holds

```{diagram} result
The attributes of a {class}`telescopic.Result` in four groups, with arrows to the
methods that read its signed measures and its meeting times; `tv_bound` counts a
censored pair as meeting at `max_iter` + 1.
```

| Attribute | Content |
|---|---|
| `n_replicates`, `n_censored` | $R$, the number of {term}`replicates <replicate>` in the estimates, and the number of them whose {term}`pairs <pair>` were censored at `max_iter` ([Censored pairs](warnings.md#censored-pairs-censored)) |
| `k`, `m`, `lag`, `thin`, `max_iter` | the settings of the run ([Settings](../guide/settings.md)) |
| `names`, `ndim` | the parameter names and the dimension $d$ |
| `measure` | the replicates' {term}`signed measures <signed measure>` |
| `index`, `meeting_times`, `costs` | for every replicate, censored ones included: its index, its {term}`meeting time` (`inf` if censored) and its kernel applications |
| `n_log_prob`, `n_grad`, `wall_time` | the evaluations of the log-density and of its gradient, and the seconds, of the replicates, without tuning, the {term}`meeting-time pilot`, the [checks of the gradient](../guide/log-density.md#checking-the-gradient), the 20 evaluations by which a [continued run](../guide/save-load-merge.md#continuing-a-run) recognizes its target, and the evaluations of the control variates at the atoms |
| `n_grad_zeroed` | the gradients of the replicates taken as 0 because they were not finite where the log-density is; where it is positive, the estimates take no control variates |
| `n_outside_support` | the log-densities of the replicates that were `-inf`, at the starts and the proposals, or [a finite penalty in its place](../guide/log-density.md#special-values); where it is positive, the estimates take no control variates |
| `configuration` | what the run used and who chose it, in words, a {class}`telescopic.Configuration` ([The configuration](#the-configuration)) |
| `line_check` | what the check of the gradient along lines found before the run, a {class}`telescopic.diagnostics.LineCheck`, `None` where it did not run, as with too few replicates for control variates ([Control variates](../guide/estimates.md#control-variates)) |
| `kernel`, `initial` | the frozen kernel and the initial distribution |
| `tuning`, `pilot` | the report of the tuning chains, and the meeting times of the lag-1 pilot pairs that chose `k`; `None` when not run. The report's `marginal`, when set, is the reference marginal of one coordinate that the [`marginal` warning](warnings.md#a-missed-reference-marginal-marginal) checks the run against |
| `seed` | the root `numpy.random.SeedSequence`, which reproduces the run |
| `interrupted` | whether a requested replicate never ran ([Parallel runs](../guide/parallel.md#interrupting-a-run)) |
| `keep`, `n_kept` | the run's `keep`, `None` when every replicate stored its signed measure, and the number of kept replicates, which `measure`, the quantiles, the histograms, `estimate`, `chains()` and `to_datatree()` read ([Keeping a subset](../guide/settings.md#keeping-a-subset)) |
| `abandoned` | the replicates that stopped while they ran, or may have, and that have not run since: after an error, a broken pool or, in a loaded checkpoint, a killed process ([Continuing after an error](../guide/save-load-merge.md#continuing-after-an-error)) |

## The summary

{meth}`telescopic.Result.summary` returns a {class}`telescopic.Summary`. It shows a table
with one row per parameter, then [the configuration](#the-configuration) of the run, its
diagnostics and the warnings and notes that apply, one per line. A notebook shows it in HTML, as here; `print` gives it as text,
whose lines below the table are wrapped at 80 characters:

```{code-cell} python
summary = result.summary()
summary
```

The columns of the table:

- `mean`: the average of the replicates' estimates of the parameter's mean, with
  control variates where they apply
  ([Control variates](../guide/estimates.md#control-variates)), which is
  {term}`unbiased`; `standard_error`: its Monte Carlo error, valid as the number of replicates
  grows, however short each run.
- `std`: $\sqrt{\max(0, \widehat{\mathrm{Var}})}$, from the unbiased estimate of the
  variance; {term}`consistent`, not unbiased.
- `q16`, `q50` and `q84`: the 16%, 50% and 84% quantiles of the pooled signed measures;
  consistent, not unbiased.

The mean prints to two significant digits of its standard error and the quantiles to two
of the standard deviation, with 6 significant digits at least and 15 at most;
`summary.table` keeps every digit.

The lines below it:

- the entries of [the configuration](#the-configuration);
- with `keep`, which replicates each column comes from: the mean, its standard error and
  the standard deviation from all $R$, and the quantiles from the kept replicates, or
  "no kept replicate" when there is none, with the quantile columns then `nan`
  ([Keeping a subset](../guide/settings.md#keeping-a-subset));
- the median, the 90% and 99% quantiles and the maximum of the meeting times of every
  pair, where {term}`censored pairs <censored pair>` sort above every pair that met, and a quantile that falls
  on one shows as `>` and the cap, such as `> 12` for `max_iter=12`; when 500
  pairs or more met, the {term}`tail index` of their meeting times
  ([`tail`](warnings.md#heavy-tailed-meeting-times-tail)); and the number of censored
  pairs ([`censored`](warnings.md#censored-pairs-censored));
- the mean cost of a replicate in kernel applications and in seconds, and the
  {term}`relative cost`, the mean cost over $m - k + 1$ ([Settings](../guide/settings.md#cost));
- the fraction of pairs known to meet after `k + lag`, with a one-sided 95% upper bound
  that counts every censored pair as late. Only replicates that meet after `k + lag`
  carry a bias correction. With `lag = k` the fraction is close to the bound on the total variation distance at `k`
  ([Distance to stationarity](../guide/meeting-times.md#distance-to-stationarity));
- the largest share of one replicate in the variance of the estimate of a coordinate's
  mean or variance, and that estimate
  ([`variance`](warnings.md#one-replicate-dominating-the-variance-variance));
- for an interrupted run, that its estimates are consistent but not exactly unbiased
  ([Interrupting a run](../guide/parallel.md#interrupting-a-run)); while `abandoned` is not
  empty, that the estimates may leave out replicates selected for long
  meeting times, in its place
  ([Continuing after an error](../guide/save-load-merge.md#continuing-after-an-error));
- each warning and note that applies ([Warnings](warnings.md#warnings)).

`summary.table` holds the columns as arrays, and `summary.footer` the rest as a
dictionary, with `keep`, `n_kept` and `abandoned`, the number of abandoned replicates,
`configuration`, `kernel` with every digit of its parameters, `warnings` and `notes`, the
messages of each, and
`strategy` and `auto_notes`, the automatic mode's strategy and notes (`None` and an
empty list for a kernel it did not choose). {meth}`telescopic.Summary.to_dict` converts both to Python numbers, and
{meth}`telescopic.Summary.to_pandas` returns the table as a `pandas.DataFrame` indexed by
parameter name (it needs the `pandas` extra):

```{code-cell} python
summary.to_dict()["parameters"]["x0"]
```

## The configuration

`result.configuration` says what the run used and who chose it. It is a dictionary of
texts, which prints one entry per line:

```{code-cell} python
result.configuration
```

- `run`: the number of {term}`replicates <replicate>`, the dimension, the seed, and the versions
  of telescopic and NumPy that began the run.
- `settings`: `k`, `m`, `lag`, `thin`, `max_iter`, and `keep` where it is given
  ([Settings](../guide/settings.md)). In brackets stands whether each was given, tuned on
  pilot pairs, derived from `k`, or left at its default.
- `gradient`: where the gradient came from, passed or
  [from JAX or torch](../guide/log-density.md#automatic-gradients), or why there is none, and what each of
  [its checks](../guide/log-density.md#checking-the-gradient) covered and found. "No jump and no
  error found along 16 lines" is a statement about those lines. A jump elsewhere is possible.
  The ends of the lines are draws of the initial distribution that the replicates start from.
  Lines "too rough to tell" stayed uncertain by more than 0.01 nats.
  With too few replicates for control variates it says that the lines were not checked.
- `kernel`: the kernel as run, with its {term}`warp` if it has one. Floats show to 4
  significant figures, and `result.kernel` keeps every digit.
- `auto`: for a kernel that the automatic mode chose, its strategy and its notes, which name
  its fallbacks and count its evaluations of the target
  ([The automatic mode](../guide/kernels.md#the-automatic-mode)).
- `initial`: the class of the initial distribution, which the automatic mode may have fitted.
- `estimates`: whether `mean`, `estimate` and `summary` take
  [control variates](../guide/estimates.md#control-variates), or why their estimates are plain.
  With control variates it gives the factors by which they divide the plain standard errors of
  the means, from the smallest over the coordinates to the largest. Where they increase one, it
  gives the largest increase, in percent, and the largest factor. The smaller standard errors
  rest on the density having no jump, which the check supports and cannot prove. With `keep`
  it says that `mean` and `summary` take none, and what `estimate` does.

`sampler.configuration` gives the same before the first replicate, once
{meth}`~telescopic.CoupledSampler.plan` or a run has fixed the settings, and `None` until then.
A resumed or merged run keeps the choices and the versions of the run that began it. Its
gradient and estimates entries follow the check of the part that found a jump or an error,
or say that one part checked no gradient. After `resume` with `grad=False`, the estimates
entry says that one part had no gradient. A file of version 0.5.0 or earlier does not hold
them. Its gradient is "not recorded", and nothing stands in brackets after the settings.

## The diagnostics of a run

{meth}`telescopic.Result.diagnostics` returns the diagnostics that the summary prints, as
a dictionary; [The summary](#the-summary) defines each line of the summary.

```{code-cell} python
result.diagnostics()
```

```{code-cell} python
:tags: [remove-cell]

# The claims of the next paragraph.
values = result.diagnostics()
assert set(values) == {
    "meeting_time_50", "meeting_time_90", "meeting_time_99", "meeting_time_max",
    "censored", "tail_index", "late_fraction", "late_fraction_upper", "tv_bound_at_k",
    "variance_share", "variance_share_of", "variance_share_replicate", "mean_cost",
    "seconds_per_replicate", "relative_cost",
}
assert result.lag == result.k
assert abs(values["late_fraction"] - values["tv_bound_at_k"]) < 0.01
```

- `meeting_time_50`, `meeting_time_90`, `meeting_time_99`, `meeting_time_max` and
  `censored`: the quantiles of the meeting times of every pair, each an observed meeting
  time from the sorted values, where censored pairs sort above every pair that met, and
  the number of censored pairs. A quantile that falls on a censored pair is `inf`.
- `tail_index`: Hill's estimate, from the largest tenth of the values, of the tail index of
  $\tau - L + 1$, the power $\alpha$ at which the probability of a value above $t$ falls as
  $t^{-\alpha}$; `nan` when fewer than 500 pairs met or behind ties. Geometric meeting times have no
  such power and read about 3 or more, so compare the value with 2 alone
  ([`tail`](warnings.md#heavy-tailed-meeting-times-tail)).
- `late_fraction` and `late_fraction_upper`: the fraction of pairs known to meet
  after `k + lag`, where a censored pair counts as meeting just after its cap, and its
  one-sided 95% Clopper-Pearson upper bound, an exact binomial confidence bound, which
  counts every censored pair as late and stays informative when the fraction is 0. The
  fraction is the leading term of `tv_bound_at_k`, the TV bound at $k$, and with
  `lag = k` the two are close.
- `variance_share`, `variance_share_of` and `variance_share_replicate`: the largest share
  of one replicate in the variance of the estimate of a coordinate's mean or variance,
  with each replicate's second moments taken about the mean estimate, that estimate,
  such as `"the variance of x1"`, and the index of that replicate; `nan`, `None` and
  `None` below 2 replicates
  ([`variance`](warnings.md#one-replicate-dominating-the-variance-variance)).
- `mean_cost`, `seconds_per_replicate` and `relative_cost`: the cost of a replicate
  ([Settings](../guide/settings.md#cost)).
