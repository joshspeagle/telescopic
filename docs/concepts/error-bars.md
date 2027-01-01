# Error bars from replicates, and what replaces R-hat and ESS

Monte Carlo standard error measures the precision of a numerical estimate. For a
plain coupled estimate, it comes from the variation across independent
{term}`replicates <replicate>`. The pairs' {term}`meeting times <meeting time>` provide
different information about how the underlying chain approaches the target.

## Where the error bar comes from

A run has $R$ replicates. Each is a {term}`pair` of chains with random numbers of its own, so
the replicates are independent, and each returns an estimate $H_r$ of the expectation
$\pi(h)$. Its expected value is exactly $\pi(h)$
([The telescoping correction](telescoping-correction.md)) when the chain converges and the
meeting time has a light enough tail for $h$
([Theory](../theory.md#guarantees-and-their-limits)). The estimate of the run is
their mean $\bar H$, and its error bar is that of a mean of independent values. With
$\hat\sigma$ the standard deviation of the $R$ estimates, the interval at level
$1 - \alpha$ is

$$\bar H \pm t_{R-1,\,1-\alpha/2}\,\frac{\hat\sigma}{\sqrt R},$$

where $t_{R-1,\,1-\alpha/2}$ is the quantile of Student's t with $R - 1$ degrees of
freedom, for an estimate from all $R$ replicates, and $\hat\sigma/\sqrt R$ is the standard error
([Expectations](../guide/estimates.md#expectations)). The interval is valid as $R$ grows
when the estimates have a finite variance, and exact at every $R$ when they are normal
([Theory](../theory.md#guarantees-and-their-limits)). With a gradient and
enough replicates, the estimates take control variates by default; their replicates are
then adjusted by weights fitted on the others, and the error bar is the jackknife's
([The error bar](control-variates.md#the-error-bar)).

The states within each replicate are correlated. Their joint variation contributes
to the variation of $H_r$ across replicates, which $\hat\sigma$ estimates directly.
The [telescoping correction](telescoping-correction.md) addresses initialization
bias under the method's assumptions.

The interval comes from the central limit theorem, so $R$ has to be large enough for the
rare, large replicates to occur. When the estimate is carried by 2% of the replicates, all
with one value, the nominal 95% interval covers in 87% of runs at $R = 100$ and in 95% at
$R = 1000$, by the binomial distribution of their number. An event that occurs in a
share $p$ of the replicates is absent from all $R$ with probability $(1 - p)^R$, which is about
0.37 at $p = 1/R$. So $R$ has to be well above $1/p$ for the error bar to show its effect.

The error bar needs estimates with finite variance. Heavy-tailed meeting times or a
single unusually influential replicate can make it unreliable. The
[warning checks](../reference/warnings.md#warnings) apply different thresholds and
minimum replicate counts to these two cases. Exact
unbiasedness also needs a number of replicates fixed before any result is seen
([How many replicates](../guide/settings.md#how-many-replicates)). A run with `keep`
estimates the means, the variances, the standard deviations and, up to 100 dimensions,
the covariance from every replicate, and the other estimates from the kept ones
([Two sets of replicates](../guide/estimates.md#two-sets-of-replicates)). An interval
then takes its degrees of freedom from the replicates behind its estimate: those of
{meth}`~telescopic.Result.estimate` are the number of kept replicates, less 1.

## What replaces a judgment of convergence

$\hat R$ compares within-chain and between-chain variation. Large values indicate
that the chains disagree. Coupled estimates use the telescoping correction to
address initialization bias, with meeting times and tuning diagnostics providing
information about how the chains explore the target.

- **The meeting times** bound the total variation distance between the law $\pi_k$ of
  the chain after the burn-in and the target. The bound tells how much correction the
  replicates need, which sets their variance and cost
  ([Meeting times and distance to stationarity](meeting-times.md)).
- **The tuning chains.** For strategies that use the adaptive tuning pilot, telescopic
  runs four chains and computes their $\hat R$, and for `pilot` that of 32 Hamiltonian ones. Above $\sqrt 2$ in some coordinate, a warning says that the chains may sit
  in different modes or may not have converged
  ([Disagreeing tuning chains](../reference/warnings.md#disagreeing-tuning-chains-tuning)).
  Their spread against that of the initial distribution's draws gives another warning
  ([A start far wider than the target](../reference/warnings.md#a-start-far-wider-than-the-target-wide)).
  Some strategies of the automatic mode run no such chains
  ([The automatic mode](../guide/kernels.md#the-automatic-mode)).
- **The chains themselves**, for readers who want $\hat R$ and effective sample sizes
  anyway: {meth}`~telescopic.Result.chains` returns the averaged states of each kept
  replicate, one chain per replicate, and {meth}`~telescopic.Result.to_datatree`
  passes them to ArviZ, whose $\hat R$ and effective sample sizes then describe the
  ordinary MCMC chains after a burn-in of $k$, without the correction, and not the error
  of the estimates.

None of these shows that the chains found every mode of the target. Tuning chains that
agree, and pairs that meet quickly, can all sit in one mode, which is the same blind spot
that $\hat R$ has ([Theory](../theory.md#guarantees-and-their-limits),
[When unbiased is not enough](../tutorials/failure-modes.md)).

## Each diagnostic and its counterpart

Each entry gives what the familiar diagnostic answers, its counterpart in telescopic, and
where a result holds that counterpart
([Result and summary fields](../reference/result-fields.md)).

Monte Carlo standard error
: How far the estimate typically falls from its expected value. In telescopic: the
  standard error of the mean of independent replicates. In a result:
  `result.estimate(h).standard_error`, and the summary's `standard_error` column.

Effective sample size
: How many independent draws the correlated draws are worth. In telescopic: the number
  of independent estimates behind the error bar. In a result: `result.n_replicates`, and
  `result.n_kept` for the estimates of the kept replicates.

Autocorrelation time
: How many steps apart two draws are nearly independent, which sets the error bar, the
  burn-in and the thinning. In telescopic: not needed for the error bar; the
  {term}`inefficiency`, the mean cost times the variance of one replicate's estimate, compares
  kernels and settings at equal cost ([Cost](../guide/settings.md#cost)). In a result:
  `result.costs` and `result.estimate(h, control_variates=False).replicates`, and
  `relative_cost` in
  `result.diagnostics()`.

$\hat R$
: Whether chains from different starts agree. In telescopic: not needed for
  unbiasedness; the $\hat R$ of the tuning chains checks the tuning. In a result:
  `result.tuning.rhat`, and the `tuning` warning.

Trace plots and the burn-in
: Whether the chain has forgotten its start by the end of the burn-in. In telescopic:
  the meeting times, and the bound they give on the distance of $\pi_t$ from $\pi$. In a
  result: `result.meeting_times`, `result.tv_bound`, `tv_bound_at_k` in
  `result.diagnostics()`, `plot_meeting_times` and `plot_tv_bound`.

## Reporting results

A reader of a paper needs the estimate, its error and enough of the run to judge both.
Quote:

- each estimate with its standard error, or its interval with the level; quantiles and
  credible intervals are {term}`consistent` estimates without a standard error
  ([Quantiles and credible intervals](../guide/estimates.md#quantiles-and-credible-intervals));
- the number of replicates $R$ behind each estimate, and with `keep` the number of kept
  replicates behind the estimates that come from them;
- the settings $k$, $m$ and the {term}`lag` $L$, with `thin` when it is not 1, and the kernel
  with its parameters;
- the median, 90% and 99% quantiles and the maximum of the meeting times, and the number
  of {term}`censored pairs <censored pair>`, and the bound on the total variation distance at $k$, which says
  how far $\pi_k$ was from $\pi$
  ([Meeting times and distance to stationarity](meeting-times.md#the-bound));
- each warning that the run emitted, and what was done about it;
- that $R$ was fixed before any result was seen. If the run was extended until the error
  bar was small enough, say so. The estimates are then consistent and not exactly unbiased,
  and their intervals are valid in the limit of a small error bar, if the number of replicates
  grows without bound as that limit is approached. If it was extended until the estimate or its
  interval met a condition, the intervals can cover less than their level
  ([Theory](../theory.md#guarantees-and-their-limits)).

The summary of a result prints the estimates of the coordinates' means, $R$, the
settings, the kernel, the meeting times and the warnings
([The summary](../reference/result-fields.md#the-summary)); `result.diagnostics()`
holds the bound at $k$ as `tv_bound_at_k`, `result.kernel` every parameter of the
kernel, and `result.seed` the seed that reproduces the run. Under the conditions of
[Theory](../theory.md#guarantees-and-their-limits), $k$, $m$, the lag and `thin` change the
cost and the variance of the estimates and leave their expected value unchanged. They are
reported so that others can judge the efficiency of the run and repeat it. They do not
support a claim that the burn-in was long enough.
