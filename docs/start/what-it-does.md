# What telescopic does

Use telescopic to estimate an expectation under a target distribution, such as a
posterior mean or the probability that a parameter exceeds a threshold. A finite MCMC
run started away from the target can retain some influence from its starting
distribution. Discarding early draws reduces this initialization bias. A Monte Carlo
standard error measures variability across runs, so it answers a different question.

## Coupled MCMC

telescopic runs two chains in each {term}`replicate`. It draws their moves jointly so
that they can land at exactly the same state and then move together. Each chain still
follows the chosen MCMC transition rule when considered on its own. This joint
construction is a {term}`coupling`.

One chain starts moving $L$ steps before the other. The lag lets the estimator compare
a chain after $t$ steps with a chain after $t-L$ steps. These differences supply a
correction for initialization bias. Once the two states are equal, all subsequent
differences are zero and the correction is complete. [Coupled MCMC](../concepts/two-chains.md)
shows how the chains can meet, and [The telescoping correction](../concepts/telescoping-correction.md)
explains why those differences correct the bias.

## Estimates and Monte Carlo error

Under the [conditions in Theory](../theory.md#guarantees-and-their-limits), a replicate's
estimate of a fixed expectation is unbiased. Run independent replicates to reduce
Monte Carlo error and use their variation to estimate a standard error. The
[confidence intervals](../concepts/error-bars.md) are justified as the number of
replicates grows, under the relevant variance assumptions. A posterior credible
interval describes uncertainty under the posterior, while a Monte Carlo standard
error describes the precision of a numerical estimate.

- **Expectations and probabilities.** Estimate a function of the parameters or a
  probability by averaging its indicator. Fixed histogram bins are another example.
- **Posterior summaries.** Estimate variances and covariances with cross-replicate
  moment estimates. Posterior quantiles and credible intervals converge as the number
  of replicates grows. [Estimate posterior summaries](../guide/estimates.md) covers
  these operations. Each replicate represents the target with points and signed
  weights, so its output calls for weighted summaries.
- **Distance to stationarity.** Meeting times provide estimates of bounds on how far
  the chain's distribution can be from its target at a given time.
  [Meeting times and distance to stationarity](../concepts/meeting-times.md) explains
  what the bounds depend on.

## When meeting is difficult

A meeting records agreement between two states. Two chains can meet in the same
mode while rarely visiting another. Late meetings can make estimates expensive and
variable, and a run can miss regions that its starts and transitions seldom reach.
[Is telescopic right for my problem?](is-it-right.md) covers these trade-offs.
The [Quickstart](quickstart.md) fits a line and shows how to read the resulting
posterior summaries and Monte Carlo standard errors.
