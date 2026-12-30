# Proofs

Lean 4 proofs of the mathematics that telescopic relies on. Work on the Python package does
not need Lean, and the package does not ship this folder.

| File | What it holds |
|---|---|
| [`STATEMENTS.md`](STATEMENTS.md) | the definitions and the documented results, each in words and then in Lean |
| `Telescopic/` | the Lean sources, one folder per subject |
| `Audit.lean` | fails on an unfinished proof, an added axiom or a file outside the build |
| `Statements.lean` | writes `STATEMENTS.md`, and reports a result whose words or Lean version changed alone |

## Build

With [elan](https://github.com/leanprover/elan) installed, in this folder:

```bash
lake exe cache get              # the compiled Mathlib, several gigabytes
lake build
lake lean Audit.lean
lake lean Statements.lean
```

The docstring of a result is its statement in words. After changing a result, make the
docstring say what its Lean version says, then write the record again with
`ACCEPT=1 lake lean Statements.lean`. CI runs the commands above when the folder changes.
Whether the words agree with the Lean version is for the reader to check.

## When the code changes

Compare the new code with the words of its definition in `STATEMENTS.md`. When they no longer
agree, change the proofs in the same pull request, or say in its description which results no
longer cover the code.

| Code | Definition | What the definition takes the code to do |
|---|---|---|
| `estimators.averaging_times` | `averagingTimes` | returns `k`, `k + thin`, and so on up to `m` |
| `estimators.correction_coefficients` | `codeCount` | computes the count by this formula, before dividing by $\lvert S \rvert$ |
| `engine._Start` | `IsReplicate` | draws $X_0$ and $Y_0$ from the initial distribution |
| `engine._Batch.advance` | `laneStep`, `meetingTime` | moves $X$ alone before the lag, then an unmet pair by `coupled_step` and a met pair as one chain; $\tau$ is the first $t \ge L$ with equal states |
| `engine._Batch._record` | `estimate` | gives $X_t$ the weight $1/\lvert S \rvert$ for $t \in S$, and $X_t$ and $Y_{t-L}$ the weights $c_t$ and $-c_t$ for $L \le t < \tau$ |
| `engine.Replicates.cost` | `cost_eq` | returns $\max(\tau, m) + \tau - L$ for a pair that met |
| `Kernel.coupled_step` | `IsCoupling` | moves each chain of an unmet pair by the law of `step` |

## The estimator

The notation is that of [Theory](../docs/theory.md). $X_t$ and $Y_t$ are the two chains, $L$
the lag, $\tau$ the meeting time, $S$ the set of averaged times and $H_S$ the estimate from
one replicate. The theorem names are in the namespace `Telescopic`.

| Result | Theorem | Covers |
|---|---|---|
| The constant-time formula for the correction weights gives the count that defines them, for every `k`, `m`, `lag` and `thin`. | `codeCount_eq_lagCount` | `correction_coefficients` |
| The closed form of $v_t$ in Theory, and the lag-1 form of Jacob, O'Leary and Atchadé (2020, eq. 2.1), are the same count. | `lagCount_eq_closedForm`, `lagCount_lag_one` | Theory |
| The stored points and weights integrate $h$ to the average of the telescoping sums $H_l$, on every pair of paths. The weights sum to 1. | `estimate_eq_average`, `estimate_const` | `_record` |
| $X_t$ and $Y_t$ have the same law at every $t$, and a pair that has met stays equal. | `IsReplicate.map_fst`, `IsReplicate.map_snd`, `IsReplicate.ae_faithful` | `advance` |
| $H_S$ has mean $\pi(h)$ and a finite $q$-th moment. With $q = 1$ this is unbiasedness, and $q = 2$ adds a finite variance. | `IsReplicate.memLp_and_integral` | one replicate of `sample` |
| The same under geometric tails, the condition of Jacob, O'Leary and Atchadé (2020, Prop. 3.1). | `IsReplicate.memLp_and_integral_of_geometric_tail` | Theory |
| The same under power tails, the condition of Middleton et al. (2020, Thm. 1). | `IsReplicate.unbiased_of_power_tail`, `IsReplicate.finite_variance_of_power_tail` | Theory, the `tail` warning |
| The same when every coupled step meets with at least a fixed probability. | `IsReplicate.memLp_and_integral_of_meeting_floor` | kernels with such a bound |
| The same under the conditions of Douc et al. (2022, Thm. 17), which are on the target. $\pi$ is invariant, $h$ has its moments under $\pi$, $\pi_0$ has a bounded density with respect to $\pi$, and the meeting time is that of two chains started independently from $\pi$ and coupled without a lag. The convergence of the chain is then a result, and no irreducibility is needed. | `IsReplicate.memLp_and_integral_of_stationary`, `IsReplicate.memLp_and_integral_of_stationary_moment`, `IsReplicate.tendsto_integral_chainLaw` | Theory |
| The thresholds for power tails cannot be lowered. At or below them, a chain exists that meets the other conditions of the power-tail results and whose estimate has an infinite $q$-th moment. | `Ladder.exists_moment_eq_top` | Theory, the `tail` warning |
| The conditions can hold together. A two-state chain whose own mean is wrong at every time gives an estimate with the right mean. | `Example.exists_unbiased` | |

### What the proofs assume

1. **Coupling:** from two different states, `coupled_step` moves each chain by the law of
   `step`. From equal states nothing is asked, because the engine moves such a pair as one
   chain.
2. **State:** the comparison covers the whole Markov state, which is the position and the
   fields named in `markov_fields`.
3. **Convergence:** the mean of $h(X_t)$ converges to $\pi(h)$. The conditions on the target
   imply this, and the other results assume it. If the chain converges to another
   distribution, the estimate is unbiased for the mean under that one.
4. **Start:** $X_0$ and $Y_0$ are drawn from $\pi_0$. The results with conditions on the target
   also need them to be independent, as the engine draws them.
5. **Moments and tails:** $h(X_t)$ has $p$ moments bounded in $t$, and
   $\sum_t P(\tau > t)^{1/q - 1/p}$ is finite for some $p > q$. The conditions on the target
   replace these by the moments of $h$ under $\pi$ and the meeting time from $\pi$.

For $P(\tau > t) \le C t^{-\kappa}$ the last condition becomes a threshold on $\kappa$.

| Moments of $h$ along the chain | Unbiased if | Finite variance if |
|---|---|---|
| bounded $h$ | $\kappa > 1$ | $\kappa > 2$ |
| $p$ moments | $\kappa > p/(p-1)$ | $\kappa > 2p/(p-2)$, with $p > 2$ |
| Student's t with 5 degrees of freedom, $h(x) = x$ | $\kappa > 5/4$ | $\kappa > 10/3$ |
| the same target, $h(x) = x^2$ | $\kappa > 5/3$ | $\kappa > 10$ |

These are the lowest thresholds under which the conditions on the chain suffice, since the
estimate can fail at the threshold itself. A particular kernel can still do better than they
guarantee. The proofs do not show that the thresholds are the lowest for the conditions on
the target. The last two rows are examples that take the moments along the chain to be those
of the target, where only moments of order below 5 are finite. The
`tail` warning compares its estimate of $\kappa$ with 2, the threshold for a bounded $h$, so
its silence does not establish a finite variance for an $h$ with few moments.

### What the proofs leave out

- floating-point arithmetic, integer overflow and the random number generators;
- `max_iter`, since a pair still unmet at the cap is dropped, which biases the average over
  the others;
- the average over replicates and its error bars, and choices made before the run such as
  tuned step sizes;
- covariances, quantiles, distance bounds, and control variates, which the estimates of a
  result use by default when it has gradients and enough replicates;
- whether each kernel of the package meets the assumptions.
