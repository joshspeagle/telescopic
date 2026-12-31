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
| `Draws.normal`, `.uniform`, `.log_uniform`, `.generator`, `.child` | `stdGaussian`, the uniform law on $[0, 1]$ | draw independently of the states; $\log u < \log\alpha$ is the test $u < \alpha$ |
| `MetropolisHastings.step`, `.coupled_step` | `metropolis`, `coupledMetropolis` | accept by one uniform, which the two chains of a pair share |
| `RandomWalkProposal`, `LangevinProposal`, `TamedMALA` | `randomWalk`, `langevin` | propose $x + B(h(x)/2 + z)$ with a drift $h$ that is a function of the position, and accept by the ratio of `_log_alpha` |
| `couplings._reflection`, `LangevinProposal.reflect` | `residual`, `whitened` | give the second chain $z + \delta$ or the reflected $z$ |
| `couplings.maximal`, `couplings.discrete_maximal` | `rejectionCoupling`, `discreteCoupling` | draw as Algorithm 2 and section 5.4 of Jacob, O'Leary and Atchadé (2020) |
| `IndependenceProposal`, `Shared` | `independence`, `sharedIndependence` | accept by the ratio of the weights $f/q$, and give both chains one proposal |
| `_Leapfrog._trajectory`, `HMC` | `codeTrajectory`, `leapRatio`, `hmc`, `coupledHmc` | share the step size, the momentum and the uniform, take a number of steps that is fixed before the run, and reject a trajectory that leaves the support |
| `Mixture` | `mixture` | picks the component whatever the states, the same for both chains |
| `Gibbs` | `redraw`, `coupledRedraw`, `sweep`, `oneDrawIfEqual` | draws each block from its full conditional under the target, with one draw for both chains when their other coordinates agree |
| `Pullback` | `pullback` | runs the kernel on $u$ with the density $f(T(u))\,\lvert\det T'(u)\rvert$ |
| `max_iter`, `engine._Batch.finish`, `.result` | `cappedEstimate` | compares a pair at the cap before stopping it, and leaves a stopped pair out of the estimates, but keeps its distances for `w1_bound` |
| `diagnostics.tv_bound`, `diagnostics.w1_bound` | `lagSteps` | average $\max(0, \lceil(\tau - L - t)/L\rceil)$, and the sum of as many distances $\lVert X_{t+jL} - Y_{t+(j-1)L}\rVert$ |
| `warps.laplace._FLOOR` | `measure_share_le` | the share $s$ of a Student-t density in the fitted marginal inside its grid |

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
- `max_iter`, which [The meeting times](#the-meeting-times) covers;
- the average over replicates and its error bars, and choices made before the run such as
  tuned step sizes;
- covariances, quantiles, and control variates, which the estimates of a result use by
  default when it has gradients and enough replicates;
- whether the meeting times of a given run have the tails assumed.

## The kernels

Each kernel leaves the target invariant, and each coupled step moves both chains by the kernel.
These are the first assumption above and the invariance that the conditions on the target ask for.
The target has a finite density $f$, which needs no normalization except where the table says so.

| Result | Theorem | Covers |
|---|---|---|
| A Metropolis-Hastings step is reversible when its proposal comes from a map $S$ that undoes itself and keeps a reference measure, and its ratio is $g(S(e))/g(e)$ for the density $g$ of the state and its random numbers. The next three results follow from this one. | `isReversible_metropolis` | `MetropolisHastings` |
| The step is reversible for any proposal density, and for the independence proposal with the ratio of its weights. | `isReversible_density`, `isReversible_independence` | custom proposals, `Independence` |
| The random walk, MALA and tamed MALA are reversible. The drift can be any function of the position. | `isReversible_randomWalk`, `isReversible_langevin` | `RandomWalk`, `MALA`, `TamedMALA` |
| The code's leapfrog loop is the leapfrog map, and the trajectory is reversible for any number of steps and any drift, also when a trajectory that leaves the support is rejected. | `codeTrajectory_eq`, `isReversible_trajectory` | `HMC` |
| `HMC` with its random step size and its random-walk step leaves the target invariant. | `invariant_hmc` | `HMC` |
| Mixtures, sweeps over blocks and warps keep the target invariant. | `invariant_mixture`, `invariant_redraw`, `invariant_sweep`, `invariant_pullback` | `Mixture`, `Gibbs`, `Pullback` |
| The density that a warp gives $u$ is right for a one-to-one map that is differentiable at almost every $u$, so a warp may have kinks. The image of these $u$ must hold all the mass of the target. | `map_pullback_density` | `Pullback` |
| Each chain of the coupled step moves by the single step. | `couples_metropolis`, `couples_langevin`, `couples_hmc`, `couples_independence`, `couples_mixture`, `couples_redraw`, `couples_sweep`, `couples_pullback` | the package's own kernels |
| Common random numbers couple two draws, and a step can choose between two couplings by the states. | `couples_common`, `Couples.moved`, `Couples.piecewise` | `Gibbs` with `"crn"` or `"two-scale"` |
| Equal states stay equal. | the names in the row on the coupled step, with `faithful_` for `couples_` | the package's own kernels |
| The reflection coupling gives both proposals their laws, and equal proposals with probability $2\Phi(-\lVert\delta\rVert/2)$. No coupling of the two laws gives a higher one. | `couples_reflectionProposal`, `prob_proposals`, `measure_eq_le_of_gaussian`, `isMaximal_langevinProposal` | `Reflection` |
| The rejection coupling gives both draws their laws from every pair of states, for every $\eta \le 1$. At $\eta = 1$ it is maximal. The laws need finite densities with respect to one measure, measurable in the state and the draw together. The proposals of `RandomWalk` have them, and the conditionals that a user gives `Gibbs` must. | `couples_rejectionKernel`, `faithful_rejectionKernel`, `isMaximal_rejectionCoupling` | `maximal`, `Maximal`, `Gibbs` |
| Its pair is `identical` with probability $\beta = \int \min(\eta p, q)$. The number of draws has mean 2 when $\beta < 1$, and variance at most $2\eta/(1 - \eta)$. | `rowLaw_rowDraws_eq_one`, `lintegral_rowDraws`, `evariance_rowDraws_le` | `maximal` |
| The coupling of two discrete laws gives both draws their laws and is maximal. | `discreteCoupling_fst`, `discreteCoupling_snd`, `isMaximal_discreteCoupling` | `discrete_maximal` |
| One proposal and one uniform give a maximal coupling of two independence steps, when the proposal gives no mass to single points. | `couples_independence`, `isMaximal_independence` | `Shared` |
| Two chains meet through a warp exactly when they meet in $u$. | `pullback_meet` | `Pullback` |
| Where a share $s$ of a heavy-tailed density exceeds the density of a normalized target, the target has a mass of at most $s$. A run of $N$ states that each have the law of the target gets there with probability at most $Ns$. | `measure_share_le`, `measure_reach_share_le` | `LaplaceBlockWarp` |
| With a kernel that leaves a normalized target invariant and a coupled step that moves both chains by it, the results on the estimator need conditions on the start, the test function and the meeting time alone. | `estimate_of_invariant`, `estimate_langevin` | `sample` |
| These conditions can hold together, as they do for a kernel that proposes from the target itself. | `Example.exists_estimate_independence` | |

The drift, the factor and the warp are fixed before the run in these results. A drift that depends
on anything but the position is outside them.

### What the proofs on the kernels leave out

- positions, gradients and densities that overflow or are not finite;
- rounding, which can move the marginal of a chain and which a badly conditioned warp enlarges;
- the caches of a state, taken to hold the right values;
- quantile functions, taken to turn a uniform number into a draw from their law;
- the samplers, densities, full conditionals, proposals, couplings and kernels that a user writes,
  taken to be right;
- bounds narrower than the support, under which the kernel targets the truncated law;
- whether a kernel can reach the whole target, and how fast its chains converge.

## The meeting times

Here $w$ is the weight $\pi/q$ of an independence kernel, normalized to have mean 1 under the
proposal $q$. *Under every coupling* means for every choice of `coupled_step` that moves both
chains by the kernel.

| Result | Theorem | Covers |
|---|---|---|
| With weights $w \le M$ and `Shared`, a pair meets with probability at least $1/M$ at every step from any two states, so $P(\tau > n + L) \le (1 - 1/M)^n$. | `div_le_sharedIndependence`, `independence_tail_le` | `Independence` |
| If one component of a mixture makes a pair meet with probability at least $\varepsilon$ from any two states, the mixture does so with probability at least $\varepsilon$ times the probability of picking that component. | `mul_le_mixture` | `Mixture` |
| Under every coupling, $P(\tau > n + L)$ is at least the probability that the first chain does not move in the $n$ steps after the lag. | `IsReplicate.lintegral_stay_pow_le` | kernels that reject |
| When the weights exceed every bound with positive probability under $q$, no geometric rate bounds $P(\tau > n + L)$, under every coupling. The mean of $\tau - L$ is at least the mean of $w(X_L)$, whether or not the weights are bounded. | `exists_lt_independence_tail`, `lintegral_weight_le_meetingTime` | `Independence` |
| Let $\varphi$ be the probability that a chain in its stationary law is in a region $A$ and outside it one step later, and let $\pi_0 \le B\pi$. Then $P(\tau > n + L) \ge 2\,\pi_0(A)\,\pi_0(A^c) - 2B\varphi\,(2n + L)$ under every coupling. | `IsReplicate.two_mul_le_of_crossing` | targets with separated modes |
| $d_{TV}(\pi_t, \pi) \le \sum_{j \ge 1} P(\tau > t + jL)$, and the sum is the mean of $\max(0, \lceil(\tau - L - t)/L\rceil)$. | `IsReplicate.variation_le`, `IsReplicate.tsum_measure_eq_lintegral` | `tv_bound` |
| The error at time $t$ in the mean of a 1-Lipschitz function is at most the mean of $\sum_j \lVert X_{t+jL} - Y_{t+(j-1)L}\rVert$, over the $j$ from 1 to $\max(0, \lceil(\tau - L - t)/L\rceil)$. | `IsReplicate.edist_integral_le_of_lipschitz`, `IsReplicate.tsum_edist_eq_lintegral` | `w1_bound` |
| Counting a stopped pair as meeting at the cap plus 1 gives a number of terms no larger than without a cap, so neither estimated bound is larger. | `lagSteps_mono` | `tv_bound`, `w1_bound` |
| Leaving out the pairs that a cap stops, with probability $p$, moves the mean of the estimate by $p/(1 - p)$ times the difference between the mean and the mean over those left out. This is at most $\sigma\sqrt{p/(1 - p)}$ for an estimate with standard deviation $\sigma$ without a cap. The indicator of the pairs left out attains this bound, so no smaller bound in $\sigma$ and $p$ holds for every random variable. | `integral_cond_sub`, `IsReplicate.abs_integral_dropped_sub_le`, `abs_integral_cond_sub_eq` | `max_iter` |
| An estimate that kept what a stopped pair has recorded, which the package leaves out, would have as its mean an average of the means of $h(X_t)$ at times $t$ within one lag of the cap $c$. It would have as many moments as $h$ has along the chain, whatever the tail of $\tau$. For $\lVert h\rVert \le C$ its bias is at most $2C\sum_{j \ge 0} P(\tau > c + jL)$. | `IsReplicate.cappedEstimate_memLp_and_integral`, `IsReplicate.edist_integral_cappedEstimate_le` | |
| Replicates that meet these conditions exist, with bounded weights, with unbounded weights, with a cap that stops some pairs, and with rare crossings. | `Example.exists_bounded_weights`, `Example.exists_unbounded_weights`, `Example.exists_distance_and_cap`, `Example.exists_slow_chain` | |

The lower bounds on $P(\tau > n + L)$ and on the mean of $\tau - L$ take the two chains to start
independently. Those on rejections and on the weights also take a proposal and a start that give no
mass to single points. The result on unbounded weights, the distance bounds and the result on an
estimate that keeps stopped pairs take a lag of at least 1.

The distance bounds, and the bound on the bias when stopped pairs are kept, take the law of the
chain to converge, or the mean of the function to be finite at every time and to converge.
`IsReplicate.tendsto_chainLaw` derives the convergence of the law from conditions on the target.
The sums in these bounds are the means that the code estimates when pairs meet with probability 1.
The results on leaving out the stopped pairs take some pairs to meet by the cap, and a finite
variance where $\sigma$ appears. Those on an estimate that keeps them take a cap that is at least
every averaged time.

### What the proofs on the meeting times leave out

- the error of the averages over replicates, and the tail index;
- how fast the chains of `RandomWalk`, `MALA`, `HMC` and `Gibbs` meet on a given target, for which
  the results on rejections and on rare crossings give lower bounds on $P(\tau > n + L)$;
- the equality of the largest error over 1-Lipschitz functions with the 1-Wasserstein distance;
- the choice of $k$, $L$ and $m$ from a pilot.
