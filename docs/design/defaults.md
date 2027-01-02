# Why each default has its value

This page lists the constants that set the cost of a run or decide a warning. Each row gives
the value, its place in the code, the reason with the setting in which the reason holds, and
the kind of evidence. It is a design record, read in the repository.

The constants of the kernel, the start, `k`, `lag` and `m` are fixed before the replicates,
from random streams of their own. So they cannot change the mean of an estimate, under the
conditions of [Guarantees and their limits](../theory.md#guarantees-and-their-limits). They
set the cost, the variance and the tail of the meeting times. A poor value can leave a region
so rarely visited that a finite run misses it
([What may depend on what](../concepts/shape.md#what-may-depend-on-what)). A threshold of a
warning changes no estimate. The thresholds of the control variates read the run, and
[their section](#control-variates) says why the mean stays the same.

The last column of each table uses these words:

- **Proved**: a theorem in `proofs/`, with a link to its file.
- **Published**: a theorem or a recommendation of a paper listed on
  [Citing](../citing.md#references).
- **Argued**: a derivation given in the row or in the linked page.
- **Experiment**: a run with a record in the repository. `sweep` is
  [`benchmarks/defaults_sensitivity.py`](../../benchmarks/defaults_sensitivity.py), described
  under [Sensitivity of the automatic mode](#sensitivity-of-the-automatic-mode). A number
  `#n` is an entry of `notes/DECISIONS.md`. It and the paths under `notes/` refer to the
  repository at commit 46da27f. *No record* means that the constant was chosen by experiment
  and that the repository holds no record of it.
- **Convention**: no test supports this value against its neighbors. The row says what moving
  it does.

## Tuning the kernel

| Choice and value | Where | Reason, with its setting | Evidence |
|---|---|---|---|
| The pilot chains aim at an acceptance rate of 0.234 | `tuning.TARGET_ACCEPTANCE` | The rate is optimal for the mixing of a stationary random walk on a product target as $d \to \infty$. The [next section](#the-published-acceptance-rates) argues why it suits meeting times. | Published (Roberts, Gelman & Gilks 1997), Experiment (sweep) |
| Random-walk scale $2.38/\sqrt d$ | `tuning.OPTIMAL_SCALE` | It gives the rate 0.234 under the same conditions on a Gaussian target whose covariance is `cov`. | Published (the same paper), Experiment (sweep) |
| MALA aims at 0.574 and starts from a step of $1.65\,d^{-1/6}$ | `MALA.target_acceptance`, `MALA._first_step_size` | The rate is optimal for the mixing of stationary MALA on a product target as $d \to \infty$. The first step gives that rate on a whitened Gaussian. | Published (Roberts & Rosenthal 1998), Experiment (sweep) |
| 4 pilot chains | `tuning.N_CHAINS` | The chains pool one covariance, and $\hat R$ compares their means. Each added chain costs as much as the first. | Published for the pooling (Craiu, Rosenthal & Yang 2009), Convention for the number |
| 25 draws of the initial distribution per chain | `tuning.STARTS_PER_CHAIN` | The 100 draws set the first variances. For a normal start, the relative standard deviation of such a variance is $\sqrt{2/99} = 0.14$. | Argued |
| $\max(2000, 200d, 10d^2)$ steps in a round | `tuning.adaptive_metropolis` | A covariance needs of order $d$ independent draws, and a random walk needs of order $d$ steps for each. At $d = 50$, $200d$ steps made $k$ 12 to 19 times that of the exact covariance, and $10d^2$ steps 1.22 to 1.31 times. | Argued, Experiment (#34) |
| The step of the scale decays as $(t + 1)^{-0.6}$, and the second half is kept | `tuning.adaptive_metropolis` | Exponents in $(1/2, 1]$ meet the conditions of Robbins and Monro. The kernel is frozen after the pilot, so the adaptation does not need to converge. A larger exponent adapts more slowly and with less noise. | Published for the scheme (Andrieu & Thoms 2008), Convention for 0.6 and one half |
| A new round while the first covariance is narrower than 0.1 of the sampled one, at most 4 rounds | `tuning.NARROW_WIDTH`, `tuning.MAX_ROUNDS` | From a start $10^{-4}$ times as wide as $\mathcal N(0, I)$ at $d = 30$, the smallest eigenvalue of the covariance was $10^{-4}$ after one round and 0.48 after two. A fourth round that still widens warns. | Experiment ([spec 5.3](spec.md#53-random-walk-metropolishastings-r-ker-rw)) for the rounds, Convention for 0.1 and 4 |
| Dual averaging with $\gamma = 0.05$, $t_0 = 10$, $\kappa = 0.75$, $\mu = \log 10\epsilon_0$ | `tuning.dual_averaging` | These are the constants of the paper. | Published (Hoffman & Gelman 2014) |
| 1,000 steps of dual averaging | `tuning.DUAL_AVERAGING_STEPS` | On a Gaussian in 5 dimensions with condition number 100, over 5 seeds, the chains then accepted 0.572 to 0.608 for MALA and 0.802 to 0.811 for HMC, against targets of 0.574 and 0.8. | Experiment (#13) |
| A step size below 0.05 of the first one warns | `tuning.COLLAPSED` | At an undeclared edge of the support, the step of HMC fell to $4 \times 10^{-4}$ of the first on an exponential density and to 0.03 on a half-normal one. Without an edge, the smallest ratio over 11 targets was 0.18. | Experiment ([spec 5.4](spec.md#54-mala-r-ker-mala)) |
| With a least step size, tuning stops after 500 steps in a row at it, where the last 100 accept too seldom | `tuning.HOPELESS_STEPS`, `tuning.CHECKED_STEPS` | Stopping after 200 or 300 steps gave up on 2 of 8 tunings on a funnel that succeed. | Experiment ([spec 3.5](spec.md#35-tuning-rules-r-tune)) |
| $\max(16, \min(32, 256/d))$ starts of the mode search | `tuning._mode_starts` | A mode whose basin holds a share $p$ of the initial distribution is missed with probability $(1 - p)^n$. For $p = 0.1$ this is 0.03 at 32 starts and 0.19 at 16. The number falls with $d$ because each search then takes more gradients. | Argued |
| At most $\max(100, 2d)$ iterations of a search | `tuning.find_modes` | L-BFGS-B can need about $d$ iterations on a quadratic. With 100 iterations, all 16 searches stopped short of the mode of a Gaussian in 100 dimensions with condition number $10^4$. | Argued, Experiment (#295) |
| Two optima within 2 standard deviations are one mode | `tuning.SEPARATION` | The sum of two equal normal densities with one covariance has a single maximum when they lie closer than that. For unequal bumps, the value is a rule of thumb. | Argued |
| An optimum with a Newton decrement of at most 0.5 is a mode | `tuning.MAX_DECREMENT` | On a quadratic, the maximum then lies within half a standard deviation. Two optima of one mode lie within 1, which is below the separation of 2. | Argued |
| A search that stops with a decrement between 0.01 and 0.5 goes on, at most 5 times | `tuning.CONVERGED`, `tuning.MAX_SEARCHES` | On a curved ridge the maximum can lie further off than the quadratic says, and one mode then counted as two. On ridges of one mode, more searches or a smaller decrement cost more gradients. One more search, or a decrement of 0.1, left false modes on sharper ridges. | Argued, Experiment (#294) |
| A search stops within 0.1 standard deviations of a kept mode | `tuning.REACHED` | Most evaluations of a search go into its last digits, which a mode already kept does not need. A smaller value costs more gradients. | Argued, Convention for 0.1 |
| At most 6 modes | `auto.Auto`, `tuning.find_modes` (`max_modes`) | Each mode costs a Hessian of $2d$ gradients and one component of the proposal. A mode beyond the limit is dropped with a warning. | Convention |
| The score of `scan_step_size`: 8 pairs, 8 steps, weights 50, 18, 25, 12 and 80, cuts at 0.08 and 0.2 | `tuning.scan_step_size` | The score is a heuristic for a function that no default calls. On a supernova model its step gave 261 times the inefficiency of dual averaging, and on two Gaussians and a logistic regression its steps were within 17%. | Experiment (#297) |

### The published acceptance rates

The theorems behind 0.234 and 0.574 take a target with independent and identically distributed
coordinates, a chain at stationarity and the limit $d \to \infty$. They maximize the speed of
the diffusion that one coordinate approaches. A meeting time is a different quantity. A pair
starts away from stationarity, in a finite dimension, and the 99% quantile of its meeting time
sets `k`.

The argument for the same rates has two phases. While the chains are far apart, accepted steps
bring them together, at a rate that grows with the length of an accepted step. Once they are
close, the reflection coupling proposes one point to both with probability
$2\Phi(-\lVert\delta\rVert/2)$
([`prob_proposals`](../../proofs/README.md#the-kernels)), with $\delta$ the difference between
the means of the proposals in units of their scale. A longer step makes $\delta$ smaller. Both
phases favor the longest step that is still accepted often, and so does mixing. The argument
needs a target close to Gaussian on the scale of a step. It fails on a banana or near the edge
of a support ([When the automatic step fails](../guide/step-size.md#when-the-automatic-step-fails)).

The table gives 2,000 lag-1 pairs per row on $\mathcal N(0, I)$, from $\mathcal N(0, 1.3 I)$,
with the exact covariance. The factor multiplies the default step. The entries are the mean of
$\tau - 1$ with its standard error, and its 99% quantile, which is the automatic `k`.
A pair that has not met after 5,000 steps counts as 4,999. This occurred for 12 pairs of the random
walk at a factor of 2 and for 7 of MALA at 1.6, both at $d = 50$.

Random walk:

| Factor | Acceptance, $d = 10$ | Mean, `k` | Acceptance, $d = 50$ | Mean, `k` |
|---:|---:|---:|---:|---:|
| 0.5 | 0.56 | 51.5 ± 0.8, 167 | 0.56 | 396.8 ± 4.5, 1,118 |
| 0.7 | 0.42 | 38.8 ± 0.6, 126 | 0.41 | 293.9 ± 3.5, 820 |
| 0.85 | 0.34 | 34.8 ± 0.5, 112 | 0.32 | 279.2 ± 3.5, 834 |
| **1** | 0.26 | 35.0 ± 0.6, 123 | 0.24 | 278.5 ± 3.5, 758 |
| 1.2 | 0.18 | 37.2 ± 0.6, 132 | 0.16 | 312.5 ± 4.4, 997 |
| 1.45 | 0.12 | 45.0 ± 0.9, 184 | 0.09 | 386.0 ± 5.4, 1,170 |
| 2 | 0.04 | 96.7 ± 2.2, 494 | 0.02 | 986.0 ± 17.9, 4,020 |

MALA:

| Factor | Acceptance, $d = 10$ | Mean, `k` | Acceptance, $d = 50$ | Mean, `k` |
|---:|---:|---:|---:|---:|
| 0.5 | 0.95 | 9.80 ± 0.14, 31 | 0.94 | 25.35 ± 0.26, 66 |
| 0.65 | 0.88 | 5.96 ± 0.08, 18 | 0.88 | 15.50 ± 0.16, 42 |
| 0.8 | 0.78 | 4.12 ± 0.06, 13 | 0.78 | 10.88 ± 0.12, 29 |
| **1** | 0.59 | 3.19 ± 0.06, 11 | 0.58 | 8.59 ± 0.11, 25 |
| 1.2 | 0.36 | 4.13 ± 0.10, 23 | 0.34 | 9.41 ± 0.19, 42 |
| 1.4 | 0.15 | 13.15 ± 0.40, 80 | 0.13 | 19.32 ± 0.93, 159 |
| 1.6 | 0.04 | 65.78 ± 2.03, 439 | 0.02 | 136.67 ± 10.51, 2,258 |

The default step has the lowest mean in 3 of the 4 columns, and is within 0.5% of it in the other. A step that is too long costs more than one that is too short. At $d = 10$, MALA with
1.4 times the default step has 4.1 times the mean meeting time, and with 0.65 times the
default step 1.9 times.

## Choosing k, the lag and m

| Choice and value | Where | Reason, with its setting | Evidence |
|---|---|---|---|
| 100 pilot pairs with lag 1 | `sampler.PILOT_REPLICATES` | `k` is then the second largest of $\tau - 1$, and a new pair waits longer with a probability of at most $2/101$. At $d = 10$, `k` varied by about 20% between pilots. | Published (Atchadé & Jacob 2024), Argued, Experiment ([spec 3.5](spec.md#35-tuning-rules-r-tune)) |
| `k` is the 99% quantile of $\tau - 1$ | `tuning.choose_k` | About one pair in a hundred then needs a correction after `k`. A lower level gives shorter runs and more corrections. The level may not exceed $1 - 1/R_0$ for $R_0$ pilot pairs, so that `k` is below the largest pilot value. | Published (Atchadé & Jacob 2024) |
| `lag = k` | `sampler.CoupledSampler` | Most pairs then meet by $k + L$, where the correction is 0. On $\mathcal N(0, I)$ with the random walk, the inefficiency was 36.6 against 38.8 with lag 1 at $d = 10$, and 8.4 against 8.6 at $d = 2$. | Published (Atchadé & Jacob 2024), Experiment ([E01](spec.md#appendix-a-evidence-behind-the-defaults)) |
| `m = 10 k` | `sampler.CoupledSampler` | For a pair with $\tau - L \le k$, the cost over that of the averaged steps is then about $10/9$ to $11/9$ ([Choosing k, m and L](../theory.md#choosing-k-m-and-l)). A larger `m` lowers this ratio and gives fewer replicates for the same cost. | Published (Atchadé & Jacob 2024), Argued |
| The pilot stops a pair at 100,000 steps | `sampler.PILOT_MAX_ITER` | Without a cap, a pair that never meets would keep the run going without a message. Where more than 1% of the pairs reach the cap, `k` cannot be chosen and the run raises. A larger cap waits longer for that error. | Argued ([D-23](spec.md#13-decisions-taken-autonomously-and-open-questions)), Convention for the value |
| `thin = 1`, and `max_iter = None` | `sampler.CoupledSampler.run` | Thinning drops states that are already computed, and saves memory alone. A cap gives the estimates the bias of one chain at the cap ([A cap on the iterations](../theory.md#a-cap-on-the-iterations)). | Argued, Proved for the cap ([`proofs/README.md`](../../proofs/README.md#the-meeting-times)) |
| 100 replicates, intervals at 95% | `sampler.sample` | The standard error falls as $1/\sqrt R$, so 4 times the replicates halve it. With $R = 100$ and a gradient, the control variates apply up to $d = 10$. | Convention |

## The parameters that the kernels fix

The lists of the kernels and their options are in the [guide](../guide/kernels.md).

| Choice and value | Where | Reason, with its setting | Evidence |
|---|---|---|---|
| HMC aims at an acceptance rate of 0.8 | `_Leapfrog.target_acceptance` in `kernels/hmc.py` | The published optimum for stationary HMC on product targets as $d \to \infty$ is 0.651 (Beskos et al. 2013), and a trajectory that is rejected brings no pair closer. In the sweep, the mean gradients until a meeting at 0.65, 0.8 and 0.9 were 40, 52 and 50 on $\mathcal N(0, I)$ at $d = 10$, 63, 63 and 78 at $d = 50$ and 74, 62 and 67 on the skewed target at $d = 10$. | Experiment (sweep) |
| First HMC step $d^{-1/4}$ | `_Leapfrog._first_step_size` | The step of HMC scales as $d^{-1/4}$ at a fixed acceptance rate, on product targets as $d \to \infty$. Dual averaging starts from it and moves away. | Published (Beskos et al. 2013) |
| $\lceil 1/\epsilon\rceil$ leapfrog steps, a length of about 1 | `_Leapfrog.n_steps` | In the limit of small steps, a Gaussian direction of whitened frequency $\omega$ multiplies the distance of the chains by $\cos\omega$, which is below 1 in size for $0 < \omega < \pi$. A length of $\pi/2$ leaves the distance unchanged at $\omega = 2$, where the pilot underestimates a variance fourfold. | Published (Heng & Jacob 2019), Argued ([spec 5.5](spec.md#55-hmc-r-ker-hmc)) |
| At most 1,000 leapfrog steps | `hmc.MAX_STEPS` | The cap bounds the cost of a step while dual averaging drives the step size toward 0. With a gradient of the wrong sign, 11 iterations reached a step size that asks for 5 million. | Argued, Experiment (#17) |
| Jitter of 0.5 | `HMC(jitter=)` | For a Gaussian direction and a fixed step there are step sizes at which a trajectory leaves the distance of the chains unchanged. With a jitter $0 < j < 1$, the mean square distance falls in every direction in which $(1 + j)\epsilon\omega < 2$. The theorem gives no rate. At 0.5, directions are stable up to $\epsilon\omega = 4/3$. In a registered test, `k` could be chosen at every seed of the resonant Gaussian cases with 0.5, and a fixed step failed at some seeds. In the sweep, 0.25 took 0.77 to 1.11 of the mean gradients of 0.5. | Proved ([`Tuning/Jitter.lean`](../../proofs/Telescopic/Tuning/Jitter.lean)) for every $j$, Experiment (`notes/experiments/x91/` and sweep) for 0.5 |
| Meeting step with probability 0.05 | `HMC(meeting_weight=)` | Trajectories do not make the chains equal in general, so close chains wait about 20 steps for this one. In the sweep, 0.1 took 0.76 to 0.78 of the mean gradients until a meeting, and the inefficiency rose by at most 10%. | Published (Heng & Jacob 2019), Experiment (sweep) |
| Meeting step of $10^{-3}$ of the scales in `cov` | `HMC(meeting_scale=)` | Pairs meet once they are within about this distance. A larger value needs fewer trajectories and is rejected more often in many dimensions. In the sweep, values from $10^{-4}$ to $10^{-1}$ gave a mean within 13% of the default's. The paper's step is not whitened. | Published (Heng & Jacob 2019), Experiment (sweep), Argued for the whitening ([D-24](spec.md#13-decisions-taken-autonomously-and-open-questions)) |
| Tuned independence proposal: Student-$t_5$ with the pilot's covariance as its scale | `Independence._tuned` | Weights bounded by $W$ give a meeting probability of at least $1/W$ at every step. They are bounded where the target's tails are no heavier than those of a $t_5$. The covariance of the proposal is $5/3$ of the pilot's, which allows for a pilot that understates the tails. | Proved for bounded weights ([`independence_tail_le`](../../proofs/README.md#the-meeting-times)), Argued ([D-25](spec.md#13-decisions-taken-autonomously-and-open-questions)) for 5 |
| Mixture proposal over modes: scale 1.25, Student-$t_5$ | `MixtureStudentT.from_modes(scale=, df=)` | Polynomial tails keep the weights bounded where the tails of a mode are Gaussian. A scale above 1 covers a mode that is wider than its curvature says, and lowers the acceptance where the curvature is right. The [sweep](#sensitivity-of-the-automatic-mode) gives the cost of other values. | Argued ([shape.md](../concepts/shape.md#remedy-2-propose-from-a-fit-of-the-whole-target)), Experiment (sweep) |
| Mixture proposal over modes: uniform share 0.1 | `MixtureStudentT.from_modes(weight_floor=)` | With $J$ modes and a target density of at most $M$ times the sum of the components, the weights are at most $MJ/\varphi$ for a share $\varphi$, whatever the estimated masses are, and the tail of the meeting time is at most geometric. The share costs little where the masses are right. | Proved ([`Tuning/Floor.lean`](../../proofs/Telescopic/Tuning/Floor.lean)) for every $\varphi > 0$, Experiment (sweep) for 0.1 |
| Taming constant 0.5 | `TamedMALA(alpha=)` | The drift of a coordinate is at most $1/\alpha = 2$ proposal standard deviations. On a funnel in 10 dimensions, $\alpha = 0.05$ gave `k` of 1,495 against 4,369 for 0.5. On a banana it gave 653 against 125. No default uses the kernel. | Experiment (`notes/experiments/i223_tamed_mala.out`) |
| Cap on the maximal coupling of a Gibbs block: 1 | `Gibbs(eta=)` | At 1 the coupling makes two draws equal as often as any coupling can. The number of draws has mean 2, and for `eta` below 1 its variance is at most $2\eta/(1 - \eta)$. At 1 the variance has no bound, so a value below 1 suits conditionals that are slow to draw from. | Proved ([`proofs/README.md`](../../proofs/README.md#the-kernels)) |

## The automatic mode

The strategies are described in [The automatic mode](../guide/kernels.md#the-automatic-mode),
and the experiments behind them in [section 3.5](spec.md#35-tuning-rules-r-tune) of the
specification. All names in this table are in `_strategies.py`, unless the row says otherwise.

Two results support every mixture with an independence component. A component of weight $w$ whose
importance weights are at most $W$ makes a pair meet with probability at least $w/W$ at every
step, from any two states
([`independence_tail_le`, `mul_le_mixture`](../../proofs/README.md#the-meeting-times)). So any
$w > 0$ gives a geometric tail where the weights are bounded. The results do not say which $w$
costs least. [A bound](#what-a-change-of-the-weights-can-cost) limits what a change of $w$ can
cost on any target, and the sweep measures the cost on a few.

| Choice and value | Where | Reason, with its setting | Evidence |
|---|---|---|---|
| Several modes: 0.55 MALA, 0.45 independence | `MULTIMODAL_WEIGHTS` | Separated modes are joined by the independence proposals alone, and MALA moves within a mode that the proposal fits poorly. Tuning does not know which of the two a target needs most. With shares near one half, either part costs at most about twice what it would alone ([the bound](#what-a-change-of-the-weights-can-cost)). In whole runs on 12 targets that the sweep does not use, a weight of 0.675 took 0.7 times the evaluations for a given precision, as a geometric mean. It took twice as many on one of them, and the slowest function takes 1.4 times as many steps around [a mode that is fitted too narrowly](#light-tails-and-narrow-peaks). | Published (Andrieu, Lee & Vihola 2018), Experiment (sweep and #294) |
| Several modes: proposal and start at 1.25 times the Laplace covariances | `MODE_SCALE` | See the row on `from_modes`. | Argued, Experiment (sweep) |
| Several modes: uniform share 0.1 | `WEIGHT_FLOOR` | See the row on `from_modes`. The Laplace mass of a $t_5$ mode in 10 dimensions is 0.06 of its mass. | Proved for every share above 0, Experiment (sweep) |
| Beside a funnel, half of the steps through its warp | `BESIDE_MODES` | With the modes alone, 62 of 62 runs on a funnel beside a Gaussian missed the funnel. On 9 funnels whose noise has two modes, 5 of 27 runs were within 4 standard errors with the modes alone, 27 with the warp alone and 27 with both. Equal shares favor neither part. | Experiment (spec 3.5) for both parts, Convention for the shares |
| One mode: 0.90 MALA, 0.10 independence | `UNIMODAL_WEIGHTS` | Where a tail is lighter than a Gaussian's, a step of MALA overshoots the mode, and a chain can stay there forever. The independence component frees it, since a point that far out has a small importance weight. For the same step of MALA, it raises $\tau + 1$, with $\tau$ the inefficiency, by a factor of at most $1/0.9$ ([the bound](#what-a-change-of-the-weights-can-cost)). A weight of 0.05 frees a chain half as fast. | Published (Roberts & Tweedie 1996 for MALA, Andrieu, Lee & Vihola 2018 for the bound), Experiment (sweep) |
| One mode: 32 chains of MALA alone check the fit, which stands where the $t_4$ proposal has an effective share of 0.5 | `_Choice.laplace`, `GOOD_FIT` | A chain that stays where it starts shows that the Gaussian at the mode is not the target's shape, and `pilot` then serves. With a share $s$, settled chains accept the proposal with probability at least $s/2$, so it frees a held chain soon and the fit can stand. This saves the warm-up in few dimensions. The chains cannot be those of the whole kernel: its independence component moves some of them even where it is accepted too seldom to serve. With it in the check, 3 of 4 runs on a scale with 49 children in a rotated frame kept the fit, and took over 500 times the evaluations for a given precision of the scale. | Proved for $s/2$ (`Tuning/Share.lean`), Experiment (#294) |
| One mode: Student-$t_4$ at 1.4 times the Laplace covariance | `UNIMODAL_PROPOSAL_SCALE`, and `df=4` in `_Choice.laplace` | The reasons are those of the row on `from_modes`. In the sweep, a factor of 2 in either moves the cost by at most 12%. No record gives a reason for 4 degrees of freedom here and 5 elsewhere. | Argued, Experiment (sweep) |
| One mode: start at 1.3 times the Laplace covariance | `UNIMODAL_START_SCALE` | A start wider than the mode's Gaussian allows for a target that is wider than it. For a Gaussian target, the density of the start relative to the target has moments of every order below $1.3/0.3 = 4.3$, which the results on unbiasedness use, and below 1.6 at twice the value. On the skewed target, twice the value raises the mean by 15% to 26%. | Proved for the moments ([`wide_start`](../../proofs/Telescopic/Convergence/Example.lean)), Experiment (sweep) |
| Through a warp: 0.85 MALA, 0.15 independence, Student-$t_5$ | `WARPED_WEIGHTS`, and `df=5` in `_Choice.warped` | The pullback is close to $\mathcal N(0, I)$, where MALA mixes well, and the $t_5$ has bounded weights. | Argued, Experiment (sweep) |
| Through a Laplace block warp: 0.5 and 0.5 | `LAPLACE_WEIGHTS` | The pullback is measured to be close to the proposal, so independent proposals are accepted often. The proposal is $\mathcal N(0, I)$ or a $t_5$, by the larger $\mathbb E[\min(w, w')]$ in `FIT_DRAWS` draws. The normal one can have unbounded weights. | Argued, Experiment (sweep) |
| 256 draws measure a fit | `FIT_DRAWS` | The share from $n$ draws tends to that of the law as $n$ grows. No bound is known on its error at 256. More draws cost one log-density each. | Proved for the limit ([`Tuning/Share.lean`](../../proofs/Telescopic/Tuning/Share.lean)), Convention for 256 |
| A fit is good from an effective share of 0.5, and poor up to 0.2 in the search before the warm-up | `GOOD_FIT`, `POOR_FIT` | A share $s$ equals $1/(1 + \chi^2)$, with $\chi^2$ the chi-square distance of the target from the proposal. At stationarity, the independence step accepts with probability at least $s/2$ and at least $1 - \sqrt{(1/s - 1)/2}$, which gives 0.29 at $s = 0.5$ and 0.1 at $s = 0.2$. The share is that of the whole law. Draws cannot show a region that the proposal does not reach. | Proved for the bounds (`Tuning/Share.lean`), Convention for the values |
| After the warm-up, a good fit has at most 1 in 16 late states of the warm-up with an importance weight above 1,000 times the mean weight of the draws | `_Choice._misses`, with `SOON` | The states can show a region that the draws do not reach. Under a share $s$, a draw of the target has a weight above $t$ times the mean with probability at most $1/(st)$, by Markov's inequality. This is 0.002 at $s = 0.5$. On a narrow peak inside a broad one, 7 of 15 runs through a warp of the peak were 5 to 18 standard errors off, and with this rule none takes that warp. A few states far out in a tail are allowed: when one of 32 was enough, 3 of 24 runs on a model of four scales left aside a warp that fits, and with this rule 1 of 52 counts such a warp as a poor fit. Where more states have such a weight, the warp counts as a poor fit, and is used only where the pairs of the kernel without a warp do not meet soon. A fit with a share below 0.5 is not asked, since a skewed block can give such weights all over the target. It has steps without the warp, and 10 of 10 runs through such a warp of a narrow peak were right. | Argued, Experiment (spec 3.5) |
| After the warm-up, a warp whose proposals a settled chain accepts at a rate below 0.01 is a poor fit, used only where the pairs of the kernel without a warp do not meet soon | `RARELY` | A settled chain that accepts at a rate $a$ waits for at least $1/a$ proposals on average, by Jensen's inequality. At 0.01 this is 100 proposals, or 200 steps of the mixture, and more where the rate differs between states. The rate is $\mathbb E[\min(w, w')] / \mathbb E[w]$. The rate between draws of the fit, which served before, is at least 1/2 for every warp whose draws have positive density. The estimate from 1,024 draws can be far too low: on the motorcycle Gaussian process one draw of large weight took it from 0.08 to 0.002 in 1 of 13 runs, and the kernel without a warp then ran out of 20 million evaluations. | Argued, Convention for 0.01 |
| A warp may show $e$ times less mass than the mode's Gaussian, and $e^3$ times less where that fit is poor | `LOST_MASS` | By Markov's inequality, the mean weight of a fit exceeds $e^c$ times the mass with a probability of at most $e^{-c}$. This is 0.37 for $c = 1$ and 0.05 for $c = 3$. | Argued |
| Pairs of the kernel without a warp meet soon if 7 of 8 do in 1,000 steps and 1,000 gradients of each chain, with trajectories of at most 20 leapfrog steps | `SOON`, `SOON_SHARE`, `SOON_LEAPFROGS` | Where pairs meet this soon, a warp that leaves out a place where chains were is not needed, and the search ends where up to 4 drivers give none. On an item response and an occupancy model 95% of 64 pairs do. That pairs meet soon does not show that the kernel mixes: on the pilots model 3 of 39 runs took it in place of a warp whose draws are accepted at 0.84, and two of them had means 7 and 9 standard errors off. In 10 comparisons on 7 targets where pairs meet soon, with 30% to 84% of the warp's draws accepted, its variance times evaluations after tuning was 0.84 times that of the other kernel or less. With tuning, for 100 replicates, it was 1.3 to 3 times as much in 7 of them. On skewed blocks with 1% to 19% accepted it was 0.7 to 1.5 times as much either way. On correlated intercepts and slopes half of the pairs do and the last takes 4,900 steps, so most pairs are not enough. Longer trajectories would pay for fewer than 100 steps. | Experiment (spec 3.5), Convention for the values |
| A wait for an accepted proposal counts as at most 200 steps | `LONGEST_WAIT` | The waits compare the proposal of a warp with its refit. A refit whose draws show little mass is dropped where its mean wait exceeds half of this. Other steps of the mixture move a chain before that. A larger value gives more weight to states where a proposal is almost never accepted. | Convention |
| Where the warp fits poorly, 0.1 of the steps are HMC without it, with 32 leapfrog steps | `BESIDE_WEIGHT`, `BESIDE_LEAPFROGS` | On the motorcycle model, 0.32 and 0.68 of the chains started in the lowest 1% of a scale were still there after 1,000 steps, on two seeds. With these steps, 0.04 were there after 400 on the first seed. | Experiment (spec 3.5) on one model, Convention for the values |
| 0.1 of the diagonal is mixed into a covariance from few states | `SHRINKAGE` | It keeps the matrix positive definite and lowers the noise of the entries off the diagonal. A larger share ignores more of the correlation. | Argued, Convention for 0.1 |
| No warp: 0.34 short and 0.34 long trajectories, 0.17 MALA, 0.15 independence | `CAREFUL_WEIGHTS` | Short trajectories and MALA bring pairs together where the scales differ from place to place, and long ones explore. In the sweep, more MALA steps cost less on two funnels ([details](#sensitivity-of-the-automatic-mode)). | Experiment (spec 3.5, sweep and #294) |
| No warp: acceptance rates 0.95 and 0.9 | `CAREFUL_ACCEPTANCE` | With 0.574, chains of MALA hardly moved where a target is steep, and 1 to 3% of the pairs on 7 of 11 synthetic targets did not meet within 20,000 gradients. On easier targets, lower rates shorten the meeting times. | Experiment (spec 3.5 and sweep) |
| No warp: at most 128 leapfrog steps | `CAREFUL_LEAPFROGS` | A step size that asks for more is a sign of an undeclared edge or of a neck that these steps do not enter. A mixture of MALA and independence steps then serves. | Argued, Convention for 128 |
| No warp: 200 steps of 32 chains, at most 4 rounds | `CAREFUL_STEPS`, `CAREFUL_ROUNDS` | On a rotated quartic density in 10 dimensions, one round left $\hat R$ at 2.0 to 2.4, and more rounds brought it below 1.03. A round follows while $\hat R > \sqrt 2$ and the largest value falls. | Experiment (spec 3.5) |
| A chain of the warm-up is left out if it ends $10d$ nats below the median, or moves $10^{-6}$ of what the others do | `FAR_BELOW`, `HELD` | A mode that low holds as much mass only if it is $e^{10}$ times wider in every coordinate. Steps of $10^{-6}$ are rounding errors of a held chain. | Argued |
| The start is the last 20 of 25 states of 32 chains | `WARMUP_CHAINS`, `WARMUP_STEPS`, `WARMUP_BURN` | The chains move the draws of a fit toward the target and show places that the kernel does not leave. They do not reach stationarity, which a start does not need. More steps cost 32 evaluations each. | Argued, Convention for the values |
| The refit is compared at 32 states per chain | `REFIT_DRAWS` | 1,024 states average the wait for an accepted proposal. | Convention |
| The warm-up: 16 chains, 320 to 2,560 iterations of 1 to 32 leapfrog steps, acceptance rate 0.8, doubled while 0.6 of the chains climb | `_warmup.py` (`CHAINS`, `STEPS`, `MOST_STEPS`, `LEAPFROGS`, `_ACCEPTANCE`, `_CLIMBING`, `_REFITS`, `_FIRST_STEP`) | 10 of 16 level chains seem to climb with probability 0.23, which costs gradients. At 0.8 in place of 0.6, the warm-up of a splines model stopped short on 3 of 6 seeds. The states only feed a fit. | Argued for 0.23, Experiment (spec 3.5) for 0.6, Convention for the rest |
| A mode is dropped below $e^{-(10 + d)}$ of the largest mass, checked by 500 draws | `auto.SMALL_MASS`, `auto.MASS_DRAWS` | The Laplace mass falls short by about half a nat per dimension for a Student-$t$ mode in many dimensions. With a cut at $e^{-10}$, a $t_5$ mode with half of the mass was dropped at $d = 30$. The drop leaves a note. | Experiment (spec 3.5), Argued for the margin of $d$ |
| The probes for warps start from $\min(16, \max(8, 2d))$ draws | `auto.Auto.tune` | The block detector takes $2d + 1$ gradients at each draw, so the limit bounds its cost at $16(2d + 1)$. Fewer draws miss a dependence that shows at some points alone. | Argued, Convention for 8 and 16 |
| A mode of curvature above $10^7$ is a funnel's neck, if the probes find a funnel | `auto.NECK_CURVATURE` | Chains that start in a neck stay there. Without the test, a run on a funnel in 4 dimensions gave a mean of $-5.57 \pm 0.20$ in place of 0. The curvature alone also dropped narrow Gaussian modes, so the probes must agree. | Experiment (spec 3.5) for the test, Convention for $10^7$ |

### What a change of the weights can cost

MALA, `HMC` and the independence kernel are reversible, and so is a mixture of them with fixed
weights $w_i$. Let another mixture of the same kernels have the weights $w'_i$, and let
$\tau$ and $\tau'$ be the inefficiencies of one function under the two (the asymptotic variance
of its average, over its variance). Then

$$\tau' + 1 \le \max_i \frac{w_i}{w'_i}\,(\tau + 1)$$

for every target and every function. The reason is that
$\langle g, (I - P) g\rangle$, half the mean square move of $g$ in a step, is linear in $P$, so the
second mixture has at least $\min_i w'_i / w_i$ times that of the first. Lemma 32 of Andrieu,
Lee & Vihola (2018, in the appendix of arXiv:1312.6432) turns this into the bound on the
variance. Read from the second mixture to the first, the inequality limits what a change can
gain. It counts steps. Where the steps differ in cost, the factor is also multiplied by the
ratio of the new mean cost of a step to the old one. It does not bound meeting times.

The table gives the largest factor by which $\tau + 1$ can rise or fall.

| Change | Rise | Fall |
|---|---:|---:|
| One mode, weight of the independence proposal from 0 to 0.1 | 1.11 | no limit |
| Several modes, from 0.45 to 0.675 | 1.7 | 1.5 |
| Several modes, from 0.45 to 0.9 | 5.5 | 2.0 |

### Sensitivity of the automatic mode

[`benchmarks/defaults_sensitivity.py`](../../benchmarks/defaults_sensitivity.py) changes one
constant at a time over a factor of 2 on each side of the default, and keeps the tuned MALA
step. The targets have exact draws:

- **normal**: $\mathcal N(0, I)$;
- **skewed**: independent logarithms of Gamma(4) variables, with lighter tails than a normal
  one on the right and heavier ones on the left;
- **two modes**: 0.3 of the mass in a normal mode and 0.7 in a second one at a distance of 8,
  which is normal or a Student-$t_5$;
- **funnel**: $v \sim \mathcal N(0, s^2)$ and $d - 1$ coordinates from $\mathcal N(0, e^v)$.

Each entry holds two numbers. The first is the mean of $\tau - 1$ over 2,000 lag-1 pairs, where
a pair that has not met after 5,000 steps counts as 4,999. The second is the inefficiency, the variance of a long average times its
number of steps over the variance under the target. It is averaged over the coordinates, and
with two modes it is that of the probability of one mode. A replicate with the automatic settings has a length
proportional to the 99% quantile of the meeting time, and the cost of a given precision is
close to proportional to the inefficiency. The standard errors of the means are 1% to 5% of their value where every
pair met. Those of the inefficiencies are roughly 3% for the coordinates, 9% for the probability
of a mode and 15% to 20% on the funnel at $s = 2$. The rows through a warp take the target itself
as the pullback and start from exact draws of it.

| Constant and target | Half | Default | Double |
|---|---:|---:|---:|
| One mode, weight 0.1, skewed, $d = 4$ | 2.84 / 3.50 | 2.74 / 3.44 | 2.53 / 3.10 |
| One mode, weight 0.1, skewed, $d = 10$ | 5.10 / 5.57 | 5.07 / 5.39 | 4.87 / 5.39 |
| One mode, proposal scale 1.4, skewed, $d = 10$ | 5.02 / 5.50 | 5.07 / 5.39 | 5.47 / 5.89 |
| One mode, 4 degrees of freedom, skewed, $d = 10$ | 5.29 / 5.73 | 5.07 / 5.39 | 4.93 / 5.56 |
| One mode, start at 1.3, skewed, $d = 10$ | 4.67 / 5.39 | 5.07 / 5.39 | 5.83 / 5.39 |
| Through a warp, weight 0.15, skewed, $d = 10$ | 5.25 / 5.48 | 5.16 / 5.67 | 4.97 / 5.43 |
| Through a warp, proposal scale 1, skewed, $d = 10$ | 5.71 / 6.29 | 5.16 / 5.67 | 5.39 / 5.91 |
| Through a warp, 5 degrees of freedom (3 and 10), skewed, $d = 10$ | 5.40 / 5.43 | 5.16 / 5.67 | 5.04 / 5.47 |
| Through a Laplace block warp, weight 0.5 (0.25 and 0.75), normal proposal, skewed, $d = 10$ | 5.04 / 5.64 | 5.03 / 5.74 | 5.47 / 6.89 |
| Several modes, weight 0.45, normal modes, $d = 4$ | 3.69 / 10.75 | 2.36 / 5.40 | 1.54 / 1.84 |
| Several modes, weight 0.45, normal modes, $d = 10$ | 4.79 / 13.62 | 3.10 / 6.95 | 1.91 / 3.01 |
| Several modes, weight 0.45, normal and $t_5$ modes, $d = 10$ | 7.87 / 40.52 | 4.92 / 22.86 | 2.89 / 12.95 |
| Several modes, proposal scale 1.25, normal modes, $d = 10$ | 3.37 / 6.75 | 3.10 / 6.95 | 6.82 / 19.28 |
| Several modes, proposal scale 1.25, normal and $t_5$ modes, $d = 10$ | 7.45 / 42.34 | 4.92 / 22.86 | 5.15 / 18.38 |
| Several modes, uniform share 0.1, normal and $t_5$ modes, $d = 10$ | 5.09 / 23.47 | 4.92 / 22.86 | 4.53 / 18.92 |
| Several modes, 5 degrees of freedom (3 and 10), normal and $t_5$ modes, $d = 10$ | 5.26 / 20.36 | 4.92 / 22.86 | 5.25 / 27.03 |
| Several modes, start at 1.25, normal and $t_5$ modes, $d = 10$ | 3.75 / 22.86 | 4.92 / 22.86 | 6.52 / 22.86 |

| Kernel without a warp, in gradients of one chain | Funnel, $d = 10$, $s = 1$ | Funnel, $d = 5$, $s = 2$ |
|---|---:|---:|
| **Default: 0.34, 0.34, 0.17, 0.15** | 57 / 56 | 212 / 260 |
| Short trajectories alone: 0.68, 0, 0.17, 0.15 | 47 / 61 | 162 / 320 |
| Long trajectories alone: 0, 0.68, 0.17, 0.15 | 68 / 59 | 272 / 314 |
| Half of the MALA steps: 0.3825, 0.3825, 0.085, 0.15 | 70 / 60 | 257 / 323 |
| Twice the MALA steps: 0.255, 0.255, 0.34, 0.15 | 44 / 59 | 156 / 244 |
| Three times the MALA steps: 0.17, 0.17, 0.51, 0.15 | 38 / 58 | 130 / 218 |
| Half of the independence steps: 0.37, 0.37, 0.185, 0.075 | 72 / 80 | 267 / 344 |
| Twice the independence steps: 0.28, 0.28, 0.14, 0.3 | 41 / 51 | 152 / 202 |
| Acceptance rates 0.8 and 0.574 | 39 / 49 | 135 / 358 |
| Acceptance rates 0.9 and 0.8 | 42 / 52 | 149 / 246 |
| Acceptance rates 0.975 and 0.95 | 71 / 79 | 344 / 355 |

The entries show which constants matter on these targets:

- **The weight of the independence proposal with several modes.** At 0.9 in place of 0.45, the
  99% quantile falls from 10 to 5 on normal modes at $d = 4$ and from 43 to 21 with a $t_5$
  mode at $d = 10$. The inefficiency of a mode's probability falls by factors of 2.9 and
  1.8. With the $t_5$ mode, that of the other coordinates rises from 8.5 to 15.8, because
  proposals are rarely accepted in its tails and MALA moves the chains there. The default is a
  compromise between the two kinds of function.
- **The weight of the independence proposal with one mode.** The cost is flat. Without the
  component, the numbers on the skewed target at $d = 10$ are 5.24 and 5.70. The component
  matters for rare pairs. With weight 0, 1 of 2,000 pairs had not met after 5,000 steps at
  $d = 4$, and more on [targets with lighter tails](#light-tails-and-narrow-peaks).
- **The kernel without a warp.** On the two funnels, three times the MALA steps lower the mean
  gradients until a meeting by factors of 1.5 and 1.6. The inefficiency does not change by more
  than its error. Twice the independence steps lower both numbers, and lower acceptance rates
  also lower the cost of a pair. On steeper targets, such as models with one to four unknown
  scales, either change of the weights shortens the meeting times as well. Whole runs
  then need at least as many evaluations for a given precision. Lower rates lengthen the
  longest meeting times on some targets (#294).
- **The proposal through a Laplace block warp.** The mode takes the proposal that is accepted
  more often. On the skewed target at $d = 4$ this is the normal one, whose weights are
  unbounded there. The 99% quantile is 13 with it and 8 with the $t_5$.
- **The scale of a proposal.** Over two normal modes at $d = 10$, a proposal twice as wide has
  2.2 times the mean and 2.8 times the inefficiency. With a $t_5$ mode, one half as wide has 1.5 and
  1.9 times. Around one mode, a factor of 2 moves the mean by at most 16%.
- **The degrees of freedom and the uniform share.** They move the mean by less than 15%.

### Light tails and narrow peaks

The parts `relaxation` and `light_tails` of the same script give these tables. In one dimension
a kernel is a small matrix on a grid, and its spectral gap needs no random numbers. The first
two tables give $1/\mathrm{gap}$, in steps. The largest inefficiency of a function is at most
$2/\mathrm{gap} - 1$. The walls have a density proportional to $\exp(-x^2/2 - x^4/4)$. The narrow
peak is an equal mixture of $\mathcal N(0, 0.3^2)$ and $\mathcal N(0, 2^2)$. With two modes, the
second one is normal, at a distance of 10, and holds 0.6 of the mass.

| One mode, weight | 0 | 0.05 | 0.1 | 0.2 |
|---|---:|---:|---:|---:|
| Normal | 2.1 | 2.0 | 2.0 | 1.8 |
| Walls | over $10^{10}$ | 24.1 | 12.2 | 6.2 |
| Narrow peak | 12.2 | 12.2 | 12.3 | 12.6 |

| Two modes, weight | 0.45 | 0.675 | 0.9 |
|---|---:|---:|---:|
| Normal | 2.6 | 1.7 | 1.3 |
| Walls | 2.8 | 1.9 | 1.4 |
| Narrow peak | 8.2 | 11.2 | 25.8 |

The Gaussian at the narrow peak misses the wide part, where only MALA moves. So the weight that
costs least depends on how well the modes are fitted.

In many dimensions, each entry gives the number of 2,000 lag-1 pairs from the fitted start that
had not met after 5,000 steps, and the 99% quantile of $\tau - 1$:

| Target | Weight 0 | 0.05 | 0.1 | 0.2 |
|---|---:|---:|---:|---:|
| Walls in each of 30 coordinates | 15 / 558 | 0 / 70 | 0 / 70 | 0 / 69 |
| `parallax` of `telescopic.testsuite`, $d = 51$ | 12 / 319 | 0 / 85 | 0 / 82 | 0 / 102 |

## The detectors of warps

A detector chooses a warp before the run, and the kernel leaves the target invariant through
every warp ([Fitting the kernel to the target's shape](../concepts/shape.md)). The rules are in the
docstrings and in [section 5.9](spec.md#59-pullback-through-a-warp-r-ker-warp) of the
specification. Small constants of one module share a row.

| Choice and value | Where | Reason, with its setting | Evidence |
|---|---|---|---|
| Exponential warp: an exponent of 0.15 to 10 per standard deviation of the driver, in 0.4 of the coordinates, from two halves that agree to 35% | `warps/detect.py`, arguments and body of `detect_exponential_warp` | For a funnel the two halves give the same exponent. A threshold below 0.15 finds weak funnels that need no warp, and a larger one misses some that do. | Argued for the agreement, *no record* for 0.15, 0.4 and 0.35 (#293) |
| Exponential warp: slices 1.5 standard deviations apart, halved at most 4 times, 12 rounds, probes within 8 standard deviations | `_SLICE`, `_SLICE_TRIES`, `_CENTER_ROUNDS`, `_REACH` in `warps/detect.py` | At 1.5, a precision that is linear in the driver, as along a banana, fails the agreement of the halves at every exponent from 0.15. Without the rounds toward the conditional modes, a funnel was missed on 8 of 200 seeds. | Argued for 1.5, Experiment (spec 5.9) for the rounds, Convention for the rest |
| Shear: 6 points within 1.8 standard deviations, 45% of the variance explained, a strength from 0.15 to $10^4$, a curvature that varies by at most 1.25, 8 parents tested and 2 kept | `_SHEAR_GRID`, `_SHEAR_VARIATION`, `_SHEAR_PARENTS` and body of `detect_polynomial_shear` in `warps/detect.py` | Along a quadratic ridge the curvature is constant. Near a funnel's neck it grows exponentially, which 1.25 and $10^4$ exclude. The 8 parents bound the cost at $54d + 1$ gradients. | Argued for 1.25, $10^4$ and 8, *no record* for 45%, 0.15 and 2 (#293) |
| Gaussian block: tests to $10^{-6}$, sides to 30 nats, refinement to $10^{-2}$ within 20 nats, at most $10^{-6}$ of the driver's mass unchecked, a spike of 1 nat in 7 by 64 draws | `warps/_block_detect.py` | For a block that is Gaussian given the driver, differences of the gradient are exact up to rounding, so a small tolerance tells it from other blocks. Past 30 nats the density is $10^{-13}$ of its maximum. | Argued for the exactness, Experiment (spec 5.9) for the cuts |
| Reference marginal at probabilities 0.05, 0.25 and 0.5 | `_MARGINAL_P` in `warps/_block_detect.py` | The neck of a funnel is the lower tail of its driver, which a run misses first. The upper tail is left unchecked. | Argued, Experiment (spec 7.4) |
| Laplace block, search before the warm-up: 8 candidates, 3 rounds, 5 values, 4 directions, 256 draws, and effective shares of 0.1, 0.5 and 0.9 | `warps/_laplace_detect.py` | By the bounds of the row on `GOOD_FIT`, the independence step accepts at least 0.05, 0.29 and 0.76 of its proposals at these shares. Larger numbers of candidates cost more gradients. | Proved for the bounds (`Tuning/Share.lean`), Argued for the candidates, Convention for the other numbers |
| Laplace block, search after the warm-up: a coordinate can be a driver if it takes 0.05 off the variances of the others' log curvatures in all, where one variance counts as at most 4 | `_LEAST`, `_LARGE` in `warps/_laplace_draws.py` | An effect takes off nothing where the groups are independent given their scales. At most half of the coordinates can be drivers. At 0.05, the picks for 4, 8 and 16 scales with logistic data were exactly the scales. A limit on a single curvature missed a scale of 200 well-measured effects, which takes 0.005 off each. | Argued, Experiment (spec 5.9) for 0.05, Convention for 4 |
| Laplace block, search after the warm-up: differences of the gradient over 0.01 of the draws' spread | `_NUDGE` in `warps/_laplace_draws.py` | The second differences give how each coordinate changes the curvatures. At 0.001 those of a `float32` gradient are rounding errors. | Argued |
| Laplace block, search after the warm-up: 1, 2, 4, 8 and more drivers while the rate of acceptance rises by a factor of 1.05, then the fewest within that factor of the best. It ends at 4 without a warp where pairs meet soon without one and the next set would not hold all drivers | `_NEAR`, `_FEW` in `warps/_laplace_draws.py` | Each step doubles the drivers, so the last set costs more than all before it. Drivers that gain less than 1.05 made pairs meet 4 times later on the motorcycle model. On the item response model, no set of up to 23 drivers gave a warp, and the search for one took 4 million gradients. | Experiment (spec 5.9) on one model each, Convention for the values |
| Laplace block, search after the warm-up: two axes of the drivers share a grid if their interaction adds 0.05 to the variance of the log weights at 1.5 standard deviations. At most 3 share one | `_INTERACT`, `_CORNERS` in `warps/_laplace_grid.py`, `_MOST_JOINED` in `warps/_laplace_draws.py` | A warp whose axes interact and have a grid each puts the block in the wrong place where two drivers are both far from the center. The rate of acceptance hardly shows that: on the pilots model, with the modes and factors added up, it was 0.80 to 0.88, and the estimates from wide starts gave the lowest 5% of a scale 0.029 of the mass. With one grid they give it 0.048. The nodes of a grid grow as a power of its drivers. A grid of 4 took 830,000 gradients on the motorcycle model and did not raise the rate. | Experiment (spec 5.9) for 3, Convention for the other values |
| Laplace block, search after the warm-up: of the warp whose modes and factors add up over the grids and the one whose precisions do, the one whose draws a settled chain accepts more often, or the first one whose rate is within a factor of 1.1 of 1, or that leaves 4 times less interaction between the grids than the other, which counts as at least 0.05 | `_closer`, `_CLEARLY`, `_ENOUGH` in `warps/_laplace_draws.py` | Precisions, and precisions times means, add up over the factors of a product of Gaussians. So that sum is exact at the nodes for groups of Gaussian effects with a scale each that share a mean or data, on axes that move the drivers of one group each. Where two scales act on the same effects, the log scales add up. On the election model the precisions' sum raised the effective share of the warp's draws from 1% to 86%. The rate is measured on draws of the whole warp, so it counts what the grids hold as well as what the sum leaves out. Where one sum is clearly the closer or its warp good enough, building only that one halves the search on random models. | Argued, Experiment (spec 5.9) for the gain and for choosing by the rate |
| The precisions' sum is used where $\sum_i \lvert (L^{-1})_{ji} \rvert \sqrt{s_i}$ is below $10^5$ for every $j$, with $s_i$ the sum of the sizes of the terms of $P_{ii}$ | `_LEAST` in `warps/_precision_sum.py` | Rounding errors of $e$ relative to those sizes change $L_{jj}$ by at most about $10^{10} e$ of it, so about $10^{-6}$. Elsewhere the modes and factors add up, and the map is a bijection with either. | Argued |
| Laplace block, search after the warm-up: 8 starts of a climb, 3 sets checked for mass that they miss, at most 0.1 of a driver's mass on curves off the grid and 0.01 past an end or at another maximum | `_TRIED`, `_CHECKED`, `_CURVED`, `_ALLOWED` in `warps/_laplace_draws.py` | The kernel's own steps follow mass off the grid, so the allowance costs time. Without the 0.01, a centered model lost the warp of its right drivers, because rounding hides the block's mode at a small scale. | Experiment (spec 5.9) for the need of an allowance, Convention for the values |
| Laplace block, grid: 12 nats to a side, 18 to a corner, at most 14 nodes to a side, first steps of 1 to 1.2 standard deviations that grow by 1.4, at most $5 \times 10^{-4}$ of mass past an end | `warps/_laplace_grid.py` | At 12 nats the density is $6 \times 10^{-6}$ of its maximum. On the motorcycle model with 4 drivers on one grid, corners at 12 nats halved the acceptance of independent draws. | *No record* beyond the comment in the module |
| At most 4 drivers on one grid, with 513, 129, 65 and 33 fine nodes per driver | `_FINE_NODES` in `warps/laplace.py` | The grid is a product, and $33^4$ is 1.2 million points. With `groups`, each group has a grid of its own, and the number of drivers has no fixed limit. The map itself is valid for any number. | Argued |
| Reference tails of Student-$t_3$ for the marginal of a driver | `_TAIL_DF` in `warps/laplace.py` | Let the driver have a tail $P(\lvert\theta\rvert > x)$ of order $x^{-\nu}$. In the coordinate $u$ that the $t_3$ gives, its log-density falls as $-\nu u^2/6$. So its tails are no heavier than Gaussian ones in kind for every $\nu > 0$, and the weights of an $\mathcal N(0, 1)$ proposal stay bounded for $\nu > 3$. | Argued |
| A share of $10^{-6}$ of that reference in the fitted marginal | `_FLOOR` in `warps/laplace.py` | The share keeps the map invertible in floating point. Where it exceeds the target's density, the target has a mass of at most the share. With 0.03, the intervals of a banana covered in 53 of 100 runs. | Proved for the mass ([`measure_share_le`](../../proofs/README.md#the-kernels)), Experiment (spec 5.9) for the size |
| The checks for mass that a fit misses: modes within 10 nats and beyond 2 standard deviations, 8 ends, 6 directions, 8 steps, 3 climbs, at most $5 \times 10^{-3}$ off the grid | `warps/_laplace_missed.py` | At 10 nats, another mode holds less than $5 \times 10^{-5}$ of the first's mass. The checks see only what a point or a walk reaches. More directions cost more gradients. | Argued for 10 nats, Convention for the rest |
| Newton's method for the block's mode: 30 iterations, 12 cuts, 8 chord steps, tolerances $10^{-3}$, $10^{-2}$ and $10^{-11}$ | `warps/_laplace_marginal.py` | A node that is computed poorly worsens the fit, which is then measured by draws. | Convention |
| The tail of a Gaussian block's driver is exponential from a ratio of 100 | `_TAIL_Z` in `warps/block.py` | The ratio is $b/\sqrt c$ for a log-density that falls as $bt + ct^2/2$. At 100, the quadratic part adds $5 \times 10^{-5}$ to the exponent over the distance in which the density falls by $e$. | Argued |

## Control variates

These thresholds read the replicates. The decision for a fold reads the other folds alone, and
a fold's own replicates have a mean of 0 in the Stein terms, so each decision keeps the mean
([`crossFitEstimate_unbiased`](../../proofs/README.md#control-variates)). The number of
replicates is fixed before the run.

| Choice and value | Where | Reason, with its setting | Evidence |
|---|---|---|---|
| 4 folds | `control_variates._FOLDS` | Each fit uses 3/4 of the replicates. Over nine targets, intervals covered 0.937 at $R = 128$ and 0.947 at $R = 512$, at 2.65 and 2.81 times the median efficiency of the plain estimate. More folds cost one least-squares fit each. | Experiment (#300), Convention for the number |
| Applied from $\max(10d, 40)$ replicates | `control_variates._why_plain` | The fit has $2d + 1$ coefficients, so a fold then has at least 3.3 training replicates for each. Below about $10d$, the adjusted estimate was less accurate than the plain one. | Argued, *no record* for the value |
| A fold is left unadjusted where a Stein term has a mean too far from 0, with a false-alarm rate of $10^{-3}$ | `control_variates._FALSE_ALARM` | The rate is split over the 4 folds and the $2d$ terms. In a valid run with finite second moments, the test rejects some fold with a probability of at most $10^{-3}$ in the limit $R \to \infty$. | Proved for the limit ([`Errors/FalseAlarm.lean`](../../proofs/Telescopic/Errors/FalseAlarm.lean)), Convention for the rate |
| A fold is left unadjusted where one training replicate holds more than half of a Stein term's variance | `control_variates._cross_fit` | Under heavy tails, the adjusted interval covered less than the plain one. The largest share tends to 0 when the variance is finite, so the rule vanishes as $R$ grows. | Proved for the limit ([`Errors/Largest.lean`](../../proofs/Telescopic/Errors/Largest.lean)), *no record* for one half |
| A column keeps its weights where the leave-one-out error beats that of the mean | `control_variates._guarded_least_squares` | The rule compares two errors of the same kind and has no free threshold. | Argued |

## The thresholds of the warnings

[Warnings and errors](../reference/warnings.md) gives the exact triggers, their meaning and the
measured rates. A warning that stays silent does not show that a run is right.

| Choice and value | Where | Reason, with its setting | Evidence |
|---|---|---|---|
| `late`: more than 0.25 of the pairs unmet at $k + L$ | `diagnostics.issues` | On $\mathcal N(0, I)$ with the random walk, the fraction at the automatic `k` had a median over pilots of 0.030 at $d = 10$ and 0.064 at $d = 30$, and a 95% quantile of 0.10 and 0.125. A threshold of 0.05 fired on a quarter to a half of such runs. | Experiment (D-R5 and D-R6 of `notes/reviews/design-review.md`) |
| `variance`: one replicate holds more than $\max(1/2, 160/(R + 159))$ of a variance | `diagnostics.issues` | The share tends to 0 as $R \to \infty$ for values of finite variance. The limit gives no rate, so the second term, 160 times the mean squared deviation of the others, covers small $R$. It fired in at most 2 of 400 runs of any one case, on Gaussian targets, a banana and a Gibbs sampler. | Proved for the limit ([`Errors/Largest.lean`](../../proofs/Telescopic/Errors/Largest.lean)), Experiment (spec 7.4) for 160 and one half |
| `tail`: Hill's index below 2 | `diagnostics.issues` | 2 is the exponent at which the variance of the estimate of a bounded function becomes infinite. An exponential tail has an index of at least $\log 10 = 2.3$ at a threshold that a tenth exceeds, whatever its rate. A geometric tail with a meeting probability of at most 0.2 per step also stays above 2. For quicker meetings of pairs that are apart at the lag, the limit computes to at least 2.6. | Proved for the first two laws ([`Diagnostics/Tail.lean`](../../proofs/Telescopic/Diagnostics/Tail.lean)) |
| `tail`: the largest tenth of the values | `Result._diagnostics` in `results.py` | Hill's estimate needs a share that falls to 0 as $R$ grows, and the fixed share does not. A smaller share raises the bound $\log(1/s)$ and the noise. | Convention |
| `tail`: from 500 pairs that met | `Result._diagnostics` in `results.py` | The tenth then holds 50 values, and the relative standard deviation of the index is about $1/\sqrt{50} = 0.14$. | Argued |
| `tuning`: $\hat R > \sqrt 2$ | `diagnostics.tuning_disagreement` | There the variance of the chains' means equals the variance within the chains. It is a test for separated modes. It tolerates a pilot that has not converged, which costs speed alone. | Argued (#6) |
| `wide`: a start more than 30 times as wide as the target | `diagnostics.WIDE_START` | Over 200 seeds a case, the largest width was 21.5 from starts 10 times as wide as the target. Most starts 100 times as wide exceeded 30. | Experiment ([Measured rates](../reference/warnings.md#measured-rates)) |
| `slow`: a pair unmet after $\max(10^4, 10\max(L, m))$ steps | `diagnostics.slow_pair_threshold` | With the automatic settings and $k \ge 100$ this is $100k$. If the tail were geometric with a share of 0.01 past `k`, a pair would pass $100k$ with probability $10^{-200}$. So the warning shows a second, slower scale. | Argued, Convention for the factor |
| `marginal`: a chance below $2\Phi(-4) = 6.3 \times 10^{-5}$ | `diagnostics._MARGINAL_CHANCE` | The cutoff is four standard errors for normal estimates. For replicates that are all 0, the chance is at most $(1 - p)^R$ when every estimate lies in $[0, 1]$. It fired in 1 of 1,998 runs through the Gaussian block warp. | Proved for equal replicates ([`Diagnostics/Absent.lean`](../../proofs/Telescopic/Diagnostics/Absent.lean)), Experiment (spec 7.4), Convention for 4 |
| The upper limit for the fraction of late pairs is at 95% | `Result._diagnostics` in `results.py` | The limit covers the true probability at every $R$, for pairs that are independent and a `k` fixed before the run. | Proved ([`Diagnostics/UpperLimit.lean`](../../proofs/Telescopic/Diagnostics/UpperLimit.lean)), Convention for 95% |
| A finite penalty is a fall of more than $10^5$ nats of which the gradient explains less than 0.01 | `target.PENALTY`, `target.EXPLAINED` | Users return values such as $-10^{10}$ in place of $-\infty$. A smooth density that falls that far has a gradient that explains the fall. | Argued |
| The target check: 8 points, tolerances $10^{-6}$ ($10^{-3}$ in float32) and 10 times the measured rounding, a warning from 0.01 nats | `_target_check.py` | The tolerances lie above the rounding of long sums. A difference of 0.01 nats changes a density by 1%. | Argued ([spec 6.7](spec.md#67-plans-and-checkpoints-r-exec-8)), Convention for 8 points |
| Declared bounds: 25 draws may move by 0.01 of their standard deviation, and a start is redrawn at most 1,000 times | `sampler.BOUNDS_DRAWS`, `sampler.MAX_ROUNDING`, `initial.MAX_DRAWS` | An error of 0.01 adds $10^{-4}$ to a relative variance. A start with a share 0.01 of its mass inside the bounds fails once in 23,000 starts. | Argued |
| Two calls of `init` with equal generators must agree within $10^{-9}$ | `sampler.INIT_ROUNDING` | A start that ignores its generator repeats itself on a pool. The tolerance is above the rounding of a sum over threads. | Argued |
| A warning above 1 GB of memory, at 3 times the stored bytes | `CoupledSampler._check_memory`, `sampler.PEAK_PER_STORED` | The factor bounds the measured peak of a run and its first estimates from $d = 2$ on. | Experiment (`notes/experiments/i73_memory_peak.out`), Convention for 1 GB |

## Constants of the arithmetic and of the execution

These constants change rounding, memory or wall time.

| Values | Where | Reason | Evidence |
|---|---|---|---|
| Ridges of $10^{-10}$ and $10^{-12}$ times each variance, factorizations every $\lceil d/20\rceil$ steps, differences with a step of at most 0.01 standard deviations, 256 steps of random numbers at a time | `tuning.py` | A ridge relative to each variance does not depend on units. The stride bounds the stored states at about $400d$. The error of a central difference is of order the squared step. | Argued, Experiment (#34) |
| 256 pairs advanced together, full second moments up to $d = 100$ | `engine.LANES`, `engine.FULL_MOMENTS` | At 1,000 replicates, 256 pairs at a time ran 1.27 to 2.31 times faster than 64. 1,024 ran faster still, and then a first Ctrl-C comes after every replicate has started. At $d = 1{,}000$, the full second moments of 256 pairs would take 2 GB. | Experiment (#52), Argued |
| 4 chunks per worker, at most 1,024 replicates in each, a poll every 0.1 s | `_parallel.py` | Several chunks per worker let the workers finish together. The limit bounds the memory of a chunk. | Experiment (#52, #179) |
| Batches of at most $2^{22}$ numbers, $2^{27}$ for the factors of a grid | `warps/` | They bound memory at 32 MB a batch and 1 GB a grid. | Argued |
