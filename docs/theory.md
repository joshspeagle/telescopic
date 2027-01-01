# Theory

This page derives the estimators that telescopic computes from pairs of coupled Markov
chains, states what they guarantee, and gives the rules that choose their settings. The
methods are those of Glynn & Rhee (2014) and Jacob, O'Leary & Atchadé (2020, JOA20),
with the lag of Biswas, Jacob & Vanetti (2019, BJV19) and the tuning rules of Atchadé &
Jacob (2024, AJ24). The code and its docstrings use the notation that the page defines.

## Coupled chains

$\pi$ is the target, $P$ a Markov kernel that leaves $\pi$ invariant, and $\pi_0$ the
initial distribution. $\pi_t$ is the law of $X_t$ when $X_0 \sim \pi_0$ and each step
follows $P$.

A **coupling** $\bar P$ of $P$ with itself moves a pair of points so that each point, on
its own, moves according to $P$:

$$\bar P\big((x, y), A \times \mathbb R^d\big) = P(x, A), \qquad
\bar P\big((x, y), \mathbb R^d \times A\big) = P(y, A).$$

A coupling can make the two points equal with positive probability, which no pair of
independent chains does on a continuous space.

With a lag $L \ge 1$, a replicate runs one pair of chains:

1. Draw $X_0$ and $Y_0$ from $\pi_0$ independently.
2. Draw $X_t \sim P(X_{t-1}, \cdot)$ for $t = 1, \dots, L$.
3. Until $t$ reaches the run length $m$ with the chains equal: while
   $X_t \ne Y_{t-L}$, draw
   $(X_{t+1}, Y_{t+1-L}) \sim \bar P\big((X_t, Y_{t-L}), \cdot\big)$; once
   $X_t = Y_{t-L}$, draw $X_{t+1} \sim P(X_t, \cdot)$ and set $Y_{t+1-L} = X_{t+1}$.

The **meeting time** is $\tau = \inf\{t \ge L : X_t = Y_{t-L}\}$, so step 3 ends at
$t = \max(\tau, m)$. Equality is exact: telescopic compares the coordinates with `==`
and never uses a tolerance. After the meeting it simulates $X$ alone, so
$X_t = Y_{t-L}$ for every $t \ge \tau$.

Each chain on its own is an ordinary Markov chain with kernel $P$ started from $\pi_0$, so
$X_t$ and $Y_t$ both have the law $\pi_t$.

## The telescoping sum

For a test function $h$, write $\Delta_t = h(X_t) - h(Y_{t-L})$. If
$\mathbb E[h(X_t)] \to \pi(h)$, then for any $k \ge 0$

$$\pi(h) = \lim_{n \to \infty} \mathbb E[h(X_{k+nL})]
= \mathbb E[h(X_k)] + \sum_{j \ge 1}
\big(\mathbb E[h(X_{k+jL})] - \mathbb E[h(X_{k+(j-1)L})]\big).$$

$X_{k+(j-1)L}$ and $Y_{k+(j-1)L}$ have the same law, so each difference is
$\mathbb E[\Delta_{k+jL}]$. Since $\Delta_t = 0$ for $t \ge \tau$, the sum inside the
expectation has finitely many nonzero terms, and when $\tau$ has enough moments the sum
and the expectation can be exchanged:

$$\pi(h) = \mathbb E[H_k], \qquad H_k = h(X_k) + \sum_{j \ge 1} \Delta_{k+jL}.$$

$H_k$ is an unbiased estimator of $\pi(h)$ that each replicate computes in finite time.
Its first term is an ordinary MCMC draw after $k$ steps. The rest corrects its bias.

## The time-averaged estimator

Averaging $H_l$ over $l = k, \dots, m$ keeps the unbiasedness and usually lowers the
variance:

$$H^{(L)}_{k:m} = \frac{1}{m-k+1}\sum_{l=k}^{m} H_l
= \mathrm{MCMC}_{k:m} + \mathrm{BC}_{k:m},$$

$$\mathrm{MCMC}_{k:m} = \frac{1}{m-k+1}\sum_{t=k}^{m} h(X_t), \qquad
\mathrm{BC}_{k:m} = \frac{1}{m-k+1}\sum_{t=k+L}^{\tau-1} v_t\,\Delta_t.$$

The difference $\Delta_t$ enters $H_l$ when $t - l$ is a positive multiple of $L$, so its
weight $v_t$ counts the $l \in [k, m]$ with $l = t - jL$ for some $j \ge 1$. The
conditions $j \ge 1$, $j \le (t-k)/L$ and $j \ge (t-m)/L$ give

$$v_t = \Big\lfloor \frac{t-k}{L} \Big\rfloor
- \Big\lceil \frac{\max(L,\, t-m)}{L} \Big\rceil + 1.$$

With $L = 1$, $v_t/(m-k+1) = \min\big(1, (t-k)/(m-k+1)\big)$ (JOA20, eq. 2.1).
$\mathrm{MCMC}_{k:m}$ is the usual average after a burn-in of $k$ steps, and
$\mathrm{BC}_{k:m}$ is zero when the chains meet within $k + L$ steps.

**Thinning.** Averaging over any set $S \subseteq \{k, \dots, m\}$ also gives an unbiased
estimator, $H_S = |S|^{-1}\sum_{l \in S} H_l$. The argument `thin` $= s$ uses
$S = \{k, k+s, k+2s, \dots\} \cap [k, m]$, and $\Delta_t$ then has the coefficient

$$c_t = |S|^{-1}\,\#\{l \in S : l \le t - L,\ L \mid (t - l)\},$$

which is $v_t/(m-k+1)$ when $s = 1$. Thinning stores fewer points. It does not shorten
the run, which still ends at $\max(\tau, m)$.

## Signed measures

Each replicate's estimator is the integral of $h$ against a signed measure,

$$\hat\pi = \sum_{l \in S} |S|^{-1}\,\delta_{X_l}
+ \sum_{t = \min S + L}^{\tau - 1} c_t\,\big(\delta_{X_t} - \delta_{Y_{t-L}}\big),$$

so that $\hat\pi(h) = H_S$ for every $h$. telescopic stores these atoms and weights, so
any test function can be applied after the run. The weights sum to 1, and some are
negative, so an estimate can fall outside the range of $h$. A replicate stores at most
$|S| + 2\max(0, \tau - \min S - L)$ atoms, since atoms with $c_t = 0$ are dropped.

## Cost

A replicate uses $C = L + 2(\tau - L) + \max(0, m - \tau)$ applications of the kernel,
counting a coupled step before the meeting as two. Its **relative cost** is the mean cost
divided by $m - k + 1$, the number of averaged states: the cost per averaged state,
against about 1 for an MCMC average without burn-in. The **inefficiency** of the
estimator is $\mathbb E[C]\,\mathbb V[H_{k:m}]$ (Glynn & Whitt 1992; JOA20 §3.1): at a
fixed budget of kernel applications, the variance of the average over replicates is the
inefficiency divided by the budget, so it is the figure to minimize when comparing kernels
or settings. Kernels differ in the log-density and gradient evaluations per application,
so telescopic also counts those, and the wall time.

## Guarantees and their limits

**Guaranteed:**

- **Unbiasedness:** $\mathbb E[H^{(L)}_{k:m}] = \pi(h)$ for every $0 \le k \le m$,
  $L \ge 1$ and every $\pi_0$ from which the chain converges, provided that the coupling
  preserves both marginals, the pair stays together after meeting, and one of the two sets
  of conditions below holds. In practice they ask for meeting times with light tails and
  for an $h$ with enough moments. From 500 replicates on, a run checks the tail of the
  meeting times that it has seen: `result.diagnostics()["tail_index"]` estimates the tail
  index and the `tail` warning fires below 2, the threshold of a finite variance for a
  bounded $h$
  ([Heavy-tailed meeting times](reference/warnings.md#heavy-tailed-meeting-times-tail)).

  Both sets ask for $p > 1$ moments of $h$ and bound the tail of the meeting time by an
  exponent $\kappa$. The estimate is unbiased if $\kappa > p/(p-1)$. Its variance is finite
  if also $p > 2$ and $\kappa > 2p/(p-2)$. For a bounded $h$ the thresholds are 1 and 2.
  - Along the chain: $\mathbb E[h(X_t)] \to \pi(h)$ as $t \to \infty$,
    $\sup_t \mathbb E|h(X_t)|^p < \infty$, and $P(\tau > t) \le K t^{-\kappa}$. Middleton
    et al. (2020, Thm. 1) prove the finite variance, with $p = 2 + \eta$ and
    $\kappa > 2(2/\eta + 1)$, and JOA20 (Prop. 3.1) for geometric tails, which meet every
    threshold.
  - Under the target: $P$ leaves $\pi$ invariant, $h \in L^p(\pi)$, $d\pi_0/d\pi \le M$,
    $X_0$ and $Y_0$ are independent, as in every run, and
    $\mathbb E[\tau'^\kappa] < \infty$ for the meeting time $\tau'$ of two chains started
    independently from $\pi$ and coupled without a lag. The convergence of
    $\mathbb E[h(X_t)]$ follows from these conditions. Douc et al. (2022, Thm. 17) prove
    both statements, and also ask that $P$ is $\pi$-irreducible.

  A start wider than the target, which
  [the guide recommends](guide/initial-distribution.md#choosing-one), does not meet
  $d\pi_0/d\pi \le M$. For $\pi = \mathcal N(0, 1)$ and $\pi_0 = \mathcal N(0, 10^2)$ the
  ratio grows as $e^{0.495 x^2}$. The first set covers such a start, and most of what it asks
  comes with the kernel. The proposals of the package's kernels reach every region, so a
  chain that starts anywhere finds the target, and the two chains of a pair land in the same
  region again and again until they meet. Suppose that the density of the target is finite at
  every point and has a finite and positive integral. The law of $X_t$ then converges to $\pi$
  in total variation and the pairs meet with probability 1 in these cases:
  - the random walk, MALA and `TamedMALA`, from every start, one point included;
  - a Gibbs kernel, from every start, when the joint density is positive everywhere and has a
    finite integral over each block at every value of the other coordinates. The law converges
    with every coupling. Meeting with probability 1 is proved for the coupling `"maximal"`
    alone, and `"crn"` can leave pairs that never meet;
  - the independence kernel, when the proposal has a positive density wherever $\pi$ does. The
    start can be any law with a density relative to $\pi$, or any point where the density of the
    proposal is positive. A chain never leaves a point where the target's density is positive and
    that of the proposal is 0;
  - `HMC`, from every start with a density, and from a single point, as with
    `Empirical` starts, when the log-density bends downward by a bounded amount, as it does with a
    Lipschitz gradient;
  - a mixture of a random walk, MALA or `TamedMALA` with independence kernels, from every
    start;
  - each of these kernels run through a warp, when the pulled-back density meets its condition
    and the start lies in the image of the warp.

  These are the kernels that the automatic mode chooses, except those that take a share of
  their steps with `HMC`, as the strategy `pilot` does. For them the condition is that the start has a density, or that the
  random-walk step of `HMC` is accepted with a probability of at least some $a > 0$ from every
  state.

  What remains to assume is the tail of the meeting time, as a finite sum of powers of
  $\mathbb P(\tau > t)$, and the moments of $h$ along the chain, with which
  $\mathbb E[h(X_t)] \to \pi(h)$ follows. A kernel of your own needs its own argument that it
  reaches the whole target ([The rules](guide/custom-kernels.md#the-rules)). The repository
  proves these cases in Lean, in `proofs/Telescopic/Convergence`.

  The thresholds of the first set are the lowest possible. At $p/(p-1)$ or below, some
  chains meet its other conditions and their estimates have no finite mean. At $2p/(p-2)$ or
  below, some meet them and their estimates have an infinite second moment. The
  repository proves both sets, for every lag, and these limits in Lean, in
  [`proofs/`](https://github.com/joshspeagle/telescopic/tree/main/proofs). It also proves
  there that the package's kernels leave $\pi$ invariant and that their couplings preserve
  both marginals, in exact arithmetic. How fast the chains meet depends on the target, and
  the proofs bound it under some conditions. For telescopic's independence kernel, the meeting times have a
  geometric tail when the weights $\pi/q$ are bounded. When the weights are unbounded where the
  kernel proposes, and the proposal and the start have densities, no coupling gives a geometric
  tail. When a chain in its stationary law seldom crosses between two regions, and a start with a
  bounded density with respect to $\pi$ gives mass to both, some pairs stay apart for long under
  every coupling.

  A target density $f$ with a pole, such as a Gamma density of shape below 1 at 0, is
  another case without a geometric tail. Let $q_{\max}$ be the largest value of the
  proposal density of the random walk, MALA or `TamedMALA`. An accepted move from $x$ to
  $y$ has a density of at most $q_{\max} f(y)/f(x)$, so a chain leaves $x$ with probability
  at most $q_{\max}\int f/f(x)$. While the first chain stays at a point, the second lands
  on that point with probability 0, so under every coupling

  $$\mathbb P(\tau > n + L) \ge
  \mathbb E\Big[\Big(1 - \frac{q_{\max}\int f}{f(X_L)}\Big)_+^{\,n}\Big],$$

  which no geometric rate bounds when $f(X_L)$ exceeds every value with positive
  probability. For two chains started from a Gamma density of shape $a < 1$, the right
  side falls as $n^{-a/(1-a)}$, so $\mathbb E[\tau]$ is infinite for $a \le 1/2$. The
  repository proves the bound by the probability that the first chain stays
  (`IsReplicate.lintegral_stay_pow_le`).
  [What makes meeting times heavy-tailed](guide/kernels.md#what-makes-meeting-times-heavy-tailed)
  lists the cases of each kernel with their remedies.

  A fast meeting does not show convergence. A kernel that cannot leave the region where
  it starts, such as a Gibbs sampler on two squares that share no coordinate value, meets
  there and estimates the expectation over that region alone, and the guarantee does not
  hold. A kernel that can leave only by a rare move, such as a random walk whose steps
  are much shorter than a gap in the support, can meet the conditions and be unbiased, but
  the replicates that carry the correction are too rare to occur in a run, so the
  estimate is confidently wrong at any practical number of replicates
  ([When unbiased is not enough](tutorials/failure-modes.md)). An independence proposal
  tuned to one of two well-separated modes, mixed with such a random walk, is another
  such kernel, whose pairs meet within a few tens of steps
  ([A tuned proposal that covers one mode](tutorials/failure-modes.md#a-tuned-proposal-that-covers-one-mode)).
- **Error bars:** with $R \ge 2$ independent replicates and finite variance,
  $\bar H \pm t_{R-1,\,1-\alpha/2}\,\hat\sigma/\sqrt R$, with $t_{R-1,\,1-\alpha/2}$ the
  $1 - \alpha/2$ quantile of Student's t with $R - 1$ degrees of freedom, is an
  asymptotically valid interval as $R \to \infty$, and an exact one at every $R$ when
  the replicates are normal. At small $R$ it is wider than the interval with the normal
  quantile, which covers less than its level. That the cost of each replicate is random
  does not change this. How many replicates are enough depends on $h$ and the kernel. For every
  $R$ there are estimates of finite variance whose interval almost never covers, because a rare
  value that carries part of the mean is absent from the run
  ([Where the error bar comes from](concepts/error-bars.md#where-the-error-bar-comes-from)).
  The repository proves in Lean, in `proofs/Telescopic/Errors`, the limit, the exactness for
  normal replicates and the last statement.
- **Fixed $R$:** unbiasedness holds for a number of replicates fixed before any result is
  seen. Choosing $R$ after looking at results is optional stopping. The mean stays
  consistent, but exact unbiasedness is lost. A run can be extended until its error bar is
  below a width $w$. As $w \to 0$ the coverage of its interval tends to the level if the
  variance is finite and the run becomes long. The run becomes long when no two replicates
  can be equal, or when the smallest number of replicates allowed grows without bound as $w$
  falls, more slowly than $1/w^2$. Replicates that are all equal have an error bar of 0, as
  when an event was seen by none of them, and the run then stops at once. At a practical $w$ a
  run can also stop because no rare, large replicate has been drawn yet, and its interval then
  covers less than its level. A rule that reads the estimate can break the intervals. A run
  extended until its 95% interval excludes some value excludes the true one far more often than
  in 5% of runs.
- **Kernels chosen before the run:** the kernel can depend on anything computed before
  the first replicate from random numbers of its own, such as tuned step sizes, a
  proposal built from modes, a warp, or the $k$, $m$ and $L$ of a pilot.
  Write $\theta$ for these choices and $P_\theta$
  for the kernel they give. Given $\theta$, the replicates are independent runs of one
  coupled kernel, so if $P_\theta$ leaves $\pi$ invariant, its coupling preserves both
  marginals and keeps the pair together after meeting, and the conditions above hold
  for it, then $\mathbb E[H^{(L)}_{k:m} \mid \theta] = \pi(h)$, and
  $\mathbb E[H^{(L)}_{k:m}] = \pi(h)$ when $\mathbb E\lvert H^{(L)}_{k:m}\rvert < \infty$;
  the error bars keep their meaning given $\theta$. A warp is one such choice. For a
  one-to-one map $x = T(u)$ that is differentiable at almost every $u$ and takes these $u$
  to a set that holds all the mass of $\pi$, if $\tilde P$ leaves
  $\tilde\pi(u) = \pi(T(u))\,\lvert\det J_T(u)\rvert$ invariant, the kernel that maps
  $x$ to $u = T^{-1}(x)$, moves $u$ by $\tilde P$ and maps back leaves $\pi$ invariant,
  because $T$ carries $\tilde\pi$ to $\pi$; a coupling of $\tilde P$ that preserves its
  marginals preserves them in $x$, and chains equal in $u$ are equal in $x$. A choice
  that depends on the replicates themselves, such as a proposal refitted to the chains
  as they run, can break both the unbiasedness and the error bars. So can a larger $k$
  chosen after a run and used with the same `rng`, which repeats the replicates that it was
  chosen from.
- **Total-variation bounds:** meeting times give upper bounds on
  $d_{TV}(\pi_t, \pi)$ (see below).

**Not guaranteed:**

- a small error at finite $R$;
- valid intervals when the variance is infinite;
- better mixing than the underlying kernel: "coupling pairs of Markov chains does not
  improve their marginal mixing properties" (JOA20, §6);
- estimates inside the range of $h$;
- exact draws from $\pi$;
- exactness of a warp in floating point where it is badly conditioned: a Gaussian block
  warp's fields, extrapolated past its grid, can round to a wall that cuts off the mass
  beyond it, which its detector refuses when that mass exceeds $10^{-6}$;
- robustness to a poor $\pi_0$. On a bimodal target with $\pi_0$ concentrated in one
  mode, JOA20 (§5.1) report a 95% interval of [0.799, 0.816] for a true value of 0.421
  at $R = 1000$.

### A cap on the iterations

The guarantees above are for a run without `max_iter`. With `max_iter` $= c$, a pair that is
still unmet at time $c$ stops there and stays in the estimates with the terms it has
recorded, so its bias correction ends at $t = c$. Its weights still sum to 1. The cap is
above $m$, and for each averaged time $l$ the expectations of the recorded terms telescope to
that of the last $X_t$ among $t = l, l + L, l + 2L, \dots$ up to the cap:

$$\mathbb E[H_S] = \frac{1}{|S|}\sum_{l \in S} \mathbb E[h(X_{t(l)})], \qquad
t(l) = l + \Big\lfloor \frac{c - l}{L} \Big\rfloor L, \qquad c - L < t(l) \le c.$$

The estimate has the bias of one chain after more than $c - L$ steps. It is unbiased when
the chain has converged by time $c - L + 1$, however long the pairs take to meet, and it has
as many finite moments as $h$ has along the chain. When $|h| \le C$, the bias is at most
$2C\sum_{j \ge 0} \mathbb P(\tau > c + jL)$, where $\tau$ is the meeting time without a cap.
It is also at most $2C$ times the largest total variation distance between $\pi$ and the law
of $X_t$ for $c - L < t \le c$, which asks nothing of the meeting time. The repository proves
this expectation, the moments and both bounds in Lean, for the plain estimate of one replicate.

The Stein terms of [Control variates](#control-variates) have the same kind of mean, so an
adjusted estimate has the bias of one chain for $h$ less the fitted combination of these
terms.

The pairs that met by the cap are a selected set. An average over them alone would estimate
the mean of $H_S$ given an early meeting, which differs from $\pi(h)$ in general, even when
$\pi_0 = \pi$.

### What a run cannot show

Let $A$ be a part of the space, such as the neighborhood of one mode, and let $\pi_A$ be the
target restricted to $A$. With the same proposal, a Metropolis-Hastings kernel for $\pi_A$ makes
the same moves inside $A$ as the one for $\pi$ and rejects every move that leaves $A$. Let $D$ be
any event that the states of a run decide, such as that no warning fires. Let the starts lie in
$A$, and let $\epsilon$ be the sum over the replicates of the probability that one of the two
chains leaves $A$ before its pair stops. Then

$$\lvert \mathbb P_\pi(D) - \mathbb P_{\pi_A}(D) \rvert \le \epsilon.$$

So a diagnostic that is silent on a correct run for $\pi_A$ is as silent, up to $\epsilon$, on a
run for $\pi$ that missed the rest of the target. This holds for the meeting times, for every
warning once the tuning report is fixed, and for every other rule that reads the states alone.
Knowledge from outside the run is needed, such as modes that are given, a start that covers the
target, or the density itself, which the automatic mode searches before the run. The repository
proves the bound in Lean, in `proofs/Telescopic/Diagnostics`, for Metropolis-Hastings kernels and
their mixtures. It leaves out sweeps of `Gibbs`, trajectories of `HMC` that pass outside $A$ and
return, and the adaptive chains of the pilot.

## Estimates from many replicates

Let $a_r = \hat\pi_r(h) \in \mathbb R^p$ for replicates $r = 1, \dots, R$, with mean
$\bar a$ and sample covariance $S_a$ (divisor $R - 1$).

- **Expectations:** $\bar a$, with standard errors $\sqrt{\mathrm{diag}(S_a)/R}$ and
  Monte Carlo covariance $S_a/R$.
- **Products of expectations:** $\bar a\bar a^\top - S_a/R$ is unbiased for
  $\pi(h)\pi(h)^\top$ when $R \ge 2$.
- **Covariance:**
  $\widehat{\mathrm{Cov}}_\pi(h) = R^{-1}\sum_r \hat\pi_r(hh^\top) - \bar a\bar a^\top + S_a/R$
  is unbiased for $R \ge 2$, and asks only for finite means of $\hat\pi_r(h)$ and
  $\hat\pi_r(hh^\top)$. Standard deviations are $\sqrt{\max(0, \widehat{\mathrm{Var}})}$, which is
  consistent but not unbiased.
- **Histograms:** each replicate's signed mass in each bin, averaged over replicates, is
  unbiased for bins fixed before the run, with standard errors from
  the replicates. Bins are half-open, $[a, b)$, except the last, which is closed, as in
  `numpy.histogram`. A bin can be negative.
- **Quantiles:** pool the atoms of all replicates with weights $\omega/R$, merging atoms
  with equal coordinates; sort them along the coordinate; project the cumulative weights
  onto non-decreasing sequences by isotonic regression and clip them to $[0, 1]$; the
  $\beta$-quantile is the smallest atom whose projected cumulative weight is at least
  $\beta$. This is consistent as $R \to \infty$ but not unbiased (JOA20, Prop. 3.2). It asks
  for a chain that converges, a meeting time of finite mean, no cap on the iterations, and a
  target with one $\beta$-quantile. A target with an interval of them, as with a gap between two
  modes of mass $\beta$ and $1 - \beta$, gives quantiles that approach the interval and need not
  converge.

The repository proves in Lean, in `proofs/Telescopic/Errors`, that the products and the
covariance are unbiased and that the quantiles converge under these conditions.

### Keeping a subset

With `keep` $= K$, the replicates of index below $K$ store their signed measures and every
replicate stores its moments. The kept set is fixed before any replicate runs, so the
estimates of the kept replicates are unbiased, or consistent for quantiles, as those of a
run of them alone. Each replicate stores its center $c_r = X_k$, $f_r = \hat\pi_r(x -
c_r)$ and the entries of $S_r = \hat\pi_r((x - c_r)(x - c_r)^\top)$ on and above the
diagonal, or only the diagonal above $d = 100$. Since each replicate's weights sum to 1,

$$a_r = \hat\pi_r(x) = c_r + f_r, \qquad \hat\pi_r\big((x - b)(x - b)^\top\big) = S_r +
f_r e^\top + e f_r^\top + e e^\top, \quad e = c_r - b,$$

so the mean and the covariance estimator above, with $b = \bar a$, are exactly those of
the atoms, for any centers, and are unbiased over all $R$ replicates; the centers affect
only rounding. The two sets of replicates are not independent, so no error statement
covers an estimate from one combined with one from the other.

## Control variates

For a vector field $g$ on the scale $u$, $\mathbb E_{\tilde\pi}[\nabla\cdot g +
g\cdot\nabla\log\tilde\pi] = 0$ under the condition below. The Stein terms are this for
$g = e_j$ and $g = u_j e_j$, for each coordinate $j$: $\partial_j\log\tilde\pi(u)$ and
$u_j\,\partial_j\log\tilde\pi(u) + 1$ (Assaraf & Caffarel 1999; Mira, Solgi &
Imparato 2013). Here $u = x$ and $\tilde\pi = \pi$ for a plain kernel, and
$u = T^{-1}(x)$ with $\tilde\pi$ the pulled-back density for a kernel run through a
warp $T$. Let $z_r \in \mathbb R^{2d}$ be $\hat\pi_r$ of these terms. A run without a cap
estimates their mean without bias, so $\mathbb E[z_r] = 0$, when the Stein terms meet the
[conditions for an unbiased estimate](#guarantees-and-their-limits) in the place of $h$. The
replicates fall into 4 folds,
$I = \{r : r \equiv c \pmod 4\}$ for $c = 1, \dots, 4$, and

$$a_r^{\mathrm{cv}} = a_r - z_r\hat b^{(-I)}, \qquad r \in I,$$

where $\hat b^{(-I)}$ is fitted on the replicates outside $I$: the least-squares
coefficients of $a$ on $(1, z)$, from NumPy's `pinv` with its default cutoff on small
singular values, with the coefficients of each estimated quantity set to zero unless the regression
improves on a mean-only prediction in exact leave-one-out evaluation within the
training replicates. Every choice of the
fit uses only the replicates outside $I$, which are independent of those in $I$, so where
the Stein terms have mean 0
$\mathbb E[z_r\hat b^{(-I)}] = 0$ and $\mathbb E[a_r^{\mathrm{cv}}] = \mathbb E[a_r]$:
the mean of the $a_r^{\mathrm{cv}}$ is unbiased whenever $\bar a$ is. The adjusted
replicates are not independent, so the standard error is the jackknife's,

$$\mathrm{se}^2 = \frac{R - 1}{R}\sum_{i=1}^R
\bigl(\hat\psi_{(i)} - \bar\psi_{(\cdot)}\bigr)^2,$$

with $\hat\psi_{(i)}$ the estimate recomputed without replicate $i$ after refitting the
weights, with the same folds and the same columns kept, and $\bar\psi_{(\cdot)}$ their
mean; the interval is Student's $t$ with $R - 1$ degrees of freedom on it. The
jackknife tends to overstate the variance, as Efron & Stein (1981) show on average for
symmetric statistics, so the interval tends to be conservative where $R$ is small
against $2d$. As $R$ grows its coverage tends to the level, up to the probability of at most
$10^{-3}$ that the test for a mean of $z$ far from 0 rejects a fold of a valid run. This asks
for $\mathbb E[z_r] = 0$, finite variances of $a_r$ and $z_r$, an invertible covariance matrix of
$z_r$, and an $a_r$ that is not an affine function of $z_r$. The weights then converge to the best
fixed ones, and their error adds less to the estimate than $1/\sqrt R$. Where the Stein terms are
heavy-tailed, the interval can cover less than its level at a practical
$R$ ([Control variates that keep the estimate unbiased](concepts/control-variates.md)). The
repository proves the limit in Lean, in `proofs/Telescopic/Errors`.

### When the Stein terms have mean 0

Each Stein term is a derivative divided by the density, so its mean is the integral of a
derivative over the whole space. This is 0 if the reported gradient $G$ accounts for every
change of the density, and a jump that $G$ misses, or an error in $G$, leaves its own
contribution. So the condition is that $G$ integrates to the log-density,

$$\log\tilde\pi(y) - \log\tilde\pi(x) = \int_0^1 G\bigl(x + s(y - x)\bigr)\cdot(y - x)\,ds$$

for almost every pair of points, together with $\tilde\pi > 0$ almost everywhere and Stein
terms and $\tilde\pi$ that are integrable. A kink satisfies it, as in a Laplace density,
since the integral passes over the one point where the gradient is not defined. A jump and a
wrong gradient do not. The adjusted estimate of a run without a cap then has the mean of the
plain one, and is unbiased, if the conditions for an unbiased estimate hold for $h$ and for
the Stein terms. The chain converges, $h$ and the Stein terms have more than one moment,
bounded along the chain, and the tail of the meeting time is as light as these moments ask.
The weights that the code fits meet what the argument asks of them. They depend on the other
folds alone, and the cutoff on small singular values bounds them by a multiple of the
$|a_s|$ there. The repository proves these statements in Lean, in
`proofs/Telescopic/Control`. The interval also needs the Stein terms to have a finite
variance ([above](#control-variates)).

The package does not test the condition, and trusts the density and the gradient that it is given.
No finite set of evaluations can show that it holds everywhere. Where it fails, the error bar does not
show the bias, and it can be smaller by orders of magnitude than the plain one. For a standard normal
density whose gradient is that of $\mathcal N(0.01, 1)$, the adjusted mean is 0.01 with an error
bar at rounding. For one that halves above 3, where 0.1% of the mass lies, the mean moves by
$-0.002$, and the interval of the adjusted mean lies within rounding of 0.
`control_variates=False` gives the interval of the plain estimate, which does not rest on the
condition.

The choice between the plain and the adjusted estimate is made from the settings, the number of the
replicates and whether there is a gradient, so the replicates are independent of it and either
choice keeps the estimate unbiased. A choice made from the replicates themselves could bias it. The
estimates also turn plain when a run evaluates a log-density of $-\infty$ or a gradient that
is not finite. Where the density is positive everywhere on the scale $u$, a run meets neither
and this rule never acts. Where the density falls to 0 at an edge of that scale, the choice
reads the run and can bias the estimate. Declared bounds move such an edge to infinity
([Declared bounds](guide/log-density.md#declared-bounds)).

### When the estimates take them

The estimates of a result take these control variates by default when the
gradient of the log-density is known at every atom and $R \ge \max(10d, 40)$, except where
the control variates cannot be used
([Control variates](guide/estimates.md#control-variates)); a fold is left unadjusted
where one of its training replicates holds more than half the sample variance of a
column of $z$. The sums $z_r$ come from the gradients the kernel computed, or from the
target's gradient at the atoms for a kernel that computes none.

## Choosing k, m and L

The settings change the cost and the variance and leave the estimates unbiased. telescopic
follows AJ24:
from the meeting times of $R_0 = 100$ pilot pairs with $L = 1$,

1. $k = \max(1, \hat q_\beta(\tau - 1))$, with $\hat q_\beta$ the inverted-CDF sample
   quantile and $\beta = 0.99$;
2. $L = k$;
3. $m = 10k$.

With $L = k$ most pairs meet within $k + L$ steps, so $\mathrm{BC}_{k:m}$ is usually zero
and the estimator is an ordinary MCMC average after a burn-in of $k$. A pair that meets
before $m$ costs $m + \tau - L$, so with $m = 10k$ and $\tau - L \le k$ the relative
cost is about $10/9$ to $11/9$. $\beta \le 1 - 1/R_0$ is required, so that
$\hat q_\beta$ is not the sample maximum.

## Distance to stationarity

For any $L$ and $t \ge 0$, when $\pi_s \to \pi$ (BJV19, Thm. 2.5),

$$d_{TV}(\pi_t, \pi) \le \mathbb E\Big[\max\Big(0, \Big\lceil \frac{\tau - L - t}{L}
\Big\rceil\Big)\Big] = \sum_{j \ge 1} \mathbb P(\tau > t + jL).$$

The argument telescopes the laws, since
$\pi_t - \pi = \sum_{j \ge 1} (\pi_{t+(j-1)L} - \pi_{t+jL})$. $Y_{t+(j-1)L}$ has law
$\pi_{t+(j-1)L}$ and $X_{t+jL}$ has law $\pi_{t+jL}$, so for any set $A$ the $j$-th
term is at most $\mathbb P(X_{t+jL} \ne Y_{t+(j-1)L}) = \mathbb P(\tau > t + jL)$ in
absolute value, by the coupling inequality.

telescopic estimates the bound by the average over replicates and reports
$\min(1, \cdot)$, with the standard error of the average, the sample standard deviation
of the replicates' terms over $\sqrt R$; it estimates the 1-Wasserstein bound below in
the same way. With $L = k$, its value at $t = k$ is close to
$\mathbb P(\tau - L > k)$, the fraction of pairs that meet late. A pair still unmet at
its cap is known to meet after it, since its chains were compared at the cap, and counts
as meeting at the cap plus 1, so with censored pairs the estimate is at most the one
without a cap, and can be below the distance. The same holds for the 1-Wasserstein bound
below, whose distances stop at the cap.

The same argument bounds the 1-Wasserstein distance when the mean of every 1-Lipschitz
function under $\pi_s$ converges to its mean under $\pi$:

$$d_{W_1}(\pi_t, \pi) \le \mathbb E\Big[\sum_{j=1}^{\lceil (\tau - L - t)/L\rceil}
\lVert X_{t+jL} - Y_{t+(j-1)L} \rVert\Big].$$

It depends on the parameterization of the target, through the Euclidean norm.

## References

The works cited here are listed on [Citing](citing.md#references).
