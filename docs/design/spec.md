# telescopic: specification (v0.1)

*Unbiased Markov chain Monte Carlo with coupled chains and telescoping sums*

**Status:** v0.1 design, revised after the adversarial design review
(`notes/reviews/design-review.md`), 2026-10-23. Later departures are recorded in
`notes/DECISIONS.md` and, after #241, in the pull requests. `notes/` is no longer tracked:
its paths and the numbers `DECISIONS #n` refer to the repository at commit 46da27f.

**Inputs to this document:**
- The landscape census: `reports/Unbiased MCMC with couplings landscape.md` and the eight notes behind it in `research_notes/Unbiased MCMC with couplings landscape/`.
- Prototype experiments in `notes/experiments/` (Appendix A).
- Josh's decisions in `notes/DECISIONS.md`: published methods first, new constructions as experiments (#1); one branch with reviewed milestones (#2).

**Companion documents:**
- [`test-plan.md`](test-plan.md): how each requirement is verified.
- [`implementation-plan.md`](implementation-plan.md): module layout, internal interfaces, milestones and the order of work.

Requirements carry IDs (`R-...`) so that tests and code can point to them. "Must" marks a v0.1 requirement, "should" one we intend for v0.1 but may defer, and "roadmap" work after v0.1.

---

## 1. Vision and principles

`telescopic` turns **a log-density and an initial distribution** into **unbiased estimates of expectations under the target**, with error bars that become valid as the number of independent replicates grows, not as the length of a chain grows. Each replicate runs two coupled copies of an MCMC kernel until they meet. A telescoping-sum correction then removes the burn-in bias of the usual MCMC average (Glynn & Rhee 2014; Jacob, O'Leary & Atchadé 2020, "JOA20" below).

The census found no maintained, installable implementation of these methods in any language. The reference code is a GPL research package in R that calls itself "not a general-purpose statistical software". BlackJAX added a coupled HMC kernel in October 2026, but without meeting or estimators. The theory has matured meanwhile: exact lag-L estimators, a practical tuning recipe (Atchadé & Jacob 2024, "AJ24"), coupling-based convergence bounds (Biswas, Jacob & Vanetti 2019), unbiased estimators under time budgets (Glynn & Heidelberger 1990, 1991), and couplings for the main kernel families. `telescopic`'s value is therefore **an emcee-style package that applies them correctly by default**, not a new estimator.

Principles:

1. **Unbiased by construction, honest about the limits.** Every replicate is an exactly unbiased estimate for its stated $(k, m, L)$ when its pair meets. Intervals are central-limit intervals with the Student-$t$ quantile, valid as $R$ grows. The package reports what can break them (pairs that do not meet, heavy tails, multimodal targets) instead of hiding it.
2. **Easy things are one line, hard things are possible.** `telescopic.sample(log_prob, init)` covers the common case. Beneath it sit a sampler object, then kernels, couplings and an engine as building blocks, with helpers to test new couplings.
3. **Tune on pilots, then freeze.** Kernels are tuned on independent pilot runs. Nothing adapts inside a coupled run.
4. **Replicates are the unit of work, randomness and parallelism.** A replicate's result depends only on the root seed and its index, never on batching, workers or scheduling.
5. **Lightweight core.** NumPy and SciPy only. Plots, progress bars and a later JAX backend are optional extras.
6. **One result object.** Summaries, estimates of any function, quantiles, histograms, diagnostics, plots and serialisation all handle signed weights.
7. **Self-validating.** Diagnostics run by default. The test suite checks every coupling and estimator against exact references.

---

## 2. Problem and scope

### 2.1 The problem

A target distribution $\pi$ on $\mathbb R^d$ is known through $\log\pi(x)$ up to a constant. The user wants $\pi(h) = \mathbb E_\pi[h(X)]$ for one or many test functions $h$, with an error bar, in finite time.

Ordinary MCMC starts a chain from $\pi_0$, discards a burn-in by eye or heuristics, and averages the rest. The average is biased by the burn-in, and its error bar is asymptotic in chain length. Its diagnostics ($\hat R$, effective sample size, autocorrelation time) assume approximate stationarity.

`telescopic` runs $R$ independent replicates. Each produces an exactly unbiased estimate at bounded cost, so their average converges at rate $R^{-1/2}$ with a central-limit interval, and the replicates run in parallel without communication.

### 2.2 Motivating use cases (all must be expressible)

| Use case | Target | Kernel |
|---|---|---|
| emcee-style parameter estimation in astronomy | black-box log-likelihood plus prior, $d \lesssim 30$ | random-walk Metropolis, tuned on a pilot |
| models with gradients (hand-written, JAX, autograd) | differentiable log-density, $d$ up to a few hundred | MALA, HMC |
| conditionally conjugate hierarchical models | standard full conditionals | Gibbs |
| near-Gaussian posteriors | a good proposal distribution exists | independence Metropolis–Hastings, alone or in a mixture |
| checking the burn-in of an existing MCMC setup | any kernel with a coupling | total-variation bounds from meeting times |
| research on new kernels | user-written kernel and coupling | building blocks and coupling checks |

### 2.3 Scope

**In scope for v0.1 (must):**
- **Targets:** log-densities on $\mathbb R^d$, scalar or vectorised, with an optional gradient.
- **Initial distributions:** callables, SciPy distributions, point sets, and helpers.
- **Coupling primitives:** reflection-maximal coupling of Gaussians with equal covariance, rejection maximal coupling (with the bounded-variance $\eta$ option), and maximal coupling of finite discrete distributions.
- **Kernels with their couplings:**
  - random-walk Metropolis–Hastings (RWMH), reflection-maximal by default;
  - MALA;
  - HMC as in Heng & Jacob (2019);
  - independence Metropolis–Hastings (IMH);
  - Gibbs with user-written conditionals;
  - mixtures of kernels.
- **Execution:**
  - the lag-$L$ construction with exact meeting detection and faithful continuation;
  - lockstep batches with refill, and per-replicate random streams;
  - process pools, with results invariant to the worker layout.
- **Estimators:** $H^{(L)}_{k:m}$ with exact weights, thinning, and signed measures. Unbiased means, second moments and covariances; consistent quantiles; unbiased histograms.
- **Tuning:** pilot runs for kernel parameters, and automatic $k$, $m$, $L$ from a pilot of meeting times.
- **Diagnostics:** meeting-time summaries, total-variation bounds, censoring, tail and outlier warnings, and the fraction of replicates with a bias correction.
- **Results:** a summary table, estimates of any function, plots, and save/load.
- **Validation helpers:** example targets with exact answers, and coupling checks.
- **Documentation:** a theory page, a user guide, executed tutorials, and an API reference.

**Should (v0.1 if time allows, otherwise v0.2):**
- Budget mode with the Glynn–Heidelberger per-lane estimator (§3.7): not built, on the evidence of the experiment of issue #79 (DECISIONS #22, #271).
- Resume a returned or loaded result (`CoupledSampler.resume`, §8.1), and checkpoints at replicate granularity written to a directory during a run, from which a killed run completes and the tasks of a cluster job run ranges of one plan (§6.7; issue #79, DECISIONS #265 to #270). Snapshots within a replicate stay on the roadmap (§12).
- 1-Wasserstein bounds (§3.6).
- Rank-normalised $\hat R$ and effective sample size across the replicates' X-chains, the averaged atoms from $k$ to $m$: computed by ArviZ from the export below, not by telescopic (DECISIONS #38, #261). Also a relative inefficiency against an autocorrelation-based MCMC baseline (deferred beyond v0.1, DECISIONS #76).
- Export of the replicates' X-chains to ArviZ: `Result.to_datatree()` (§7.1; DECISIONS #261).
- Couplings:
  - two-scale GCRN and GCRefl couplings for RWMH with gradients (Papp & Sherlock 2025; deferred beyond v0.1, DECISIONS #76);
  - the kernel-maximal coupling $\bar P_C$ (O'Leary, Wang & Jacob 2021) for low-acceptance kernels (deferred beyond v0.1, DECISIONS #76).
- HMC trajectory lengths chosen from pilot meeting times over a small grid (Heng & Jacob §5; deferred beyond v0.1, DECISIONS #76).
- An unbiased asymptotic-variance report (Douc, Jacob, Lee & Vats; deferred beyond v0.1, DECISIONS #76).

**Roadmap (v0.2 and later):**
- A JAX backend: autodiff gradients and a persistent-lanes engine with in-loop refill on accelerators.
- The experiments of DECISIONS #1, promoted only after Josh has seen their evidence:
  - coupled elliptical slice sampling with coupled preconditioned Crank–Nicolson (pCN) meeting steps;
  - coupled NUTS;
  - re-tuning between batches of replicates;
  - surrogate-gradient GCRN for gradient-free targets.
- Variance reduction: control variates beyond the Stein control variates of R-OUT-CV (Craiu & Meng), and Rao–Blackwellisation of the bias correction.
- Couplings for particle MCMC (CCPF, PMMH), piecewise-deterministic samplers and partitions.
- Unbiased estimates of nonlinear functionals by randomised multilevel Monte Carlo (Wang & Wang 2023).

**Out of scope:**
- Perfect sampling (coupling from the past).
- Adaptive MCMC inside a replicate.
- Discrete or trans-dimensional targets, except through user-written Gibbs or custom kernels.
- Emcee-style ensemble moves as coupled kernels. They do not meet (Appendix A, E-R3) and serve only as an optional pilot (roadmap).

---

## 3. Notation, estimators and guarantees

This section is normative. Code, docstrings and `docs/theory.md` use exactly this notation.

### 3.1 Chains, couplings and meeting

- $\pi$ is the target and $P$ a $\pi$-invariant Markov kernel. $\pi_0$ is the initial distribution.
- A **coupling** $\bar P$ of $P$ with itself satisfies $\bar P((x,y), A\times\mathbb R^d) = P(x, A)$ and $\bar P((x,y), \mathbb R^d\times A) = P(y, A)$ for all $x, y, A$.
- $L \ge 1$ is the **lag**.
- **Construction (R-EST-1):**
  1. Draw $X_0$ and $Y_0$ from $\pi_0$ independently.
  2. Draw $X_t \sim P(X_{t-1}, \cdot)$ for $t = 1, \dots, L$.
  3. For $t = L, L+1, \dots$ while $t < \max(\tau, m)$: before the meeting, draw $(X_{t+1}, Y_{t+1-L}) \sim \bar P((X_t, Y_{t-L}), \cdot)$; after it, draw $X_{t+1} \sim P(X_t, \cdot)$ and set $Y_{t+1-L} := X_{t+1}$.
- **Meeting time (R-EST-2):** $\tau = \inf\{t \ge L : X_t = Y_{t-L}\}$ (AJ24's convention, equal to JOA20's for $L = 1$). Equality is exact: the engine compares the positions with `==` once at $t = L$ and after every coupled step, so $+0.0$ and $-0.0$ are the same point. It never uses a tolerance. $X_t = Y_{t-L}$ compares the Markov state: the positions and the kernel's `markov_fields` (§5.1), each with `==` (DECISIONS #256).
- **Faithfulness (R-EST-3):** $X_t = Y_{t-L}$ for all $t \ge \tau$. The engine enforces it by simulating only $X$ after the meeting (step 3). It does not rely on the coupled kernel keeping equal states together.

### 3.2 The estimator

For a test function $h$ and integers $0 \le k \le m$, write $\Delta_t = h(X_t) - h(Y_{t-L})$.

$$H_t = h(X_t) + \sum_{j \ge 1} \Delta_{t+jL}, \qquad H^{(L)}_{k:m} = \frac{1}{m-k+1}\sum_{t=k}^{m} H_t = \mathrm{MCMC}_{k:m} + \mathrm{BC}_{k:m},$$

$$\mathrm{MCMC}_{k:m} = \frac{1}{m-k+1}\sum_{t=k}^{m} h(X_t), \qquad \mathrm{BC}_{k:m} = \frac{1}{m-k+1}\sum_{t=k+L}^{\tau-1} v_t\,\Delta_t,$$

$$v_t = \Big\lfloor \frac{t-k}{L} \Big\rfloor - \Big\lceil \frac{\max(L,\, t-m)}{L} \Big\rceil + 1. \tag{R-EST-4}$$

- The sums in $H_t$ are finite because $\Delta_t = 0$ for $t \ge \tau$.
- $v_t$ counts the indices $l \in [k, m]$ with $t - l$ a positive multiple of $L$. For $L = 1$, $v_t/(m-k+1) = \min(1, (t-k)/(m-k+1))$ (JOA20 eq. 2.1).
- The weight printed in the JRSSB 2020 reply, $\min(1, \lceil(l-k)/L\rceil/(m-k+1))$, is biased for $L \ge 2$ (research note `theory_estimators.md` §1). It must not be used.

**Thinning (R-EST-5).** For any averaging set $S \subseteq \{k, \dots, m\}$, $H_S = |S|^{-1}\sum_{l \in S} H_l$ is also unbiased. `thin` $= s$ uses $S = \{k, k+s, k+2s, \dots\} \cap [k, m]$. The bias-correction coefficient of $\Delta_t$ is then

$$c_t = |S|^{-1}\,\#\{l \in S : l \le t - L,\ L \mid (t - l)\},$$

which reduces to $v_t/(m-k+1)$ when $s = 1$. The run still ends at $\max(\tau, m)$.

**Signed measure (R-EST-6).** Each replicate yields

$$\hat\pi = \sum_{l \in S} |S|^{-1}\,\delta_{X_l} + \sum_{t \ge \min S + L}^{\tau - 1} c_t\,\big(\delta_{X_t} - \delta_{Y_{t-L}}\big),$$

whose weights sum to 1. Some weights are negative, so estimates can fall outside the range of $h$. $\hat\pi(h) = H_S$ for every $h$, so any test function can be applied after the run. Atoms with $c_t = 0$ are not stored, so the number of atoms is at most $|S| + 2\max(0, \tau - \min S - L)$. Each atom records the time $t$ at which it was recorded. Within a replicate, atoms are in record order: by $t$, and at each $t$ the averaged atom first (issue #79, DECISIONS #234).

**Cost (R-EST-7).** One replicate uses $C = L + 2(\tau - L) + \max(0, m - \tau)$ kernel applications, counting a coupled step before the meeting as two. The engine also records the log-density and gradient evaluations and the wall time, because kernels differ in evaluations per application.

### 3.3 Guarantees and their limits (R-THEORY-1: the documentation must state them in these terms)

**Guaranteed:**
- **Unbiasedness:** $\mathbb E[H^{(L)}_{k:m}] = \pi(h)$ for every $0 \le k \le m$, $L \ge 1$ and every $\pi_0$ from which the chain converges, provided that the coupling preserves both marginals, the pair stays together after meeting, and one of three published sets of conditions holds (DECISIONS #77):
  - JOA20 Prop. 3.1: the chain started from $\pi_0$ converges in the sense of their Assumption 2.1, $\mathbb E[h(X_t)] \to \pi(h)$ as $t \to \infty$ with $\sup_t \mathbb E|h(X_t)|^{2+\eta} < \infty$ for some $\eta > 0$, and $\tau$ has geometric tails;
  - Middleton et al. 2020, Thm. 1: the same convergence assumption, and polynomial tails, $P(\tau > t) \le K t^{-\kappa}$ with $\kappa > 2(2/\eta + 1)$;
  - Douc et al. 2022, Thm. 17: $P$ is $\pi$-irreducible, $\mathbb E_{\pi\otimes\pi}[\tau^\kappa] < \infty$ with $\kappa > 1$, $h \in L^p(\pi)$ with $p > \kappa/(\kappa-1)$, and $d\pi_0/d\pi \le M$, which replace the convergence assumption.

  Under the last, the variance is finite if $\kappa > 2$ and $p > 2\kappa/(\kappa - 2)$. A fast meeting does not show convergence. A kernel that cannot leave the region where it starts, such as a Gibbs sampler on two squares that share no coordinate value, meets there and estimates the expectation over that region alone, and the guarantee does not hold. A kernel that can leave only by a rare move, such as a random walk whose steps are much shorter than a gap in the support, can meet the conditions and be unbiased, but the replicates that carry the correction are too rare to occur in a run, so the estimate is confidently wrong at any practical number of replicates.
- **Error bars:** with $R \ge 2$ independent replicates and finite variance, $\bar H \pm t_{R-1,\,1-\alpha/2}\,\hat\sigma/\sqrt R$, with the quantile of Student's t with $R - 1$ degrees of freedom, is an asymptotically valid interval as $R \to \infty$, and exact at every $R$ for normal replicates; the normal quantile undercovers at small $R$ (DECISIONS #78). The bounded work per replicate does not change this.
- **Fixed $R$:** unbiasedness holds for a number of replicates fixed before any result is seen. Choosing $R$ after looking at results (for example, extending a run until the error bar is small) is optional stopping: the mean stays consistent and the large-$R$ intervals stay valid, but exact unbiasedness is lost.
- **Total-variation bounds:** meeting times give upper bounds on $d_{TV}(\pi_t, \pi)$, where $\pi_t$ is the law of $X_t$ (§3.6).

**Not guaranteed:**
- a small error at finite $R$;
- valid intervals when the variance is infinite;
- better mixing than the underlying kernel ("coupling pairs of Markov chains does not improve their marginal mixing properties", JOA20 §6);
- estimates inside the range of $h$;
- exact draws from $\pi$;
- robustness to a poor $\pi_0$. On a multimodal target with $\pi_0$ concentrated in one mode, JOA20 §5.1 report a 95% interval of [0.799, 0.816] for a true value of 0.421 at $R = 1000$.

### 3.4 Derived estimators (R-EST-8)

Let $a_r = \hat\pi_r(h) \in \mathbb R^p$ for replicates $r = 1, \dots, R$. Write $\bar a$ for their mean and $S_a$ for their sample covariance (divisor $R - 1$).

- **Expectations:** $\bar a$, with standard error $\sqrt{\mathrm{diag}(S_a)/R}$ and Monte Carlo covariance $S_a / R$.
- **Products of expectations:** $\bar a \bar a^\top - S_a/R$ is unbiased for $\pi(h)\pi(h)^\top$ when $R \ge 2$.
- **Covariance:** $\widehat{\mathrm{Cov}}_\pi(h) = R^{-1}\sum_r \hat\pi_r(hh^\top) - \bar a\bar a^\top + S_a/R$ is unbiased. The plug-in $\sum\omega hh^\top - (\sum \omega h)(\sum\omega h)^\top$ is biased by $-S_a/R$ and is not used. Standard deviations are $\sqrt{\max(0, \widehat{\mathrm{Var}})}$, which is consistent, not unbiased.
- **Histograms:** each replicate's signed mass in each bin, averaged over replicates. Bins are half-open, $[a, b)$, except the last along each coordinate, which is closed, as in `numpy.histogram`, so that an atom on the upper edge of the range is counted (DECISIONS #98). This is unbiased for bins fixed before the run, with standard errors from the replicates; the default range, from the atoms, biases every bin, the two outer ones by a term of order $1/R$ (M11 audit). Bins can be negative.
- **Quantiles:**
  1. Pool all replicates' atoms with weights $\omega/R$, and merge atoms with equal coordinates by summing their weights.
  2. Sort along the coordinate and take the cumulative sum of the weights.
  3. Project the cumulative sum onto non-decreasing sequences by isotonic regression with unit weights (`scipy.optimize.isotonic_regression`), then clip to $[0, 1]$.
  4. The $\beta$-quantile is the smallest atom whose projected cumulative weight is at least $\beta$ (the left-continuous inverse).

  This is consistent as $R \to \infty$ but not unbiased (JOA20 Prop. 3.2). Credible intervals use these quantiles. v0.1 reports no uncertainty for them; a bootstrap over whole replicates, labelled heuristic, is deferred (DECISIONS #38).

**Reduced storage (R-EST-9; issue #79, DECISIONS #236 to #241).** With `keep = K`, the replicates of index below $K$ store their signed measures, times and distances, and every replicate stores its moments.

- **Kept subset:** $\mathcal K = \{i \in \text{requested} : i < K\}$ depends only on the requested indices and $K$, both fixed before any replicate runs.
- **Claim K1:** two runs with the same seed, settings, lanes, pool and target, one with `keep=K` and one with `keep=None`, give bitwise equal meeting times, and bitwise equal atoms, weights, times and distances for every kept replicate, for a vectorized target too: `keep` changes neither the order of starts, nor the batches, nor any value a kernel reads, and the moment sums are elementwise and write only their own arrays. Each replicate's $H$ is unbiased and $\mathcal K$ is fixed in advance, so under the conditions of §3.3, `estimate(h)` and a histogram with a range fixed in advance are unbiased over the $n_\text{kept}$ kept replicates that met, with error bars from their independent streams and Student's t with $n_\text{kept} - 1$ degrees of freedom, and the quantiles are consistent as $n_\text{kept}$ grows (JOA20 Prop. 3.2).
- **Moments:** each replicate stores its center $c_r = X_k$, its first averaged state, and with $f_r = \hat\pi_r(x - c_r)$ and $S_r = \hat\pi_r((x - c_r)(x - c_r)^\top)$, the vector $f_r$ and the entries of $S_r$ over `numpy.triu_indices(d)` up to $d = 100$, or its diagonal above. With $s_r$ the sum of the replicate's weights, $a_r = \hat\pi_r(x) = f_r + s_r c_r$ and $\hat\pi_r((x - b)(x - b)^\top) = S_r + f_r e^\top + e f_r^\top + s_r e e^\top$ with $e = c_r - b$; the code uses $s_r = 1$ (R-EST-6). `mean()` returns the estimate of the replicates $a_r = c_r + f_r$, and `cov()` and `var()` take the second moments about the mean estimate $\bar a$ by the second identity and pass their mean over $r$ to the covariance estimator above.
- **Claim M1:** in real arithmetic, with weights that sum to 1, `mean()` and `cov()` from the moments are identical to the estimators above computed from the atoms, for any centers, so they inherit their unbiasedness over all $R$. $c_r = X_k$ lies within the chain's spread, so the center affects only rounding.
- **Claim M2:** for a replicate with $n$ stored atoms, elementwise, $|\text{moments} - \hat\pi_r(h_{c_r})| \le 2\gamma_{n+1}\sum|\omega_i||h_{c_r}(x_i)|$ with $\gamma_n = n\varepsilon/(1 - n\varepsilon)$, and for the means $|a_r - \hat\pi_r(x)| \le |s_r - 1||c_r| + 2\gamma_{n+1}\sum|\omega_i||x_i| + \varepsilon|a_r|$; the term in $|s_r - 1|$ is there because $\mathrm{fl}(1/|S|)$ summed over the atoms is not exactly 1.
- **Sources:** `mean()` (without control variates, R-OUT-CV), `var()`, `std()`, `cov()` up to $d = 100$ and the variance share of §7.4 come from all $R$; the meeting times, costs, `tv_bound`, the late fraction and the tail index from every replicate; `estimate(h)`, `quantile`, `credible_interval`, `histogram`, `plot_marginals`, `plot_corner`, `measure`, `chains()`, `to_datatree()` and `cov()` above $d = 100$ from the kept replicates that met; `w1_bound` from the kept replicates, censored ones included. A method of the kept subset with too few kept replicates raises, asking for a larger `keep`.
- **Variance share:** in both modes it takes the second moments about $\bar a$, so that the same replicates warn alike (DECISIONS #240).
- **Joint error:** the two sets of replicates are not independent, so no joint error statement is made for estimates from both.

### 3.5 Tuning rules (R-TUNE)

- **R-TUNE-1:** kernel parameters left unset (for example the proposal covariance) are tuned on independent pilot chains, then frozen. Pilot chains may adapt. Coupled runs never do.
- **R-TUNE-2:** `k`, `m` and `lag` set to `"auto"` follow AJ24. From a pilot of $R_0 = 100$ meeting times with $L = 1$:
  1. set $k = \max(1, \hat q_{\beta}(\tau - 1))$, where $\hat q_\beta$ is the inverted-CDF sample quantile (`np.quantile(..., method="inverted_cdf")`), an observed integer;
  2. set $L = k$;
  3. set $m = 10k$.

  - **Level:** $\beta$ is 0.99 by default. Larger values give a more conservative mode and smaller values a cheaper one with more replicates per unit of compute. $\beta \le 1 - 1/R_0$ is required, so that $\hat q_\beta$ is not the sample maximum; 0.999 therefore needs $R_0 \ge 1000$.
  - **Pilot size:** with $R_0 = 100$, $k$ varies by about ±20% between pilots (5% to 95% range 117 to 168 at $d = 10$; design review D-R5). This changes the cost and the variance, never the bias.
  - **Partial `"auto"` (D-21):** a value given explicitly is kept. A missing `lag` or `m` is derived from `k` ($L = \max(1, k)$, $m = 10k$) without a pilot, and the pilot runs only when `k` is `"auto"`.
  - **Evidence:** E01 (Appendix A) used a 2000-replicate pilot; the design review measured the 100-replicate pilot.
- **R-TUNE-3:** pilots draw from their own random-stream namespaces (§6.1). Their replicates never enter estimates; they are reported.
- **R-TUNE-5 (the automatic mode, #247, #256):** `telescopic.auto.Auto(modes=None, max_modes=6, detect_warps=True)`, which `kernel="auto"`, the default, makes, is a `Kernel` whose `tune` is the kernel-selection step of the pipeline. From draws of $\pi_0$ on its own streams below the tuning namespace, it chooses, in this order: `random_walk` without a gradient; `warped_block` in $d \ge 2$ when `detect_gaussian_block_warp` finds a warp at the draws, on its own generator, replicate $2 + 32 = 34$ of the tuning namespace, past the warmup chains' (only without given modes; #268); `warped_exponential` in $d \ge 2$ when `detect_exponential_warp` finds a warp at the draws (only without given modes); otherwise the modes of `find_modes` from those draws together with the modes given, then `warped_shear` in $d \ge 2$ when there is one mode and `detect_polynomial_shear` finds a shear there, `multimodal` with several modes and `unimodal` with one. Through a warp the kernel is `Pullback(Mixture([MALA(), Independence()], [0.85, 0.15]), warp)`, tuned by its own `tune` from a Gaussian in $u$ mapped to $x$: at the Laplace fit about the warp's center, or for the Gaussian block warp at covariance $I$ about its center, since its pullback is $\mathcal N(0, I)$ to within its checked fit, since its driver's spline is only $C^1$ and the pointwise Hessian at $u = 0$, whose curvature in $u_D$ swings by about 1 within each bin, was not positive definite in 13 of 200 seeds of a non-centered model (#274); `multimodal` is `Mixture([MALA(cov=Σ_1), Independence(MixtureStudentT.from_modes(..., scale=1.25, weight_floor=0.1))], [0.55, 0.45])`; `unimodal` is `MALA(cov=Σ_1)`, mixed with `Independence(MultivariateT(m_1, 1.4 Σ_1, df=4))` at weight 0.1 up to $d = 4$ and 0.05 up to 8. These two run no adaptive Metropolis pilot (#257, from #235's arm NP: the total cost fell to 0.39 on rotated_gaussian at $d = 100$ and to 0.6 to 0.95 elsewhere, with variance, meeting times and coverage unchanged; the Laplace fit already gives the scale): MALA's step size is tuned by dual averaging from the first draw, of the fitted initial distribution, of each of the 4 tuning streams that would have started the pilot chains, a draw of log-density $-\infty$ replaced by $m_1$; dual averaging raises `ValueError` naming a chain that accepted no proposal (as a start outside the support that the proposals never leave, which drove the step size to about $10^{-80}$), and their `TuningReport` holds $m_1$ and $\Sigma_1$ as `mean` and `cov`, which `resume` compares, with the tuned kernel's description, and which the checkpoints' digest hashes with that description (§6.7), with `acceptance`, `rhat`, `n_steps` and `initial_width` `None`, so that neither warning of the pilot (§5.3) runs; they are not computed from one point per chain, where $\hat R$ would be NaN and the warning would say the chains never moved. A found mode whose Laplace mass is below $e^{-10}$ times the largest is dropped; a given one is kept. The fitted initial distribution replaces $\pi_0$ for the pilot pairs and the replicates: a Gaussian at $1.3\Sigma_1$, a Gaussian mixture over the modes at $1.25\Sigma_j$ with the proposal's weights, or the last 20 of 25 states of 32 uncoupled chains of the tuned warped kernel. A found mode whose largest eigenvalue of the negative Hessian times the median variance of the draws exceeds $10^7$, a funnel's neck, is dropped when `detect_exponential_warp` also finds a warp at the draws (#220's singular-neck test; the curvature alone dropped exact Gaussian modes narrow against $\pi_0$, #247). A found mode whose smallest eigenvalue times that variance is below $10^{-7}$ is dropped too: its Laplace start, as at the mode of $e^{-x^4}$, is too wide for pairs to meet (#256). The searches of `find_modes` run with one BLAS thread, since L-BFGS-B's products of $d$-vectors cost more in threads than in arithmetic (#256). `tune` raises when the modes given have another dimension than the draws. It falls back, with an `InputWarning` naming the strategy it then uses, from a warp that maps a draw to a non-finite point or whose Laplace fit fails to the next strategy, and from a mode search left with none, with none given, to `random_walk`; an error in tuning the chosen kernel, a NaN log-density among them, raises as it does for that kernel given directly. `resume` raises when the automatic mode's kernel names other classes than the run's, and warns when an automatic run is resumed with its tuned kernel and an initial distribution other than its fitted one. With `lower` or `upper`, an `Auto` already through the same `BoxWarp` also looks for no warp. The notes say whether a Gaussian block warp was found, with the detector's reason either way. `TuningReport` gains `strategy`, `notes` and `initial`; a saved result keeps the strategy and the notes, and its `initial` holds the fitted distribution's description. It also gains `marginal`, `None` by default or a reference marginal of one coordinate, `(D, q, p)`: the coordinate's index, quantiles $q_k$ and their probabilities $p_k = P(x_D < q_k)$ under the reference, which a saved result keeps and warning 8 of §7.4 checks the run against (#281). The automatic mode fills it, whatever strategy it then uses, whenever the Gaussian block detector grew its grid, accepted or refused, and a `Pullback` around the automatic mode sets it to `None`, since it is a marginal of $u$: $D$ is the driver and $p$ those of $(0.05, 0.25, 0.5)$ whose quantile lies in the grid's refined cells, where the fit is checked. Where at most $10^{-6}$ of the driver's mass lies past those cells, for an accepted warp or one refused for a spike, $q_k = G(\Phi^{-1}(p_k))$ for $\Phi^{-1}(p_k)$ in the refined cells in $u_D$, within $5.1 \times 10^{-5}$ in probability of the exact marginal on 1,998 runs of the hierarchical models and the funnels. Where the detector refused the warp for the mass past them, whose Gaussian tails put too little mass past a heavy tail's end node, off by up to 0.064 on #274's target, $q_k$ are the quantiles of $e^{\ell}$, log-linear between the nodes and continued past the ends by exponentials with the end cells' slopes, as in experiment 1 of #274, within 0.0018 there on 200 runs; on accepted grids this construction was off by up to 0.008, which a correct run of the non-centered model would flag from about $R = 1{,}500$ (#283). The grid's quantiles serve too where the warp cannot be built from the grid. A grid whose end cell's slope does not point inward, or with no such quantile in the refined cells, gives `None`; on the warp's path every quantile lies inside, since the refined cells then span $u_D \in [-4.75, 4.75]$. The private `_detect_gaussian_block` returns it as a third value, `None` where no grid was grown. `TuningReport` checks it when built: $0 \le D < d$, $q$ and $p$ one-dimensional of one nonzero length, $q$ finite and $0 < p < 1$, else `ValueError` naming `marginal`. `"auto"` became the automatic mode after the integrated ablation (#235, ruling of 2026-12-08); random-walk Metropolis is `"rwmh"`.
- **R-TUNE-4:** the result records every tuned value, the pilot meeting times, and the measured relative cost: the mean cost per replicate divided by $m - k + 1$ (DECISIONS #41). (JOA20 §3.1 approximates it by $1 + (k + \mathbb E[\tau - L])/(m - k)$; with $\bar\tau$ in place of $\mathbb E[\tau - L]$ the approximation is too high by $L/(m-k)$ when $L > 1$.)

### 3.6 Coupling bounds (R-DIAG-1)

For any $L$ and $t \ge 0$ (Biswas, Jacob & Vanetti 2019, Thm. 2.5):

$$d_{TV}(\pi_t, \pi) \le \mathbb E\big[\max(0, \lceil (\tau - L - t)/L \rceil)\big] = \sum_{j \ge 1} \mathbb P(\tau > t + jL).$$

- **Estimate:** the bound is estimated by the replicate average, reported as $\min(1, \cdot)$, with the standard error of the average before the cap: the sample standard deviation of the replicates' terms over $\sqrt R$, `nan` for $R = 1$. `diagnostics.tv_bound` and `diagnostics.w1_bound`, and `Result.tv_bound` and `Result.w1_bound`, return the pair `(bound, standard_error)`, as `histogram` returns its masses with their standard errors; `diagnostics.w1_bound(distance_owner, distance_time, distance, n_replicates, lag, t)` takes each record's replicate, which the error needs (DECISIONS #262). The result also reports its leading term at $k$, the fraction of pairs with $\tau - L > k$, with a one-sided 95% Clopper–Pearson upper bound, which stays informative when the fraction is 0.
- **Censored pairs** are known to meet after the cap: the engine compares the chains at the cap before it censors a pair, so $\tau \ge$ cap + 1, and the TV bound and its value at $k$ count a censored pair as meeting at cap + 1 (DECISIONS #99). With censoring the estimate is therefore a lower bound. It is reported with the number censored. The cost takes the time a pair stopped, the cap; the slow-pair check (§6.3) counts a censored pair as unmet at its cap, so a cap equal to the threshold flags it.
- **Use for $k$:** with $L = k$ the bound at $t = k$ is close to $\mathbb P(\tau - L > k)$, which the main run estimates and reports. It exceeds the pilot's $1 - \beta$, because the main run's $\tau - L$ is longer than the pilot's $\tau - 1$: the coupled phase starts from a near-stationary $X_L$. With $\beta = 0.99$ in E01's setting it is 0.019 at $d = 10$ and 0.029 at $d = 30$ (design review D-R5).
- **1-Wasserstein (should):**

  $$d_{W_1}(\pi_t, \pi) \le \mathbb E\Big[\sum_{j=1}^{\lceil (\tau - L - t)/L\rceil} \lVert X_{t+jL} - Y_{t+(j-1)L} \rVert\Big].$$

  It needs the Euclidean distance $\lVert X_s - Y_{s-L}\rVert$ for $L \le s < \tau$, which the engine records. Its value depends on the parametrisation; the documentation says so.

### 3.7 Budgets (should; not built, DECISIONS #22, #271)

Averaging only the replicates completed by a deadline is biased by $-\mathbb E[H\,\mathbb 1(C > t)]$ (Glynn & Heidelberger 1990). The exactly unbiased per-lane estimator (GH91 $\bar\mu_1$, JOA20 §3.3) works as follows:
1. Each lane runs replicates in sequence.
2. At the deadline, a lane with no completed replicate finishes its first. A lane with at least one completed replicate discards the one in progress.
3. The estimate is the equal-weight mean over lanes of each lane's mean.

- **Clock:** a lane's clock counts lockstep iterations, so a replicate occupies its lane for $\max(\tau, m)$ ticks, a function of the replicate alone. A wall-clock deadline also depends on the other lanes; it is offered with that caveat.
- **Scope:** budgets run in-process in v0.1. Pools need long-lived lane tasks and are on the roadmap.

"Keep the first $R$ to finish" and "pool everything completed" are never offered.

---

## 4. Inputs

### 4.1 Target (R-INPUT-1)

- **Log-density:** `log_prob(x, *args, **kwargs)` returns a float for `x` of shape `(d,)`. With `vectorize=True` it takes `(n, d)` and returns `(n,)`.
- **Output shapes:** an output of `log_prob` or `grad` whose shape differs from the expected one only by axes of length 1, such as the `()` that SciPy's `multivariate_normal.logpdf` returns for one point, or a one-element array per point, is reshaped; any other shape raises `ValueError` (DECISIONS #90). The `Target` copies every output, so a function that reuses its output array cannot change states already computed (DECISIONS #94). A function evaluated point by point may return outputs that differ from point to point only by such axes, and on no points it returns an empty array. Integers, booleans and floats convert to float64, and so do real numbers held as objects, such as `Fraction`s or `Decimal`s; any other output, such as `None`, a string or an emcee `(log_prob, blobs)` tuple, raises `ValueError` naming the function and, point by point, the first point where it went wrong (DECISIONS #110). A complex output is its real part when every imaginary part is exactly 0, and raises naming the function and the point otherwise (DECISIONS #109). Floating outputs narrower than float64, as JAX returns without 64-bit mode, are converted and emit an `InputWarning` once per `Target`, naming the function and the returned dtype; on a pool each worker process's copy of the `Target` warns in that process (DECISIONS #110).
- **Gradient:** an optional `grad` with the same signature returns $\nabla \log\pi$, of shape `(d,)` or `(n, d)`. A kernel that needs a gradient raises `ValueError` without one.
- **Value and gradient in one call:** in place of `grad`, an optional `log_prob_and_grad` with the same signature returns the pair $(\log\pi, \nabla\log\pi)$, the value first: a float and shape `(d,)` for one point, shapes `(n,)` and `(n, d)` with `vectorize=True`, as JAX's `value_and_grad` (or its `vmap`) gives. Passing both `grad` and `log_prob_and_grad` raises `ValueError` naming both; `log_prob_and_grad` without `log_prob` raises `ValueError` too, since `log_prob` stays required and serves every evaluation that needs no gradient, such as tuning's adaptive Metropolis chains, and the two must give the same values (DECISIONS #192, #193). `Target.log_prob_and_grad` then calls it once per batch, or once per point without `vectorize`, at every row; an output that is not a pair raises `ValueError` naming the argument and the function, saying that the pair is (log-density, gradient) in that order, and, point by point, the point; each part is checked and converted by the rules of the log-density and of the gradient above, the copy, the shapes, the conversions, the narrow-float warning and NaN or `+inf` values raising with the point included; the errors of a part's shape or type and the warning name the part, the argument and the function ("the gradient of log_prob_and_grad (f)"), and those of a NaN or `+inf` value and of a gradient that is not finite at a start name the argument, as `log_prob`'s and `grad`'s do. Its gradient where its value is `-inf` is still checked, as real numbers of the gradient's shape, but its values are not used: states there carry 0, and the counters keep their meaning: every point counts in `n_log_prob`, those of finite value in `n_grad`, and those whose gradient is taken as 0 in `n_grad_zeroed` (DECISIONS #194). A run with it is bitwise the run with `log_prob` and `grad` when the functions return the same numbers.
- **Special values:** `-inf` is a valid value and is rejected by every Metropolis step. A finite penalty in its place, such as $-10^{10}$, hides the edge of the support from the control variates, so a run counts it in `n_outside_support` as `-inf`: a value at $x'$ counts when it is more than $10^5$ below $\log\pi(x_0)$ and not $\lVert\nabla\log\pi(x')\rVert\,\lVert x' - x_0\rVert \ge 0.01\,(\log\pi(x_0) - \log\pi(x'))$, with $x_0$ the point of highest log-density among the 8 draws of the target check (§6.7), one point for a whole run, so that the count does not depend on how replicates share batches. A concave log-density falls between two points by at most its gradient at the lower one times their distance, and one of heavy tails by not much more, so a proposal that diverges on a smooth target, which the first condition alone counted in 20 of 40 runs of a hierarchical normal model and which cost them their control variates, does not count; a penalty does, which leaves the gradient as it is inside the support, 0, infinite, NaN or an error, unless that gradient times the distance reaches 0.01 of it. The extra gradients are not counted. A target without a gradient is not compared: nothing there tells a penalty from a tail. NaN or `+inf` raises `ValueError` with the offending point, except that a NaN at a point with a coordinate beyond $10^{100}$ in magnitude is `-inf`: such a point is numerically outside every target, and where a leapfrog trajectory has diverged a log-density overflows to $\infty - \infty$. Where the log-density is `-inf`, the gradient is not evaluated, and states there carry a gradient of 0: a gradient kernel proposes from such a point without drift and accepts any proposal of finite density, as RWMH does (DECISIONS #14, #49). Where it is finite, a gradient that is not finite is taken as 0 too: MALA's proposal then has no drift there and HMC's kick none, which keeps both exact, since a Metropolis-Hastings proposal and a leapfrog map stay valid for any drift that depends on the position alone. At the states that chains start from, such a gradient raises `ValueError` with the point instead: a MALA chain could not leave such a start, since a move back is accepted only if the reverse proposal, which carries the full drift, could return. The chains of tuning's dual averaging, which start from the pilot's last states, are the exception: there such a gradient is taken as 0, since only the step size depends on them (DECISIONS #113). The target counts the gradients taken as 0, and the replicates and the result carry the count. The pilot pairs or the replicates of a run that meet one emit an `InputWarning`, from the run's monitor as soon as this process's target counts one, and from the replicates after a run on a pool; tuning does not (DECISIONS #67).
- **Gibbs:** with a kernel that needs no log-density, a Gibbs kernel or a mixture of them, `log_prob` may be `None` (§5.7).
- **Determinism:** the log-density must return the same value at the same point. A stochastic log-density can split chains that have met. The documentation says so.
- **Layer C:** a `Target` object wraps these functions, counts evaluations, and presents a batched interface `(n, d) -> (n,)` to kernels, whether or not the user's function is vectorised.

### 4.2 Initial distribution (R-INPUT-2)

`init` may be any of:
- an object with `rvs(random_state=rng)`: a frozen SciPy distribution, a helper (`telescopic.initial.Normal`, `Uniform`, `Empirical`), or a proposal of the independence sampler (`MultivariateT`, `MixtureStudentT`; §5.6, DECISIONS #296). A draw is normalised to shape `(d,)` with $d \ge 1$: SciPy returns shape `()` for a one-dimensional multivariate normal, and `(1, d)` for a Dirichlet;
- a callable `init(rng) -> array (d,)`;
- an array of points of shape `(n, d)`, used as the uniform distribution over its rows. This lets emcee users start from an existing ensemble without losing unbiasedness.

Rules:
- $X_0$ and $Y_0$ are independent draws from the replicate's own stream.
- `ndim` is inferred from a draw.
- A draw with the wrong shape or non-finite entries raises `ValueError`.
- A draw with $\log\pi = -\infty$ emits an `InputWarning`, once per run: in this process as soon as the engine's progress report counts one, on a pool when the run ends, as for slow pairs (§6.3). The chains leave it as §4.1 describes; a start many proposal scales outside the support may never leave, so the slow-pair warning of a pair that started there says so, the censoring warning advises a cap rather than none when a censored pair started there, and a pilot that cannot choose $k$ names such starts (DECISIONS #130). Each of these messages advises a $\pi_0$ inside the support, or, when the pairs start from the automatic mode's fitted initial distribution, says so and advises `lower` and `upper` or a kernel named explicitly, or only the kernel when `lower` or `upper` already put it through a `Pullback`. The fitted start is recognized from the report's strategy, any but `random_walk`, which a loaded result keeps (#264).

The documentation recommends a $\pi_0$ that is overdispersed relative to $\pi$ and covers all its modes (JOA20 §2.3; AJ24), but not by orders of magnitude. A replicate whose chain $X$ is still far away at $k$ is averaged without correction, and only rarer replicates whose chain $Y$ is late balance it, so the estimates of second moments become heavy-tailed. On the README's line fit, Gaussians 2 and 10 times wider than the posterior never raised the variance warning in 20 runs; 100 times wider, 6 runs raised it, and from $\mathcal N(0, 10I)$, 70 posterior standard deviations away, 11 runs did, with standard deviations from 4.2 times the truth to a negative variance (`notes/experiments/m9_initial_width.out`). For a unimodal posterior, an optimiser's fit with its inverse Hessian scaled by 100 is a practical start (DECISIONS #35).

### 4.3 Parameter names

`names` (a sequence of `d` strings) labels summaries and plots. The log-density still receives arrays. Since `d` comes from a draw of the initial distribution, a `names` of another length raises `ValueError` saying the dimension the initial distribution draws; there is no `ndim` argument (DECISIONS #111).

### 4.4 Gradient check (R-INPUT-3)

A sampler built with `grad` and a kernel whose `needs_grad` is true (MALA, HMC, or a mixture with one of them), or the automatic mode, compares `grad` with central differences of `log_prob` in its constructor; one built with `log_prob_and_grad` compares its gradient with central differences of its own values, at most at the same points but for one exception (see Cost), and never calls `log_prob` there, so that the check bears on the values and gradients that the chains use (DECISIONS #195). The check runs before any tuning, unless `check_grad=False` is passed to `CoupledSampler` or `sample` (default `True`, DECISIONS #159). It runs whatever the kernel's tuning state, the pool and `vectorize` (DECISIONS #160). The check is design (N) of the second pre-registered experiment of issue #123 (`notes/experiments/x123/PREREGISTRATION.md`, section 2; the floor of design (H) and the relative floors are not part of it):

- **Lines.** From the generator of namespace 3, replicate 0, of the root seed (§6.1), which no run reads, it draws $3P$ points of $\pi_0$, $P = 8$: $x_p, a_p, b_p$, then random signs. The line at $x_p$ has direction $u_p = a_p - b_p$, with the fallbacks of the registration where $u_{pi} = 0$ or $|u_{pi}| < \sqrt{\epsilon_{64}}|x_{pi}|$, and points $x_p + t h u_p$, $t \in \{\pm1, \pm2\}$, $h = \epsilon_f^{1/3}$ for the epsilon of the dtype of the log-density's values (of `log_prob`, or of the first part of `log_prob_and_grad`).
- **Rule.** A line disagrees when the gap $|G - D|$ between the change that `grad` predicts and the central difference exceeds $S(T + R_f + R_g)$, $S = 10$: the truncation estimate, the rounding of `log_prob` from fourth differences (pooled, per line, and at least $64\epsilon_f|\log\pi|$), and the rounding of `grad`, measured by a probe where `grad` returns a dtype narrower than float64. The check decides on the recorded gap and tolerance, both divided by $h$: the inequality is strict, and the ratio of the two only chooses and describes the line that the warning reports (DECISIONS #171). A point is skipped where the density is zero or the gradient is not finite; a line that reaches zero density, or whose steps round away in the dtype of `log_prob` ($w_1 \le 0$ or $w_2 \le w_1$, as with a float32 `log_prob` and a start whose spread is tiny beside its distance from 0), is not compared.
- **Cost.** 40 evaluations of `log_prob` and 8 of `grad` at any $d$, 8 more of each for a narrow `grad` and again for a narrow `log_prob`; a `log_prob` whose dtype narrows only after the first draw sweeps again at the narrower dtype (88 evaluations of `log_prob` and 24 of `grad` for the function of `tests/test_gradient_check.py` that turns float32 where $x_0 > 0$); and $6P = 48$ draws of $\pi_0$, two passes of $3P$. With `log_prob_and_grad`, each point is one evaluation of it, at most at the points where the check of `log_prob` and `grad` with the same dtypes evaluates `log_prob`: 40 for float64 values, in 16 calls with `vectorize=True`, and as many as of `log_prob` in the narrower cases that `tests/test_gradient_check.py` compares; the exception is a gradient narrower than float64 only where the value is `-inf`, where it evaluates more points and compares with a wider tolerance (DECISIONS #195). It reads the gradient's dtype at draws of zero density too, where `grad` is not called, so it can see a narrow gradient one sweep earlier and evaluate fewer points: 28 for a float32 gradient whose first draw has zero density, where the two functions take 52 evaluations of `log_prob` and 12 of `grad` (DECISIONS #195). The evaluations go through a `Target` of its own, so that the sampler's counters are untouched, and that `Target` counts as having warned of a narrow dtype, so that the check emits no precision warning and installs no warning filter (DECISIONS #170). The registered code, which the package reproduces line for line, peaked at 15.4 to 16.1 vectors of $d$ float64 at $d = 1{,}000$ and 13.4 to 14.4 at $d = 10{,}000$ (`notes/experiments/x123/cost.out`). Results with and without the check are bitwise identical.
- **Record.** `CoupledSampler.gradient_check` is a `diagnostics.GradientCheck` (the draw, numbered 1 to 8, the gap, tolerance and predicted change of each compared line in nats along $u_p$, the ratios, the skipped points and the unusable lines), or `None` when the check did not run (DECISIONS #161).
- **Warnings.** A line that disagrees emits one `InputWarning` that gives, for the line of the largest ratio, the gap in nats across the spread of $\pi_0$, relative to the predicted change and to the tolerance, and the draw; says that `grad` is not the derivative of `log_prob` as computed (with `log_prob_and_grad`, that the gradient of `log_prob_and_grad` is not the derivative of its log-density, the names of every message of the check); and says what to look for, that a gradient approximate by design is expected to warn, and that `check_grad=False` turns the check off. A check that compared no line emits an `InputWarning` that says so (DECISIONS #162). An error raised inside the check, by `log_prob` or `grad` or by the `Target` about what they return, is raised again unchanged in type and message, with a note (`BaseException.add_note`) that it was raised in the gradient check, which evaluates `log_prob` and `grad` (or `log_prob_and_grad`) at draws of $\pi_0$ when the sampler is built (DECISIONS #163, #195).

The documentation states what a warning and silence mean, with the measured figures of the experiment and its review (`notes/experiments/x123/RESULT.md`, `review/REVIEW.md`): silent on exact gradients of smooth code (no warning in the 32,700 registered checks of 109 correct families), on piecewise-linear tables with knots $10^{-4}$ apart or wider and on periodic terms of up to $10^4$ periods per unit across a start of standard deviation 1; a warning on gradients approximate by design; possible warnings on correct gradients of strongly periodic or finely tabulated log-densities from a wide start; and silence as weak evidence from a start at a mode or a point, for an error away from the start, for $|\log\pi|$ above about $10^9$, and for a float32 `log_prob` in high dimension.

---

## 5. Kernels and couplings

### 5.1 Kernel contract (R-KER-1)

A kernel is a picklable configuration object with:

```text
needs_grad: bool                                            # evaluates the gradient
needs_log_prob: bool                                        # evaluates the log-density; false for Gibbs kernels (DECISIONS #15)
check_target(target)                                        # raises ValueError if the target lacks either (DECISIONS #19)
step(target, state, draws) -> (state, acceptance)          # one transition for n chains; acceptance probabilities
coupled_step(target, sx, sy, draws) -> (sx, sy)             # one coupled transition for n pairs
tune(target, initial, rng=None, *, pilot=None) -> (kernel, report)   # (self, None) if nothing is unset
markov_fields: tuple[str, ...]                              # the fields of State.extra in the Markov state; () (DECISIONS #256)
init_extra(state) -> dict                                   # initial values of the kernel's own fields, which init_state attaches; {}
```

- **States:** `State(x, log_prob, grad, extra)` are batch-first: `x` is `(n, d)`, `log_prob` is `(n,)`, and `grad` is `(n, d)` or `None`. A kernel returns states with the fields of its input states, valid at the returned positions, so a kernel that needs no gradient still evaluates one for states that carry it: mixtures of gradient and gradient-free kernels then keep valid caches. Kernels never modify their input states. `extra` maps names to batch-first arrays that belong to one kernel; the kernel names in `markov_fields` those that are part of its Markov state, and the others are caches that it checks before use. A kernel carries unchanged the fields it does not know; `select` and `put` do so for it. A `Mixture` prefixes each component's fields with its index and refuses components with Markov fields (DECISIONS #256).
- **Randomness:** `draws` supplies random numbers row by row from each replicate's stream (§6.1). Its `normal(d)`, `uniform()`, `log_uniform()`, `generator(i)` and `child(i)` give `(n, d)` normals, `(n,)` uniforms and their logarithms, row `i`'s `numpy.random.Generator`, and a new child of it (§6.1).
- **Tuning:** `tune` returns a tuned copy. `pilot` passes adaptive Metropolis chains already run, so a `Mixture` tunes its components on one pilot (DECISIONS #5).
- **R-KER-2:** each marginal of `coupled_step` has exactly the law of `step`.
- **R-KER-3:** the engine declares a meeting when the returned positions and `markov_fields` of a pair are equal under `==` (R-EST-2). A coupling that makes the two proposals identical gives $Y$ a copy of $X$'s proposal and its cached log-density, never a recomputation, so that equality is exact.
- **R-KER-4:** the built-in couplings keep equal states equal. The engine does not rely on this: it never applies `coupled_step` to an equal pair.
- **R-KER-5:** each kernel documents the random numbers it consumes per step.
- **R-KER-6:** for a target evaluated point by point, a row's arithmetic does not depend on the other rows of the batch: kernels compute row-wise linear algebra with `np.einsum` (without `optimize`) or elementwise operations, never with BLAS-backed `@` or `solve` on a batch, which give a row different bits in a batch of one than in a larger batch (design review D-R4). R-EXEC-2 depends on this. For a vectorized target (`target.vectorize`), the kernels' products of a batch of rows with a $d \times d$ factor are BLAS's (`vectors @ matrix.T`), whose bits depend on the batch: the random-walk and Langevin proposals behind RandomWalk and MALA, HMC, `reflection_maximal` (with `blas=True`) and the tuning pilot. A coupled step computes each chain's products in a call of its own, of the same shape, since two equal rows of one BLAS call can get different bits; equal chains then stay equal. `MultivariateT`, whose interface receives no target, keeps `einsum` (D-20, DECISIONS #189). Outside this requirement: a vectorized target whose own arithmetic gives equal rows of one call different bits (HMC's coupled step evaluates both chains in one call of the target) can separate equal chains inside a step; the engine never steps a pair that has met, so no run is affected.

### 5.2 Coupling primitives (R-CPL)

All three work on batches and in log space.

**Reflection-maximal coupling** of $\mathcal N(\mu_x, \Sigma)$ and $\mathcal N(\mu_y, \Sigma)$, with $\Sigma = CC^\top$ (R-CPL-1). This is JOA20 §4.1, after Bou-Rabee, Eberle & Zimmer (2020):

```text
delta = C^{-1} (mu_x - mu_y)                      # C^{-1} precomputed by the kernel
z ~ N(0, I);  u ~ U(0, 1);  x' = mu_x + C z
if log u < -(z . delta) - |delta|^2 / 2:  identical; y' = x'      # a copy, never recomputed
else:  y' = mu_y + C z - 2 (z . delta) / |delta|^2 (mu_x - mu_y)
```
- The reflection is $y' = \mu_y + C(z - 2(e\cdot z)e)$ with $e = \delta/\lVert\delta\rVert$; since $Ce = (\mu_x - \mu_y)/\lVert\delta\rVert$, it reuses $Cz$, so a call takes one product with $C^{-1}$ and one with $C$ (DECISIONS #211).
- It is maximal: $\mathbb P(x' = y') = 2\Phi(-\lVert\delta\rVert/2)$.
- Its cost is deterministic: $d$ normals and 1 uniform.
- $\delta = 0$ gives `identical` with probability 1, so the reflection's coefficient $2(z\cdot\delta)/\lVert\delta\rVert^2$ is needed, and used, only on rows with $0 < \lVert\delta\rVert^2 < \infty$. The test is exact: a threshold would copy $Y = X$ for a small non-zero $\delta$ and bias $Y$'s marginal.
- A $\delta$ that is not finite, from a drift that overflowed, or whose $\lVert\delta\rVert^2$ overflows, always fails the test; there $e = 0$, and the reflection's term with it, so $y' = \mu_y + Cz$, which keeps $Y$'s marginal.

**Rejection maximal coupling** of distributions $p$ and $q$ with samplers and normalised log-densities (R-CPL-2). This is JOA20 Algorithm 2 (Thorisson):

```text
X ~ p;  u ~ U(0, 1)
if log u + log p(X) < log q(X):  return (X, X)
repeat: Y ~ q;  u' ~ U(0, 1)  until  log u' + log q(Y) > log p(Y);  return (X, Y)
```
- Where either log-density of a draw is infinite, the pair is not identical and the loop accepts the draw. Such a draw, as one that underflowed to the edge of its support, stands for the mass of an interval whose ratio of densities is unknown, so each chain keeps its sampler's law; and $u = 0$ cannot copy $X$ to $Y$ where $q(X) = 0$ (DECISIONS #60). Such draws can be frequent: a third of Beta(0.01, 0.01)'s are 1.0, its mass within $2^{-53}$ of 1, where the pair is not identical even for $p = q$, though its draws can be equal. No caller in the package couples equal laws: the engine runs X alone once a pair has met, and Gibbs draws once for chains whose conditionals agree.
- A log-density with one value per coordinate, as from array parameters, is summed: the joint log-density of independent coordinates. A draw of SciPy's `dirichlet`, of shape $(1, k)$, is evaluated as shape $(k,)$, and where a component whose $\alpha$ is below 1 is 0, which SciPy's logpdf refuses, its log-density is $+\infty$; other draws are evaluated as drawn. NaN raises `ValueError`.
- The expected number of draws is 2, with variance $2(1 - \mathrm{TV})/\mathrm{TV}$ (research note `mh_couplings.md` §1).
- **Option $\eta \in (0, 1]$** (Gerber & Lee; AJ24 Algorithm 2):
  - the first test becomes $u < \min(\eta, q(X)/p(X))$;
  - the loop condition becomes $u' > \eta\, p(Y)/q(Y)$;
  - the meeting probability is $\int \min(\eta p, q)$ over the draws whose log-densities are finite;
  - the variance of the draw count is at most $2\eta/(1-\eta)$.

**Maximal coupling of finite discrete distributions** $p, q$ on $\{1, \dots, K\}$ (R-CPL-3). This is JOA20 §5.4, computed in log space:
- With probability $\alpha = \sum_i \min(p_i, q_i)$, draw $i \sim \min(p, q)/\alpha$ and return $(i, i)$.
- Otherwise draw $i$ and $j$ independently from the normalised residuals.
- Each row of log-probabilities needs a finite maximum and no NaN; otherwise `ValueError`.
- The cost is deterministic.

**Coupling objects** (DECISIONS #225, #226). `MetropolisHastings(proposal, coupling)` is the Metropolis–Hastings kernel of a `Proposal`, coupled by a `Coupling` of that proposal; `RandomWalk`, `MALA` and `Independence` are its subclasses.
- A `Proposal` draws $x' \sim q(\cdot \mid x)$ (`sample`, which also returns what the ratio needs of the draw), evaluates the target at the proposals (`evaluate`), and gives the log acceptance ratio $\log\pi(x') - \log\pi(x) + \log q(x \mid x') - \log q(x' \mid x)$ (`log_alpha`); `init_extra` gives the initial values of its own fields of `extra`, which `evaluate` may fill at the proposals, and the shipped `IndependenceProposal` refreshes its cache in the current states through a private hook (DECISIONS #257). The shipped proposals are `RandomWalkProposal(factor, inverse)`, $x' = x + Bz$; `LangevinProposal(factor, inverse)`, $x' = x + B(h/2 + z)$ with $h = B^\top\nabla\log\pi(x)$; and `IndependenceProposal(distribution)`, $x' \sim q$. The Gaussian proposals raise `ValueError` unless `factor` and `inverse` are finite square matrices of one shape with `inverse @ factor` the identity to within rounding, and `IndependenceProposal` raises `TypeError` for a distribution without `sample` and `log_density` (DECISIONS #228, #229). `proposal=None` leaves a subclass untuned until it tunes its proposal.
- A `Coupling` draws the proposals of both chains (`couple`), returning them with a mask of identical rows, where $y'$ equals $x'$ (a copy of its rows, or the same array when every pair shares one draw, which the coupled step then evaluates once), and says which proposals it couples (`supports`). The constructor raises `ValueError` unless `coupling.supports(proposal)`.
- A step draws, evaluates, and accepts when $\log u$ is below the ratio. A coupled step draws the pair from the coupling, evaluates identical proposals once (R-KER-3), and accepts both chains with one uniform.
- The compositions offered are those with a published analysis, and `supports` matches the proposal's exact type, so that a subclass that changes `sample` is refused instead of receiving a coupled step that does not match its step:

| Coupling | Proposal | Construction |
|---|---|---|
| `Reflection()` | `RandomWalkProposal` | reflection-maximal, JOA20 §4.1 |
| `Reflection()` | `LangevinProposal`, and TamedMALA's private subclass of it | reflection-maximal, JOA20 §4.4 |
| `Maximal()` | `RandomWalkProposal` | rejection maximal with $\eta = 1$, JOA20 Algorithm 2 |
| `Shared()` | `IndependenceProposal` | one shared proposal, O'Leary, Wang & Jacob (2021) |

- `Reflection` asks the proposal for its reflection-maximal pair (`reflect`): the random-walk proposal draws it with `reflection_maximal`, and the Langevin proposal in whitened coordinates (§5.4), so each kernel keeps the arithmetic it had. `Maximal` has no $\eta$: with $\eta < 1$ equal states would receive identical proposals only with probability $\eta$. Other compositions, such as MALA with `Maximal`, are experiments under DECISIONS #69.

### 5.3 Random-walk Metropolis–Hastings (R-KER-RW)

`RandomWalk(cov=None, *, scale=None, coupling="reflection")`. `coupling` accepts `"reflection"`, `"maximal"`, `Reflection()` or `Maximal()`, and the attribute returns what was given; it is read-only.

**Proposal:** $x' = x + \lambda C z$, where $CC^\top$ = `cov`, $\lambda$ = `scale`, and $z \sim \mathcal N(0, I)$.

**Acceptance:** accept when $\log u < \log\pi(x') - \log\pi(x)$. A current state with $\log\pi(x) = -\infty$ accepts any proposal with a finite log-density and rejects one with $-\infty$; $-\infty - (-\infty)$ is never computed as a number.

**Couplings:**
- `"reflection"` (default; JOA20, O'Leary 2021): reflection-maximal proposals and a common $u$.
  - It uses at most two log-density evaluations per step, one when the proposals are identical.
  - It consumes $d$ normals and 2 uniforms.
- `"maximal"`: rejection maximal coupling with independent residuals, for comparison and teaching. Its meeting times grow exponentially with $d$ (JOA20 §4.2), and the documentation says so.

**Tuning (R-TUNE-1):**
- **Pilot:** 4 adaptive Metropolis chains from $\pi_0$, each running $\max(2000, 200d, 10d^2)$ steps; beyond 20 dimensions they refactor the covariance and keep their states every $\lceil d/20\rceil$ steps (DECISIONS #34). Each chain adapts its own global scale by Robbins–Monro steps of size $(t+1)^{-0.6}$ toward acceptance 0.234 (Andrieu & Thoms 2008). The chains share one proposal covariance: the running mean and covariance, with step $1/(t+1)$, of all their states, started from the variances of 100 draws from $\pi_0$ (Haario et al. 2001; pooled as in Craiu, Rosenthal & Yang 2009; DECISIONS #7). Chain $c$ reads its normals and uniforms in order from the two children of its generator, replicate $c$ of the tuning namespace, as a run's replicate does (§6.1), drawn 256 steps at a time (DECISIONS #213).
- **Covariance:** pooled over the second halves of the chains, plus $10^{-10}$ times each coordinate's variance on the diagonal, or $10^{-10}$ for a coordinate of variance 0. The pilot's own factorisations add $10^{-12}$ times each variance (DECISIONS #47).
- **Scale:** $2.38/\sqrt d$, `RandomWalk`'s default (DECISIONS #7).
- **Divergence:** where the target is flat in some direction, the scales can grow until the running sum of the covariance overflows, as it also does for a proper target whose scales are near the float64 limit (about $10^{153}$); the pilot then raises `ValueError` saying that the tuning chains diverged and the target may be improper or its scales near that limit (DECISIONS #112).
- **Report:** the pilot acceptance rates, $\hat R$ per coordinate and the initial width of warning 7 of §7.4; `None` for the automatic mode's `unimodal` and `multimodal` strategies, which run no pilot (R-TUNE-5), and whose report raises neither warning below. A `ConvergenceWarning` when the chains disagree: $\hat R > \sqrt 2$ in some coordinate, where the chain means spread more widely than the chains themselves, a sign of several modes or of chains that have not converged (DECISIONS #6, #118), or $\hat R$ is NaN in some coordinate, where all four chains sat at one value, so the pilot never moved in it. The message gives the largest finite $\hat R$ with the advice about modes when it exceeds $\sqrt 2$, worded conditionally, "unless the initial distribution already covers every mode, use one that does", since an initial distribution that covers them can still give disagreeing chains (DECISIONS #128), and names the NaN coordinates with advice about the target's scale and the kernel's parameters, joining the two when both occur (DECISIONS #122). Chains that agree do not show that the target has one mode: on $0.7\,\mathcal N(-6e_1, I) + 0.3\,\mathcal N(6e_1, I)$ from $\mathcal N(0, 100I)$, the four chains, which share one covariance, ended in one mode in 15 of 20 runs at d = 10 and 18 of 20 at d = 32, settling on one side during their descent, before all four reached a mode (`notes/experiments/i102_q1_split.out`).

### 5.4 MALA (R-KER-MALA)

`MALA(step_size=None, *, cov=None)` requires a gradient. Its coupling is `Reflection` (DECISIONS #12).

**Proposal:** $x' = x + \tfrac{\epsilon^2}{2} \Sigma\nabla\log\pi(x) + \epsilon C z$, with $\Sigma = CC^\top$ = `cov`. The acceptance ratio includes the forward and reverse proposal densities. A proposal with $\log\pi(x') = -\infty$ is rejected whatever its gradient.

**Coupling:** reflection-maximal coupling of the two Gaussian proposals, which share the covariance $\epsilon^2\Sigma$, plus a common $u$ (JOA20 §4.4; AJ24 §4.3).

**Computation:** in whitened coordinates. With $B = \epsilon C$ and $h = B^\top\nabla\log\pi(x)$, the proposal is $x' = x + B(h/2 + z)$, and $\log q(x \mid x') - \log q(x' \mid x) = (\lVert r\rVert^2 - \lVert r + (h + h')/2\rVert^2)/2$ with $r = B^{-1}(x' - x) - h/2$; the coupled step reflects the whitened difference of the means $\delta = B^{-1}(x - y) + (h_x - h_y)/2$. A step costs 3 products with $B$ or $B^\top$ per row and a coupled step 7, and both read their draws in the order of the form they replaced ($d$ normals, then the uniforms), so they are the same kernel; `reflection_maximal` is unchanged (DECISIONS #216, #217).

**Tuning:** `cov` from the RWMH pilot of §5.3, then $\epsilon$ by dual averaging toward acceptance 0.574, on 4 chains started from the pilot's last states (Hoffman & Gelman 2014, §3.2.1, with their constants; 1000 iterations from $\epsilon_0 = 1.65\,d^{-1/6}$, on the chains' mean acceptance probability; DECISIONS #13). `telescopic.tuning.scan_step_size(kernel_at, target, initial, cov, rng=None, *, candidates=None, n_pairs=8, n_steps=8, target_acceptance=0.574)` chooses a step size instead, for a kernel with a given `cov`: from `candidates`, by default nine points from 0.2 to 2.05 times $1.4\,d^{-1/6}$, it runs `n_steps` coupled steps of `kernel_at(eps)` from `n_pairs` pairs of starts drawn from `initial` (§6.1), with the same starts and random numbers for every candidate, starts checked as `init_state` checks them, and `ValueError` when every start has log-density $-\infty$. A candidate whose chains leave the finite numbers or that accepts less than 0.08 of its proposals is out; the others are scored by the steps after which the pairs met, the contraction in the metric of `cov` of the distance between the chains of the pairs that did not, and the distance of the acceptance rate from `target_acceptance`, with the weights of its docstring; the highest score wins, the smaller step on a tie. When every candidate is out it returns the finite one of highest acceptance rate, the smaller on a tie, or the smallest candidate when none stays finite, with a `ConvergenceWarning` (DECISIONS #297).

**TamedMALA** (R-KER-TMALA). `TamedMALA(step_size=None, *, cov=None, alpha=0.5)` is MALA with the whitened drift tamed coordinate by coordinate, $\tilde h_i = h_i/(1 + \alpha\lvert h_i\rvert)$ for $h = B^\top\nabla\log\pi(x)$, with $\lvert \tilde h_i\rvert \le 1/\alpha$ and the limit $\operatorname{sign}(h_i)/\alpha$ where the denominator overflows. The proposal is $x' = x + B(\tilde h(x)/2 + z)$, the ratio uses $\tilde h$ at both ends, and the coupling, tuning (with $\alpha$ kept), draws and cost are MALA's: the taming is a private subclass of `LangevinProposal` that overrides only its drift, and `Reflection()` lists it, not a separate kernel (DECISIONS #304). The taming follows MALTA's truncated drift (Roberts & Tweedie 1996) and the coordinate-wise taming of Brosse et al. (2019). It claims no geometric ergodicity; on Neal's funnel neither it nor MALA is geometrically ergodic (DECISIONS #301).

### 5.5 HMC (R-KER-HMC)

`HMC(step_size=None, n_steps=None, *, cov=None, jitter=0.5, meeting_weight=0.05, meeting_scale=1e-3)` requires a gradient. It follows Heng & Jacob (2019), with a step jittered at each trajectory (DECISIONS #250).

**Marginal kernel.** With probability $1 - \gamma$ ($\gamma$ = `meeting_weight`, the mixture weight of the meeting component), take a leapfrog step:
- the step $\epsilon_u = \epsilon(1 + j(2u - 1))$, $u \sim \mathcal U(0, 1)$ drawn afresh for each trajectory, with $j$ = `jitter` in $[0, 1)$ and $\epsilon$ the nominal step; $j = 0$ reads no $u$ and is the fixed-step kernel, bit for bit;
- whitened momentum $\nu \sim \mathcal N(0, I)$;
- `n_steps` leapfrog updates of size $\epsilon_u$: $\nu \leftarrow \nu + \tfrac{\epsilon_u}{2}C^\top\nabla\log\pi(x)$, then $x \leftarrow x + \epsilon_u C\nu$, then the half step again; `n_steps` is that of the nominal step, so the jitter varies the length of the trajectory between $1 - j$ and $1 + j$ times its nominal value;
- accept on the change in $\log\pi(x) - \tfrac12\lVert\nu\rVert^2$;
- a trajectory that reaches a non-finite position or a point with $\log\pi = -\infty$ stops there and is rejected, without raising.

A trajectory at a fixed step leaves $\pi$ invariant, and $u$ does not depend on the state, so the jittered trajectory, a mixture of them, does too. The draws of a step are, in order: the uniform that chooses the component; then, for a trajectory, $u$ (when $j > 0$), $d$ normals and the accept uniform.

With probability $\gamma$, take a RWMH step with proposal covariance $\sigma^2\Sigma$, where $\sigma$ = `meeting_scale`. Heng & Jacob use $\sigma^2 I$; the whitened $\sigma^2\Sigma$ makes the component invariant to the scale of each coordinate (D-24).

**Coupling:**
- a common uniform chooses the component, so both chains use the same one;
- the leapfrog component shares $u$, $\nu$ and the accept uniform, so the chains contract but do not meet; each chain reads its numbers in the order of the step alone, so its marginal transition is the uncoupled one, and equal chains get identical arithmetic;
- the RWMH component uses the reflection-maximal coupling of §5.2, so close chains meet exactly.

Heng & Jacob used the rejection maximal coupling for this step. Both couplings are maximal; reflection has deterministic cost (D-11).

**Tuning:**
- `cov` from the RWMH pilot;
- $\epsilon$ by dual averaging toward acceptance 0.8 of the jittered trajectories alone, as for MALA but from $\epsilon_0 = d^{-1/4}$ (DECISIONS #13);
- `n_steps` $= \lceil 1/\epsilon \rceil$, a trajectory of length about 1 in whitened coordinates, as in Heng & Jacob, and at most 1,000 (DECISIONS #17). For a Gaussian direction of whitened frequency $\omega$ the difference between the chains scales by $\cos(\omega\,\epsilon\,n)$, which stays below 1 in magnitude for $\omega < \pi$. A length of $\pi/2$ would contract most at $\omega = 1$ but not at all at $\omega = 2$, a direction whose variance the pilot underestimates fourfold (design review D-R12; D-24). That factor is the limit of small steps: $n$ leapfrog steps scale the difference by $\cos(n\theta)$, $\theta = 2\arcsin(\epsilon\omega/2)$, and where $n\theta$ is near a multiple of $\pi$ the trajectories do not contract along that direction. With the automatic `n_steps` and a tuned `cov` that leaves the frequencies near 1, the tuned fixed step stays away from a resonance (the largest factor was at most 0.45 in every such run of the outputs below); a given `n_steps`, or a given `cov` that leaves frequencies away from 1, can put the tuned fixed step on such a resonance, which the tuning, driven by the acceptance rate, does not see (issue #137, `notes/experiments/i137_baseline.out`, `i137_default_cap.out`, `i137_reproduce_unequal.out`). The jitter is the remedy: it spreads $n\theta$ over a range of phases at each trajectory, so the pair contracts on average along every direction. In the pre-registered test of issue #91 (`notes/experiments/x91/PREREGISTRATION.md`, `score.out`), the jitter at $j = 0.5$ chose `k` at every seed of every resonant Gaussian cell, where the fixed step could not at 2 of 5 seeds of `examples.gaussian(10)` with `n_steps=3` and 2 of 10 with `n_steps=10`, and at 4 of 30 of the Gaussian of unequal scales with `cov=np.eye(10)`; its median meeting cost on the Gaussians without a resonance was at most 1.17 times that of the fixed step (DECISIONS #250). It does not fix the banana from $U[-5, 5]^2$ or the banana curved in 20 dimensions, and nothing above $d = 20$ was tested.

The documentation says that settings optimal for HMC alone can fail to contract when coupled (Heng & Jacob §5), names the resonance, the two settings that expose it without the jitter, and that the jitter removes it, and says that meeting times should be checked.

### 5.6 Independence Metropolis–Hastings (R-KER-IMH)

`Independence(proposal=None)`. `proposal` has `sample(draws)`, returning `(n, d)` from the buffered normals, and a batched, normalized `log_density(x)`: the density of what `sample` draws, positive wherever `sample` can land (DECISIONS #125). A NaN or `+inf` value of `log_density` raises `ValueError` with the point, as a NaN or `+inf` value of the target's log-density does (§4.1, DECISIONS #91). The built-ins are `MultivariateT(mean, cov, df=5)` and `MixtureStudentT(means, covs, weights=None, df=5)`, a mixture of such components. `MixtureStudentT.from_modes(target, modes, *, covs=None, df=5, scale=1.25, weight_floor=0.1)` builds one from known modes, a mixture of Student-$t$ proposals as in Oh & Berger 1993 and Ardia, Hoogerheide & van Dijk 2009: a component at each mode $m_j$ with scale matrix `scale` $\Sigma_j$, and weights $(1 - \varphi) Z_j / \sum_l Z_l + \varphi / K$ over the $K$ modes, with $\log Z_j = \log\pi(m_j) + \tfrac12 \log\det\Sigma_j$ and $\varphi$ = `weight_floor`. Without `covs`, $\Sigma_j$ is the inverse negative Hessian of $\log\pi$ at $m_j$ from central differences of the gradient, with step $\varepsilon_\mathrm{mach}^{1/3}\max(1, |m_{ji}|)$ along coordinate $i$, $\varepsilon_\mathrm{mach}$ the float64 machine epsilon; a Hessian that is not finite or not negative definite raises `ValueError` naming the mode, and a target without a gradient must give `covs`, and a gradient that the target zeroes at a probe raises too (DECISIONS #289, #290). That Hessian is `telescopic.tuning.laplace_covariance(target, mode)`. `telescopic.tuning.find_modes(target, initial, rng=None, *, n_starts=None, max_modes=6, max_iter=None)` returns modes and their Laplace covariances for `from_modes`: L-BFGS-B (Byrd et al. 1995) from each of `n_starts` $= \min(16, \max(8, 2d))$ draws of `initial` of finite density, from the tuning stream of chain 0 (§6.1), with both of its tolerances 0, so that it stops after `max_iter` $= \max(100, 2d)$ iterations by default or where it can make no progress; an optimum is a mode when its negative Hessian is positive definite and its Newton decrement $\sqrt{g^\top\Sigma g}$ is at most 0.5; two modes within 2 standard deviations of each other under both covariances are one, and the one of higher density is kept; the modes are ranked by $\log Z_j$; a `ConvergenceWarning` reports the optima that are not modes and lie more than 2 standard deviations from every mode, and the modes beyond `max_modes` with their share of the Laplace mass (DECISIONS #295). `MultivariateT` and `MixtureStudentT` also have `rvs(random_state)`, so that a proposal can be the initial distribution (DECISIONS #296).
- **Acceptance:** accept when $\log u < [\log\pi(x') - \log q(x')] - [\log\pi(x) - \log q(x)]$. The weight $\log\pi - \log q$ is $-\infty$ wherever $\log\pi = -\infty$, even where $\log q = -\infty$ too, so a chain at zero density accepts any proposal of finite density, as RWMH does (DECISIONS #116). The weight of a proposal is $-\infty$ wherever $\log q = -\infty$, even where $\log\pi$ is finite, so it is rejected: `sample` drew a point that `log_density` gives no mass, such as a draw clipped onto the edge of an open support, which has zero mass under $\pi$ and positive mass under the sampler, and the Metropolis–Hastings rule for such a point is rejection. A weight of $+\infty$ accepted it, and its chain then rejected every later proposal (DECISIONS #125). The weight of a current state where $\pi > 0$ and $q = 0$ stays $+\infty$, so its chain rejects every proposal; with proposals there rejected, a chain of the kernel used alone is at such a state only if it started there. Inside a `Mixture` with a kernel that reaches the rest of the support, such states arise in correct runs, and rejecting every proposal from them is the rule that keeps $\pi$ invariant under the independence component, since a rule that moved the chain off would carry mass out of a set of positive mass under $\pi$ with no return: on $\mathcal N(0, 1)$ with the proposal uniform on $(-2, 2)$ mixed in equal parts with a random walk of unit variance, 2,000 replicates on each of three seeds estimate $P(|x| \ge 2) = 0.0455$ as 0.0448, 0.0473 and 0.0428, with standard errors of 0.0015 to 0.0017, and $E[x^2] = 1$ as 0.998, 1.014 and 0.982, with standard errors of 0.009 to 0.011, with no warning (`notes/experiments/i119_mixture_uncovered.out`). What a chain at such a state should do is open (issue #119).
- **Coupling:** `Shared`: both chains share the proposal $x'$ and $u$, so they meet when both accept. This is already a maximal kernel coupling (O'Leary, Wang & Jacob 2021). The kernel caches $\log q$ with the point at which it was computed and uses the value only where that point equals the position bit for bit (the fields `independence.<key>.point` and `independence.<key>.log_q` of `extra`, not Markov state, whose key names the proposal object, so that a state stepped by another `Independence` never reads this one's cache), so a step and a coupled step each evaluate `log_density` once, on the $n$ proposals and the rows whose cached value is missing or stale (DECISIONS #257). The attribute `proposal` returns the distribution given, and is read-only.
- **Default proposal:** a multivariate Student-$t$ with 5 degrees of freedom, located at the RWMH pilot's mean, with the pilot's covariance as its scale matrix, so its covariance is $5/3$ of the pilot's (D-25). The tuning report gives the largest importance-weight ratio $\pi/q$ seen in the pilot, relative to the median.
- **Documented caveats:** meeting times are geometric only for bounded importance weights. A poor proposal gives heavy-tailed meeting times. With unbounded weights a chain at a point of weight $w$, for $\pi$ and $q$ normalized, stays for $w$ steps or more on average, the replicates that carry the bias correction for the region where $\pi/q$ is large are too rare to occur in a run, and the variance of the estimates can be infinite, so a run usually gives that region too little mass, with error bars that are too small and often without a warning; the documentation says so with an example: on Exp(1) with a $\mathcal N(1, 1)$ proposal floored at 0, 200 runs of 1,000 replicates from $U(0, 2)$ have a median estimate of the mean of 0.970, 72.5% of them more than two standard errors below 1 and none that far above, and 142 raise no warning, 135 of which are that low, against a median of 0.999 and 1.5% that low for a Student-$t$ proposal with 3 degrees of freedom, whose weights are bounded (`notes/experiments/i119_unbounded_weights.out`). A tuned proposal covers only the modes that the pilot chains reached: on a target with well-separated modes, pairs then meet within a few tens of steps in one mode, and the estimates can be confidently wrong without any warning. No check that telescopic runs names this failure; the documentation says so, with runs from several seeds and an explicit proposal as what helps, and says that seeds can agree on a wrong estimate: with a second mode of standard deviation 0.3, the tuning chains of all 20 seeds settled in the other mode (`notes/experiments/i102_q2_rules_main.out`, `i102_q2_analysis_main.out`; DECISIONS #117). The proposal must be positive wherever the target is: the kernel never moves a chain to where $q = 0$, so, used alone, a proposal that misses part of the target's support never reaches that part, the estimates are biased from any start, and no rule of the kernel can correct it. The documentation says so with an example: on $\mathcal N(0, 1)$ with a proposal uniform on $(-2, 2)$, 500 replicates from $U(-1, 1)$ estimate $E[x^2] = 1$ as 0.778 with a standard error of 0.0093, the value 0.774 of $\mathcal N(0, 1)$ restricted to $(-2, 2)$, with no warning; started at 3, where $\pi > 0 = q$, the run reports $E[x] = 3 \pm 0$ (`notes/experiments/i119_uncovered_target.out`; DECISIONS #127).

### 5.7 Gibbs (R-KER-GIBBS)

`Gibbs(conditional, blocks, *, coupling="maximal", eta=1.0, threshold=None)`.
- **Blocks:** a sequence of integer index arrays that partition the coordinates.
- **Conditionals:** `conditional(x, b)` receives one state `x` of shape `(d,)` and a block number `b`, and returns the full conditional of block `b` given the rest of `x`. It is a frozen SciPy-like distribution with `rvs(random_state=...)` and a normalised `logpdf` (or `logpmf` for discrete ones); one value per coordinate, as from array parameters, is summed. A draw that is not finite, or not of the block's size, raises `ValueError`. The conditional may return one object whose parameters each call sets, share a parameter array between objects, and return each draw in one array: a sweep copies each draw, uses the first chain's conditional before it makes the second's, and makes both again before each later use where the second call changed the first (one object, or another log-density at $X$). Sweeps loop over rows.
- **Sweep:** blocks are updated in the given order.
- **Couplings, per block:**
  - `"maximal"`: rejection maximal coupling (§5.2), with the $\eta$ option;
  - `"crn"`: common random numbers, which contract but do not meet on their own (an `eta` other than 1 raises: DECISIONS #16): chosen pair by pair from the pair's two conditionals (DECISIONS #173), a common uniform through each `ppf` for a block of one coordinate whose conditionals both have one; otherwise each chain draws from its own conditional with `rvs`, from generators in the same state: a child that the row's generator spawns, `draws.child(i)` (§6.1), set back to its first state before the second chain draws, so that each conditional keeps its law whatever its type (DECISIONS #148, #164). How close the two draws are depends on how `rvs` uses the generator: they are close when it reads a fixed count of numbers and maps them smoothly in the conditional's parameters, as `mean + cholesky(cov) @ z` and NumPy's `Generator.multivariate_normal` with `method="cholesky"` do, and the docstring and the kernels guide say so; SciPy's `multivariate_normal` calls NumPy's sampler with its default method, a singular value decomposition, whose signs and order can change between nearby covariances (measured in `notes/experiments/i127_gibbs_same_state.py`; DECISIONS #164);
  - `"two-scale"`: CRN while $\lVert x - y\rVert >$ `threshold`, maximal otherwise (Biswas et al. 2022). The switch depends only on the pair at the start of each sweep, and both branches couple the same conditional, so it is valid (AJ24 §4.2). `threshold` is required.
- **Identical conditionals:** when the coordinates outside block `b` are equal in the two chains, their conditionals are identical, and both chains receive the same draw. This identity coupling is a valid state-dependent choice; it also keeps equal states equal when $\eta < 1$, which the rejection coupling alone would split with probability $1 - \eta$ (design review D-R2).
- **Meeting:** the engine's exact comparison after each sweep (R-EST-2). Blocks updated by CRN can become equal without a coupling event.
- **Log-density:** a Gibbs kernel needs none (`needs_log_prob` is false), nor does a mixture of Gibbs kernels. With `log_prob=None`, states carry log-density 0, the `InputWarning` check of §4.2 is skipped, and there is nothing to tune.

### 5.8 Mixtures (R-KER-MIX)

`Mixture(kernels, weights)`. A common uniform chooses the same component for both chains, and that component's coupling is applied.

The choice of component must not depend on the states (AJ24 §4.2). Switching between couplings of the same kernel may depend on them (§5.7). A component of weight 0 is never applied, even where rounding leaves the cumulative weights below 1 (DECISIONS #119).

---

### 5.9 Pullback through a warp (R-KER-WARP)

`telescopic.warps.Pullback(kernel, warp)` runs a kernel that evaluates the log-density on the pulled-back target of a diffeomorphism $x = T(u)$, a `Warp` with `u_to_x`, `x_to_u`, `log_det_jacobian` and `grad_x_to_grad_u`:
$\log\tilde\pi(u) = \log\pi(T(u)) + \log\lvert\det J_T(u)\rvert$, with score $J_T(u)^\top\nabla_x\log\pi(x) + \nabla_u\log\lvert\det J_T(u)\rvert$ (Papaspiliopoulos, Roberts & Sköld 2007; Parno & Marzouk 2018; Hoffman et al. 2019).
- **Exactness:** a $\tilde\pi$-invariant kernel in $u$ maps to a $\pi$-invariant kernel in $x$ for any diffeomorphism, and a coupling in $u$ to a coupling in $x$ with the same marginals; a warp that fits the target badly changes meeting times, never what is sampled.
- **States** stay in $x$. Each step maps them to $u$, runs the wrapped kernel there, and maps the chains that moved back with the target values evaluated at their new points, kept from the step's own evaluations, so a step evaluates the target as often as the wrapped kernel on $\tilde\pi$ would. A rejected chain keeps its $x$ bit for bit. A chain that moves onto the $u$ of a chain that stayed takes that chain's $x$, so chains that meet in $u$ meet in $x$ although $T(T^{-1}(x))$ can differ from $x$ by rounding; two chains that both stayed keep their own $x$. The step reaches a warp through private fused paths, `_forward(u)` giving $x$, the log-Jacobian and a pull-back of $\nabla_x$, and `_inverse(x, grad_x)` giving $u$, the log-Jacobian and the pulled-back score; on `Warp` they call the public methods, and `GaussianBlockWarp` shares its interpolated fields between the three outputs.
- **Tuning:** `tune` tunes the wrapped kernel on $\tilde\pi$, from the initial distribution and pilot mapped to $u$; its report is in $u$, except a fitted initial distribution in it (R-TUNE-5), which becomes the distribution of $T(u)$, and a reference marginal, a marginal of $u$, which becomes `None`.
- **Warps:** `ExponentialScaleWarp(driver, gamma, shifts=None)`, $x_j = s_j + e^{\gamma_j (u_c - s_c)} (u_j - s_j)$ for $j \ne c$ and $x_c = u_c$, the non-centered form of a funnel; `PolynomialShearWarp(coeffs, shifts=None, ndim=None)`, $x_j = s_j + u_j + \sum_{i} (a_{ji} u_i^2 + b_{ji} u_i)$ over the parents $i$ of $j$ in an acyclic graph, of unit Jacobian; `GaussianBlockWarp(driver, nodes, modes, factors, log_marginal, block=None)`, for a target whose coordinates other than one driver $D$ are jointly Gaussian given it, with block $R$ of $r = d - 1$ coordinates (#268, design of #261): $x_D = G(u_D)$ and $x_R = m(x_D) + L(x_D)^{-\top} u_R$, where $m(v)$ is the conditional mode, $L(v)$ the lower Cholesky factor of the conditional precision $-H_{RR}(v)$ and $G$ the monotone rational-quadratic spline (Gregory & Delbourgo 1982; Durkan et al. 2019, eqs. 4 to 6, inverse eq. 29) that sends $\mathcal N(0, 1)$ to the marginal of $x_D$, $p_D \propto e^{\ell}$, through knots $(u_k, v_k)$ with $u_k = \Phi^{-1}(F_D(v_k))$ and slopes $\varphi(u_k)/p_D(v_k)$. The log marginal $\ell(v) = \log\pi(m(v), v) - \sum_i \log L_{ii}(v)$ is given at the nodes; $F_D$ integrates a cubic spline of it by 8-point Gauss-Legendre per cell, in log space. Past the end knots $\ell$ continues as $\ell_0 + b t - c t^2/2$, fitted to the end slope and the second divided difference, Gaussian when $c > 0$ and $b/\sqrt c \le 100$ and exponential otherwise, with $G$ in closed form. $m$, $\log L_{ii}$ and the off-diagonal of $L$ are cubic splines in $v$ through the nodes, continued linearly past the ends. `block`, every coordinate other than the driver once, gives the order of the rows of `modes` and `factors`, increasing by default; an entry of $L$ below the diagonal that is zero at every node is neither stored nor used, and the substitutions with such a sparse $L$ run in levels of unknowns whose inputs are known, unless more than two thirds of the entries are stored, when $L$ is stored whole and substituted row by row (#273). $\log\lvert\det J\rvert = \log G'(u_D) - \sum_i \log L_{ii}(x_D)$, and the score is exact for the map as computed: $\nabla_{u_R} = L^{-1} g_R$ and $\partial_{u_D} = G'(g_D + g_R \cdot m' - w^\top L' L^{-1} g_R - \sum_i (\log L_{ii})') + (\log G')'$, $w = x_R - m$. The constructor raises `TypeError` for a `block` that is not integers and `ValueError` for a `block` that is not every other coordinate once, for fewer than 3 nodes, nodes not strictly increasing, a non-finite input, a factor with a nonzero upper triangle or a non-positive diagonal, a log marginal that does not increase at the first node and decrease at the last, and knots $u_k$ that are not strictly increasing (too little mass in a cell); the warp pickles as its constructor's arguments.
- **Bounds (R-KER-BOX):** `BoxWarp(lower=None, upper=None)`, per coordinate, is the identity without bounds, $x = \ell + \operatorname{softplus}(u)$ or $x = b - \operatorname{softplus}(u)$ with one bound, and $x = \ell + (b - \ell)\,\sigma(u)$ with two, computed from the nearer bound so that $x$ keeps that bound's precision (DECISIONS #299, #308). A point whose $x$ rounds onto a bound has a log-Jacobian of $-\infty$, so a kernel rejects it; mass within a rounding error of a bound other than 0 is therefore lost, a limit the documentation states. `x_to_u` raises `ValueError` for a point outside the open box. `sample` and `CoupledSampler` take `lower` and `upper`, a float or a vector of length $d$ with $\mp\infty$ for none: given either, the kernel becomes `Pullback(kernel, BoxWarp(lower, upper))`, unless it already is that Pullback, as a result's kernel is. A kernel that holds any other Pullback, a `Pullback` of a kernel any of whose components is a Gibbs kernel, and a draw of the initial distribution outside the bounds when the sampler is built (every point of an `Empirical` one) raise `ValueError` (DECISIONS #309).
- **Detectors** (new heuristics): `detect_exponential_warp(target, points)`, `detect_polynomial_shear(target, mode, hessian, cov)` and `detect_gaussian_block_warp(target, points, rng=None)` choose a warp from gradient probes. They must be called before the run, with points, modes, matrices and generators whose random numbers are independent of the run's; the unbiasedness then holds whatever they return. The constants of the first two are those of DECISIONS #293. `detect_gaussian_block_warp` (#268, design of #261) (1) takes the scales from the points' standard deviations and the probe center from their mean; (2) finds the coordinates whose gradient is linear in themselves, from second differences of $n(2d+1)$ gradients at the points, at relative tolerance $10^{-6}$; (3) and (4), returns `None` when $-H_{RR} w$, for one Gaussian vector $w$, changes with no coordinate by more than $10^{-6}$ of its largest entry ($2(d+1)$ gradients, so that a target without a block pays no $(d+1)^2$ test), and otherwise, in calls of at most $2^{22}$ numbers per test, finds the block of those coordinates whose $-H_{RR}$ changes with exactly one coordinate outside it, the driver, removing the coordinate whose curvature changes the block most when every coordinate is in it, once, since a removed coordinate stays outside and the block has one; (5) builds nodes on a grid of the driver: at each node the conditional mode and $L = L_p \operatorname{chol}(A)$ from whitened differences $A = -L_p^{-1}[g_R(x + L_p^{-\top} e_k) - g_R(x)]_k$ at the previous node's $L_p$, accepted when $\lVert A - A^\top\rVert_2 / \lambda_{\min}(\operatorname{sym} A) \le 10^{-6}$ and when $\text{ulp}(m_i)\,\lVert L_{i\cdot}\rVert \le 10^{-2}$ for every coordinate, the whitened tolerance of the refinement, since the asymmetry is 0 on a separable block however its values round (#274, #284); when the precisions $L L^\top$ at the nodes over the points' range have entries with $\lvert Q_{ij}\rvert \le 10^{-6}\sqrt{Q_{ii} Q_{jj}}$ at all of them and the factors of the rest would not be dense, orders the block by minimum degree (lowest index on ties), computes those nodes again in that order, and keeps only the entries of the factors' pattern at every node, refusing a node whose dropped entries exceed $10^{-2}$ whitened, $\lvert L^{-1} L_{\text{dropped}}\rvert$; it keeps the increasing order and dense factors if the reordered nodes are not all accurate, and grows the grid again dense if a later node, accurate otherwise, is refused for its dropped entries (#273); computes a node again from its own mode, at most 4 times, while that mode is $\lvert w\rvert$ standard deviations from the start of its probes with $\lvert w\rvert^2\max(\epsilon\lvert w\rvert, \rho) > 10^{-3}$, $\rho$ the largest $\text{ulp}(m_i)\,\lVert L_{i\cdot}\rVert$, and refuses it as unresolved if this stays so, since $\ell$ is the difference of terms of size $\lvert w\rvert^2/2$ whose factor $L$ is known to $\epsilon\lvert w\rvert$ from the gradients and to $\rho$ from the rounding of the probes' steps: it was off by up to $10^{18}$ nats on the correlated funnel with $\sigma = 20$ and hid the 1% of its mass past the grid; over the points' range, leaves out the nodes that fail the rounding rule with those beyond them, and the outer nodes past the first one on each side 30 nats below the highest $\ell$ where $\ell$ falls through them at least 0.99 times as fast in each cell as in the one inside it, so that a wide start does not put the grid thousands of nats down and the flank of a second mode is kept (#284); extends each side until $\ell$ falls 30 nats below its maximum or a node fails that rule, in steps of $\min(\max(2/\lvert\ell'\rvert, s_D/2), 2\times\text{last})$, a node that fails the rule retried at half the step, which then caps the side's steps, giving up after 60 nodes in one extension of a side, and once more by 30 nats when the end slope points outward; then refines the cells whose $\ell$ reaches within 20 nats of the maximum, and an end cell across which $\ell$ falls by more than 30 nats from within 30 of it, as a wide start leaves (#284), by midpoints until $m$, $L$ in the whitened form $\lVert L^{-1} L_{\text{mid}} - I\rVert$ and $\ell$ agree with the interpolants to $10^{-2}$, down to $s_D/2^8$; (6) rejects the warp when the fitted marginal leaves more than $10^{-6}$ of the driver's mass on either side beyond the refined cells, $\Phi(u_i)$ or $\Phi(-u_j)$ at their end knots, since past them the fields are not checked, and in floating point their interpolation or extrapolation can wall off that mass (a hierarchical scale with prior $\propto \tau^{-0.9}$ put 4% to 8% of its mass there at three seeds, which a run through the warp never reached, #270), or when the target's marginal of $u_D$ exceeds the fit's by more than 1 nat at one of 7 values of $u_D$ from 3 units past each end knot, or past the nodes over the points' range where the grid ends inside them, to the refined zone, at least 2 units inside it: the log mean, over 64 draws of $u_R$ at that value, of $\tilde\pi(u)/\varphi(u)$, less the median of its log at 64 draws of $u$. The mean and not the largest of the 64 is compared, since the fields extrapolated past the grid raise the ratio at a few draws and lower it at the rest without moving mass between values of $u_D$, which refused good warps of non-centered models from wide starts (#284). A second mode that raises the ratio at none of the 7 values is not seen. Where float64 rounds $x_R$ to a few values, past the end of a separable block's grid, the ratio is noise and can also read as a spike, which costs a warp and no validity. It returns the warp or `None`; the private `_detect_gaussian_block` returns the reason too, which the automatic mode notes. A refusal for the mass beyond the refined cells emits a `ConvergenceWarning` with the reason (#280), since on every target refused so in #274's experiment 2, whose blocks are correlated given the driver, the automatic mode's fallback gave 95% intervals for the driver that covered in at most 10% of runs, and 13% to 52% of runs raised no warning at all; it warns rather than raises, since the threshold is a heuristic's and a user may know the mass is negligible. A side that the rounding rule ends while $\ell$ still rises outward warns too (#284). Where the rounding rule ended that side, or a coordinate's conditional standard deviation at the end node, $1/\lVert L_{i\cdot}\rVert$, is at most $e^{1.3}/10^{-6}$ float64 spacings of its mode, the reason adds the end, that spread in spacings, that the detector cannot check the block a step past there, and that a non-centered form keeps the block's spread from shrinking with the driver: experiment 4 found such ends within $e^{\pm 1.3}$ of $\text{ulp}(\lvert x_R\rvert)/10^{-6}$ on `normal_means` and the correlated funnel with $\sigma = 10$; a side that ended for another cause, such as a support boundary, ends far above that bound and gets no such clause.

## 6. Execution

### 6.1 Replicates and random streams (R-EXEC-1)

- **Root seed:** `rng` (SPEC 7) is normalised to a root `SeedSequence`. `None` draws fresh entropy, an integer seeds it, and a `SeedSequence` is used as given. A `Generator` gives the `SeedSequence` of four integers drawn from it: the run is then a function of the generator's state, and passing the same generator twice gives two different runs (D-26). The root entropy and spawn key are recorded.
- **Per-replicate streams:** replicate `i` in namespace `ns` has the generator `G = Generator(PCG64DXSM(SeedSequence(root.entropy, spawn_key=root.spawn_key + (T, ns, i))))`, where the branch `T = 0x74656C` ("tel" in ASCII) keeps these keys away from the small integers that `SeedSequence.spawn` gives a caller's own children of `root`.
  - `G` draws $X_0$, then $Y_0$, and serves `draws.generator(i)`.
  - The replicate's normals and uniforms come from `G.spawn(2)`: the generators with spawn keys `+ (0,)` and `+ (1,)` under `G`'s seed sequence. Each is read in order (D-8).
  - Further children of `G`, with spawn keys `+ (2,)`, `+ (3,)` and on, one per call of `draws.child(i)` in the order of the calls, serve the common random numbers of a Gibbs block drawn with `rvs`, one per row and block (§5.7). Spawning a child does not move `G`'s own stream.
- **Buffering:** each lane pre-draws its replicate's normals and uniforms into buffers, so a lockstep batch gathers them with array indexing. A request that needs more numbers than a buffer holds tops it up and keeps the unread ones, so the buffer width changes no number.
- **Namespaces:** 0 for main replicates, 1 for tuning pilots (and the starts of `telescopic.tuning.find_modes`, which draws them in order from replicate 0's generator, as the first pilot chain draws its starts; §5.6) and those of `telescopic.tuning.scan_step_size`, whose starts of X and Y come from replicates 0 and 1 and whose pair $i$ steps from replicate $2 + i$, so that its streams overlap those of the pilot chains and of dual averaging under one seed (§5.4), 2 for meeting-time pilots, 3 for the gradient check (§4.4), 4 for the points of the target check (§6.7). The engine runs its replicates in namespace 0 of the seed it is given, and records that seed. The sampler gives it the root for main runs and, for meeting-time pilots, the root's namespace-2 seed `SeedSequence(root.entropy, spawn_key=root.spawn_key + (T, 2))`, so a pilot's replicate `i` has the key `root.spawn_key + (T, 2, T, 0, i)`, and a run's recorded seed identifies its streams (DECISIONS #32). Each call of `tune`, `meeting_times` or `run` continues the indices of its namespace. `resume` adopts a result's root seed, requested indices and pilot, so the resumed sampler continues them as the result's sampler would (DECISIONS #219).
- **R-EXEC-2:** a replicate's output is a function of `(root, ns, i)` and its configuration only. It is bitwise identical across batch sizes, worker counts and executors when the log-density is evaluated point by point (R-KER-6), on one machine with the same NumPy and SciPy versions: generator algorithms, SciPy samplers and BLAS builds can change between versions and machines, and one BLAS build can choose its routines by the type of CPU, whose rounding tuning can amplify into another step size for either kind of log-density (#287). For a vectorized log-density, the kernels' BLAS products (R-KER-6), and the function itself, can round a replicate's arithmetic differently in another batch layout, with another number of BLAS threads or on another type of CPU, and a difference of rounding can move an acceptance or the step at which the chains meet, and with it the replicate's whole output. Across lane counts, pool layouts, merged runs, resumed runs, a sampler's later calls, numbers of BLAS threads and types of CPU the guarantee is therefore statistical: the estimates agree within their error bars. A run repeated with the same seed and settings, the same `pool` and `n_workers`, the same type of CPU, the same BLAS build and the same number of BLAS threads is bitwise identical; a run on a pool can differ from one in this process through its chunks, which are other batches unless the pool makes a single chunk, and through the one BLAS thread of its workers, which this process uses only when limited to one. A user's function that calls multithreaded BLAS or LAPACK can also differ between this process and workers, which run one BLAS thread; there too the guarantee is statistical. The documentation says so.

### 6.2 Engine (R-EXEC-3)

The engine runs replicates in **lanes**: a lockstep batch of `B` slots, each holding one replicate. `B` is 256 by default, or the number of replicates if fewer (DECISIONS #52).

- **Phases:** each slot is in one of three phases: lagging ($X$ alone, $t < L$), coupled, or after-meeting ($X$ alone until $t \ge m$).
- **Each step:**
  1. one batched kernel step for the slots in the lagging or after-meeting phase;
  2. one batched coupled step for the coupled slots;
  3. bookkeeping of the meeting time (the exact comparison of R-EST-2), cost and estimator terms.
- **Refill:** a finished slot takes the next replicate index, until the requested indices run out.
- **Storage:** the engine stores the atoms and weights of §3.2 as it goes, starting at $t = k$. It also stores the distance $\lVert X_t - Y_{t-L}\rVert$ for $L \le t < \tau$. With `store`, atoms, weights, times and distances are stored for the replicates of index below `keep`, all of them when `keep` is `None`. With `keep` set, every replicate's moments about its own first atom are stored: full up to $d = 100$, diagonal above (R-EST-9; DECISIONS #236 to #239). `store=False`, the meeting-time pilot's mode, records only meeting times, and `keep` with it raises `ValueError`. With `store` and a kernel whose `needs_grad` is true, every replicate also stores its Stein terms $z_r$ of R-OUT-CV in `Replicates.stein`, shape $(R, 2d)$, `nan` for a censored pair: the engine adds $w\,f(x)$ elementwise at each atom $x$ of weight $w$ that it records, kept or not, with $f$ the Stein terms on the kernel's scale at the gradient the state carries (#258). A kernel without gradients stores none, shape $(R, 0)$.

### 6.3 Pairs that do not meet (R-EXEC-4)

- **No cap by default:** in the main run, `max_iter=None` runs every pair until it meets, as the theory requires.
- **The cap:** `max_iter` caps $t$ and must exceed $\max(L, m)$; where the times of R-EST-6 are stored it must be at most $2^{31} - 1$, and without a cap a stored pair that reaches that time raises `OverflowError` naming its replicate, which stops the run as an error does (§6.5; DECISIONS #234). A pair still unmet when $t$ reaches it is **censored**:
  - it is listed in the result, with meeting time `inf`;
  - it is excluded from the estimates, from $R$ and from the signed measure;
  - it is reported by a `ConvergenceWarning` stating that the estimates are biased.
- Censored pairs are never dropped silently, and never averaged as if they had met.
- **Slow-pair warning:** when a pair passes $t = \max(10^4, 10\max(L, m))$, the sampler emits one `ConvergenceWarning` naming the replicate: in this process from the engine's progress reports, as it happens; on a pool, whose workers' reports do not reach the parent, from the meeting times when the run ends. With the recipe of R-TUNE-2 and $m \ge 1000$ this is 100 times the pilot's $\hat q_\beta$; it needs no pilot, and in the meeting-time pilot ($L = 1$, $m = 0$) it is $10^4$.
- **Meeting-time pilot:** it is capped at the `max_iter` of `CoupledSampler.meeting_times`, $10^5$ by default and never `None`, which raises `TypeError` (DECISIONS #108), the cap that `run` and `sample` use (DECISIONS #38). Capped pairs are censored and sort above every finite meeting time; if $\hat q_\beta$ falls on a censored pair, the pilot raises `ValueError` with advice (a wider $\pi_0$, a better kernel, or explicit `k`, `lag` and `m`; when pilot pairs started at zero density, a $\pi_0$ inside the support instead of a wider one, or `lower` and `upper` when the start is the automatic mode's fitted one (§4.2); otherwise, with a kernel that evaluates a gradient and had a parameter tuned, a note that the automatic step of MALA or HMC can fail to couple, DECISIONS #198). So `sample()` cannot run forever on a target where the coupling never meets (D-23).

### 6.4 Parallel execution (R-EXEC-5)

- **`pool` values:**
  - `None` runs in-process;
  - an integer creates that many worker processes;
  - an object with `submit` (a `concurrent.futures.Executor`), or with `map` (emcee/dynesty/schwimmbad style), is used as given.
- **`n_workers`:** `None`, or the number of workers of an executor or a pool, as dynesty's `queue_size`: a positive integer, which replaces the size the pool reports (DECISIONS #149, #166, #167). It is checked when the sampler is made: a value that is not an integer raises `TypeError`, one below 1 `ValueError`, each naming `n_workers`; with `pool` `None` or an integer, which already is the number of workers, it raises `ValueError` naming both (DECISIONS #168). It sets only the number of chunks and of waves, so no replicate depends on it where none depends on the pool: with a log-density evaluated point by point (§6.1; DECISIONS #169). A value above the pool's real number of workers makes smaller chunks, which run fewer replicates in lockstep (§6.2); the documentation asks for the real number.
- **Tasks:** chunks of consecutive replicate indices, one per worker at least, more where a chunk would exceed a full set of lanes, 256, and four per worker at most, unless a chunk would then exceed four sets of lanes, 1,024 replicates: for $R$ replicates on $W$ workers, $\max(\lceil R/1024 \rceil, \min(R, 4W, \max(W, \lceil R/256 \rceil)))$ chunks, whose sizes differ by at most one (DECISIONS #52, #179). The cap binds only above $4096\,W$ replicates; it bounds a chunk's memory in its worker, its pickled result and the steps of a pool's progress, not the parent's memory (§6.6). The workers are counted by `n_workers` when given, else by the pool's size: an executor's `_max_workers`, a multiprocessing pool's `_processes`, a schwimmbad pool's `size`, or else the CPUs the process may use. The meeting-time pilot and the runs are chunked alike; tuning runs in the parent and uses no pool. Each worker runs the engine on its chunk. Chunks are submitted at once, in index order; a pool with only `map` runs them in waves of one per worker. The job (target, kernel, initial distribution, root and settings) travels with each task (DECISIONS #23).
- **Results:** reduced in index order. The wall time of a pool run is the parent's.
- **Worker hygiene:**
  - a task in the main thread of another process pins BLAS to one thread and ignores Ctrl-C, in user pools too. Tasks in the parent process, as on a thread pool, or in other threads leave those settings alone: they belong to the process, and concurrent tasks would restore each other's;
  - pools that telescopic creates start their workers with the spawn method, which behaves alike on every platform; forking a process whose BLAS runs threads can deadlock. Their workers ignore Ctrl-C between tasks too, and on POSIX from their start, since they are made while the parent ignores it. On Windows, `ProcessPoolExecutor` takes at most 61 workers, and a larger `pool` raises at once;
  - the workers of an integer pool live for one call of `run` or `meeting_times`: they start before tuning, so that their start overlaps it, and serve the pilot and the run.
- **Picklability:** telescopic ships the target, the initial distribution and the kernel (which can hold user functions, such as Gibbs conditionals) to the workers of every pool with `cloudpickle` when it is installed (the `parallel` extra), so functions defined in a notebook work under the spawn and forkserver start methods (D-27). Otherwise they must be picklable, and the error says how to fix it. The documentation covers the `if __name__ == "__main__"` guard.
- **Counters:** each task returns its own numbers of log-density and gradient evaluations, since the `Target` counters of a worker process are not the parent's.

### 6.5 Interruption (R-EXEC-6)

- **First Ctrl-C:** no new replicate starts, the ones in progress finish, and the result is flagged `interrupted`. It contains every started replicate. The workers that telescopic creates hear of it through an event: they start no new replicate, and a chunk that starts afterwards runs nothing, except the first, so that a run returns a replicate. On a user's executor the running chunks finish and the chunks not started are cancelled, except those the executor has already queued for its workers, where cancelling fails: a `ProcessPoolExecutor` keeps a call queue of `max_workers + 1` chunks beyond its running ones, which it refills when a chunk ends, so up to `max_workers + 1` chunks start after the stop and run all their replicates, and they are included in the result; the run then returns up to two chunk durations later than if they had been cancelled (DECISIONS #95); a `.map` pool returns its completed waves only. How the rest of a user's pool reacts to Ctrl-C is up to the pool: a process pool whose workers do not ignore SIGINT breaks, and the run returns the chunks that had finished, or raises if none had (DECISIONS #45).
- **Requested indices:** a result records the indices it was asked for, and `interrupted` is true while one of them has not run. In this process the started replicates form a prefix of the indices; on a pool they need not. The sampler's next run starts with the missing indices, and `merge` joins the requests, so a run that completes an interrupted one clears the flag (DECISIONS #20).
- **Its estimates are consistent, not exactly unbiased:** the number of replicates depends on their costs, which correlate with $h$ through $\tau$, so the mean is a ratio estimator (Glynn & Heidelberger 1991). The bias is visible with few lanes (one lane: $z = -12.9$ in design review D-R3) and was not detectable with 16 or more. `summary()` says so. Running the remaining replicates of the requested $R$ restores exact unbiasedness, because $R$ is then fixed in advance (D-22).
- **Second Ctrl-C:** raises `KeyboardInterrupt` at once, without a result, and stops the workers that telescopic started.
- **Scope:** from the start of the replicates until `run` returns, so that a first Ctrl-C while the workers stop or the result is built is only noted. Tuning and the meeting-time pilot have no result to return early: Ctrl-C there is the caller's, by default `KeyboardInterrupt`. A process that ignores Ctrl-C, and one whose handler Python did not set (an embedding host's, which Python could not restore), keeps its handler.
- **Errors (issue #79, DECISIONS #230, #231):** an exception (not a `BaseException` such as `KeyboardInterrupt`) that stops the replicates is re-raised, as the same object with its type and traceback, once the finished replicates are recorded.
  - Inside the package a run returns an outcome, the record of its finished replicates and the error, and never raises it. That record holds the finished replicates only: the replicates in progress at the error are listed in `abandoned`, and none of their atoms, distances, zero-density starts or paths is kept; `requested` holds the call's indices.
  - `engine.run` sets the error's attribute `telescopic_replicates` to that record, or `None` when no record could be made (as after a `MemoryError` while making it, which a note says), and adds one note.
  - On a pool, a chunk returns its outcome and never raises its error. In a worker process the error is replaced by `RuntimeError("<type>: <message>")` when it does not survive a pickling round trip, and gains a note with the worker's traceback. A chunk's error, a pool that breaks without a stop, and an exception raised in the parent while it waits (by the monitor, the progress bar or a warning made an error) each stop the run as a first Ctrl-C does, except that the first chunk is cancelled too: no chunk starts, the running chunks finish, and every returned outcome is kept. The error raised is the parent's, or else that of the lowest-indexed failed chunk; the others are counted in the note. A user's `ProcessPoolExecutor` runs the chunks already in its call queue whole, and a pool with only `map` loses the other results of a wave whose `map` raised.
  - The sampler keeps the finished replicates of a main run, which fixes its settings even on a first run, before anything else can raise, sets the error's attribute `telescopic_result` to the `Result` of all its replicates, adds one note and raises; its next run starts with the missing indices, as after an interrupt. With no finished replicate it keeps nothing and sets `telescopic_result` to `None`. An error in the meeting-time pilot or in tuning keeps nothing and is raised unchanged. The warnings checked after a run (zero-density starts, slow pairs, gradients taken as 0), when made errors, take the same path, with every replicate kept. `CoupledSampler.resume(error.telescopic_result)` continues a run of `sample`. An exception object raised in several runs carries the attribute and the note of the last.
  - **Selection:** the replicates still running when an error comes are those with long meeting times, so leaving them out biases the estimates more than an interruption does. `Result.abandoned` lists the abandoned replicates that have not run since; while it is not empty, the summary says so in place of its interrupted line, and the note warns against skipping them.
  - **Claim E1:** for a log-density evaluated point by point that returns the same value at a point on every call, a sampler whose `run(n)` raised and that then runs `run(len(missing))` holds `index`, `meeting_time`, `atoms`, `weights`, `owner`, `time`, `center`, `moments`, `distance_*`, `zero_density` and `requested` bitwise equal to those of a sampler whose single `run(n)` did not raise; the counters, the seconds and `abandoned` differ. Each replicate is a function of its index (R-EXEC-2), the next run starts with the missing indices, and no record holds rows of an unfinished replicate. For a vectorized log-density the agreement is statistical.
  - The engine cannot name the replicate that raised: kernels evaluate rows in their own groupings, and a vectorized log-density raises from one call on every row.

### 6.6 Memory (R-EXEC-7)

- **Atoms:** storage needs $R\,(|S| + 2\,\overline{\max(0, \tau - k - L)})\,(8d + 20)$ bytes for positions, weights, replicate indices and the int32 times of R-EST-6, plus 24 bytes per stored distance, $\tau - L$ of them per replicate; `engine.stored_bytes` computes it, next to the engine's columns, exactly for `thin` $= 1$ and $m - k + 1 \ge L$, and as an upper bound otherwise, where some terms of the correction have no atoms. The engine stores each iteration's rows as small arrays and merges every 256 of them into one block, so at $d = 10$ a row held 94 to 103 bytes against 92 of payload at 1 to 256 lanes before the times were stored (M3 review).
- **Join:** at the end of a run, sorting the atoms by replicate holds about three times their size for a moment (3.1 times at $d = 10$).
- **Estimate first:** the sampler estimates the stored size before each run, with the pilot's $\tau - 1$ standing in for the run's $\tau - L$, and warns when three times it, the peak of the run and its first estimates, exceeds 1 GB, stating both figures, with twice the peak as its upper end for $d \le 2$, and suggesting `thin`. Measured with `RandomWalk(I)` at $k = 200$, $m = 2000$, $R = 200$, the run peaks at 2.0 to 2.7 times the stored size and `cov()` with `summary()` at 2.0 to 2.5 times from $d = 2$ to 50, and at 3.3 times at $d = 1$, where the result's own bytes per atom weigh most. Three holds for a random walk's rejection rate at `thin` $= 1$ from $d = 2$ on, not beyond it: `Result.quantile` sorts the atoms that are not consecutive repeats, so with `thin` above 1 or a kernel that rarely rejects the estimates peak at up to about five times the stored size in one or two dimensions, and at about two at $d = 10$ (`notes/experiments/i73_memory_peak.out`, DECISIONS #131, #183). These peaks are of NumPy's allocations as `tracemalloc` traces them, not of resident memory: issue #73 measured the resident memory of the same run at $d = 50$ at 505 MB against 164 MB stored after `cov()`, 3.1 times, a measurement of the issue's own with no script in the repository.
- **Stein terms (#258):** with a kernel that evaluates gradients, each replicate stores $16d$ bytes, which `stored_bytes(..., grad=True)` counts; each engine also holds $\text{lanes} \times 16d$ bytes of sums, left out of the estimate as small. Storing the gradient at each atom instead would add $8d$ bytes per atom, about as much as the atoms themselves.
- **Moments (with `keep`):** each replicate stores $8(p + d)$ bytes of moments and center, $p = d(d+1)/2 + d$ up to $d = 100$ and $2d$ above (600 bytes at $d = 10$, 42,000 at $d = 100$, 24,000 at $d = 1000$), and each engine holds the sums of its lanes, $\text{lanes} \times 8(2d + d^2)$ bytes up to $d = 100$, where every product $(x - c_r)_i (x - c_r)_j$ is summed and the triangle kept at the end, and $\text{lanes} \times 24d$ above (20.9 MB at $d = 100$ and 256 lanes; the $(d, d)$ sums at $d = 1000$ would take 2.05 GB, which sets the switch), and a block temporary of at most 1 MiB, or one $(d, d)$ product per atom above $d = 24$ (DECISIONS #245). Accumulating them costs $O(d^2)$ per atom up to $d = 100$ and $O(d)$ above. Reduced storage saves memory only when a replicate's stored rows exceed $(p + d)/(d + 2.5)$: 6 rows at $d = 10$ and 3 at $d = 1000$, so it fails only for degenerate settings such as $m = k$. These figures are computed; the measured cost of the moments is in `notes/experiments/i79_storage/`.
- **Pools:** a worker holds the replicates of one chunk, at most 1,024 (§6.4), until it sends them back; the parent holds every chunk's replicates and then their merge, so its memory grows with $R$ as in a run in-process (DECISIONS #179).
- **Streaming:** a streaming mode with a fixed `h` and constant memory is on the roadmap.

### 6.7 Plans and checkpoints (R-EXEC-8)

Part B of issue #79 (Josh, 2026-11-13: plans, a run store, checkpoints at replicate granularity, merging many parts), as `design-delta.md` in `notes/experiments/i79_partB/` reconciles it with the code; Josh accepted this narrower surface on 2026-11-16 (DECISIONS #264 to #270).

- **Plan:** what fixes a run apart from its replicates: the root seed, the settings, the tuning report, the pilot meeting times, the names, the pilot rule's $k$, the descriptions of the kernel and the initial distribution, the version of telescopic, and optionally the planned indices. `CoupledSampler.plan(n_replicates=None, ...)` fixes the settings as a first `run` would, without running replicates, and returns them; with `checkpoint`, `n_replicates` plans the indices $0, \dots, n - 1$, which makes a loaded checkpoint `interrupted` until all have finished; without `checkpoint`, or for a checkpoint whose plan holds other planned indices, `n_replicates` raises `ValueError` naming the checkpoint, since a plan never changes. A plan is not a class: it is the file `plan.npz` of a checkpoint directory, a record of the current schema (§7.1) with no replicate whose `requested` holds the planned indices (DECISIONS #268).
- **Kernels are not saved by their parameters** (DECISIONS #267): a sampler that adopts a plan is built with the target, the initial distribution and the kernel in code, as for `resume`, and an untuned kernel is tuned again from the plan's seed, with the `InputWarning` of `resume` when its report differs bitwise from the plan's (DECISIONS #221). Tuning repeats bitwise only on the same type of CPU with the same BLAS and library versions: OpenBLAS's kernels for two CPU types tuned seed 7 differently, point by point and vectorized (review of 2026-11-16). Each part records the digest of the tuning it ran under (the bytes of the report's mean and covariance and the tuned kernel's description, which carries the step size and the mixture weights that the automatic mode's Laplace strategies do not report, #257), and `Result.load` of a directory warns when a part's digest differs from the plan's. A Gibbs kernel needs nothing more.
- **`checkpoint=directory`** on `CoupledSampler.run` and `plan`, and on `sample`, which passes it and `start` to its sampler's `run`, so that rerunning the same call with the same `rng` restarts a one-call run (DECISIONS #269, #272):
  - the directory is made if missing; a path that is a file raises `ValueError`, and one that is not a string or path-like `TypeError`;
  - a plan written by another version of telescopic warns (`InputWarning`);
  - a directory that holds no plan is first probed for hard links, which create the plan, before any tuning; a filesystem without them raises `ValueError` naming the checkpoint and the cause, with no fallback;
  - a sampler without settings adopts the directory's plan, as `resume` adopts a result (§8.1), with its checks and errors naming the plan. Settings given to the call are compared with the plan's first, then every check of the adoption runs (dimension, kernel class, `rng`, names, a sampler already tuned or piloted, and the target check below), so a refusal (`ValueError` naming the checkpoint) leaves the sampler and the checkpoint untouched; then the call's request record is written, before any tuning, and the plan is adopted. A sampler with settings whose seed, settings or target differ from the plan's raises `ValueError`;
  - **target check:** a log-density edited since the plan was written must not mix replicates of two targets. When a sampler's settings are fixed, it draws 8 points of its initial distribution (the automatic mode's fitted one) from replicate 0 of namespace 4 and evaluates the log-density there, with the function that its kernel calls. These evaluations belong to no replicate, so `Result.n_log_prob` leaves them out. The plan holds the points and the values as the arrays `check.points` and `check.log_prob`, and so does every saved result. An adoption evaluates the sampler's log-density at these points and raises `ValueError` where a value is `-inf` on one side only, or where its change differs from the change at the point of the smallest $\lvert\log\pi\rvert$ by more than $10^{-6}(1 + \lvert\log\pi\rvert + \lvert\log\pi_{\text{ref}}\rvert)$, or $10^{-3}$ of that where all the values of one side are float32 numbers. A constant is the same target, so it passes. Where all 8 points are equal, a change cannot be told from a constant, so it warns (`InputWarning`). A log-density that raises there leaves the call's request, as one that raises in tuning does. A file without the arrays, from an earlier version, is not compared, and neither are the conditionals of a Gibbs kernel. The metadata `covariances` is a digest of the covariances, factors and component means that the kernel's description leaves out; where it differs, the adoption warns as for a kernel tuned differently;
  - without a plan, a call with `start` raises `ValueError`: a range task never makes the plan. Otherwise the sampler's plan is made once its tuning and pilot have finished, created exclusively (a hard link of a synced temporary file), so that of two processes the first keeps it; the other re-reads it and raises if its seed or settings differ. It fixes the sampler's settings;
  - `run` then reads the parts of the directory that hold replicates of the call's indices, which must hold no others and be of the plan's seed and settings (`ValueError` naming the checkpoint otherwise), runs the other indices, and returns the result of all of them, as without a checkpoint;
  - the engine hands the records of finished replicates to a sink every 256 finished replicates in this process (`engine.FLUSH`), and a pool's parent each chunk's record as it returns (DECISIONS #266). Each record is written to a temporary file of a unique name (`tempfile.mkstemp`) in the directory, given the permissions of a new file under the process's umask on POSIX, synced, renamed, and the directory synced on POSIX, so a killed process leaves whole files only. An error of the sink stops the run as any error does (§6.5);
  - the files: `plan.npz`; `request-<first>-<last>-<n>.npz`, the indices a call requested; `part-<first>-<last>.npz`, finished replicates; `abandoned-<first>-<last>.npz`, the replicates an error abandoned when none finished. Only the plan holds the tuning report and the pilot; a part loads alone with `Result.load`;
  - with a log-density evaluated point by point, on the same type of CPU with the same BLAS and library versions, the replicates of a checkpointed run, of one completed after its process was killed, and of the ranges of a cluster job are bitwise those of one run without a checkpoint (R-EXEC-2); otherwise they agree within their error bars.
- **`Result.load(directory)`** merges the plan and every record into one `Result`, which is `interrupted` while an index planned or requested has not finished, and warns, keeping each count, when parts ran under another tuning than the plan's or under another version of telescopic (DECISIONS #270).
- **Range jobs:** `run(n, start=s)` runs the indices $s, \dots, s + n - 1$ (§8.1; DECISIONS #265).

---

## 7. Outputs

### 7.1 `Result` (R-OUT-1)

Fields:
- `k`, `m`, `lag`, `thin`, `n_replicates`, `ndim`, `names`;
- `kernel` (the frozen kernel; `save` stores its description, and `load` restores the description, not the object) and `initial` (the initial distribution; `save` stores its description, and `load` restores the description);
- `seed` (root entropy and spawn key);
- `meeting_times` (censored as `inf`) and `costs` (kernel applications) for every replicate, censored ones included;
- `n_log_prob`, `n_grad`, `n_grad_zeroed` (gradients taken as 0, §4.1), `n_outside_support` (log-densities that were `-inf`, #213, or finite penalties in its place, §4.1) and `wall_time` for the run;
- `measure` (a `SignedMeasure`);
- `tuning` and `pilot` (reports);
- `interrupted`: whether a requested replicate has not run (§6.5);
- `keep` (the run's setting, `None` when every replicate stored its atoms), `n_kept` (the kept replicates that met, `measure.n_replicates`; $R$ without `keep`) and `abandoned` (the replicates that an error abandoned and that have not run since, §6.5). The repr gains `kept=` after `R=` when `keep` is set. The source of each method with `keep` is listed in §3.4.

Methods:
- **Estimates:**
  - `estimate(h, level=0.95, control_variates=True)` returns an `Estimate`, with the control variates of R-OUT-CV where they apply. `h` maps `(n, d)` to `(n,)` or `(n, p)`; any other output shape raises `ValueError`, and values that are not real numbers or booleans `TypeError`, each naming `h`;
  - `mean(control_variates=True)`, `cov()`, `var()`, `std()` follow §3.4.
- **Quantiles and histograms:** `quantile(q, h=None)`, `credible_interval(mass=0.68, h=None)` (the central credible interval holding that mass of $\pi$, an array of shape `(2, d)`; with `h`, as in `estimate`, the quantiles are those of `h` at the atoms, of shape `q.shape` or `q.shape + (p,)` from `quantile` and `(2,)` or `(2, p)` from `credible_interval`, DECISIONS #101; `level` is reserved for confidence levels, and the name keeps it apart from the confidence interval of an `Estimate`, DECISIONS #100) and `histogram(dims, bins=20, range=None)`, of one coordinate or a joint histogram of several, with standard errors (DECISIONS #30).
- **Diagnostics:** `tv_bound(t=None)`, `w1_bound(t=None)` (should), each returning the bound and its standard error (§3.6), and `diagnostics()` (a dict).
- **Chains:** `chains()` returns the averaged states $X_t$, $t \in S$, of each kept replicate that met, without the bias correction, of shape `(n_kept, len(S), d)`. `to_datatree()` (should; DECISIONS #261) returns them as ArviZ data, an `xarray.DataTree`, the data structure of ArviZ 1.0 and later: a `posterior` group with one variable per name of dimensions `(chain, draw)`, whose coordinates are the replicate indices and the times of $S$, and no `sample_stats`, since a result stores no log-density values. A name that is `chain` or `draw` or contains `/` raises `ValueError` naming `names` and the entries. `arviz` 1.0 or later, which needs Python 3.12 and NumPy 2, is an optional dependency, the extra `telescopic[arviz]`, whose typed package `arviz_base` only the method imports; without it, or with an older ArviZ, the method raises `ImportError` naming the version, the Python it needs and the extra. Its docstring says that ArviZ's $\hat R$ and effective sample sizes describe these uncorrected chains, not the unbiased estimates.
- **Reporting:** `summary()` returns a `Summary` table (DECISIONS #40). The repr is one line of stored fields, `Result(R=100, d=2, k=63, m=630, lag=63, censored=0, interrupted=False)`, and computes no diagnostics (DECISIONS #102). `check(strict=False)` emits the warnings of §7.4, or raises if strict.
- **Plots:** `plot_meeting_times(axes=None)`, `plot_tv_bound(ax=None)`, `plot_marginals(dims=None, bins=20, axes=None)` and `plot_corner(dims=None, bins=20)` (signed 2-D histograms); the first three draw on given axes (DECISIONS #30).
- **Persistence and merging:**
  - `save(path)` and `Result.load(path)` use a versioned `.npz` schema, with no pickle: arrays, and the settings, names, seed state and descriptions as JSON (DECISIONS #26, #29). The engine's paths are not saved. `Result.load` of a directory reads a checkpoint (§6.7);
  - schema 3 (#213): schema 2 with `n_outside_support` among the saved counts; a file of schema 1 or 2 loads with it 0, and version 0.1.0 refuses a schema-3 file as newer than it reads. The array `replicates.stein` (#258) is optional within schema 3: a file without it loads with no Stein terms, and a version that does not read it ignores it. So are the arrays `check.points` and `check.log_prob` and the metadata `covariances` of the target check (§6.7);
  - schema 2 (issue #79, DECISIONS #243): the metadata holds `"schema": 2` and `"family": "coupled"`, and its settings `keep`; the arrays common to every estimator family are saved as `replicates.index`, `.requested`, `.abandoned`, `.atoms`, `.weights`, `.owner`, `.time`, `.center` and `.moments`, and those of the coupled family as `coupled.meeting_time`, `.distance_owner`, `.distance_time`, `.distance` and `.zero_density`. A new family adds its name and its arrays, not a schema; loading a file of a family this version does not know raises `ValueError` naming it. A schema-1 file loads with `keep` `None`, no columns of moments, no abandoned replicates, and the times rebuilt exactly from its settings and meeting times, in $O(N)$: for each replicate that met, $t$ for each $t \in S$ and $t$ twice for each $t \in [L, \tau)$ with $c_t > 0$, by $t$ with the averaged atom first; a file whose atoms do not follow that order raises `ValueError`. The tuning metadata holds `initial_width` (`None` when a file lacks it) and, only when set, the reference marginal `marginal` as JSON lists (`None` when absent), and the metadata holds the private `k_rule`, the pilot rule's $k$ when the run's settings were fixed (`None` without a pilot then, and when a file lacks it; DECISIONS #259). A result loaded from a file, or attached to an error, carries what `resume` needs: the seed, the settings with `keep`, `requested`, `abandoned` and `index`; centers belong to replicates, so `resume` and `merge` need no check of them;
  - `merge(*others)` joins any number of runs, at least two, with the same seed, settings and dimension and disjoint replicate indices, in one `engine.merge` (DECISIONS #264), which keeps the Stein terms only where every part that holds replicates has them, of one width. It does not compare kernels or initial distributions, whose descriptions omit parameters and can hold addresses (DECISIONS #53). The merged result takes the first result's names, kernel, initial distribution, tuning report and pilot meeting times, each of the last four from the first of the others that has one where the first has none (DECISIONS #121);
  - `CoupledSampler.resume(result)` continues a result (§8.1); it checks the dimension, the kernel's class and the log-density (the target check of §6.7), and warns of other parameters of the kernel (DECISIONS #53, #222).

### 7.2 `SignedMeasure` and `Estimate` (R-OUT-2)

**`SignedMeasure`** holds three arrays:
- `atoms` `(N, d)`;
- `weights` `(N,)`, each replicate's summing to 1;
- `replicate` `(N,)`, the index into the result's replicates, in nondecreasing order, so that each replicate's atoms are consecutive (DECISIONS #182).

The constructor checks that `atoms` and `weights` have an integer or float dtype, raising `TypeError` naming the field, and the shapes, and that each `replicate` is an integer in $[0, R)$ and that they are in nondecreasing order, raising `ValueError` naming the field. It stores the arrays as read-only views without copying them: its attributes cannot be written through, but the arrays passed in, such as those of the `Replicates` returned by `engine.run`, stay writable; the package never writes to them (DECISIONS #107).

Its `per_replicate(h)` returns the `(R, ...)` values $\hat\pi_r(h)$.

**`Estimate`** is frozen. It holds `value`, `standard_error`, `interval` (the confidence interval, an array of shape `(2, ...)`, lower ends first, DECISIONS #100), `level` and `replicates` (the per-replicate values), and prints as value ± standard error.

**Control variates (R-OUT-CV).** `telescopic.control_variates.control_variate_estimate(result, h, target=None, level=0.95)` returns an `Estimate` of $\pi(h)$ whose replicates are $a_r - z_r\hat b^{(-I)}$ for $r$ in fold $I$. $z_r$ holds $\hat\pi_r$ of the Stein terms of the constant and linear field of each coordinate, $\partial_j\log\tilde\pi(u)$ and $u_j\,\partial_j\log\tilde\pi(u) + 1$, on the scale $u$ of the kernel: $u = T^{-1}(x)$ and $\tilde\pi$ the pulled-back density for a top-level `Pullback`, $u = x$ otherwise. They are the result's `Replicates.stein` where it holds them (§6.2) and `result.n_grad_zeroed` is 0, with no evaluation; otherwise they come from `target`'s gradient, taken once per run of equal consecutive atoms of a replicate. The replicates fall into 4 folds by their position modulo 4; the weights of fold $I$ come from the other folds: 0 where the training mean of a column of $z$ is more than $t_{n-1}(1 - 10^{-3}/(8 \cdot 2d))$ standard errors from 0, for $n$ training replicates, a level of $10^{-3}$ split over the folds and columns, which warns with an `InputWarning` naming the number of such folds; 0, without a warning, where one training replicate holds more than half the sample variance of a column of $z$ (`diagnostics.variance_share` above 0.5), decided on the training folds alone so that the estimate stays unbiased (#265, decision 12); or where the design $(1, z)$ has a leverage above $1 - 10^{-8}$; otherwise the least-squares coefficients of each column of $h$ on $(1, z)$, kept where their exact leave-one-out error is below the mean's and 0 elsewhere. It warns with an `InputWarning` and returns `result.estimate(h, level, control_variates=False)` where `result.n_outside_support` is positive, where the kernel holds a `Pullback` other than at its top, and where some fold has at most $2d + 2$ training replicates. It raises `ValueError` for a target without a gradient; where the target is needed, for none, for a loaded result whose kernel description holds a `Pullback` and for a log-density of `-inf` at an atom; and for a gradient, on the kernel's scale, that is not finite at an atom. The standard error is the jackknife's, $\sqrt{(R-1)/R\,\sum_i(\hat\psi_{(i)} - \bar\psi_{(\cdot)})^2}$, with $\hat\psi_{(i)}$ the estimate without replicate $i$, the weights of the folds it trained refitted in closed form from the leverages with the same folds and the same columns kept; the interval is Student's $t_{R-1}$ on it. It is computed as the sample standard error of the pseudo-values $a_i^{\mathrm{cv}} + \delta_i$, with $\delta_i$ the change in the corrections, so that it equals the plain estimate's exactly where no weights are kept (DECISIONS #300; #213). It does not warn where it exceeds the plain estimate's, which happens about half the time where the Stein terms carry no information about $h$ (#265, decision 13).

**Default control variates (#258; ruling of 2026-12-08 on #235).** `Result.estimate(h, level=0.95, control_variates=True)`, `Result.mean(control_variates=True)` and `Result.summary(control_variates=True)` return the estimate of `control_variate_estimate` without its fallback warnings when the control variates apply, and the plain estimate otherwise, with no evaluation: where fewer than $\max(10d, 40)$ replicates met, below which the fit costs more accuracy than it gains and the test of the folds' means has little power (#265, decision 11), where `control_variate_estimate` would return the plain estimate, where `n_grad_zeroed` is positive, and where the result holds no Stein terms and has no target with a gradient. The result holds the target of the sampler that made it, private and not saved; a merged result takes the first target among its parts. Where the target's gradient is evaluated and is not finite at an atom, they warn with an `InputWarning` and return the plain estimate. The Stein terms are computed once per result. `mean()` with `keep` stays the plain estimate from the moments; `var`, `cov`, `std`, quantiles and histograms take no control variates. `control_variates=False` returns the plain estimate.

### 7.3 Summary (R-OUT-3)

**Per parameter:** the mean ± standard error (with the control variates of `mean()`), the standard deviation, and the 16th, 50th and 84th percentiles.

**Footer:**
- $R$, $k$, $m$, $L$, `thin`;
- the kernel and its coupling, and for the automatic mode's kernel its strategy and notes (R-TUNE-5), the footer's keys `strategy` and `auto_notes`;
- meeting-time median, 90th and 99th percentiles, maximum, and number censored. The quantiles cover every pair, censored ones sorted above every finite meeting time, by the inverted empirical CDF of §3.5, as in the pilot of §6.3; `diagnostics()` gives `inf` for a quantile that falls on a censored pair, and the summary prints it as `> max_iter`, with the cap's value (DECISIONS #93);
- the tail index of warning 4 of §7.4, from 500 replicates (DECISIONS #40);
- mean cost per replicate, in kernel applications and in seconds;
- the relative cost, mean cost / $(m - k + 1)$ (R-TUNE-4);
- the fraction of pairs that met after $k + L$, censored ones included: the first term of the TV bound at $k$ (§3.6);
- the largest share of warning 3 of §7.4, and the estimate that holds it (DECISIONS #40);
- with `keep`, after the first line: "mean, standard error and std from all R = 100000; quantiles from the R = 1000 kept replicates (indices below 1000)", ending "no kept replicate" in place of the second clause when none met, and the quantile columns then NaN; the footer's keys `keep` and `n_kept`;
- for an interrupted run, that its estimates are consistent but not exactly unbiased (§6.5), replaced, while `abandoned` is not empty, by "an error abandoned N replicates in progress: the estimates leave out replicates selected for long meeting times; run the missing replicates", with the footer's key `abandoned`, their number;

- (should; deferred beyond v0.1, DECISIONS #38) $\hat R$ across the replicates' X-chains;
- warnings raised.

**Output forms:** `repr` prints the table, with the mean to two significant digits of its standard error, the quantiles to two of the standard deviation and 6 significant digits at least and 15 at most (the repr of an `Estimate` too), then the footer in lines wrapped at 80 characters, with the kernel on a line of its own and its floating-point parameters to 4 significant figures; `_repr_html_` renders the table as an HTML table and the footer as a list, one warning per item, for notebooks (DECISIONS #133, #134). It also converts with `to_dict()`, and with `to_pandas()` when pandas is installed.

### 7.4 Warnings (R-DIAG-2)

Classes: `TelescopicWarning`, with subclasses `ConvergenceWarning` and `InputWarning`.

`check()` warns on these conditions, and so does each `run` (§8.1). They are heuristics; the thresholds are set so that clean Gaussian runs at the defaults rarely trigger them, and M9 measures and documents each false-alarm rate (D-16):
1. any censored replicate;
2. a fraction of replicates with $\tau - L > k$ above 0.25 ("k may be too small"). The recipe itself gives 0.02 to 0.13 (§3.6), so a lower threshold fires on clean runs;
3. one replicate contributing more than half of the sample variance of the estimate of a coordinate's mean or variance (its second moment about the atoms' mean, DECISIONS #54), and for $R < 161$ more than $160/(R + 159)$ of it, a squared deviation above 160 times the mean of the others', which no share can exceed below $R = 14$ (heavy tails or rare excursions); a spread of a few units in the last place of the values is rounding, not variance (DECISIONS #56). A quarter, the first draft's threshold, is typical of Gaussian data at $R = 20$ to 30 and was exceeded in 87 of 200 clean runs on the banana at $R = 100$, whose intervals covered as often as the others (DECISIONS #36). The warning first needed $R \ge 100$; in #235 a replicate held up to 98% of the variance at $R = 64$, with coverage 0.77 to 0.81, and nothing warned. Over blocks of $R$ replicates of runs of `sample()` on `examples.gaussian(d)`, $d$ = 1, 2, 10, 50 and 100 (and RWMH at $d = 10$), one half was exceeded in up to 88% of blocks at $R = 20$ and 0.6% at $R = 64$, and the rule with 80 in place of 160 in at most 0.44% at every $R$ from 3 to 500, 0.1% for $d \le 50$; with 30, 40, 50 or 60 it exceeded 1% at $d = 50$ or 100. On 400 runs of each $R$ from 10 to 100 of `gaussian(2)` and `gaussian(10)` with and without a gradient, the banana and the pump model's Gibbs sampler, 80 exceeded 1% in six cells, up to 3.5% (pumps, $R = 80$), 120 reached 1.0% in two, and 160 at most 0.5%; no value up to 500 silenced every run, whose shares reached 0.92 (#260);
4. a Hill estimate of the tail index of $\tau - L + 1$ below 2 (finite variance in doubt), from the $\lfloor R/10\rfloor$ largest values, with $R \ge 500$. None where ties make the smallest value the threshold, as when nine pairs in ten or more meet at the first time possible: above such ties the estimate reads a light tail as a heavy one, so a heavy tail behind them goes undetected (DECISIONS #57). It sees only a tail that shows up in the run: a heavy tail carried by well under one pair in $R$, as with unbounded independence weights (§5.6), leaves it silent (`notes/experiments/i119_unbounded_weights.out`: 142 of 200 runs raise no warning). Applied to $\tau$ itself with $L = k$, the shift by $L$ removes almost all its power;
5. pilot chains that disagree (§5.3);
6. a slow pair (§6.3);
7. a start far wider than the target: the tuning pilot's initial width, the geometric mean over coordinates of the ratio of the standard deviations of its 100 draws from $\pi_0$ to those of its chains' second halves, above 30. It is emitted whenever the adaptive Metropolis pilot runs, so not for the automatic mode's `unimodal` and `multimodal` strategies (R-TUNE-5), and `issues()` and `check()` list it unless the run's $k$ exceeds the $k$ that the meeting-time pilot's rule gave when the run's settings were fixed, or no pilot had run then, since a larger $k$ is its remedy (§5.3, DECISIONS #259). Over 200 tuning seeds per case, silent from the default starts of every example and the README's (0 of 1,800, largest width 14.1) and from starts 10 times wider than the target (0 of 1,000, largest 21.5); it fired on 887 of 1,000 starts 100 times wider, every one on four of #98's five targets and 87 of 200 on the banana, whose pilot often had not converged, and warning 5 fired on 112 of the 113 it missed. On held-out seeds, unchanged at 30: 0 of 500 from the pump model's and the line fit's default starts and from four 10-fold starts, 1 of 500 from the banana's 10-fold start, and every 100-fold start off the banana with 69 of 200 on it (`notes/experiments/i167_wide_start/candidates.out`).
8. a missed reference marginal (#281): with a `marginal` $(D, q, p)$ in the tuning report (R-TUNE-5) and at least 2 kept replicates, the plain estimate of $P(x_D < q_k)$ from the kept replicates, without control variates, so that it costs no evaluation of the target, farther from $p_k$ for some $k$ than $t_{R-1}$ standard errors, the cutoff of the $t$ distribution with $R - 1$ degrees of freedom whose two-sided tail is $2\Phi(-4) \approx 6.3\times 10^{-5}$ (4.38 at $R = 50$; four normal standard errors fired on valid runs of $R = 2$ to 5 in 18 of 120); when its $R$ replicates are all 0 (within $10^{-9}$, the rounding of weights that sum to 1), whose standard error is 0, when $(1 - p_k)^R < 2\Phi(-4)$, and when they are all 1, when $p_k^R < 2\Phi(-4)$: upper bounds on that outcome's chance for a correct run, whose replicates average many states, so that all-0 replicates fire at $p_k = 0.5$ from $R = 14$, at 0.25 from 34 and at 0.05 from 189. Replicates all equal strictly between 0 and 1 stay silent. One warning names the coordinate, each quantile that misses, its $p_k$ and the run's estimate, and says the run likely missed part of the coordinate's distribution. Emitted when the run ends. On 2,200 runs of `sample(..., 50)` at commit d505432 (#283): 200 of 200 on #274's target, every one a miss by the exact marginal; 1 of 1,998 runs through the Gaussian block warp, at 4.7 standard errors from the exact marginal as well; and both runs on the other targets that fell back and missed the exact marginal.

Rates measured at M11, on the first two targets with `sample()`'s defaults and on the third with the settings given (`notes/experiments/m11_warnings.out`, `m11_variance_share.out`):
- `examples.gaussian(10)`: no warning in 100 runs at $R = 100$ and 50 at $R = 500$.
- The banana from $U[-5, 5]^2$: at $R = 100$, a share above one half in 37 of 200 runs, where the 95% intervals of $E[x_0^2]$ covered at 0.95 against 0.97 elsewhere (0.89 against 0.96 with the normal quantile, before DECISIONS #78); at $R = 500$, the variance warning in 4 of 50 runs and the tail warning in 14.
- JOA20's bimodal target from $\mathcal N(10, 1)$ at $R = 1000$: 33 of 50 intervals of $P(x > 3)$ missed the truth, none with a warning; the 17 runs whose replicates found the other mode raised the variance warning and covered.
- $0.7\,\mathcal N(-6e_1, I) + 0.3\,\mathcal N(6e_1, I)$ in 10 and 32 dimensions from $\mathcal N(0, 100I)$, with `Mixture([RandomWalk(), Independence()], [0.8, 0.2])` tuned automatically and $R = 400$ (measured for issue #102, `notes/experiments/i102_q2_analysis_main.out`): $P(x_0 < 0)$ more than 5 standard errors from 0.7 in 14 of 20 runs at $d = 10$ and 18 of 20 at $d = 32$; over these, modes 24 apart and two more sets of seeds, the tuning warning fired on none of the 191 wrong runs (`i102_q2_pooled.out`, `i102_q3_confirm.out`).

The documentation explains each, with the failure cases of JOA20 §5.1, and says that a run that never left one mode cannot be detected from its own output at moderate $R$ (design review D-R9).

### 7.5 Plotting (optional dependency)

- **Meeting times:** a histogram of $\tau - L$, and a log-scale survival curve. `plotting.survival(meeting_times, lag, ax=None, *, max_iter=None, label=None)` draws the curve alone from an array of meeting times, `inf` for a censored pair, which needs `max_iter`, into a given axis, so that several runs share one; `plotting.meeting_times` draws its curve with it (DECISIONS #263).
- **TV bound:** the bound against $t$ on a log scale, with $k$ marked and a band of two standard errors about the average before its cap, capped at 1 in turn.
- **Marginals:** signed histograms with ±2 standard-error boxes. Negative bins are allowed, and the docstring explains them.
- **Corner plot:** signed 2-D histograms. Telescopic never passes signed weights to `corner` or ArviZ, whose weighted quantiles assume non-negative weights.
- **Paths:** the coupled paths of a few replicates, for teaching, available when the engine runs with `keep_paths=True`. $X$ is drawn in the identity's magenta and $Y$ in its teal until they meet, and the pair in the ink of met chains from the meeting time on; the three colors are the constants `CHAIN_X`, `CHAIN_Y` and `MET` of `telescopic.plotting`, which the site's identity script writes. Pairs are told apart by position; a legend names the lines, and in one dimension the time axis has integer ticks (DECISIONS #135).

---

## 8. API

### 8.1 Layers (R-API-1)

1. **One call:**

   ```python
   telescopic.sample(log_prob, init, n_replicates=100, *, args=(), kwargs=None, grad=None,
                     log_prob_and_grad=None, vectorize=False, kernel="auto", lower=None,
                     upper=None, k="auto", m="auto", lag="auto", thin=None, max_iter=None, keep=None, start=None,
                     checkpoint=None, names=None, pool=None, n_workers=None, progress=False,
                     check_grad=True, rng=None) -> Result
   ```

   `n_replicates` is at least 2, checked before any work, since the estimates need two replicates that met; `CoupledSampler.run`, whose runs accumulate, takes 1 (DECISIONS #92). `kernel` is a `Kernel` or one of the strings `"auto"`, `"rwmh"`, `"mala"`, `"hmc"`, and `"independence"`. `"auto"` is the automatic mode of R-TUNE-5, which chooses RWMH without a gradient; a kernel named or given is used as it is (D-3).
2. **Sampler object:**

   ```python
   sampler = telescopic.CoupledSampler(log_prob, init, *, args=(), kwargs=None, grad=None,
                                       log_prob_and_grad=None, vectorize=False,
                                       kernel="auto", lower=None, upper=None,
                                       names=None, pool=None,
                                       n_workers=None, progress=False, check_grad=True,
                                       rng=None)
   sampler.tune()                                  # pilot runs; freezes sampler.kernel
   times = sampler.meeting_times(n=100)            # pilot meeting times, lag 1
   result = sampler.run(500, k="auto", m="auto", lag="auto", thin=None, max_iter=None,
                        progress=None)             # None: the sampler's setting
   result = sampler.run(500)                       # 500 more replicates, same k, m, lag
   sampler.resume(result)                          # on a new sampler: continue a result
   sampler.plan(n=None, k="auto", ..., checkpoint=None)  # fix the settings; write them as a plan
   sampler.run(500, start=None, checkpoint=None)   # a range; a checkpoint directory (§6.7)
   ```

   - `run` tunes and runs the pilot if they have not been done.
   - Each call continues the replicate indices and returns the cumulative result.
   - `run(n, start=s)` runs the indices $s, \dots, s + n - 1$ instead, none of which the sampler may have requested (`ValueError` naming `start` otherwise), so that separate samplers with one seed and the same settings run the ranges of one run, as the tasks of a cluster job; a later call without `start` continues above the highest index requested (DECISIONS #265).
   - The first call fixes `k`, `m`, `lag`, `thin` and `max_iter` (DECISIONS #4). On the first call `"auto"` derives a value, `thin=None` means 1 and `max_iter=None` no cap; on later calls `"auto"` and `None` keep the first call's values, and any other change raises `ValueError` (DECISIONS #8). A setting that is not an integer raises `TypeError` on any call, before tuning, and a broken bound `ValueError`, before tuning too, except the bounds that depend on an automatic `k`, $m \ge k$ and `max_iter` $> \max(L, m)$, which are checked once the pilot has chosen it; the check before tuning takes k = 0 (DECISIONS #44). A run completes a pilot of fewer than 100 pairs before choosing `k` (DECISIONS #46).
   - Each call ends by emitting the warnings of §7.4 that apply to the cumulative result, except slow pairs, disagreeing tuning chains and a start far wider than the target, which are emitted as they happen, or for slow pairs on a pool as each run ends (§6.3, DECISIONS #8).
   - `resume(result)`, on a sampler that has not tuned, run pilot pairs or run replicates, adopts the result's root seed, replicates and requested indices (so its settings), pilot meeting times and tuning report, and its names when the sampler has none; it returns `None` and does not modify the result. The next `run` first runs the requested replicates the result lacks (§6.5), then indices above the highest it requested, so gaps between the parts of a merged result stay free; censored replicates are never rerun (DECISIONS #219). Before adopting anything it raises `TypeError` for an argument that is not a `Result`, and `ValueError` for a sampler already used, another dimension, another kernel class (that of a kernel object, or a loaded description's text before `(`; DECISIONS #222), an `rng` given to the constructor whose seed differs from the result's (DECISIONS #220), names that differ, a kernel with unset parameters for a result whose kernel had none, or a log-density that differs from the result's (the target check of §6.7). An automatic run is compared after it chooses again, since its kernel class is known only then; its fitted initial distribution replaces the sampler's, and a description of it that differs from the result's warns as a kernel does (R-TUNE-5). A tuned kernel is used as given; an untuned one, as a loaded result needs, since its description does not hold the tuned parameters, is tuned at once from the adopted seed (namespace 1), and if the report's `mean` or `cov` differ bitwise from the result's, `resume` emits an `InputWarning` and keeps the new kernel and report (DECISIONS #221). That the initial distribution of a given kernel's run and the conditionals of a Gibbs kernel are the run's is not checked. With these and the same versions and machine, a resumed run's replicates are bitwise those of one uninterrupted run for a log-density evaluated point by point; for a vectorized one, `run(n)` is bitwise the original sampler's next `run(n)` under the same `pool`, `n_workers`, type of CPU, BLAS build and BLAS thread count, and statistically equal to one longer run (R-EXEC-2).
3. **Building blocks:** `Target`, `telescopic.kernels.*` (`State` among them), `telescopic.couplings.*`, `telescopic.engine.run(...)`, `telescopic.estimators.*`, `telescopic.control_variates.control_variate_estimate`, `telescopic.diagnostics.*` and `SignedMeasure`.

### 8.2 Conventions (R-API-2)

- **Randomness:** every function that draws random numbers takes `rng` (SPEC 7). There is no global state.
- **Shapes:** batch first. States are `(n, d)`; test functions map `(n, d)` to `(n,)` or `(n, p)`; per-replicate values are `(R, ...)`.
- **Errors:** a scalar number argument of the wrong type raises `TypeError`, and one out of bounds `ValueError`, with messages that name it and say what was expected (DECISIONS #50). An array argument that is not real numbers, such as a string (a numeric one included), `None`, a boolean, a complex number or a ragged sequence, raises `TypeError` naming the argument and the expected form, with NumPy's error chained when NumPy raised one; real numbers held as objects, such as `Fraction`s, `Decimal`s or an object column of pandas, convert to float64 (DECISIONS #103). The `atoms` and `weights` of a `SignedMeasure` whose dtype is not integer or float, object arrays included, raise `TypeError` naming the field (DECISIONS #107). A flag that is not `True` or `False`, such as `progress="no"`, raises `TypeError` naming it (DECISIONS #104), and so does an `args` that is not a tuple or a list (DECISIONS #105). An argument that must be a `Target` or a `Kernel`, in `engine.run`, `Kernel.tune` and `check_target`, `adaptive_metropolis`, `find_modes`, `laplace_covariance`, `MixtureStudentT.from_modes`, `check_coupling` and the components of a `Mixture`, raises `TypeError` naming it when it is something else, such as a bare log-density or a kernel class (DECISIONS #106). Questionable inputs emit `InputWarning`; reliability problems emit `ConvergenceWarning`.
- **Progress:** `progress=True` draws tqdm's text bar when tqdm is installed, in notebooks too, and falls back to periodic lines on stderr (DECISIONS #39). It covers tuning, in steps of the adaptive pilot chains and of dual averaging, the meeting-time pilot and each run; the sampler turns it on for `adaptive_metropolis` and `dual_averaging` through a context variable, so `Kernel.tune` keeps its signature (DECISIONS #132).
- **Types and documentation:** public signatures are typed, with NumPy-style docstrings. The Examples sections of the docstrings run as doctests in the fast tests (DECISIONS #152). The strict documentation build fails on a parameter that a docstring leaves out of its Parameters section or lists there without a description (DECISIONS #141).
- **Vocabulary:** the documentation says "replicates" and "pairs", never "walkers".

### 8.3 Minimal example (the README must show this)

```python
import numpy as np
from scipy import optimize

import telescopic

rng = np.random.default_rng(0)
x = np.sort(10 * rng.random(50))
yerr = 0.1 + 0.5 * rng.random(50)
y = -0.9 * x + 4.3 + yerr * rng.normal(size=50)

def log_prob(theta, x, y, yerr):
    slope, intercept = theta
    return -0.5 * np.sum(((y - slope * x - intercept) / yerr) ** 2)

# Start the chains from a Gaussian ten times wider than the best fit's errors.
fit = optimize.minimize(lambda theta: -log_prob(theta, x, y, yerr), [0.0, 0.0])
init = telescopic.initial.Normal(mean=fit.x, cov=100 * fit.hess_inv)
result = telescopic.sample(log_prob, init, args=(x, y, yerr), names=["slope", "intercept"],
                           rng=42)
print(result.summary())                      # unbiased means, standard errors, quantiles
result.estimate(lambda t: t[:, 0] * t[:, 1])  # any function, after the run
result.plot_tv_bound()                       # with the plot extra: distance from stationarity
```

The first draft started from $\mathcal N(0, 10I)$, which made most runs warn (§4.2; DECISIONS #35).

---

## 9. Validation tools (user-facing, must)

**`telescopic.examples`** provides targets with exact answers, used by the tests, tutorials and benchmarks. Each `Example` has `log_prob` and `grad` (for a point or a batch), a default `initial` with at least the target's variance in each coordinate, the exact `mean` and `cov`, and `ndim`; the Gibbs model also has `conditional` and `blocks` (DECISIONS #24, #27). The targets are:
- a correlated Gaussian;
- the banana of Heng & Jacob, with exact moments;
- a bimodal Gaussian mixture;
- Neal's funnel;
- a conjugate hierarchical model for Gibbs (the pump-failure model of JOA20), whose exact expectations come from one-dimensional quadrature over $\beta$ after integrating out $\lambda$.

**`telescopic.testing.check_coupling(kernel, target, x, y, n, rng)`** checks a kernel's coupling as the engine uses it. From `n` pairs, `(x, y)` or `(y, x)` in random rows, it compares each chain of one `coupled_step` with one `step` from the same state, and inspects the pairs:
- marginals: among the chains that start at each point, Fisher's exact test of the frequency of staying put, and two-sample KS tests of the moves on 5 random one-dimensional projections (1 in one dimension) and of their lengths, each coordinate first divided by the median size of its nonzero moves in the two samples pooled, Bonferroni-corrected over the tests and the two points; a NaN p-value fails. Swapped pairs in one batch catch a coupling that reads another row's state (DECISIONS #61);
- meetings: the fraction of pairs that met, which must be positive;
- caches: the chains whose returned log-density or gradient differs from a fresh evaluation by more than $10^{-9}$ of its size (the engine reuses them);
- near misses: pairs apart by at most 64 units in the last place in every coordinate without being equal, the mark of a coupling that recomputes $Y$ where it should copy $X$'s proposal (R-KER-3).

It returns a report with the p-values and counts, and `passed(alpha=1e-3)` (DECISIONS #28). That `step` leaves the target invariant is not checked, and the documentation says so. Faithfulness is not checked: the engine moves the chains of a pair that met with `step` alone. Custom kernels should pass it before use. `telescopic.testing` also provides `fixed_draws` (prescribed random numbers, for draw-for-draw tests) and `random_draws` (fresh random numbers for any number of rows).

---

## 10. Performance targets (v0.1, one CPU core)

These targets are measured by `benchmarks/` and are not gating.

| Operation | Target |
|---|---|
| Lockstep coupled RWMH, vectorised Gaussian target, $d = 10$, 256 lanes, main-run settings ($k = L = 141$, $m = 1410$) | ≤ 2 µs per pair-step (research note measurement: 0.37 µs at 1000 lanes without per-replicate streams). Met at M3: 1.2 to 1.5 µs. Meeting-time pilots ($L = 1$, $m = 0$) take 4.2 µs: each replicate's set-up, about 80 µs, adds 1.8 µs per pair-step at a mean $\tau$ of 46 (M3 review). At M9 (`benchmarks/results/acb12f9.json`): 1.27 µs, and 3.81 µs in the pilot. At M11 (`benchmarks/results/20b262b.json`, the same setup): 1.30 µs, and 3.85 µs in the pilot |
| Same, point-by-point log-density, 1 lane | ≤ 40 µs per pair-step of overhead beyond the log-density. Missed at M3: 93 µs in the main run and 150 µs in the pilot. A coupled RWMH step on one row takes 112 µs, of which its two log-density calls through `Target` take 15 µs; the target needs a scalar path for one lane, which v0.1 does not have. At M9: 90.7 µs in the main run and 124.6 µs in the pilot; at M11, 90.4 µs and 132.4 µs |
| Per-replicate random streams in lockstep | ≤ 0.5 µs per lane-step for the draws of a coupled RWMH step at 256 lanes, $d = 10$ (one shared generator: 0.15 µs), and ≤ 50 µs per replicate to set up its streams. Met at M9: 0.28 µs and 41 µs; at M11, 0.275 µs and 40.2 µs |
| Process pool, log-density ≥ 1 ms | ≥ 3.5× speed-up on 4 workers. Missed at M9: 1.98× for 256 replicates that take 6.3 s in this process, on a 4-CPU machine, with the start of the workers included. At M11: 2.28× with the start included, and 3.89× on 4 workers already started. Each worker imports telescopic at its start: with `scipy.stats`, `scipy.optimize` and `scipy.integrate` imported at first use (DECISIONS #178), that import took a median of 0.223 processor seconds against 0.603 before, with a median of 2.79 for the ratio of each of nine interleaved rounds (2.22 to 3.09, on a shared machine; `notes/experiments/i83_import_time.out`); the pool's speed-up was not measured again |
| Automatic pipeline overhead (both pilots) | ≤ 15% of the main run at the default $R = 100$ for $d \ge 10$. At $d = 2$ the fixed tuning pilot makes it about 30% (design review D-R13); it falls as $1/R$. Missed at M9: 31%, 37% and 39% at $d = 10$, 50 and 100, where the tuning pilot of $10d^2$ steps dominates beyond $d = 20$ (DECISIONS #34). At M11: 63%, 47% and 43%, because 256 lanes run the 100 replicates in one wave: the main runs took 0.36, 7.31 and 50.94 s against 0.89, 10.07 and 62.14 s at M9, and the pilots 0.23, 3.40 and 21.69 s against 0.28, 3.70 and 24.20 s |

---

## 11. Engineering requirements (R-ENG)

- **Packaging:** `pyproject.toml` (hatchling), `src/` layout. The distribution and import name is `telescopic`, which was free on PyPI on 2026-10-23.
- **Licence:** MIT (DECISIONS #150).
- **Python:** ≥ 3.11. CI covers 3.11 to the newest release.
- **Dependencies:**
  - core: `numpy>=1.26`, `scipy>=1.12` (for `scipy.optimize.isotonic_regression`) and `threadpoolctl`;
  - extras: `plot` (matplotlib), `progress` (tqdm), `pandas` and `parallel` (cloudpickle);
  - dependency groups: `test`, `dev` and `docs`.
- **Quality tooling:** ruff (lint and format, line length 99) and mypy on `src/`. pytest runs with warnings as errors; hypothesis provides property tests. pre-commit runs ruff.
- **Tests:**
  - a fast tier under 3 minutes (2 until #250), and a `slow` statistical tier;
  - at least 90% line coverage of `src/`.
- **Documentation:**
  - toolchain: Sphinx, MyST-NB (tutorials executed at every build in CI and by default; a local build may reuse the cache or skip execution, DECISIONS #81), numpydoc, autosummary (a generated page for each public class, for each module that the index lists and for `sample`, DECISIONS #184), sphinx-copybutton, and a theme of the project's own on Sphinx's `basic` theme, whose colors, type, marks and plot style are written by one script (DECISIONS #79);
  - pages: a landing page and six sections: Start (Install, Quickstart, Coming from emcee), Tutorials, How-to guides, Theory, Reference (API reference, Result and summary fields, Warnings and errors, Citing, Changelog) and Project (Contributing), as issue #87 lays them out (DECISIONS #202, #208, #209);
  - the design records (this specification, the plans, the design of the site's identity, the landscape report and the research notes) stay in the repository and are not built (DECISIONS #80);
  - hosting: GitHub Pages, published by CI's `deploy` job from the site that the `docs` job builds on each push to `main` (DECISIONS #82, #188).
- **CI (GitHub Actions):**
  - lint and types;
  - tests on Linux, macOS and Windows, with a job on the oldest supported stack;
  - a docs build, published on GitHub Pages on a push to `main` (DECISIONS #188);
  - a wheel and sdist build with a smoke test;
  - the slow tier on every push to `main` and on manual dispatch (DECISIONS #75).
- **Repository files:** `CITATION.cff`, `CHANGELOG.md`, `CONTRIBUTING.md` (with the validation philosophy), `LICENSE`.

---

## 12. Roadmap beyond v0.1

1. **JAX backend:**
   - pure kernels over pytrees;
   - `fold_in(root, i)` streams;
   - a persistent-lanes `while_loop` with in-loop refill (never `vmap` over whole replicates: 2–11× waste);
   - autodiff gradients;
   - statistical, not bitwise, invariance to the lane layout (R-EXEC-2 holds bitwise only for the NumPy engine with a target evaluated point by point), since XLA does not promise that a row's bits are independent of its batch (DECISIONS #73).
2. **Experiments under DECISIONS #1:**
   - coupled elliptical slice sampling with coupled pCN meeting steps (unpublished: met at $d \le 200$ in the census check);
   - coupled NUTS;
   - re-tuning between replicate batches (martingale argument; needs its own error bars);
   - surrogate-gradient GCRN.
3. **Variance reduction:**
   - Craiu–Meng control variates (the Stein control variates are R-OUT-CV);
   - Sherlock's Rao–Blackwellisation of the bias correction;
   - unbiased asymptotic-variance reports (UPAVE).
4. **Families:** particle MCMC (CCPF, PMMH), piecewise-deterministic samplers, partitions, and tempering for multimodal targets.
5. **Outputs:**
   - budgets: the per-lane estimator of §3.7 (DECISIONS #22);
   - streaming estimators with constant memory;
   - HDF5/Zarr checkpoints with mid-replicate snapshots (checkpoints at replicate granularity are in §6.7);
   - nonlinear functionals by randomised multilevel Monte Carlo.

---

## 13. Decisions taken autonomously, and open questions

These were decided without Josh's input so that work could proceed. Each is easy to revisit.

| # | Decision | Rationale | Alternatives |
|---|---|---|---|
| D-1 | NumPy/SciPy core in pure Python, with optional extras. JAX is on the roadmap | emcee-like install-anywhere usability; Josh's brief ("hopefully pure Python") | JAX-first core |
| D-2 | Layered API: `sample` → `CoupledSampler` → building blocks | the pattern of every praised sampler (research note `api_ux_samplers.md` Q5) | a single sampler class |
| D-3 | Default kernel RWMH with reflection-maximal coupling, with or without a gradient; MALA and HMC on request. Superseded: the default is the automatic mode of R-TUNE-5, which keeps RWMH without a gradient (#235 ablation, ruling of 2026-12-08, #256) | best-published gradient-free option (O'Leary 2021 Table 1: mean τ 30 vs 279 for independent residuals at $d = 10$). MALA can beat RWMH when gradients exist (Papp & Sherlock 2025 §7.4), but its transient from the overdispersed $\pi_0$ the docs recommend is sensitive to the step size (Christensen et al. 2005, cited in `mh_couplings.md`; design review D-R25); HMC needs contraction checks (Heng & Jacob §5) | MALA whenever a gradient is given (the first draft); HMC default with gradients |
| D-4 | Pilot, then freeze. Covariance from adaptive Metropolis pilots | adaptation inside coupled runs breaks unbiasedness (AJ24 §5.2) | user-supplied tuning only; ensemble pilot (roadmap) |
| D-5 | `k`, `m`, `lag` "auto" by AJ24's recipe, from 100 pilot meeting times, with the inverted-CDF quantile and $\beta \le 1 - 1/R_0$ | best-supported published default. E01 (2000-replicate pilot): unbiased, 2–6% better inefficiency than lag 1 at the same $k$, $m$. The inverted-CDF quantile is an observed meeting time, and the bound on $\beta$ keeps it below the sample maximum (design review D-R5) | $k$ = 90% quantile (CoupledHMC.jl); Douc et al.'s $m = 5k$; linear interpolation (NumPy's default), which E01 floored |
| D-6 | $\tau = \inf\{t \ge L : X_t = Y_{t-L}\}$ | matches JOA20 for $L = 1$ and AJ24 in general; estimator values do not depend on the convention | $\inf\{t > L\}$ (Biswas et al.) |
| D-7 | Meetings detected by the engine's exact comparison of the Markov state (the positions and the kernel's `markov_fields`, DECISIONS #256), once at $t = L$ and after each coupled step; couplings copy $X$'s proposal for $Y$ on the meeting branch; only $X$ is simulated after the meeting. Kernels return states only | recomputing $Y$ gave bitwise-different states in 100% of 20,000 cases (research note `mh_couplings.md` §5), and a recomputing coupling met 0.2% instead of 94% of the time (`validation_benchmarks.md` Q1). A kernel flag (the first draft) missed equal pairs that both reject (65% of RWMH steps from equal states) and meetings at $t = L$ (45–57% of lag-1 pilot pairs with a point mass $\pi_0$; design review D-R1) | a `met` flag returned by kernels; tolerances (ColCarroll's `np.isclose`, unsafe) |
| D-8 | Per-replicate streams `(root, namespace, index)` with PCG64DXSM. Normals and uniforms come from two children of the replicate's generator, each read in order through buffers that keep unread numbers | results invariant to batching and workers (Pigeons-style). With separate children, no buffer width enters any number, so widths are free performance settings (M0 altitude review). Measured cost (M0 review, `notes/reviews/m0.md`): 0.33 µs per lane-step for the draws of a coupled RWMH step at 256 lanes, $d = 10$, against 0.15 µs for one shared generator (2.2×; 3.2× for replicates of about 110 steps), plus 45 µs per replicate to build its three generators. The research prototype's 1.4× had no per-lane cursors | one generator per batch: fastest, but depends on the batch layout; one generator per replicate feeding both buffers and discarding on refill (the M0 code): block size, uniform width and $d$ then enter every seeded number |
| D-9 | One engine: lockstep lanes with refill; pools distribute chunks of indices to engines | one code path for every executor; refill never biases (`parallel_engineering.md`) | separate scalar and vectorised drivers |
| D-10 | Fixed-$R$ mode by default; a budget mode with the per-lane GH rule only | exactly unbiased; biased budget rules are never offered | pooled completion within the budget (biased) |
| D-11 | HMC's meeting step uses the reflection-maximal coupling instead of Heng & Jacob's rejection coupling | both are maximal, with the same meeting probability per step; reflection has deterministic cost and vectorises | rejection coupling exactly as published |
| D-12 | Default storage: signed-measure atoms from $t = k$, so any $h$ can be applied after the run, with `thin` and a memory warning. This departs from the census report, which recommends per-replicate estimates by default | users want quantiles, histograms and plots, which need atoms; memory is modest at emcee scale (about 18 MB at $R = 256$, $\lvert S\rvert = 900$, $d = 10$); the atoms from $k$ to $m$ also give $\hat R$ across replicates | per-replicate estimates of fixed $h$ (constant memory; roadmap) |
| D-13 | No meeting cap by default in the main run. With a cap, censored pairs are excluded and reported as biasing the result. The meeting-time pilot is capped (D-23) | the theory needs every pair to meet; silent truncation is the R package's hazard | a default cap with silent `inf` (unbiasedmcmc) |
| D-14 | Unbiased covariances by the U-statistic; quantiles by an isotonic projection of the pooled signed CDF | exact where possible (§3.4); isotonic regression is the $L^2$ projection onto monotone curves. A running maximum is another monotonisation; both are consistent and biased at finite $R$, and gave the same quantiles in the design review's test | plug-in covariance (biased); a running maximum; the crossing rule (non-unique) |
| D-15 | Literature notation for `k`, `m`, `lag` in the API | users read JOA20 and AJ24 alongside the docs; "auto" covers newcomers | `burn_in`, `n_iter` |
| D-16 | Warning thresholds from §7.4, documented as heuristics: warning 2 at 0.25, warning 3 above one half (DECISIONS #36), and below $R = 161$ above $160/(R + 159)$ (#260), warning 4 on $\tau - L + 1$ for $R \ge 500$ | no published calibration exists (`diagnostics_practice.md` §4). The first draft's thresholds fired on clean Gaussian runs at the defaults (warning 2 with probability 0.25 at $d = 10$ and 0.49 at $d = 30$; warning 3 with probability 0.73 at $R = 30$ for 10 estimates; design review D-R6) | no warnings; strict errors; binomial tests at a stated level |
| D-17 | Docs with Sphinx and MyST-NB, in a theme of the project's own (furo until DECISIONS #79) | MyST-NB executes the tutorials; the theme carries the identity Josh chose (DECISIONS #79) | furo, the lead's choice for GSPICE when this was written; pydata-sphinx-theme (pastry) |
| D-18 | Python ≥ 3.11, NumPy ≥ 1.26, SciPy ≥ 1.12 | the floors of Josh's other packages; SciPy 1.12 adds `isotonic_regression` | SPEC 0 floors (3.12, NumPy 2.0) |
| D-19 | Implement from the papers, never from the GPL R code. The R package is a reference for numbers only | the MIT licence; `software_landscape.md` licence analysis | port the R code under GPL |
| D-20 | Kernel arithmetic is row-independent for a target evaluated point by point: `np.einsum` without optimisation or elementwise operations, with precomputed inverse Cholesky factors (R-KER-6). For a vectorized target, products of a batch with a factor are BLAS's (amended 2026-11-14, DECISIONS #189, Josh's ruling on #83) | BLAS-backed products gave a row different bits in a batch of one (9 to 44 of 45 rows; design review D-R4); `einsum` never did. Measured cost at 256 lanes: 18 µs against 4 µs for `@` at $d = 10$, 645 against 104 µs at $d = 100$. For a vectorized target, BLAS made whole runs of 256 replicates at $d = 200$ take 2.11 times less processor time with RandomWalk, whose pairs all ran to the iteration cap, and 3.41 times less with MALA, medians of 7 interleaved rounds (`notes/experiments/i83_blas_products.out`). What is given up: vectorized targets whose rows are computed independently, the built-in examples among them, were bitwise invariant across layouts and no longer are, which the ruling accepts for the speed; there a difference of rounding moved 17 of 64 of HMC's meeting times at $d = 2$ between batches of 1 and 64 | BLAS products for every target, with bitwise invariance weakened to a statistical guarantee; `np.matvec` (row-independent except for transposed views with strided rows), declined in the ruling |
| D-21 | Explicit `k`, `lag` or `m` are kept; with `k` given, `lag = k` and `m = 10k` without a pilot | one rule for every mix of explicit and `"auto"` values (design review D-R25) | `"auto"` all or nothing |
| D-22 | An interrupted run returns every started replicate, labelled consistent but not exactly unbiased; completing the requested $R$ restores exactness | the started set is a prefix whose length depends on the costs, a ratio estimator (design review D-R3: z = −12.9 with one lane); the census report wanted no estimate unless a valid rule applies | no estimate after an interrupt; GH per-lane estimates |
| D-23 | The meeting-time pilot is capped at $10^5$ iterations; capped pairs sort last, and a censored $\hat q_\beta$ raises | an uncapped pilot can hang `sample()` with no message on a target where the coupling never meets (design review D-R7); a fixed cap keeps each pilot replicate a function of its own stream | a cap from running quantiles (depends on completion order, so on the batch layout); no cap |
| D-24 | HMC: trajectory length $\epsilon\,n \approx 1$ (Heng & Jacob), and a whitened meeting component $\sigma^2\Sigma$ | length $\pi/2$ fails to contract at whitened frequency 2 (design review D-R12); whitening makes the meeting step invariant to coordinate scales | length $\pi/2$ (the first draft); $\sigma^2 I$ as published |
| D-25 | Default IMH proposal: Student-$t_5$ at the pilot mean with the pilot covariance as scale matrix | inflates the covariance by $5/3$ against pilot covariances that understate the tails; bounded weights keep meeting times geometric (design review D-R27) | scale matrix $\Sigma (\nu - 2)/\nu$ (matching the covariance) |
| D-26 | A `Generator` passed as `rng` gives the root seed of four integers drawn from it | the run is then a function of the generator's state, with one code path; spawning from its seed sequence depended on a spawn counter that is not part of the state (M0 simplification review; design review D-R22) | spawn a child of the generator's seed sequence (the M0 code), which leaves the generator's stream untouched |
| D-27 | Pools that telescopic creates ship the target with `cloudpickle` when it is installed (the `parallel` extra) | Python 3.14 made forkserver the Linux default, so a `log_prob` defined in a notebook no longer pickles (design review D-R25) | standard pickling only; forcing the fork start method (unsafe with threads) |

**Open questions (they do not block v0.1):**
1. The licence: MIT by default.
2. When to make the repository public. JOSS asks for about six months of public history.
3. Whether to pursue the unpublished experiments (coupled ensemble pilots, elliptical slice, NUTS) as papers before they enter the package.

**Research questions no source answers** (the census conclusion). `telescopic` will answer them with its own evidence:
1. How many replicates make an interval trustworthy when tails may be heavy?
2. Which warning thresholds separate safe runs from misleading ones? (M9 calibrates them.)
3. How can valid intervals be given for quantiles of a signed measure?

---

## Appendix A: evidence behind the defaults

| ID | Experiment | Result |
|---|---|---|
| E01 (`notes/experiments/e01_lag_recipe.py`) | RWMH, reflection-maximal coupling, $\mathcal N(0, I_d)$ from $\pi_0 = \mathcal N(3, I_d)$. $k$ = the floor of NumPy's linearly interpolated $q_{0.99}(\tau - 1)$ from a 2000-replicate pilot, $m = 10k$, $L \in \{1, k\}$, 4000 replicates | both lags unbiased ($\lvert z\rvert < 1$). $L = k$: inefficiency 36.6 vs 38.8 at $d = 10$ and 8.4 vs 8.6 at $d = 2$, for 1–2% more cost. The bias correction is non-zero in 1–4% of replicates |
| Kickoff prototype (`notes/LOG.md`, 2026-10-23) | Same coupling, stationary start, step $2.38/\sqrt d$ | mean $\tau$ = 3.8, 5.7, 13.4, 32.1, 83.2, 256.9 at $d$ = 1, 2, 5, 10, 20, 50 |
| E-R1 (`mh_couplings.md` §2, §3) | Census reproductions | reflection-maximal $\bar\tau$ = 32.3 at $d = 10$ (O'Leary 2021: 30); independent residuals 274 (279). Reflection grows about as $d^{1.3}$ to $d = 400$ |
| E-R2 (`validation_benchmarks.md` Q1) | A coupling that recomputes $Y$ on the meeting branch | met 0.2% of the time instead of 94%; marginal tests still passed; only a binomial test of the meeting frequency caught it |
| E-R3 (`advanced_couplings.md` §5) | emcee-style stretch and DE ensembles with shared random numbers, plus a maximal-coupling step | no contraction; 0 meetings in 50,000 iterations at $d$ = 1 to 10. Coupled single-chain RWMH met with median τ = 32 at $d = 5$ |
| E-R4 (`parallel_engineering.md`) | Budget policies on coupled RWMH | pooled completion within a deadline biased (z = +165 with 64 lanes, +211 with 1024); "first $R$ completed" z = 221; fixed $R$ and per-lane GH unbiased |
| DR (`notes/reviews/design-review.md`) | Checks of the first draft by an independent reviewer | TV bound at $k$ 0.019 ($d = 10$) and 0.029 ($d = 30$) with $\beta = 0.99$; $k$ from 100-replicate pilots varies ±20%; interrupt bias z = −12.9 with one lane, undetectable with 16 lanes or more; batched `@` changes a row's bits in a batch of one, `einsum` does not |

## Appendix B: key references

- Glynn & Rhee 2014, J. Appl. Probab. 51A:377–389.
- Jacob, O'Leary & Atchadé 2020, JRSSB 82(3):543–600, with discussion.
- Atchadé & Jacob 2024, "Unbiased Markov chain Monte Carlo: what, why, and how", arXiv:2406.06851 (Handbook of MCMC, 2nd ed.).
- Biswas, Jacob & Vanetti 2019, NeurIPS.
- Heng & Jacob 2019, Biometrika 106(2):287–302.
- O'Leary, Wang & Jacob 2021, AISTATS; O'Leary & Wang 2024, AIHP; O'Leary 2021, arXiv:2102.01790.
- Oh & Berger 1993, JASA 88(422):450–456; Ardia, Hoogerheide & van Dijk 2009, J. Stat. Softw. 29(3).
- Byrd, Lu, Nocedal & Zhu 1995, SIAM J. Sci. Comput. 16(5):1190–1208 (L-BFGS-B).
- Papp & Sherlock 2025, JRSSB 87(3):772–795.
- Papaspiliopoulos, Roberts & Sköld 2007, Statist. Sci. 22(1):59–73; Parno & Marzouk 2018, SIAM/ASA JUQ 6(2):645–682; Hoffman et al. 2019, arXiv:1903.03704.
- Biswas, Bhattacharya, Jacob & Johndrow 2022, JRSSB.
- Douc, Jacob, Lee & Vats, arXiv:2206.05691.
- Middleton, Deligiannidis, Doucet & Jacob 2020, EJS 14(2):2842–2891.
- Craiu & Meng 2022, Statistica Sinica 32.
- Glynn & Heidelberger 1990, Oper. Res. 38(5):801–814; 1991, ACM TOMACS 1(1):3–23.
- Bou-Rabee, Eberle & Zimmer 2020, Ann. Appl. Probab. 30(3):1209–1250.
- Corenflos & Särkkä 2022, arXiv:2201.09585.
- Andrieu & Thoms 2008, Stat. Comput. 18:343–373; Haario, Saksman & Tamminen 2001, Bernoulli 7(2):223–242.
- Vehtari et al. 2021, Bayesian Analysis 16(2):667–718.
