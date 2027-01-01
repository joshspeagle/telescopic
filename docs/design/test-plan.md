# telescopic: test plan (v0.1)

This plan turns the requirements of [`spec.md`](spec.md) into tests. Paths under `notes/` refer to the repository at commit 46da27f, the last that tracks it. It has three goals:

1. Every public behaviour is covered by a fast, deterministic test.
2. Every coupling and every estimator is shown to be correct against exact references, not only by statistical agreement.
3. The documentation and tutorials stay executable.

Most estimator bugs cannot be caught statistically. In the census, an off-by-one in the bias-correction weights shifted the estimate by 0.0025 standard deviations; detecting it at 5σ would take about 4 million replicates (`research_notes/.../validation_benchmarks.md`, Q2). The deterministic tier therefore carries correctness, and the statistical tier confirms it end to end.

## 1. Principles

- **Deterministic.** Every random test passes a fixed seed through `rng`, and seeds are never chosen to make a test pass.
- **One tolerance rule, sequential escalation**, for every test that asserts a $z$-score:
  - pass if $|z| \le 4$;
  - if $4 < |z| \le 6$, rerun once with 4× the replicates and a seed derived from the first, and pass if and only if the rerun gives $|z| \le 4$;
  - fail if $|z| > 6$.

  Heavy tails make a plain 4σ or 5σ rule unreliable: the census measured $\mathbb P(|z| > 4) = 0.005$ at $R = 5000$, about 80× the Gaussian rate. Tests of p-values (KS, binomial) use a fixed threshold that keeps each module's family-wise false-positive rate below about $10^{-3}$.
- **Exact references first.** In order of preference:
  1. draw-for-draw oracles with injected random numbers;
  2. closed forms (Gaussian total-variation distances, meeting probabilities);
  3. finite-state computations;
  4. statistical comparisons.
- **Two tiers.**
  - The default `pytest` runs the fast tier in under 3 minutes (#250).
  - `pytest -m slow` runs the statistical tier: unbiasedness at scale, coverage, total-variation bounds and calibration of the warnings.
- **Warnings are errors** (`filterwarnings = error` in `pyproject.toml`). Tests that expect a warning use `pytest.warns`.
- **Test names** are sentences that state the behaviour. Requirement and decision IDs are cited where they apply in test docstrings and in code comments beside the code they trace, never in the package's docstrings, which the API reference renders for users.
- **A test earns its place** by catching a plausible bug that no other test catches (`CLAUDE.md`).

## 2. Test inventory

### 2.1 `tests/test_random.py` (R-EXEC-1, R-EXEC-2)

- `root_seed` accepts `None`, an integer, a `SeedSequence` and a `Generator`. The same integer gives the same streams, and different namespaces give different streams.
- `replicate_generator(root, ns, i)` equals the generator built from `SeedSequence(root.entropy, spawn_key=root.spawn_key + (T, ns, i))`, with the branch `T` of spec §6.1.
- `Streams`/`Draws` (Hypothesis, over random sequences of requests from random subsets of lanes, with lanes reassigned in between): every row of every request equals the next numbers of its replicate's two child generators (§6.1), whatever the buffer width, the other lanes' requests and the order of lanes. `subset` keeps the row-to-lane mapping.
- `fixed_draws` replays its arrays in order and raises once a row's numbers run out.

### 2.2 `tests/test_couplings.py` (R-CPL-1–3)

**Reflection-maximal**
- **Oracle:** with injected normals and uniforms, `reflection_maximal` equals an independent NumPy reference at `atol=1e-12`. Uniforms are chosen on both sides of the meeting threshold so both branches run.
- **Algebra (Hypothesis):**
  - the reflection is an involution and preserves norms;
  - `identical` holds if and only if the outputs are bitwise equal;
  - $\delta = 0$ always gives `identical`, without a warning.
- **Meeting probability:** a binomial test of the frequency of bitwise-equal outputs (not of the `identical` flag, which a recomputing coupling still sets correctly) against $2\Phi(-\lVert\delta\rVert/2)$. Use $n = 2\times10^5$ per case for three distances in $d = 1, 3, 10$, with a dense $\Sigma$. This is the test that catches a coupling that recomputes $Y$ (spec Appendix A, E-R2).
- **Marginal law:** $Y$'s whitened coordinates are $\mathcal N(0, I)$ (one-sample KS per coordinate, and KS of $\lVert\cdot\rVert^2$ against $\chi^2_d$, Bonferroni-corrected). The same holds for $X$.

**Rejection maximal**
- **Oracle:**
  - a draw-for-draw reference for $\eta = 1$ and $\eta < 1$;
  - from $p = q$, the output is `identical` for $\eta = 1$;
  - the draw count follows the algorithm.
- **Statistics, for Gaussians with unequal means and variances:**
  - the meeting frequency equals $\int\min(\eta p, q)$ (binomial test);
  - both marginals are exact (one-sample KS);
  - the mean draw count is 2.

**Discrete maximal**
- The joint frequencies of the outputs match the exact joint table (diagonal $\min(p_i, q_i)$, off-diagonal the product of the normalised residuals times $\mathrm{TV}$), computed independently in the test, by a chi-square test.
- Log-space inputs with very peaked probabilities do not underflow.
- A uniform of 0 never draws a category of zero weight.

### 2.3 `tests/test_target.py`, `tests/test_initial.py`, `tests/test_gradient_check.py` (R-INPUT-1, R-INPUT-2, R-INPUT-3)

**Target**
- **Batching:** a vectorised and a point-by-point target agree.
- **Invalid values:**
  - NaN or `+inf` raises `ValueError` naming the point;
  - `-inf` passes through.
- **Wrappers:** `args` and `kwargs` are forwarded. Counters count evaluations. Input arrays are never modified.
- **Gradients:** `log_prob_and_grad` without a gradient raises. A gradient that is not finite in one coordinate, where the log-density is finite, is zero in every coordinate and counted once.

**Gradient check** (`tests/test_gradient_check.py`; its use by the sampler in `tests/test_sampler.py`; R-INPUT-3)
- Silent on a correct gradient, of a Gaussian and of a sum of cosines, whose differences carry a truncation error, at five seeds; silent on a constant log-density with a zero gradient, whose gaps and tolerances are 0; one `InputWarning` with the size of the disagreement and the draw, numbered from 1, on a wrong sign, a factor of 2 and a missing term; a float32 log-density with a wrong sign in one coordinate warns.
- The tolerance where one term dominates, against its formula: 640 units in the last place of a float32 gradient of a linear log-density in $d = 1$, and of a float32 linear log-density offset by 1,000, from a start on three points.
- Directions: a point start off any boundary is compared on 8 lines, silent with the right sign and warning with the wrong one; an empirical start with repeated rows compares along the range of its draws; a start far narrower than its distance from 0 is compared on every line.
- 40 + 8 evaluations at $d = 5$ and $d = 1{,}000$; 48 + 16 for a float32 or complex64 log-density, and 88 + 24 for one whose dtype narrows after the first draw; a float32 gradient of a float64 log-density is silent at 8 more gradients.
- Draws of zero density are skipped, and the record numbers the compared lines by their draws in the check's stream; a check that compares no line warns, naming steps that round away in a float32 log-density as one cause; the ratio is infinite for a gap above a tolerance of 0.
- An error inside it keeps its type and message, the package's own complaints about a function's output included, with a note that names the check; the check installs no warning filter, and a warning of the user's functions inside it is heard.
- The sampler runs it for a gradient kernel, a mixture with one and point by point, with `args` and `kwargs`, not for a random walk, and not with `check_grad=False`, which saves its evaluations and is validated as a flag; results are bitwise identical with and without it for MALA and HMC, tuned and given, and `sample` passes `check_grad` on, at 40 + 8 evaluations more with the check.

**Initial distributions**
- **Each input form:**
  - callables, SciPy frozen distributions and point arrays all give draws of shape `(d,)`;
  - point arrays are sampled uniformly over their rows (chi-square test on row counts).
- **Validation:**
  - wrong shapes or non-finite draws raise, and so does a `Uniform` box with `low` equal to `high` in one coordinate;
  - a draw with $\log\pi = -\infty$ emits `InputWarning`.

### 2.4 `tests/test_kernels.py` (R-KER-*)

Each kernel ($\times$ each coupling it offers) gets the same suite, via a parametrised fixture:

1. **Oracle draw-for-draw:** with `fixed_draws`, `step` and each marginal of `coupled_step` equal an independent NumPy reference kernel at `atol=1e-12`.
   - Pairs are far apart, close, and equal.
   - Uniforms are chosen to exercise both acceptance and rejection.
   - For mixtures, both components are exercised.
2. **Marginal preservation:** from fixed pairs (equal; $0.1\sigma$ apart; $3\sigma$ apart), the empirical law of each marginal after one coupled step equals the exact one-step law. For RWMH, MALA and IMH on a Gaussian target this is:
   - a binomial test of the probability of staying;
   - a KS test of moved values against the normalised $q(x' \mid x)\,\alpha(x, x')$, by one-dimensional quadrature, in $d = 1$ only.

   Moved values are accepted proposals, whose law is not Gaussian, and the stay probability in $d > 1$ is a $d$-dimensional integral. So for $d > 1$ each coupled marginal is compared with `step` from the same state by two-sample tests: a two-proportion test of the stay frequency, and KS tests of the moved values on random projections and on the norm, with a larger $n$ (design review D-R8). One-sample tests against the exact law are about 10× more sample-efficient than two-sample tests (census). These tests run with $n = 2\times10^4$ in the fast tier. A slow tier at $2\times10^5$ was struck (DECISIONS #124): the statistical audit (#84) compared coupled steps with `step` at up to $2\times10^6$ pairs, and the fast tier's size already sets its tolerances.
3. **Faithfulness:** from equal states, 100 coupled steps keep the states bitwise equal, with equal log-densities and gradients.
4. **Batch invariance (R-KER-6):** for a target evaluated point by point, a step and a coupled step on a batch of 1 equal the same rows in a batch of 16, bitwise, at $d \ge 5$ with a dense $\Sigma$. For a vectorized target, the rows of batches of 1 agree with the batch of 16 within a bound derived for each kernel and output from the products it chains and the norms of their factors; a whole run with a dense $\Sigma$ repeats bitwise with the same seed and lanes; a spy on the products that go through `_linalg.matvec` checks that each kernel and the tuning pilot compute them by BLAS exactly for a vectorized target, and `MultivariateT` never; and equal HMC chains stay equal, with their log-densities and gradients, under a stand-in product that rounds the odd rows of each call differently, and on the real BLAS at $d = 33$, a case that bites only where BLAS gives equal rows of one call different bits, as OpenBLAS 0.3.34 did with its SkylakeX and Nehalem kernels and not with its Haswell (also used for Zen) or Sandybridge kernels.
5. **Finite-state exactness** (in `tests/test_couplings.py`): `discrete_maximal` couples the rows of a transition matrix $P$ on 4 states, all 16 pairs of states in one batch. The empirical coupled transitions match the exact coupled transition matrix, computed independently in the test, whose marginals equal $P$'s rows and whose diagonal is absorbing.

Kernel-specific tests:
- **RWMH:**
  - struck (DECISIONS #124): the comparison of `"reflection"` and `"maximal"` meeting times at $d = 10$ (O'Leary 2021 Table 1: about 30 vs 279 mean meeting time) measures efficiency, not correctness, and belongs to the benchmark suite (#90);
  - draws per step as documented;
  - identical coupled proposals cost one evaluation of the target.
- **MALA:** the acceptance ratio includes both proposal densities. Checked against a reference for a non-Gaussian target, where omitting the reverse term changes the answer.
- **TamedMALA:** draw for draw against an independent reference of the tamed proposal and ratio on a non-Gaussian target, for the step and the coupled step; it runs the kernel contracts of `test_kernels.py`; the shared draw, support and pickling tests include it; the tamed drift is bounded by $1/\alpha$ and stays finite where the raw drift overflows; tuning keeps `alpha`.
- **HMC:**
  - trajectories equal an independent leapfrog implementation draw for draw, and on $\mathcal N(0, 1)$, where the leapfrog map is linear, each chain's one-step law matches the exact one, which holds only for a reversible, volume-preserving integrator with the right acceptance;
  - shared momentum contracts two chains on a Gaussian;
  - the meeting component meets with the probability of §5.2;
  - a trajectory that reaches a log-density of $-\infty$ stops there: it does not evaluate the target again and is rejected, even where a later leap returns to the support;
  - a common uniform chooses the same component for both chains.
- **IMH:** both chains propose the same point, and the pair meets when both accept.
- **Gibbs:**
  - `"maximal"` couplings of conditionals have exact marginals (KS against the conditional's CDF), and meet at the rate $\int\min(\eta p, q)$ (binomial test);
  - `"crn"` uses a common uniform through `ppf`, and otherwise draws each chain from its own conditional with generators in the same state, built from a child of the row's generator, whose own stream does not move; each chain keeps its conditional's law for blocks of SciPy's multivariate normal, t, Dirichlet, Wishart and gamma laws and for a class of the user's own that is not normal (`check_coupling` and a KS test), and equal conditionals give equal draws;
  - `"two-scale"` switches at the threshold, and requires one;
  - when the coordinates outside a block are equal, both chains receive the same draw, so equal states stay equal with $\eta < 1$.
- **Mixture:** the component frequencies match the weights, which are normalized when they do not sum to 1. Component choice does not depend on the states (structural test with `fixed_draws`).
- **Draw counts (R-KER-5):** each kernel consumes the random numbers it documents, checked with `fixed_draws` arrays of exactly that size.

### 2.4a `tests/test_mixture_proposal.py`, `tests/test_modes.py` (R-KER-IMH, §5.6)

- `MixtureStudentT`: marginals and faithfulness of its coupled step (`check_coupling`), its normalized `log_density` against SciPy, and `rvs` against the exact weights, means and covariances, with tolerances from the Monte Carlo error.
- `laplace_covariance`: exact for a Gaussian at any scale, the exact curvature of a Student-$t$ mode, and `ValueError` for a flat, an indefinite or a zeroed Hessian.
- `find_modes`: the mode and covariance of a Gaussian; ranking by Laplace mass, not height; a narrow mode beside a wide one, whichever is found first; separation in units of width; convergence whatever the units or the constant of $\log\pi$; the warnings for optima that are not modes and for modes beyond `max_modes`; and starts drawn from the tuning stream of chain 0.

### 2.4b `tests/test_warps.py`, `tests/test_sampler.py` (R-KER-BOX)

- **Map:** `BoxWarp` with every kind of coordinate round-trips $u \to x \to u$ from points up to 15 standard deviations out; its log-Jacobian matches the closed form there and finite differences nearer in, and its pulled-back gradient matches finite differences.
- **Precision:** `x_to_u` is exact far from a single bound, and a two-bound coordinate near its upper bound keeps that bound's precision.
- **Edges:** a point whose $x$ rounds onto either end of every kind of coordinate has a log-Jacobian of `-inf`; `x_to_u` raises outside the open box at each end; invalid, empty and overflowing bounds raise, naming the argument; a `Pullback` of a mixture with a Gibbs component raises.
- **Coupling:** `check_coupling` passes for RandomWalk, MALA and HMC through the box.
- **Sampler:** `lower` and `upper` wrap the kernel, broadcast a scalar, leave a kernel already wrapped in the same box unchanged, and raise for a wrong shape, a non-number, `lower >= upper`, a mixture with a Gibbs component, a kernel holding another Pullback, an initial draw below or above the bounds and an `Empirical` point on or outside them.
- **Unbiased (slow):** RandomWalk, MALA and HMC with declared bounds estimate the means and second moments of a product of Gamma(1.5), $2 - $Gamma(2) and Beta(2, 5) under the tolerance rule.

### 2.4c `tests/test_warps.py` (R-KER-WARP, the Gaussian block warp, #268)

- **Map:** `GaussianBlockWarp` round-trips $u \to x \to u$ to within $r\,\epsilon\,\operatorname{cond}(L)(1 + \lVert u_R\rVert)$ in the block and $10^{-13}$ in the driver, on the exact nodes of `normal_means(10)` and on random nodes, and from the driver's values in a bin whose knot slopes differ by $10^{13}$; its log-Jacobian and pulled-back score match finite differences inside the grid, at a knot and in both kinds of tail; the tail turns exponential past $b/\sqrt c = 100$; the private fused paths equal its public methods bit for bit, and a row's map and score do not depend on its batch; it pickles as its constructor's arguments, `block` included; invalid inputs raise naming the argument, and inputs are not modified. A sparse factor, in the arrow order of `normal_means(10)` and in a pattern of three levels sorted by column but not by row, gives the map of the same factor filled with $10^{-300}$, which takes the dense path, to $10^{-12}$; batch independence holds for dense factors and for sparse ones in two and three levels.
- **Exact:** from the exact nodes of `normal_means(10)` the residual $\log\tilde\pi - \log\varphi$ is constant to $10^{-4}$ and $G$ equals the exact quantile map of the marginal to $10^{-5}$; on the funnel's nodes the tails are Gaussian with $c = 1/9$, and on `normal_means(10)`'s left the tail is exponential.
- **Detector:** recovers the driver, modes and whitened factors of `normal_means(10)` and of the funnel to $10^{-6}$, in the block's order, with the 8 entries of `normal_means(10)`'s arrow and none for the funnel; minimum degree orders an arrow without fill and fills a cycle, and the pattern covers the factor of a cycle and keeps a correlation of $10^{-4}$; the grid refuses a node whose entries outside the pattern exceed $10^{-2}$ whitened, at precisions of scale 1 and $10^{-6}$, keeps the increasing order when the reordered start nodes fail, refines each cell once where the fields are cubic, and grows dense factors where an exact Gaussian target's precision leaves the start pattern; finds nothing on the banana, a Gaussian, a Student-$t$ and the logistic regression, with the reason, and on the first two without the $(d+1)^2$ Hessian test; leaves a coordinate with a quartic term of $10^{-3}$ out of the block; takes the driver out of a block of every coordinate; refuses a driver whose spread float64 cannot resolve, and a warp whose fitted marginal puts more than $10^{-6}$ of the driver's mass beyond its refined cells (a scale prior $\propto \tau^{-0.9}$ on `normal_means(10)`), with a `ConvergenceWarning` whose reason says the detector cannot check the block past the grid's end, and the grid's marginal of $\log\tau$ at $p = (0.25, 0.5)$, within 0.002 of the exact marginal by quadrature, while a grid that a support boundary ends ($s > 0$ with a positive density at 0) gets no such clause; ends its grid where float64 stops resolving the block, with every node's log marginal right to $10^{-2}$ nats, on funnels with $\sigma = 20$, a correlated one whose points reach $v = -46$ and a separable one centered at 100; accepts blocks whose mean moves by $3v$ with $\sigma = 3$ and by $0.1v$ with $\sigma = 8$, with the same bound on every node's log marginal; names float64 as the cause where one step shrinks the block past its resolution, and warns when it ends a grid whose log marginal still rises; judges each coordinate by its own values; keeps the nodes of both modes of a bimodal driver, and refuses it; refuses a second mode that only the spike check sees, past the grid, narrower than the probes' spacing or past the points' range alone, and grows to one whose flank the points reach; accepts a non-centered model from points 3, 10 and 20 times too wide in the driver; never probes from a node too narrow to invert (a Student-$t_3$ prior on the funnel's $v$); extends a slow left tail on `normal_means(32)` by 30 nats; rejects a target whose driver marginal has a bump past the grid as a spike at that end, and still returns the warp's marginal of the driver, $\mathcal N(0, 1)$ to $10^{-6}$ in probability at $p = (0.05, 0.25, 0.5)$; the grid's marginal is exact to $10^{-12}$ on piecewise linear log densities, Laplace and one with a cell of zero slope, past both ends of the nodes, leaves out quantiles outside the refined cells, and is `None` with none inside or with an end cell that does not fall outward; is deterministic under its seed; on the warp found for `normal_means(10)`, the residual across the cells next to the left end knot stays within 0.1 nat of its median; validates its inputs.
- **Pullback:** the step matches the direct $u$-space oracle, `check_coupling` passes for RandomWalk, MALA, Independence and their mixture from inside the grid and from 1 and 2 units past its last knot, equal states stay equal, and a row's transition does not depend on its batch, through the funnel's block warp.
- **Unbiased (slow):** the automatic mode through the detected warp on `normal_means(10)`, in 2.9b.

### 2.4d `tests/test_laplace_warp.py` (R-KER-WARP, the Laplace block warp, #271, #272)

- **Map:** on random node values with rotated axes, for 1 to 4 drivers, with dense and sparse factors and a permuted block, `LaplaceBlockWarp` inverts to $10^{-11}$, its log-Jacobian and score pass `check_warp`, its private fused paths equal its public methods, and a row does not depend on its batch or on the pieces in which the splines are evaluated; a row with a NaN or an infinite coordinate gets a density of 0 and leaves the others unchanged; from $u_D = -8$ to 8 the map is monotone and inverts, and at $\pm 20$ it still inverts to $10^{-6}$; it pickles as its constructor's arguments; with 4 drivers its bits do not depend on the number of BLAS threads; invalid arguments raise naming them.
- **Marginal:** from exact nodes of the funnel, $G$ is $u_D \mapsto 3 u_D$ to $2 \times 10^{-3}$ in $u_D$ over $[-3, 3]$, and the pulled-back density does not depend on $u_R$ given $u_D$, to $10^{-9}$ but for its Gaussian; from exact nodes of a normal random-effects model with 1, 2 and 3 scales, independence Metropolis–Hastings with $\mathcal N(0, I)$ accepts at least 95% and the mean importance weight is the evidence, by quadrature, within 4 standard errors. Through the warp that the detector finds for the banana, the log density less that of $\mathcal N(0, I)$ varies by at most 0.1 over $u_D \in [-4, 4]$, and by at most 0.4 along one driver of an exact fit with 1 to 4 drivers. Past the grid the log of $q$ differs from its value on the face as that of a $t_3$ does, to 0.02. A log marginal more than 40 below the largest gives the same map as one 40 below. `_weigh` gives the effective share, the acceptance and the mass of known weights, with zeros, NaN and values that overflow; `_better` prefers the larger share unless one fit finds more than $e$ times the mass of the other.
- **Detector:** it finds the scale of the seeds data's logistic model from starts of width 2 and 0.05 and both scales of the random-effects model, with the evidence of the latter; where one scale sets the width of another the share is at least 0.95; it refuses, with the reason, #274's target, whose scale has a left tail out of reach, a scale with a second mode 12 units away, two scales with a second mode off the grid's axes, two scales on a curved ridge, a block with two modes, a double exponential, one dimension and points without spread; its fit does not depend on the units of a coordinate; it sets to 0 the entries of the factors that are rounding at every node, whatever the units; it refuses a grid that would not fit in memory or that has fewer than 3 nodes in the marginal's mass; the mode of a block with two nearly collinear coordinates is found from any of 32 points; it never evaluates the target at no points, with starts far off the grid; it is deterministic under its seed and names invalid points.
- **Warm-up:** its chains reach the bulk of a Gaussian with standard deviations of 0.01 to 100 from up to 3000 of them away, with one chain that cannot move, and are deterministic; they go on past 320 iterations on a rotated Gaussian with scales 1,000 apart, to within 5 of its median log-density, and not with scales 10 apart; from their states `_laplace_block_from_draws` finds the scales of random-effects models of one, two, three and four, and how many there are, and the three scales of a centered two-way model where rounding ends the grid of one with $10^{-3}$ of the mass past it. A chain that the density holds is left out with a note, and one that wanders where the gradient overflows with a warning too.
- **Automatic mode:** `warped_laplace` on the logistic model, with its kernel and start, whose pairs all meet; no search where a mode's Gaussian fits, with several modes or with modes given; a note where the block fits poorly, as on $e^{-\lvert x\rvert^4}$; a log-density that is NaN far out does not end the tuning, nor does one that raises at a probe.
- **Decision rules,** with a given warp and given fits: the block's warp is used from an effective share above 0.2 and above that of the mode's Gaussian, and not when it shows less mass than that Gaussian by a factor of more than $e$, or $e^3$ where the Gaussian's share is at most 0.2; the proposal is $\mathcal N(0, I)$ or the $t_5$, whichever is the target; the detector gets the points where the mode search ended, at a mode or at none; a block found is used after a search that found no mode, with a note and no warning.
- **After the warm-up:** on the model of four scales `warped_laplace`, whose pairs all meet; a warp whose draws are accepted at 0.2 is used, with the center and the variances that the report gives, and `pilot`, with a note of the reason, where the pairs of its kernel meet soon, within 200 steps and 200 gradients of each chain, where the draws are accepted at 0.19, where there is no block and where the search raises. A block with an effective share of 0.6 is used without a refit, even if the pilot's pairs meet soon. The refit is kept for a target that is narrower than $\mathcal N(0, I)$ and off center in $u$, and not for $\mathcal N(0, I)$ itself. A pilot caught in a spike with 0.1% of the mass is left out, and one whose fit is right is kept though a single draw makes the first proposal's mass look $e^5$ times larger. With a share of 0.4 a tenth of the steps are HMC without the warp and with 0.6 none: through a warp that squeezes a tail 1,000 times, fewer than 0.15 of the chains started there are left after 100 steps with them, and more than half without.
- **Without a warp:** on $e^{-\lvert x\rvert^4}$ the kernel has trajectories of two lengths, MALA and an independence proposal, with the covariance and the 32 chains of the report; on a correlated Gaussian in 30 dimensions its trajectories and MALA are accepted at 0.95 and 0.9 to within 0.03, and with trajectories of at most 2 leapfrog steps it is MALA and the proposal, with a note; the covariance fits a rotated quartic density with scales of 1 to 10,000.
- **Slow:** through the automatic mode, under the tolerance rule: the means of the intercept, the log scale and an effect of the logistic model against quadrature over the intercept and the scale, with each effect integrated on its own, and those of the mean, both log scales and an effect of the model of two scales against quadrature over the scales.

### 2.5 `tests/test_estimators.py` (R-EST-4–8)

**Algebraic identities (Hypothesis).** Paths are synthetic: random arrays $X_{0..T}$ and $Y_{0..T-L}$ with a forced meeting time $\tau$, and random $0 \le k \le m$, $L \ge 1$, `thin` $\ge 1$. On them:
- The weighted sum of §3.2 equals the definitional average of $H_l$ over the averaging set, to `1e-12`. This is the main guard against weight and index bugs.
- The weights of the signed measure sum to 1, and $\hat\pi(h)$ equals $H$ for several $h$ (in 2.6, on recorded paths).
- The cost equals $L + 2(\tau - L) + \max(0, m - \tau)$ (in 2.6).

**Derived estimators**
- `unbiased_covariance` matches the U-statistic $\frac{1}{R(R-1)}\sum_{r \ne s} a_r a_s^\top$ form exactly, which is unbiased by construction, and is exactly symmetric for a second-moment matrix that is not.
- `weighted_quantile`:
  - reproduces NumPy's inverted-CDF quantiles for positive integer weights, through repeated values (NumPy's `weights=` needs NumPy 2.0, newer than the oldest supported stack);
  - is monotone in $q$;
  - returns finite answers for non-monotone signed CDFs.
- Histograms (M4, through `per_replicate` of bin indicators) use half-open bins with a closed last bin, as `numpy.histogram` does, and their bin masses sum to the total weight inside the range.

**Exact expectation.**
- Fast tier: with $\mathbb E\,h(X_t) = a_t$ converging geometrically, $|S|^{-1}\sum_{l\in S} a_l + \sum_t c_t (a_t - a_{t-L})$, computed with the package's `correction_coefficients`, equals $\lim a_t$ to $10^{-12}$ for random $(k, m, L, \text{thin})$. Since a faithful coupling's marginals give exactly this expectation, this is the unbiasedness of the weights, checked against the truth rather than a reference. (A 4-state chain is one such sequence; the recursion on its joint law adds nothing.)
- Slow tier: the engine's average over $10^6$ replicates matches it (sequential escalation).

### 2.6 `tests/test_engine.py` (R-EST-1–3, R-EST-7, R-EXEC-3, R-EXEC-4)

- **Initial states:** each replicate draws $X_0$, then $Y_0$, from its own stream, so that replicates are independent. Every pair with a start outside the support is recorded in `zero_density`.
- **Estimates against recorded paths:** with `keep_paths=True`, every replicate's stored signed measure equals the one computed by a reference implementation of §3.2 from the recorded paths. Exact to `1e-12`, for random $(k, m, L, \text{thin})$.
- **Lag:** $X$ runs exactly $L$ steps alone before the first coupled step.
- **Meeting:**
  - $\tau$ is the first $t \ge L$ with $X_t = Y_{t-L}$, including $\tau = L$;
  - after the meeting only $X$ is simulated, so a kernel that would split equal states cannot affect the result;
  - the cost formula holds;
  - distances are recorded for $L \le t < \tau$.
- **Refill:** with $R > B$ lanes, every requested index is run exactly once, and per-replicate results do not depend on $B$ (1, 7, 64) for a point-by-point target, bitwise. This is the invariance contract of R-EXEC-2, extended to a kernel with variable draw counts (RWMH `"maximal"`), and to MALA and HMC in M6.
- **Censoring:**
  - with `max_iter`, unmet pairs are returned as censored with the atoms, moments and Stein terms recorded up to the cap, and `max_iter` $\le \max(L, m)$ raises;
  - a pair past the slow-pair threshold triggers the one-time `ConvergenceWarning`;
  - the monitor's `Status` names the unmet replicate that has run longest, and $-1$ when no pair is unmet.
- **Pilot mode:** `k=0, m=0, store=False` returns meeting times only.
- **Memory:** the stored atom count stays within the bound of §3.2 (R-EXEC-7).

### 2.7 `tests/test_results.py`, `tests/test_measure.py` (R-OUT-1–3)

- **Pooled estimates:** `estimate(h)` equals the mean of `measure.per_replicate(h)`, with standard error `std/√R` and a Student-$t$ interval with $R - 1$ degrees of freedom at the requested level. Vector-valued `h` works.
- **Moments:** `mean`, `cov`, `var` and `std` follow §3.4. `cov` is symmetric.
- **Quantiles:** `quantile` and `credible_interval` use the isotonic rule. With `h`, they equal `weighted_quantile` of `h` at the atoms with the pooled weights divided by $R$, with signed weights, for scalar and vector `h` and a scalar `q`.
- **Histograms:** `histogram` returns masses, standard errors and edges.
- **Repr:** `repr(result)` is the one line of stored fields of §7.1, and echoing it leaves the diagnostics uncomputed.
- **Summary:** `summary()` contains the fields of §7.3 and converts with `to_dict()`. `to_pandas()` is skipped without pandas.
- **Merging:** `merge` rejects different configurations and overlapping indices, and its output equals one run over the union of indices.
- **Censored replicates** stay in the estimates and in $R$, and are listed with meeting time `inf`. On a two-state chain whose pairs move independently, the mean of a capped run is the exact mean of the chain near the cap, from a stationary start and from a far one, and the mean over the pairs that met alone is the other number that an enumeration gives. Where a file from before schema 4 excludes them, `var`, `std` and `quantile` divide by the $R$ replicates that met. An estimate that needs more replicates than the result has raises: 2 for `mean`, `cov` and `var`, 1 for `quantile`.
- **Output shapes:** an `h` whose output is not `(n,)` or `(n, p)` raises.
- **Interrupted results** say in `summary()` that their estimates are consistent, not exactly unbiased.

### 2.7a `tests/test_control_variates.py` (R-OUT-CV)

- **Exact where it can be:** on $\mathcal N(1, I)$, $h = x$ lies in the span of the constant fields, so every adjusted replicate equals 1; under a `Pullback` with $x = e^u$ on Gamma(1.5), $h = x$ lies in the span on the $u$ scale, so every adjusted replicate equals 1.5.
- **Cross-fit:** each fold's corrections are the guarded fit on the other three folds; a fold whose training Stein terms average far from 0, or one of whose training replicates holds more than half the variance of a Stein term, is left unadjusted.
- **Jackknife:** the closed form equals refitting each fold without each replicate, on fits the guard keeps; with every fold unfitted it is the sample standard error; with no weights kept it equals the plain error exactly.
- **Guard:** the weights equal the least-squares fit exactly where a brute-force leave-one-out error beats the mean's, and 0 elsewhere or at a leverage of 1.
- **Fallbacks:** a run that evaluated `-inf` (a plain kernel, or a `Pullback` whose warp does not map onto the support), a `Pullback` below the top of the kernel, and too few replicates for a fold each warn with an `InputWarning` and return the plain estimate; `Target.n_outside_support` counts `-inf` values, and the count survives saving.
- **Errors:** a target without a gradient, a target that is not the run's, a gradient that is not finite at an atom, and a loaded result whose kernel was a `Pullback` and kept no Stein terms raise; a loaded result gives the estimate of the run itself.
- **Stored Stein terms:** the sums a kernel keeps equal those from the target's gradients, for a plain kernel and through a `Pullback`; saving, loading and merging keep them, and a file or a part without them loads or merges without them.
- **Default:** `Result.estimate`, `mean` and `summary` equal `control_variate_estimate` where it applies, without evaluating a gradient where the kernel kept the terms and evaluating once per result where it did not; they are plain without a gradient, below $\max(10d, 40)$ replicates (a density with a jump at $R = 8$), after a gradient taken as 0, with `keep` for `mean`, and where an evaluated gradient is not finite at an atom, which warns; `control_variates=False` gives the plain estimate; a result of a lambda target pickles without its target.
- **Unbiased (slow):** 200 runs of $R = 16$ on Gamma(1.5) through $x = e^u$ estimate $\mathbb E x^2 = 3.75$ with $|z| < 3.5$.
- **Default unbiased and covering (slow):** groups of $R = 64$ and $R = 1024$ replicates of one MALA run on the hyperbolic secant law through $x = u + 1$ give unbiased estimates of $\mathbb E(x-1)^2$ and $\mathbb P(x < 2)$, and cover at least $0.95 - 3.5$ binomial standard errors (at $R = 64$ for the indicator only).
- **Coverage (slow):** 4,000 groups of $R = 12$ replicates of one run on Gamma(1.5) through $x = e^u$, with $h = x^2$, cover 3.75 at least $0.95 - 3.5\sqrt{0.95 \cdot 0.05/4000}$ of the time; Student's t on the adjusted replicates alone covers 0.917 there.

### 2.7b `tests/test_line_check.py` (R-OUT-CV, §4.4a)

- **Passes:** a Gaussian, a Laplace and a Student-$t$ density with their gradients, for a kernel with and without gradients; float32 values and a log-density near $-10^{10}$, by their rounding; a Laplace density in 50 dimensions, whose kinks do not hide a step of 5%; a density truncated by `lower`; a line from 1 to $10^{-17}$ of a density that is 0 at 0.
- **Fails, and the default estimates are the plain ones:** a gradient off by 0.01, a step of 5%, a relative error of 1%, with `grad` and with `log_prob_and_grad`, and a `log_prob` that is not that of `log_prob_and_grad` for a kernel that uses `log_prob`. The run warns, also with a gradient kernel, and a filter that raises the warning leaves the check done. A step of 0.008 nats and lines that do not settle at a small cap give no warning. The gaps are those of the lines. `control_variate_estimate` warns and adjusts.
- **Lines:** the ends are draws of the initial distribution where the density is positive, each used once.
- **Other reasons:** a density of 0, a penalty or NaN between two draws, a gradient that is not finite, a start at one point, `check_grad=False`, no gradient, one in a part of the run alone, and too few replicates.
- **When:** a run too short for control variates does no check, and the first that reaches the number does the one of a run of that length; with `start` it runs at once. A resumed short run takes the Stein terms of the gradient that was checked. A check of an adopted result or plan that raises runs at the next call.
- **Quadrature:** its tolerance covers the exact integral of piecewise constant slopes with 1 to 200 jumps, from 1 and from 16 pieces; a line whose slope has a structure hidden at the points of the first pieces fails from 1 piece and passes from 16.
- **Storage:** the outcome survives saving, checkpoints, resuming and pools, a run that began without it stays without it, and a merged result needs every part to have passed. A stored pass does not cover another gradient, for a resumed run, a run that joins a checkpoint, the loaded directory and a run that reads its parts. No replicate depends on it.

### 2.7c `tests/test_configuration.py` (R-OUT-1, §7.1)

- **Words:** each entry for an automatic, a tuned and a given kernel, with settings given, tuned, derived and default; an error that the control variates increase.
- **Storage:** saving, checkpoints, resuming and merging keep the choices and the versions of the run that began it; a result without them names no chooser.
- **When:** a sampler has it once its settings are fixed; a run with progress prints it once, and a line before each check of the gradient along lines, one without prints nothing; the summary shows it before the diagnostics.

### 2.7d `tests/test_autodiff.py` (R-INPUT-1, §4.1)

- **Gradient:** a log-density in JAX and one in torch, point by point and in batches, get gradients that make the means of a Gaussian exact; each row of a padded batch gets its own.
- **None:** NumPy code in a process with JAX, a value converted to a float, a branch on values, a gradient that is not finite at a draw, a value that changes when traced, a detached tensor, a gradient that is not finite at a later one of the 64 draws, a pool whose workers may be forks, and `grad=False`; torch code that returns a number outside the support gets a gradient, and a finite number in place of a tensor has a gradient of NaN.
- **Checks:** `stop_gradient` is caught by both; an error about a start names the library and `grad=False`.
- **Pools and modes:** the function is pickled after its compilation, a pool gives the same replicates in the 64-bit mode of this process, and JAX's 64-bit mode can be turned on between two runs, also for a function compiled before. With `progress=True` one line announces the compilation.

### 2.8 `tests/test_diagnostics.py` (R-DIAG-1, R-DIAG-2)

- **TV bound:**
  - the formula equals $\sum_{j\ge1}\hat{\mathbb P}(\tau > t + jL)$ (identity on random meeting times);
  - it is reported as $\min(1, \cdot)$ with an upper confidence bound at 0;
  - with censored replicates it is at most the estimate without a cap, is reported with their count, and counts each censored pair as meeting at its cap plus 1, which a transcription of the definition checks.
- **Exact reference:** for a finite chain, the bound computed from the exact meeting-time distribution is at least the exact TV distance at every $t$.
- **W1 bound (should):** equals its definition on recorded distances.
- **Hill tail index:** with $k_h = n/10$, recovers the index of Pareto samples within $4\alpha/\sqrt{k_h}$ at $n = 10^4$ (with $k_h = \sqrt n$ the estimate is within 10% only 69% of the time; design review D-R17).
- **`check` warnings:** each fires on a synthetic result built to trigger it:
  - a censored replicate;
  - more than 25% bias corrections;
  - one replicate holding more than half the variance at $R \ge 161$, and not one holding exactly half; below $R = 161$, a share just above $160/(R + 159)$ and not one just below; with the largest share possible, none at $R = 13$ and a note at $R = 14$;
  - a tail index below 2 at $R \ge 500$;
  - disagreeing pilots;
  - an initial width above 30, for a run whose `k` is at most the pilot rule's; not at exactly 30, not for a larger `k`, and not without a pilot (DECISIONS #259).
  - an estimate of $P(x_D < q)$ beyond the cutoff of the $t$ distribution with $R - 1$ degrees of freedom from the reference marginal's $p$ (#281): fires at 4.38 standard errors at $R = 100$ and not at 3.98; not at 4.5 at $R = 10$, where four normal standard errors warned on valid runs; replicates all 0 or all 1 by the binomial bound at its 0.383 and 0.617 boundaries for $R = 20$; replicates all equal strictly between 0 and 1, and a single replicate, stay silent; on a real run, replicates that are 1 only to within rounding, about $10^{-15}$, count as all 1; a run on a shifted reference names the coordinate, the quantile and its estimate, and one on the exact reference stays silent. Elsewhere: the sampler emits it without evaluating the target (2.9), and in 2.11 it round-trips.

  `variance_share_of` names the moment and the coordinate that hold the largest variance share, the first coordinate included.

  `check(strict=True)` raises instead. None fires on a clean Gaussian run in a configuration whose computed false-alarm probability is below $10^{-3}$.

### 2.9 `tests/test_tuning.py`, `tests/test_scan_step_size.py`, `tests/test_sampler.py` (R-TUNE-*, R-API-*)

**Tuning**
- **`scan_step_size`:** each term of its score, by a scripted kernel that ignores its random numbers (an earlier meeting, a meeting at the last step, a meeting against a contraction, contraction in the metric of `cov`, the cut at acceptance 0.08 on both sides, the acceptance target); the same starts and random numbers for every candidate, and a choice independent of the candidates' order; a moderate step over extreme ones with MALA and with random-walk Metropolis; gradients evaluated for a kernel after one without; a diverging candidate ruled out; the three fallbacks, with their warning; `ValueError` for starts all of log-density $-\infty$ and for a start whose gradient is not finite; its argument and kernel checks.
- **Adaptive Metropolis:**
  - on a correlated Gaussian ($d = 5$, condition number 100), whitening by the pilot covariance brings the condition number below 4 (over 20 seeds at most 1.54; the shape, not the norm, sets the efficiency of RWMH), and the chains' $\hat R$ is below 1.1;
  - on $\mathcal N(0, I_{10})$ from $\mathcal N(3, I)$, $\hat R < 1.15$ and the smallest eigenvalue of the pilot covariance exceeds 0.4 (over 20 seeds at most 1.09 and at least 0.58; chains adapting alone at rate $t^{-0.6}$ gave 2 to 3 and 0.25);
  - $\hat R$ exceeds $\sqrt 2$ for chains started in two separated modes;
  - the acceptance rate is within 0.05 of 0.234.
- **`choose_k`:**
  - gives $k$ = the inverted-CDF $q_{0.99}(\tau - 1)$, and the sampler $L = k$ and $m = 10k$;
  - the floor $k \ge 1$ holds;
  - $\beta > 1 - 1/R_0$ raises, and so does a quantile that falls on a censored pilot pair;
  - explicit values are kept, and `lag` and `m` follow an explicit `k` without a pilot.
- **Dual averaging:** reaches its target acceptance within 0.05 on a Gaussian.
- **Frozen kernels:** tuning keeps a random walk's `scale` and `coupling`, and an independence kernel's report gives the largest importance weight over the median, recomputed from the pilot.

**`CoupledSampler`**
- `run` tunes and pilots when needed, and records the reports.
- A second `run` continues the indices; with the same seed, two runs of 50 equal one run of 100.
- Changing `k`, `m`, `lag`, `thin` or `max_iter` between runs raises.
- Pilot replicates never appear in the measure.

**API**
- `sample` accepts every documented input form.
- Unknown kernel names raise with the list of valid names. A gradient-requiring kernel without `grad` raises.
- `rng` reproducibility holds.
- `telescopic.__all__` exports what the README uses, and `__version__` is defined.
- The README example runs, extracted by a test.

### 2.9b `tests/test_auto.py` (R-TUNE-5)

- **Strategies:** each on a target built to trigger it, with its kernel and fitted start: `unimodal` on `gaussian(3)` (MALA at the exact covariance, the $t_4$ component, the start at $1.3\Sigma$) and MALA alone at $d = 9$; `multimodal` on `mixture()` from $\mathcal N(10, 1)$ with the mode at $-4$ given (the weights, the proposal over both modes, the Gaussian-mixture start); `warped_shear` on `banana()` with the Laplace block detector finding nothing, `warped_block` on `funnel(4)` and `warped_exponential` on `funnel(4)` with both block detectors finding nothing (the warp, the warmup start of 640 points); `warped_block` is kept where a Laplace fit in $u$ would fail, since it starts from covariance $I$ (#274); the notes say whether a block warp was found, and why not; `random_walk` without a gradient, which keeps $\pi_0$; no warp with `detect_warps=False`. `warped_block` runs no adaptive Metropolis pilot. With `lower = 0` on the scale of the normal means model the strategy is `warped_block`, through one `Pullback` of the composed warp, whose estimates take control variates; the composed warp agrees with finite differences.
- **Start:** on a non-centered logistic model with plate effects, with the Laplace block detector finding nothing, the Gaussian at the mode gives way to a warm-up, and at most 6 of 40 pilot pairs stay unmet at 500 steps; chains that do not move are left out with a note, and the warning appears where a chain left out sits at a density as high as one that moved, and another where no chain moves.
- **Modes:** from $\mathcal N(10, 1)$ the search misses the mode at $-4$ and the notes say a missed mode can go without a warning; a given mode next to a found one is merged with it. With the Gaussian block detector finding nothing, on a funnel beside a Gaussian of half or of 1% of the mass the strategy is `multimodal` with a funnel's warp, and the estimates of the Gaussian's mass and of the funnel's neck are right; so is the neck's where the funnel's noise has two modes. The exponential detector refuses one of two funnels. The Laplace block comes before the exponential warp. A warning says that most optimizations ended at no mode where the strategy uses one, as on a deeper funnel beside a Gaussian, and with 19 of 32 patched in, with several modes and with a shear; not at half of them, and not where the strategy uses no mode. A search that raises warns.
- **Fallbacks:** a mode search that finds no mode (the exponential density, whose maximum is on the edge of its support) goes on to `pilot` with a note, with its start and, since trajectories that cross the edge are rejected, MALA and an independence proposal, given up on before 300,000 gradients; a warp that maps a draw to a non-finite point warns and falls back to the modes; the funnel's neck, found without warps, is dropped with a warning, the mode of $e^{-x^4}$, of near-zero curvature, with one coordinate in another unit, does not pass the check of its warmup chains, and for both the automatic mode goes on to `pilot`, whose warm-up starts half of its chains from the modes given; an error in tuning the warped kernel raises; an automatic run whose pilot pairs cannot meet raises (#228); the automatic mode's default estimate of the mean of Exp(1) declared positive is within 4 standard errors (#232).
- **Determinism and resume:** the same seed chooses the same kernel and start; a loaded run resumed with `kernel="auto"` chooses the same kernel and start and continues bitwise; an automatic mode that chooses another kernel on resume warns, and one that chooses another kind of kernel raises.
- **Bounds:** the automatic mode chooses on the box's unbounded scale, its modes mapped there; given modes outside the bounds raise; the fitted start draws inside them.
- **Tuning without the pilot:** `unimodal`, where its Laplace fit passes the check, and `multimodal` run no adaptive Metropolis pilot; dual averaging starts from the first draws of the fitted start on tuning streams 0 to 3 toward MALA's acceptance, MALA carries its step size, the report holds the mode of largest mass and its covariance and leaves `acceptance`, `rhat`, `n_steps` and `initial_width` `None`, and a named kernel keeps the pilot; on 10 Gamma(3, 1) coordinates without bounds, whose Laplace start leaves the support, the step size stays of order 1. Elsewhere: `dual_averaging` raises naming a chain that accepted no proposal (2.9), and in 2.11 such a report round-trips through save and load and the checkpoint digest tells apart kernels of one report.
- **API:** `"auto"`, the default of `CoupledSampler` and `sample`, is the automatic mode, and `"rwmh"` is RWMH from $\pi_0$; the summary prints the strategy and notes; invalid arguments raise naming them; given modes need the gradient and the dimension; `Auto` in a `Mixture` and `Auto.step` raise.
- **Slow:** the mean of the first coordinate is unbiased under each gradient strategy by the tolerance rule of section 1; on `testsuite.load("mixture_narrow", d=10)` with both modes given, the strategy is `multimodal` on 20 seeds and at least 33 of the 40 intervals of `first_mean` and `left_probability` cover (the ruling of #227); on `normal_means(10)` the strategy is `warped_block` and the means of $\log\tau$ and of the first effect are unbiased by the tolerance rule.
- **Reference marginal (#281):** on `funnel(4)` the report's `marginal` is the driver at $p = (0.05, 0.25, 0.5)$, the quantiles of $\mathcal N(0, 9)$ to $10^{-10}$; on #274's target, refused for the mass beyond the refined cells, the random-walk fallback's run warns that it missed the reference; through a `Pullback`, whose inner automatic mode reports a marginal of $u$, the report has none.

### 2.10 `tests/test_parallel.py` (R-EXEC-5, R-EXEC-6)

- **Pools:** for a point-by-point target, the per-replicate results are identical across `pool=None`, a `ProcessPoolExecutor` with 1 and 2 workers, and a `.map`-only pool.
- **Chunking:** chunks cover the indices exactly once. Results come back in index order. At 100,000 replicates on 4 workers, the chunks submitted to an executor hold at most 1,024 replicates each, and with the cap lowered so that it binds, a fixed-seed run gives per-replicate results identical to a run in this process.
- **`n_workers`:** on an executor that does not report its size, with more workers than the CPUs, the meeting-time pilot and the run get one chunk per CPU without `n_workers` and one per stated worker with it; a `.map`-only pool gets waves of `n_workers`; `n_workers` replaces the size a pool reports; a fixed-seed run gives identical pilot meeting times and per-replicate results without it and with two values of it; a value that is not a positive integer, and any value with `pool=None` or an integer pool, raises with an error naming `n_workers`.
- **Interrupts:** a simulated stop returns an `interrupted` result containing every started replicate, which form a prefix of the indices; running chunks are awaited. The sampler's next run completes an interrupted one, which then equals an uninterrupted run.
- **Worker hygiene:** tasks run with BLAS pinned to one thread, and workers that telescopic creates ignore SIGINT.
- **Progress:** without tqdm, progress falls back to lines on stderr.
- **Budget mode (should; deferred beyond v0.1 with the mode, DECISIONS #22):**
  - on a toy whose estimate correlates with its cost, the per-lane GH estimator is unbiased;
  - the pooled completed-by-deadline average is biased ($|z| > 10$ in seconds), which documents why it is not offered.

### 2.11 `tests/test_io.py`, `tests/test_plotting.py`, `tests/test_examples.py`, `tests/test_testing.py`

- **IO:**
  - `save` and `load` round-trip every field, including the measure and the seed;
  - a file from a future schema version raises;
  - a file from before schema 4 leaves its censored pairs out, with the warning that says so, and a merge with it leaves out those of every part;
  - the tuning report's reference marginal round-trips bitwise, with float64 arrays, and a file without one loads `None`;
  - a `TuningReport` refuses a malformed `marginal`, naming it (in `tests/test_tuning.py`);
  - no pickle is used (`allow_pickle=False`).
- **Plotting:** every plot function runs under the Agg backend and returns its axes. It is skipped without matplotlib.
- **Examples:**
  - exact moments match independent draws from each target's generative description, and closed forms or quadrature where they exist (banana, funnel);
  - log-densities match SciPy's densities of the generative descriptions up to a constant;
  - gradients match finite differences;
  - initial distributions have the documented shape.
- **`check_coupling`:**
  - passes the built-in kernels, and in three dimensions checks every built-in coupling;
  - flags a wrong $Y$ marginal, also in a coordinate whose scale is $10^{-3}$ of another's, a coupling that reads another row's state, a coupling that recomputes $Y$ on the meeting branch, a stale cached log-density, even one off by one part in $10^6$, and a coupling that never meets.
- **`check_warp`:**
  - passes the shipped warps at draws of $\mathcal N(0, I)$ and $\mathcal N(0, 25I)$ in $u$, in up to 100 dimensions and with coordinates in units from $10^{-8}$ to $10^8$, and a warp whose log-determinant has a kink next to a point;
  - flags, naming the method, a log-determinant with the wrong sign, a wrong factor or an added constant, a gradient without the term of the log-determinant or with the Jacobian transposed, the inverse of another map, and a method that returns NaN or the wrong shape;
  - fails a point where the differences cannot resolve the derivatives.

### 2.12 Slow statistical tier (`-m slow`)

- **Unbiasedness, end to end** (`tests/test_statistics.py`). For each kernel family, on targets with exact moments, the estimates of $\mathbb E[x]$ and $\mathbb E[x^2]$ follow the rule of §1. $R$ is set from a pilot of 1,000 replicates so that the standard error is at most 1/5 of the bias that dropping the correction would leave, in the component where that ratio is largest, and is at least 1,000 (`notes/experiments/m9_unbiasedness.py`, which also records the meeting times and the heavy-tail statistics: kurtosis, maximum variance share). Removing the correction fails every case. The cases:
  - a Gaussian in $d = 1, 5, 20$ from $\pi_0 = \mathcal N(3, I)$ and from a point mass;
  - random walks with reflection-maximal and maximal couplings, MALA, independence, a mixture of kernels;
  - HMC on the banana, from a point far along its ridge: from $U[-5, 5]^2$ one pair in 1,000 took 62,493 iterations, at corners where the step is unstable;
  - the pump-failure model with Gibbs;
  - $L \in \{1, 7\}$, and $L = k$ in 20 dimensions, where a lag of 1 with $k$ below the meeting times gave an estimator of standard deviation 11.6 against 0.82;
  - `thin` $\in \{1, 3\}$;
  - small $k$, so the bias correction matters.
- **Coverage.** 2,000 intervals of $R = 200$ from a stationary start, on the exact AR(1) chain under the recipe ($k = L = 38$, $m = 380$), for $x$ and $x^2$. The reference coverages of the Student-$t$ intervals, 0.9521 and 0.9500 with standard error 0.0022, come from $10^4$ intervals of an implementation written apart from the package (`notes/experiments/m9_coverage_reference.py`); with the normal quantile they were 0.9509 and 0.9489, and the design review's 0.945 and 0.939 came from 1,000. At small $R$, 4,000 intervals of $R = 5$ replicates of the same chain are held to the reference's 0.9500 and 0.9424 (standard error 0.0004) for $x$ and $x^2$; with the normal quantile the reference found 0.878 for $x$. The rule of §1 applies with the combined standard error. Coverage from near-stationary and far starts is recorded, not asserted, to document the heavy-tail caveat.
- **TV bounds against exact TV.** For the exact AR(1) chain from $\mathcal N(3, 0.5^2)$, coupled by `reflection_maximal`, with $10^4$ meeting times at $L \in \{1, 10\}$: $\widehat{\text{bound}}(t) \ge \mathrm{TV}(t) - 5\,\mathrm{SE}(t)$ wherever $\mathrm{TV}(t) \ge 0.01$. The exact TV between Gaussians comes from quadrature.
- **Literature reproductions** (loose bands): RWMH reflection-maximal mean $\tau \approx 30$ at $d = 10$ (O'Leary 2021); the bimodal mixture's mean 20 and 99% quantile 105 with proposal variance 9 (JOA20 §5.1); HMC on the banana, mean $\tau = 158$ with synchronous momenta (Heng & Jacob 2019, §5.2). Their logistic regression needs data that a hermetic test cannot fetch.
- **Warning calibration (recorded, not asserted).** The false-alarm rate of each warning of §7.4 on clean targets, and its firing rate on JOA20's bimodal case with a narrow $\pi_0$, are measured (`notes/experiments/m9_warnings.py`) and written to the documentation. In the design review's simulation of that case, warnings fired mainly in runs whose intervals already covered the truth (2 of 14 misleading runs warned), so the documentation says that such a failure cannot be detected from the output at moderate $R$. What is asserted is what the design can show: a wide $\pi_0$ exposes the second mode through the meeting times.
- **Linear SBC.** On conjugate Normal–Normal and Gamma–Poisson models, with one replicate per draw of $(\tilde\theta, y)$, $\mathbb E[\hat\pi(\phi) - \phi(\tilde\theta, y)] = 0$ for $\phi \in \{\theta, \theta^2, \mathbb 1(\theta \le c), \log p(y \mid \theta)\}$, under the rule of §1.

### 2.13 Docs, examples and packaging

- The tutorials (MyST notebooks) execute in the docs CI job, each in under 2 minutes.
- The README example is extracted and run by a test.
- The Examples sections of the package's docstrings run as doctests in the fast tier (`tests/test_docstrings.py`), on the package that `import telescopic` finds, with warnings as errors (DECISIONS #152).
- The version in `CITATION.cff` equals `telescopic.__version__` (DECISIONS #74).
- `python -m build` produces a wheel and an sdist. A clean environment installs the wheel and imports it.

### 2.14 Benchmarks (non-gating)

`benchmarks/run.py` prints JSON with the commit, machine, thread settings and versions (`CLAUDE.md`, Measurements). It times these cases:
- lockstep coupled RWMH per pair-step, against lanes (one random-number mode exists: per-replicate streams, D-8);
- point-by-point overhead per step;
- pool speed-up for a 1 ms log-density;
- the overhead of the automatic pipeline;
- meeting times and relative inefficiency of RWMH, MALA and HMC on the examples.

## 3. Mapping from requirements to tests

| Requirement | Tests |
|---|---|
| R-EST-1–3 (construction, meeting, faithfulness) | 2.4 faithfulness; 2.6 lag, meeting and the transition each chain receives |
| R-EST-4–6 (weights, thinning, signed measure) | 2.5 identities; 2.6 recorded paths; 2.12 unbiasedness |
| R-EST-7 (cost) | 2.5; 2.6 |
| R-EST-8 (derived estimators) | 2.5; 2.7 |
| R-THEORY-1 | docs review; 2.12 coverage and failure-mode runs |
| R-CPL-1–3 | 2.2 |
| R-KER-* | 2.4 (with batch invariance and draw counts); 2.4b (R-KER-BOX); 2.4c and 2.4d (R-KER-WARP); 2.12 |
| R-INPUT-1–3 | 2.3 |
| R-EXEC-1–2 (streams, invariance) | 2.1; 2.6; 2.10 |
| R-EXEC-3–4 (engine, censoring) | 2.6 |
| R-EXEC-5–6 (parallel, interrupts) | 2.10 |
| R-EXEC-7 (memory) | 2.6 atom count; 2.9 (warning on the estimate) |
| R-TUNE-1–4 | 2.9 |
| R-TUNE-5 (the automatic mode) | 2.9b |
| R-OUT-1–3 | 2.7; 2.11 |
| R-OUT-CV | 2.7a |
| R-DIAG-1–2 | 2.8; 2.12 |
| R-API-1–2 | 2.9 |
| R-ENG | CI jobs; 2.13 |
