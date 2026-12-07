# Open questions for Josh

Each item has the default that work proceeds on until Josh answers.

- [ ] **Budget mode (spec §3.7).** It is a should-level feature, and an unbiased per-lane
  estimator needs per-replicate weights throughout `Result`. Default: deferred beyond
  v0.1 (DECISIONS #22); an interrupted run and its completion cover stopping early.
  Josh ruled on issue #79 (2026-11-13): prototype it as an experiment, then decide.
- [ ] **The automatic steps of HMC and MALA.** Dual averaging toward
  acceptance 0.8 suits ordinary HMC, but its coupled chains then rarely meet on the
  banana from U[-5, 5]^2: 88 of 100 pilot pairs were unmet after 10^5 iterations, so
  `sample(kernel="hmc")` cannot choose k there. A target acceptance of 0.95, or a meeting
  scale of half the step, left 59 to 94 of 100 unmet at 20,000; steps near 0.02 couple
  (mean meeting time 160), and on the Gaussian every variant meets within a median of 32
  (`notes/experiments/m9_hmc_meeting.out`). Choosing the step from pilot meeting times, as
  Heng & Jacob (2019) advise, would be a new tuning procedure (DECISIONS #1). Default:
  keep the defaults, which couple on log-concave targets, and document that other targets
  need an explicit step; the error of `choose_k` already says to give a better-tuned
  kernel. The automatic MALA fails the same way on the banana: more than 1% of its pilot
  pairs were unmet at 10^5 (`benchmarks/results/acb12f9.json`). It can fail on a
  log-concave target too: on a logistic regression with 200 outcomes, started ten times
  wider than the fit, 19 of 100 pilot pairs were unmet at 3,000 and `sample` raised. Of
  200 chains at the tuned step, 21 never moved; they started where the curvature was
  higher (the largest eigenvalue of ΣH a median of 3.5, against 2.1 for the others and 1.2
  at the mode). A step of 0.7 met every pair, and the automatic HMC met them all
  (`notes/experiments/m10_mala_logistic.out`).
  Josh ruled on issue #89 (2026-11-13): an opt-in tuning that puts contraction first
  (issue #91), which becomes the default if its pre-registered test passes.
  A given `n_steps`, or a given covariance that does not whiten the target, can fail on
  a Gaussian too: see the item on issue #137 below.
- [ ] **Which remedy for the leapfrog resonance, if any, enters the package (issue
  #137).** With an automatic step, `HMC(n_steps=n)` can tune its step onto a leapfrog
  resonance, where one trajectory with a shared momentum barely shrinks the distance
  between the chains along a mode: at a cap of 10,000, `k` could not be chosen at 12,
  29 and 11 of 30 seeds of `examples.gaussian(2)` with `n_steps=2` and
  `examples.gaussian(10)` with `n_steps=3` and 10, and the factor
  |cos(n theta)| of a failing seed was at least 0.9967
  (`notes/experiments/i137_baseline.out`). The default `n_steps` fails too when a given
  covariance does not whiten the target: on a Gaussian of scales from 1 to 1/4 in 10
  dimensions with `HMC(cov=np.eye(10))`, `k` could not be chosen at 3 of 10 seeds at the
  package's cap of 100,000 (`i137_reproduce_unequal.out`). Four remedies were tested
  against tests that, by the author's account, were written before the runs with pilot
  pairs (`i137_predictions.md`, which also scores its predictions); two remain
  candidates. A guard that moves the tuned step, on a grid of steps from e^-2 to e^0.1
  times the tuned one, to the nearest at which the predicted factor is at most 0.9,
  costs no evaluation and passed (`i137_remedies.out`, `i137_nongaussian.out`). It
  lowers the step near a resonance; it raises it where the trajectory is too short to
  contract (1 of 5 seeds of the banana with `n_steps=2`); and where no step of its grid
  meets its rule, it falls back to the step of smallest predicted factor (another of
  those 5 seeds). On the Gaussian with unequal scales no step of its grid meets the
  rule, at any `n_steps`: a step meeting it exists only for frequencies spanning a ratio
  of at most 2.05 to 3.50, depending on `n_steps`, and this target spans 4
  (`i137_unequal.out`). With the default `n_steps` its fallback's steps, the best of its
  grid, had predicted factors of 0.9993 to 0.9998, and `k` could not be chosen at 3 of 10
  seeds;
  the pilot's frequencies, within 4.5 to 12% of the exact ones, are not the cause. A
  step jittered by a uniform that both chains share gave `k` at every seed of every
  configuration (`i137_remedies.out`, `i137_unequal.out`), and failed the test of cost
  where there is no resonance on 2 of 3 cells: a median meeting time of 83.1 against
  70.4 on the banana with `n_steps=2`, and an inefficiency of 57,218 against 44,339 on
  the mixture (`i137_nongaussian.out`).
  Josh ruled on issue #137 (2026-11-14): no remedy enters the package yet. The guard as
  tested is not adopted; a guard that acts only near a resonance and the jitter both
  enter the pre-registered test of issue #91, with the Gaussian of unequal scales added
  and the predictions posted on that issue before it runs (DECISIONS #199). Meanwhile the
  guide "Check and set a step size" and a note on the error raised when `k` cannot be
  chosen name the case.
  Default, as ruled: no change until the test of issue #91 decides.
- [x] **The map for one-bound coordinates (issue #224).** Answered 2026-12-06: the recommended default, DECISIONS #308. The ruling of 2026-12-06
  (DECISIONS #299) maps a coordinate with one bound by a log. In the experiment of
  issue #224 that map made MALA 1,376 to 6,364 times less efficient than the package as
  it is on Exp(1), Gamma(1.5) and a normal truncated to [1, inf), and HMC 81 and 682
  times on the truncated normal and a two-level hierarchy, because u = log(x - lower)
  gives a light right tail in x a doubly exponential tail in u
  (`notes/experiments/i224_bounds/e1_analyze.out`). The map x = lower + softplus(u),
  an arm added after the first pilot, kept the gains of RandomWalk and gained at least 5
  times for MALA and HMC on Exp(1), Gamma(1.5) and the product target, but MALA on the
  truncated normal was still 3,071 times worse, with 3 of 1,000 pairs unmet. The
  scaled logit for two bounds passed throughout, and the control variates on the
  unbounded scale removed the boundary bias with their coverage kept.
  The confirmatory run e2 (`e2_analyze.out`, with tests C1 to C4 fixed before it ran)
  did not pass as a whole. C1 failed on 1 of 162 comparisons, product3, HMC, E x1^2
  with z = -4.12, an estimate of a LogNormal(0, 2) moment whose z is skewed left; fresh
  seeds gave -0.65 (`e2_c1_followup.out`). C2, the control variates with every kernel,
  passed. C3 passed for RandomWalk and HMC, which were never more than 3.4 times worse
  than the package as it is, and failed for MALA on the truncated normal, 9.2e4 times
  worse with 4 of 1,500 pairs unmet. C4 explained it: tuning sets MALA's step on the u
  scale so that step^2 times the curvature reaches 7, past Langevin's limit of 4, in the
  right tail, where chains started far out never accept (`e2_c4_diag.out`). A step cap
  from the Hessian at initial draws, designed after that diagnosis, removed the failure
  (TN 0.854 times base, 0 unmet, |z| <= 0.30) and passed C3 for MALA on all 8 targets.
  Recommended default: the softplus map replaces the log map of #299 for one bound, as
  it does better than the log map on every target and kernel of e1 and e2; the step cap
  is developed as its own experiment e3, with fresh seeds, HMC and a wider initial
  distribution, before it enters tuning; the bounds option is implemented on a pull
  request that is not merged until Josh has seen e2 and e3 and reviewed its API.
- [x] **Control variates on heavy-tailed replicates (issue #213).** Answered 2026-12-07:
  document the limit and do not warn, unless the package comes to compute a tail
  measure of the replicates automatically. The jackknife
  interval of `control_variate_estimate` (DECISIONS #311) covers 0.82 to 0.87 at a nominal
  0.95 on Student's t with 5 degrees of freedom, h = x^2, for R from 12 to 256, below the
  plain interval's 0.89 to 0.92 on the same replicates; oracle weights cover 0.87 to 0.92,
  so the cause is that bounded Stein terms leave the tail of the adjusted values, not the
  jackknife (`notes/experiments/i213_coverage/e6_heavy_tail.out`). Default: the docstring
  states the limit and nothing warns. The alternative is a warning when the adjusted
  values look heavier-tailed than the plain ones, which needs its own experiment.
- [ ] **A narrower step cap for MALA on declared bounds (issue #224).** Experiment e3
  (`notes/experiments/i224_bounds/e3_analyze.out`, tests D1 to D5 fixed before it ran)
  refuted the cap of e2 as specified, for every gradient kernel and from initial draws
  (DECISIONS #310). For MALA under e2's initial distribution it held on fresh seeds:
  max |z| 2.15, and no target less efficient than the package without bounds. Capped
  HMC on the two-level hierarchy met every pair but gave E tau with z = +7.52: its
  chains had not reached the small-tau region in 20,000 steps (`e3_d1_diag.out`), so
  the replicates missed the rare corrections that carry it. From a start twice as wide,
  one draw of extreme curvature shrank MALA's step about 300 times on that target, and
  262 of 300 pairs did not meet. Without the cap, MALA on a normal truncated at a bound
  inside its bulk stays about 7e4 times less efficient than with it (1 / 1.4e-5), and the guide says
  so. The smallest next experiment caps MALA only, takes the curvature from the tuning
  chains' draws rather than initial draws, uses c = 3, and reruns the hierarchy and the
  product target with HMC at 10 times k and m; about 3 CPU-hours.
  Recommended default: no cap now. #239 (declared bounds) is reviewed and merged with
  the limit documented, and the narrower cap is taken up in the ablation of #235 rather
  than as a separate experiment before it.
