# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- `telescopic.warps.LaplaceBlockWarp` standardizes the coordinates that are close to
  Gaussian given a few others, as the effects of a logistic regression given their
  scales, through their Laplace approximation on a small grid, or with many scales on one
  for each group of scales that interact. With `add_precisions=True`, the precisions that the
  groups give the block add up where their sum is positive definite, and not its modes and
  factors.
  `telescopic.warps.detect_laplace_block_warp(target, points, rng=None)` finds up to three
  of these others and builds the warp from gradients.
- `telescopic.testing.check_warp` compares a warp of your own with finite differences and
  returns a `WarpReport` that names what is wrong; the guide *Choose a kernel* has a
  section on writing one (#93).
- A `log_prob` that returns a JAX or torch array gets its gradient from that library when
  neither `grad` nor `log_prob_and_grad` is passed. telescopic imports neither library
  itself. `grad=False` runs without a gradient (*Automatic gradients*, in the guide *Write
  the log-density*). JAX code gets none on a pool whose workers may be forked processes, in
  which JAX can crash.
- `configuration`, of a result, or of a sampler once its settings are fixed, says in words
  what the run used and who chose it: the settings, the source of the gradient,
  the kernel, the initial distribution, and whether the default estimates take control
  variates and by how much these change the standard errors, or why not. The summary
  prints it, a run with `progress=True` prints it before its first replicate, and files keep
  it. It is a dictionary, `telescopic.Configuration`.
- Checkpoints and saved results record the log-density at 8 draws of the initial
  distribution, which `n_log_prob` does not count.
- Tuning warns when a step size collapses, as HMC's does at an undeclared edge of the
  support.
- A benchmark of the automatic mode on 40 published Stan models, with its rules and
  results, in `benchmarks/stan-posteriordb.md` (#94).
- `telescopic.testsuite` holds 54 problems with known answers: the examples, the synthetic
  targets of the benchmarks and those Stan models. `load` gives one as a `Problem`, whose
  `check` compares a run, or estimates from any sampler, with the reference. `run` runs a
  set from fixed seeds and judges it by the rules of the Stan benchmark. The Stan models
  need the new extra `telescopic[stan]` and a C++ compiler.
- `examples.banana` takes the dimension `d`, and the examples other than `pumps` have
  exact `draws`.
- The repository has a folder `proofs/` with Lean 4 proofs of the conditions under which the
  estimate of a replicate is unbiased and has a finite variance, and that the
  thresholds on the tail of the meeting times cannot be lowered. It also proves that the
  kernels leave the target invariant and that their couplings move each chain by the kernel,
  and it covers the bounds on the distance to the target, limits on how fast chains can meet
  and the bias that `max_iter` causes.
  It is not part of the package.

### Changed

- A model in JAX or torch that ran without a gradient now runs with one, so its replicates
  change. `kernel="auto"` chooses among the kernels with gradients, and the estimates can take
  control variates. Pass `grad=False` for the earlier behavior, also to continue such a run
  from a file of an earlier version.
- The text of the summary begins with that configuration. The line `R = ..., k = ...` is gone,
  and the replicates and the settings have lines of their own.
- telescopic now trusts the gradient that it is given. The comparison with differences of the
  log-density when a sampler is built is gone, and with it the argument `check_grad` of `sample`
  and `CoupledSampler`, the attribute `gradient_check` and the class
  `telescopic.diagnostics.GradientCheck`. Code that passes `check_grad` must drop it. The
  control variates that the estimates take by default assume a right gradient and a density
  without a jump. Where one fails, the estimate can be wrong with a tiny error bar: with a
  gradient off by 0.01 standard deviations, 39 of 40 intervals missed the truth. The summary of
  each run that takes them says so, and `control_variates=False` gives estimates that assume
  neither (*Checking the gradient*, in the guide *Write the log-density*).
- A pair that reaches `max_iter` without meeting stays in the estimates with what it
  recorded up to the cap; it was left out. The estimates of such a run now have the bias of
  one chain after about `max_iter - lag` steps, which vanishes as the chain converges, where
  leaving the slowest pairs out biased even a chain started at the target. `n_replicates`
  and `measure` include these pairs, and the `censored` warning says so. A run without
  `max_iter`, the default, is unchanged. Results and checkpoints saved by 0.5.0 or earlier
  still leave such pairs out, as does a result that merges or resumes one, and 0.5.0 cannot
  read the new files (#313).
- The automatic mode has a new strategy, `warped_laplace`. It runs through a
  `LaplaceBlockWarp` where the mode search finds no mode, or one whose Gaussian fits the
  target poorly, and the warp fits better, as on hierarchical models with a likelihood
  that is not Gaussian or with several scales. Where the warp's fit is not close, a
  tenth of the steps are `HMC` without it.
- The automatic mode looks for an exponential warp after the modes and the scales. With several
  modes it uses the warp in half of the steps, beside the kernel of the modes. It does so with one
  mode too where another was found in the funnel's neck, or where that mode's Gaussian hardly
  overlaps the target and the warp leaves out a second scale.
  `telescopic.warps.detect_exponential_warp` gives no warp where a coordinate that the warp would
  leave out is scaled by another, as in a second funnel. A funnel with Student-t tails can take 2 to
  9 times as many evaluations as before, tuning included.
- Where the Gaussian at the one mode found is not the target's shape, the automatic mode goes on
  to the same warm-up as where it finds no mode. The strategy is then `pilot` or
  `warped_laplace`. That takes fewer evaluations on targets with several funnels, and most often
  3 to 12 times as many on a mode with a flat top or heavy tails, tuning included, and up to 38
  times in one run.
- A mode search that finds no mode is now a note and no longer a warning, since a later strategy
  serves. The automatic mode warned when any optimization ended away from every
  mode. It now warns where more than half did and it uses the modes it found.
- With a gradient, the automatic mode no longer falls back to the random walk where it
  finds neither a warp nor a mode. It runs a warm-up of Hamiltonian chains, 84,000 to
  680,000 gradient evaluations, and looks for a `LaplaceBlockWarp`, with as many drivers as it
  takes, from their states. Without one, the new strategy `pilot` tunes a mixture of `HMC`
  trajectories of two lengths, MALA and an independence proposal from their last states.
  A warp that fits its own draws but leaves out a place where chains of the warm-up were, as
  around a narrow peak, no longer counts as a close fit, and is used only where pairs of
  `pilot` do not meet soon.
- `estimate` also takes control variates where the kernel is a `Mixture` whose first
  component is a `Pullback`, or a `Pullback` within another, on the scale of their warps.
- `telescopic.warps` is now a package of several modules, with the same import paths.
- The class `telescopic.examples.Example` is now `telescopic.testsuite.Problem`, which has
  its attributes and more. The old name still works.
- `detect_exponential_warp` takes `delta` in standard deviations of `points`, and
  `min_gamma` and `max_gamma` per conditional standard deviation of the driver. The
  default `max_gamma` is now 10.
- With `lower` or `upper`, the automatic mode also looks for warps, on the unbounded
  scale.
- `find_modes`, and so the automatic mode, starts from 32 draws up to 8 dimensions, where
  it took 8 to 16, and from up to 28 below 16 dimensions, and stops a search that reaches
  a mode it already has.
- The strategy `warped_block` runs no adaptive Metropolis chains. Its report leaves
  `rhat`, `acceptance`, `n_steps` and `initial_width` unset.
- The automatic mode checks its Laplace fit with short chains, and goes on to a warm-up
  where they do not move. It leaves such chains out of a fitted start, with a note or a
  warning.
- The automatic mode's kernel at one mode, `unimodal`, takes a tenth of its steps from a
  Student-t proposal in every dimension. It took 10% up to 4 dimensions, 5% up to 8 and none
  above, where a tail lighter than a Gaussian's could hold a chain, and its pair, forever.
  Chains of MALA alone now check the Gaussian at the mode in every dimension. Where they stop
  moving, the fit is kept if the Student-t proposal fits well.
- The automatic mode tunes differently, so a saved run that it tuned in 0.5.0 can resume
  with another kernel, with a warning, or raise. Finish such runs with 0.5.0.
- The tuning chains run again after a start far narrower than the target, and warn if
  their covariance does not settle.
- With `lower` or `upper`, a draw of the initial distribution outside the bounds is drawn
  again, where it stopped the run. A finite bound too large for float64 to resolve the
  parameter raises.
- `Estimate` and the summary print a value to two significant digits of its standard
  error, with at least 6 significant digits, and meeting times as integers.
- A sampler draws 8 points from `init` with each of two equal generators when it is built
  and raises `ValueError` where they differ by more than rounding, as with an `init` that has
  random numbers of its own. Every chunk of a pool repeated its starts, and the error bars
  were too small.
- `Result.merge` raises where the log-densities that the results recorded differ by more
  than a constant.
- `telescopic.testsuite` allows a mean more than 4 standard errors from its reference in a
  problem with over 24 means. A right sampler then fails that rule with probability at most
  0.002, whatever the number of means, when the reference is exact.

### Fixed

- `Result.load` of a checkpoint whose process was killed, and a run whose pool broke, said
  that the estimates are consistent although the replicates in progress, selected for long
  meeting times, may be missing. They now count as `abandoned`, and the load warns.
- The check that a run continues with the same log-density let changes of $10^{-6}$ of its
  size pass without a warning, several nats at $3 \times 10^6$. It now warns above 0.01 nats, and no
  longer raises where the difference is within 10 times the measured rounding of the
  log-density.
- The automatic mode left out, without a warning, a mode that its search had found when the
  Laplace mass was below $e^{-10}$ of the largest. That mass can be far too low for a skewed
  or heavy-tailed mode, and the run then gave a wrong estimate with a small error bar. The
  cut is now at $e^{-(10 + d)}$, and a note says where the modes left out are. Another
  says when modes of a small mass keep the warps from being looked for.
- The automatic mode could miss a large part of a target that holds a funnel, mostly without a
  warning. It straightened the funnel before it looked for other modes: on a funnel beside a
  Gaussian of half the mass, 7 of 10 runs gave that half at most 0.11. On two funnels, 3 of 3
  runs gave the lowest 5% of one scale a probability of 0. It can still miss one of the two,
  mostly without a warning, beside a deep funnel in 5 dimensions or more, where the search
  finds only one of them, and where the strategy is `warped_block`. `Auto(modes=...)` keeps the
  modes that you know.
- `find_modes`, and with it the automatic mode, could take one curved mode for two or more and
  give wrong means, at times without a warning. From a wide start, a search along a curved
  ridge ran out of iterations beside the maximum, and the point where it stopped counted as a
  mode. Such a search now goes on, up to 5 times. A ridge far narrower than it is long can
  still give more than one mode.
- The draws that check the dimension and the bounds no longer come from the stream of
  replicate 0. No result changes.
- With a `max_iter` below `k + lag`, `late_fraction` and the `late` warning counted
  censored pairs that might have met by `k + lag` without the cap. They now count the pairs
  known to be late, and `late_fraction_upper` still counts every censored pair.
- Resuming a result or a checkpoint after the log-density changed raises `ValueError`; it
  mixed or returned replicates of the old target. Another covariance of a given kernel
  warns.
- `Gibbs` drew from the wrong conditionals, and gave wrong estimates, when `conditional`
  or `rvs` reused an object or an array.
- A large negative log-density, such as `-1e10`, in place of `-inf` outside the support
  gave a zero-width interval around a wrong value. Such proposals now count in
  `n_outside_support`, and the estimates take no control variates.
- `Result.estimate`, `Result.quantile` and `SignedMeasure.per_replicate` raise `TypeError`
  when `h` does not return real numbers or booleans.
- A NaN log-density at a point beyond `1e100` in some coordinate, or in a proposal of
  dual averaging, is a rejection; it stopped runs whose HMC trajectories diverged.
- `detect_exponential_warp` and `detect_polynomial_shear` no longer depend on the units of
  the coordinates, which could cost a funnel or a banana its warp.
- `detect_exponential_warp` probes every coordinate, misses fewer funnels, and no longer
  takes some bananas and logistic regressions for funnels. `detect_polynomial_shear` probes
  every coordinate too.
- `detect_polynomial_shear` refuses a mode in a funnel's neck, where its shear gave
  confidently wrong intervals.
- `detect_gaussian_block_warp` accepts warps of hierarchical models that it refused from
  wide starts, and refuses a warp when mass that is not negligible lies past the end of
  its grid (#284).
- `detect_gaussian_block_warp` names the edge of the driver's support when its grid ends
  there, and sets no reference marginal, which made correct runs warn.
- `GaussianBlockWarp` no longer sends points past its grid exponentially far when the
  block is correlated, which stopped the automatic mode with "log_prob returned nan" at
  some seeds.
- The automatic mode no longer drops the mode of a target whose coordinates have different
  units, or whose start is a tight ball or a point.
- `laplace_covariance` shortens its differences at a mode that is narrow against its
  distance from 0, such as an epoch of 2459000.5 ± 0.001, where it was far too wide.
- `check_coupling` sees an error in a coordinate whose scale is small beside another's.
- `RandomWalkProposal` and `LangevinProposal` refuse a wrong `inverse` of a factor whose
  coordinates have very different scales.
- `Result.plot_meeting_times` draws at most $2\sqrt n$ bars for $n$ pairs; on NumPy 1.26
  one late pair gave thousands.
- `correction_coefficients` is exact for lags beyond $3 \times 10^9$, where its arithmetic
  could overflow, and refuses unsigned times beyond int64, where it returned 0.

### Documentation

- State that runs repeat bitwise only on the same type of CPU, and that tuning can amplify
  a rounding difference into another step size (#287).
- State that a custom kernel's `step` must leave the target invariant, which
  `check_coupling` does not test, and that a log-density must return `-inf` outside its
  support.
- Correct the statement that intervals stay valid when a run is extended after a look at
  the results. They do for a rule that reads the error bar alone, with many replicates.
- State which kernels converge from every start, and what makes the meeting times of each
  kernel heavy-tailed, with the remedies.
- State that a kernel must be able to reach the whole target, for `Gibbs`, custom kernels
  and proposals, and that `init(rng)` must depend on `rng` alone.
- State what the warnings `variance`, `tail`, `tuning` and `marginal`, the bound on the
  total variation distance and `check_coupling` do not show when they are silent.
- The `late` warning says that a new run with a larger `k` needs another `rng`.
- Describe the package as alpha software in the README.
- State the conditions for unbiased estimates and a finite variance in Theory as one pair
  of thresholds on the tail of the meeting times, with a weaker one for unbiasedness, and
  give the tail index that a function with few moments needs beside the `tail` warning.

## [0.5.0] - 2026-12-11

### Documentation

- Explain coupled MCMC from the homepage through the estimator, and clarify automatic
  kernel selection, variance warnings, and control-variate fitting.
- Connect the first-run and core tutorial pages and distinguish the lagged chain
  with a dashed line in the homepage trace.

### Added

- `TuningReport.marginal`, a reference marginal of one coordinate as quantiles and their
  probabilities, saved with a result, and the `marginal` `ConvergenceWarning`, which a
  run emits when it ends if its estimates of those probabilities plainly miss the
  reference, at no cost in evaluations of the target. The automatic mode fills it with
  the driver's marginal from the Gaussian block detector whenever the detector grew
  its grid, accepted or refused, so that a run which falls back from a refused warp and
  misses the driver's tail warns (#281).
- `lower` and `upper` on `sample` and `CoupledSampler`, which declare the bounds of the
  support: the kernel then runs on an unbounded scale through
  `telescopic.warps.BoxWarp`, a softplus for one bound and a scaled logistic function
  for two, so that its proposals stay inside them (#238).
- `telescopic.kernels.MixtureStudentT`, a mixture of Student-$t$ (or Gaussian)
  proposals for `Independence`, and `MixtureStudentT.from_modes`, which builds one from
  known modes with Laplace weights and Hessians from the gradient.
- Composable diffeomorphic pullback warps in `telescopic.warps`: the `Warp` base class,
  `ExponentialScaleWarp` for funnel geometries, volume-preserving `PolynomialShearWarp`
  DAGs for curved ridges, automatic geometry detectors (`detect_exponential_warp` and
  `detect_polynomial_shear`), and the `Pullback` coupled kernel wrapper.
- The Concepts page "Control variates that keep the estimate unbiased", on the Stein
  terms, cross-fitting and the jackknife interval, with a section of the estimates guide
  and of the theory page (#226).
- The Concepts page "Fitting the kernel to the target's shape", on why warps and
  proposals fitted to the target shorten the meeting times without biasing the
  estimates, and the guarantee for kernels chosen before the run in the theory page.
- `telescopic.control_variates.control_variate_estimate(result, h, target)`, an estimate
  of $\pi(h)$ with Stein control variates on the constant and linear fields of each
  coordinate, fitted by least squares on three of four folds of the replicates and
  applied to the fourth, so that it stays unbiased; on the scale of a `Pullback`'s warp
  when the kernel is one. Its interval is Student's t on the jackknife standard error,
  which counts the error of the fitted weights (#213, by biprateep).
- `Target.n_outside_support` and `Result.n_outside_support`, the log-densities that were
  `-inf`.
- `telescopic.kernels.TamedMALA(step_size=None, *, cov=None, alpha=0.5)`, MALA whose
  whitened drift is tamed coordinate by coordinate to at most $1/\alpha$, with the same
  coupling, tuning and cost. It is for targets with very large gradients; on smooth
  targets MALA is better.
- `telescopic.tuning.find_modes`, which finds the modes of a target by L-BFGS-B from
  several starts and ranks them by Laplace mass, and
  `telescopic.tuning.laplace_covariance`, the Laplace covariance at a mode, which
  `MixtureStudentT.from_modes` now uses (#219, by biprateep).
- `telescopic.tuning.scan_step_size`, which chooses a kernel's step size from a grid by
  short coupled runs, an alternative to dual averaging (#219, by biprateep).
- `rvs` methods on `MultivariateT` and `MixtureStudentT`, so that a proposal can also
  serve as the initial distribution (#219).
- The automatic mode, `telescopic.auto.Auto(modes=None, max_modes=6,
  detect_warps=True)`: when the sampler tunes, it chooses a strategy (a Gaussian
  block, exponential or shear warp, several modes, one mode, or the random walk without
  a gradient), returns its kernel and an initial distribution that replaces the given
  one, and leaves the kernel's tuning, the pilot and the choice of `k` to the pipeline.
  It warns when it falls back, drops a mode too flat or, at a funnel's neck, too sharp to start from,
  accepts known modes, and records its strategy and notes in
  `TuningReport.strategy` and `TuningReport.notes`, which the summary prints and a saved
  result keeps. Rebuilt from the planner of #220 by biprateep (#225, #256).
- `telescopic.warps.GaussianBlockWarp(driver, nodes, modes, factors, log_marginal,
  block=None)`, a warp for a target whose coordinates other than one driver are jointly Gaussian given
  it, as the effects of a hierarchical model given its scale: it standardizes them by
  their conditional mode and Cholesky factor of the conditional precision, and maps a
  standard Gaussian onto the driver's marginal by a monotone rational-quadratic spline,
  all interpolated between nodes on a grid of the driver; on such a target the target
  in $u$ is the standard Gaussian to within the interpolation error, checked by the
  detector when it builds the warp. A factor entry that is zero at every node is neither
  stored nor used, so a sparse factor costs in proportion to its entries; `block` gives
  the order of the block's coordinates. `telescopic.warps.detect_gaussian_block_warp(target,
  points, rng=None)` finds the block and its driver from gradient evaluations, orders a
  block whose precision is sparse to keep its factors sparse, builds the warp on a
  refined grid and returns it, or `None`. The automatic mode tries it
  first, as the strategy `warped_block`, before the exponential warp, so on Neal's
  funnel with a gradient it now chooses `warped_block`; its notes say whether it found
  a block, and why not (#261, #268, #273).

### Changed

- `detect_gaussian_block_warp`, and the automatic mode through it, emits a
  `ConvergenceWarning` when it refuses a warp because more than 1e-6 of the driver's mass
  lies beyond its grid's refined cells: on every target refused so that was measured,
  the strategy the automatic mode fell back to gave 95% intervals for the driver that
  covered in at most 10% of runs. Where the grid ended because the block's spread fell
  to about 1e6 float64 spacings of its values, past which the detector cannot check the
  block, the warning says so and suggests writing the model non-centered (#280).
- The `variance` warning, one replicate holding most of the variance of an estimate,
  is checked from 14 replicates instead of 100. Below 161 it needs a share above
  $160/(R + 159)$ rather than one half, since with few replicates light tails alone often
  give one replicate more than half (#260).
- `kernel="auto"`, the default of `sample` and `CoupledSampler`, is the automatic mode
  instead of random-walk Metropolis, which it still chooses for a target without a
  gradient; `kernel="rwmh"` is random-walk Metropolis. With a gradient, a run now starts
  from the initial distribution that the automatic mode fits, unless it falls back to
  the random walk, and the given one serves to inspect the target. A run of 0.1.0's
  default given a gradient resumes with `kernel="rwmh"` (#235, #256).
- The automatic mode's `multimodal` and `unimodal` strategies no longer run the adaptive
  Metropolis tuning chains, $\max(2000, 200d, 10d^2)$ steps on 4 chains: MALA keeps the
  Laplace covariance and tunes only its step size, from draws of the fitted initial
  distribution. Their `TuningReport` holds the mode and its Laplace covariance as
  `mean` and `cov`, leaves `acceptance`, `rhat`, `n_steps` and `initial_width` as
  `None`, and the warnings of disagreeing tuning chains and of a wide start do not run
  for them. Kernels named or given, and the other strategies, keep the chains (#257).
- Dual averaging raises `ValueError` naming a chain that accepted no proposal, which
  drove the step size toward 0 without an error (#257).
- The digest of a checkpoint's tuning includes the tuned kernel's description, so that
  parts tuned to another step size are told apart (#257).
- `Result.estimate`, `Result.mean` and `Result.summary` take the cross-fitted Stein
  control variates of `control_variate_estimate` by default where the gradient is at
  hand and there are at least $\max(10d, 40)$ replicates, and the plain estimate
  otherwise; `control_variates=False` turns them off. A fold whose training replicates
  include one that holds more than half the variance of a Stein term is left
  unadjusted. `control_variate_estimate` no longer
  warns where its interval is wider than the plain one, which happened about half the
  time where the Stein terms carry no information about $h$. A kernel that evaluates
  gradients keeps each replicate's Stein terms as it runs, in `Replicates.stein` (16d
  bytes per replicate), which saving, loading and merging keep, so that the control
  variates evaluate no gradient again; `control_variate_estimate`
  then needs no `target`, and takes a loaded result run through a warp. `stored_bytes`
  gains `grad` (#258).
- Results are saved in schema 3, which adds `n_outside_support` to the counts; files of
  schema 2 load with a count of 0, and telescopic 0.1.0 refuses files of schema 3 with
  a message to upgrade.
- The README and the install page install telescopic from PyPI, and the README shows
  the logo, badges and links to the documentation site (#243).

### Fixed

- The automatic mode starts the Gaussian block warp's chains from the standard Gaussian
  in its unwarped coordinates, which is its pullback to within the detector's checked
  fit, rather than from a Laplace fit at the origin. That fit reads the curvature at one point of a spline that is only
  continuously differentiable, and on a non-centered hierarchical model it was not
  positive definite in 13 of 200 seeds, which fell back to a shear warp whose intervals
  missed the scale's tail (#274).
- When the automatic mode's fitted initial distribution starts pairs where the target
  density is zero, the warning about those starts, and the slow-pair, censoring and
  `k` messages that name them, say that the fitted start reaches outside the support and
  advise `lower` and `upper` or a kernel named explicitly (only the kernel when the
  bounds are given), instead of an initial distribution inside the support, which the
  one given already was (#264).
- `laplace_covariance` raises, and `find_modes` rejects the point, where the negative
  Hessian is singular to working precision. Its inverse had wrong or negative
  variances, and the automatic mode raised on such a mode instead of falling back, as at
  the neck of `normal_means` (#254).
- The warning and the error of `find_modes` count its starts when `n_starts` is the
  default, where they printed None (#255).
- The warning of `control_variate_estimate` for too few replicates, and its docstring,
  state the condition that the code tests: some fold has at most $2d + 2$ replicates to
  train on, not no fold more (#226).
- `telescopic.examples.funnel` no longer returns a NaN log-density or gradient far in
  its tail, where $e^{-v}$ underflowed while the sum of squares overflowed, or deep in
  its neck, where $e^{-v}$ overflowed (#248).
- `telescopic.warps.detect_polynomial_shear` no longer returns a warp with huge
  coefficients near a funnel's neck, where the gradient overflows, or a wrong warp when
  the target zeroed a gradient at one of its probes (#218).

## [0.1.0] - 2026-11-29

### Added

- Configurable warmed-reference starting width and validated variance references
  for the 51-dimensional parallax case (#90).

- Registered meeting launcher for all benchmark dimensions and mixture variants (#90).

- Convergence-gated uncoupled variance references for benchmarks without exact draws
  (#90).
- Complete half-space and quadrant probability reporting for the mixture benchmarks
  (#90).

- Multi-case comparison of frozen random walk and tuned jittered HMC with separate
  setup and sampling evaluation counts (#90).
- Synthetic supernova and parallax benchmarks with independent quadrature references
  (#90).

- Six- and 300-parameter logistic benchmarks with independent Pólya-Gamma reference
  moments and Monte Carlo standard errors (#90).

- Centered normal-means benchmark with one-dimensional quadrature and exact posterior
  draws at the eight- and hundred-group sizes (#90).

- Four-mode benchmark with a curved component and exact quadrant probabilities (#90).

- Fixed-replicate coverage, warnings, and cost-normalized variance summaries for the
  frozen random-walk benchmark (#90).

- Evaluation-capped benchmark pilot for the frozen random walk, including raw pair
  records and censoring-aware meeting-cost quantiles (#90).

- Exact synthetic benchmark references for the rotated Gaussian, banana, funnel, and
  two-mode Gaussian mixture (#90).

- Per-replicate random streams keyed by the root seed, a namespace and the replicate
  index. Each replicate reads its normals and uniforms in order from two child generators,
  buffered for lockstep batches, so no batch layout or buffer width changes a number.
- Warning classes `TelescopicWarning`, `ConvergenceWarning` and `InputWarning`.
- Coupling primitives: the reflection-maximal coupling of Gaussians, the rejection maximal
  coupling with the bounded-variance `eta` option, and the maximal coupling of discrete
  distributions (`telescopic.couplings`); `telescopic.testing.fixed_draws` to inject
  random numbers in tests, and `telescopic.testing.random_draws` for fresh ones.
- `Target` with a batched interface over scalar or vectorized log-densities and gradients;
  initial distributions `Normal`, `Uniform`, `Empirical` and `as_initial`.
- Kernels with their couplings: `RandomWalk` (reflection-maximal or maximal proposals),
  `Independence` with a `MultivariateT` proposal, and `Mixture`. A row's transition does
  not depend on the other rows of its batch.
- The engine (`telescopic.engine.run`): replicates of coupled chains in lockstep lanes
  with refill, exact meeting detection, the lag-$L$ and thinned estimator weights, signed
  measures, distances between the chains and censoring. A replicate's output does not
  depend on the number of lanes, bitwise for a log-density evaluated point by point. The
  output records the run's settings and root seed, which `Result` and `merge` read.
- `SignedMeasure`, the unbiased covariance estimator and quantiles of signed measures by
  isotonic projection (`telescopic.measure`, `telescopic.estimators`).
- `Result` with estimates and confidence intervals for any test function, unbiased
  covariances, quantiles, credible intervals and signed histograms; total variation
  bounds from the meeting times and 1-Wasserstein bounds from the distances between the
  chains; a summary table; and the warnings of the specification (`telescopic.results`,
  `telescopic.diagnostics`).
- Automatic tuning and the sampler: adaptive Metropolis pilots whose chains share their
  adaptation, set the kernels' unset parameters and warn when they disagree; the choice
  of `k`, `m` and the lag from pilot meeting times; `CoupledSampler` and
  `telescopic.sample`, whose runs warn about the conditions of the specification.
- Gradient and Gibbs kernels: `MALA` and `HMC` (with a random-walk meeting step) with
  the reflection-maximal coupling, tuned by dual averaging; `Gibbs` with maximal,
  common-random-number and two-scale couplings of user-written conditionals, and
  `Target(log_prob=None)` for kernels that need no log-density. Kernels declare what
  they evaluate (`needs_grad`, `needs_log_prob`) and check a target for it
  (`check_target`).
  A kernel's `step` returns acceptance probabilities.
- Parallel runs: `pool=` takes a number of worker processes, an executor or a pool with
  `map`, and gives the same replicates as a run in-process, bitwise for a log-density
  evaluated point by point. The first Ctrl-C lets the
  replicates in progress finish and returns a result flagged `interrupted`, which the
  sampler's next run completes; the second stops at once. `progress=` shows a tqdm bar
  or lines on stderr. The `parallel` extra installs cloudpickle, which ships functions
  defined in notebooks to the workers.
- `n_workers=` on `sample` and `CoupledSampler` states the number of workers of an
  executor or a pool of your own. A pool that does not report its size, such as a
  cluster's, was counted as having as many workers as this process may use CPUs, which
  left its other workers idle. The argument replaces a reported size, and with a
  log-density evaluated point by point it changes no replicate.
- `log_prob_and_grad=` on `sample`, `CoupledSampler` and `Target`, in place of `grad`,
  takes a function that returns the log-density and its gradient together, such as
  JAX's `value_and_grad`, and is called once where `log_prob` and `grad` were called one
  after the other. `log_prob` is still required, for the evaluations that need no
  gradient, and a run gives the same numbers and counts as with the two functions when
  they return the same numbers.
- A pool's chunks hold at most 1,024 replicates. Above 4,096 replicates per worker, four
  chunks per worker grew with the run, to 62,500 replicates each for 1,000,000 on 4
  workers; now a worker's memory, the result it sends back and the steps of the progress
  bar stay bounded. This process still holds every replicate.
- `Result.save` and `Result.load` (a versioned `.npz` file, without pickle); joint
  signed histograms of several coordinates (`Result.histogram`); plots of meeting times,
  the TV bound, signed marginals and corner plots (`telescopic.plotting`, with
  matplotlib, and the `Result.plot_*` methods, on new or given axes); example targets
  with exact moments (`telescopic.examples`); and `telescopic.testing.check_coupling`,
  which checks a custom kernel's coupling, its meetings and its cached evaluations.
- A slow tier of statistical tests (`pytest -m ""`): unbiasedness of every kernel family,
  interval coverage, TV bounds against exact distances, published meeting times and
  calibration over the prior. `benchmarks/run.py` times the setups of the
  specification's performance targets. The tuning pilot runs of order d² steps beyond 20
  dimensions, and the variance warning needs one replicate holding more than half the
  variance; both were measured against their alternatives.
- `import telescopic` imports every public submodule but `plotting`, and `progress=True`
  draws tqdm's text bar, in notebooks too.
- `Result.diagnostics()` and the summary report the values behind two warnings, the tail
  index of the meeting times and the largest share of one replicate in a variance.
- Documentation: a Start section, how-to guides, six tutorials executed when the site is
  built, a theory page, the API reference, reference pages and a citing page.
- The documentation site is published at <https://joshspeagle.com/telescopic/> from each
  push to `main`.
- The documentation site has its own theme and identity: the Focus mark, two chain colors
  that mean the two chains, Red Hat type served with the site, light and dark themes, a
  landing page with a coupled pair drawn by telescopic itself, and navigation by section
  (Start, Tutorials, How-to guides, Theory, Reference, Project). Every plot of the
  executed pages shares one style. The design records are no longer built into the site.
- Each tutorial has one title in the sidebar, on its page and in the pager, and the
  comparison with emcee is part of Coming from emcee, under Start. The tutorials are
  ordered as a learning path, with the failure modes last, and the pager is their only
  "next" link.
- Warnings on the executed pages print as their class and message, without the path of
  the notebook's temporary file, and wrap within the column.
- Every figure on the executed pages has alternative text and a caption.
- A Concepts section explains the method without code, one idea per page with its
  figures: why a burn-in biases MCMC, two chains that meet, the telescoping
  correction, signed measures, not samples, error bars from replicates and what
  replaces R-hat and ESS, and meeting times and the distance to stationarity.
- Two Start pages: What telescopic does, without code, says what problem the package
  solves, what it returns and what it does not do; Is telescopic right for my problem?
  places a problem among good and poor fits, each with its reason and a link to the page
  that holds the fact.
- Three Reference pages: a Glossary of the package's terms, linked from each term's first
  use on the pages of the other sections but Theory; Notation, which maps each
  symbol of the theory page to its argument or attribute; and an FAQ whose answers link
  to the page that holds each fact.
- Two how-to guides: Troubleshoot chains that do not meet, indexed by the error or warning
  a run shows, with its cause, a check in code and the fix, and a chart from each warning
  to its remedy; and Make a run faster, which gives each lever with its effect, a figure
  of a replicate's cost, and a table of times measured by `benchmarks/run_faster.py`.
- A Gallery section of worked examples, executed when the site is built, each ending
  with its summary, a figure against a known or reference answer, and what its warnings
  say: the radial-velocity orbit of an exoplanet; a hierarchical model with the three
  Gibbs couplings; gradients from JAX, for which the `docs` dependency group adds JAX;
  Neal's funnel, which compares the random walk, HMC and a change of coordinates; and
  Checking the burn-in of an existing sampler, which couples a Metropolis sampler of
  one's own and chooses a burn-in from the total variation bound.
- Figures on existing pages: the automatic pipeline (Settings), what a `Result` holds,
  a pool's chunks and their random streams (Parallel runs), coupled HMC trajectories and
  a meeting step (Choose a kernel), what the lag and `k` trade (Choosing k, m and the
  lag), the estimates of Unbiased on average, telescopic beside emcee, and the two-mode
  target with its two initial distributions; Write a kernel adds a template of every
  member a kernel needs and a figure of the marginal check.
- The API reference is an index of one-line summaries grouped by section, with a page for
  each class, its attributes and methods, a page for `sample`, and a page for each module
  that the index lists, its functions and a table of its classes. The page of a class with
  two or more members lists them under "On this page".
- The API reference cites no internal requirement or decision numbers; where such a
  citation carried meaning, it links the page that explains it.
- The docstring of `telescopic.sample` describes each of its parameters, and that of
  `Estimate` its `level`.
- The docstrings of `sample`, `CoupledSampler.run`, `Result.estimate`, `Result.summary`,
  each kernel class and `testing.check_coupling` end with a short example, which the
  tests run.
- Every parameter that a docstring lists has a description, and the strict documentation
  build fails on a parameter that a docstring leaves out of its Parameters section or
  lists there without a description.
- Signatures in the API reference show the parameters' names and defaults, one per line
  when long, and the types stay in the docstrings, which state the type of every value
  that a public method or property returns. The types link to the documentation of
  telescopic, Python, NumPy and matplotlib.
- American spelling throughout the package, its tests and the site, with "Atchadé" spelled
  one way; codespell checks it in `scripts/verify.sh`, CI's lint job and a pre-commit
  hook.
- The Quickstart writes the lag as $L$ in its equations, defines the pilots and a
  consistent estimate where it first uses them, and says how to turn on the tail check.
- Theory opens with what it derives, writes the algorithm without the meeting time and
  defines it after, and says what the conditions of unbiasedness ask in practice before
  stating them.
- The kernels guide defines its coupling terms before its table, the result-fields
  reference says what Hill's estimate and the Clopper-Pearson bound measure, and the
  warnings reference when each warning is emitted; the docstring of `diagnostics.hill`
  gives the rule for ties.
- The guide to choosing an initial distribution links `initial.as_initial`, which reads
  `init`.
- Fixes from an audit of the whole package: a number argument of the wrong type raises
  `TypeError`, and one out of bounds `ValueError`, naming the argument; `names` must be
  distinct strings, one per coordinate; `Kernel.check_ndim` checks a kernel's dimension;
  variances are computed about the atoms' mean; tuning does not depend on the
  coordinates' scales; the engine advances up to 256 replicates at a time.
- Fixes from a second audit: a gradient that is not finite where the log-density is
  finite is taken as 0 where chains move, which keeps MALA and HMC exact, and raises
  with the point where they start, where MALA and HMC rejected such proposals and so
  sampled a restricted target; a run that meets one warns as it does, or when it ends on
  a pool, and `Result.n_grad_zeroed` counts them; the maximal coupling keeps each
  chain's law at draws where a log-density is infinite, and takes SciPy's Dirichlet
  laws; `check_coupling` swaps half the pairs, so that it catches a coupling that reads
  another row's state, and fails a NaN p-value; `check()` and the summary report a slow
  pair when every pair is censored; `hill` and `variance_share` check their values;
  every bounded number argument raises "must be in (low, high)", and `dual_averaging`,
  the TV and W1 bounds, the estimators, `SignedMeasure.mass`, `plotting.paths`,
  `Target(vectorize=)` and `pool` check what they were missing; a first Ctrl-C after the
  replicates, while the result is built, no longer loses the run, and a process that
  ignores Ctrl-C, or whose handler Python did not set, keeps its handler; the tuning
  pilot takes a third less time at d = 100, Gibbs sweeps less, and joint histograms take
  memory in proportion to the atoms (`SignedMeasure.mass` is sparse).
- Changes from a statistical audit against the source papers: `Result.estimate` builds
  its interval with the quantile of Student's t with $R - 1$ degrees of freedom instead
  of the normal quantile, whose 95% intervals covered 0.878 at $R = 5$ on an
  autoregressive chain, where Student's t covered 0.950; the stated
  guarantee of unbiasedness requires that the chain converge from the initial
  distribution; `Gibbs(coupling="crn")` uses common random numbers for pairs whose
  distance underflows to 0, which went to the maximal coupling; and the documentation
  corrects the meaning of the relative cost and the source of HMC's target acceptance
  rate, and describes `discrete_maximal` as serving kernels on finite state spaces, not
  a built-in kernel.
- Fixes of run-time defects: a vectorized log-density that returns shape `()` for one
  point, as SciPy's `multivariate_normal.logpdf` does, or any output that differs from
  the expected shape only by axes of length 1, is accepted; `Target` copies what its
  functions return, so one that reuses its output array no longer corrupts states; an
  `Independence` proposal whose `log_density` is NaN or `+inf` raises with the point
  instead of biasing the chain; the meeting-time quantiles of `Result.diagnostics()` and
  the summary cover every pair, `inf` (printed `> max_iter`) where one falls on a
  censored pair, and are observed meeting times (the inverted empirical CDF), so they
  change for runs without censoring too: the 90% quantile of meeting times 1 to 100 is
  90, not 90.1, and the median of an even number of pairs is the lower middle value;
  the summary's footer has `max_iter`; the survival curve of the meeting times ends at
  the fraction of pairs censored; `sample()` refuses fewer than 2 replicates before
  tuning; a `Result` with no replicates, Mixture weights whose sum overflows, a tuned
  mixture whose components differ in dimension, a kernel that drops its states'
  gradients, and `coupling="crn"` with conditionals whose `mean` and `cov` are methods
  raise a `ValueError` or `TypeError` that names the cause; MALA's coupled step no
  longer warns when its drift overflows.
- Input validation: an array argument that is not real numbers, such as a string (a
  numeric one included), `None`, a boolean, a complex number or a ragged list, raises
  `TypeError` naming the argument and the expected form, where NumPy's message named
  neither; real numbers held as objects, such as `Fraction`, `Decimal` or an object
  column of pandas, still convert to floats. `as_initial` raises its own `TypeError` for
  a ragged `init`. A flag that is not `True` or `False` (`vectorize`, `progress`,
  `strict`, `store`, `keep_paths`), and an `args` that is not a tuple or a list, raise
  `TypeError` naming the argument, and so do a target or a kernel that is not a
  `Target` or `Kernel` instance, such as a bare log-density passed to `engine.run` or a
  kernel class in a `Mixture`. `SignedMeasure` checks its arrays: `atoms` and `weights`
  that are not real numbers raise `TypeError`, and wrong shapes or a replicate index
  that is not an integer in range raise `ValueError`. Its attributes are read-only views
  of the arrays passed in, so they cannot be written through; the arrays passed in, such
  as those of the `Replicates` that `engine.run` returns, stay writable: the package
  never writes to them, and a user who does changes the measure. `unbiased_variance`
  and `unbiased_covariance` of a scalar raise `ValueError`.
  `CoupledSampler.meeting_times` refuses `max_iter=None`, so the pilot is always capped,
  and `slow_pair_threshold` checks that `lag` is at least 1 and `m` at least 0.
- A target function's output that is not numbers, such as `None` or a string, at one
  point among good ones raises `ValueError` naming the function and the point; an emcee
  `(log_prob, blobs)` tuple is told that derived quantities come from `Result.estimate`.
  A pointwise function whose outputs differ from point to point only by axes of length
  1, such as a float at some points and SciPy's `logpdf` of shape `(1,)` at others, is
  accepted, and one evaluated on no points returns an empty array. A complex output
  with an imaginary part of exactly 0 is its real part, and any other complex output
  raises; floating outputs narrower than float64, as JAX returns by default, emit one
  `InputWarning` per target that names their dtype.
- When `names` and the initial distribution differ in dimension, the error names the
  dimension the initial distribution draws; tuning chains whose covariance overflows,
  on a target flat in some direction or with scales near the float64 limit, raise an
  error that says so, instead of NumPy's overflow warnings and "cov must be finite".
- Tuning a MALA or HMC step size no longer raises when a pilot chain ends where the
  gradient is not finite but the log-density is: its dual-averaging chains take that
  gradient as 0, as runs do wherever chains move.
- The package ships a `py.typed` marker, so type checkers such as mypy and pyright read
  its annotations, and its metadata lists the supported Python versions (3.11 to 3.15),
  that it runs on any operating system, that it is typed, and a link to its issues.
- An `Independence` chain at a point where the target and the proposal both have zero
  density, such as a start outside the support of a bounded proposal, accepts any
  proposal of finite density, as the other Metropolis kernels do; it rejected every
  proposal, with a NumPy `RuntimeWarning`.
- Fixes and checks of a hardening pass, now recorded and tested: a `Mixture` never
  applies a component of weight 0, which the largest uniforms could select where
  rounding left the cumulative weights below 1. `Gibbs(coupling="crn")` refuses a
  conditional whose `mean` is not a vector of its block's size, where a scalar was
  added to every coordinate. `weighted_quantile` refuses values or weights that are not
  finite, `choose_k` meeting times that are not positive integers or `inf`,
  `SignedMeasure.mass` a cell that is not an integer, which it truncated, `hill` values
  that are not finite, and `testing.random_draws` the seeds that a run refuses;
  `plot_marginals` and `plot_corner` check `bins` and the number of replicates before
  opening a figure. `Result.merge` takes the kernel, initial distribution, tuning report
  and pilot meeting times of the other result where the first has none. The warning
  about disagreeing tuning chains also fires where an R-hat is NaN, which hid a
  disagreement in another coordinate: it names those coordinates, which the pilot never
  moved in, and reports the largest finite R-hat.
- The warning that the tuning chains disagree says that the chains may also not have
  converged, and the documentation of `TuningReport.rhat`, `tuning_disagreement` and
  `CoupledSampler.tune` says that chains that agree do not show that the target has one
  mode.
- The documentation states that an automatically tuned `Independence` proposal covers
  only the modes its tuning chains reached, so a run on well-separated modes can be
  confidently wrong without a warning; the failure-modes tutorial shows such a run and
  two checks that help.
- `Independence`'s `proposal` is typed as any object with `sample` and `log_density`,
  as it already behaved, so type checkers accept a custom proposal.
- The documentation states that the default range of `Result.histogram` biases every
  bin, and that `CouplingReport.passed()` fails a correct coupling with probability up
  to about 4 `alpha`.
- An `Independence` proposal drawn where the proposal's own `log_density` is `-inf`,
  such as a draw clipped onto the edge of an open support, is rejected; it was accepted
  and its chain never left it. The documentation states that `log_density` is the
  normalized density of what `sample` draws, positive wherever `sample` can land.
- The Student-$t$ log-density of `MultivariateT` is finite, without a NumPy warning, at
  points whose squared distance from the mean overflows float64, beyond about 1.34e154
  scale units; it was `-inf` there. This holds for scale matrices above about 1e-307 and
  a finite offset `x - mean`: for a smaller scale matrix the value stays `-inf`, and
  where the offset itself overflows it stays NaN, each with a NumPy warning.
- The documentation states that an `Independence` proposal must be positive wherever the
  target is: used alone, the kernel never reaches the part of the target's support that
  the proposal misses, so the estimates are biased without a warning, and a chain
  started where the proposal is 0 and the target is not never moves.
- The documentation states what an `Independence` proposal with lighter tails than the
  target does: with unbounded weights $\pi/q$, a run usually gives too little mass to
  the region where the weights are large, with error bars that are too small and often
  without a warning; the kernels guide has a measured example.
- The docstrings of `sample()` and `CoupledSampler.run` say that their estimates are
  unbiased unless `max_iter` censors a pair, which biases them, or a Ctrl-C interrupts
  the run, which leaves them consistent.
- The warnings about late pairs, a replicate dominating the variance, heavy-tailed
  meeting times and slow pairs end with the remedy in a few words, as the warning about
  censored pairs did. A slow pair seen as it happens says that the run waits for it,
  and for a replicate that a first Ctrl-C lets it finish. The warning about tuning
  chains that disagree advises an initial distribution that covers every mode only
  unless the one given already does.
- `Result.diagnostics()` reports `variance_share_replicate`, the index of the replicate
  that holds the largest share of the variance of an estimate, and the variance warning
  names it.
- A replicate or pilot pair that starts where the target density is zero is reported
  as soon as it starts, in this process, instead of when the run ends; the slow-pair
  warning of such a pair says so, the censoring warning no longer suggests running
  without a cap after such starts, and a pilot that cannot choose `k` names them instead
  of advising a wider initial distribution. `engine.Status` carries the number of
  replicates started at zero density so far, the first of them, and whether the
  slowest pair is one of them.
- The memory warning compares the estimated peak of a run and its first estimates, about
  three times the stored atoms and distances, with its threshold of 1 GB, and states both
  figures, with twice the peak as its upper end in one or two dimensions, where few
  repeated atoms can make the estimates take up to about five times the stored size;
  `telescopic.engine.stored_bytes` computes the stored size, and refuses steps that are
  not non-negative integers.
- `progress=True` also shows the progress of tuning: the steps of the adaptive pilot
  chains and, for MALA and HMC, of the step size's dual averaging.
- Changes to `Result` ruled before the first release: the last bin of a histogram is
  closed, as in `numpy.histogram`, so an atom on the upper edge of `range` is counted,
  and the last edge of the default range is no longer nudged up; the TV bound and its
  value at `k` count a censored pair as meeting at its cap plus 1, since its chains were
  compared at the cap, which raises the bound by $1/R$ per censored pair at each
  $t \le$ cap $- L$ where $L$ divides cap $- L - t$, and
  `telescopic.diagnostics.tv_bound` asks for a censored pair as its cap plus 1;
  `Result.interval` is renamed `Result.credible_interval`, with no alias, and
  `Estimate.interval` is an array of shape `(2,)` or `(2, p)`, lower ends first,
  instead of a tuple of two arrays;
  `Result.quantile` and `Result.credible_interval` take a function `h`, as `estimate`
  does, for the quantiles of a derived quantity; a `Result` prints as one line of its
  settings, such as `Result(R=100, d=2, k=63, m=630, lag=63, censored=0,
  interrupted=False)`.
- A pair censored at a `max_iter` equal to the slow-pair threshold now raises the
  slow-pair warning, since its chains were compared, unmet, at the threshold.
- The summary shows as an HTML table in notebooks, its footer a list with one warning
  per item. Its text keeps the lines below the table within 80 characters, with the
  kernel on a line of its own and its floating-point parameters to 4 significant
  figures, and sizes each column of the table to its entries.
- `plotting.paths` draws $X$ in magenta and $Y$ in teal, the documentation's chain
  colors, and a pair in the dark ink of met chains from its meeting time on; the colors
  are `plotting.CHAIN_X`, `CHAIN_Y` and `MET`. A legend says which line is which, and in
  one dimension the time axis has integer ticks.
- The pool of worker processes that telescopic starts, with the semaphores of its stop
  event, is freed when the caller drops an error raised in a worker. A reference cycle
  held them until a later garbage collection, which on Python 3.11 and 3.12 can warn
  that the resource tracker was called reentrantly and leave the semaphores to leak.
- Each public module of the package lists in `__all__` the names that the API reference
  documents, so a star import from `telescopic.diagnostics`, for example, and `help()` on
  it no longer list the helpers that the module imports.
- A sampler built with `grad` and a kernel that evaluates it compares `grad` with
  central differences of `log_prob` along 8 lines through draws of the initial
  distribution, before tuning, and emits an `InputWarning` with the size of the
  disagreement in nats where they disagree beyond rounding, or when it could compare no
  line. It costs 40 evaluations of `log_prob` and 8 of `grad` at any dimension for
  float64 values, and 48 draws of the initial distribution, draws from a random stream
  of its own and changes no result; `check_grad=False` on
  `CoupledSampler` and `sample` turns it off, and `CoupledSampler.gradient_check`, a
  `diagnostics.GradientCheck`, records what it compared. An error raised inside the
  check keeps its type and message, with a note that it was raised in the check.
- `Gibbs(coupling="crn")` draws a block of several coordinates, or of one without `ppf`,
  from each chain's own conditional with generators in the same state, so each chain
  keeps its conditional's law; a pair of chains takes a common uniform or these
  generators by its own two conditionals, so a replicate's output does not depend on the
  other replicates in its batch. It took such a conditional to be the normal with its
  `mean` and `cov`, which gave a conditional that is not normal the wrong law in the
  coupled step only, and it refused conditionals without a `mean` and a `cov` that are
  values, such as SciPy's frozen `dirichlet`, whose `mean` and `cov` are methods,
  `wishart`, which has no `cov`, and `multivariate_t`, which has neither. Blocks of one
  coordinate with `ppf`, and the maximal coupling, give the same numbers as before.
- `Draws.child(row)` returns a new child of a row's generator, which does not move the
  row's stream: two draws from it can read the same numbers, as the Gibbs kernel's common
  random numbers do.
- A request of `Draws` for no rows returns an empty array. It raised `ValueError` when it
  asked for at least two numbers per row more than the buffer held, as for two normals
  per row of replayed draws without normals.
- `import telescopic` no longer imports `scipy.stats`, `scipy.optimize` and
  `scipy.integrate`: the functions that use them import them at their first call. That
  shortens the import, and with it the start of each worker of a process pool; the first
  call that needs `scipy.stats`, such as the end of the first run of `sample`, pays its
  import once.
- `Result.cov` weights the atoms in blocks of 1 MiB, so its peak memory is about the
  atoms' size plus a block rather than twice the atoms; `cov` can differ from before in
  the last bits.
- `Result.quantile` gathers one coordinate at a time instead of copying the atoms, which
  lowers its peak memory.
- `Result.var`, `Result.std` and the diagnostics share each replicate's moments,
  computed once, so `summary()` centers the atoms once; `var` and `std` can differ from
  before in the last bits.
- `SignedMeasure` requires `replicate` in nondecreasing order, each replicate's atoms
  consecutive, and raises `ValueError` otherwise; its sums share the weights and hold
  8 bytes per atom fewer.
- With a vectorized target (`vectorize=True`), RandomWalk, MALA, HMC and the tuning
  pilot compute their products of a batch of chains with a matrix by BLAS: whole runs of
  256 replicates on a Gaussian of 200 dimensions took 2.1 times less processor time with
  RandomWalk, whose pairs all ran to the iteration cap, and 3.4 times less with MALA.
  Such a run repeats bitwise only with the same seed and settings, `pool` and
  `n_workers`, BLAS build and number of BLAS threads; runs of other lane counts, pools,
  merges and later calls of a sampler, and runs on workers, which use one BLAS thread,
  against runs in a process with more, can differ by rounding, which can move a
  replicate's meeting time and its whole output, while the estimates agree within their
  error bars. Seeded outputs of vectorized runs change likewise. A target evaluated
  point by point keeps every bitwise guarantee. `couplings.reflection_maximal` takes
  `blas=True` to do the same.
- The guide "Check and set a step size" names a resonance of HMC's leapfrog on
  Gaussians, on which a given `n_steps`, or a given `cov` that does not whiten the
  target, can put the automatic step. With MALA or HMC, the error raised when `k` cannot
  be chosen carries a note that points to it.
- The documentation's pages are split by task. Start holds Install, the Quickstart and
  Coming from emcee; Unbiased on average is the second tutorial; the how-to guides write
  the log-density, choose an initial distribution, a kernel and a step size, set the run's
  arguments, estimate, plot, save, load and merge, read meeting times, run in parallel and
  write a kernel; Reference adds the fields of a result and the warnings. The addresses
  `getting-started`, `tutorials/beside-emcee`, `guide/targets`, `guide/results` and
  `guide/diagnostics` are gone.
- `couplings.reflection_maximal`, which the coupled steps of RandomWalk, MALA and HMC
  call, reflects with one product with the covariance factor instead of two: a call at
  256 rows took 1.08 to 1.38 times less time at d = 2 to 200. Seeded outputs of their
  coupled runs change: in the last bits for RandomWalk and MALA used alone; for kernels
  whose chains come close without meeting, such as HMC or a `Mixture` with a contracting
  component, a meeting time can move, and with it a replicate's estimates (one of 100 on
  a logistic regression of 6 dimensions with HMC, which moved the estimates by up to
  0.075 standard errors).
- `MALA` computes its step and coupled step in whitened coordinates: 3 products of a
  row with a $d \times d$ factor per step and 7 per coupled step, against 7 and 14. A
  single step took 0.66 to 0.76 times the time at d = 100 and 200, and a coupled step
  0.80 to 0.82 times at d = 100 (medians of four benchmark runs on a dense vectorized
  target, with the form as prototyped). It is the same kernel; seeded outputs of runs
  that step MALA change in the last bits.
- The tuning pilot draws its normals and uniforms 256 steps at a time instead of at
  every step, which made it 1.24 to 1.32 times faster on a Gaussian target at d = 2 to
  100. Its outputs are unchanged.
- `Independence` computes its weights with fewer operations per step, and a Student-t
  `MultivariateT` its normalizing constant once: a one-lane run with a Student-t
  proposal at d = 20 took 1.12 times less time. Its outputs are unchanged.
- A request for random numbers takes less time: on a nearly free target at d = 2, the
  time in requests per step of dual averaging (4 chains), or of the engine or a kernel
  at one lane, fell by 5 to 17 µs, about a third, in every run. The median time of a
  whole step was 0.89 to 0.95 times as long, but single runs ranged from 0.79 to 1.35
  times; at 256 lanes no change was measured. Outputs are unchanged.
- `CoupledSampler.resume(result)` continues a returned, loaded or merged result on a new
  sampler: it adopts the result's seed, replicates, settings, pilot and tuning, and the
  next `run` completes the replicates an interrupted run never started, then continues
  above the highest index requested. It checks the dimension, the kernel's class, an
  `rng` given to the constructor and the names; the target and the kernel's parameters
  are the caller's to match. An untuned kernel, as a loaded result needs, is tuned again
  from the result's seed; an `InputWarning` says when the kernel's tuning or description
  differs from the result's.
- Proposal and coupling objects: `kernels.MetropolisHastings(proposal, coupling)` with
  the proposals `RandomWalkProposal`, `LangevinProposal` and `IndependenceProposal`, and
  the couplings `couplings.Reflection`, `couplings.Maximal` and `couplings.Shared`, each
  of which supports only the proposals it was published for. `RandomWalk`, `MALA` and
  `Independence` are built on them, and their seeded outputs are unchanged bit for bit.
  `RandomWalk(coupling=...)` also takes `Reflection()` or `Maximal()`;
  `RandomWalk.coupling` and `Independence.proposal` can no longer be reassigned.
- An error during the replicates, such as one of the log-density, no longer loses the
  replicates finished before it. The same exception is raised again with one note:
  `engine.run` attaches the finished replicates as `telescopic_replicates`, and
  `CoupledSampler.run` and `sample` keep them and attach the result of all the sampler's
  replicates as `telescopic_result`, whose next `run`, or `resume`, starts with the
  missing ones. The replicates in progress at the error are listed in
  `Replicates.abandoned` and `Result.abandoned`, saved, and named in the summary until
  they run. On a pool the error stops the run as a first Ctrl-C does; an error that does
  not unpickle becomes a `RuntimeError` with the worker's traceback in a note, instead of
  breaking a process pool.
- Each atom records the time at which it was recorded, `Replicates.time` (int32), and
  `Result.chains()` returns the averaged states of each kept replicate as chains of equal
  length. `max_iter` must be at most 2**31 - 1 where times are stored, and a stored atom
  costs 8d + 20 bytes instead of 8d + 16.
- `Result.to_datatree()` returns the chains of `Result.chains()` as ArviZ data, one
  variable per parameter name with the replicate indices and times as coordinates, as an
  `xarray.DataTree`; it needs ArviZ 1.0 or newer, which needs Python 3.12 and NumPy 2,
  through the new extra `telescopic[arviz]`.
- `keep` on `CoupledSampler.run`, `sample` and `engine.run` (and `engine.Settings.keep`)
  stores the signed measures and distances of the replicates of index below `keep` only,
  and the moments of every replicate (`Replicates.center` and `Replicates.moments`), from
  which `mean`, `var`, `std` and `cov` (up to 100 dimensions) come; `estimate`, the
  quantiles, the histograms and their plots come from the `n_kept` kept replicates
  (`Result.keep`, `Result.n_kept`), and the summary and the repr name the replicates
  behind each figure. The memory warning counts the moments.
- The variance share of the diagnostics takes each replicate's second moments about the
  mean estimate instead of the atoms' mean, which changes its values.
- Results are saved in schema 2, which names the estimator family and keeps `keep`, the
  times, the moments and the abandoned replicates; files of schema 1 load with their
  times rebuilt.
- `HMC` jitters its step by default: each trajectory takes a step drawn uniformly
  between `(1 - jitter)` and `(1 + jitter)` times `step_size`, the same for both chains
  of a pair, with `n_steps` fixed by `step_size`, and the automatic step is tuned on the
  jittered kernel. The new argument `jitter`, in [0, 1), is 0.5 by default and shown in
  the repr; `jitter=0` gives the fixed-step kernel, bit for bit. The jitter keeps the
  step off the leapfrog's resonance: on the Gaussians where a given `n_steps`, or a
  given `cov` that does not whiten the target, left pilot pairs unmet, `k` is chosen. Every seeded output of
  `HMC` with the default changes, and the note on the error raised when `k` cannot be
  chosen now suggests the default jitter for HMC with `jitter=0`.
- `State` has a fourth field, `extra`: arrays of one kernel, batch first, such as a
  momentum or a cache. A kernel names its Markov fields in `Kernel.markov_fields` and
  gives their initial values in `Kernel.init_extra`, which `init_state` attaches and
  checks for every Markov field; a pair
  meets when its positions and Markov fields are equal. Kernels, `State.take`,
  `State.put` and `Mixture` carry unchanged the fields they do not know, a `Mixture`
  names component `i`'s fields `"i/<name>"` and refuses components with Markov fields,
  and `check_coupling` counts meetings on the Markov state and counts as stale the chains
  whose caches change their next step. No shipped kernel has such fields, and every
  seeded output is unchanged. Code that unpacks `dataclasses.astuple(state)` into three
  names breaks.
- `Independence` keeps log q at each chain's position in the chain's state, with the point
  at which it was computed, and uses it only where that point is the position bit for
  bit: a step and a coupled step evaluate the proposal's `log_density` at the proposals
  and at the states without a valid value, usually n rows where they were 2n and 3n, and
  with `MultivariateT` every seeded output is unchanged. `Proposal.init_extra` gives a
  proposal's own fields.
- A `wide` warning when the tuning pilot shows an initial distribution more than 30
  times wider than the target, emitted when tuning runs and listed by `check` unless
  the run's `k` exceeds the pilot rule's:
  `TuningReport.initial_width` and `PilotRun.initial_width` hold the geometric mean over
  coordinates of the ratio of the standard deviations of the initial draws to the
  pilot's, `PilotRun.initial_var` the draws' variances, and `diagnostics.wide_start`
  words the warning. The guide on settings shows a confirmation round of pilot pairs at
  lag `k` as an option.
- `plotting.survival(meeting_times, lag, ax=None, *, max_iter=None, label=None)` draws
  the survival function of an array of meeting times, such as
  `CoupledSampler.meeting_times` returns, into a given axis, so that several runs share
  one; a censored pair (`inf`) counts up to `max_iter`, as in
  `plotting.meeting_times`, which now draws its curve with it.
- `Result.merge` takes any number of results, `a.merge(b, c, d)`, and joins them in one
  pass.
- `CoupledSampler.run(n, start=i)` runs the replicates of indices `i` to `i + n - 1`, so
  that separate samplers with one seed and the same settings run the ranges of one run.
- Checkpoints: `sample(..., checkpoint=directory)` and
  `CoupledSampler.run(..., checkpoint=directory)` write the run's plan (seed, settings,
  tuning report, pilot and the version of telescopic) and then its replicates as they
  finish, every 256 in this process and each chunk on a pool, each file renamed into
  place once whole. The same call, with the same `rng`, adopts the directory's plan,
  reads the replicates of its call stored there and runs the others, so it completes a
  run whose process was killed. `CoupledSampler.plan(n, ...)` fixes the settings without
  running replicates and writes them as a plan of `n` replicates, for the tasks of a
  cluster job, which run their ranges with `start`, also on `sample`;
  `Result.load(directory)` merges every replicate a checkpoint holds, and warns when
  tasks tuned their kernel differently from the plan, as on another type of CPU.

### Changed

- `diagnostics.tv_bound`, `diagnostics.w1_bound`, `Result.tv_bound` and
  `Result.w1_bound` return the pair `(bound, standard_error)`, the standard error being
  that of the average over replicates of each pair's term; the bounds are unchanged, bit
  for bit. `diagnostics.w1_bound` takes `distance_owner` first, as
  `engine.Replicates` holds it, since the error needs each record's replicate.
  `plot_tv_bound` draws a band of two standard errors. Code that used the single array,
  or the former arguments of `diagnostics.w1_bound`, breaks.
