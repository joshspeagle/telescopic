# Published Stan models

Run the automatic mode with its defaults on 40 models of
[posteriordb](https://github.com/stan-dev/posteriordb) through BridgeStan, and compare the estimates
with reference draws (#94). The targets are the models on their unconstrained scale: hierarchical
models, regressions, mixtures, time series, Gaussian processes and a differential equation.

The 24 development models, with 2 to 88 dimensions, guided the changes of #271 to the automatic
mode. The 16 held-out models were chosen before the warp for several scales was written. A first
look at 12 of them, on an earlier version of the changes, found two that failed, `pilots` and
`accel_splines`. Both led to changes and count as development models since, and so does
`multi_occupancy`, one of whose runs led to another. The method uses the log density, its gradient
and the starting draws, and nothing else of a model.

## Setup

- **Starts.** `stan` is uniform on (-2, 2) in every coordinate, Stan's default. `wide` is
  independent normals at the posterior mean with 3 times the posterior standard deviation. It takes
  both from the reference, so the `stan` rows are the ones a user can expect to repeat.
- **Runs.** Seeds 20261201 to 20261220, each tuned from scratch, with 100 replicates. The two starts
  share seeds, and on 20 models a seed gives nearly the same estimates from both (correlation above
  0.9), so their 40 runs count as about 20 there.
- **Budget.** For one run, 20 million evaluations, or as many as take 900 seconds if that is fewer.
  One evaluation gives the log density and its gradient. Tuning and pilot count.
- **Quantities.** For each parameter, and on some models each transformed parameter: its mean, its
  second moment about the reference mean, and P(x < q) at the reference's 5%, 50% and 95% quantiles.
  The 11,566 fitted values of `election88` are left out.
- **References.** posteriordb's draws for 21 models. For the other 19, 10,000 draws from our own
  NUTS runs (100,000 thinned by 10), with R-hat at most 1.01 and an effective sample size of at
  least 1,000. Seven of the held-out ones miss posteriordb's stricter criteria, by a few divergences
  or by autocorrelation: `election88` (33 divergences in 100,000 draws), `irt_2pl` (14), `pilots`
  (2), `multi_occupancy` (1), `seeds_centered` (1), `radon_slopes_c` and `accel_splines` (one stuck
  chain left out). Centered models that NUTS did not sample well were sampled in an equivalent form
  that is non-centered, or partly so.

## Rules

A model with a start holds when all four are met.

1. At least 18 of 20 runs finish.
2. At most one run has a posterior mean more than 4 standard errors from the reference.
3. The average of the runs agrees with the reference: no quantity has a p-value below 0.001 divided
   by the number of quantities.
4. The nominal 95% intervals cover the reference, and the average of the other runs, in at least 90%
   of cases or within 3 standard errors of 95%. This is checked for the means, the second moments
   and the probabilities separately.

A model stops early once rule 1 or 2 can no longer be met. Rules 1 to 3 were fixed before the first
run. The early stops and the limit in rule 4 were set after the first runs on 0.5.0 and before any
run with the changes of #271. The first version of the limit ignored that all runs share the error
of what they are compared with, and failed up to 37% of simulated sets of runs that were right by
construction. Of two corrections, one still failed too many of them and the other let standard
errors pass that were too small. The limit here fails 1.5% of them and catches standard errors that
are 30% too small in 89%. The average of the other runs is weighted by their precision.

After these runs, `telescopic.testsuite` raised the limit of rule 2 for a model with more than 24
means, so that a run of right estimates exceeds it with probability at most 0.003 (4.6 standard
errors at 200 means). No verdict of the runs published here changes.

## Run it

The models, their references and these rules are part of `telescopic.testsuite`. BridgeStan, in the
extra `telescopic[stan]`, needs a C++ compiler.

```python
from telescopic import testsuite

report = testsuite.run(["dogs", "nes_logit"], folder="WORK")  # "stan" runs every model
print(report.table())
path = "benchmarks/results/stan-posteriordb-laplace.json.gz"
print(testsuite.Report.load(path).table())
```

## Result

Finished and Evaluations (median over the runs, tuning included) are for the last version. A cell
that fails shows the first rule it fails: "does not finish" is rule 1, "wrong means" rule 2, "error
bars" rule 4.

The 24 development models:

| Model | Start | 0.5.0 | b6c9ecc | With #271 | Finished | Evaluations |
|---|---|---|---|---|---:|---:|
| `eight_schools_c` | stan | holds | holds | holds | 20 / 20 | 33k |
| `eight_schools_c` | wide | holds | holds | holds | 20 / 20 | 26k |
| `eight_schools_nc` | stan | holds | holds | holds | 20 / 20 | 18k |
| `eight_schools_nc` | wide | holds | holds | holds | 20 / 20 | 18k |
| `seeds` | stan | wrong means | wrong means | holds | 20 / 20 | 27k |
| `seeds` | wide | error bars | error bars | holds | 20 / 20 | 27k |
| `surgical` | stan | does not finish | does not finish | holds | 20 / 20 | 28k |
| `surgical` | wide | does not finish | does not finish | holds | 20 / 20 | 21k |
| `radon_c` | stan | does not finish | does not finish | holds | 20 / 20 | 153k |
| `radon_c` | wide | not decided | not decided | holds | 20 / 20 | 111k |
| `radon_nc` | stan | does not finish | does not finish | holds | 20 / 20 | 108k |
| `radon_nc` | wide | does not finish |  | holds | 20 / 20 | 99k |
| `rats` | stan | does not finish | does not finish | holds | 20 / 20 | 173k |
| `rats` | wide | not decided | not decided | holds | 20 / 20 | 124k |
| `mix2_collapse` | stan | error bars | holds | holds | 20 / 20 | 55k |
| `mix2_collapse` | wide | holds | holds | holds | 20 / 20 | 65k |
| `normal_2` | stan | holds | holds | holds | 20 / 20 | 15k |
| `normal_2` | wide | holds | holds | holds | 20 / 20 | 16k |
| `gp_pois` | stan | does not finish | holds | holds | 20 / 20 | 58k |
| `gp_pois` | wide | does not finish | holds | holds | 20 / 20 | 55k |
| `accel_gp` | stan | does not finish | does not finish | holds | 20 / 20 | 5.5M |
| `accel_gp` | wide | does not finish |  | holds | 20 / 20 | 5.5M |
| `garch11` | stan | holds | holds | holds | 20 / 20 | 23k |
| `garch11` | wide | error bars | holds | holds | 20 / 20 | 23k |
| `arma11` | stan | holds | holds | holds | 20 / 20 | 22k |
| `arma11` | wide | holds | holds | holds | 20 / 20 | 14k |
| `hmm_example` | stan | holds | holds | holds | 20 / 20 | 14k |
| `hmm_example` | wide | holds | holds | holds | 20 / 20 | 14k |
| `hmm_drive_1` | stan | holds | holds | holds | 20 / 20 | 19k |
| `hmm_drive_1` | wide | holds | holds | holds | 20 / 20 | 18k |
| `lotka_volterra` | stan | not decided | holds | holds | 20 / 20 | 54k |
| `lotka_volterra` | wide | not decided | holds | holds | 20 / 20 | 34k |
| `mix2_ordered` | stan | holds | holds | holds | 20 / 20 | 16k |
| `mix2_ordered` | wide | holds | holds | holds | 20 / 20 | 15k |
| `diamonds` | stan | does not finish | holds | holds | 20 / 20 | 26k |
| `diamonds` | wide | holds | holds | holds | 20 / 20 | 26k |
| `mesquite` | stan | does not finish | holds | holds | 20 / 20 | 19k |
| `mesquite` | wide | holds | holds | holds | 20 / 20 | 21k |
| `kilpisjarvi` | stan | wrong means | holds | holds | 20 / 20 | 14k |
| `kilpisjarvi` | wide | holds | holds | holds | 20 / 20 | 13k |
| `earn_height` | stan | does not finish | holds | holds | 20 / 20 | 15k |
| `earn_height` | wide | holds | holds | holds | 20 / 20 | 13k |
| `nes_logit` | stan | holds | holds | holds | 20 / 20 | 12k |
| `nes_logit` | wide | holds | holds | holds | 20 / 20 | 12k |
| `dogs` | stan | holds | holds | holds | 20 / 20 | 13k |
| `dogs` | wide | holds | holds | holds | 20 / 20 | 13k |
| `blr` | stan | does not finish | holds | holds | 20 / 20 | 15k |
| `blr` | wide | holds | holds | holds | 20 / 20 | 35k |

The 16 held-out models. "First look" is an earlier version of #271:

| Model | Start | b6c9ecc | First look | With #271 | Finished | Evaluations |
|---|---|---|---|---|---:|---:|
| `pilots` | stan | does not finish | wrong means | holds | 20 / 20 | 206k |
| `pilots` | wide |  | wrong means | holds | 20 / 20 | 279k |
| `seeds_bugs` | stan | not decided | holds | holds | 20 / 20 | 23k |
| `seeds_bugs` | wide |  | holds | holds | 20 / 20 | 23k |
| `seeds_centered` | stan | not decided | holds | holds | 20 / 20 | 28k |
| `seeds_centered` | wide |  | holds | holds | 20 / 20 | 28k |
| `glmm_poisson` | stan | does not finish | holds | holds | 20 / 20 | 256k |
| `glmm_poisson` | wide |  | holds | holds | 20 / 20 | 33k |
| `glmm1` | stan | not decided |  | holds | 20 / 20 | 518k |
| `glmm1` | wide |  |  | holds | 20 / 20 | 492k |
| `radon_slopes_c` | stan | does not finish |  | holds | 20 / 20 | 1.1M |
| `radon_slopes_c` | wide |  |  | holds | 20 / 20 | 761k |
| `radon_hier_nc` | stan | does not finish | not decided | holds | 20 / 20 | 90k |
| `radon_hier_nc` | wide |  | not decided | holds | 20 / 20 | 64k |
| `irt_2pl` | stan | does not finish | not decided | holds | 20 / 20 | 4.9M |
| `irt_2pl` | wide |  |  | holds | 19 / 20 | 4.8M |
| `accel_splines` | stan | does not finish | not decided | does not finish | 12 / 15 | 8.4M |
| `accel_splines` | wide |  |  | does not finish | 11 / 14 | 9.5M |
| `multi_occupancy` | stan | does not finish |  | holds | 20 / 20 | 3.6M |
| `multi_occupancy` | wide |  |  | holds | 20 / 20 | 3.3M |
| `election88` | stan | does not finish |  | does not finish | 0 / 3 | 340k |
| `election88` | wide |  |  | does not finish | 0 / 3 | 340k |
| `dugongs` | stan | holds | holds | holds | 20 / 20 | 34k |
| `dugongs` | wide | holds | holds | holds | 20 / 20 | 23k |
| `dogs_hierarchical` | stan | holds | holds | holds | 20 / 20 | 12k |
| `dogs_hierarchical` | wide | holds | holds | holds | 20 / 20 | 12k |
| `kidscore` | stan | holds | holds | holds | 20 / 20 | 14k |
| `kidscore` | wide | holds | holds | holds | 20 / 20 | 14k |
| `logmesquite` | stan | holds | holds | holds | 20 / 20 | 16k |
| `logmesquite` | wide | holds | holds | holds | 20 / 20 | 16k |
| `nes1980` | stan | holds | holds | holds | 20 / 20 | 19k |
| `nes1980` | wide | holds | holds | holds | 20 / 20 | 18k |

A row marked "not decided" stopped short of 20 runs for its cost, and an empty one did not run. One
run on b6c9ecc (`seeds_bugs`, seed 20261201) was stopped by hand after 70 minutes and is not in the
results. The versions are 0.5.0 (29306f0), main after #290, #291 and #292 (b6c9ecc), and b6c9ecc
with the changes of #271. On b6c9ecc, `rats`, `radon_c`, `radon_nc` and `accel_gp` ran on the branch
before its last change, which concerns finite penalties.

## Reading

Of the 24 development models, 9 hold from both starts on 0.5.0, 18 on b6c9ecc and all 24 with the
changes of #271. Counting only Stan's start, those are 10, 18 and 24.

What changed the verdicts, by kind of model:

- **Linear regressions with an unknown noise scale** (`blr`, `mesquite`, `kilpisjarvi`,
  `earn_height`, `diamonds`) failed on 0.5.0 from Stan's start. The detector refused the right warp,
  for a misfit where the posterior has no mass or for rounding far from it, and the automatic mode
  took an unsuitable warp or a random walk. #291 fixed the detectors: `blr` and `diamonds` now get
  the right warp, and `kilpisjarvi` and `earn_height` mostly run from their mode without one.
- **Logistic random effects** (`seeds`, `surgical`) are not exactly Gaussian given their scale,
  which the Gaussian block warp needs. The Laplace block warp takes the mode and the curvature of
  the effects at each scale.
- **Several scales** (`radon_c`, `radon_nc`, `rats`): the Gaussian block warp takes one scale, and
  the Laplace block warp up to four.
- **The motorcycle Gaussian process** (`accel_gp`) has four scales and no mode that a search finds
  from these starts. A warm-up of Hamiltonian chains now reaches the bulk, and the scales are found
  there. The warp fits only roughly, so a tenth of the steps are Hamiltonian ones without it:
  without them chains that started in a region of 1% of the posterior at short length scales stayed
  there, and lscale_1 came out 3.2 and 3.8 standard errors high in the two runs made that way.

Where b6c9ecc already held, the cost is within 4% on most models. `gp_pois` fell from 2.1 million
evaluations to 58,000. The search for scales now runs wherever no exact warp is found and the
Gaussian at the mode fits poorly. `lotka_volterra` and `glmm1` pay for it without a gain: 2.1 and 4
times the evaluations from Stan's start (`glmm1` against 3 runs on b6c9ecc).

A `ConvergenceWarning` does not tell right from wrong here: 675 of the 1,542 finished runs with the
changes give one, mostly because the search for a mode found none before the warp was found.

The held-out models are the fair test, since no choice was made on them before the first look.
`glmm1` and `radon_slopes_c` had been tuned once on a draft, without comparing estimates.

Of the 16, 5 hold from both starts on b6c9ecc and 14 with the changes. On b6c9ecc 8 others finish on
none of 3 seeds from Stan's start, and 3 stopped short of a verdict. Thirteen led to no change of
the method, and 12 of those hold from both starts. The other is `election88`.

Two of them failed at the first look and count as development models since. `accel_splines` had one
finished run there, with four wrong means:

- **`pilots`** kept MALA (a random walk that follows the gradient) because its pairs met soon, while
  it hardly visited the lower tail of one scale. The search for scales after the warm-up now runs
  even then. It also takes the full Newton step in a block that bends little along one direction, as
  centered models do.
- **`accel_splines`** has scales that differ much from its spread at the starts. The warm-up of 320
  iterations stopped 30 to 65 below the reference's median log density, and the search looked for
  scales in the wrong place. The warm-up now goes on, up to 8 times as long, while most of its
  chains still climb.

A third, `multi_occupancy`, failed on one seed of ten in a later round. About 0.14% of its posterior
lies at very small values of one scale. The short pilot that fits the kernel through the warp had
slid into it with all four chains, the step was tuned for that place, and pairs no longer met
elsewhere. Such a pilot is now left out when its fit sees far less of the posterior than the fit
before it and hardly reaches the bulk.

`accel_splines` still does not finish often enough: 12 of 15 runs from Stan's start do, and 11 of 14
from the wide one. No finished run has a wrong mean. The warps it used fit badly on every seed:
independent draws of the fit have an effective share (from their importance weights) of at most 9%.
In the unfinished runs the scales differ from seed to seed or no set is accepted, and pairs then
meet too late. The MALA fallback does not finish on those seeds either (2 of 2 tried).

`election88` does not finish: its likelihood is slow, so 900 seconds allow 340,000 evaluations, and
tuning alone needs more. Stan's default run, 4 chains of 2,000 iterations, would take about 2
million at the 250 gradients a draw of the reference run, a rough figure since that run had a target
acceptance of 0.99. One extra run from Stan's start with a budget of 6 million finished at 3.5
million, with all 90 means within 2.8 standard errors of the reference and a warning about its error
bars. It does not count for the verdict.

These two and three costly models that hold (`irt_2pl`, `accel_gp`, `multi_occupancy`) are the ones
that no warp fits. #294 follows them up.

Where the numbers use the reference: the comparison itself, the `wide` start, and two diagnoses on
`accel_gp`: the resolution of the grid of four scales was chosen by how often a proposal is accepted
at reference draws, and the steps without the warp were tested on chains started at reference draws.
When the warm-up goes on was chosen on `accel_splines` by how close its log density comes to the
reference's. No run sees the reference otherwise.

On `seeds_centered` the runs agree better with a longer check than with the reference: sigma has
mean 0.3310 ± 0.0006 over the 40 runs, 0.3315 ± 0.0005 over 480,000 NUTS draws of the non-centered
form, and 0.3375 ± 0.0018 in the reference, which sampled the centered form.

On `accel_gp` too, the reference is slightly off for one length scale. lscale_1 has mean 0.08015 ±
0.00015 in the reference and 0.08045 ± 0.00005 over 240,000 NUTS draws (406 divergences). Two of the
40 runs are past 4 standard errors from the reference there, one from each start (4.1 and 4.2), and
both are 3.6 from the longer run. The mean of the 40 runs is 0.08041 ± 0.00006.

On `irt_2pl` the largest deviations from the reference all have the same sign. The model's abilities
and difficulties share a location, and the reference's is slightly off: against 160,000 other NUTS
draws the 39 finished runs deviate by 0.04 standard errors on average, with a root mean square of
1.04.
