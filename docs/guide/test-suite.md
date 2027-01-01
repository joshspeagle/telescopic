---
file_format: mystnb
kernelspec:
  name: python3
---

# Test on known problems

{mod}`telescopic.testsuite` holds 54 problems whose answers are known: the
{mod}`telescopic.examples`, synthetic targets that are curved, multimodal, hierarchical or badly
scaled, and 40 published Stan models. Load one to test a kernel, a coupling or another
sampler, or run a set as it is configured and see which problems hold.

## Load a problem

{func}`~telescopic.testsuite.names` lists the problems, all of them or those with a tag,
and {func}`~telescopic.testsuite.load` builds one:

```{code-cell} ipython3
from telescopic import sample, testsuite

print(testsuite.names("synthetic"))
problem = testsuite.load("normal_means", d=10)
print(problem.ndim, list(problem.starts))
```

A {class}`~telescopic.testsuite.Problem` has the log-density and its gradient, named
initial distributions, and reference values with their standard errors. Its `check`
compares a run with the reference:

```{code-cell} ipython3
result = sample(
    problem.log_prob, problem.initial, grad=problem.grad, vectorize=True, rng=1
)
comparison = problem.check(result)
print(comparison)
```

`z` is the difference in combined standard errors, and `comparison.ok` says whether every
mean is within 4 of them. With more than 24 means the limit is higher, 4.6 at 200 and 5.0 at
1,000, so that a run of right estimates exceeds it with probability at most 0.003 whatever
their number.

## Test another sampler

`problem.quantities(x)` gives the functions whose expectations the reference holds, one
row for each row of `x`. Pass `check` their estimates and standard errors from any
sampler. Exact draws, which some problems have, stand in for one here:

```{code-cell} ipython3
import numpy as np

draws = problem.quantities(problem.draws(10_000, np.random.default_rng(2)))
print(problem.check(draws.mean(axis=0), draws.std(axis=0) / 100).ok)
```

Draws of a Markov chain need a standard error that allows for their autocorrelation.

## Run a set as configured

{func}`~telescopic.testsuite.run` takes names, tags or problems. It runs each problem from
its starts with 20 fixed seeds and 100 replicates each, tuned from scratch every time.
Two seeds are enough to see it work:

```{code-cell} ipython3
report = testsuite.run(["gaussian", problem], seeds=2)
print(report.table())
```

With all 20 seeds, a problem holds from a start when four rules are met:

1. At least 18 of the 20 runs finish within the problem's budget of evaluations.
2. At most one run has a mean more than 4 standard errors from its reference, or more than
   the higher limit that `comparison.ok` takes with over 24 means.
3. The average of the runs agrees with the reference.
4. The 95% intervals cover the reference, and the average of the other runs, in at least
   90% of cases or within 3 standard errors of 95%.

The sampler gets the log-density, its gradient and the starting draws, and nothing else of
a problem. The `"wide"` and `"matched"` starts are built from the reference, as the table
marks, so the other start shows what to expect on a problem of your own. `"matched"` runs
only when `starts` names it.

A whole set can take hours. `folder` saves each run as it ends, and the same
call continues a set that was stopped:

```python
report = testsuite.run("synthetic", folder="runs", progress=True)
report.save("synthetic.json.gz")
testsuite.Report.load("synthetic.json.gz").verdicts()
```

Further arguments go to {class}`telescopic.CoupledSampler`, to run a set with a kernel of
your choice, such as `kernel=kernels.HMC()`. To use several cores, start several processes
with the same `folder` and different problems, and then run the whole set once more from
that folder: it reads the runs back and returns them in one report.

## The Stan models

They need the extra `telescopic[stan]` and a C++ compiler:

```python
problem = testsuite.load("eight_schools_c")
report = testsuite.run("hierarchical", starts=["stan"])
```

The models and their data come from [posteriordb](https://github.com/stan-dev/posteriordb).
The first evaluation of a model downloads them from a fixed commit, compares them with
stored checksums and compiles the model. They are kept in `telescopic` in the user's cache
folder, `~/.cache` or the one that the environment variable `XDG_CACHE_HOME` names, or in
the folder that `TELESCOPIC_CACHE` names, whose path must hold no space. The reference values come with the package.

## A problem of your own

Give {class}`~telescopic.testsuite.Problem` the same parts. Without a `reference`, it takes
the mean and variance of each coordinate from `mean` and `cov`:

```{code-cell} ipython3
from telescopic.initial import Normal

mine = testsuite.Problem(
    name="two_scales",
    log_prob=lambda x: -0.5 * (x[..., 0] ** 2 + (x[..., 1] / 10) ** 2),
    grad=lambda x: -x / [1, 100],
    initial=Normal([0, 0], [4, 400]),
    mean=np.zeros(2),
    cov=np.diag([1.0, 100.0]),
)
print(testsuite.run(mine, seeds=2).table())
```
