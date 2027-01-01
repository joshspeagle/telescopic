# Is telescopic right for my problem?

telescopic suits some problems better than others. Find yours in the table: each row
says whether telescopic is a good or a poor fit, why, and which page holds the fact. A
short list of decisions follows.

| Your problem | Fit, and why |
|---|---|
| A posterior with one mode, and a log-density that is cheap or takes a batch of points | **Good.** Each {term}`replicate` is a full MCMC run with its {term}`burn-in`, so a run evaluates the log-density many times; with `vectorize=True` a step of many chains costs one call ([The log-density](../guide/log-density.md#the-log-density)). |
| Many processor cores, or several machines | **Good.** The replicates are independent and run in parallel without communicating ([Run in parallel](../guide/parallel.md)), and runs made apart can be merged ([Merging runs](../guide/save-load-merge.md#merging-runs)), as the tasks of a cluster job are ([Run on a cluster](../guide/save-load-merge.md#run-on-a-cluster)). |
| Monte Carlo standard errors for posterior expectations | **Good.** The standard error uses the variation across independent replicates, or the jackknife when using control variates ([Error bars from replicates](../concepts/error-bars.md)). |
| A gradient of the log-density | **Good.** The [automatic mode](../guide/kernels.md#the-automatic-mode) can use it to choose a kernel, fit a starting distribution and detect some changes of coordinates. You can also select a gradient-based kernel explicitly ([Gradients](../tutorials/gradients.md)). |
| Full conditionals that can be drawn from, as in conjugate hierarchical models | **Good.** Gibbs kernels come with three {term}`couplings <coupling>` ([Gibbs couplings](../tutorials/gibbs.md)). |
| Means and covariances in many dimensions, from many replicates | **Good.** With `keep`, a run stores the points of a subset of the replicates and the moments of all of them, so the means and variances, and up to 100 dimensions the covariances, still come from every replicate ([Keeping a subset](../guide/settings.md#keeping-a-subset)). |
| How long the burn-in of your own sampler should be | **Good, if its kernel can be coupled.** The {term}`meeting times <meeting time>` bound the distance between the chain and the target at each time, which {meth}`~telescopic.Result.tv_bound` returns ([Distance to stationarity](../guide/meeting-times.md#distance-to-stationarity)); a kernel of your own needs a coupled step ([Write a kernel](../guide/custom-kernels.md)). |
| Several separated modes | **Poor, unless the initial distribution covers every mode and the kernel crosses between them.** {term}`Pairs <pair>` that start in one mode meet there, and at a moderate number of replicates nothing in the run need show the mode they missed ([Choose an initial distribution](../guide/initial-distribution.md#choosing-one), [When unbiased is not enough](../tutorials/failure-modes.md#two-modes)). |
| A kernel that mixes slowly on your target | **Poor.** Coupling does not make chains mix faster, so pairs meet late and replicates cost more ([Theory](../theory.md#guarantees-and-their-limits)). |
| A slow log-density | **Poor with the automatic settings.** Tuning and the {term}`meeting-time pilot` evaluate the log-density thousands of times before the replicates; giving the kernel's parameters and `k` skips both ([A slow log-density](../guide/settings.md#a-slow-log-density)). |
| Many dimensions, with the random walk alone | **Poor.** On a Gaussian in 50 dimensions, the random walk's pairs meet later than those of MALA and HMC, and it needs more evaluations for the same error bars ([Gradients](../tutorials/gradients.md#a-gaussian-in-50-dimensions)). |
| A target that is not log-concave, with MALA or HMC | **Poor with the automatic step size.** It can leave pilot pairs apart, and the run then stops with an error, until a step size is given. HMC's default jitter of its step prevents a failure by resonance of the leapfrog on Gaussians, not every failure ([When the automatic step fails](../guide/step-size.md#when-the-automatic-step-fails)). |
| Unweighted draws to pass to corner, ArviZ or a resampler | **Poor.** The points come with weights, some negative, and are not draws ([Signed measures, not samples](../concepts/signed-measures.md#what-the-atoms-cannot-give)). {meth}`~telescopic.Result.chains` returns the ordinary MCMC chains of the kept replicates, which carry the bias of the burn-in, and {meth}`~telescopic.Result.to_datatree` passes them to ArviZ. |

## Deciding

- **Try telescopic** when you need an expectation with a Monte Carlo standard error
  and the kernel and starts can explore the target. Start with the [Quickstart](quickstart.md), or with
  [Coming from emcee](coming-from-emcee.md) to move an emcee model.
- **Give the settings yourself** when the log-density is slow: a tuned kernel and `k`
  from an earlier run skip the pilots
  ([A slow log-density](../guide/settings.md#a-slow-log-density)).
- **Use a gradient** when you have one, passed or
  [from JAX or torch](../guide/log-density.md#automatic-gradients), and the dimension is large, and check the step
  size ([Check and set a step size](../guide/step-size.md)).
- **Fix the number of replicates before looking at the results.** A run can be extended
  or continued ([Continuing a run](../guide/save-load-merge.md#continuing-a-run)), but
  extending it until the error bar is small enough leaves the estimates {term}`consistent`, not
  exactly unbiased, and extending it until an interval excludes some value makes the
  intervals invalid ([Theory](../theory.md#guarantees-and-their-limits)).
- **Keep another sampler** when you need unweighted draws, or when no initial
  distribution you can build covers every mode of the target.
