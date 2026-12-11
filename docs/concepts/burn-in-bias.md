# How initialization can bias MCMC

A Markov chain may start in a region that has little probability under the target.
Discarding its first $k$ steps can reduce the influence of that start on the estimated
mean. A finite burn-in can still leave initialization bias.

## The law of the chain at time t

A chain starts from a draw of the initial distribution $\pi_0$ and moves by a kernel $P$
that leaves the target $\pi$ invariant. Its state $X_t$ after $t$ steps is random: rerun
the chain from fresh draws of $\pi_0$ many times, and the values of $X_t$ form a
distribution, the law $\pi_t$ of $X_t$. Under the kernel's convergence conditions, $\pi_t$ approaches $\pi$ as $t$ grows.
In the example below, the chain starts to the right of the target. Its mean is
closer to the target's mean after five and ten steps.

```{diagram} burn-in
The density of $X_t$ at three times, in magenta, for random-walk Metropolis on a
standard normal target, the gray outline, with proposals $\mathcal N(X_t, 2.38^2)$ and
chains started from $\mathcal N(5, 1)$, computed on a grid from the kernel's transition
probabilities. The arrow at each time runs from the target's mean, 0, to the mean of
$X_t$: it shrinks as $t$ grows, and it is not zero at any of the three times.
```

## What a burn-in leaves

After a burn-in of $k$ steps, a run averages $h(X_k), \dots, h(X_m)$ to estimate the
expectation $\pi(h)$ of a function $h$ under the target. The expected value of that
average is the average of the expectations of $h$ under $\pi_k, \dots, \pi_m$, so its
bias is the mean of their differences from $\pi(h)$:

$$\begin{aligned}
&\mathbb E\Big[\frac{1}{m-k+1}\sum_{t=k}^{m} h(X_t)\Big] - \pi(h) \\
&\qquad = \frac{1}{m-k+1}\sum_{t=k}^{m}\big(\mathbb E[h(X_t)] - \pi(h)\big).
\end{aligned}$$

The bias depends on $h$ and on how the chain approaches its target. The terms in
the sum can be zero or cancel. A Monte Carlo standard error measures the spread of
the estimate around its own expected value. With fixed $k$ and $m$, averaging more
independent chains reduces this spread while retaining any initialization bias.
[Check unbiasedness across runs](../tutorials/unbiased-on-average.md) illustrates this
on the target in the figure.

## Why a correction needs two chains

The correction at $k$ estimates $\pi(h) - \mathbb E[h(X_k)]$ by adding changes in
$\mathbb E[h(X_t)]$ after time $k$. Each step is the change of the expectation over $L$ steps, and a second
chain that runs $L$ steps behind the first estimates it by the difference
$h(X_t) - h(Y_{t-L})$ between the two chains at each time $t$
([The telescoping correction](telescoping-correction.md)).

The sum has infinitely many steps. It can be computed from one pair of chains only if
the differences between the two chains become zero after a finite time, which requires
the two chains to become exactly equal and to stay equal. Two independent chains on a
continuous space never do: two independent continuous random variables are equal with
probability zero ([Theory](../theory.md#coupled-chains)). The chains must be built to
move together, by a {term}`coupling` ([Coupled MCMC](two-chains.md)).

telescopic keeps the burn-in and the average, and adds the correction that removes
their bias on average, so $k$ changes the cost and the variance of its estimates but not
their expected value ([Theory](../theory.md#choosing-k-m-and-l)).
