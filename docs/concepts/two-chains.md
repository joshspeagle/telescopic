# Coupled MCMC

Two Markov chains can each follow the same transition rule while using dependent
random draws. In telescopic, that dependence gives the chains a chance to land on
exactly the same state. Once they meet, both chains follow the same path, and
subsequent differences between them are zero.

## The lag

In each pair, chain $X$ gets a head start of $L$ steps. The estimator compares the
state of $X$ at step $t$ with the state of $Y$ after $t-L$ steps. The trace places
both states at horizontal position $t$.

```{diagram} two-chains
The dashed chain joins the solid chain at the dot, at meeting time $\tau$.
The gray region from $k$ to $m$ marks the states averaged in the ordinary MCMC
estimate. The hatching marks the additional differences used in the correction.
The target density at right uses the same vertical scale as the paths.
```

## Equal, and then together

The **meeting time** $\tau$ is the first step at which the paired states are exactly
equal. From that step on, a single transition advances both chains from their common
state. A pair can meet within a mode that both chains are slow to leave. Each chain's
marginal distribution still evolves according to the original transition rule.

Because the two chains are $L$ steps apart, the expected difference of a function
evaluated at their two states measures how its expectation changes over $L$ steps.
[The telescoping correction](telescoping-correction.md) adds these differences to
correct the finite-run average. After the chains meet, each difference is zero.

## A coupling

Suppose two random-walk Metropolis chains start at different points on a line. Each
chain proposes a new point from a Gaussian centered at its current position. Where
the proposal densities overlap, both proposals can use the same draw. The remaining
draws use the parts of the two densities left over after accounting for the overlap.
Each chain still proposes from its original Gaussian.

A **coupling** is a joint transition for two chains whose individual transitions
each follow the original MCMC rule, called the kernel $P$. In telescopic, the chains
start from independent draws of the same initial distribution $\pi_0$. At step $t$
of either chain, its state has the same distribution $\pi_t$ as a chain run on its own
from $\pi_0$. Different kernels use different joint transitions
([Choose a kernel](../guide/kernels.md)).

### Coupling Gaussian proposals

In a **reflection-maximal coupling**, when the proposals differ, one is the reflection
of the other across the midpoint. In several dimensions, the mirror is the perpendicular
bisector of the two centers after rescaling the proposals to unit covariance. The
chains use the same uniform draw for their Metropolis decisions, so they meet when
they propose the same point and both accept it.

```{diagram} reflection
The circles show contours of the two Gaussian proposal densities. One pair of
proposals, $x'$ and $y'$, is reflected across the dashed line. The other pair shares
the dark point. The probability of sharing a point decreases as the proposal centers
move apart relative to their spread.
```

[Inspect a coupled run](../tutorials/how-it-works.md) to compute one replicate's
correction from its paths.
