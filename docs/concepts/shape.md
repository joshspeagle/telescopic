# Fitting the kernel to the target's shape

How fast the two chains of a pair meet depends on how well the kernel's moves suit the
target where the chains are. This page explains why a target whose shape changes from
place to place makes pairs meet late, and describes two remedies, fitted to the target
before the run: running the kernel on other variables, and proposing from a fit of the
whole target. Neither changes what the estimates converge to; how well they fit changes
the meeting times. It uses the notation of
[Theory](../theory.md#guarantees-and-their-limits).

## Why shape sets the meeting time

Two chains meet when their coupled moves land them on the same point
([Coupled MCMC](two-chains.md)). For random-walk Metropolis, MALA and HMC, that
takes two things: the chains must come close enough for their proposal distributions to
overlap, and both must accept the shared proposal. A coupling cannot speed up either
chain: each moves exactly as the uncoupled kernel would, so a pair meets no sooner than
its chains can cross the region between them
([Theory](../theory.md#guarantees-and-their-limits)).

A kernel with one step size and one covariance suits a target whose scale is about the
same everywhere. Many targets are not like that:

- In **Neal's funnel**, $v \sim \mathcal N(0, 9)$ and $x_j \mid v \sim \mathcal N(0, e^v)$,
  so the standard deviation of the $x_j$ changes by a factor $e^{3} \approx 20$ between
  $v = 0$ and $v = 6$. A step that suits the wide mouth is rejected in the narrow neck,
  and a step that suits the neck crosses the mouth only after many moves.
- In a **banana**, $x_1 \mid x_0 \sim \mathcal N(x_0^2, \sigma^2)$, the mass lies along a
  parabola. A step along one direction leaves the ridge almost at once wherever the
  ridge bends away from that direction.

On such targets, a pair whose chains sit in different regions waits until both reach a
region where one step suits both. The meeting times then have a long tail, and the
settings that a run derives from them grow with it; on the funnel, a run can stop
because its pilot pairs do not meet ([Warps](../guide/kernels.md#warps)).

## Remedy 1: run the kernel on other variables

A smooth, invertible map $x = T(u)$, a {term}`warp`, can turn a curved or funnel-shaped
target into one that is close to Gaussian in $u$, where a kernel with one scale suits it.
The kernel then runs on the density of $u$, the target pulled back through $T$,

$$\tilde\pi(u) = \pi(T(u))\,\lvert\det J_T(u)\rvert,$$

where $J_T$ is the Jacobian of $T$, and maps each state back to $x$. Because $T$ carries
$\tilde\pi$ to $\pi$, this is a kernel on $x$ that leaves $\pi$ invariant, and its
coupling keeps the properties that the estimates rely on
([Theory](../theory.md#guarantees-and-their-limits)). What the map changes is how fast
pairs meet: in $u$ one step suits the whole target when the map fits it.

For the funnel, the map $x_j = e^{u_0/2} u_j$, with $x_0 = u_0 = v$, makes $u$ exactly
Gaussian. This is the non-centered parameterization of hierarchical models
(Papaspiliopoulos, Roberts & Sköld 2007). For the banana, $x_1 = u_1 + u_0^2$ makes the
ridge straight, with $\lvert\det J_T\rvert = 1$. Maps fitted to the whole target are the
transport maps of Parno & Marzouk (2018) and Hoffman et al. (2019).
{class}`telescopic.warps.Pullback` runs a kernel through a map, and
{class}`telescopic.warps.ExponentialScaleWarp` and
{class}`telescopic.warps.PolynomialShearWarp` are the two families above, with fitted
coefficients. {class}`telescopic.warps.GaussianBlockWarp` extends the funnel's map to
any target whose coordinates other than one are jointly Gaussian given that one, as the
effects of a hierarchical model are given their scale: it standardizes them by their
conditional mode and precision, and maps a standard Gaussian onto the marginal of the
remaining coordinate. {class}`telescopic.warps.LaplaceBlockWarp` is for a target with
one to four scales, given which the other coordinates are only close to Gaussian, as the
effects of a logistic regression are. At each value of the scales it
standardizes the others by their Laplace approximation, the Gaussian at their
conditional mode with the curvature there ([Warps](../guide/kernels.md#warps)).

## Remedy 2: propose from a fit of the whole target

An **independence sampler** proposes $x' \sim q$ from a fixed distribution, whatever the
current state, and accepts with probability $\min\{1, w(x')/w(x)\}$, where
$w = \pi/q$ is the importance weight. Its coupling gives both chains the same proposal
and the same uniform number, so a pair meets at the first step at which both chains
accept ([Independence](../guide/kernels.md#independence)). How far apart the chains are
does not matter.

A bound on the importance weights bounds the meeting time. Take $\pi$ and $q$
normalized, and suppose $w(x) \le W$ everywhere. Both chains accept $x'$ when the shared
uniform falls below $w(x')/\max\{w(x), w(y)\}$, which is at least $w(x')/W$. So, at
every step and from any two states, the probability that the pair meets is at least

$$\mathbb E_q\!\left[\min\left\{1, \frac{w(x')}{W}\right\}\right]
= \mathbb E_q\!\left[\frac{w(x')}{W}\right] = \frac{1}{W}\int \pi = \frac{1}{W},$$

and the meeting time has a geometric tail, $P(\tau > L + n) \le (1 - 1/W)^n$. The closer
$q$ is to $\pi$, the closer $W$ is to 1. Where $q$ has lighter tails than $\pi$, the
importance weights are unbounded, and no coupling gives the meeting times a geometric tail
([Independence](../guide/kernels.md#independence)). Where $q$ is 0 in a region of $\pi$,
pairs that start elsewhere can meet fast, and the estimates leave that region out.

{class}`telescopic.kernels.MixtureStudentT` builds $q$ for a target with several modes
(Oh & Berger 1993; Ardia, Hoogerheide & van Dijk 2009): one Student-$t$ component $q_j$
per mode, scaled by the curvature of $\log\pi$ there, and mixed with weights that
approximate the mass of each mode. Student-$t$ tails are heavier than Gaussian ones, so
they keep the importance weights bounded in the tails of a target whose tails are no
heavier than Gaussian. The mixture weights come from a Laplace approximation, which can
underrate a mode, and {meth}`~telescopic.kernels.MixtureStudentT.from_modes` mixes them
with a uniform share $\varphi$, so that each of the $J$ components gets a mixture weight
of at least $\varphi/J$. Then $q \ge (\varphi/J)\,q_j$, and on mode $j$ the importance
weight is at most $J/\varphi$ times what it would be with component $j$ alone: the
share bounds how much an underrated mode can raise $W$. A mode missing from the list has
no such bound.

## What may depend on what

Both remedies fit something to the target: the coefficients of a map, or the modes,
scales and weights of a proposal. The fit is done before the run, from random numbers
of its own, as tuning is. Given the fit, each replicate is a run of one fixed coupled
kernel, and the replicates are independent, so the guarantees of
[Theory](../theory.md#guarantees-and-their-limits) apply to that kernel whenever it
meets their conditions. A detector or an optimizer can therefore be a heuristic. A fit
that misses part of the target's shape can lengthen the meeting times. Unless it gives a
proposal that is 0 in a region of the target, it biases the estimates only
through what long meeting times bring: a heavy tail that the run cannot resolve, or pairs censored at `max_iter`
([Censored pairs](../reference/warnings.md#censored-pairs-censored)). Refitting during
the run, for example moving the proposal toward the states that the chains have
reached, is different: the kernel would then depend on the replicates, and the
guarantees would no longer apply.

An unbiased estimate can still be confidently wrong when the kernel can reach part of
the target only by a rare move, such as a proposal that misses a mode
([When unbiased is not enough](../tutorials/failure-modes.md)). A fit that covers the
whole target is what makes the corrections for such regions frequent enough to appear in
a run.
