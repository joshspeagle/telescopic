# Fitting the kernel to the target's shape

How fast the two chains of a pair meet depends on how well the kernel's moves suit the
target where the chains are. This page explains why a target whose shape changes from
place to place makes pairs meet late, and describes two remedies that leave the
estimates exactly unbiased: running the kernel on other variables, and proposing from a
fit of the whole target. It uses the notation of
[Theory](../theory.md#guarantees-and-their-limits).

## Why shape sets the meeting time

Two chains meet when their coupled moves land them on the same point
([Two chains that meet](two-chains.md)). For random-walk Metropolis, MALA and HMC, that
takes two things: the chains must come close enough for their proposal distributions to
overlap, and both must accept the shared proposal. A coupling cannot speed up either
chain: each moves exactly as the uncoupled kernel would, so a pair meets no sooner than
its chains can cross the region between them
([Theory](../theory.md#guarantees-and-their-limits)).

A kernel with one step size and one covariance suits a target whose scale is about the
same everywhere. Many targets are not like that:

- In **Neal's funnel**, $v \sim \mathcal N(0, 9)$ and $x_j \mid v \sim \mathcal N(0, e^v)$,
  so the width of the $x_j$ changes by a factor $e^{3} \approx 20$ between $v = 0$ and
  $v = 6$. A step that suits the wide mouth is rejected in the narrow neck, and a step
  that suits the neck crosses the mouth only after many moves.
- In a **banana**, $x_1 \mid x_0 \sim \mathcal N(x_0^2, \sigma^2)$, the mass lies along a
  parabola. A step along one direction leaves the ridge almost at once wherever the
  ridge bends away from that direction.

On such targets, a pair whose chains sit in different regions waits until both reach a
region where one step suits both. The meeting times then have a long tail, and the
settings that a run derives from them grow with it. On the 6-dimensional funnel, MALA
from the default initial distribution of {func}`telescopic.examples.funnel` stops with
an error because more than 1% of its pilot pairs never meet
([Warps](../guide/kernels.md#warps)).

## Remedy 1: run the kernel on other variables

A smooth, invertible map $x = T(u)$ can turn a curved or funnel-shaped target into one
that is close to Gaussian in $u$. The density of $u$ is the target pulled back through
$T$,

$$\tilde\pi(u) = \pi(T(u))\,\lvert\det J_T(u)\rvert,$$

where $J_T$ is the Jacobian of $T$. A kernel that leaves $\tilde\pi$ invariant, run on $u$
and mapped back to $x$, leaves $\pi$ invariant. The reason is the change of variables
itself: if $U$ has density $\tilde\pi$, then $T(U)$ has density $\pi$. A coupling in $u$
that keeps each chain's marginal kernel keeps it in $x$, and two chains equal in $u$ are
equal in $x$. The guarantees of [Theory](../theory.md#guarantees-and-their-limits) therefore
hold for any $T$ fixed before the run. A map that fits the target well shortens the
meeting times. A map that fits badly lengthens them, and does not bias the estimates.

For the funnel, the map $x_j = e^{u_0/2} u_j$, with $x_0 = u_0 = v$, makes $u$ exactly
Gaussian. This is the non-centered parameterization of hierarchical models
(Papaspiliopoulos, Roberts & Sköld 2007). For the banana, $x_1 = u_1 + u_0^2$ makes the
ridge straight, with $\lvert\det J_T\rvert = 1$. Maps fitted to the whole target are the
transport maps of Parno & Marzouk (2018) and Hoffman et al. (2019).
{class}`telescopic.warps.Pullback` runs a kernel through a map, and
{class}`telescopic.warps.ExponentialScaleWarp` and
{class}`telescopic.warps.PolynomialShearWarp` are the two families above, with
coefficients ([Warps](../guide/kernels.md#warps)).

## Remedy 2: propose from a fit of the whole target

An **independence sampler** proposes $x' \sim q$ from a fixed distribution, whatever the
current state, and accepts with probability $\min\{1, w(x')/w(x)\}$, where
$w = \pi/q$ is the weight. Its coupling gives both chains the same proposal and the same
uniform number, so a pair meets at the first step at which both chains accept
([Independence](../guide/kernels.md#independence)). How far apart the chains are does not
matter.

The bound on the weights sets the meeting time. Take $\pi$ and $q$ normalized, and
suppose $w(x) \le M$ everywhere. Both chains accept $x'$ when the shared uniform falls
below $w(x')/\max\{w(x), w(y)\}$, which is at least $w(x')/M$. So, at every step and from
any two states, the probability that the pair meets is at least

$$\mathbb E_q\!\left[\min\left\{1, \frac{w(x')}{M}\right\}\right]
= \mathbb E_q\!\left[\frac{w(x')}{M}\right] = \frac{1}{M}\int \pi = \frac{1}{M}.$$

The meeting time then has a geometric tail, $P(\tau > L + n) \le (1 - 1/M)^n$. The closer
$q$ is to $\pi$, the closer $M$ is to 1. Where $q$ has lighter tails than $\pi$, or
misses a region of $\pi$, $w$ is unbounded, and a chain that reaches such a region can
stay there for many steps (Mengersen & Tweedie 1996).

{class}`telescopic.kernels.MixtureStudentT` builds $q$ for a target with several modes
(Oh & Berger 1993; Ardia, Hoogerheide & van Dijk 2009). Each mode $m_j$ gets a Student-$t$
component centered there, with the inverse negative Hessian of $\log\pi$ at $m_j$ as its
scale. Student-$t$ tails are heavier than Gaussian ones, which keeps $w$ bounded in the
tails of a target that is close to Gaussian. If $\pi$ were exactly Gaussian near each
mode, with covariance $\Sigma_j$, the mass of mode $j$ would be proportional to

$$Z_j \propto \pi(m_j)\,\det(\Sigma_j)^{1/2},$$

and these Laplace weights make the mixture's mass match the target's.
{meth}`~telescopic.kernels.MixtureStudentT.from_modes` mixes them with a uniform share
$\varphi$, so that each of the $K$ components gets a weight of at least $\varphi/K$. That
share bounds how much a mode can inflate $M$ when the Laplace approximation underrates
its mass: since $q \ge (\varphi/K)\,q_j$, the weight on mode $j$ is at most $K/\varphi$
times that of component $j$ alone. A mode missing from the list has no such bound.

## What may depend on what

Both remedies fit something to the target: the coefficients of a map, or the modes,
scales and weights of a proposal. They keep the estimates unbiased because the fit is
done before the run, from random numbers of its own. Given the fit, each replicate is a
run of one fixed coupled kernel that leaves $\pi$ invariant, and the replicates are
independent ([Theory](../theory.md#guarantees-and-their-limits)). This is also why
tuning runs its pilot chains on separate random streams.

So a detector or an optimizer can be a heuristic, and can fail:

- if {func}`telescopic.warps.detect_exponential_warp` finds a funnel that is not there, or
  `from_modes` is given a poor set of modes, the price is longer meeting times, and the
  estimates stay unbiased;
- what would break the guarantee is refitting during the run, for example moving the
  proposal toward the states that the chains have reached. The kernel would then depend
  on the replicates, and they would no longer be independent runs of one kernel.

An unbiased estimate can still be confidently wrong when the kernel can reach part of
the target only by a rare move, such as a proposal that misses a mode
([When unbiased is not enough](../tutorials/failure-modes.md)). A fit that covers the
whole target is what makes the corrections for such regions frequent enough to appear in
a run.
