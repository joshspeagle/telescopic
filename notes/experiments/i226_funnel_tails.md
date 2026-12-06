# TamedMALA on Neal's funnel: is the coupled estimator unbiased with finite variance?

Derivation for the funnel question of issue #223. `tune.py` writes `tuned.npz`, which the
other scripts read, and `accept_is.py` writes `loga_is.npz` for `floor.py` and `missing.py`;
neither file is tracked. The cited `i223_funnel_bias.py` and its output are on the branch of
#211 at 657483f until it merges. The scripts run from the repository root
with `PYTHONPATH=src:.` at commit 657483f, the head of #211, and their outputs are in
`notes/experiments/i226_funnel_tails/`: `tune.py` (reproduces the tuned kernels), `checks.py` with `n2.out` and
`n3.out`, `accept_is.py` with `accept_is.out` and `accept_is_check.out`, `missing.py` with
`missing.out`, `floor.py` with `floor.out`, and `long05.py` with `long05.out`. Every script is
seeded. (`n1.out` is a plain Monte Carlo estimate of the acceptance probability that is
**not reliable** in the neck, kept only to show why importance sampling was needed.)

## Setup

**Target.** The point is $x = (v, x_1, \dots, x_d)$ with $d = 9$, so the dimension is
$D = d + 1 = 10$ (the experiment's `funnel:10`), and

$$
\pi(v, x) \propto \exp\Big(-\frac{v^2}{18} - \frac{d\,v}{2} - \frac{\lvert x\rvert^2 e^{-v}}{2}\Big),
\qquad v \sim \mathcal N(0, 9),\quad x_j \mid v \sim \mathcal N(0, e^{v}).
$$

Given $v$, the statistic $s = \lvert x\rvert^2 e^{-v}$ is $\chi^2_d$ and independent of $v$.
Write $\gamma = d/2 = 4.5$.

**Kernel.** `TamedMALA` (file `src/telescopic/kernels/tamed_mala.py`) uses $B = \epsilon C$
with $CC^\top = \Sigma$, the raw whitened drift $h = B^\top \nabla \log \pi(x)$, the tamed drift
$d_i(x) = h_i/(1 + \alpha\lvert h_i\rvert)$, so $\lvert d_i\rvert < 1/\alpha$, and the proposal

$$
q(x, \cdot) = \mathcal N\big(x + B\,d(x)/2,\ \epsilon^2\Sigma\big),
$$

accepted with the Metropolis-Hastings ratio. The proposal covariance does not depend on the
state, so every proposal density is bounded by

$$
q_{\max} = (2\pi)^{-D/2} \det(\epsilon^2\Sigma)^{-1/2}.
$$

The coupled step draws the two proposals from the reflection-maximal coupling of
$q(x,\cdot)$ and $q(y,\cdot)$ and shares the acceptance uniform. I checked the code's
residual of the second chain: on identical rows it is $z + \delta$ with
$\delta = B^{-1}(\mu_x - \mu_y)$, which is $B^{-1}(x' - \mu_y)$ for $x' = \mu_x + Bz$, and on
the other rows it is the reflected $z - 2(z\cdot\delta)\delta/\lvert\delta\rvert^2$. Both
are right, so each chain's marginal transition is the uncoupled kernel and equal chains stay
equal. The experiment's sections A2 (acceptance against an independent ratio, error
$10^{-14}$), A3 (stationarity from exact draws) and A4 (marginals after 300 coupled steps,
faithfulness 20000/20000) agree.

**Estimator.** With lag $L$, $\tau = \inf\{t \ge L : X_t = Y_{t-L}\}$, $X_t \sim \mu_t$,
$Y_t \sim \mu_t$ where $\mu_t = \pi_0 P^t$, and $\Delta_t = h(X_t) - h(Y_{t-L})$, the
time-averaged estimator (spec R-EST-4, `correction_coefficients`) is

$$
H_{k:m} = \frac{1}{m-k+1}\sum_{l=k}^{m} h(X_l) + \sum_{t = k+L}^{\tau - 1} c_t\,\Delta_t,
\qquad c_t = \frac{\#\{l \in [k, m] : l \le t - L,\ L \mid (t - l)\}}{m - k + 1}.
$$

For $t \ge m + L$, $c_t \approx 1/L$: a pair that stays apart for $T$ steps after $m + L$
contributes about $T\,\overline{\Delta}/L$.

**Settings of the experiment** (read from `notes/experiments/i223_funnel_bias.py` and its
`.out`, reproduced by `tune.py`). $h(x) = v$, $\pi(h) = 0$. The initial distribution is the
"matched" Gaussian $\pi_0 = \mathcal N(0, \mathrm{diag}(9, e^{4.5} I_9))$.

| $\alpha$ | $\epsilon$ | $k$ | $m$ | $L$ | $\log_{10} q_{\max}$ |
|---|---|---|---|---|---|
| 0.5 | 0.3243 | 4369 | 43690 | 4369 | $-3.718$ |
| 0.05 | 0.3525 | 1495 | 14950 | 1495 | $-4.080$ |

$\Sigma$ is the tuned pilot covariance (diagonal about $2.3, 8.6, \dots, 10.0$). The repeats
ran $R = 200$ replicates each, 40 repeats at $\alpha = 0.5$ and 100 at $\alpha = 0.05$.

## Conditions for unbiasedness

**JOA20.** Jacob, O'Leary & Atchadé (2020), section 3 (numbered there Assumptions 1 to 3 and
Proposition 1, to verify; the brief calls them 2.1 to 2.3), state, for lag 1 and
$\tau = \inf\{t \ge 1: X_t = Y_{t-1}\}$, approximately in these words (wording to verify):

1. *Each of the two chains marginally starts from $\pi_0$ and evolves according to $P$. As
   $t \to \infty$, $E[h(X_t)] \to E_\pi[h(X)]$. There exist $\eta > 0$ and $D < \infty$
   such that $E[\lvert h(X_t)\rvert^{2+\eta}] \le D$ for all $t \ge 0$.*
2. *The meeting time satisfies $P(\tau > t) \le C\delta^t$ for all $t \ge 0$, for some
   $C < \infty$ and $\delta \in (0, 1)$.*
3. *The chains stay together after meeting: $X_t = Y_{t-1}$ for all $t \ge \tau$.*

Under 1 to 3, $H_{k:m}$ has expectation $\pi(h)$, finite variance and finite expected cost.
Biswas, Jacob & Vanetti (2019) carry the same statement to lag $L$ (to verify). JOA20 remark
that geometric tails can be relaxed to polynomial ones (Middleton et al. 2020, to verify). I
do not rely on the exact form of that relaxation; Lemma 1 below proves the version used here.

**Lemma 1 (sufficient condition, proved).** Suppose assumptions 1 and 3 hold with $\eta > 0$,
and

$$
\sum_{t \ge 0} P(\tau > t)^{\eta / (2(2+\eta))} < \infty. \tag{1}
$$

Then $E[H_{k:m}] = \pi(h)$ and $E[H_{k:m}^2] < \infty$.

*Proof.* With $p = 2 + \eta$, Hölder's inequality gives
$\lVert \Delta_t \mathbf 1\{\tau > t\}\rVert_2 \le \lVert\Delta_t\rVert_p\,P(\tau > t)^{1/2 - 1/p}
\le 2D^{1/p} P(\tau > t)^{\eta/(2(2+\eta))}$, and $c_t \le 1$. By (1) and Minkowski's
inequality the series $\sum_t c_t \Delta_t \mathbf 1\{\tau > t\}$ converges in $L^2$, so $H$
has a finite second moment and the truncated estimators $H^{(T)}$ (the sum stopped at
$t \le T$) converge to $H$ in $L^1$. By Lemma 2, $E[H^{(T)}]$ is an average of $\mu_s(h)$ over
$s \in (T - L, T]$, which tends to $\pi(h)$ by assumption 1. $\square$

For a polynomial tail $P(\tau > t) \le C t^{-\kappa}$, (1) holds when
$\kappa > 2(2 + \eta)/\eta$. If $P(\tau > t)$ decays faster than every polynomial, (1)
holds for every $\eta > 0$.

**Lemma 2 (exact identity, proved).** Write $H = \lvert S\rvert^{-1}\sum_{l \in S} H_l$ with
$H_l = h(X_l) + \sum_{j \ge 1}[h(X_{l+jL}) - h(Y_{l+(j-1)L})]$, and let $H^{(T)}$ keep the
terms with $l + jL \le T$. Because $Y_s \sim \mu_s$ and $X_s \sim \mu_s$, the sum telescopes in
expectation:

$$
E[H^{(T)}] = \frac{1}{\lvert S\rvert}\sum_{l \in S} \mu_{s_l(T)}(h),\qquad
s_l(T) = l + L\lfloor (T - l)/L\rfloor \in (T - L, T] \text{ for } T \ge m.
$$

Every difference with $t \ge \tau$ is zero, so $H = H^{(T)}$ on $\{\tau \le T\}$. Hence

$$
E[H \mathbf 1\{\tau \le T\}] = \bar\mu_T(h) - E[H^{(T)}\mathbf 1\{\tau > T\}],\qquad
\bar\mu_T(h) := E[H^{(T)}]. \tag{2}
$$

Replicates that meet by $T$ estimate, up to the last term, the marginal mean of the chain
around time $T$, not $\pi(h)$.

**Lemma 3 (lag-$L$ coupling inequality, proved).** For every measurable $A$ and $t$,
$\mu_t(A) - \mu_{t-L}(A) = E[\mathbf 1_A(X_t) - \mathbf 1_A(Y_{t-L})] \le P(\tau > t)$, using
only the marginals and faithfulness. Telescoping over $t, t+L, t+2L, \dots$ and using
$\mu_s(A) \to \pi(A)$ (true here: the kernel is $\pi$-irreducible and aperiodic because the
Gaussian proposal has a positive density everywhere, Tierney 1994),

$$
\lvert\mu_t(A) - \pi(A)\rvert \le \sum_{i \ge 1} P(\tau > t + iL) \le \frac{E[(\tau - t)^+]}{L}. \tag{3}
$$

This is the bound of Biswas, Jacob & Vanetti (2019) for sets.

**Which properties imply the conditions.** Assumption 3 holds by construction (checked above).
Assumption 2 would follow from geometric ergodicity plus a coupling that meets with
probability bounded below from a small set. Condition (1) would follow from a meeting-time tail
that decays faster than every polynomial, or from a polynomial tail with
$\kappa > 2(2+\eta)/\eta$, which in turn would follow from a subgeometric drift condition of
Jarner & Roberts (2002) type for each chain together with a meeting probability bounded
below on a small set. The moment part of assumption 1 needs $\sup_t E\lvert h(X_t)\rvert^{2+\eta} < \infty$.

## Ergodicity of TamedMALA on the funnel

**Theorem 1 (proved). TamedMALA is not geometrically ergodic on the funnel, for any
$\epsilon > 0$, $\alpha > 0$ and $\Sigma$.** For $v \in \mathbb R$ and $S > 0$ let

$$
\mathcal D_{v,S} = \{(v', x') : v' \le v,\ \lvert x'\rvert^2 \le S e^{v'}\}.
$$

Its target mass is $\pi(\mathcal D_{v,S}) = \Phi(v/3)\,F_{\chi^2_d}(S)$ and its Lebesgue measure
is $\mathrm{Leb}(\mathcal D_{v,S}) = V_d S^{d/2} \int_{-\infty}^{v} e^{d u/2}\,du = \frac{2V_d}{d}
S^{d/2} e^{\gamma v}$, with $V_d$ the volume of the unit ball. A Metropolis-Hastings chain
outside $\mathcal D$ enters it only by accepting a proposal in $\mathcal D$, so for every
$x \notin \mathcal D$, $P(x, \mathcal D) \le q(x, \mathcal D) \le q_{\max}\mathrm{Leb}(\mathcal D)$.
By induction, for any initial law $\pi_0$ with density at most $p_0$,

$$
\mu_t(\mathcal D) \le (p_0 + t\,q_{\max})\,\mathrm{Leb}(\mathcal D),\qquad\text{so}\qquad
\lVert \mu_t - \pi\rVert_{TV} \ge B(t) := \sup_{v,S}\Big[\Phi(v/3)F_{\chi^2_d}(S) - (p_0 + t q_{\max})\tfrac{2V_d}{d}S^{d/2}e^{\gamma v}\Big]. \tag{4}
$$

The same holds from a point mass $\delta_x$ (with $p_0 = 0$ and $v$ below the depth of $x$).
Optimizing, $v_t = -\log t/\gamma + O(\log\log t)$ and

$$
B(t) = \exp\Big(-\frac{(\log t)^2}{18\gamma^2}\,(1 + o(1))\Big) = \exp\Big(-\frac{(\log t)^2}{4.5\,d^2}(1 + o(1))\Big),
$$

which decays more slowly than $\rho^t$ for every $\rho < 1$. So no starting point converges
geometrically, and the chain is not geometrically ergodic. The rate does not depend on
$\epsilon$, $\alpha$ or $\Sigma$, which enter only through $q_{\max}$; taming cannot repair it,
and neither MALA nor random-walk Metropolis with a fixed covariance escapes it. The proof uses
only the bounded proposal density, not the acceptance probability.

For the experiment's kernels and $\pi_0$, (4) evaluates to (`checks.py n2`, `n2.out`):

| $t$ | $10^4$ | $10^5$ | $10^6$ | $10^7$ | $10^8$ | $10^{10}$ |
|---|---|---|---|---|---|---|
| $B(t)$, $\alpha = 0.5$ | 0.084 | 0.059 | 0.040 | 0.026 | 0.017 | 0.006 |
| $B(t)$, $\alpha = 0.05$ | 0.094 | 0.067 | 0.046 | 0.031 | 0.020 | 0.007 |

After a million steps from the matched start, the law of a single chain is still at least
0.04 from $\pi$ in total variation. Single chains agree: at $\alpha = 0.5$, $P(v_t < -2)$ is
0.137 at $t = 2\times 10^5$ (target 0.2525, i223 section B1 long); at $\alpha = 0.05$
(`long05.out`, 1000 chains) it is 0.067 at $t = 5\times 10^5$, and no chain of the 1000 is
below $v = -3$ (target mass 0.159), with $E[v_t] = +1.05 \pm 0.07$.

**The Roberts & Tweedie route (numerical, heuristic in its asymptotics).** Roberts & Tweedie
(1996, Biometrika, Theorem 5.1, to verify) show that a Metropolis-Hastings kernel with
$\operatorname{ess\,sup}_x P(x, \{x\}) = 1$ is not geometrically ergodic. The acceptance
probability $a(v) = E_{x \sim \pi(\cdot\mid v)}[a(x)]$, estimated by importance sampling with
the target's conditional for $x'$ (`accept_is.py`; plain Monte Carlo agrees where it can see
anything, $v \ge -2$), from `accept_is.out`, is below. A check with two other seeds of 4000
points (`accept_is_check.out`) agrees with itself within 0.01 to 0.25 decades but differs from
these values by up to 1.8 decades ($\alpha = 0.05$, $v = -8$), so the deep-neck values are
order-of-magnitude estimates:

| $v$ | $-2$ | $-3$ | $-4$ | $-5$ | $-6$ | $-8$ | $-10$ | $-16$ |
|---|---|---|---|---|---|---|---|---|
| $\log_{10} a(v)$, $\alpha = 0.5$ | $-2.3$ | $-4.0$ | $-6.2$ | $-8.5$ | $-10.5$ | $-14.9$ | $-19.1$ | $-30.9$ |
| $\log_{10} a(v)$, $\alpha = 0.05$ | $-3.9$ | $-8.1$ | $-13.6$ | $-20.0$ | $-27.9$ | $-52.1$ | $-97.0$ | $-182.5$ |

So $a(v) \to 0$ and the rejection probability has essential supremum 1. The heuristic reason:
an accepted proposal must put all $d$ coordinates of $x'$ within about $e^{v'/2}$ of 0, a set
of proposal probability of order $q_{\max} e^{\gamma v'}$, while the ratio
$\pi(y)/\pi(x)$ contributes $e^{-\gamma(v' - v)}$, so $a(v) \approx K e^{\gamma v}$ as
$v \to -\infty$. At $\alpha = 0.5$ the fitted slope of $\ln a(v)$ on $[-16, -10]$ is 4.51,
against $\gamma = 4.5$. At $\alpha = 0.05$ the slope on $[-16, -10]$ is still 33: the tamed
drift saturates only when $\alpha\lvert h_i\rvert \gg 1$, and before that the near-MALA drift
throws the proposal across the neck by a multiple of order $\epsilon^2 e^{-v}$ of the
current $\lvert x\rvert$, which costs a Gaussian factor growing like $e^{-v}$ in the exponent.
Smaller $\alpha$ is therefore much stickier in the neck, by tens to hundreds of decades.
Single chains confirm the sticking (`n3.out`): from $x \sim \pi(\cdot \mid v_0 = -4)$ at
$\alpha = 0.5$, 1.3% of 2000 chains moved at all in 20000 steps, against
$1 - (1 - 10^{-6.2})^{20000} = 1.3\%$; at $\alpha = 0.05$ none moved from $v_0 = -3$.

**Tail of the return time (heuristic).** Since the chain is not geometric, the question is
its subgeometric rate. Model a visit to depth $v$ as a geometric holding time with mean
$1/a(v)$, entered at the stationary flux $\pi(dv)\,a(v)$ per step (detailed balance). The
probability per step of starting a sojourn longer than $s$ is then

$$
\int \pi(dv)\,a(v)\,e^{-s\,a(v)} \approx \frac{\pi_V(v_s)}{\gamma_{\text{loc}}(v_s)\,s},\qquad a(v_s) = 1/s,
$$

with $\pi_V$ the $\mathcal N(0,9)$ density and $\gamma_{\text{loc}}$ the local slope of
$\ln a$. So the return time to a small set in the mouth has a tail of the form
$s^{-1}\ell(s)$ with $\ell$ slowly varying. With the asymptotic $a(v) = K e^{\gamma v}$,

$$
P(\sigma_C > s) \approx c\, s^{-1}\exp\Big(-\frac{(\log s + \log K)^2}{18\gamma^2}\Big),
$$

a log-normal type tail: faster than every polynomial eventually, so every moment is finite,
but locally like $s^{-1-\beta(s)}$ with $\beta(s) = (\log s + \log K)/(9\gamma^2) = (\log s + \log K)/182$,
which is below 0.1 for $s < 10^{7}$. It matches the lower bound of Theorem 1 in its
$(\log t)^2/(18\gamma^2)$ form. The $p$-th moment is dominated by depths
near $v = -9\gamma(p-1)$, for instance $E_\pi[1/a(V)] \approx K^{-1}e^{9\gamma^2/2} = K^{-1}e^{91}$
from $v \approx -40$. This is not a proof: an upper bound needs a drift condition
(Jarner & Roberts 2002; Douc et al. 2004), which I have not derived, and the sojourn model
ignores sojourns made of several accepted small moves.

## Meeting-time tails

**Theorem 2 (proved). The meeting time does not have geometric tails.** Applying (3) with
$A = \mathcal D_{v,S}$ and (4):

$$
E[(\tau - t)^+] \ge L\,B(t)\qquad\text{for all } t.
$$

If $P(\tau > t) \le C\delta^t$, the left side would be at most $C'\delta^t$, which contradicts
$B(t) = \exp(-(\log t)^2(1 + o(1))/364.5)$. So JOA20's assumption 2 fails, for both values of
$\alpha$ and for every step size and covariance. It also rules out any tail lighter than
$t^{-c\log t}$, but not a polynomial tail.

Numbers for the experiment (`n2.out`) against its pooled samples:

| | $L B(10^6)$ (proved lower bound on $E[(\tau - 10^6)^+]$) | empirical $E[(\tau - 10^6)^+]$ |
|---|---|---|
| $\alpha = 0.5$, 8000 replicates | 175 | at least $(1828595 - 10^6)/8000 = 104$, from the maximum alone |
| $\alpha = 0.05$, 20000 replicates | 69 | 0 (the maximum is 472000) |

At $\alpha = 0.05$ the sample has missed, entirely, a part of the meeting-time distribution
whose contribution to $E[(\tau - 10^6)^+]$ is proved to be at least 69.

**Tail of $\tau$ (heuristic).** A pair fails to meet by time $s$ mainly when one chain holds
in the neck for a time of order $s$, because meeting needs both chains to accept one shared
proposal and the stuck chain accepts at rate $a(v)$. Over the $n_0 \approx$ (median meeting
time) steps in which an excursion can start, the sojourn model gives

$$
P(\tau > s) \approx n_0 \int \pi(dv)\,a(v)\,e^{-s a(v)} \approx \frac{n_0\,\pi_V(v_s)}{\gamma_{\text{loc}}\,s}.
$$

Locally this is a tail of exponent about 1, which matches the experiment: at $\alpha = 0.5$,
$P(\tau > 20055) = 0.01$ and $P(\tau > 1.83\times 10^6) \approx 1/8000$ give a local exponent
$\ln 80/\ln 91 = 0.97$. Asymptotically it inherits the log-normal form above, so
$E[\tau^p] < \infty$ for every $p$, but $E[\tau^2] \gtrsim n_0 E_\pi[1/a(V)]$ is astronomical:
restricted to $v \ge -16$, $E_\pi[(V - \bar v)^2/a(V)]$ is $10^{25.8}$ at $\alpha = 0.5$ and
$10^{177}$ at $\alpha = 0.05$ (`missing.out`), and the integrand still increases at $-16$.

**Moments of $h$.** For $h(x) = v$, $\pi$ has all moments, and $\pi_0$ has the same law of $v$
as $\pi$; that $\sup_t E\lvert v_t\rvert^{2+\eta} < \infty$ is plausible (in the mouth the
$v$-gradient $-v/9 - \gamma + s/2$ pulls $v$ down until $x$ spreads), but not proved. For
$h(x) = x_1^2$, $E_\pi[x_1^{2p}] = (2p-1)!!\,e^{9p^2/2} < \infty$ for every $p$, so the moment
condition is again plausible; but the bias corrections are larger (a chain stuck in the neck
has $x_1^2 \approx 0$ while its partner has $x_1^2$ of order $e^{v}$), and the mouth adds a
second slow mode: half of $\pi(x_1^2) = e^{4.5}$ comes from $v > 9$, a region of target mass
0.13% whose $x$-scale $e^{v/2} \ge 90$ a step of size about 1 explores in of order $e^v$ steps.

**Verdict on the conditions.** If the heuristic tail is right, condition (1) holds for every
$\eta > 0$, and Lemma 1 gives unbiasedness and finite variance for $h = v$ and $h = x_1^2$, and
for any $h$ with uniformly bounded $2+\eta$ moments. JOA20's own assumption 2 fails (proved).

## Conclusion for the experiment's settings

1. **Assumptions.** Assumption 3 holds. Assumption 2 fails, proved (Theorem 2), for both
   $\alpha = 0.5$ and $\alpha = 0.05$. Assumption 1 holds in its ergodicity part; its moment
   part is plausible but not proved.
2. **Unbiased, finite variance?** Probably yes in the mathematical sense, on a heuristic
   (the sojourn model of the meeting-time tail plus uniform moments), with moderate
   confidence. In any sense that matters for computation, no: the variance is at least of
   order $10^{22}$ at $\alpha = 0.5$ and $10^{174}$ at $\alpha = 0.05$ on the same heuristic
   ($2 n_0 S_2/L^2$ in `missing.out`), and a large part of the mean sits on events no feasible
   run samples. The estimator then behaves as if its variance were infinite, and its
   reported standard errors are not valid.
3. **The pooled z-scores are explained without a bug.** By (2), replicates that meet by $T$
   estimate the chain's marginal mean near time $T$. A sample of $R$ replicates contains, with
   high probability, no excursion of per-replicate probability much below $1/R$, so it
   estimates $\pi(h)$ minus the part of the bias correction carried by those excursions. The
   correction must supply $\pi(h) - E[\text{time average}] = -0.903$ ($\alpha = 0.5$) and
   $-1.262$ ($\alpha = 0.05$, i223 B1). Under $\pi$, the part from depths below $v^*$ is
   $M(v^*) = E_\pi[(V - \bar v)\mathbf 1\{V < v^*\}]$, and a replicate reaches and holds there
   with probability about $p(v^*) = n_0\,\Phi(v^*/3)\,a(v^*)$ (a crude stationary-flux proxy,
   `missing.py`):

   | $v^*$ | $M(v^*)$, $\alpha = 0.5$ | $p(v^*)$, $\alpha = 0.5$ | $M(v^*)$, $\alpha = 0.05$ | $p(v^*)$, $\alpha = 0.05$ |
   |---|---|---|---|---|
   | $-3$ | $-0.87$ | $8\times 10^{-2}$ | $-0.93$ | $2\times 10^{-6}$ |
   | $-4$ | $-0.57$ | $2.5\times 10^{-4}$ | $-0.61$ | $4\times 10^{-12}$ |
   | $-5$ | $-0.34$ | $7\times 10^{-7}$ | $-0.36$ | $9\times 10^{-19}$ |
   | $-6$ | $-0.18$ | $3\times 10^{-9}$ | $-0.19$ | $5\times 10^{-27}$ |

   Setting $R\,p(v_R) = 1$ predicts the center of an $R$-replicate mean as $-M(v_R)$
   (`floor.out`):

   | | $v_R$ | predicted center | observed |
   |---|---|---|---|
   | $\alpha = 0.5$, $R = 200$ | $-3.48$ | $+0.72$ | median of 40 repeats $+0.82$ |
   | $\alpha = 0.5$, $R = 8000$ | $-4.12$ | $+0.54$ | pooled $+0.58 \pm 0.24$ |
   | $\alpha = 0.05$, $R = 200$ | $-2.24$ | $+1.19$ | median of 100 repeats $+1.20$ |
   | $\alpha = 0.05$, $R = 20000$ | $-2.70$ | $+1.03$ | pooled $+1.22 \pm 0.10$ |

   The agreement is better than the proxy deserves, but the order of magnitude is robust:
   moving $v_R$ by a whole unit changes the center by about 0.3. The per-repeat z-scores of
   about $+6$ follow: the replicates that were sampled have a spread of about 0.8 to 2
   (the 7613 replicates without correction at $\alpha = 0.5$ have standard deviation
   $0.0094\sqrt{7613} = 0.82$), so a repeat's standard error is about 0.06 to 0.14, and
   $0.8/0.13 \approx 6$. The pooled $\alpha = 0.5$ z of $+2.4$ is smaller only because one
   replicate of $-1712$ holds 80% of the pooled sum of squares and inflates the standard error.
   That replicate has the size of a pair held apart for about $1.8\times 10^6$ steps: with
   $c_t \approx 1/L$ and a gap $\Delta v \approx -4$ between a chain near $v = -3$ and its partner
   near $v = +1$, $-1.82\times 10^6 \times 4/4369 \approx -1670$. That it is the replicate whose
   meeting time was 1828595 is likely but not checked. The data show the pattern the theory
   predicts: positive estimates with rare, huge, negative replicates (skewness $-64$ at
   $\alpha = 0.5$), and at $\alpha = 0.05$ none of the negative corrections that carry the
   mean have been sampled at all.
4. **A bug is not indicated.** The kernel's ratio, stationarity, coupling marginals and the
   `keep=2` shortcut were checked by the experiment; the residual of the coupled step is
   right (Setup); single chains alone, which involve no coupling or estimator code, still
   have $E[v_t] = +0.69$ at $t = 2\times 10^5$ ($\alpha = 0.5$) and $+1.05$ at
   $5\times 10^5$ ($\alpha = 0.05$). A check_coupling failure in the neck (A4,
   "passed False", met 0.000) is what Theorem 1 predicts: neither chain moves. If one
   still wants a bug test, run the same code on a target where the theory gives geometric
   tails, for instance the non-centered funnel, or this funnel with $v$ restricted to
   $v > -1$: the z-scores should then be centered at 0.

## Open points

- **Upper bound on the meeting-time tail.** The claim that $P(\tau > s)$ eventually decays
  faster than every polynomial, hence finite variance, rests on the sojourn model, not on a
  drift condition. A proof would need a subgeometric drift inequality
  $PV \le V - \phi(V) + b\mathbf 1_C$ with a $V$ that grows like $1/a(v)$ in the neck, and a
  bound on the coupled pair's meeting probability from $C \times C$. Not done.
- **Uniform moments** $\sup_t E\lvert h(X_t)\rvert^{2+\eta}$ for $h = v$ and $h = x_1^2$:
  plausible, not proved.
- **Accuracy of $a(v)$** at $\alpha = 0.05$ in the deep neck: the importance-sampling weights
  are dominated by few points (the median of $a(x)$ is 46 decades below the mean at
  $v = -16$ and up to 60 decades below it, at $v = -10$), so the values below $v = -8$ are order-of-magnitude estimates. Nothing above
  depends on them except the size of the astronomical variance.
- **The flux proxy** $p(v^*)$ uses the stationary occupation of the neck, which overstates a
  transient chain's (it exceeds 1 for $v^* \ge -2$ at $\alpha = 0.5$ and for $v^* \ge -1$ at
  $\alpha = 0.05$, and is not shown there). The predicted
  centers are therefore approximate.
- **The asymptotic constant $K$** of $a(v) \approx K e^{\gamma v}$ as a function of
  $\epsilon$, $\alpha$ and $\Sigma$ is not derived; at $\alpha = 0.5$ the fit gives
  $\ln K \approx 0.9$, at $\alpha = 0.05$ the asymptotic regime is not reached by $v = -16$.
- **Exact wording and numbering** of the JOA20 assumptions and of the cited theorems are from
  memory and marked to verify.

## References

- Biswas, N., Jacob, P. E. & Vanetti, P. (2019). Estimating convergence of Markov chains with
  L-lag couplings. *Advances in Neural Information Processing Systems 32*. (Theorem number of
  the TV bound to verify.)
- Brosse, N., Durmus, A., Moulines, É. & Sabanis, S. (2019). The tamed unadjusted Langevin
  algorithm. *Stochastic Processes and their Applications* 129(10), 3638 to 3663.
- Douc, R., Fort, G., Moulines, É. & Soulier, P. (2004). Practical drift conditions for
  subgeometric rates of convergence. *Annals of Applied Probability* 14(3), 1353 to 1377.
- Glynn, P. W. & Rhee, C.-H. (2014). Exact estimation for Markov chain equilibrium
  expectations. *Journal of Applied Probability* 51A, 377 to 389.
- Jacob, P. E., O'Leary, J. & Atchadé, Y. F. (2020). Unbiased Markov chain Monte Carlo
  methods with couplings (with discussion). *Journal of the Royal Statistical Society,
  Series B* 82(3), 543 to 600. (Assumption and proposition numbers to verify.)
- Jarner, S. F. & Hansen, E. (2000). Geometric ergodicity of Metropolis algorithms.
  *Stochastic Processes and their Applications* 85(2), 341 to 361.
- Jarner, S. F. & Roberts, G. O. (2002). Polynomial convergence rates of Markov chains.
  *Annals of Applied Probability* 12(1), 224 to 247.
- Middleton, L., Deligiannidis, G., Doucet, A. & Jacob, P. E. (2020). Unbiased Markov chain
  Monte Carlo for intractable target distributions. *Electronic Journal of Statistics* 14(2),
  2842 to 2891. (Form of the polynomial-tail condition to verify.)
- Neal, R. M. (2003). Slice sampling. *Annals of Statistics* 31(3), 705 to 767.
- Roberts, G. O. & Tweedie, R. L. (1996). Geometric convergence and central limit theorems for
  multidimensional Hastings and Metropolis algorithms. *Biometrika* 83(1), 95 to 110.
  (Theorem 5.1 on $\operatorname{ess\,sup} P(x,\{x\}) = 1$, to verify.)
- Roberts, G. O. & Tweedie, R. L. (1996). Exponential convergence of Langevin distributions
  and their discrete approximations. *Bernoulli* 2(4), 341 to 363.
- Tierney, L. (1994). Markov chains for exploring posterior distributions. *Annals of
  Statistics* 22(4), 1701 to 1762.
