# Background and correctness of the methods that pull request #220 combines (issue #225)

These notes argue, method by method, whether each piece of the automatic planner of
pull request #220 (commit 4d72848) is correct inside telescopic's framework, from its
construction and the literature rather than from experimental results. For each method
they give what it does in the notation of `docs/theory.md`, its sources, the argument
for its correctness with the exact conditions, where the conditions fail and what a fix
needs, and what the documentation must say. The experiments of #222, #223 and #224 are
explained, not used as evidence of correctness.

Three kinds of statement are kept apart, and each is labeled where it matters:

- **Proved in a source:** a result of a cited work. A reference marked "(to verify)" is
  one whose details I could not check; its claim should be checked before the
  documentation repeats it.
- **Derived here:** an argument made in these notes. It has not been reviewed.
- **Measured:** a number from an experiment, with the script that printed it. The short
  checks run for these notes are in `notes/experiments/i225_theory/` (listed at the end)
  and are quoted verbatim. The outputs of the earlier experiments cited as i222, i223 and
  i224 are in `notes/experiments/` on `main` (i222) or on the branches of #211 (657483f,
  i223) and #213 (1c886af, i224) until those pull requests merge.

## 0. What "correct" means here

`docs/theory.md` (Guarantees and their limits) reduces every claim of the package to
five conditions. The sections below check each method against them.

- **(C1) Invariance.** Each chain's kernel $P_\theta$ leaves $\pi$ invariant.
- **(C2) A faithful coupling.** The coupling $\bar P_\theta$ has both marginals equal to
  $P_\theta$, and a pair that is equal stays equal.
- **(C3) Choices before the run.** Every setting $\theta$ chosen from data (kernel, step,
  covariance, modes, warp, initial distribution $\pi_0$, $k$, $m$, $L$, Stein field) is
  a function of random numbers independent of the replicates. Then, given $\theta$, the
  replicates are i.i.d. runs of one coupled kernel and
  $\mathbb E[H^{(L)}_{k:m}\mid\theta] = \pi(h)$ whenever (C1), (C2) and (C4) hold for
  $P_\theta$ (theory.md, "Kernels chosen before the run").
- **(C4) Integrability.** One of the published sets of conditions holds for $P_\theta$,
  $\pi_0$ and $h$: JOA20 Prop. 3.1 (geometric tails of $\tau$ and
  $\sup_t \mathbb E|h(X_t)|^{2+\eta} < \infty$), Middleton et al. (2020) (polynomial
  tails of high enough order), or Douc et al. (2022) ($\mathbb E\tau^\kappa < \infty$,
  $h \in L^p(\pi)$, $d\pi_0/d\pi \le M$). Without (C4), $\mathbb E[H]$ need not equal
  $\pi(h)$ and need not exist.
- **(C5) Valid error bars.** The replicates are i.i.d. with finite variance; then the
  Student-t interval is asymptotically valid as $R \to \infty$. Its accuracy at a given
  $R$ depends on the shape of the replicates' distribution: skewness and a large fourth
  moment slow the convergence, and an infinite fourth moment makes the sample variance
  itself have infinite variance.

Two facts used repeatedly below.

**Fact A (MH is exact for any proposal).** A Metropolis-Hastings kernel with a proposal
density $q(x' \mid x)$ and acceptance $\min\{1, \pi(x')q(x\mid x')/(\pi(x)q(x'\mid x))\}$
is $\pi$-reversible, whatever $q$ is (Tierney 1994). With $q > 0$ everywhere and
$\pi$-irreducibility it is Harris recurrent, so the chain converges from every starting
point (Tierney 1994, Corollary 2, to verify the numbering). Proved in a source.

**Fact B (moments of $\pi_0$ enter).** If from every state the kernel rejects with
probability at least $c > 0$, then the law of $X_t$ contains the component
$c^t\,\pi_0$, so $\mathbb E|h(X_t)|^p \ge c^t\,\mathbb E_{\pi_0}|h(X_0)|^p$. Hence the
condition $\sup_t \mathbb E|h(X_t)|^{2+\eta} < \infty$ of JOA20 needs
$\mathbb E_{\pi_0}|h|^{2+\eta} < \infty$. Moreover, a replicate whose chain $X$ rejects
its first $m$ proposals has $\mathrm{MCMC}_{k:m} = h(X_0)$, so $\mathbb E_{\pi_0} h^2 =
\infty$ in general makes the replicates' variance infinite (the bias-correction terms
would have to cancel $h(X_0)$ exactly). Derived here; the lower bound on the
rejection probability holds for MALA in the tails of a light-tailed target and for any
mixture with such a component.

## 1. Stein control variates on coupled replicates (`control_variates.py`)

### 1.1 What it does

For a vector field $\phi : \mathbb R^d \to \mathbb R^d$ the Langevin-Stein operator is

$$(\mathcal A_\pi \phi)(x) = \nabla\cdot\phi(x) + \phi(x)\cdot\nabla\log\pi(x).$$

`make_stein_field(loc, cov)` builds $q$ fields
$\phi_j(x) = f_j(u_{c}(x))\,\Sigma_{:,c}$ with $u_c = s_j(x_c - a_c)/\sigma_c$: $d$
constant fields (the preconditioned score), $d$ linear fields, and up to
$\max(32, 2d) - 2d$ scalar templates (erf, tanh, logistic, arctan, Gaussian, Cauchy,
inverse square root, algebraic sigmoid, and, unless `allow_unbounded_poly=False`,
quadratic and cubic) anchored at two quantiles. With the default $q_{\max} = 32$ the
quadratic and cubic templates enter only for $d \le 3$. `stein_basis` integrates each
$\mathcal A_\pi\phi_j$ against each replicate's signed measure,

$$Z_{r,j} = \hat\pi_r(\mathcal A_\pi\phi_j),$$

and `apply_control_variates(H, Z)` returns the mean of
$H^{\mathrm{cv}}_r = H_r - Z_r\hat\beta^{(-k)}$, $r \in I_k$, where $\hat\beta^{(-k)}$ is
fitted on the other $K-1$ folds, with the Student-t interval of the $H^{\mathrm{cv}}_r$
treated as i.i.d.

Sources: the zero-variance principle of Assaraf & Caffarel (1999); its MCMC form with
polynomial fields, Mira, Solgi & Imparato (2013); the nonparametric version, Oates,
Girolami & Chopin (2017); penalized regression for many features, South, Oates, Mira &
Drovandi (2023); cross-fitting, Chernozhukov et al. (2018); the review of Anastasiou et
al. (2023).

### 1.2 The Stein identity and its conditions

Let $\Omega = \{x : \pi(x) > 0\}$ be open with a piecewise smooth boundary, $\pi \in C^1(\Omega)$,
and $\phi \in C^1(\Omega)$. On $\Omega$,

$$\pi\,\mathcal A_\pi\phi = \pi\,\nabla\cdot\phi + \phi\cdot\nabla\pi = \nabla\cdot(\pi\phi).$$

For a bounded region $\Omega_\rho = \Omega \cap \{|x| < \rho\}$ the divergence theorem gives

$$\int_{\Omega_\rho} \pi\,\mathcal A_\pi\phi\,dx = \oint_{\partial\Omega \cap \{|x|<\rho\}} \pi\,\phi\cdot n\,dS
+ \oint_{\Omega \cap \{|x| = \rho\}} \pi\,\phi\cdot n\,dS,$$

with $n$ the outward normal. Hence $\mathbb E_\pi[\mathcal A_\pi\phi] = 0$ under three
conditions (derived here; the same conditions appear in Mira et al. 2013 and Oates et
al. 2017 in their own forms):

1. **Integrability:** $\pi\,|\mathcal A_\pi\phi| \in L^1(\Omega)$, so the left side converges to
   $\mathbb E_\pi[\mathcal A_\pi\phi]$ as $\rho \to \infty$.
2. **No flux at infinity:** the sphere term tends to 0 along some sequence
   $\rho_n \to \infty$. A sufficient condition is $\pi|\phi| \in L^1$: then
   $\int_0^\infty \oint_{|x|=\rho}\pi|\phi|\,dS\,d\rho < \infty$, so the sphere integral
   cannot stay bounded away from 0.
3. **No flux through the boundary of the support:** $\oint_{\partial\Omega}\pi\phi\cdot n\,dS
   = 0$. This holds when $\Omega = \mathbb R^d$, when $\pi \to 0$ at $\partial\Omega$ with
   $\phi$ bounded there, or when $\phi\cdot n = 0$ on $\partial\Omega$.

In general $\mathbb E_\pi[\mathcal A_\pi\phi] = \oint_{\partial\Omega}\pi\,\phi\cdot n\,dS$,
which is the bias of a control variate built from $\phi$, multiplied by its weight.

**Condition 3 in the package.** The package never checks it. `stein_basis` says only
"under mild boundary conditions". A target written with `log_prob = -inf` outside a
region violates it whenever $\pi$ is positive at the edge.

### 1.3 Exp(1) on $x > 0$: the measured bias of +1.00

For $\pi(x) = e^{-x}$ on $(0, \infty)$, $\nabla\log\pi = -1$, and condition 3 fails:

$$\mathbb E_\pi[\mathcal A_\pi\phi] = \big[\pi\phi\big]_0^\infty = -\phi(0).$$

The constant field gives $\mathcal A\phi = -1$ at every point, a column with zero
variance, which the fitter drops. The linear field $\phi(x) = x - \mu$ gives
$\mathcal A\phi = 1 - (x - \mu)$, so $h(x) = x = (1+\mu) - \mathcal A\phi(x)$ exactly:
every fitter finds $\beta = -1$ and returns $H_r - Z_r\beta = 1 + \mu$ for every replicate,
with a standard error of 0. With $\mu$ the pilot mean, about 1, the estimate is 2. This
is the +1.00 of i224 for all seven fitters, with SE 0.004 coming only from the spread of
$\mu$ between repeats (measured, `i224_control_variates.out`, `exp_x(-inf)`). Derived
here, and checked by quadrature (`stein_boundary.out`):

```
q = 25; max |E_pi[A phi_j] - (-phi_j(0))| over columns = 2.52e-14
E_pi[A phi_j] for the first 6 columns (score, linear, erf q50, erf q90, tanh q50, tanh q90): [-1.      1.      0.6827  0.9775  0.7616  0.9794]
pilot OLS beta on (constant, linear) fields = [ 0. -1.]; CV estimate 2.0000 +- 0.0000; plain 1.0029; predicted bias -beta . E[Z] = 1.0000
```

The planner inherits it. On this target `plan_sampler` chooses the `tamed` branch and
`SamplingPlan.estimate` returns 2.017 with a standard error of 0 from every seed, while
the plain estimate is right (`planner_exp.out`):

```
seed 1: plain 1.0689 +- 0.0760; control variates 2.0170 +- 0.0000  (exact 1)
seed 2: plain 0.9086 +- 0.1108; control variates 2.0170 +- 0.0000  (exact 1)
```

Gamma(4) in i224 also has support $x > 0$, but $\pi(0) = 0$ there, so condition 3 holds
and no bias appears.

**Fixes, and what each needs.**

1. **Sample in unconstrained coordinates.** With $u = \log x$,
   $\tilde\pi(u) = \pi(e^u)e^u$ is positive on $\mathbb R$ and the identity holds for
   fields in $u$ (pushed forward as in 1.9). Quadrature: max
   $|\mathbb E_{\tilde\pi}[\mathcal A\psi_j]| = 2.03\times10^{-13}$; i224's `exp_logx`
   shows no bias. This needs a log or logit warp, which the package does not have; the
   pushforward machinery of 1.9 already handles any diffeomorphism.
2. **Fields that vanish at the boundary.** Multiplying each field by a function that is
   0 on $\partial\Omega$, here $\tilde\phi(x) = x\,\phi(x)$ with
   $\nabla\cdot\tilde\phi = \phi + x\phi'$, restores condition 3: quadrature gives max
   $|\mathbb E[\mathcal A\tilde\phi_j]| = 1.97\times10^{-14}$. This needs the boundary to
   be known, which a black-box `log_prob` does not give.
3. **Detect.** Any atom, tuning draw or proposal with `log_prob = -inf` shows that the
   support is not $\mathbb R^d$. A statistical check also works: on independent draws
   (tuning or pilot), each column of $\mathcal A\phi$ should have mean 0 within its
   standard error; here the constant column is $-1$ at every draw and the others sit at least 9
   standard errors from 0 (median 69) (`stein_boundary.out`). A detection should switch the
   control variates off (or to fix 1 or 2) rather than drop columns chosen on the
   replicates, which would make the field depend on the replicates.

Fix 3 is needed in any case, because a user can pass any field to `stein_basis`.

### 1.4 Each replicate's $Z_r$ is unbiased for 0 only under (C4) for $\mathcal A\phi$

$Z_{r,j}$ is the package's estimator of $\pi(\mathcal A_\pi\phi_j)$ from replicate $r$.
It has mean $\pi(\mathcal A_\pi\phi_j) = 0$ when the identity of 1.2 holds and (C4)
holds with $h = \mathcal A_\pi\phi_j$. The second condition is about the test function
$\mathcal A_\pi\phi$, which grows faster than $h$ usually does: for a field of polynomial
degree $a$ and a gradient growing like $|x|^{b}$, $|\mathcal A\phi| \sim |x|^{a+b}$.

### 1.5 Finite variance, heavy tails and singular gradients

The estimate is unbiased for any $\beta$ independent of the fold (1.6), but its error
bar needs $\mathrm{Var}(H^{\mathrm{cv}}_r) < \infty$, and its accuracy at finite $R$
needs light tails.

- **Heavy-tailed targets.** For Student's $t_\nu$, $\nabla\log\pi = -(\nu+1)x/(\nu+x^2)$
  is bounded, so a field of degree $a$ gives $\mathcal A\phi \sim |x|^{a-1}$ at infinity,
  and $\mathcal A\phi \in L^2(\pi)$ iff $2(a-1) < \nu$. On $t_3$, the quadratic field
  ($a = 2$) has finite variance and the cubic one does not; on $t_2$, the quadratic one
  already has infinite variance, and the cubic one is not even integrable, so condition 1
  fails and $\mathbb E[\mathcal A\phi]$ is undefined (derived here). The default field at
  $d = 1$ contains both. Any weight on such a column gives
  $\mathrm{Var}(H^{\mathrm{cv}}) = \infty$; the undercoverage of i224 on $t_3$ and $t_2$
  (for example 0.000 for `E pilotOLS+PRfield` on $t_2$) is what (C5) predicts when it
  fails, and on $t_2$ and $t_3$'s $x^2$, $h$ itself has infinite variance.
- **Light-tailed targets with a heavy-tailed $\pi_0$.** By Fact B, a feature with
  $|\mathcal A\phi| \sim |x|^p$ needs $\mathbb E_{\pi_0}|x|^{2p} < \infty$ for finite
  variance. The unimodal planner branch starts from `StudentT(df=8)`, which has moments
  of order below 8 only, and keeps `allow_unbounded_poly=True`, so for $d \le 3$ its field
  has a cubic column. On a Gaussian-tailed target the cubic column has
  $\mathcal A\phi \sim |x|^4$, which needs $\mathbb E_{\pi_0}|x|^8 = \infty$: that column's
  $Z_r$ has infinite variance. The code comment ("df=8 ... keeping finite moments
  through order 7 so linear/quadratic Stein control variates have finite variance") is
  right for the linear and quadratic columns and wrong for the cubic one (derived here,
  not measured).
- **Singular gradients.** Where $\nabla\log\pi$ blows up, bounded fields inherit its
  tails. For Gamma(4), $\nabla\log\pi = 3/x - 1$ and every field with $\phi(0) \ne 0$
  gives $\mathcal A\phi \approx 3\phi(0)/x$ near 0. Since
  $\mathbb E_\pi[x^{-p}] = \Gamma(4-p)/\Gamma(4)$ is finite iff $p < 4$, these features
  have finite variance and infinite fourth moment. Section 1.6 shows that this is what
  breaks the interval in i224. On a funnel in its original coordinates,
  $|\nabla\log\pi| \sim e^{-v/2}$ and
  $\mathbb E[e^{-pv/2}] = e^{9p^2/8}$ for $v \sim N(0, 9)$: finite at every order but
  $e^{4.5}$ already at $p = 2$. The pushforward field of 1.9 removes this, because
  $\mathcal A_\pi\phi(x) = \mathcal A_{\tilde\pi}\psi(u)$ and $\tilde\pi$ is Gaussian.

**What a fix needs.** Choose fields whose $\mathcal A\phi$ has at least four moments
under the chain: bounded fields with a bounded or linearly growing score, or fields
weighted to decay where the score grows; and decide the field from the tails seen in
tuning (for example, drop unbounded templates when $\pi_0$ or the target has polynomial
tails).

### 1.6 Cross-fitting: unbiased, and why its interval undercovered

**Unbiasedness (proved in the docstring; correct).** For $r \in I_k$,
$\hat\beta^{(-k)}$ is a function of the other folds, which are independent of
$(H_r, Z_r)$. If $\mathbb E[Z_r] = 0$ and the products are integrable,
$\mathbb E[Z_r\hat\beta^{(-k)}] = \mathbb E[Z_r]\,\mathbb E[\hat\beta^{(-k)}] = 0$, so
$\mathbb E[H^{\mathrm{cv}}_r] = \pi(h)$ for any fitter. This is the device of
Chernozhukov et al. (2018).

**The variance of the cross-fitted mean (derived here).** Let the $R$ replicates be
i.i.d., the folds have equal size $n = R/K$, $\Sigma_Z = \mathrm{Var}(Z_r)$, and
$\beta^\star = \Sigma_Z^{-1}\mathrm{Cov}(Z_r, H_r)$ the population projection. Write
$\tilde e_r = H_r - Z_r\beta^\star - \pi(h)$, so $\mathbb E[\tilde e_r Z_r] = 0$; let
$\delta_k = \hat\beta^{(-k)} - \beta^\star$ and $S_k = \sum_{r \in I_k} Z_r$. Then

$$\hat\mu - \pi(h) = \bar{\tilde e} - \frac1R\sum_k S_k\delta_k .$$

Three facts make most terms vanish: $S_k$ is independent of $\delta_k$ and has mean 0;
for $i \notin I_k$, $S_k$ is independent of $(\tilde e_i, \delta_k)$; and for
$i \in I_k$, $\mathbb E[\tilde e_i Z_i\delta_k] = \mathbb E[\tilde e_i Z_i]\,
\mathbb E[\delta_k] = 0$. So $\mathrm{Cov}(\bar{\tilde e}, \sum_k S_k\delta_k) = 0$,
$\mathbb E[(S_k\delta_k)^2] = n\,\mathbb E[\delta_k^\top\Sigma_Z\delta_k]$, and

$$\boxed{\mathrm{Var}(\hat\mu) = \frac{V_1}{R} + \frac{C}{R^2}}, \qquad
V_1 = \sigma_e^2 + \mathbb E[\delta^\top\Sigma_Z\delta], \quad
C = \sum_{k \ne l}\mathbb E[(S_k\delta_k)(S_l\delta_l)],$$

with $\sigma_e^2 = \mathrm{Var}(\tilde e_r)$. The term $C$ exists because $\delta_k$ is
fitted on fold $l$ and $\delta_l$ on fold $k$. With $w_r = H^{\mathrm{cv}}_r - \pi(h)$,
$\mathbb E\sum_r w_r^2 = R V_1$ and $\mathbb E[R\bar w^2] = V_1 + C/R$, so the sample
variance $s^2$ of the $H^{\mathrm{cv}}_r$ has

$$\mathbb E\Big[\frac{s^2}{R}\Big] = \frac{V_1}{R} - \frac{C}{R^2(R-1)} .$$

The interval therefore sees $V_1$, including the error of the weights, but misses
$C/R^2$ (and counts it with the wrong sign). To first order in the weights' error, for
least squares, $C \approx \frac{K}{K-1}\operatorname{tr}\big[(\Sigma_Z^{-1}B)^2\big]$
with $B = \mathbb E[\tilde e\,Z^\top Z]$: it is large when the residual is correlated
with squares of the features (heteroscedastic, nonlinear relations) and when the
features are heavy-tailed. For a fixed number of features and a consistent fitter,
$C/R^2$ is of smaller order than $V_1/R$, so the interval is asymptotically valid, as the
docstring says; at $R$ = 32 to 128 with $q = 25$ it need not be.

**Numerical check of the identity** (`cv_crossfit.out`, part 1: Gaussian features,
$H = Z_1 + b(Z_2^2 - 1) + \sigma\varepsilon$, OLS cross-fit, 4000 repeats):

```
  C (simulated) = 7.3422 +- 1.1859; first-order prediction K/(K-1) tr((Sigma^-1 B)^2) = 5.3333
  Var(est): simulated 0.11080, identity V1/R + C/R^2 = 0.11316
  E[s^2/R]: simulated 0.10591, identity V1/R - C/(R^2(R-1)) = 0.10576
  coverage 0.916
```

**What broke the interval in i224.** To separate MCMC from the fit, `cv_crossfit.py`
replaces each replicate by one exact Gamma(4) draw, with the package's field ($q = 25$)
and $K = 4$. The undercoverage reappears without any Markov chain, so it is a property
of the cross-fitted estimator (`cv_crossfit.out`, part 2):

> **Correction (2026-12-06).** The pilot (F) and split (D) rows below call
> `fit_control_weights` with `ndim=1`. On Gamma(4), $x$ lies in the span of the constant
> and linear features, and that call finds the exact control variate, so its coverage
> reflects a near-zero residual, not a working interval. Called as the package calls it,
> a pilot fit covers about 0.89 (`i226_repro/ndim_check.out`, `i226_repro/c2_followup.out`).
> The procedure adopted instead is in `i226_control_variates.out` (DECISIONS #300).

```
R = 32:  B cross-fit FCW (PR)  ... ratio 0.749  cover 0.736  median excess kurtosis of H_cv 11.4
         F pilot FCW           ... ratio 0.989  cover 0.926  median excess kurtosis of H_cv 0.9
         D split FCW (half)    ... ratio 0.905  cover 0.923  median excess kurtosis of H_cv 0.2
R = 128: B cross-fit FCW (PR)  ... ratio 0.838  cover 0.849  median excess kurtosis of H_cv 34.7
         F pilot FCW           ... ratio 1.049  cover 0.947  median excess kurtosis of H_cv 2.5
         D split FCW (half)    ... ratio 1.043  cover 0.947  median excess kurtosis of H_cv 1.7
```

(`ratio` is the mean of $s^2/R$ over repeats divided by the variance of the estimate
across repeats.) `cv_crossfit2.out` splits the cross-fit's undercoverage into its parts:

```
poly=True R=32 q=25: E[s2/R]/Var(est) 0.836; coverage (a) package 0.745  (b) oracle sd 0.956  (c) s2 rescaled 0.764; estimate excess kurtosis 4.7; median s2/R / Var(est) 0.228
poly=True R=128 q=25: E[s2/R]/Var(est) 0.917; coverage (a) package 0.861  (b) oracle sd 0.937  (c) s2 rescaled 0.871; estimate excess kurtosis 0.7; median s2/R / Var(est) 0.527
```

With the true standard deviation the interval covers (b); correcting the mean shortfall
$C$ alone barely helps (c). The main cause is that $s^2$ is a poor estimate: its median
is 23% to 53% of the true variance. The mechanism (derived here, consistent with these
numbers): with $n_{\mathrm{train}} = 24$ or 96 rows for 25 features, the weights' error
dominates, $V_1 \approx \mathbb E[\delta^\top\Sigma_Z\delta] \gg \sigma_e^2$, so
$H^{\mathrm{cv}}_r - \pi(h) \approx -Z_r\delta_k$ inherits the tails of the features; by
1.5 these have an infinite fourth moment on Gamma(4), so $s^2$ has infinite variance and
is usually far below its mean. The fitter's shrinkage (1.8) breaks the exact
cancellation of the $1/x$ singularity between the constant and linear columns
($\mathcal A$ of $x - \mu$ plus $\mu$ times $\mathcal A$ of 1 equals $4 - x$), which is
why even large-sample fits leave heavy-tailed residuals (i224's `H pilotRidge`, below).
The cross-fold term $C$ adds a further 8% to 25% shortfall in the mean.

**Conditions for the interval of `apply_control_variates`.** Asymptotically ($R \to
\infty$, $q$ fixed): $H_r, Z_r \in L^2$, a fitter whose weights converge, and
$\mathbb E[Z_r] = 0$. For accuracy at a practical $R$, in addition: features and
residuals with finite fourth moments (no singular scores, no unbounded fields on
polynomial tails), $q$ small against $n_{\mathrm{train}} = R(K-1)/K$ (an informal rule
would be $n_{\mathrm{train}} \ge 10q$; not derived), and a fitter whose error is small
against $\sigma_e$. The defaults ($q = 32$ at $R = 32$, $K = 4$) do not meet the second
group.

### 1.7 Weights fitted on independent pilot states

If $\beta$ is a function of random numbers independent of the replicates, as for weights
fitted on tuning or pilot states, then $H^{\mathrm{cv}}_r = H_r - Z_r\beta$ is a fixed
function of replicate $r$ alone. Given $\beta$, the adjusted replicates are exactly
i.i.d., $\mathbb E[H^{\mathrm{cv}}_r\mid\beta] = \pi(h)$ when $\mathbb E[Z_r] = 0$, and
the error bar has the meaning of (C5) given $\beta$. Derived here, as a special case of
(C3). The estimate is unbiased whatever the pilot's states are, including states that
are only approximately $\pi$-distributed: their bias moves $\beta$, not the estimate.

The price is variance. Given $\beta$,
$\mathrm{Var}(H^{\mathrm{cv}}_r) = \mathrm{Var}(H_r - Z_r\beta^\star) +
(\beta - \beta^\star)^\top\Sigma_Z(\beta - \beta^\star)$, where $\beta^\star$ is the
projection under the replicates' joint law of $(H_r, Z_r)$. A pilot regression of
$h(x)$ on $\mathcal A\phi(x)$ over states estimates a different coefficient, the
projection under $\pi$ of single states, because a replicate is a signed-measure average
whose variance involves the autocorrelation of the chain and the bias corrections. The
two coincide in the zero-variance case: if $h - \pi(h) = \mathcal A\phi\cdot\beta$
exactly, then $H_r - Z_r\beta = \hat\pi_r(h - \mathcal A\phi\cdot\beta) = \pi(h)$ for
every replicate, since each signed measure has total mass 1. This is why the pilot fits
of i224 are exact to rounding on the Gaussian and Gamma first moments.

Pilot weights guarantee i.i.d. replicates, not light tails: i224's `H pilotRidge`
(ridge with penalties down to $10^{-10}s_{\max}^2$ on 25 standardized columns)
undercovered at 0.63 on Gamma(4) at $R = 32$, with $\mathrm{Var}(A)/\mathrm{Var}(H) = 4.9\times10^7$,
because the near-interpolating fit leaves residuals of size about $10^{-6}$ that are
dominated by the heavy-tailed columns of 1.5. The interval is then asymptotically valid
but inaccurate at $R \le 128$, for the reason of 1.6.

### 1.8 `fit_control_weights`

For each column of $h$, the fitter standardizes the features, forms up to 8 candidate
subsets (the coordinate's own constant and linear columns, the 1 to 6 features most
correlated with $y$, and unions of the two), and for each subset chooses a ridge
penalty on a grid of 25 values by exact leave-one-out error multiplied by
$1 + 1.2\,\mathrm{df}/n$. The best subset is shrunk by
$\max\{0, 1 - (\mathrm{df}/\mathrm{df}_{\mathrm{res}})(1 - r^2)/r^2\}$ (no shrinkage
when $r^2 \ge 0.998$), a positive-part shrinkage of the Stein-rule kind for regression
coefficients (compare Copas 1983, to verify the exact form), and discarded unless its
penalized leave-one-out error is 0.5% below the variance of $y$.

Correctness: none of this can bias the estimate, because it is applied only to training
folds or to pilot data (1.6, 1.7). Efficiency: no guarantee. The penalty factor 1.2, the
subset list, the threshold 0.5% and the 0.998 cutoff are tuning constants without a
derivation. The correlation screening uses the same training rows as the fit, so in
small folds it selects features by chance, which adds to $\mathbb E[\delta^\top\Sigma_Z\delta]$.
The shrinkage multiplies all weights of the subset by one factor, which preserves their
ratio but scales an exact cancellation (1.6) away from exactness whenever $r^2 < 0.998$.

### 1.9 The pushforward Stein field under a warp

For a diffeomorphism $x = T(u)$ with Jacobian $J = J_T(u)$, a field $\psi$ in $u$ and
$\tilde\pi(u) = \pi(T(u))|\det J|$, `pushforward_stein_field` sets

$$\phi(x) = J\psi(u), \qquad \nabla_x\cdot\phi(x) = \nabla_u\cdot\psi(u) +
\psi(u)\cdot\nabla_u\log|\det J(u)| .$$

**Derivation (derived here; the Piola identity of continuum mechanics).** The Piola
transform satisfies $\nabla_x\cdot\big(J\psi/\det J\big) = (\det J)^{-1}\nabla_u\cdot\psi$.
Writing $J\psi = \det J\cdot(J\psi/\det J)$,

$$\nabla_x\cdot(J\psi) = \nabla_u\cdot\psi + \frac{(J\psi)\cdot\nabla_x\det J}{\det J}
= \nabla_u\cdot\psi + \psi\cdot\nabla_u\log|\det J|,$$

using $J^\top\nabla_x = \nabla_u$. And $\phi\cdot\nabla_x\log\pi = \psi\cdot
J^\top\nabla_x\log\pi$. Adding,
$\mathcal A_\pi\phi(x) = \nabla_u\cdot\psi + \psi\cdot(J^\top\nabla_x\log\pi +
\nabla_u\log|\det J|) = \mathcal A_{\tilde\pi}\psi(u)$. Hence
$\mathbb E_\pi[\mathcal A_\pi\phi] = \mathbb E_{\tilde\pi}[\mathcal A_{\tilde\pi}\psi]$,
and the conditions of 1.2 are to be checked for $\tilde\pi$ and $\psi$ on $u$-space.

**The two built-in warps.** For `ExponentialScaleWarp`,
$x_j = s_j + (u_j - s_j)e^{\gamma_j(u_c - s_c)}$ ($j \ne c$), $x_c = u_c$, so
$(J\psi)_j = e^{\gamma_j(u_c-s_c)}\psi_j + \gamma_j(u_j - s_j)e^{\gamma_j(u_c-s_c)}\psi_c$,
$(J\psi)_c = \psi_c$, and $\nabla_u\log|\det J| = (\sum_j\gamma_j)\,e_c$, which is the
code's Liouville term $\psi_c\sum_j\gamma_j$. For `PolynomialShearWarp`,
$x_j = u_j + s_j + \sum_{i\in\mathrm{pa}(j)}(a_{ji}u_i^2 + b_{ji}u_i)$, $J$ is unit
triangular, $\det J = 1$, and $(J\psi)_j = \psi_j + \sum_{i\in\mathrm{pa}(j)}(2a_{ji}u_i
+ b_{ji})\psi_i$, as coded. Both match. Checked numerically against finite differences
of $\phi$ and against the pointwise identity (`pushforward_check.out`):

```
exponential: q = 32; max relative error of div phi against finite differences 5.6e-11; max relative |A_pi phi(x) - A_pi~ psi(u)| 1.9e-16
shear: q = 32; max relative error of div phi against finite differences 2.2e-11; max relative |A_pi phi(x) - A_pi~ psi(u)| 1.2e-17
```

### 1.10 What the documentation must say

- The identity $\mathbb E_\pi[\mathcal A_\pi\phi] = 0$, its three conditions, and in
  particular that it fails on a target with `log_prob = -inf` outside a region where
  $\pi$ is positive at the edge, with the size of the bias
  ($\beta^\top\oint\pi\phi\cdot n$). Name the remedies: unconstrained coordinates, or
  fields that vanish at the boundary.
- That a field's features must have finite variance under the chain for the error bar to
  hold, with the polynomial-tail rule of 1.5 and the role of $\pi_0$'s moments.
- That the cross-fitted estimate is unbiased for any fitter, and its interval is valid
  only as $R \to \infty$, and at $R$ in the tens to hundreds can undercover badly
  when features are heavy-tailed or numerous relative to $R$; that weights fixed before
  the run (pilot) or fitted on a held-out half give i.i.d. adjusted replicates.
- Whatever replaces the current default should be stated with its measured coverage.

## 2. `TamedMALA` (`kernels/tamed_mala.py`)

### 2.1 What it does, and why it is exact

With $B = \epsilon C$, $CC^\top = \Sigma$, and the whitened drift
$h(x) = B^\top\nabla\log\pi(x)$, the tamed drift is
$d_i(x) = h_i/(1 + \alpha|h_i|)$, so $|d_i| < 1/\alpha$. The proposal is
$x' = x + B(d(x)/2 + z)$, $z \sim N(0, I)$, a draw from
$q(\cdot\mid x) = N(x + Bd(x)/2, \epsilon^2\Sigma)$, and the MH log-ratio is
$\log\pi(x') - \log\pi(x) + \tfrac12(\lVert z\rVert^2 - \lVert z + (d + d')/2\rVert^2)$,
which is the exact Gaussian ratio (the normalizing constants cancel because the
covariance does not depend on the state). By Fact A the kernel is $\pi$-reversible for
every $\alpha > 0$ and every taming function (C1). The `NaN` and `inf` handling keeps
this: a proposal with a non-finite position or `-inf` density is rejected, and a pair
$(x, x')$ whose ratio is `NaN` because either drift is `NaN` is rejected in both
directions, which keeps detailed balance. The taming is the coordinate-wise form of the
tamed unadjusted Langevin algorithm (tULAc) of Brosse, Durmus, Moulines & Sabanis (2019),
here used inside MH and applied in whitened coordinates.

### 2.2 The coupling keeps each marginal

The two proposals are $N(\mu_x, \epsilon^2\Sigma)$ and $N(\mu_y, \epsilon^2\Sigma)$ with
$\mu = x + Bd/2$. In whitened coordinates they are $N(0, I)$ shifted by
$\delta = B^{-1}(\mu_x - \mu_y)$. `_reflection` draws $z$ for $x$, sets $y$'s noise to
$z + \delta$ (so the proposals coincide) when $\log u < -z\cdot\delta - |\delta|^2/2$,
that is with probability $\min\{1, \varphi(z+\delta)/\varphi(z)\}$, and otherwise to the
reflection $z - 2(z\cdot e)e$, $e = \delta/|\delta|$. This is the reflection-maximal
coupling (Lindvall & Rogers 1986 for diffusions; for MCMC proposals, JOA20 and
Bou-Rabee, Eberle & Zimmer 2020): each noise is exactly $N(0, I)$, and the proposals
coincide with probability $1 - \mathrm{TV} = 2\Phi(-|\delta|/2)$, the maximum. Both
chains then use one uniform for acceptance, which is marginally uniform, so each chain
makes an exact MH step (C2, marginals). For $x = y$, $\delta = 0$, the proposals
coincide, and the same uniform decides both: equal chains stay equal (C2,
faithfulness). Nothing in this argument uses the form of $d$, which is why any drift,
tamed or bounded, can be coupled this way provided the covariance does not depend on the
state. Proved in the sources for the coupling; its use with an arbitrary drift is
derived here.

### 2.3 Why plain MALA fails where the gradient grows faster than linearly

Roberts & Tweedie (1996a) show that for $\pi(x) \propto e^{-\gamma|x|^\beta}$ in one
dimension MALA is geometrically ergodic for $1 \le \beta < 2$, for $\beta = 2$ only with
a small enough step, and not geometrically ergodic for $\beta > 2$ (nor for $\beta < 1$).
The mechanism: in the tails the drift $\epsilon^2\Sigma\nabla\log\pi/2$ grows faster than
$|x|$ and throws the proposal far beyond the origin into negligible density, so the
acceptance probability tends to 0 and the chain sticks. By Roberts & Tweedie (1996b), a
Metropolis-Hastings chain whose rejection probability is not bounded away from 1 is not
geometrically ergodic.

Consequence for the estimator (derived here). JOA20's sufficient conditions for
geometric meeting times combine a geometric drift condition of the marginal kernel with
a coupling that meets with probability bounded below on its sublevel sets (JOA20,
Section 3). Without geometric ergodicity, the tail of $\tau$ is set by how long a chain
started in the tails stays stuck. If the time stuck at $x$ grows like
$e^{c|x|^\kappa}$ and $\pi_0$ has a polynomial tail $P(|X_0| > a) \sim a^{-\nu}$, as the
planner's `StudentT(df=8)` does, then
$P(\tau > t) \gtrsim P(|X_0| > (\log t/c)^{1/\kappa}) \sim (\log t)^{-\nu/\kappa}$, which
decays more slowly than any power: $\mathbb E\tau = \infty$, and all three sets of
conditions in (C4) fail. The estimator then need not have mean $\pi(h)$ or any mean. The
shipped MALA arm of i223 had 96 of 100 pilot pairs censored at $10^5$ on the funnel
and 17 of 100 on the 2-d banana (measured), consistent with this.

### 2.4 What taming buys in theory

- Hutzenthaler, Jentzen & Kloeden (2011) prove that the explicit Euler scheme diverges in
  moments for SDEs with superlinearly growing drift, and (2012) that the tamed Euler
  scheme converges strongly. Brosse et al. (2019) prove non-asymptotic total-variation
  and Wasserstein bounds for the tamed (unadjusted) Langevin algorithm, including the
  coordinate-wise version, for targets whose gradient grows polynomially. These are
  results about unadjusted, biased chains; they motivate the drift but do not transfer
  to the adjusted kernel.
- For the adjusted kernel, the relevant property is that the drift is bounded:
  $|Bd/2| \le \epsilon\lVert C\rVert\sqrt d/(2\alpha)$. A MALA with a truncated drift
  (MALTA) was introduced by Roberts & Tweedie (1996a), who show it to be geometrically
  ergodic under conditions of the kind that make random-walk Metropolis geometrically
  ergodic (to verify the exact statement); Atchadé (2006) proves geometric ergodicity of
  a truncated-drift MALA under conditions in the style of Jarner & Hansen (2000). I know
  of no proof for this exact coordinate-wise smooth taming. By the same argument (a
  bounded perturbation of a random-walk proposal), one expects geometric ergodicity under
  the Jarner-Hansen conditions (super-exponentially light tails with regular contours);
  this is not proved here.
- Taming does nothing for targets on which random-walk Metropolis is not geometrically
  ergodic either, such as the funnel (2.6).

### 2.5 Higher cost on smooth targets

At stationarity on a Gaussian matched to $\Sigma$, $h = -\epsilon y$ with
$y \sim N(0, I)$, so $|h_i| \approx \epsilon$, and $\alpha = 0.5$ damps the drift by
$1/(1 + 0.5\epsilon|y_i|)$, 15% to 30% at typical steps: the bulk is tamed too. Heuristic
(derived here, not proved): the proposal mean departs from the Langevin mean by
$\alpha\epsilon^3 y|y|/2$ in whitened units; such a perturbation breaks the cancellation
that gives MALA its $d^{-1/6}$ step scaling (Roberts & Rosenthal 1998) and adds a term of
variance of order $\alpha^2\epsilon^4$ per coordinate to the log-acceptance ratio, so the
step must shrink like $(\alpha^2 d)^{-1/4}$ until it reaches MALA's $d^{-1/6}$ regime.
Measured in i223 on the rotated Gaussian, the ratio of the tuned steps of `T0.5` and `M`
was 0.73, 0.55 and 0.42 at $d$ = 10, 100 and 1000, and the inefficiency 26 against 10,
76 against 29, 294 against 50; on `logistic:6`, 1.03 against 0.35. This is consistent
with the heuristic; the exponent has not been fitted.

### 2.6 The funnel: z of +11 to +12, and what can be said about bias

What is established: the kernel is $\pi$-invariant (2.1; i223 A2 and A3 agree) and its
coupling is faithful with exact marginals (2.2; i223 A4). What is not established is
(C4), and without it "no bias" cannot be concluded.

Mechanism (derived here). In Neal's funnel, $x_i\mid v \sim N(0, e^v)$, so at $v = -4$
the conditional scale is 0.14, while the proposal scale is fixed at about
$\epsilon\sqrt{\Sigma_{ii}} \approx 0.32\sqrt{10} \approx 1$. In the neck almost every
proposal lands at negligible density, the rejection probability tends to 1 as
$v \to -\infty$, and by Roberts & Tweedie (1996b) neither MALA, nor TamedMALA, nor
random-walk Metropolis is geometrically ergodic on the funnel. Taming bounds the drift
but does not adapt the scale. The marginal chain therefore enters the neck very slowly:
measured in i223 B1, single chains from the matched start had $\mathbb E[v_t] = +0.69$
and $P(v_t < -2) = 0.137$ at $t = 200{,}000$, against 0 and 0.2525. A coupled estimator
cannot mix faster than its marginal chain (JOA20, Section 6), so the averages are
dominated by states outside the neck and the corrections that would restore the neck's
mass sit in rare replicates with very late meetings (pooled 8000 replicates for
$\alpha = 0.5$: skewness $-64$, one replicate holding 0.80 of the sum of squares,
maximum meeting time 1,828,595).

Whether $\mathbb E[H] = \pi(h)$ holds then depends on the tail of $\tau$, which no finite
run can establish. The pooled means were $+0.578 \pm 0.239$ ($z = +2.4$, 8000 replicates,
$\alpha = 0.5$) and $+1.220 \pm 0.099$ ($z = +12.3$, 20,000 replicates, $\alpha = 0.05$).
The second is not "without bias" in any testable sense: either (C4) fails and the
expectation is not $\pi(h)$, or the replicates' distribution has a tail so heavy that
its sample mean has not begun to converge. Both give a confidently wrong answer at
any practical $R$, and the documentation should not claim either. The remedy is the
exponential warp of section 6, under which the target is Gaussian.

### 2.7 A bounded drift (i223's H5)

H5 keeps the drift unchanged where $|h_i| \le 5\epsilon$ and bounds it by $10\epsilon$
beyond. It has the same guarantees of invariance and coupling (2.1, 2.2: the covariance
does not depend on the state), and the same expected, unproved, route to geometric
ergodicity through a bounded drift (2.4). Because it is exactly MALA in the bulk, it
keeps MALA's step scaling on smooth targets (i223: identical to `M` on the rotated
Gaussian and logistic cells). It is not uniformly better: on `normal_means:10` its
inefficiency was $5.25\times10^5$ against 254 for `T0.5`, and on `banana:20` it censored
2 of 100 pilot pairs where `T0.5` censored none (measured). Neither fixes the funnel.

### 2.8 What the documentation must say

TamedMALA is exact for any $\alpha$ and couples with exact marginals; it is meant for
targets whose gradient grows faster than linearly or for starts far in the tails, where
plain MALA's pilot pairs fail to meet; it costs more on smooth targets (measured factors
above); there is no proof that it is geometrically ergodic, only the analogy with
truncated-drift MALA; and it does not help with scale changes such as funnels, for which
a reparameterization (section 6) is the remedy.

## 3. The independence sampler with a mixture of Student-t proposals

### 3.1 What it does

`MixtureStudentT.from_modes` places a multivariate $t_\nu$ ($\nu = 5$ in the planner) at
each mode $m_j$ with scale $1.25\,\Sigma_j$, $\Sigma_j$ the Laplace covariance, and
weights $w_j = (1-\varphi)Z_j/\sum_l Z_l + \varphi/K$ with
$\log Z_j = \log\pi(m_j) + \tfrac12\log\det\Sigma_j$, the Laplace approximation of the
mass of mode $j$ up to the common factor $(2\pi)^{d/2}$, and $\varphi = 0.1$.
`Independence` accepts $x' \sim q$ with probability $\min\{1, w(x')/w(x)\}$,
$w = \pi/q$, and its coupling shares the proposal and the uniform, a maximal kernel
coupling (O'Leary, Wang & Jacob 2021). The planner mixes it with MALA or TamedMALA,
with fixed weights and a common component choice for both chains.

### 3.2 Correctness

(C1) by Fact A. (C2): both chains propose the same $x'$ and compare the same uniform,
each marginally an exact independence MH step; equal chains stay equal. The mixture's
common choice of component, independent of the states, keeps each marginal the mixture
(Atchadé & Jacob 2024, as the docstring says). Modes and covariances are fixed before
the run (C3).

### 3.3 Convergence and meeting times

**Uniform ergodicity iff $\pi/q$ is bounded** (Mengersen & Tweedie 1996): with
$M = \operatorname{ess\,sup}\pi/q$ (both normalized), the independence sampler is
uniformly ergodic when $M < \infty$, with
$\lVert P^n(x,\cdot) - \pi\rVert_{TV} \le (1 - 1/M)^n$, and not geometrically ergodic when
$M = \infty$. Proved in the source.

**Meeting times of the coupled mixture (derived here).** From any pair $(x, y)$, a step
of the coupled independence component makes both chains accept a common $x'$ with
probability $\mathbb E_q[\min\{1, w(x')/w(x), w(x')/w(y)\}] \ge \mathbb E_q[w(x')]/M =
1/M$. In a mixture that picks this component with probability $\omega$,
$P(\tau > t) \le (1 - \omega/M)^{t-1}$ from any start, whatever the other component does.
So when $M < \infty$, $\tau$ has geometric tails and the condition on $\tau$ in JOA20
Prop. 3.1 holds for any $\pi_0$. This is the strongest guarantee in the planner, and it
holds in every branch that keeps an independence component: unimodal for $d \le 8$
($\omega$ = 0.10 or 0.05), multimodal (0.45), tamed for $d \le 16$ (0.15), and both
warped branches (0.15, in $u$-coordinates).

**When $M$ is finite.** $q$ is positive everywhere and its tails decay like
$|x|^{-(\nu+d)}$ in the metric of each scale matrix. So $M < \infty$ needs (i) $\pi$
bounded (no point where the density is infinite, unlike Gamma with shape below 1) and
(ii) tails of $\pi$ no heavier than $|x|^{-(\nu+d)}$ in every direction. A target with
tails heavier than $t_5$ breaks (ii), and then the sampler is not geometrically ergodic
and its meeting times are heavy-tailed (Independence's docstring says this).

**When $M$ is finite but useless.** The bound $(1-\omega/M)^t$ is vacuous when $M$ is
astronomically large, which happens in three ways:

- *A missed mode* $m^\star$ contributes $M \ge \pi(m^\star)/q(m^\star)$, and $q(m^\star)$
  is the $t$-tail of the nearest component, possibly tiny. The chains then meet fast in
  the modes found, and the mass of $m^\star$ is restored only by rare replicates: the
  failure of theory.md ("A tuned proposal that covers one mode").
- *A wrong Laplace weight.* Near mode $j$, $q \ge w_j q_j$, so $\pi/q \le \pi/(w_jq_j)$.
  The floor gives $w_j \ge \varphi/K$, so a misestimated mass can inflate $M$ by at most
  $K/\varphi$ (60 for $K = 6$) relative to a proposal with right weights (derived here).
  This is the role of `weight_floor`.
- *Dimension and geometry.* The ratio of a target to a $t$ fitted at its mode typically
  grows exponentially with $d$, which is why the planner drops the component above
  $d = 8$ or 16. For the funnel in its original coordinates, $\pi/q$ is bounded but its
  supremum, near $x = 0$ deep in the neck, is of order $e^{9n^2/8}$ times a polynomial
  factor for $n = d - 1$ scale coordinates ($e^{91}$ before the $t$ factor at $d = 10$,
  derived here): the guarantee is formal only.

The role of `df`: smaller $\nu$ makes (ii) hold for more targets but lowers acceptance
near the modes; the choice 5 is conventional (Oh & Berger 1993 use $t$ mixtures for
multimodal importance sampling; Ardia, Hoogerheide & van Dijk 2009 adapt such mixtures),
not derived. The scale factor 1.25 hedges an underestimated Laplace covariance, which
would make $\pi/q$ large between the mode and the tail.

### 3.4 What the documentation must say

That the independence component gives geometric meeting times from any start exactly
when $\pi/q$ is bounded, with a rate $\omega/M$ per step that can be negligible; that a
missed mode or tails heavier than $t_5$ break it; and that the planner's mixtures
lose this guarantee above $d = 8$ (unimodal) or 16 (tamed).

## 4. `find_modes` and `laplace_covariance` as tuning

`find_modes` runs L-BFGS-B from up to 16 starts drawn from $\pi_0$, keeps a converged
point as a new mode if it is more than 1.5 (Euclidean, unscaled) from every known mode
and the midpoint between them is 0.5 nats below the lower one. `laplace_covariance`
inverts a central-difference Hessian of $-\log\pi$ at the point, clipping eigenvalues
into $[\mathrm{min\_var}, \mathrm{max\_var}]$ and replacing non-positive curvature by a
fallback variance.

The Laplace approximation (Tierney & Kadane 1986) has relative error $O(n^{-1})$ for
posterior expectations of smooth functions when a posterior concentrates at rate
$n^{-1/2}$ around an interior mode, as the sample size $n$ grows. It promises nothing
for a fixed target: the inverse Hessian at the mode can be far from the covariance for
skewed targets, targets with a boundary, heavy tails, a funnel (the Hessian is
degenerate or indefinite near the neck; the planner's `_check_mode_singularity` catches
some cases), or several modes. Multi-start local optimization finds only modes whose
basins contain a start; no finite number of starts guarantees all modes. The unscaled
separation 1.5 can merge modes on coordinates of small scale and split one mode on
coordinates of large scale; the midpoint test misses modes joined by a curved ridge.

Correctness: all of this is tuning (C3) and cannot bias the estimate given (C1), (C2)
and (C4). It matters through efficiency and through (C4) in practice: a missed mode or a
badly scaled preconditioner gives heavy meeting-time tails (3.3, 5). The documentation
should present them as heuristics and say what each failure costs.

## 5. `scan_step_size`

What it does: for each step on a grid (nine points around $1.4d^{-1/6}$ by default), it
runs 8 coupled pairs for 8 steps from $N(\text{mode}, 0.64\Sigma)$ in the planner, and
scores early meetings (50 points each), the log-contraction of the Mahalanobis distance
(18 per pair, clipped), closeness of the acceptance to 0.574 (25), and a penalty below
0.20; it returns the best-scoring step.

Theory that exists. For the marginal chain, 0.574 is the asymptotically optimal
acceptance of MALA for product-form targets as $d \to \infty$ (Roberts & Rosenthal 1998).
For coupled chains, Heng & Jacob (2019) show that coupled HMC with common momenta
contracts for strongly log-concave targets with Lipschitz gradients at small enough
steps, and reflection couplings contract under similar conditions (Eberle 2016 for
diffusions; Bou-Rabee, Eberle & Zimmer 2020 for HMC). These results show that
contracting regimes exist; none gives a rule to pick the step from short runs, and none
covers targets that are not log-concave.

Why the scan has no guarantee (derived here). The inefficiency
$\mathbb E[C]\,\mathrm{Var}(H)$ is driven by the tail of $\tau$, which comes from rare
starting points and rare excursions; 64 pair-steps from a start distribution narrower
than $\pi$ see neither. The score's weights are constants without a derivation, the grid
is discrete, and with 8 pairs the choice is noisy: measured in i222, the scan's step on
the supernova target across 5 seeds was 0.78, 1.00, 0.78, 1.00, 0.56, and on the
equal mixture 1.12 to 1.43 with one 0.62. The step is still fixed before the run, so
(C3) holds and the scan cannot bias the estimate given (C4).

The supernova failure of i222 (measured): arm B (Laplace covariance plus scan) had an
inefficiency of 977 against 1.21 for the shipped tuning (A), a per-replicate variance of
0.155 against $1.06\times10^{-4}$, one replicate holding 99% of the variance of the mean,
meeting-time quantiles 117 / 141 / 3324 (50/90/99%) with 2 of 200 censored at $10^5$, and
$k = 111$ from a pilot whose 99% quantile was 112. Arm C, the same Laplace covariance with
the shipped dual-averaging step (0.895 against the scan's 0.778), had an inefficiency of
3.74, $k = 3421$, and 5 pairs censored. Explanation (derived here; the target-specific
cause is not verified): the Laplace-preconditioned MALA has a heavy meeting-time tail on
this target, which the scan, measuring contraction near the mode, cannot see; with a
small $k$ the late meetings carry large bias corrections, and one such replicate
dominated. Since B and C share the covariance and both did worse than A, the Laplace
covariance, not only the step, is implicated. A plausible source is the intrinsic-scatter
coordinate, whose likelihood flattens as the scatter falls below the measurement errors,
so that the posterior's left tail there follows the prior rather than the curvature at
the mode; this is a hypothesis. The censored pairs bias every arm's estimate, as the run
warned.

The documentation should say that the scan is a heuristic with no guarantee, that its
choice varies with the seed, and that the meeting-time pilot, not the scan, is the check
of a step.

## 6. Warps and `Pullback` (`warps.py`)

### 6.1 Change of variables

For a diffeomorphism $T$ and $\tilde\pi(u) = \pi(T(u))|\det J_T(u)|$, if $U \sim \tilde\pi$
then $T(U) \sim \pi$. `Pullback(P̃, T)` maps $x \mapsto u = T^{-1}(x)$, moves $u$ by a
kernel $\tilde P$ that leaves $\tilde\pi$ invariant and maps back, so the $x$-chain is
the image of a $\tilde P$-chain under the bijection $T$ and leaves $T_\#\tilde\pi = \pi$
invariant (C1). The image of a coupling is a coupling of the images, and chains equal in
$u$ are equal in $x$ (C2). This is theory.md's argument; `_PullbackTarget` computes
$\log\tilde\pi = \log\pi(T(u)) + \log|\det J|$ and
$\nabla_u\log\tilde\pi = J^\top\nabla_x\log\pi + \nabla_u\log|\det J|$, which I checked
against the formulas of 1.9 for both warps (the code's `grad_x_to_grad_u` matches).

Two floating-point details, both at rounding level. The chain stores $x$ and recomputes
$u = T^{-1}(x)$ each step, so the effective $u$-kernel is perturbed by the round trip.
And when one chain moves onto the $u$ of a chain that stayed, it copies that chain's $x$,
so its next state depends on the other chain's at the level of one rounding; this keeps
meetings exact and changes each marginal by rounding only. Where
$e^{\gamma(u_c - s_c)}$ overflows, the density is treated as 0, which truncates
$\tilde\pi$ beyond $|u_c - s_c| \approx 709/\gamma$, a negligible mass.

### 6.2 The exponential-scale warp: the funnel and non-centered parameterizations

Neal's funnel (Neal 2003) has $v \sim N(0, 9)$ and $x_i\mid v \sim N(0, e^v)$. With
driver $v$, $\gamma_i = 1/2$ and $s = 0$, $u_i = x_ie^{-v/2} \sim N(0, 1)$ independently of
$v$, so $\tilde\pi$ is exactly Gaussian: this is the non-centered parameterization of
hierarchical models (Papaspiliopoulos, Roberts & Sköld 2007). $\log|\det J| =
(\sum_j\gamma_j)(u_c - s_c)$. On a Gaussian, MALA is geometrically ergodic at a small
enough step (Roberts & Tweedie 1996a, $\beta = 2$); for TamedMALA this is expected but
not proved (2.4). In any case the planner's independence component in $u$ has
$M < \infty$ with a moderate constant on a Gaussian $\tilde\pi$, so (C4)'s condition on
$\tau$ holds by 3.3. If the detector estimates $\hat\gamma \ne 1/2$, $\tilde\pi$ is
a milder funnel with exponent $1/2 - \hat\gamma$: still correct, only less efficient.
The detector assumes Gaussian conditionals ($\log H_{jj}$ linear in $x_c$) and reads them
at three slices; it is a heuristic.

### 6.3 The polynomial shear

$x_j = u_j + s_j + \sum_{i\in\mathrm{pa}(j)}(a_{ji}u_i^2 + b_{ji}u_i)$ over an acyclic graph
is a volume-preserving diffeomorphism of $\mathbb R^d$ with a unit triangular Jacobian
and an explicit inverse in topological order. It straightens quadratic ridges such as
the banana. Coefficients fitted on warmup draws are fixed before the run.

### 6.4 Why a warp chosen from pilot information keeps unbiasedness

The warp is part of $\theta$ in (C3): `detect_exponential_warp` reads only the starting
points drawn from the tuning stream, and `detect_polynomial_shear` and
`_refine_shear_warp` only the mode and warmup draws, all from tuning streams (7.1). Any
warp gives a valid kernel; a poor one only slows meeting. This is theory.md's argument
and `docs/concepts/shape.md` ("What may depend on what") already states it.

## 7. The planner as a whole (`planning.py`)

### 7.1 Every choice comes from tuning streams

I traced every random number in `plan_sampler` (derived here by reading the code):

| Choice | Stream |
|---|---|
| starting probes, warp detection | `replicate_generator(root, TUNING, 0)` |
| modes (`find_modes`) | a generator from `(root, TUNING, 1)`, reseeded inside from 4 integers |
| warmup starts | `(root, TUNING, 10)` (tamed, warped) or `(root, TUNING, 70)` (unwarped) |
| warmup chains, one per lane | `(root, TUNING, 20 + lane)`, lanes 0 to 31; or `(root, TUNING, 80 + lane)`, lanes 0 to 7 |
| step scan | a generator from `(root, TUNING, 60)` |
| random-walk tuning (no gradient) | `namespace_seed(root, TUNING)` |
| $k$, $m$ pilot | `namespace_seed(root, PILOT)` |
| replicates of `SamplingPlan.run(rng=s)` | `replicate_generator(root(s), MAIN, i)` |

The index ranges do not overlap (20 to 51, 60, 70, 80 to 87). The replicate streams sit
in the `MAIN` namespace and those of the plan in `TUNING` and `PILOT`, so they are
distinct spawn keys of `SeedSequence` even when the same seed is passed to
`plan_sampler` and to `run`; a `Generator` passed to both gives two different roots
because each call draws four integers from it. So the plan is independent of the
replicates, and (C3) holds for the strategy, warp, modes, kernel, step, covariance,
initial distribution, Stein field, $k$ and $m$. The docstring of `run` ("must be
independent of the seed passed to plan_sampler") is stricter than necessary; the
documentation can say that any seed is safe because the namespaces differ.

### 7.2 What does depend on the replicates

Only `SamplingPlan.estimate`, through the cross-fitted weights (section 1.6), which is
unbiased by construction and whose interval is the issue of 1.6. Nothing else reads the
replicates. Two choices would break (C3) if added later: refitting the proposal, the
warp or the Stein field from `result`, and choosing $R$ or stopping from the results
(theory.md, "Fixed $R$").

`run(max_iter=...)` excludes censored pairs, which biases the estimate (the package warns).

### 7.3 Initial distributions and their moments

`StudentT(mean, cov, df=8)`: for $\nu > 2$ the covariance is $\frac{\nu}{\nu-2}\Sigma =
\frac43\Sigma$; $\mathbb E|X|^p < \infty$ iff $p < 8$; the mixture version has the same
moments. `Empirical(warm draws)` has bounded support and all moments.

Neither satisfies Douc et al.'s $d\pi_0/d\pi \le M$ (atoms; a polynomial tail against a
lighter-tailed $\pi$), so the applicable conditions are JOA20's or Middleton et al.'s,
with $\sup_t\mathbb E|h(X_t)|^{2+\eta} < \infty$. By Fact B this needs
$\mathbb E_{\pi_0}|h|^{2+\eta} < \infty$: under $t_8$, $|h| \lesssim |x|^a$ with
$a(2+\eta) < 8$. Means and second moments pass; the cubic Stein column on a
Gaussian-tailed target ($|x|^4$) does not (1.5). Convergence from every atom of the
empirical start holds because the kernels are MH with everywhere positive proposal
densities (Fact A).

A heavy-tailed $\pi_0$ also interacts with MALA's lack of geometric ergodicity (2.3): in
the unimodal branch above $d = 8$, the kernel is MALA alone, started from $t_8$; on a
target whose gradient grows faster than linearly, the meeting times can be too heavy for
(C4). Below $d = 8$ the independence component prevents this when $\pi/q$ is bounded
(3.3).

### 7.4 $k$, $m$ and the lag

`_calibrate_window` sets $k$ from the 85% quantile and $m$ from the 95% quantile plus a
margin, over 16 lag-1 pilot pairs capped at 500 iterations, with $L = 1$. Any fixed
$k \le m$ and $L$ keep unbiasedness, so this is efficiency only. Two points matter for
reliability. With 16 pairs, the 95% quantile is the 15th or 16th order statistic, a
noisy estimate of a tail. And when fewer than 4 pairs meet, the planner silently uses a
fallback window ($k = 6$, $m = 36$, or 2 and 32 when warped) and records a note, whereas
`sample()` raises when more than 1% of pilot pairs are censored at $10^5$ (spec D-23).
A pilot that does not meet is the observable sign that (C4) may fail, and the planner
discards it.

### 7.5 What the documentation must say

That every choice of the plan is made before the replicates from streams that cannot
coincide with theirs, so a plan is a fixed kernel and the guarantees apply to it when it
meets their conditions; which of its kernels carry the independence component and its
geometric meeting guarantee; that its control-variate estimate is unbiased only when the
Stein identity holds (no boundary flux, finite moments) and that its interval has the
limits of 1.6; and that a plan whose pilot pairs did not meet is not evidence of anything.

## Findings that need action

1. **The control-variate estimate is biased on targets with a constrained support.**
   Cause: the Stein identity needs no flux through $\partial\Omega$ (1.2); with
   `log_prob = -inf` outside a region where $\pi$ is positive at the edge,
   $\mathbb E[Z_r] = \oint\pi\phi\cdot n \ne 0$. The planner's `SamplingPlan.estimate`
   returns 2.017 with standard error 0 for $\mathbb E[x] = 1$ on Exp(1) restricted to
   $x > 0$ (`planner_exp.out`). Fix: detect a constrained support (any `-inf` among
   tuning draws, warmup proposals or atoms, or Stein columns whose mean on independent
   tuning draws differs from 0) and switch the control variates off or to fields that
   vanish at the boundary; longer term, a log or logit warp with the pushforward field;
   state the condition in `stein_basis` and `make_stein_field`. **Priority: high**
   (silent, confidently wrong result with a zero error bar).
2. **The cross-fitted interval undercovers at practical $R$.** Cause (1.6): with
   $q = 25$ to 32 features and 24 to 96 training rows the weights' error dominates the
   residual, which then inherits the features' tails; on targets whose features have an
   infinite fourth moment (singular scores, unbounded fields on polynomial tails) the
   sample variance is usually far too small (median 23% to 53% of the truth, measured
   with exact i.i.d. draws), and the cross-fold term $C$ adds an 8% to 25% shortfall
   that $s^2$ cannot see. Coverage 0.74 and 0.85 at $R$ = 32 and 128 on Gamma(4) without
   MCMC; 0.855 and 0.865 in i224. Fix (superseded: see the correction in 1.6 and
   DECISIONS #300): fit the weights before the run on tuning or pilot
   states (exactly i.i.d. adjusted replicates; coverage 0.93 and 0.95 here), or on a
   held-out half (0.92 and 0.95), and limit the number of features against the rows they
   are fitted on; if cross-fitting stays, the docstring must say that the interval can
   undercover at moderate $R$, and the "replicate holds X% of the variance" warning
   should be applied to $H^{\mathrm{cv}}$. **Priority: high.**
3. **Unbounded Stein fields with infinite-variance features.** Cause (1.5): quadratic
   and cubic fields have infinite variance on $t_3$ and $t_2$ (the cubic one is not even
   integrable on $t_2$), and under the unimodal plan's `StudentT(df=8)` start the cubic
   column has infinite variance on Gaussian-tailed targets ($\mathbb E_{\pi_0}|x|^8 =
   \infty$, Fact B); the code comment claims finite variance. Fix: drop unbounded
   templates when $\pi_0$ or the observed tails are polynomial, or raise the start's
   `df` above $2(a + b)$ for the highest field degree $a$ and score growth $b$; correct
   the comment. **Priority: medium** (affects $d \le 3$ in the unimodal branch, and any
   user field).
4. **"Without bias" on the funnel is not established.** Cause (2.6): the kernel and
   coupling are exact, but (C4) is unverified for a kernel that is not geometrically
   ergodic on the funnel, and 20,000 pooled replicates gave $z = +12.3$. Fix: in #223's
   record and in any documentation, say that the estimate is confidently wrong at
   practical $R$ and that unbiasedness is not established; recommend the exponential
   warp. **Priority: medium** (a claim, not code).
5. **The planner discards a failed meeting-time pilot.** Cause (7.4): with fewer than 4
   of 16 pairs met within 500 iterations it uses a fixed fallback window and only adds a
   note, while `sample()` raises in the same situation. Fix: warn (or raise as
   `sample()` does), since an unmet pilot is the sign that (C4) may fail. **Priority:
   medium.**
6. **TamedMALA's documentation should not suggest it fixes funnels or that it is
   geometrically ergodic.** Cause (2.4, 2.6): no proof for this taming; not
   geometrically ergodic where the rejection probability tends to 1. Fix: state the
   guarantees of 2.8 and the measured cost on smooth targets. **Priority: medium.**
7. **`scan_step_size` has no guarantee and is seed-unstable.** Cause (5): short runs from
   near the mode do not see the tail of $\tau$. Fix: document it as a heuristic; consider
   dual averaging (which did better on the supernova with the same covariance) or a
   pilot of meeting times over candidate steps. **Priority: low** for correctness
   (efficiency only, given (C3)), higher for the planner's reliability.
8. **The docstring of `SamplingPlan.run` overstates the seed requirement.** Cause (7.1):
   namespaces make the plan's streams and the replicates' distinct for any seed. Fix:
   reword. **Priority: low.**

## Not settled here

- Whether this coordinate-wise TamedMALA, or H5, is geometrically ergodic under the
  Jarner-Hansen conditions; the argument of 2.4 is an analogy with truncated-drift MALA,
  and the exact statements of Roberts & Tweedie (1996a) on MALTA and of Atchadé (2006)
  should be checked.
- The step-scaling exponent of TamedMALA in 2.5 is a heuristic, not derived rigorously
  or fitted.
- The target-specific cause of the supernova failure (5) is a hypothesis.
- The infinite variance of the cubic column under the $t_8$ start (finding 3) is derived,
  not measured on a planner run.

## References

- Anastasiou, A., Barp, A., Briol, F.-X., Ebner, B., Gaunt, R. E., Ghaderinezhad, F.,
  Gorham, J., Gretton, A., Ley, C., Liu, Q., Mackey, L., Oates, C. J., Reinert, G. &
  Swan, Y. (2023). Stein's method meets computational statistics: a review of some
  recent developments. *Statistical Science* 38(1).
- Ardia, D., Hoogerheide, L. F. & van Dijk, H. K. (2009). Adaptive mixture of Student-t
  distributions as a flexible candidate distribution for efficient simulation: the R
  package AdMit. *Journal of Statistical Software* 29(3).
- Assaraf, R. & Caffarel, M. (1999). Zero-variance principle for Monte Carlo
  algorithms. *Physical Review Letters* 83(23).
- Atchadé, Y. F. (2006). An adaptive version for the Metropolis adjusted Langevin
  algorithm with a truncated drift. *Methodology and Computing in Applied Probability*
  8(2).
- Atchadé, Y. F. & Jacob, P. E. (2024). Unbiased Markov chain Monte Carlo: what, why,
  and how. (As cited in `docs/citing.md`.)
- Bou-Rabee, N., Eberle, A. & Zimmer, R. (2020). Coupling and convergence for
  Hamiltonian Monte Carlo. *Annals of Applied Probability* 30(3).
- Brosse, N., Durmus, A., Moulines, É. & Sabanis, S. (2019). The tamed unadjusted
  Langevin algorithm. *Stochastic Processes and their Applications* 129(10).
- Chernozhukov, V., Chetverikov, D., Demirer, M., Duflo, E., Hansen, C., Newey, W. &
  Robins, J. (2018). Double/debiased machine learning for treatment and structural
  parameters. *The Econometrics Journal* 21(1).
- Copas, J. B. (1983). Regression, prediction and shrinkage. *Journal of the Royal
  Statistical Society, Series B* 45(3). (To verify that its shrinkage factor is the one
  compared in 1.8.)
- Douc, R., Jacob, P. E., Lee, A. & Vats, D. (2022). Solving the Poisson equation using
  coupled Markov chains. (As cited in `docs/citing.md`.)
- Eberle, A. (2016). Reflection couplings and contraction rates for diffusions.
  *Probability Theory and Related Fields* 166.
- Heng, J. & Jacob, P. E. (2019). Unbiased Hamiltonian Monte Carlo with couplings.
  *Biometrika* 106(2).
- Hutzenthaler, M., Jentzen, A. & Kloeden, P. E. (2011). Strong and weak divergence in
  finite time of Euler's method for stochastic differential equations with non-globally
  Lipschitz continuous coefficients. *Proceedings of the Royal Society A* 467.
- Hutzenthaler, M., Jentzen, A. & Kloeden, P. E. (2012). Strong convergence of an
  explicit numerical method for SDEs with nonglobally Lipschitz continuous coefficients.
  *Annals of Applied Probability* 22(4).
- Jacob, P. E., O'Leary, J. & Atchadé, Y. F. (2020). Unbiased Markov chain Monte Carlo
  methods with couplings. *Journal of the Royal Statistical Society, Series B* 82(3).
- Jarner, S. F. & Hansen, E. (2000). Geometric ergodicity of Metropolis algorithms.
  *Stochastic Processes and their Applications* 85(2).
- Lindvall, T. & Rogers, L. C. G. (1986). Coupling of multidimensional diffusions by
  reflection. *Annals of Probability* 14(3).
- Mengersen, K. L. & Tweedie, R. L. (1996). Rates of convergence of the Hastings and
  Metropolis algorithms. *Annals of Statistics* 24(1).
- Middleton, L., Deligiannidis, G., Doucet, A. & Jacob, P. E. (2020). Unbiased Markov
  chain Monte Carlo for intractable target distributions. *Electronic Journal of
  Statistics* 14(2).
- Mira, A., Solgi, R. & Imparato, D. (2013). Zero variance Markov chain Monte Carlo for
  Bayesian estimators. *Statistics and Computing* 23(5).
- Neal, R. M. (2003). Slice sampling. *Annals of Statistics* 31(3).
- Oates, C. J., Girolami, M. & Chopin, N. (2017). Control functionals for Monte Carlo
  integration. *Journal of the Royal Statistical Society, Series B* 79(3).
- Oh, M.-S. & Berger, J. O. (1993). Integration of multimodal functions by Monte Carlo
  importance sampling. *Journal of the American Statistical Association* 88(422).
- O'Leary, J., Wang, G. & Jacob, P. E. (2021). Maximal couplings of the
  Metropolis-Hastings algorithm. *Proceedings of AISTATS 2021*.
- Papaspiliopoulos, O., Roberts, G. O. & Sköld, M. (2007). A general framework for the
  parametrization of hierarchical models. *Statistical Science* 22(1).
- Roberts, G. O. & Rosenthal, J. S. (1998). Optimal scaling of discrete approximations
  to Langevin diffusions. *Journal of the Royal Statistical Society, Series B* 60(1).
- Roberts, G. O. & Tweedie, R. L. (1996a). Exponential convergence of Langevin
  distributions and their discrete approximations. *Bernoulli* 2(4).
- Roberts, G. O. & Tweedie, R. L. (1996b). Geometric convergence and central limit
  theorems for multidimensional Hastings and Metropolis algorithms. *Biometrika* 83(1).
- South, L. F., Oates, C. J., Mira, A. & Drovandi, C. (2023). Regularized zero-variance
  control variates. *Bayesian Analysis* 18(3).
- Tierney, L. (1994). Markov chains for exploring posterior distributions. *Annals of
  Statistics* 22(4).
- Tierney, L. & Kadane, J. B. (1986). Accurate approximations for posterior moments and
  marginal densities. *Journal of the American Statistical Association* 81(393).

## Checks run for these notes

Run from the worktree root with
`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=src:. python <script>`, at commit
4d72848, the head of #220 (numpy 2.5.5, scipy 1.18.1). The scripts and their outputs are in
`notes/experiments/i225_theory/`:

- `stein_boundary.py`: quadrature of the boundary term on Exp(1), the bias of a pilot
  OLS fit, and the three fixes.
- `planner_exp.py`: `plan_sampler` and `SamplingPlan.estimate` on Exp(1) restricted to
  $x > 0$.
- `cv_crossfit.py`: the variance identity of 1.6 on a Gaussian linear model, and the
  cross-fit, pilot and split fits on Gamma(4) with exact i.i.d. draws as replicates.
- `cv_crossfit2.py`: the split of the cross-fit's undercoverage into the variance
  shortfall and the randomness of $s^2$.
- `pushforward_check.py`: the pushforward Stein field against finite differences and the
  pointwise identity.
