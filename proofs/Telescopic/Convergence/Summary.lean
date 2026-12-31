import Telescopic.Convergence.Density
import Telescopic.Convergence.Walk

/-!
# What a run of the package may rely on

This file states, for each kernel of the package, what holds for one replicate without any
assumption on the convergence of the chain. The conclusions are collected in `RunConverges`. The law
of the chain converges to the normalized target, the pair meets with probability 1, and the estimate
of `h` is unbiased with a finite `q`-th moment under two conditions. The function has moments of an
order `p > q` that are bounded along the chain, and `∑ ℙ(τ > t) ^ (1 / q - 1 / p)` is finite. The
sum depends on the target and on the start, and none of the results bounds it. For a bounded `h`
only the sum is left, with the exponent `1 / q`, and at `q = 1` it is the mean of the meeting time.

| Kernel | Density of the target | Start |
|---|---|---|
| random walk, both couplings | finite everywhere, finite and positive integral | any |
| MALA, tamed MALA | the same, with any measurable drift | any |
| HMC with a random-walk step | the same, with any measurable drift | any with a density |
| the same | the same, and the random walk is accepted with probability at least `a > 0` | any |
| independence, shared draws | mean of the weights finite and positive | no infinite weight |
| Gibbs, coupling `"maximal"` | see `Gibbs.lean` and `GibbsDensity.lean` | any |
| mixture of MALA, tamed MALA or the random walk with independence kernels | as for MALA | any |
| the kernels above through a warp | see `Automatic.lean` | in the image of the warp |
| any other kernel | invariant, and `MeetsLocally` | any with a density under the target |

`runConverges_hmc_of_curvature` and `runConverges_hmc_of_balls` give two conditions on the density
under which the random walk is accepted often enough. `runConverges_hmc_of_end` covers HMC from
other starts, such as a point, when the first trajectory ends in a law with a density.

The state of the chain is the position. A cap `max_iter` on the number of steps is outside these
results, and `cappedEstimate` treats it.

Code: `src/telescopic/engine.py`, `src/telescopic/kernels/`; `docs/theory.md` (Guarantees).
-/

namespace Telescopic

open MeasureTheory ProbabilityTheory Filter Set
open scoped ENNReal NNReal Topology RealInnerProductSpace

variable {Ω : Type*} [MeasurableSpace Ω] {L : ℕ} {μ : Measure Ω}

/-- **What holds for a replicate `W` of a run with the kernel `P`, the start `π₀`, the target `π`
and the lag `L`.** The law of the chain converges, the pair meets, and estimates are unbiased under
a condition on the moments of `h` along the chain and one on the tail of the meeting time of this
pair. The estimate is the one that the engine records with `max_iter=None`. A cap on the number of
steps is not part of this statement. `cappedEstimate` treats it. -/
structure RunConverges {E : Type*} [MeasurableSpace E] (P : Kernel E E) (π₀ π : Measure E) (L : ℕ)
    (μ : Measure Ω) (W : ℕ → Ω → E × E) : Prop where
  /-- The total variation distance from the law of the chain at time `t` to the target converges
  to 0. -/
  tendsto_variation : Tendsto (fun t => variation (chainLaw π₀ P t) π) atTop (𝓝 0)
  /-- The two chains of the pair meet with probability 1. -/
  meets : ∀ᵐ ω ∂μ, meetingTime L W ω ≠ ⊤
  /-- Let `S` be a nonempty set of averaged times and `1 ≤ q < p`. Let `h` have a finite `p`-th
  moment under the target and `p`-norms under the law of the chain that are at most a finite `M` at
  every time, and let the sum over `t` of `ℙ(τ > t) ^ (1 / q - 1 / p)` be finite. Then the estimate
  has a finite `q`-th moment and its mean is the expectation of `h` under the target. -/
  estimate : ∀ S : Finset ℕ, S.Nonempty → ∀ h : E → ℝ, ∀ p q : ℝ≥0∞, 1 ≤ q → q < p →
    MemLp h p π → ∀ M : ℝ≥0∞, M ≠ ∞ → (∀ t, eLpNorm h p (chainLaw π₀ P t) ≤ M) →
      ∑' t : ℕ, μ {ω | (t : ℕ∞) < meetingTime L W ω} ^ (1 / q.toReal - 1 / p.toReal) ≠ ∞ →
        MemLp (replicateEstimate S L W h) q μ ∧
          ∫ ω, replicateEstimate S L W h ω ∂μ = ∫ x, h x ∂π

/-- **Bounded functions.** For a run with `RunConverges`, every nonempty set `S` of averaged times,
every bounded measurable `h` and every finite `q ≥ 1` for which the sum over `t` of
`ℙ(τ > t) ^ (1 / q)` is finite, the estimate has a finite `q`-th moment and its mean is the
expectation of `h` under the target. -/
theorem RunConverges.estimate_bounded {E : Type*} [MeasurableSpace E] {P : Kernel E E}
    [IsMarkovKernel P] {π₀ π : Measure E} [IsProbabilityMeasure π₀] [IsProbabilityMeasure π]
    {W : ℕ → Ω → E × E} (hrun : RunConverges P π₀ π L μ W) {S : Finset ℕ} (hS : S.Nonempty)
    {h : E → ℝ} (hh : Measurable h) {C : ℝ} (hC : ∀ x, |h x| ≤ C) {q : ℝ≥0∞} (hq : 1 ≤ q)
    (hq' : q ≠ ∞) (htail : ∑' t : ℕ, μ {ω | (t : ℕ∞) < meetingTime L W ω} ^ (1 / q.toReal) ≠ ∞) :
    MemLp (replicateEstimate S L W h) q μ ∧ ∫ ω, replicateEstimate S L W h ω ∂μ = ∫ x, h x ∂π :=
  hrun.estimate S hS h ∞ q hq hq'.lt_top (.of_bound hh.aestronglyMeasurable C (ae_of_all _ hC))
    (ENNReal.ofReal C) ENNReal.ofReal_ne_top (fun t => by
      simpa using eLpNorm_le_of_ae_bound (p := ∞) (μ := chainLaw π₀ P t) hh.aestronglyMeasurable
        (ae_of_all _ hC)) (by simpa using htail)

/-- **Unbounded functions, such as the coordinates and their squares.** For a run with
`RunConverges`, let `P` leave the target `π` invariant and let the start satisfy the bound of
Hölder's inequality with exponent `s ≥ 1` and a finite constant `M` (`HolderBound`). At `s = 1` the
start is at most `M` times the target. For `s > 1` it is enough that the density of the start with
respect to the target has a finite moment of order `s / (s - 1)` (`holderBound_withDensity`). Let
`1 ≤ q < p`, let `h` have a finite moment of order `p s` under the target, and let the sum over `t`
of `ℙ(τ > t) ^ (1 / q - 1 / p)` be finite. Then the estimate has a finite `q`-th moment and its mean
is the expectation of `h` under the target. -/
theorem RunConverges.estimate_of_start {E : Type*} [MeasurableSpace E] {P : Kernel E E}
    [IsMarkovKernel P] {π₀ π : Measure E} [IsProbabilityMeasure π₀] [IsProbabilityMeasure π]
    {W : ℕ → Ω → E × E} (hrun : RunConverges P π₀ π L μ W) (hP : P.Invariant π) {s : ℝ}
    (hs : 1 ≤ s) {M : ℝ≥0∞} (hM : M ≠ ∞) (hb : HolderBound s M π₀ π) {S : Finset ℕ}
    (hS : S.Nonempty) {h : E → ℝ} {p q : ℝ≥0∞} (hq : 1 ≤ q) (hqp : q < p)
    (hh : MemLp h (p * ENNReal.ofReal s) π)
    (htail : ∑' t : ℕ, μ {ω | (t : ℕ∞) < meetingTime L W ω} ^ (1 / q.toReal - 1 / p.toReal) ≠ ∞) :
    MemLp (replicateEstimate S L W h) q μ ∧ ∫ ω, replicateEstimate S L W h ω ∂μ = ∫ x, h x ∂π :=
  hrun.estimate S hS h p q hq hqp
    (hh.mono_exponent (le_mul_of_one_le_right' (by simpa using hs))) _
    (ENNReal.mul_ne_top (ENNReal.rpow_ne_top_of_nonneg (by positivity) hM) hh.eLpNorm_ne_top)
    (hb.eLpNorm_chainLaw_le hs hP.def (zero_lt_one.trans_le (hq.trans hqp.le)).ne'
      hh.aestronglyMeasurable) htail

/-- **From convergence to the run.** The coupling moves each chain by `P`, chains can meet from most
states of `π`, the law of the chain converges to `π` in total variation, and the lag is at
least 1. -/
theorem runConverges_of_variation {E : Type*} [MeasurableSpace E] [MeasurableEq E] {P : Kernel E E}
    {Q : Kernel (E × E) (E × E)} [IsMarkovKernel P] [IsMarkovKernel Q] {π₀ π : Measure E}
    [IsProbabilityMeasure π₀] [IsProbabilityMeasure π] {W : ℕ → Ω → E × E} (hQ : IsCoupling P Q)
    (hW : IsReplicate P Q π₀ L μ W) (hL : 1 ≤ L) (hloc : MeetsLocally Q π)
    (hlim : Tendsto (fun t => variation (chainLaw π₀ P t) π) atTop (𝓝 0)) :
    RunConverges P π₀ π L μ W where
  tendsto_variation := hlim
  meets := hW.ae_meetingTime_ne_top_of_variation hQ hloc hlim
  estimate _ hS _ _ _ hq hqp hh _ hM hmom htail :=
    hW.memLp_and_integral_of_variation hQ hlim hL hS hq hqp hh hM hmom htail

/-- **Any kernel that leaves the target invariant and can meet from most states.** The start has a
density with respect to the probability `π`, bounded or not, and the lag is at least 1. A mixture
has the property `MeetsLocally` when one of its components does (`MeetsLocally.family`). -/
theorem runConverges_of_meetsLocally {E : Type*} [MeasurableSpace E] [MeasurableEq E]
    {P : Kernel E E} {Q : Kernel (E × E) (E × E)} [IsMarkovKernel P] {π₀ π : Measure E}
    [IsProbabilityMeasure π₀] [IsProbabilityMeasure π] {W : ℕ → Ω → E × E} (hP : P.Invariant π)
    (hQ : Couples P Q) (hloc : MeetsLocally Q π) (hπ₀ : π₀ ≪ π) (hW : IsReplicate P Q π₀ L μ W)
    (hL : 1 ≤ L) : RunConverges P π₀ π L μ W :=
  have := hQ.isMarkovKernel
  runConverges_of_variation hQ.isCoupling hW hL hloc
    (tendsto_variation_chainLaw_of_ac hQ.isCoupling hP.def hloc hπ₀)

section Euclidean

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]
  [MeasurableSpace E] [BorelSpace E] (B : E ≃L[ℝ] E) {h g : E → E} {f : E → ℝ≥0∞}
  {π₀ : Measure E} [IsProbabilityMeasure π₀] {W : ℕ → Ω → E × E}

/-- **MALA and tamed MALA, from every start.** The density `f` of the target is measurable, finite
at every point, and has a finite and positive integral. It need not be normalized, bounded or
positive. The drift `h` is any measurable function, `B` is invertible, the coupled step uses the
reflection coupling, and the lag is at least 1. The start can be a point, and can lie outside the
support. -/
theorem runConverges_langevin (hf : Measurable f) (hf' : ∀ x, f x ≠ ∞) (h0 : ∫⁻ x, f x ≠ 0)
    (h1 : ∫⁻ x, f x ≠ ∞) (hh : Measurable h)
    (hW : IsReplicate (langevin B h f) (coupledLangevin h B f) π₀ L μ W) (hL : 1 ≤ L) :
    RunConverges (langevin B h f) π₀ (normalized volume f) L μ W :=
  have := isProbabilityMeasure_normalized h0 h1
  have hQ := couples_langevin h B hf hh
  have : IsMarkovKernel (langevin (B : E →L[ℝ] E) h f) :=
    isMarkovKernel_metropolis _ (by fun_prop) (by fun_prop)
  have := hQ.isMarkovKernel
  runConverges_of_variation hQ.isCoupling hW hL
    ((meetsLocally_langevin B hf h0 h1 hh).normalized h0)
    (tendsto_variation_langevin B hf hf' h0 h1 hh)

/-- **The random walk, from every start and with both couplings.** The density `f` of the target is
measurable, finite at every point, and has a finite and positive integral. The factor `B` is
invertible and the lag is at least 1. The coupled step `Q` uses the reflection coupling or the
rejection coupling of the two proposals. The start can be a point, and can lie outside the
support. -/
theorem runConverges_randomWalk (hf : Measurable f) (hf' : ∀ x, f x ≠ ∞) (h0 : ∫⁻ x, f x ≠ 0)
    (h1 : ∫⁻ x, f x ≠ ∞) {Q : Kernel (E × E) (E × E)} (hQ : Q = coupledLangevin 0 B f ∨
      Q = rejectionLangevin B (h := 0) measurable_const le_rfl f)
    (hW : IsReplicate (randomWalk B f) Q π₀ L μ W) (hL : 1 ≤ L) :
    RunConverges (randomWalk B f) π₀ (normalized volume f) L μ W := by
  rw [randomWalk_eq_langevin] at hW ⊢
  rcases hQ with rfl | rfl
  · exact runConverges_langevin B hf hf' h0 h1 measurable_const hW hL
  · have := isProbabilityMeasure_normalized h0 h1
    have hQ := couples_rejectionLangevin B (h := 0) hf measurable_const le_rfl
    have : IsMarkovKernel (langevin (B : E →L[ℝ] E) 0 f) :=
      isMarkovKernel_metropolis _ (by fun_prop) (by fun_prop)
    have := hQ.isMarkovKernel
    exact runConverges_of_variation hQ.isCoupling hW hL
      ((meetsLocally_rejectionLangevin B hf h0 h1 measurable_const one_ne_zero le_rfl).normalized
        h0) (tendsto_variation_langevin B hf hf' h0 h1 measurable_const)

variable (C : E →L[ℝ] E) (n : ℕ) (ν : Measure ℝ) [IsProbabilityMeasure ν] (γ : Measure Bool)
  [IsProbabilityMeasure γ]

theorem runConverges_hmc_of_variation (hf : Measurable f) (h0 : ∫⁻ x, f x ≠ 0)
    (h1 : ∫⁻ x, f x ≠ ∞) (hg : Measurable g) (hγ : γ {false} ≠ 0)
    (hlim : Tendsto (fun t => variation (chainLaw π₀ (hmc C g f n B ν γ) t) (normalized volume f))
      atTop (𝓝 0))
    (hW : IsReplicate (hmc C g f n B ν γ) (coupledHmc C g f n B ν γ) π₀ L μ W) (hL : 1 ≤ L) :
    RunConverges (hmc C g f n B ν γ) π₀ (normalized volume f) L μ W :=
  have := isProbabilityMeasure_normalized h0 h1
  have := isMarkovKernel_hmc C g n hf hg (B : E →L[ℝ] E) ν γ
  have hQ := couples_hmc C g n hf hg B ν γ
  have := hQ.isMarkovKernel
  runConverges_of_variation hQ.isCoupling hW hL
    ((meetsLocally_hmc B C g n hf h0 h1 ν hγ).normalized h0) hlim

/-- **HMC, when the first trajectory ends in a law with a density.** The target is as in
`runConverges_langevin`, the random-walk step is taken with positive probability, `g` is any
measurable function, and the lag is at least 1. For every set `s` of volume 0, from almost every
state of the start and for almost every step size, a trajectory ends in `s` with probability 0. The
factor `B` of the random walk is invertible. -/
theorem runConverges_hmc_of_end (hf : Measurable f) (hf' : ∀ x, f x ≠ ∞) (h0 : ∫⁻ x, f x ≠ 0)
    (h1 : ∫⁻ x, f x ≠ ∞) (hg : Measurable g) (hγ : γ {false} ≠ 0)
    (hend : ∀ s : Set E, MeasurableSet s → volume s = 0 → ∀ᵐ x ∂π₀, ∀ᵐ ε ∂ν,
      stdGaussian E {p | ((leap (ε • C) (ε • g))^[n] (x, p)).1 ∈ s} = 0)
    (hW : IsReplicate (hmc C g f n B ν γ) (coupledHmc C g f n B ν γ) π₀ L μ W) (hL : 1 ≤ L) :
    RunConverges (hmc C g f n B ν γ) π₀ (normalized volume f) L μ W :=
  runConverges_hmc_of_variation B C n ν γ hf h0 h1 hg hγ
    (tendsto_variation_hmc B C n ν γ hf hf' h0 h1 hg hγ hend) hW hL

/-- **HMC, from every start with a density** with respect to Lebesgue measure. The target is as in
`runConverges_langevin`, the random-walk step is taken with positive probability, `g` is any
measurable function, and the lag is at least 1. The factor `B` of the random walk is invertible. -/
theorem runConverges_hmc (hf : Measurable f) (hf' : ∀ x, f x ≠ ∞) (h0 : ∫⁻ x, f x ≠ 0)
    (h1 : ∫⁻ x, f x ≠ ∞) (hg : Measurable g) (hγ : γ {false} ≠ 0) (hπ₀ : π₀ ≪ volume)
    (hW : IsReplicate (hmc C g f n B ν γ) (coupledHmc C g f n B ν γ) π₀ L μ W) (hL : 1 ≤ L) :
    RunConverges (hmc C g f n B ν γ) π₀ (normalized volume f) L μ W :=
  runConverges_hmc_of_end B C n ν γ hf hf' h0 h1 hg hγ (hmc_end_of_ac C n ν hg hπ₀) hW hL

/-- **HMC, when the random walk is accepted often enough.** The target is as in
`runConverges_langevin`, the random-walk step is taken with positive probability, `g` is any
measurable function, and the lag is at least 1. The random-walk step is accepted with probability at
least `a > 0` from every point where `f` is positive and from almost every state of the start. The
number of leapfrog steps is arbitrary, and the start can be a point. The factor `B` of the random
walk is invertible. -/
theorem runConverges_hmc_of_acceptance (hf : Measurable f) (hf' : ∀ x, f x ≠ ∞)
    (h0 : ∫⁻ x, f x ≠ 0) (h1 : ∫⁻ x, f x ≠ ∞) (hg : Measurable g) (hγ : γ {false} ≠ 0)
    {a : ℝ≥0∞} (ha : a ≠ 0) (hacc : ∀ x, f x ≠ 0 → a ≤ walkAcceptance B f x)
    (hstart : ∀ᵐ x ∂π₀, a ≤ walkAcceptance B f x)
    (hW : IsReplicate (hmc C g f n B ν γ) (coupledHmc C g f n B ν γ) π₀ L μ W) (hL : 1 ≤ L) :
    RunConverges (hmc C g f n B ν γ) π₀ (normalized volume f) L μ W :=
  runConverges_hmc_of_variation B C n ν γ hf h0 h1 hg hγ
    (tendsto_variation_hmc_of_acceptance B C n ν γ hf hf' h0 h1 hg hγ ha hacc hstart) hW hL

/-- **HMC, from every start, when the curvature of the log-density is bounded.** The target has the
density `exp(ℓ)` up to a constant, with `ℓ` measurable and `exp(ℓ)` integrable. There are a function
`G` and an `M ≥ 0` such that `ℓ(y) ≥ ℓ(x) + ⟪G(x), y - x⟫ - (M / 2) ‖y - x‖²` for all `x` and `y`.
This holds when `ℓ` has a Lipschitz gradient `G` with the constant `M` (`le_of_gradient`). The
random-walk step is taken with positive probability, `g` is any measurable function, the number of
leapfrog steps is arbitrary, and the lag is at least 1. The start is arbitrary, and can be a point.
The factor `B` of the random walk is invertible. -/
theorem runConverges_hmc_of_curvature {ℓ : E → ℝ} (hℓ : Measurable ℓ)
    (h1 : ∫⁻ x, ENNReal.ofReal (Real.exp (ℓ x)) ≠ ∞) {G : E → E} {M : ℝ} (hM : 0 ≤ M)
    (h : ∀ x y, ℓ x + ⟪G x, y - x⟫ - M / 2 * ‖y - x‖ ^ 2 ≤ ℓ y) (hg : Measurable g)
    (hγ : γ {false} ≠ 0)
    (hW : IsReplicate (hmc C g (fun x => ENNReal.ofReal (Real.exp (ℓ x))) n B ν γ)
      (coupledHmc C g (fun x => ENNReal.ofReal (Real.exp (ℓ x))) n B ν γ) π₀ L μ W) (hL : 1 ≤ L) :
    RunConverges (hmc C g (fun x => ENNReal.ofReal (Real.exp (ℓ x))) n B ν γ) π₀
      (normalized volume fun x => ENNReal.ofReal (Real.exp (ℓ x))) L μ W := by
  obtain ⟨a, ha, hacc⟩ := exists_le_walkAcceptance_of_curvature (B : E →L[ℝ] E) hM h
  have h0 : ∫⁻ x, ENNReal.ofReal (Real.exp (ℓ x)) ≠ 0 := fun h0 => by
    obtain ⟨x, hx⟩ := ((lintegral_eq_zero_iff (by fun_prop)).1 h0).exists
    exact (ENNReal.ofReal_pos.2 (Real.exp_pos (ℓ x))).ne' hx
  exact runConverges_hmc_of_acceptance B C n ν γ (by fun_prop) (fun _ => ENNReal.ofReal_ne_top) h0
    h1 hg hγ ha (fun x _ => hacc x) (ae_of_all _ hacc) hW hL

/-- **HMC, when the density is large in a ball near every state.** The target is as in
`runConverges_langevin`. There are an `r > 0`, a `D` and a `κ > 0` such that every point `x` with
`f(x) ≠ 0` lies within distance `D` of the center of some ball of radius `r` on which `f` is at
least `κ f(x)`. The random-walk step is taken with positive probability, `g` is any measurable
function, the number of leapfrog steps is arbitrary, and the lag is at least 1. The start gives
probability 0 to the points where `f` is 0, and is otherwise arbitrary. The factor `B` of the random
walk is invertible. -/
theorem runConverges_hmc_of_balls (hf : Measurable f) (hf' : ∀ x, f x ≠ ∞)
    (h0 : ∫⁻ x, f x ≠ 0) (h1 : ∫⁻ x, f x ≠ ∞) (hg : Measurable g) (hγ : γ {false} ≠ 0) {r D : ℝ}
    (hr : 0 < r) {κ : ℝ≥0∞} (hκ : κ ≠ 0)
    (h : ∀ x, f x ≠ 0 → ∃ c, ‖c - x‖ ≤ D ∧ ∀ y, ‖y - c‖ ≤ r → κ * f x ≤ f y)
    (hstart : ∀ᵐ x ∂π₀, f x ≠ 0)
    (hW : IsReplicate (hmc C g f n B ν γ) (coupledHmc C g f n B ν γ) π₀ L μ W) (hL : 1 ≤ L) :
    RunConverges (hmc C g f n B ν γ) π₀ (normalized volume f) L μ W := by
  obtain ⟨a, ha, hacc⟩ := exists_le_walkAcceptance B hf' hr hκ h
  exact runConverges_hmc_of_acceptance B C n ν γ hf hf' h0 h1 hg hγ ha hacc (hstart.mono hacc) hW hL

end Euclidean

/-- **The independence kernel with shared draws.** It proposes from the law `ν` and accepts with the
ratio of the measurable weights `w`, whose mean under `ν` is finite and positive. The weights can be
unbounded. The target is `ν` weighted by `w`, normalized. The start gives probability 0 to the
states of infinite weight, and the lag is at least 1. -/
theorem runConverges_independence {X : Type*} [MeasurableSpace X] [MeasurableEq X]
    {ν π₀ : Measure X} [IsProbabilityMeasure ν] [IsProbabilityMeasure π₀] {w : X → ℝ≥0∞}
    (hw : Measurable w) (h0 : ∫⁻ x, w x ∂ν ≠ 0) (h1 : ∫⁻ x, w x ∂ν ≠ ∞)
    (hstart : ∀ᵐ x ∂π₀, w x ≠ ∞) {W : ℕ → Ω → X × X}
    (hW : IsReplicate (independence ν fun e => w e.2 / w e.1)
      (sharedIndependence ν fun e => w e.2 / w e.1) π₀ L μ W) (hL : 1 ≤ L) :
    RunConverges (independence ν fun e => w e.2 / w e.1) π₀ (normalized ν w) L μ W :=
  have := isProbabilityMeasure_normalized h0 h1
  have hr : Measurable fun e : X × X => w e.2 / w e.1 := by fun_prop
  have := isMarkovKernel_independence (ν := ν) hr
  have := isMarkovKernel_sharedIndependence (ν := ν) hr
  runConverges_of_variation (couples_independence hr).isCoupling hW hL
    ((meetsLocally_independence hw h0 h1).normalized h0)
    (tendsto_variation_independence hw h0 h1 hstart)

/-- **The independence kernel for two densities.** The proposal has the density `q` with respect to
`m` and the target the density `f`, both measurable and finite at every point, and `f` has a finite
and positive integral. The kernel accepts with the ratio of `f / q`. At almost every point where `f`
is positive, `q` is positive. The start gives probability 0 to the points where `f` is positive and
`q` is 0, from which the chain would never move, and the lag is at least 1. -/
theorem runConverges_independence_density {X : Type*} [MeasurableSpace X] [MeasurableEq X]
    {m π₀ : Measure X} {f q : X → ℝ≥0∞} [IsProbabilityMeasure (m.withDensity q)]
    [IsProbabilityMeasure π₀] (hf : Measurable f) (hf' : ∀ x, f x ≠ ∞) (hq : Measurable q)
    (hq' : ∀ x, q x ≠ ∞) (h0 : ∫⁻ x, f x ∂m ≠ 0) (h1 : ∫⁻ x, f x ∂m ≠ ∞)
    (hpos : ∀ᵐ x ∂m, f x ≠ 0 → q x ≠ 0) (hstart : ∀ᵐ x ∂π₀, f x ≠ 0 → q x ≠ 0)
    {W : ℕ → Ω → X × X}
    (hW : IsReplicate (independence (m.withDensity q) fun e => f e.2 / q e.2 / (f e.1 / q e.1))
      (sharedIndependence (m.withDensity q) fun e => f e.2 / q e.2 / (f e.1 / q e.1)) π₀ L μ W)
    (hL : 1 ≤ L) :
    RunConverges (independence (m.withDensity q) fun e => f e.2 / q e.2 / (f e.1 / q e.1)) π₀
      (normalized m f) L μ W := by
  have hw := withDensity_weight hf hq hq' hpos
  have hint : ∫⁻ x, f x / q x ∂m.withDensity q = ∫⁻ x, f x ∂m := by
    simpa [withDensity_apply _ MeasurableSet.univ] using congrArg (· univ) hw
  have h := runConverges_independence (w := fun x => f x / q x) (hf.div hq) (hint ▸ h0)
    (hint ▸ h1) (hstart.mono fun x hx => ?_) hW hL
  · rwa [normalized, hint, hw] at h
  · by_cases hfx : f x = 0
    · simp [hfx]
    · exact ENNReal.div_ne_top (hf' x) (hx hfx)

end Telescopic
