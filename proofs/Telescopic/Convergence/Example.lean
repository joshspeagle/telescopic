import Telescopic.Convergence.Moments
import Telescopic.Meeting.Example

/-!
# Examples for the results on convergence

A random walk on the standard Gaussian started from a single point converges and its pairs meet. An
independence kernel started from a point meets every condition of the summary, the tail of the
meeting time included, so its estimate is unbiased with a finite variance. This holds for bounded
functions, and for unbounded ones from a bounded density or, with bounded weights, from a point. A
Gaussian start that is wider than a Gaussian target has a density that no constant bounds and that
has a finite moment of an order above 1.
-/

namespace Telescopic.Example

open MeasureTheory ProbabilityTheory Set Filter Module
open scoped ENNReal NNReal Topology unitInterval

section Gaussian

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]
  [MeasurableSpace E] [BorelSpace E]

theorem lintegral_gaussianWeight : ∫⁻ x : E, (gaussianWeight x : ℝ≥0∞) = 1 := by
  rw [← setLIntegral_univ, ← withDensity_apply _ .univ, ← stdGaussian_eq_withDensity, measure_univ]

theorem normalized_gaussianWeight :
    normalized volume (fun x : E => (gaussianWeight x : ℝ≥0∞)) = stdGaussian E := by
  rw [normalized_eq lintegral_gaussianWeight, stdGaussian_eq_withDensity]

/-- The density `exp(-‖x‖² / 2)`, which is not normalized. -/
noncomputable def bell (x : E) : ℝ≥0∞ := ENNReal.ofReal (Real.exp (-‖x‖ ^ 2 / 2))

omit [InnerProductSpace ℝ E] [FiniteDimensional ℝ E] in
@[fun_prop]
theorem measurable_bell : Measurable (bell : E → ℝ≥0∞) := by unfold bell; fun_prop

omit [FiniteDimensional ℝ E] [MeasurableSpace E] [BorelSpace E] in
theorem gaussianWeight_eq_bell : (fun x : E => (gaussianWeight x : ℝ≥0∞)) = fun x =>
    ENNReal.ofReal ((2 * Real.pi) ^ (-(finrank ℝ E : ℝ) / 2)) * bell x := by
  ext x
  rw [bell, ← ENNReal.ofReal_mul (by positivity), ← ENNReal.ofReal_coe_nnreal, coe_gaussianWeight]

theorem normalized_bell : normalized volume bell = stdGaussian E := by
  rw [← normalized_gaussianWeight, gaussianWeight_eq_bell]
  exact (normalized_const_mul measurable_bell (ENNReal.ofReal_pos.2 (by positivity)).ne'
    ENNReal.ofReal_ne_top).symm

theorem lintegral_bell : ∫⁻ x : E, bell x ≠ 0 ∧ ∫⁻ x : E, bell x ≠ ∞ := by
  have h := lintegral_gaussianWeight (E := E)
  rw [gaussianWeight_eq_bell, lintegral_const_mul _ measurable_bell] at h
  refine ⟨fun h0 => by simp [h0] at h, fun h1 => ?_⟩
  rw [h1, ENNReal.mul_top (ENNReal.ofReal_pos.2 (by positivity)).ne'] at h
  exact ENNReal.top_ne_one h

/-- **A random walk from a point.** The target is the standard Gaussian on `E`, the two chains of a
pair start at the same point `x₀`, and the steps are standard Gaussians times `ε ≠ 0` with the
reflection coupling. For every lag `L ≥ 1` a replicate exists for which `RunConverges` holds. So the
law of the chain converges to the Gaussian in total variation, and the pair meets with
probability 1. -/
theorem exists_randomWalk_from_point {ε : ℝ} (hε : ε ≠ 0) (x₀ : E) {L : ℕ} (hL : 1 ≤ L) :
    ∃ μ : Measure (ℕ → E × E),
      IsReplicate (randomWalk (ContinuousLinearEquiv.smulLeft (Units.mk0 ε hε) : E ≃L[ℝ] E)
        fun x => gaussianWeight x)
        (coupledLangevin 0 (ContinuousLinearEquiv.smulLeft (Units.mk0 ε hε) : E ≃L[ℝ] E)
          fun x => gaussianWeight x) (Measure.dirac x₀) L μ (fun t ω => ω t) ∧
      RunConverges (randomWalk (ContinuousLinearEquiv.smulLeft (Units.mk0 ε hε) : E ≃L[ℝ] E)
        fun x => gaussianWeight x) (Measure.dirac x₀) (stdGaussian E) L μ (fun t ω => ω t) := by
  set B : E ≃L[ℝ] E := ContinuousLinearEquiv.smulLeft (Units.mk0 ε hε)
  have hf : Measurable fun x : E => (gaussianWeight x : ℝ≥0∞) := by fun_prop
  have : IsMarkovKernel (randomWalk (B : E →L[ℝ] E) fun x => (gaussianWeight x : ℝ≥0∞)) :=
    isMarkovKernel_metropolis _ (by fun_prop) (by fun_prop)
  have hQ := couples_langevin 0 B hf measurable_const
  rw [← randomWalk_eq_langevin] at hQ
  have := hQ.isMarkovKernel
  obtain ⟨μ, hW, -⟩ := exists_isReplicate (randomWalk (B : E →L[ℝ] E) fun x => gaussianWeight x)
    (coupledLangevin 0 B fun x => gaussianWeight x) (Measure.dirac x₀) L
  refine ⟨μ, hW, ?_⟩
  rw [← normalized_gaussianWeight]
  exact runConverges_randomWalk B hf (fun _ => ENNReal.coe_ne_top)
    (by simp [lintegral_gaussianWeight]) (by simp [lintegral_gaussianWeight]) (Or.inl rfl) hW hL

end Gaussian

-- `RunConverges` and a geometric tail for the independence kernel with the weights `tilt`.
theorem exists_runConverges_tilt (π₀ : Measure I) [IsProbabilityMeasure π₀] {L : ℕ} (hL : 1 ≤ L) :
    ∃ μ : Measure (ℕ → I × I), IsReplicate tiltStep tiltPair π₀ L μ (fun t ω => ω t) ∧
      RunConverges tiltStep π₀ tiltLaw L μ (fun t ω => ω t) ∧ ∀ c : ℝ, 0 < c →
        ∑' t : ℕ, μ {ω | (t : ℕ∞) < meetingTime L (fun t (ω : ℕ → I × I) => ω t) ω} ^ c ≠ ∞ := by
  obtain ⟨μ, hW, htail⟩ := exists_bounded_weights π₀ L
  have := hW.isProbabilityMeasure
  have h := runConverges_independence measurable_tilt (by simp [lintegral_tilt])
    (by simp [lintegral_tilt]) (ae_of_all _ fun _ => ENNReal.ofReal_ne_top) hW hL
  rw [normalized_eq lintegral_tilt] at h
  exact ⟨μ, hW, h, fun c hc => tsum_rpow_ne_top_of_geometric (fun t => prob_le_one)
    ENNReal.one_ne_top (ρ := 1 / 3) (by simp) hc (N := L) fun n => by simpa using htail n⟩

/-- **Every condition holds, from a point.** The independence kernel proposes uniformly on `[0, 1]`
and has the weight `1 / 2 + u`, which is also the density of the target. The two chains of a pair
start at the same point `u₀`, so the start has no density with respect to the target. For every
bounded measurable `h`, every lag `L ≥ 1` and every nonempty set `S` of averaged times, the estimate
has a finite second moment and the mean of `h` under the target. No condition on the run is left. -/
theorem exists_estimate_from_point (u₀ : I) {L : ℕ} (hL : 1 ≤ L) :
    ¬ Measure.dirac u₀ ≪ tiltLaw ∧ ∃ μ : Measure (ℕ → I × I),
      IsReplicate tiltStep tiltPair (Measure.dirac u₀) L μ (fun t ω => ω t) ∧
      ∀ S : Finset ℕ, S.Nonempty → ∀ h : I → ℝ, Measurable h → (∃ C, ∀ x, |h x| ≤ C) →
        MemLp (replicateEstimate S L (fun t (ω : ℕ → I × I) => ω t) h) 2 μ ∧
          ∫ ω, replicateEstimate S L (fun t (ω : ℕ → I × I) => ω t) h ω ∂μ =
            ∫ u, h u ∂tiltLaw := by
  refine ⟨fun hac => ?_, ?_⟩
  · have h0 : tiltLaw {u₀} = 0 := withDensity_absolutelyContinuous _ _ (measure_singleton u₀)
    simpa using hac h0
  obtain ⟨μ, hW, h, htail⟩ := exists_runConverges_tilt (Measure.dirac u₀) hL
  exact ⟨μ, hW, fun S hS f hf hC => hC.elim fun _ hC =>
    h.estimate_bounded hS hf hC one_le_two (by simp) (htail _ (by simp))⟩

/-- **An unbounded function, from a start with a bounded density.** The run is that of
`exists_estimate_from_point`, but the chains start from the uniform law, which is at most 2 times
the target. For every `h` with a finite fourth moment under the target, every lag `L ≥ 1` and every
nonempty set `S` of averaged times, the estimate has a finite second moment and the mean of `h`
under the target, by `RunConverges.estimate_of_start`. -/
theorem exists_estimate_unbounded {L : ℕ} (hL : 1 ≤ L) :
    ∃ μ : Measure (ℕ → I × I), IsReplicate tiltStep tiltPair volume L μ (fun t ω => ω t) ∧
      ∀ S : Finset ℕ, S.Nonempty → ∀ h : I → ℝ, MemLp h 4 tiltLaw →
        MemLp (replicateEstimate S L (fun t (ω : ℕ → I × I) => ω t) h) 2 μ ∧
          ∫ ω, replicateEstimate S L (fun t (ω : ℕ → I × I) => ω t) h ω ∂μ =
            ∫ u, h u ∂tiltLaw := by
  obtain ⟨μ, hW, h, htail⟩ := exists_runConverges_tilt volume hL
  exact ⟨μ, hW, fun S hS f hf => h.estimate_of_start invariant_tilt le_rfl (by simp)
    (holderBound_of_le_smul volume_le_tiltLaw) hS one_le_two (p := 4) (by norm_num)
    (by simpa using hf) (htail _ (by norm_num))⟩

/-- **An unbounded function, from a point.** The independence kernel proposes from the standard
Gaussian on `E` and has the weight `exp(-‖x‖² / 2)`, so the target is a narrower Gaussian. The two
chains of a pair start at the same point `x₀`. For every measurable `h` with a finite third moment
under the proposal, such as a polynomial in the coordinates, every lag `L ≥ 1` and every nonempty
set `S` of averaged times, the estimate has a finite second moment and the mean of `h` under the
target, by `estimate_independence_bounded`. -/
theorem exists_estimate_gaussian_from_point {E : Type*} [NormedAddCommGroup E]
    [InnerProductSpace ℝ E] [FiniteDimensional ℝ E] [MeasurableSpace E] [BorelSpace E] (x₀ : E)
    {L : ℕ} (hL : 1 ≤ L) : ∃ μ : Measure (ℕ → E × E),
      IsReplicate (independence (stdGaussian E) fun e => bell e.2 / bell e.1)
        (sharedIndependence (stdGaussian E) fun e => bell e.2 / bell e.1) (Measure.dirac x₀) L μ
        (fun t ω => ω t) ∧
      ∀ S : Finset ℕ, S.Nonempty → ∀ h : E → ℝ, Measurable h → MemLp h 3 (stdGaussian E) →
        MemLp (replicateEstimate S L (fun t (ω : ℕ → E × E) => ω t) h) 2 μ ∧
          ∫ ω, replicateEstimate S L (fun t (ω : ℕ → E × E) => ω t) h ω ∂μ =
            ∫ x, h x ∂normalized (stdGaussian E) bell := by
  have hr : Measurable fun e : E × E => bell e.2 / bell e.1 := by fun_prop
  have := isMarkovKernel_independence (ν := stdGaussian E) hr
  have := isMarkovKernel_sharedIndependence (ν := stdGaussian E) hr
  obtain ⟨μ, hW, -⟩ := exists_isReplicate
    (independence (stdGaussian E) fun e => bell e.2 / bell e.1)
    (sharedIndependence (stdGaussian E) fun e => bell e.2 / bell e.1) (Measure.dirac x₀) L
  refine ⟨μ, hW, fun S hS h hh h3 => estimate_independence_bounded (M := 1) measurable_bell
    (fun x => ENNReal.ofReal_le_one.2 (Real.exp_le_one_iff.2 ?_)) (by simp) (fun h0 => ?_) hW hL hS
    hh one_le_two (p := 3) (by norm_num) (by simp) h3 (memLp_dirac (by simp))⟩
  · have := sq_nonneg ‖x‖
    linarith
  · obtain ⟨x, hx⟩ := ((lintegral_eq_zero_iff measurable_bell).1 h0).exists
    exact (ENNReal.ofReal_pos.2 (Real.exp_pos _)).ne' hx

section WideStart

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]
  [MeasurableSpace E] [BorelSpace E]

/-- The density at `x` of `a z`, for `z` standard Gaussian, with respect to the standard Gaussian:
`a ^ (-d) exp(‖x‖² (1 - 1 / a²) / 2)` with `d` the dimension of `E`. -/
noncomputable def wideDensity (a : ℝ) (x : E) : ℝ≥0∞ :=
  ENNReal.ofReal ((a ^ finrank ℝ E)⁻¹ * Real.exp ((1 - (a ^ 2)⁻¹) * ‖x‖ ^ 2 / 2))

omit [FiniteDimensional ℝ E] in
@[fun_prop]
theorem measurable_wideDensity (a : ℝ) : Measurable (wideDensity a : E → ℝ≥0∞) := by
  unfold wideDensity; fun_prop

theorem map_smul_stdGaussian {a : ℝ} (ha : 1 < a) :
    (stdGaussian E).map (fun z => a • z) = (stdGaussian E).withDensity (wideDensity a) := by
  have ha0 : 0 < a := zero_lt_one.trans ha
  -- the scaled Gaussian is the proposal of a random walk from 0
  set B : E ≃L[ℝ] E := ContinuousLinearEquiv.smulLeft (Units.mk0 a ha0.ne')
  have h := langevinProposal_eq_withDensity B (h := 0) measurable_const 0
  rw [moved_apply _ (by fun_prop), Kernel.const_apply] at h
  have hdet : LinearMap.det (B : E →ₗ[ℝ] E) = a ^ finrank ℝ E := by
    have hB : (B : E →ₗ[ℝ] E) = a • 1 := rfl
    rw [hB, LinearMap.det_smul, map_one, mul_one]
  have hleft : (fun z => a • z) = fun z => langevinProposal (B : E →L[ℝ] E) 0 (0, z) := by
    ext z
    simp [langevinProposal, B, Units.smul_def]
  rw [hleft, h, stdGaussian_eq_withDensity,
    ← withDensity_mul _ (by fun_prop) (measurable_wideDensity a)]
  congr 1
  ext x
  have hres : ‖langevinResidual B 0 (0, x)‖ ^ 2 = (a ^ 2)⁻¹ * ‖x‖ ^ 2 := by
    rw [show langevinResidual B 0 (0, x) = a⁻¹ • x by simp [langevinResidual, B]; rfl, norm_smul,
      norm_inv, Real.norm_of_nonneg ha0.le, mul_pow, inv_pow]
  rw [Pi.mul_apply, langevinDensity, hdet, abs_of_pos (by positivity), wideDensity,
    ENNReal.ofReal_mul (by positivity), ENNReal.coe_mul,
    ← gaussianWeight_mul_exp x (langevinResidual B 0 (0, x)), hres]
  simp only [ENNReal.ofReal]
  ring_nf

theorem integrable_rexp_neg_mul_sq {c : ℝ} (hc : 0 < c) :
    Integrable fun x : E => Real.exp (-c * ‖x‖ ^ 2) := by
  have h := GaussianFourier.integral_rexp_neg_mul_sq_norm (V := E) hc
  exact Integrable.of_integral_ne_zero (h ▸ by positivity)

theorem lintegral_wideDensity_rpow {a : ℝ} (ha : 1 < a) {r : ℝ} (hr : r * (a ^ 2 - 1) < a ^ 2) :
    ∫⁻ x, wideDensity a x ^ r ∂stdGaussian E ≠ ∞ := by
  have ha0 : 0 < a := zero_lt_one.trans ha
  set K : ℝ := (a ^ finrank ℝ E)⁻¹
  have hK : 0 < K := by positivity
  set c : ℝ := (1 - r * (1 - (a ^ 2)⁻¹)) / 2
  have hc : 0 < c := by
    have h1 : r * (1 - (a ^ 2)⁻¹) = r * (a ^ 2 - 1) / a ^ 2 := by field_simp
    have h2 : r * (a ^ 2 - 1) / a ^ 2 < 1 := (div_lt_one (by positivity)).2 hr
    simp only [c, h1]
    linarith
  rw [lintegral_stdGaussian (by fun_prop)]
  have hint := ((integrable_rexp_neg_mul_sq (E := E) hc).const_mul
    ((2 * Real.pi) ^ (-(finrank ℝ E : ℝ) / 2) * K ^ r)).lintegral_lt_top
  refine ne_of_lt (lt_of_le_of_lt (le_of_eq (lintegral_congr fun x => ?_)) hint)
  rw [wideDensity, ENNReal.ofReal_rpow_of_pos (by positivity), ← ENNReal.ofReal_coe_nnreal,
    ← ENNReal.ofReal_mul (by positivity), coe_gaussianWeight, Real.mul_rpow hK.le (by positivity),
    ← Real.exp_mul]
  congr 1
  have : Real.exp (-c * ‖x‖ ^ 2) = Real.exp (-‖x‖ ^ 2 / 2) *
      Real.exp ((1 - (a ^ 2)⁻¹) * ‖x‖ ^ 2 / 2 * r) := by
    rw [← Real.exp_add]; congr 1; simp only [c]; ring
  rw [this]
  ring

omit [FiniteDimensional ℝ E] [MeasurableSpace E] [BorelSpace E] in
theorem exists_lt_wideDensity [Nontrivial E] {a : ℝ} (ha : 1 < a) (M : ℝ≥0) :
    ∃ x : E, (M : ℝ≥0∞) < wideDensity a x := by
  have ha0 : 0 < a := zero_lt_one.trans ha
  set K : ℝ := (a ^ finrank ℝ E)⁻¹
  have hK : 0 < K := by positivity
  obtain ⟨d, hd'⟩ : ∃ d, d = 1 - (a ^ 2)⁻¹ := ⟨_, rfl⟩
  have hd : 0 < d := hd' ▸ sub_pos.2 (inv_lt_one_of_one_lt₀ (one_lt_pow₀ ha two_ne_zero))
  obtain ⟨v, hv⟩ := exists_norm_eq E zero_le_one
  set t : ℝ := 2 * M / (K * d) + 1
  have ht1 : 1 ≤ t := le_add_of_nonneg_left (by positivity)
  refine ⟨t • v, ?_⟩
  rw [wideDensity, ← hd', ← ENNReal.ofReal_coe_nnreal, ENNReal.ofReal_lt_ofReal_iff (by positivity),
    norm_smul, hv, mul_one, Real.norm_of_nonneg (zero_le_one.trans ht1)]
  have h1 : (M : ℝ) ≤ K * (d * t / 2) := by
    have : K * (d * t / 2) = M + K * d / 2 := by
      simp only [t]; field_simp
    rw [this]
    exact le_add_of_nonneg_right (by positivity)
  refine h1.trans_lt (mul_lt_mul_of_pos_left ?_ hK)
  have h2 : d * t / 2 ≤ d * t ^ 2 / 2 := by
    gcongr
    exact le_self_pow₀ ht1 two_ne_zero
  exact h2.trans_lt ((lt_add_one _).trans_le (Real.add_one_le_exp _))

-- A density that exceeds `B` with positive probability belongs to a law that `B` does not bound.
theorem not_withDensity_le {X : Type*} [MeasurableSpace X] {ρ : Measure X} [IsFiniteMeasure ρ]
    {g : X → ℝ≥0∞} (hg : Measurable g) {B : ℝ≥0∞} (hB : B ≠ ∞) (h : ρ {x | B < g x} ≠ 0) :
    ¬ ρ.withDensity g ≤ B • ρ := fun hle => by
  have hs : MeasurableSet {x | B < g x} := measurableSet_lt measurable_const hg
  have h1 := hle {x | B < g x}
  rw [withDensity_apply _ hs, smul_apply, smul_eq_mul, ← setLIntegral_const] at h1
  refine absurd h1 (not_le.2 (setLIntegral_strict_mono hs h hg ?_ (ae_of_all _ fun x hx => hx)))
  rw [setLIntegral_const]
  exact ENNReal.mul_ne_top hB (measure_ne_top _ _)

/-- **A start wider than the target.** For `a > 1` the law of `a z`, with `z` standard Gaussian, has
the density `wideDensity a` with respect to the standard Gaussian. The density has a finite moment
of order `r` when `1 < r` and `r (a² - 1) < a²`. When `E` is not a single point, no finite multiple
of the standard Gaussian bounds the law. -/
theorem wide_start {a : ℝ} (ha : 1 < a) :
    (stdGaussian E).map (fun z => a • z) = (stdGaussian E).withDensity (wideDensity a) ∧
      (∀ r : ℝ, 1 < r → r * (a ^ 2 - 1) < a ^ 2 →
        ∫⁻ x, wideDensity a x ^ r ∂stdGaussian E ≠ ∞) ∧
      (Nontrivial E → ∀ B : ℝ≥0∞, B ≠ ∞ →
        ¬ (stdGaussian E).map (fun z => a • z) ≤ B • stdGaussian E) := by
  refine ⟨map_smul_stdGaussian ha, fun r _ hr => lintegral_wideDensity_rpow ha hr,
    fun _ B hB hle => ?_⟩
  lift B to ℝ≥0 using hB
  rw [map_smul_stdGaussian ha] at hle
  refine not_withDensity_le (measurable_wideDensity a) ENNReal.coe_ne_top (fun h0 => ?_) hle
  have hso : IsOpen {x : E | (B : ℝ≥0∞) < wideDensity a x} :=
    isOpen_lt continuous_const (ENNReal.continuous_ofReal.comp (by fun_prop))
  rw [stdGaussian_eq_withDensity] at h0
  refine (hso.measure_pos volume (exists_lt_wideDensity ha B)).ne'
    (withDensity_absolutelyContinuous' (by fun_prop) (ae_of_all _ fun x => ?_) h0)
  exact (ENNReal.coe_pos.2 (gaussianWeight_pos x)).ne'

/-- **The result on starts with an unbounded density applies.** The target is the standard Gaussian
on `E`, the start is `a` times wider with `a > 1`, and the kernel proposes from the target itself.
Let `1 < r`, `r (a² - 1) < a²` and `1 / r + 1 / s = 1`. For every lag `L ≥ 1` a replicate exists,
and its estimate has a finite second moment and the mean of `h` under the target, for every `h` with
a moment of order `4 s` under the target and every nonempty set `S` of averaged times. -/
theorem exists_estimate_wide_start {a : ℝ} (ha : 1 < a) {r s : ℝ} (hrs : r.HolderConjugate s)
    (hr : r * (a ^ 2 - 1) < a ^ 2) {L : ℕ} (hL : 1 ≤ L) :
    ∃ μ : Measure (ℕ → E × E),
      IsReplicate (independence (stdGaussian E) fun _ => 1)
        (sharedIndependence (stdGaussian E) fun _ => 1) ((stdGaussian E).map fun z => a • z) L μ
        (fun t ω => ω t) ∧
      ∀ S : Finset ℕ, S.Nonempty → ∀ h : E → ℝ,
        MemLp h (4 * ENNReal.ofReal s) (stdGaussian E) →
          MemLp (replicateEstimate S L (fun t (ω : ℕ → E × E) => ω t) h) 2 μ ∧
            ∫ ω, replicateEstimate S L (fun t (ω : ℕ → E × E) => ω t) h ω ∂μ =
              ∫ x, h x ∂stdGaussian E := by
  set π := stdGaussian E
  have hm : Measurable fun _ : E × E => (1 : ℝ≥0∞) := measurable_const
  have := isMarkovKernel_independence (ν := π) hm
  have hQ := couples_independence (ν := π) hm
  have := hQ.isMarkovKernel
  have : IsProbabilityMeasure (π.map fun z => a • z) :=
    (Measure.isProbabilityMeasure_map_iff (by fun_prop)).2 inferInstance
  obtain ⟨μ, hW, hind, -⟩ := exists_isReplicate (independence π fun _ => 1)
    (sharedIndependence π fun _ => 1) (π.map fun z => a • z) L
  obtain ⟨μ', hW', hind', -⟩ := exists_isReplicate (independence π fun _ => 1)
    (sharedIndependence π fun _ => 1) π 0
  have := hW'.isProbabilityMeasure
  have htail := hW'.measure_lt_meetingTime_le_geometric (ε := 1)
    fun x y _ => by simpa using le_sharedIndependence (ν := π) hm x y
  refine ⟨μ, hW, fun S hS h hh => IsReplicate.memLp_and_integral_of_stationary_density
    hQ.isCoupling hW hind hW' hind' invariant_independence_one.def hrs (measurable_wideDensity a)
    (map_smul_stdGaussian ha) (lintegral_wideDensity_rpow ha hr) hL hS one_le_two
    (by norm_num) hh ?_⟩
  refine tsum_rpow_ne_top_of_geometric (fun t => prob_le_one) ENNReal.one_ne_top (ρ := 0)
    zero_lt_one (div_pos ?_ hrs.symm.pos) (N := 0) fun n => by simpa using htail n
  norm_num

end WideStart

end Telescopic.Example
