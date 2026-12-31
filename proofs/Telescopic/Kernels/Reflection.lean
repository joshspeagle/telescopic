import Telescopic.Kernels.Coupling
import Telescopic.Kernels.Gaussian
import Telescopic.Kernels.Overlap
import Telescopic.Kernels.Uniform

/-!
# The reflection-maximal coupling

Two chains propose from Gaussians with means `m₁`, `m₂` and the same factor `B`. The first uses the
residual `z ~ N(0, I)`. The second uses `z + δ`, with `δ = B⁻¹ (m₁ - m₂)`, when a uniform draw
passes a test, and the reflection of `z` through the hyperplane orthogonal to `δ` otherwise. This
file proves that the second residual is standard Gaussian too, that the test passes with
probability `2 Φ(-‖δ‖/2)`, and that no coupling of the two proposals makes them equal more often.

It leaves out floating-point arithmetic, with the code's treatment of a `‖δ‖²` that overflows. The
uniform draw is on `[0, 1]` here and on `[0, 1)` in the code.

Code: `reflection_maximal`, `_reflection` and `Reflection` in `src/telescopic/couplings.py`;
`RandomWalkProposal.reflect` and `LangevinProposal.reflect` in
`src/telescopic/kernels/metropolis.py`.
-/

namespace Telescopic

open MeasureTheory ProbabilityTheory Set
open scoped ENNReal RealInnerProductSpace

variable {A E : Type*} [MeasurableSpace A] [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-! ### The residual of the second chain -/

/-- The reflection of `z` through the hyperplane orthogonal to `δ`. It is `z` when `δ = 0`. -/
noncomputable def reflect (δ z : E) : E := z - (2 * ⟪z, δ⟫ / ‖δ‖ ^ 2) • δ

/-- The test of the code, `log u < -⟪z, δ⟫ - ‖δ‖² / 2`, written without the logarithm. -/
def meets (δ z : E) (u : unitInterval) : Prop :=
  (u : ℝ) < Real.exp (-⟪z, δ⟫ - ‖δ‖ ^ 2 / 2)

open Classical in
/-- The residual of the second chain, from the residual `z` of the first and the uniform draw `u`
in the pair `n = (z, u)`: `z + δ` when the test passes and the reflection of `z` otherwise. -/
noncomputable def residual (δ : E) (n : E × unitInterval) : E :=
  if meets δ n.1 n.2 then n.1 + δ else reflect δ n.1

theorem residual_of_meets {δ : E} {n : E × unitInterval} (h : meets δ n.1 n.2) :
    residual δ n = n.1 + δ := ite_eq_left h

theorem residual_of_not_meets {δ : E} {n : E × unitInterval} (h : ¬ meets δ n.1 n.2) :
    residual δ n = reflect δ n.1 := ite_eq_right h

@[simp]
theorem residual_zero (n : E × unitInterval) : residual 0 n = n.1 := by
  simp [residual, reflect]

theorem reflect_eq_reflection (δ z : E) : reflect δ z = (Submodule.span ℝ {δ})ᗮ.reflection z := by
  rw [Submodule.reflection_orthogonal_apply, Submodule.reflection_singleton_apply, neg_sub, reflect,
    two_smul, ← add_smul, real_inner_comm]
  congr 2
  simp only [RCLike.ofReal_real_eq_id, id]
  ring

theorem norm_reflect (δ z : E) : ‖reflect δ z‖ = ‖z‖ := by
  rw [reflect_eq_reflection, LinearIsometryEquiv.norm_map]

theorem reflect_sub_self (δ z : E) : reflect δ z - δ = reflect δ (z + δ) := by
  simp only [reflect_eq_reflection, map_add,
    Submodule.reflection_orthogonalComplement_singleton_eq_neg, sub_eq_add_neg]

theorem eq_one_of_reflect_eq {δ z : E} {u : unitInterval} (hu : ¬ meets δ z u)
    (h : reflect δ z = z + δ) : u = 1 := by
  have h3 : -⟪z, δ⟫ - ‖δ‖ ^ 2 / 2 = 0 := by
    rcases eq_or_ne δ 0 with rfl | hδ
    · simp
    have h1 : -(2 * ⟪z, δ⟫ / ‖δ‖ ^ 2) = 1 := by
      refine smul_left_injective ℝ hδ ?_
      simpa [reflect, sub_eq_add_neg] using h
    field_simp at h1
    linarith
  rw [meets, h3, Real.exp_zero, not_lt] at hu
  exact le_antisymm unitInterval.le_one' hu

theorem meets_iff (δ z : E) (u : unitInterval) : meets δ z u ↔
    ENNReal.ofReal u < ENNReal.ofReal (Real.exp (-⟪z, δ⟫ - ‖δ‖ ^ 2 / 2)) :=
  (ENNReal.ofReal_lt_ofReal_iff (Real.exp_pos _)).symm

theorem weight_mul_min (δ z : E) : (gaussianWeight z : ℝ≥0∞) *
    min 1 (ENNReal.ofReal (Real.exp (-⟪z, δ⟫ - ‖δ‖ ^ 2 / 2))) =
      min (gaussianWeight z : ℝ≥0∞) (gaussianWeight (z + δ)) := by
  rw [mul_min, mul_one, ← gaussianWeight_mul_exp z (z + δ), norm_add_sq_real]
  ring_nf

theorem lintegral_residual (δ z : E) (f : E → ℝ≥0∞) :
    (gaussianWeight z : ℝ≥0∞) * ∫⁻ u, f (residual δ (z, u)) =
      min (gaussianWeight z : ℝ≥0∞) (gaussianWeight (z + δ)) * f (z + δ) +
        (gaussianWeight z - min (gaussianWeight z : ℝ≥0∞) (gaussianWeight (z + δ))) *
          f (reflect δ z) := by
  rw [lintegral_uniform (b := f (z + δ)) (c := f (reflect δ z))
    (fun u hu => congrArg f (residual_of_meets (n := (z, u)) ((meets_iff δ z u).2 hu)))
    (fun u hu => congrArg f (residual_of_not_meets (n := (z, u)) (mt (meets_iff δ z u).1 hu))),
    mul_add, ← mul_assoc, ← mul_assoc, ENNReal.mul_sub (by simp), mul_one, weight_mul_min]

variable [MeasurableSpace E] [BorelSpace E] [FiniteDimensional ℝ E]

theorem measurable_residual_uncurry :
    Measurable fun q : E × E × unitInterval => residual q.1 q.2 := by
  unfold residual meets reflect
  exact .ite (measurableSet_lt (by fun_prop) (by fun_prop)) (by fun_prop) (by fun_prop)

@[fun_prop]
theorem measurable_residual (δ : E) : Measurable (residual δ) :=
  measurable_residual_uncurry.comp (f := fun n => (δ, n)) (by fun_prop)

/-- For every `δ`, the residual of the second chain is standard Gaussian, when `z` is standard
Gaussian and `u` is uniform and independent of `z`. -/
theorem map_residual (δ : E) :
    ((stdGaussian E).prod volume).map (residual δ) = stdGaussian E := by
  refine Measure.ext_of_lintegral _ fun f hf => ?_
  have hm (z : E) : (gaussianWeight z : ℝ≥0∞) * ∫⁻ u, f (residual δ (z, u)) =
      min (gaussianWeight (z + δ - δ) : ℝ≥0∞) (gaussianWeight (z + δ)) * f (z + δ) +
        (gaussianWeight (reflect δ z) - min (gaussianWeight (reflect δ z - δ) : ℝ≥0∞)
          (gaussianWeight (reflect δ z))) * f (reflect δ z) := by
    rw [lintegral_residual, add_sub_cancel_right, gaussianWeight_congr (norm_reflect δ z),
      reflect_sub_self, gaussianWeight_congr (norm_reflect δ (z + δ)),
      min_comm (gaussianWeight (z + δ) : ℝ≥0∞)]
  have hr : MeasurePreserving (reflect δ) (volume : Measure E) volume := by
    rw [funext (reflect_eq_reflection δ)]
    exact LinearIsometryEquiv.measurePreserving _
  rw [lintegral_map hf (by fun_prop), lintegral_prod _ (by fun_prop), lintegral_stdGaussian hf,
    lintegral_stdGaussian (by fun_prop)]
  simp only [hm]
  rw [lintegral_add_left (by fun_prop), lintegral_add_right_eq_self
    (fun w => min (gaussianWeight (w - δ) : ℝ≥0∞) (gaussianWeight w) * f w) δ,
    hr.lintegral_comp (f := fun w => (gaussianWeight w - min (gaussianWeight (w - δ) : ℝ≥0∞)
      (gaussianWeight w)) * f w) (by fun_prop), ← lintegral_add_left (by fun_prop)]
  refine lintegral_congr fun w => ?_
  rw [← add_mul, add_tsub_cancel_of_le (min_le_right _ _)]

/-! ### The coupled residuals -/

/-- The coupled residuals of a pair of states `p`, whose whitened difference of means is `δ p`: a
standard Gaussian `z` for the first chain and `residual (δ p) (z, u)` for the second, with `u`
uniform on `[0, 1]` and independent of `z`. -/
noncomputable def reflectionNoise (δ : A × A → E) : Kernel (A × A) (E × E) :=
  moved (Kernel.const _ ((stdGaussian E).prod volume)) fun q => (q.2.1, residual (δ q.1) q.2)

theorem reflectionNoise_apply {δ : A × A → E} (hδ : Measurable δ) (p : A × A) :
    reflectionNoise δ p =
      ((stdGaussian E).prod volume).map fun n => (n.1, residual (δ p) n) := by
  have h : Measurable fun q : (A × A) × (E × unitInterval) => residual (δ q.1) q.2 :=
    measurable_residual_uncurry.comp (f := fun q : (A × A) × (E × unitInterval) => (δ q.1, q.2))
      (by fun_prop)
  rw [reflectionNoise, moved_apply _ (by fun_prop), Kernel.const_apply]

instance (δ : A × A → E) : IsSFiniteKernel (reflectionNoise δ) := by
  unfold reflectionNoise; infer_instance

/-- The reflection coupling couples the standard Gaussian residuals of the two chains, for every
measurable whitened difference of means. -/
theorem couples_reflectionNoise {δ : A × A → E} (hδ : Measurable δ) :
    Couples (Kernel.const A (stdGaussian E)) (reflectionNoise δ) where
  fst x y := by
    rw [reflectionNoise_apply hδ, Measure.map_map (by fun_prop) (by fun_prop), Kernel.const_apply]
    exact Measure.map_fst_prod.trans (by simp)
  snd x y := by
    rw [reflectionNoise_apply hδ, Measure.map_map (by fun_prop) (by fun_prop), Kernel.const_apply]
    exact map_residual _

/-- When the whitened difference of means is zero at equal states, the reflection coupling gives
two chains in equal states the same residual. -/
theorem faithful_reflectionNoise {δ : A × A → E} (hδ : Measurable δ) (h0 : ∀ x, δ (x, x) = 0) :
    Faithful (reflectionNoise δ) := by
  intro x
  rw [reflectionNoise_apply hδ, ae_map_iff (by fun_prop) measurableSet_diagonal]
  simp [h0]

/-! ### The probability of the test -/

theorem map_add_stdGaussian (δ : E) : (stdGaussian E).map (fun z => z + δ) =
    volume.withDensity fun w => (gaussianWeight (w - δ) : ℝ≥0∞) := by
  refine Measure.ext_of_lintegral _ fun f hf => ?_
  rw [lintegral_map hf (by fun_prop), lintegral_stdGaussian (by fun_prop),
    lintegral_withDensity_eq_lintegral_mul _ (by fun_prop) hf]
  simpa using lintegral_add_right_eq_self (fun w => (gaussianWeight (w - δ) : ℝ≥0∞) * f w) δ

/-- The test passes with a probability that is the overlap of the laws of `z + δ` and of `z`, for
`z` standard Gaussian. -/
theorem prob_meets_eq_overlap (δ : E) :
    ((stdGaussian E).prod volume) {n : E × unitInterval | meets δ n.1 n.2} =
      overlap ((stdGaussian E).map fun z => z + δ) (stdGaussian E) := by
  have hm : MeasurableSet {n : E × unitInterval | meets δ n.1 n.2} :=
    measurableSet_lt (by fun_prop) (by fun_prop)
  rw [Measure.prod_apply hm, lintegral_stdGaussian (measurable_measure_prodMk_left hm),
    map_add_stdGaussian, stdGaussian_eq_withDensity,
    overlap_withDensity _ (by fun_prop) (by fun_prop),
    ← lintegral_add_right_eq_self (fun w => min (gaussianWeight (w - δ) : ℝ≥0∞) _) δ]
  refine lintegral_congr fun z => ?_
  rw [add_sub_cancel_right, ← weight_mul_min, ← volume_lt]
  simp_rw [← meets_iff]
  rfl

theorem gaussianReal_Ioi (a : ℝ) : gaussianReal 0 1 (Ioi a) = gaussianReal 0 1 (Iic (-a)) := by
  have := nullSingletonClass_gaussianReal (μ := 0) one_ne_zero
  rw [← measure_congr Iio_ae_eq_Iic]
  nth_rw 1 [← neg_zero, ← gaussianReal_map_neg]
  rw [Measure.map_apply (by fun_prop) measurableSet_Ioi]
  congr 1
  ext x
  simp

theorem stdGaussian_inner_preimage (δ : E) {s : Set ℝ} (hs : MeasurableSet s) :
    stdGaussian E ((fun z => ⟪z, δ⟫) ⁻¹' s) = gaussianReal 0 1 ((fun x => ‖δ‖ * x) ⁻¹' s) := by
  have h := IsGaussian.map_eq_gaussianReal (μ := stdGaussian E) (innerSL ℝ δ)
  rw [integral_strongDual_stdGaussian, variance_dual_stdGaussian, innerSL_apply_norm] at h
  rw [← Measure.map_apply (by fun_prop) hs, ← Measure.map_apply (by fun_prop) hs,
    gaussianReal_map_const_mul, mul_zero, mul_one]
  convert congrArg (· s) h using 3
  · ext z; simp [real_inner_comm]
  · ext; simp

/-- The test passes with probability `2 Φ(-‖δ‖ / 2)`, where `Φ` is the distribution function of the
standard Gaussian on the line. This includes `δ = 0`, where the probability is 1. -/
theorem prob_meets (δ : E) :
    ((stdGaussian E).prod volume) {n : E × unitInterval | meets δ n.1 n.2} =
      2 * gaussianReal 0 1 (Iic (-‖δ‖ / 2)) := by
  have hs : {w : E | (gaussianWeight (w - δ) : ℝ≥0∞) ≤ gaussianWeight w} =
      (fun z => ⟪z, δ⟫) ⁻¹' Iic (‖δ‖ ^ 2 / 2) := by
    ext w
    rw [mem_ofPred_eq, ENNReal.coe_le_coe, gaussianWeight_le_iff, ← sq_le_sq₀ (norm_nonneg _)
      (norm_nonneg _), norm_sub_sq_real, mem_preimage, mem_Iic]
    constructor <;> intro h <;> linarith
  have ht : (fun z => z + δ) ⁻¹' ((fun z => ⟪z, δ⟫) ⁻¹' Iic (‖δ‖ ^ 2 / 2)) =
      (fun z => ⟪z, δ⟫) ⁻¹' Iic (-‖δ‖ ^ 2 / 2) := by
    ext z
    simp only [mem_preimage, inner_add_left, real_inner_self_eq_norm_sq, mem_Iic]
    constructor <;> intro h <;> linarith
  rw [prob_meets_eq_overlap, map_add_stdGaussian, stdGaussian_eq_withDensity,
    overlap_withDensity _ (by fun_prop) (by fun_prop),
    lintegral_min_eq_add _ (by fun_prop) (by fun_prop), ← map_add_stdGaussian,
    ← stdGaussian_eq_withDensity, hs, Measure.map_apply (by fun_prop)
      (measurableSet_Iic.preimage (by fun_prop)), ht, ← preimage_compl, compl_Iic,
    stdGaussian_inner_preimage δ measurableSet_Iic, stdGaussian_inner_preimage δ measurableSet_Ioi,
    two_mul]
  rcases eq_or_ne δ 0 with rfl | hδ
  · have := measure_add_measure_compl (μ := gaussianReal 0 1) (measurableSet_Iic (a := (0 : ℝ)))
    rw [compl_Iic, gaussianReal_Ioi, neg_zero] at this
    simpa using this.symm
  have hδ : 0 < ‖δ‖ := norm_pos_iff.2 hδ
  have hΦ : gaussianReal 0 1 (Ioi (‖δ‖ / 2)) = gaussianReal 0 1 (Iic (-‖δ‖ / 2)) := by
    rw [gaussianReal_Ioi, neg_div]
  refine congrArg₂ (· + ·) (congrArg _ ?_) (.trans (congrArg _ ?_) hΦ) <;> ext x <;>
    simp only [mem_preimage, mem_Iic, mem_Ioi] <;> constructor <;> intro h <;> nlinarith

/-! ### The coupled proposals -/

/-- The two proposals, with means `m₁` and `m₂` and factor `B`, from the pair `n = (z, u)`:
`m₁ + B z` and `m₂ + B r`, where `r` is the residual of the second chain for the whitened difference
of means `B⁻¹ (m₁ - m₂)`. -/
noncomputable def proposals (m₁ m₂ : E) (B : E ≃L[ℝ] E) (n : E × unitInterval) : E × E :=
  (m₁ + B n.1, m₂ + B (residual (B.symm (m₁ - m₂)) n))

section Proposals

variable (m₁ m₂ : E) (B : E ≃L[ℝ] E)

@[fun_prop]
theorem measurable_proposals : Measurable (proposals m₁ m₂ B) := by
  unfold proposals; fun_prop

/-- The first proposal has the law of `m₁ + B z` for `z` standard Gaussian. -/
theorem map_fst_proposals : (((stdGaussian E).prod volume).map (proposals m₁ m₂ B)).map Prod.fst =
    (stdGaussian E).map fun z => m₁ + B z := by
  nth_rw 2 [← Measure.fst_prod (μ := stdGaussian E) (ν := (volume : Measure unitInterval))]
  rw [Measure.fst, Measure.map_map (by fun_prop) (by fun_prop),
    Measure.map_map (by fun_prop) (by fun_prop)]
  rfl

/-- The second proposal has the law of `m₂ + B z` for `z` standard Gaussian. -/
theorem map_snd_proposals : (((stdGaussian E).prod volume).map (proposals m₁ m₂ B)).map Prod.snd =
    (stdGaussian E).map fun z => m₂ + B z := by
  nth_rw 2 [← map_residual (B.symm (m₁ - m₂))]
  rw [Measure.map_map (by fun_prop) (by fun_prop), Measure.map_map (by fun_prop) (by fun_prop)]
  rfl

omit [MeasurableSpace E] [BorelSpace E] [FiniteDimensional ℝ E] in
variable {m₁ m₂ B} in
/-- When the test passes, the two proposals are equal. -/
theorem proposals_eq_of_meets {n : E × unitInterval} (h : meets (B.symm (m₁ - m₂)) n.1 n.2) :
    (proposals m₁ m₂ B n).1 = (proposals m₁ m₂ B n).2 := by
  simp only [proposals, residual_of_meets h, map_add, B.apply_symm_apply]
  abel

omit [BorelSpace E] in
/-- With probability one, the two proposals are equal exactly when the test passes. This includes
equal means, where the test passes with probability one. -/
theorem ae_proposals_eq_iff : ∀ᵐ n ∂(stdGaussian E).prod (volume : Measure unitInterval),
    ((proposals m₁ m₂ B n).1 = (proposals m₁ m₂ B n).2 ↔ meets (B.symm (m₁ - m₂)) n.1 n.2) := by
  have h1 : ∀ᵐ u : unitInterval, u ≠ 1 := by simp [ae_iff]
  filter_upwards [Measure.quasiMeasurePreserving_snd.ae h1] with n hn
  refine ⟨fun h => by_contra fun hu => hn (eq_one_of_reflect_eq hu (B.injective ?_)),
    proposals_eq_of_meets⟩
  simp only [proposals, residual_of_not_meets hu] at h
  rw [map_add, B.apply_symm_apply, ← add_right_inj m₂, ← h]
  abel

theorem prob_proposals_eq : ((stdGaussian E).prod volume).map (proposals m₁ m₂ B)
    {p | p.1 = p.2} =
      ((stdGaussian E).prod volume) {n | meets (B.symm (m₁ - m₂)) n.1 n.2} := by
  exact (Measure.map_apply (by fun_prop) measurableSet_diagonal).trans
    (measure_congr (Filter.eventuallyEqSet_iff.2 (ae_proposals_eq_iff m₁ m₂ B)))

/-- The two proposals are equal with probability `2 Φ(-‖B⁻¹ (m₁ - m₂)‖ / 2)`. -/
theorem prob_proposals : ((stdGaussian E).prod volume).map (proposals m₁ m₂ B) {p | p.1 = p.2} =
    2 * gaussianReal 0 1 (Iic (-‖B.symm (m₁ - m₂)‖ / 2)) := by
  rw [prob_proposals_eq, prob_meets]

/-- The coupling of the two proposals is maximal: they are equal with a probability that is the
overlap of their laws, the largest that a coupling of the two laws allows. -/
theorem isMaximal_proposals :
    IsMaximal (((stdGaussian E).prod volume).map (proposals m₁ m₂ B)) := by
  let e : E ≃ᵐ E := (B.toHomeomorph.trans (Homeomorph.addLeft m₂)).toMeasurableEquiv
  have he (w : E) : e w = m₂ + B w := rfl
  rw [IsMaximal, map_fst_proposals, map_snd_proposals, prob_proposals_eq, prob_meets_eq_overlap,
    ← overlap_map e, Measure.map_map e.measurable (by fun_prop)]
  congr 2
  ext z
  simp only [Function.comp_apply, he, map_add, B.apply_symm_apply]
  abel

/-- Any joint law `γ` of two draws with the laws of `m₁ + B z` and `m₂ + B z` makes them equal with
probability at most `2 Φ(-‖B⁻¹ (m₁ - m₂)‖ / 2)`. -/
theorem measure_eq_le_of_gaussian {γ : Measure (E × E)}
    (h₁ : γ.map Prod.fst = (stdGaussian E).map fun z => m₁ + B z)
    (h₂ : γ.map Prod.snd = (stdGaussian E).map fun z => m₂ + B z) :
    γ {p | p.1 = p.2} ≤ 2 * gaussianReal 0 1 (Iic (-‖B.symm (m₁ - m₂)‖ / 2)) := by
  rw [← prob_proposals]
  exact (isMaximal_proposals m₁ m₂ B).measure_eq_le (h₁.trans (map_fst_proposals m₁ m₂ B).symm)
    (h₂.trans (map_snd_proposals m₁ m₂ B).symm)

end Proposals

/-! ### The kernels of the proposals -/

/-- Propose `m x + B z` from the state `x`, with `z` standard Gaussian. The random walk has
`m x = x`, and the Langevin proposal has `m x = x + B Bᵀ ∇ log π(x) / 2`. -/
noncomputable def gaussianProposal (m : A → E) (B : E ≃L[ℝ] E) : Kernel A E :=
  moved (Kernel.const A (stdGaussian E)) fun q => m q.1 + B q.2

/-- The two chains propose by `gaussianProposal m B`, on residuals from the reflection coupling. -/
noncomputable def reflectionProposal (m : A → E) (B : E ≃L[ℝ] E) : Kernel (A × A) (E × E) :=
  moved (reflectionNoise fun p => B.symm (m p.1 - m p.2)) (both fun q => m q.1 + B q.2)

variable {m : A → E} (hm : Measurable m) (B : E ≃L[ℝ] E)
include hm

theorem reflectionProposal_apply (p : A × A) : reflectionProposal m B p =
    ((stdGaussian E).prod volume).map (proposals (m p.1) (m p.2) B) := by
  rw [reflectionProposal, moved_apply _ (by fun_prop), reflectionNoise_apply (by fun_prop),
    Measure.map_map (by fun_prop) (by fun_prop)]
  rfl

/-- The coupled proposals follow the proposal kernel in each chain, from every pair of states. -/
theorem couples_reflectionProposal : Couples (gaussianProposal m B) (reflectionProposal m B) :=
  (couples_reflectionNoise (by fun_prop)).moved (by fun_prop)

/-- Two chains in equal states receive equal proposals. -/
theorem faithful_reflectionProposal : Faithful (reflectionProposal m B) :=
  (faithful_reflectionNoise (by fun_prop) (by simp)).moved (by fun_prop)

/-- From every pair of states, the coupling of the two proposals is maximal. -/
theorem isMaximal_reflectionProposal (p : A × A) : IsMaximal (reflectionProposal m B p) := by
  rw [reflectionProposal_apply hm]
  exact isMaximal_proposals _ _ B

end Telescopic
