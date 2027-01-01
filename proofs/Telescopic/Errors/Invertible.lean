import Telescopic.Errors.Folds

/-!
# When the conditions on the rows hold

`ControlRows` asks for the best weight and for two constants that bound the second moments of
`(1, z)`. This file shows that they exist whenever the covariance matrix of `z` is invertible and
`a` is not an affine function of `z`. So the results on the interval need only these two conditions,
beside independent rows with the same law, finite second moments and `E[z] = 0`. The conditions on
the relative cutoff `ε` then hold for every `ε` that is small enough.

Code: `_guarded_least_squares` in `src/telescopic/control_variates.py`.
-/

namespace Telescopic

open MeasureTheory ProbabilityTheory Finset

variable {K Ω : Type*} [Fintype K] [MeasurableSpace Ω]

theorem quad_eq_sum (M : Option K → Option K → ℝ) (w : Option K → ℝ) :
    quad M w = ∑ j, w j * ∑ k, M j k * w k := by
  simp only [quad, mul_sum]
  exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring

theorem exists_quad_bounds {M : Option K → Option K → ℝ} (hM : ∀ w, w ≠ 0 → 0 < quad M w) :
    ∃ l L, 0 < l ∧ (∀ w, l * ∑ j, w j ^ 2 ≤ quad M w) ∧ ∀ w, quad M w ≤ L * ∑ j, w j ^ 2 := by
  classical
  have hcont : Continuous fun w : EuclideanSpace ℝ (Option K) => quad M w := by
    unfold quad; fun_prop
  obtain ⟨u, hu, hmin⟩ := (isCompact_sphere (0 : EuclideanSpace ℝ (Option K)) 1).exists_isMinOn
    ⟨EuclideanSpace.single none 1, by simp⟩ hcont.continuousOn
  have hu0 : (u : Option K → ℝ) ≠ 0 := fun h => by
    have h1 : ‖u‖ = 1 := by simpa using hu
    have h2 : u = 0 := by ext j; exact congrFun h j
    simp [h2] at h1
  refine ⟨quad M u, ∑ j, ∑ k, |M j k|, hM _ hu0, fun w => ?_, fun w => ?_⟩
  · obtain ⟨v, hv⟩ : ∃ v, v = WithLp.toLp 2 w := ⟨_, rfl⟩
    have h1 : ∑ j, w j ^ 2 = ‖v‖ ^ 2 := by rw [EuclideanSpace.real_norm_sq_eq, hv]
    rcases eq_or_ne v 0 with h0 | h0
    · have h2 : w = 0 := funext fun j => by simpa [hv] using congrArg (fun v => v j) h0
      simp [h2, quad]
    · have h2 : 0 < ‖v‖ := norm_pos_iff.2 h0
      have h3 := hmin (show ‖v‖⁻¹ • v ∈ Metric.sphere 0 1 by simp [norm_smul, h2.ne'])
      have h4 : quad M (‖v‖⁻¹ • v) = (‖v‖ ^ 2)⁻¹ * quad M w := by
        simp only [quad, mul_sum, hv, Pi.smul_apply, smul_eq_mul]
        exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring
      have h5 : quad M u ≤ (‖v‖ ^ 2)⁻¹ * quad M w := h4 ▸ h3
      rwa [h1, ← le_div_iff₀ (by positivity), div_eq_inv_mul]
  · have h1 := (abs_le.1 (abs_quad_sub_le M 0 w)).2
    simpa [quad] using h1

/-- **The conditions on the rows hold** for some best weight `b` and some constants `σ`, `l` and `L`
in the following case. The rows `(a_r, z_r)` are independent with the same law and have finite
second moments, and `z` has mean 0. The covariance matrix of `z` is invertible, which means that no
combination `z · v` with `v ≠ 0` has the second moment 0. And no affine function of `z` equals `a`
with probability 1. The rows of `AdjustedExample.lean` satisfy these conditions. -/
theorem exists_controlRows {μ : Measure Ω} [IsProbabilityMeasure μ] {X : ℕ → Ω → ℝ × (K → ℝ)}
    (hX : ∀ r, Measurable (X r)) (hind : iIndepFun X μ) (hid : ∀ r, IdentDistrib (X r) (X 0) μ μ)
    (hmem : MemLp (X 0) 2 μ) (hz : ∀ k, ∫ ω, (X 0 ω).2 k ∂μ = 0)
    (hcov : ∀ v : K → ℝ, v ≠ 0 → 0 < ∫ ω, (∑ k, (X 0 ω).2 k * v k) ^ 2 ∂μ)
    (ha : ∀ (θ : ℝ) (b : K → ℝ), ¬ ∀ᵐ ω ∂μ, (X 0 ω).1 = θ + ∑ k, (X 0 ω).2 k * b k) :
    ∃ b σ l L, ControlRows μ X (∫ ω, (X 0 ω).1 ∂μ) b σ l L := by
  classical
  have hzk : ∀ k, MemLp (fun ω => (X 0 ω).2 k) 2 μ := fun k => hmem.snd.eval k
  have hzz : ∀ j k, Integrable (fun ω => (X 0 ω).2 j * (X 0 ω).2 k) μ := fun j k =>
    (hzk j).integrable_mul (hzk k)
  have hzv : ∀ v : K → ℝ, MemLp (fun ω => ∑ k, (X 0 ω).2 k * v k) 2 μ := fun v =>
    memLp_finsetSum _ fun k _ => (hzk k).mul_const (v k)
  obtain ⟨M, hM⟩ : ∃ M : Option K → Option K → ℝ, M = fun j k =>
      ∫ ω, (j.elim 1 (X 0 ω).2 : ℝ) * k.elim 1 (X 0 ω).2 ∂μ := ⟨_, rfl⟩
  have hq : ∀ w, quad M w = ∫ ω, rowDot (X 0 ω).2 w ^ 2 ∂μ := fun w =>
    hM ▸ quad_eq_integral hmem w
  -- the second moment of `w₀ + z · v` is `w₀²` plus that of `z · v`
  have hpos : ∀ w, w ≠ 0 → 0 < quad M w := by
    intro w hw
    have h1 : quad M w = w none ^ 2 + ∫ ω, (∑ k, (X 0 ω).2 k * w (some k)) ^ 2 ∂μ := by
      have h2 := hzv fun k => w (some k)
      have h3 : ∫ ω, ∑ k, (X 0 ω).2 k * w (some k) ∂μ = 0 := by
        rw [integral_finsetSum _ fun k _ => ((hzk k).integrable one_le_two).mul_const _]
        simp [integral_mul_const, hz]
      have h4 : ∀ ω, rowDot (X 0 ω).2 w ^ 2 = w none ^ 2 +
          2 * w none * ∑ k, (X 0 ω).2 k * w (some k) + (∑ k, (X 0 ω).2 k * w (some k)) ^ 2 :=
        fun ω => by rw [rowDot_eq]; ring
      have h5 : Integrable (fun ω => w none ^ 2 + 2 * w none * ∑ k, (X 0 ω).2 k * w (some k)) μ :=
        (integrable_const _).add ((h2.integrable one_le_two).const_mul _)
      simp only [hq, h4]
      rw [integral_add h5 h2.integrable_sq, integral_add (integrable_const _)
        ((h2.integrable one_le_two).const_mul _), integral_const_mul, h3]
      simp
    rw [h1]
    by_cases hv : (fun k => w (some k)) = 0
    · have h2 : w none ≠ 0 := fun h0 => hw (funext fun j => by
        rcases j with _ | k
        · exact h0
        · exact congrFun hv k)
      have h3 : 0 ≤ ∫ ω, (∑ k, (X 0 ω).2 k * w (some k)) ^ 2 ∂μ :=
        integral_nonneg fun _ => sq_nonneg _
      positivity
    · exact add_pos_of_nonneg_of_pos (sq_nonneg _) (hcov _ hv)
  obtain ⟨l, L, hl, hlow, hup⟩ := exists_quad_bounds hpos
  -- the best weight solves the linear equations of the covariance matrix
  obtain ⟨b, hb⟩ : ∃ b : K → ℝ, ∀ j, ∑ k, M (some j) (some k) * b k =
      ∫ ω, (X 0 ω).2 j * (X 0 ω).1 ∂μ := by
    have hinj : Function.Injective
        (Matrix.mulVecLin (Matrix.of fun j k : K => M (some j) (some k))) := by
      refine (injective_iff_map_eq_zero _).2 fun v hv => ?_
      by_contra h0
      have h1 := hpos (fun j => j.elim 0 v) fun h => h0 (funext fun k => congrFun h (some k))
      rw [quad_eq_sum, Fintype.sum_option] at h1
      have h2 : ∀ j, ∑ k, M (some j) (some k) * v k = 0 := fun j => congrFun hv j
      simp [Fintype.sum_option, h2] at h1
    obtain ⟨b, hb⟩ := LinearMap.injective_iff_surjective.1 hinj
      fun j => ∫ ω, (X 0 ω).2 j * (X 0 ω).1 ∂μ
    exact ⟨b, fun j => congrFun hb j⟩
  obtain ⟨θ, hθ⟩ : ∃ θ, θ = ∫ ω, (X 0 ω).1 ∂μ := ⟨_, rfl⟩
  have hres : MemLp (fun ω => (X 0 ω).1 - θ - ∑ k, (X 0 ω).2 k * b k) 2 μ :=
    (hmem.fst.sub (memLp_const θ)).sub (hzv b)
  have hσ : 0 < ∫ ω, ((X 0 ω).1 - θ - ∑ k, (X 0 ω).2 k * b k) ^ 2 ∂μ := by
    refine (integral_nonneg fun _ => sq_nonneg _).lt_of_ne' fun h0 => ha θ b ?_
    have h1 := (integral_eq_zero_iff_of_nonneg (fun _ => sq_nonneg _) hres.integrable_sq).1 h0
    filter_upwards [h1] with ω hω
    have h2 : (X 0 ω).1 - θ - ∑ k, (X 0 ω).2 k * b k = 0 := by simpa using hω
    linarith
  refine ⟨b, √(∫ ω, ((X 0 ω).1 - θ - ∑ k, (X 0 ω).2 k * b k) ^ 2 ∂μ), l, L, ?_⟩
  rw [← hθ]
  refine ⟨hX, hind, hid, hmem, hθ.symm, hz, fun j => ?_, (Real.sq_sqrt hσ.le).symm,
    Real.sqrt_pos.2 hσ, hl, fun w => hq w ▸ hlow w, fun w => hq w ▸ hup w⟩
  have h1 : ∀ ω, (X 0 ω).2 j * ((X 0 ω).1 - θ - ∑ k, (X 0 ω).2 k * b k) = (X 0 ω).2 j * (X 0 ω).1 -
      (X 0 ω).2 j * θ - ∑ k, (X 0 ω).2 j * (X 0 ω).2 k * b k := fun ω => by
    rw [mul_sub, mul_sub, mul_sum]
    simp only [mul_assoc]
  have h2 : Integrable (fun ω => (X 0 ω).2 j * (X 0 ω).1) μ := (hzk j).integrable_mul hmem.fst
  have h3 : Integrable (fun ω => (X 0 ω).2 j * θ) μ :=
    ((hzk j).integrable one_le_two).mul_const θ
  have h4 : Integrable (fun ω => (X 0 ω).2 j * (X 0 ω).1 - (X 0 ω).2 j * θ) μ := h2.sub h3
  have h5 := fun k => (hzz j k).mul_const (b k)
  simp only [h1]
  rw [integral_sub h4 (integrable_finsetSum _ fun k _ => h5 k), integral_sub h2 h3,
    integral_mul_const, hz, zero_mul, sub_zero, integral_finsetSum _ fun k _ => h5 k, ← hb j,
    sub_eq_zero]
  exact sum_congr rfl fun k _ => by rw [integral_mul_const, hM]; rfl

end Telescopic
