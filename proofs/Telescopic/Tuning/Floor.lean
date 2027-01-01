import Telescopic.Meeting.Floor

/-!
# The weight floor of a mixture proposal

`MixtureStudentT.from_modes` builds a proposal with one component for each of `J` modes. It gives
each component an estimate of the mass of its mode, blended with equal weights: a share `φ` of the
proposal is spread evenly, so every component keeps a weight of at least `φ / J`. This file shows
what the floor gives when the estimates are wrong. If the target's density is at most `M` times the
sum of the densities of the components, the importance weights are at most `M J / φ`, and two chains
with a shared proposal meet at a geometric rate that depends on `M`, `J` and `φ` alone.

Whether such an `M` exists depends on the components. They must cover every region that holds mass
of the target, with tails at least as heavy as its own. The floor does nothing for a mode that is
not in the list.

The automatic mode mixes this kernel with another one. The rate here is that of the independence
kernel alone. `mul_le_mixture` in `Meeting/Floor.lean` gives the least probability of a meeting for
a mixture.

Code: `MixtureStudentT.from_modes` and its `weight_floor` in
`src/telescopic/kernels/independence.py`, `WEIGHT_FLOOR` in `src/telescopic/_strategies.py`.
-/

namespace Telescopic

open MeasureTheory ProbabilityTheory
open scoped ENNReal

variable {J X Ω : Type*} [Fintype J] [MeasurableSpace X] [MeasurableSpace Ω]

/-- The weight of the component `j`: a share `1 - φ` of its estimated mass `z j`, and an equal part
of the share `φ`. -/
noncomputable def floorWeight (φ : ℝ≥0∞) (z : J → ℝ≥0∞) (j : J) : ℝ≥0∞ :=
  (1 - φ) * z j + φ / Fintype.card J

theorem le_floorWeight (φ : ℝ≥0∞) (z : J → ℝ≥0∞) (j : J) :
    φ / Fintype.card J ≤ floorWeight φ z j := le_add_self

/-- The weights add up to 1 when the estimated masses do and `φ ≤ 1`. -/
theorem sum_floorWeight [Nonempty J] {φ : ℝ≥0∞} (hφ : φ ≤ 1) {z : J → ℝ≥0∞} (hz : ∑ j, z j = 1) :
    ∑ j, floorWeight φ z j = 1 := by
  simp only [floorWeight]
  rw [Finset.sum_add_distrib, ← Finset.mul_sum, hz, mul_one, Finset.sum_const, Finset.card_univ,
    nsmul_eq_mul, ENNReal.mul_div_cancel (by simp) (by simp), tsub_add_cancel_of_le hφ]

theorem isProbabilityMeasure_mixture {lam : Measure X} {b : J → ℝ≥0∞} (hb : ∑ j, b j = 1)
    {q : J → X → ℝ≥0∞} (hq : ∀ j, Measurable (q j)) (hq1 : ∀ j, ∫⁻ x, q j x ∂lam = 1) :
    IsProbabilityMeasure (lam.withDensity fun x => ∑ j, b j * q j x) := ⟨by
  rw [withDensity_apply _ .univ, Measure.restrict_univ,
    lintegral_finsetSum _ fun j _ => (hq j).const_mul _]
  simp_rw [fun j => lintegral_const_mul (μ := lam) (b j) (hq j), hq1, mul_one, hb]⟩

omit [MeasurableSpace X] in
/-- **The floor bounds the importance weights.** Let the density `f` of the target be at most `M`
times the sum of the densities `q j` of the `J` components, and let the mixture give each component
a weight `b j` of at least `φ / J`, with `0 < φ < ∞`. Then the importance weight of the target over
the mixture is at most `M J / φ` everywhere, whatever the weights are beyond the floor. -/
theorem weight_le_of_floor {φ M : ℝ≥0∞} (hφ : φ ≠ 0) (hφ' : φ ≠ ∞) {b : J → ℝ≥0∞}
    (hb : ∀ j, φ / Fintype.card J ≤ b j) {q : J → X → ℝ≥0∞} {f : X → ℝ≥0∞}
    (hf : ∀ x, f x ≤ M * ∑ j, q j x) (x : X) :
    f x / ∑ j, b j * q j x ≤ M * Fintype.card J / φ := by
  refine ENNReal.div_le_of_le_mul ((hf x).trans ?_)
  have h : ∑ j, q j x ≤ Fintype.card J / φ * ∑ j, b j * q j x := by
    rw [Finset.mul_sum]
    refine Finset.sum_le_sum fun j _ => ?_
    have hJ : (Fintype.card J : ℝ≥0∞) ≠ 0 := by
      have : Nonempty J := ⟨j⟩
      simp
    calc q j x = Fintype.card J / φ * (φ / Fintype.card J) * q j x := by
          have h := ENNReal.inv_mul_cancel (ENNReal.div_ne_zero.2 ⟨hφ, by simp⟩ :
            φ / (Fintype.card J : ℝ≥0∞) ≠ 0) (ENNReal.div_ne_top hφ' hJ)
          rw [ENNReal.inv_div (by simp) (Or.inl hJ)] at h
          rw [h, one_mul]
      _ ≤ Fintype.card J / φ * b j * q j x := by gcongr; exact hb j
      _ = Fintype.card J / φ * (b j * q j x) := mul_assoc _ _ _
  calc M * ∑ j, q j x ≤ M * (Fintype.card J / φ * ∑ j, b j * q j x) := by gcongr
    _ = M * Fintype.card J / φ * ∑ j, b j * q j x := by rw [← mul_assoc, mul_div_assoc]

/-- **The floor gives a geometric tail.** Let the target have the normalized density `f` with
respect to `lam`, at most `M` times the sum of the densities of the `J` components, and let the
proposal `ν` be their mixture with weights of at least `φ / J`. For the independence kernel with
this proposal and chains that share the proposal and the uniform, a pair has not met `n` steps
after the lag with probability at most `(1 - φ / (M J)) ^ n`. -/
theorem floor_tail_le [MeasurableEq X] {lam : Measure X} {φ M : ℝ≥0∞} (hφ : φ ≠ 0) (hφ' : φ ≠ ∞)
    {b : J → ℝ≥0∞} (hb : ∀ j, φ / Fintype.card J ≤ b j) {q : J → X → ℝ≥0∞}
    (hq : ∀ j, Measurable (q j)) {f : X → ℝ≥0∞} (hfm : Measurable f) (hf1 : ∫⁻ x, f x ∂lam = 1)
    (hf : ∀ x, f x ≤ M * ∑ j, q j x) {ν : Measure X} [IsProbabilityMeasure ν]
    (hν : ν = lam.withDensity fun x => ∑ j, b j * q j x) {π₀ : Measure X} [IsProbabilityMeasure π₀]
    {L : ℕ} {μ : Measure Ω} {W : ℕ → Ω → X × X} {w : X → ℝ≥0∞}
    (hw : w = fun x => f x / ∑ j, b j * q j x)
    (hW : IsReplicate (independence ν fun e => w e.2 / w e.1)
      (sharedIndependence ν fun e => w e.2 / w e.1) π₀ L μ W) (n : ℕ) :
    μ {ω | ((n + L : ℕ) : ℕ∞) < meetingTime L W ω} ≤ (1 - φ / (M * Fintype.card J)) ^ n := by
  have hmix : Measurable fun x => ∑ j, b j * q j x := by fun_prop
  have hwm : Measurable w := hw ▸ hfm.div hmix
  have hmean : ∫⁻ x, w x ∂ν = 1 := by
    have hfin : ∀ᵐ x ∂lam, ∑ j, b j * q j x < ∞ := ae_lt_top hmix (by
      have := measure_univ (μ := ν)
      rw [hν, withDensity_apply _ .univ, Measure.restrict_univ] at this
      rw [this]; exact ENNReal.one_ne_top)
    rw [hν, lintegral_withDensity_eq_lintegral_mul _ hmix hwm, ← hf1]
    refine lintegral_congr_ae (hfin.mono fun x hx => ?_)
    rw [Pi.mul_apply, hw]
    by_cases h0 : ∑ j, b j * q j x = 0
    · have h1 : ∑ j, q j x = 0 := by
        rw [Finset.sum_eq_zero_iff] at h0 ⊢
        intro j hj
        refine (mul_eq_zero.1 (h0 j hj)).resolve_left fun hbj => ?_
        have := hb j
        rw [hbj, nonpos_iff_eq_zero, ENNReal.div_eq_zero_iff] at this
        exact this.elim hφ (by simp)
      have h2 : f x = 0 := by simpa [h1] using hf x
      simp [h0, h2]
    · exact ENNReal.mul_div_cancel h0 hx.ne
  have hle : ∀ x, w x ≤ M * Fintype.card J / φ := fun x => by
    rw [hw]
    exact weight_le_of_floor hφ hφ' hb hf x
  have h := independence_tail_le hwm hle hW n
  refine h.trans_eq ?_
  rw [hmean, one_div, ENNReal.inv_div (Or.inl hφ') (Or.inl hφ)]

end Telescopic
