import Mathlib.MeasureTheory.Constructions.UnitInterval

/-!
# Tests against a uniform draw

The kernels and the couplings accept a draw when a uniform number `u` is below a threshold. This
file gives the probability of such a test, and the mean of a value that depends on `u` through the
test. The uniform numbers are on the closed interval `[0, 1]`.
-/

namespace Telescopic

open MeasureTheory Set unitInterval
open scoped ENNReal NNReal

/-- A uniform number is below `a` with probability `min(1, a)`. -/
theorem volume_lt (a : ℝ≥0∞) : volume {u : I | ENNReal.ofReal u < a} = min 1 a := by
  obtain h | h := lt_or_ge 1 a
  · rw [min_eq_left h.le, eq_univ_of_forall (s := {u : I | ENNReal.ofReal u < a}) fun u =>
      (ENNReal.ofReal_le_one.2 (le_one u)).trans_lt h, measure_univ]
  · lift a to ℝ≥0 using ne_top_of_le_ne_top ENNReal.one_ne_top h
    have ha : (a : ℝ) ≤ 1 := by exact_mod_cast h
    rw [min_eq_right h, ← ENNReal.ofReal_coe_nnreal]
    refine .trans (congrArg _ ?_) (volume_Iio ⟨a, a.coe_nonneg, ha⟩)
    ext u
    exact ENNReal.ofReal_lt_ofReal_iff_of_nonneg (nonneg u)

theorem lintegral_uniform {a b c : ℝ≥0∞} {f : I → ℝ≥0∞}
    (hb : ∀ u : I, ENNReal.ofReal u < a → f u = b)
    (hc : ∀ u : I, ¬ENNReal.ofReal u < a → f u = c) :
    ∫⁻ u, f u = min 1 a * b + (1 - min 1 a) * c := by
  have hm : MeasurableSet {u : I | ENNReal.ofReal u < a} :=
    measurableSet_lt (by fun_prop) measurable_const
  rw [← lintegral_add_compl _ hm, setLIntegral_congr_fun hm hb, setLIntegral_congr_fun hm.compl hc,
    setLIntegral_const, setLIntegral_const, prob_compl_eq_one_sub hm, volume_lt, mul_comm b,
    mul_comm c]

@[fun_prop]
theorem measurable_toNNReal : Measurable (toNNReal : I → ℝ≥0) := toNNReal_continuous.measurable

theorem ofReal_uniform (u : I) : ENNReal.ofReal u = toNNReal u :=
  congrArg _ (Real.toNNReal_of_nonneg (nonneg u))

theorem mul_volume_lt (a b : ℝ≥0) :
    (a : ℝ≥0∞) * volume {u : I | toNNReal u * a < b} = (min a b : ℝ≥0) := by
  rcases eq_or_ne a 0 with rfl | ha
  · simp
  have (u : I) : toNNReal u * a < b ↔ ENNReal.ofReal u < (b / a : ℝ≥0) := by
    rw [ofReal_uniform, ENNReal.coe_lt_coe, lt_div_iff₀ (pos_iff_ne_zero.2 ha)]
  simp_rw [this, volume_lt, mul_min, ← ENNReal.coe_mul, mul_div_cancel₀ b ha]
  simp

theorem mul_volume_le (a b : ℝ≥0) :
    (a : ℝ≥0∞) * volume {u : I | toNNReal u * a ≤ b} = (min a b : ℝ≥0) := by
  rcases eq_or_ne a 0 with rfl | ha
  · simp
  rw [← mul_volume_lt]
  congr 1
  have h0 : volume {u : I | toNNReal u * a = b} = 0 :=
    Subsingleton.measure_zero (fun u hu v hv => Subtype.ext <| congrArg NNReal.toReal <|
      show toNNReal u = toNNReal v from mul_right_cancel₀ ha (Eq.trans hu (Eq.symm hv))) _
  refine measure_congr ?_
  filter_upwards [measure_eq_zero_iff_ae_notMem.1 h0] with u hu
  exact ⟨fun h => lt_of_le_of_ne h hu, le_of_lt⟩

end Telescopic
