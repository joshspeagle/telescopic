import Telescopic.Kernels.Overlap
import Telescopic.Kernels.Uniform

/-!
# The maximal coupling of two discrete distributions

Two indices in `{0, …, K - 1}` are drawn from three uniforms. With probability `α = ∑ min (p, q)`
both are one draw from the normalized overlap, and otherwise they are independent draws from the
normalized residuals. This file proves that each index is drawn by inversion with the intended
probabilities, that the two indices have the probabilities `p` and `q`, and that they are equal with
probability `α`, the largest possible.

The weights `p` and `q` sum to 1. The file leaves out the normalization of log-probabilities by
`softmax` and floating-point arithmetic. Uniforms are on the closed interval `[0, 1]`, where the
code's exclude 1, which has probability 0.

Code: `discrete_maximal` and `_categorical` in `src/telescopic/couplings.py`.
-/

namespace Telescopic

open MeasureTheory Set unitInterval
open scoped ENNReal NNReal

variable {K : ℕ} [NeZero K]

/-! ### Inversion -/

/-- A draw by inversion from the weights `w`, which need not sum to 1: the number of indices whose
cumulative weight is at most `u` times the total, cut off at `K - 1`. For `u < 1` and a positive
total this is the first index whose cumulative weight exceeds `u` times the total. -/
noncomputable def categorical (w : Fin K → ℝ≥0) (u : I) : Fin K :=
  ⟨min (Finset.card {k | ∑ i ∈ Finset.Iic k, w i ≤ toNNReal u * ∑ i, w i}) (K - 1), by
    have := NeZero.pos K; omega⟩

@[fun_prop]
theorem measurable_categorical (w : Fin K → ℝ≥0) : Measurable (categorical w) := by
  have hc : Measurable fun u : I =>
      Finset.card {k : Fin K | ∑ i ∈ Finset.Iic k, w i ≤ toNNReal u * ∑ i, w i} := by
    simp_rw [Finset.card_filter]
    exact Finset.measurable_sum _ fun k _ =>
      .ite (measurableSet_le (by fun_prop) (by fun_prop)) measurable_const measurable_const
  exact (measurable_of_countable fun n : ℕ => (⟨min n (K - 1), by
    have := NeZero.pos K; omega⟩ : Fin K)).comp hc

theorem categorical_eq_of_mem {w : Fin K → ℝ≥0} {u : I} {k : Fin K}
    (h₁ : ∑ i ∈ Finset.Iio k, w i ≤ toNNReal u * ∑ i, w i)
    (h₂ : toNNReal u * ∑ i, w i < ∑ i ∈ Finset.Iic k, w i) : categorical w u = k := by
  have : ({j | ∑ i ∈ Finset.Iic j, w i ≤ toNNReal u * ∑ i, w i} : Finset (Fin K)) =
      Finset.Iio k := by
    ext j
    simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_Iio]
    refine ⟨fun hj => not_le.1 fun hkj => ?_, fun hj => le_trans ?_ h₁⟩
    · exact absurd (h₂.trans_le (Finset.sum_le_sum_of_subset (Finset.Iic_subset_Iic.2 hkj)))
        (not_lt.2 hj)
    · exact Finset.sum_le_sum_of_subset fun i hi =>
        Finset.mem_Iio.2 ((Finset.mem_Iic.1 hi).trans_lt hj)
  ext
  simp only [categorical, this, Fin.card_Iio]
  omega

/-- For `u` times the total below the total, inversion returns the first index whose cumulative
weight exceeds `u` times the total. -/
theorem categorical_eq_iff {w : Fin K → ℝ≥0} {u : I}
    (hu : toNNReal u * ∑ i, w i < ∑ i, w i) (k : Fin K) :
    categorical w u = k ↔ ∑ i ∈ Finset.Iio k, w i ≤ toNNReal u * ∑ i, w i ∧
      toNNReal u * ∑ i, w i < ∑ i ∈ Finset.Iic k, w i := by
  refine ⟨?_, fun h => categorical_eq_of_mem h.1 h.2⟩
  obtain ⟨j, hj, hmin⟩ := wellFounded_lt.has_min
    {j | toNNReal u * ∑ i, w i < ∑ i ∈ Finset.Iic j, w i} ⟨⊤, by simpa using hu⟩
  have hle : ∑ i ∈ Finset.Iio j, w i ≤ toNNReal u * ∑ i, w i := by
    rcases (Finset.Iio j).eq_empty_or_nonempty with h | h
    · simp [h]
    · refine le_trans (Finset.sum_le_sum_of_subset fun i hi => ?_)
        (not_lt.1 fun h' => hmin _ h' (Finset.mem_Iio.1 ((Finset.Iio j).max'_mem h)))
      exact Finset.mem_Iic.2 (Finset.le_max' _ i hi)
  rintro rfl
  rw [categorical_eq_of_mem hle hj]
  exact ⟨hle, hj⟩

/-- **Inversion has the intended law:** the total weight times the probability of the index `k` is
the weight of `k`. For a positive total the probability is `w k / ∑ w`. -/
theorem mul_volume_categorical (w : Fin K → ℝ≥0) (k : Fin K) :
    ((∑ i, w i : ℝ≥0) : ℝ≥0∞) * volume {u | categorical w u = k} = w k := by
  rcases eq_or_ne (∑ i, w i) 0 with h0 | h0
  · simp [h0, Finset.sum_eq_zero_iff.1 h0 k (Finset.mem_univ k)]
  have hlt (b : ℝ≥0) : MeasurableSet {u : I | toNNReal u * ∑ i, w i < b} :=
    measurableSet_lt (by fun_prop) (by fun_prop)
  have hae : volume {u | categorical w u = k} =
      volume ({u : I | toNNReal u * ∑ i, w i < ∑ i ∈ Finset.Iic k, w i} \
        {u : I | toNNReal u * ∑ i, w i < ∑ i ∈ Finset.Iio k, w i}) := by
    refine measure_congr ?_
    filter_upwards [measure_eq_zero_iff_ae_notMem.1 (measure_singleton (1 : I))] with u hu
    have hu' : toNNReal u < 1 := by
      have : u < 1 := lt_of_le_of_ne le_one' hu
      exact_mod_cast this
    have := categorical_eq_iff (mul_lt_of_lt_one_left (pos_iff_ne_zero.2 h0) hu') k
    exact this.trans ⟨fun h => ⟨h.2, not_lt.2 h.1⟩, fun h => ⟨not_lt.1 h.2, h.1⟩⟩
  have hsum : ∑ i ∈ Finset.Iic k, w i = w k + ∑ i ∈ Finset.Iio k, w i := by
    rw [← Finset.insert_Iio, Finset.sum_insert (by simp)]
  have hsub : ∑ i ∈ Finset.Iio k, w i ≤ ∑ i ∈ Finset.Iic k, w i := hsum ▸ le_add_self
  have htot : ∑ i ∈ Finset.Iic k, w i ≤ ∑ i, w i :=
    Finset.sum_le_sum_of_subset (Finset.subset_univ _)
  rw [hae, measure_sdiff (fun u hu => lt_of_lt_of_le hu hsub) (hlt _).nullMeasurableSet
      (measure_ne_top _ _), ENNReal.mul_sub (fun _ _ => ENNReal.coe_ne_top), mul_volume_lt,
    mul_volume_lt, min_eq_right htot, min_eq_right (hsub.trans htot), ← ENNReal.coe_sub, hsum,
    add_tsub_cancel_right]

/-! ### The coupling -/

/-- The two indices from the three uniforms `u`. When the first uniform is below
`α = ∑ min (p, q)`, both are the same draw from the weights `min (p, q)`. Otherwise the first is a
draw from the weights `p - min (p, q)` and the second a draw from `q - min (p, q)`, each by its own
uniform. -/
noncomputable def discretePair (p q : Fin K → ℝ≥0) (u : I × I × I) : Fin K × Fin K :=
  if toNNReal u.1 < ∑ k, min (p k) (q k) then
    (categorical (fun k => min (p k) (q k)) u.2.1, categorical (fun k => min (p k) (q k)) u.2.1)
  else (categorical (fun k => p k - min (p k) (q k)) u.2.1,
    categorical (fun k => q k - min (p k) (q k)) u.2.2)

/-- The joint law of the two indices, for three independent uniforms on `[0, 1]`. -/
noncomputable def discreteCoupling (p q : Fin K → ℝ≥0) : Measure (Fin K × Fin K) :=
  volume.map (discretePair p q)

theorem measurable_discretePair (p q : Fin K → ℝ≥0) : Measurable (discretePair p q) :=
  .ite (measurableSet_lt (by fun_prop) (by fun_prop)) (by fun_prop) (by fun_prop)

section Coupling

variable {p q : Fin K → ℝ≥0}

theorem discreteCoupling_apply (hα : ∑ k, min (p k) (q k) ≤ 1) (s : Set (Fin K × Fin K)) :
    discreteCoupling p q s = (∑ k, min (p k) (q k) : ℝ≥0) *
      volume {v : I × I | (categorical (fun k => min (p k) (q k)) v.1,
        categorical (fun k => min (p k) (q k)) v.1) ∈ s} +
      (1 - (∑ k, min (p k) (q k) : ℝ≥0)) *
        volume {v : I × I | (categorical (fun k => p k - min (p k) (q k)) v.1,
          categorical (fun k => q k - min (p k) (q k)) v.2) ∈ s} := by
  have hs := measurable_discretePair p q (MeasurableSet.of_discrete (s := s))
  rw [discreteCoupling, Measure.map_apply (measurable_discretePair p q) .of_discrete,
    Measure.volume_eq_prod, Measure.prod_apply hs]
  refine (lintegral_uniform (a := (∑ k, min (p k) (q k) : ℝ≥0)) (fun u hu => ?_)
    fun u hu => ?_).trans (by rw [min_eq_right (ENNReal.coe_le_one_iff.2 hα)])
  all_goals
    rw [ofReal_uniform, ENNReal.coe_lt_coe] at hu
    simp [discretePair, hu, preimage]

theorem mul_volume_add {r w : Fin K → ℝ≥0} (hr : ∑ k, r k = 1) (h : ∀ k, w k ≤ r k) (k : Fin K) :
    (∑ k, w k : ℝ≥0) * volume {u | categorical w u = k} + (1 - (∑ k, w k : ℝ≥0)) *
      volume {u | categorical (fun k => r k - w k) u = k} = r k := by
  rw [← ENNReal.coe_one, ← ENNReal.coe_sub, ← hr, ← Finset.sum_tsub_distrib _ fun k _ => h k,
    mul_volume_categorical, mul_volume_categorical, ← ENNReal.coe_add, add_tsub_cancel_of_le (h k)]

theorem nullMeasurableSet_categorical (w : Fin K → ℝ≥0) (k : Fin K) :
    NullMeasurableSet {u | categorical w u = k} :=
  (measurable_categorical w (measurableSet_singleton k)).nullMeasurableSet

/-- The first index is `k` with probability `p k`. -/
theorem discreteCoupling_fst (hp : ∑ k, p k = 1) (k : Fin K) :
    discreteCoupling p q {z | z.1 = k} = p k := by
  rw [discreteCoupling_apply (hp ▸ Finset.sum_le_sum fun _ _ => min_le_left _ _),
    ← mul_volume_add hp (fun k => min_le_left (p k) (q k)) k]
  exact congrArg₂ (_ * · + _ * ·)
    (measurePreserving_fst.measure_preimage (nullMeasurableSet_categorical _ k))
    (measurePreserving_fst.measure_preimage (nullMeasurableSet_categorical _ k))

/-- The second index is `k` with probability `q k`. -/
theorem discreteCoupling_snd (hq : ∑ k, q k = 1) (k : Fin K) :
    discreteCoupling p q {z | z.2 = k} = q k := by
  rw [discreteCoupling_apply (hq ▸ Finset.sum_le_sum fun _ _ => min_le_right _ _),
    ← mul_volume_add hq (fun k => min_le_right (p k) (q k)) k]
  exact congrArg₂ (_ * · + _ * ·)
    (measurePreserving_fst.measure_preimage (nullMeasurableSet_categorical _ k))
    (measurePreserving_snd.measure_preimage (nullMeasurableSet_categorical _ k))

theorem discreteCoupling_map_fst (hp : ∑ k, p k = 1) :
    (discreteCoupling p q).map Prod.fst = Measure.count.withDensity fun k => (p k : ℝ≥0∞) := by
  refine Measure.ext_of_singleton fun k => ?_
  rw [Measure.map_apply measurable_fst (measurableSet_singleton k), withDensity_apply _ (by simp)]
  exact (discreteCoupling_fst hp k).trans (by simp)

theorem discreteCoupling_map_snd (hq : ∑ k, q k = 1) :
    (discreteCoupling p q).map Prod.snd = Measure.count.withDensity fun k => (q k : ℝ≥0∞) := by
  refine Measure.ext_of_singleton fun k => ?_
  rw [Measure.map_apply measurable_snd (measurableSet_singleton k), withDensity_apply _ (by simp)]
  exact (discreteCoupling_snd hq k).trans (by simp)

omit [NeZero K] in
theorem overlap_count (p q : Fin K → ℝ≥0) :
    overlap (Measure.count.withDensity fun k => (p k : ℝ≥0∞))
      (Measure.count.withDensity fun k => (q k : ℝ≥0∞)) = (∑ k, min (p k) (q k) : ℝ≥0) := by
  rw [overlap_withDensity _ (by fun_prop) (by fun_prop), lintegral_count, tsum_fintype]
  push_cast
  rfl

/-- **The meeting probability:** the two indices are equal with probability
`α = ∑ min (p, q)`. -/
theorem discreteCoupling_eq (hp : ∑ k, p k = 1) (hq : ∑ k, q k = 1) :
    discreteCoupling p q {z | z.1 = z.2} = (∑ k, min (p k) (q k) : ℝ≥0) := by
  refine le_antisymm ?_ ?_
  · rw [← overlap_count, ← discreteCoupling_map_fst (q := q) hp,
      ← discreteCoupling_map_snd (p := p) hq]
    exact measure_eq_le_overlap _
  · rw [discreteCoupling_apply (hp ▸ Finset.sum_le_sum fun _ _ => min_le_left _ _)]
    simp

/-- **The coupling is maximal:** the probability that the two indices are equal is the overlap of
their laws, so by `IsMaximal.measure_eq_le` no other coupling of these laws has a larger one. -/
theorem isMaximal_discreteCoupling (hp : ∑ k, p k = 1) (hq : ∑ k, q k = 1) :
    IsMaximal (discreteCoupling p q) := by
  rw [IsMaximal, discreteCoupling_eq hp hq, discreteCoupling_map_fst hp,
    discreteCoupling_map_snd hq, overlap_count]

end Coupling

end Telescopic
