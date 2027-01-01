import Telescopic.Meeting.Example
import Telescopic.Tuning.Floor
import Telescopic.Tuning.Share

/-!
# Examples for the results on tuning

The target here is the law on `[0, 1]` with the density `1 / 2 + u`. Against a uniform proposal its
weights have an effective share of `12 / 13`. Against a mixture of two uniform components, one on
each half, whose estimated masses are wrong, the weight floor keeps the meeting times geometric.
-/

namespace Telescopic.Example

open MeasureTheory ProbabilityTheory Set
open scoped ENNReal NNReal unitInterval

/-- The weight `1 / 2 + u` as a nonnegative real number. -/
noncomputable def tiltWeight (u : I) : ℝ≥0 := ⟨1 / 2 + u, by linarith [unitInterval.nonneg u]⟩

theorem integral_unitInterval (f : ℝ → ℝ) : ∫ u : I, f u = ∫ x in (0 : ℝ)..1, f x := by
  rw [intervalIntegral.integral_of_le zero_le_one, ← integral_Icc_eq_integral_Ioc]
  exact unitInterval.measurePreserving_subtypeVal.integral_comp
    unitInterval.measurableEmbedding_subtypeVal f

/-- An example for the effective share. Uniform draws on `[0, 1]` with the weights `1 / 2 + u` have
the effective share `12 / 13`. So the independence kernel with this proposal accepts at stationarity
with probability at least `1 - √(1 / 24)`, which is above 0.79. -/
theorem effectiveShare_tilt : effectiveShare volume tiltWeight = 12 / 13 ∧
    ENNReal.ofReal (1 - √(1 / 24)) ≤ stationaryAcceptance volume tiltWeight := by
  have hw : Measurable tiltWeight := by unfold tiltWeight; fun_prop
  have hmem : MemLp (fun u => (tiltWeight u : ℝ)) 2 (volume : Measure I) :=
    .of_bound (by fun_prop) (3 / 2) (ae_of_all _ fun u => by
      rw [Real.norm_of_nonneg (tiltWeight u).coe_nonneg]
      change 1 / 2 + (u : ℝ) ≤ 3 / 2
      linarith [unitInterval.le_one u])
  have h1 : ∫ u : I, (tiltWeight u : ℝ) = 1 := by
    refine (integral_unitInterval fun x => 1 / 2 + x).trans ?_
    rw [intervalIntegral.integral_add (by simp) (by simp), integral_id]
    norm_num
  have h2 : ∫ u : I, (tiltWeight u : ℝ) ^ 2 = 13 / 12 := by
    refine (integral_unitInterval fun x => (1 / 2 + x) ^ 2).trans ?_
    have : ∀ x : ℝ, (1 / 2 + x) ^ 2 = 1 / 4 + x + x ^ 2 := fun x => by ring
    simp_rw [this]
    have hi : ∀ f : ℝ → ℝ, Continuous f → IntervalIntegrable f volume 0 1 :=
      fun f hf => hf.intervalIntegrable _ _
    rw [intervalIntegral.integral_add (hi _ (by fun_prop)) (hi _ (by fun_prop)),
      intervalIntegral.integral_add (hi _ (by fun_prop)) (hi _ (by fun_prop)), integral_id,
      integral_pow]
    norm_num
  have hs : effectiveShare volume tiltWeight = 12 / 13 := by
    rw [effectiveShare, h1, h2]; norm_num
  refine ⟨hs, ?_⟩
  have h := (le_stationaryAcceptance hw hmem (by rw [h1]; exact one_pos)).2
  rw [hs] at h
  convert h using 4
  norm_num

/-- The middle of `[0, 1]`. -/
noncomputable def middle : I := ⟨1 / 2, by norm_num, by norm_num⟩

/-- The density of the uniform law on one half of `[0, 1]`: the lower half for `false`, and the
upper half for `true`. -/
noncomputable def half (j : Bool) : I → ℝ≥0∞ :=
  (if j then Ici middle else Iio middle).indicator fun _ => 2

/-- The estimated masses of the two halves, all on the lower one. The target has the mass `5 / 8` on
the upper one. -/
noncomputable def wrongMass (j : Bool) : ℝ≥0∞ := if j then 0 else 1

theorem measurable_half (j : Bool) : Measurable (half j) := by
  cases j
  · exact measurable_const.indicator measurableSet_Iio
  · exact measurable_const.indicator measurableSet_Ici

theorem sum_half (u : I) : ∑ j, half j u = 2 := by
  by_cases h : u < middle
  · simp [half, h]
  · simp [half, h, not_lt.1 h]

theorem lintegral_half (j : Bool) : ∫⁻ u, half j u = 1 := by
  have h : ∀ a : ℝ, a = 1 / 2 → (2 : ℝ≥0∞) * ENNReal.ofReal a = 1 := by
    rintro a rfl
    rw [one_div, ENNReal.ofReal_inv_of_pos two_pos, ENNReal.ofReal_ofNat]
    exact ENNReal.mul_inv_cancel (by simp) (by simp)
  cases j
  · refine (lintegral_indicator_const measurableSet_Iio 2).trans ?_
    rw [unitInterval.volume_Iio]
    exact h _ rfl
  · refine (lintegral_indicator_const measurableSet_Ici 2).trans ?_
    rw [unitInterval.volume_Ici]
    exact h _ (by norm_num [middle])

/-- The mixture of the two halves with the weight floor `1 / 10` and the wrong estimated masses. It
gives the upper half the weight `1 / 20`. -/
noncomputable def flooredMixture (u : I) : ℝ≥0∞ :=
  ∑ j, floorWeight (1 / 10) wrongMass j * half j u

instance : IsProbabilityMeasure ((volume : Measure I).withDensity flooredMixture) :=
  isProbabilityMeasure_mixture (sum_floorWeight (by norm_num) (by simp [wrongMass]))
    measurable_half lintegral_half

/-- The importance weight of the target `1 / 2 + u` over the mixture. -/
noncomputable def flooredWeight (u : I) : ℝ≥0∞ := tilt u / flooredMixture u

theorem three_halves : (3 / 2 : ℝ≥0∞) = 3 / 4 * 2 := by
  refine (ENNReal.toReal_eq_toReal_iff' (by finiteness) (by finiteness)).1 ?_
  simp only [ENNReal.toReal_div, ENNReal.toReal_mul, ENNReal.toReal_ofNat]
  norm_num

theorem floored_rate : (1 : ℝ≥0∞) - 1 / 10 / (3 / 4 * 2) = 14 / 15 := by
  have h : (1 / 10 / (3 / 4 * 2) : ℝ≥0∞) = 1 / 15 := by
    rw [← three_halves]
    refine (ENNReal.toReal_eq_toReal_iff' (ENNReal.div_ne_top (by finiteness) (by simp))
      (by finiteness)).1 ?_
    simp only [ENNReal.toReal_div, ENNReal.toReal_ofNat, ENNReal.toReal_one]
    norm_num
  rw [h]
  refine ENNReal.sub_eq_of_eq_add (by finiteness) ?_
  rw [← ENNReal.add_div, show (14 : ℝ≥0∞) + 1 = 15 by norm_num,
    ENNReal.div_self (by simp) (by simp)]

/-- An example for the weight floor. The target has the density `1 / 2 + u`, and the proposal is the
mixture `flooredMixture`, whose estimated masses are wrong. For every start and every lag there is a
replicate with a shared proposal and uniform, and its pair has not met `n` steps after the lag with
probability at most `(14 / 15) ^ n`. -/
theorem exists_floored (π₀ : Measure I) [IsProbabilityMeasure π₀] (L : ℕ) :
    ∃ μ : Measure (ℕ → I × I),
      IsReplicate (independence (volume.withDensity flooredMixture) fun e =>
          flooredWeight e.2 / flooredWeight e.1)
        (sharedIndependence (volume.withDensity flooredMixture) fun e =>
          flooredWeight e.2 / flooredWeight e.1) π₀ L μ (fun t ω => ω t) ∧
      ∀ n : ℕ, μ {ω | ((n + L : ℕ) : ℕ∞) < meetingTime L (fun t (ω : ℕ → I × I) => ω t) ω} ≤
        (14 / 15) ^ n := by
  have hr : Measurable fun e : I × I => flooredWeight e.2 / flooredWeight e.1 := by
    have h1 := measurable_tilt
    have h2 := measurable_half
    unfold flooredWeight flooredMixture
    fun_prop
  have := isMarkovKernel_independence (ν := volume.withDensity flooredMixture) hr
  have := isMarkovKernel_sharedIndependence (ν := volume.withDensity flooredMixture) hr
  obtain ⟨μ, hW, -, -⟩ := exists_isReplicate
    (independence (volume.withDensity flooredMixture) fun e =>
      flooredWeight e.2 / flooredWeight e.1)
    (sharedIndependence (volume.withDensity flooredMixture) fun e =>
      flooredWeight e.2 / flooredWeight e.1) π₀ L
  refine ⟨μ, hW, fun n => ?_⟩
  have h := floor_tail_le (ν := volume.withDensity flooredMixture) (φ := 1 / 10) (M := 3 / 4)
    (by simp) (by simp)
    (le_floorWeight (1 / 10) wrongMass) measurable_half measurable_tilt lintegral_tilt
    (fun u => by rw [sum_half, ← three_halves]; exact tilt_le u) rfl rfl hW n
  rwa [Fintype.card_bool, Nat.cast_ofNat, floored_rate] at h

end Telescopic.Example
