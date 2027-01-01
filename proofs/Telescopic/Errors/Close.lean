import Telescopic.Errors.Interval
import Mathlib.MeasureTheory.Integral.Indicator

/-!
# Coverage of an estimate that is close to a mean of independent values

The adjusted values of cross-fitting depend on each other through the weights. This file reduces
them to independent values. Let `v_r` be independent values with the same law and a finite, positive
variance. Let an estimate differ from the mean of the `v_r` by less than the order `1 / √R`, and let
its standard error be that of numbers `p_r` whose average squared distance from the `v_r` tends
to 0. Then the interval of the estimate covers the mean of `v` with the probability of the normal
interval in the limit.

`Adjusted.lean` checks the two conditions for the control variates.

Code: `_adjusted` and `_with_errors` in `src/telescopic/control_variates.py`.
-/

namespace Telescopic

open MeasureTheory ProbabilityTheory Filter Finset
open scoped Topology Function

variable {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]

/-- **A bound in the mean and a vanishing factor.** Let the nonnegative quantities `U R` have means
of at most `C`. Suppose that for every `δ > 0`, with probability 1, `|T R| ≤ δ U R` from some `R`
on. Then `T R` tends to 0 in probability. -/
theorem tendstoInMeasure_zero_of_abs_le {T U : ℕ → Ω → ℝ} (hT : ∀ R, Measurable (T R))
    (hU : ∀ R, Measurable (U R)) (hU0 : ∀ R ω, 0 ≤ U R ω) (hUi : ∀ R, Integrable (U R) μ) {C : ℝ}
    (hC : ∀ R, ∫ ω, U R ω ∂μ ≤ C) (h : ∀ δ > 0, ∀ᵐ ω ∂μ, ∀ᶠ R in atTop, |T R ω| ≤ δ * U R ω) :
    TendstoInMeasure μ T atTop fun _ => 0 := by
  rw [tendstoInMeasure_iff_measureReal_norm]
  intro η hη
  have hC0 : 0 ≤ C := (integral_nonneg (hU0 0)).trans (hC 0)
  refine tendsto_order.2 ⟨fun _ h => .of_forall fun _ => h.trans_le measureReal_nonneg,
    fun κ hκ => ?_⟩
  obtain ⟨δ, hδ⟩ : ∃ δ, δ = κ * η / (2 * (C + 1)) := ⟨_, rfl⟩
  have hδ0 : 0 < δ := by rw [hδ]; positivity
  have h1 : Tendsto (fun R => μ.real {ω | δ * U R ω < |T R ω|}) atTop (𝓝 0) := by
    have h2 := tendsto_measure_of_ae_tendsto_indicator_of_isFiniteMeasure (μ := μ) atTop
      MeasurableSet.empty
      (fun R => measurableSet_lt ((hU R).const_mul δ) (continuous_abs.measurable.comp (hT R))) (by
        filter_upwards [h δ hδ0] with ω hω
        filter_upwards [hω] with R hR
        simpa using hR)
    simpa [Function.comp_def, measureReal_def] using
      (ENNReal.tendsto_toReal (measure_ne_top _ _)).comp h2
  filter_upwards [h1.eventually_lt_const (half_pos hκ)] with R hR
  have h3 := mul_meas_ge_le_integral_of_nonneg (ae_of_all _ (hU0 R)) (hUi R) (η / δ)
  have h4 : {ω | η ≤ ‖T R ω - 0‖} ⊆ {ω | δ * U R ω < |T R ω|} ∪ {ω | η / δ ≤ U R ω} := by
    intro ω hω
    rw [Set.mem_ofPred_eq, sub_zero, Real.norm_eq_abs] at hω
    rcases lt_or_ge (δ * U R ω) |T R ω| with h5 | h5
    · exact Or.inl h5
    · refine Or.inr ?_
      rw [Set.mem_ofPred_eq, div_le_iff₀ hδ0]
      linarith
  have h5 : μ.real {ω | η / δ ≤ U R ω} ≤ κ / 2 := by
    rw [show η / δ = 2 * (C + 1) / κ by rw [hδ]; field_simp] at h3 ⊢
    refine le_of_mul_le_mul_left ((h3.trans (hC R)).trans ?_) (by positivity)
    field_simp
    linarith
  linarith [(measureReal_mono (μ := μ) h4).trans (measureReal_union_le _ _)]

/-! ### Two sets of values that are close have close standard errors -/

theorem abs_sqrt_spread_sub_le {I : Type*} [Fintype I] (x y : I → ℝ) :
    |√(spread x) - √(spread y)| ≤ √(∑ r, (x r - y r) ^ 2) := by
  have h1 : spread (fun r => x r - y r) = ∑ r, (x r - mean x - (y r - mean y)) ^ 2 := by
    have h : mean (fun r => x r - y r) = mean x - mean y := by
      simp [mean, sum_sub_distrib, sub_div]
    exact sum_congr rfl fun r _ => by rw [h]; ring
  have h2 := spread_eq (fun r => x r - y r) 0
  simp only [sub_zero] at h2
  have h3 := abs_norm_sub_norm_le (WithLp.toLp 2 fun r => x r - mean x)
    (WithLp.toLp 2 fun r => y r - mean y)
  simp only [EuclideanSpace.norm_eq, PiLp.sub_apply, Real.norm_eq_abs, sq_abs, ← h1] at h3
  exact h3.trans (Real.sqrt_le_sqrt (h2.trans_le (sub_le_self _ (by positivity))))

theorem abs_sqrt_sampleVariance_sub_le {I : Type*} [Fintype I] (hI : 2 ≤ Fintype.card I)
    (x y : I → ℝ) : |√(sampleVariance x) - √(sampleVariance y)| ≤
      √(2 * ((∑ r, (x r - y r) ^ 2) / Fintype.card I)) := by
  have hn : (2 : ℝ) ≤ Fintype.card I := by exact_mod_cast hI
  have h : 0 < √((Fintype.card I : ℝ) - 1) := Real.sqrt_pos.2 (by linarith)
  rw [sampleVariance, sampleVariance, Real.sqrt_div' _ (by linarith),
    Real.sqrt_div' _ (by linarith), ← sub_div, abs_div, abs_of_pos h]
  refine (div_le_div_of_nonneg_right (abs_sqrt_spread_sub_le x y) h.le).trans ?_
  rw [← Real.sqrt_div' _ (by linarith)]
  refine Real.sqrt_le_sqrt ?_
  rw [← mul_div_assoc, div_le_div_iff₀ (by linarith) (by linarith)]
  nlinarith [sum_nonneg fun r (_ : r ∈ univ) => sq_nonneg (x r - y r)]

/-- **Coverage of an estimate that is close to a mean.** Let `v 0, v 1, ...` be independent with
the same law, with the mean `θ` and a finite variance that is not 0. Let `T R` be estimates with
`√R (T R - v̄_R) → 0` in probability, where `v̄_R` is the mean of the first `R` values. Let `p R` be
`R` numbers whose average squared distance from the first `R` values tends to 0 in probability.
Let the multipliers `c R` converge to `c'`. Then the probability that the interval `T R ± c R se`
contains `θ` converges to `P(|Z| ≤ c')` for `Z` standard normal, where `se` is the standard error
of the mean of the numbers `p R`. -/
theorem tendsto_coverage_of_close {v : ℕ → Ω → ℝ} (hv : MemLp (v 0) 2 μ) (hind : iIndepFun v μ)
    (hid : ∀ r, IdentDistrib (v r) (v 0) μ μ) (hvar : Var[v 0; μ] ≠ 0) {T : ℕ → Ω → ℝ}
    {p : ∀ R : ℕ, Ω → Fin R → ℝ} (hTm : ∀ R, Measurable (T R)) (hpm : ∀ R, Measurable (p R))
    (hT : TendstoInMeasure μ (fun (R : ℕ) ω => √R * (T R ω - mean (firstReplicates v R ω)))
      atTop fun _ => 0)
    (hp : TendstoInMeasure μ (fun (R : ℕ) ω => (∑ r, (p R ω r - v r ω) ^ 2) / R) atTop fun _ => 0)
    {c : ℕ → ℝ} {c' : ℝ} (hc : Tendsto c atTop (𝓝 c')) :
    Tendsto (fun R => μ.real {ω | |T R ω - ∫ ω, v 0 ω ∂μ| ≤ c R * standardError (p R ω)}) atTop
      (𝓝 ((gaussianReal 0 1).real {z | |z| ≤ c'})) := by
  have hσ0 : 0 < Var[v 0; μ] := (variance_nonneg _ _).lt_of_ne' hvar
  refine tendsto_coverage (σ := √Var[v 0; μ]) (Real.sqrt_pos.2 hσ0)
    (by rw [Real.sq_sqrt hσ0.le]; exact HasLaw.id) ?_ ?_
    (fun R => (measurable_standardError.comp (hpm R)).aemeasurable) hc
  · refine tendstoInDistribution_of_tendstoInMeasure_sub _ _
      (tendstoInDistribution_sqrt_mul_mean_sub hv hind hid)
      (hT.congr_left fun R => ae_of_all _ fun ω => ?_)
      fun R => (((hTm R).sub_const _).const_mul _).aemeasurable
    simp only [Pi.sub_apply]
    ring
  · have h1 := tendstoInMeasure_sqrt_sampleVariance hv hind hid
    rw [tendstoInMeasure_iff_measureReal_norm] at h1 hp ⊢
    intro η hη
    have h2 := (h1 (η / 2) (half_pos hη)).add (hp (η ^ 2 / 8) (by positivity))
    rw [add_zero] at h2
    refine squeeze_zero' (Eventually.of_forall fun _ => measureReal_nonneg) ?_ h2
    filter_upwards [eventually_ge_atTop 2] with R hR
    refine (measureReal_mono fun ω hω => ?_).trans (measureReal_union_le _ _)
    have h3 := abs_sqrt_sampleVariance_sub_le (by simpa using hR) (p R ω) (firstReplicates v R ω)
    simp only [Set.mem_ofPred_eq, sqrt_mul_standardError, Real.norm_eq_abs, sub_zero, Set.mem_union,
      firstReplicates, Fintype.card_fin] at hω h3 ⊢
    by_contra! hcon
    have h4 := (Real.sqrt_lt' (half_pos hη)).2 (show 2 * ((∑ r, (p R ω r - v r ω) ^ 2) / R) < _ by
      linarith [(le_abs_self _).trans_lt hcon.2])
    linarith [hcon.1, abs_sub_le √(sampleVariance (p R ω))
      √(sampleVariance (firstReplicates v R ω)) √Var[v 0; μ]]

end Telescopic
