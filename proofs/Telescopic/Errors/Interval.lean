import Mathlib.Probability.CentralLimitTheorem
import Telescopic.Errors.Mean

/-!
# Coverage of intervals in the limit of many replicates

An interval `T ± c s` covers the value `θ` when `|T - θ| ≤ c s`. This file proves that its coverage
converges to `P(|Z| ≤ c)`, with `Z` standard normal, for every estimate whose error is normal in the
limit and whose error bar is consistent. The mean over independent replicates of finite and positive
variance, with its standard error, is such an estimate. `Student.lean` treats the multiplier that
the code uses.

The results are limits. They say nothing about the coverage at a fixed number of replicates, for
which `Small.lean` shows that no general bound exists.

Code: `_estimate` in `src/telescopic/results.py`.
-/

namespace Telescopic

open MeasureTheory ProbabilityTheory Filter Set
open scoped Topology NNReal Function

variable {Ω Ω' : Type*} [MeasurableSpace Ω] [MeasurableSpace Ω'] {μ : Measure Ω}
  [IsProbabilityMeasure μ] {μ' : Measure Ω'} [IsProbabilityMeasure μ']

theorem measure_abs_eq_zero {v : ℝ≥0} (hv : v ≠ 0) (m c : ℝ) :
    gaussianReal m v {z | |z| = c} = 0 := by
  have := nullSingletonClass_gaussianReal (μ := m) hv
  refine measure_mono_null (t := {c, -c}) (fun z hz => ?_) ((Set.toFinite _).measure_zero _)
  exact eq_or_eq_neg_of_abs_eq hz

/-- **Coverage in the limit.** Let the scaled error `D i` converge in distribution to a normal
variable with mean 0 and variance `σ²`, where `σ > 0`. Let the scaled error bar `V i` converge in
probability to `σ`, and let the multiplier `C i` converge in probability to the number `c`. Then
the probability of `|D i| ≤ C i * V i` converges to `P(|Z| ≤ c)` for `Z` standard normal. The index
`i` can be the number of replicates or any other parameter along which the limits hold. -/
theorem tendsto_coverage_of_scaled {ι : Type*} {l : Filter ι} [l.IsCountablyGenerated]
    {D V C : ι → Ω → ℝ} {c σ : ℝ} {Y : Ω' → ℝ} (hσ : 0 < σ)
    (hY : HasLaw Y (gaussianReal 0 (σ ^ 2).toNNReal) μ')
    (hD : TendstoInDistribution D l Y (fun _ => μ) μ')
    (hV : TendstoInMeasure μ V l fun _ => σ) (hVm : ∀ i, AEMeasurable (V i) μ)
    (hC : TendstoInMeasure μ C l fun _ => c) (hCm : ∀ i, AEMeasurable (C i) μ) :
    Tendsto (fun i => μ.real {ω | |D i ω| ≤ C i ω * V i ω}) l
      (𝓝 ((gaussianReal 0 1).real {z | |z| ≤ c})) := by
  have hlim := (hD.prodMk_of_tendstoInMeasure_const D V Y hV hVm
    ).continuous_comp_prodMk_of_tendstoInMeasure_const
      (g := fun p : (ℝ × ℝ) × ℝ => |p.1.1| - p.2 * p.1.2) (by fun_prop) hC hCm
  have hset : MeasurableSet {z : ℝ | |z| ≤ c} := measurableSet_le (by fun_prop) measurable_const
  -- `Y / σ` is standard normal.
  have hZ : HasLaw (fun ω => Y ω / σ) (gaussianReal 0 1) μ' := by
    convert gaussianReal_div_const hY σ
    · simp
    · ext
      simp [Real.coe_toNNReal _ (sq_nonneg σ), hσ.ne']
  have hiff : ∀ y : ℝ, |y| - c * σ ≤ 0 ↔ |y / σ| ≤ c := fun y => by
    rw [sub_nonpos, abs_div, abs_of_pos hσ, div_le_iff₀ hσ]
  have hnull : (μ'.map fun ω => |Y ω| - c * σ) (frontier (Iic 0)) = 0 := by
    rw [frontier_Iic, Measure.map_apply_of_aemeasurable hlim.aemeasurable_limit
      (measurableSet_singleton 0)]
    have h := measure_abs_eq_zero (v := (σ ^ 2).toNNReal) (by simpa using hσ.ne') 0 (c * σ)
    rw [← hY.map_eq, Measure.map_apply_of_aemeasurable hY.aemeasurable
      (measurableSet_eq_fun (by fun_prop) measurable_const)] at h
    refine measure_mono_null (fun ω hω => ?_) h
    exact sub_eq_zero.1 hω
  have h := ProbabilityMeasure.tendsto_measure_of_null_frontier_of_tendsto' hlim.tendsto hnull
  have h' := (ENNReal.tendsto_toReal (measure_ne_top _ _)).comp h
  convert! h' using 2
  · refine Eq.trans ?_
      (map_measureReal_apply_of_aemeasurable (hlim.forall_aemeasurable _) measurableSet_Iic).symm
    simp only [preimage, mem_Iic, sub_nonpos]
  · rw [← hZ.map_eq, map_measureReal_apply_of_aemeasurable hZ.aemeasurable hset]
    refine Eq.trans ?_
      (map_measureReal_apply_of_aemeasurable hlim.aemeasurable_limit measurableSet_Iic).symm
    simp only [preimage, mem_Iic, mem_ofPred_eq, hiff]

/-- **Coverage of an estimate with an error bar.** Let `T R` be estimates of `θ` and `s R` their
error bars. If `√R (T R - θ)` converges in distribution to a normal variable with mean 0 and
variance `σ²`, where `σ > 0`, if `√R (s R)` converges in probability to `σ`, and if the multipliers
`c R` converge to `c`, then the probability that the interval `T R ± c R * s R` contains `θ`
converges to `P(|Z| ≤ c)` for `Z` standard normal. -/
theorem tendsto_coverage {T s : ℕ → Ω → ℝ} {c : ℕ → ℝ} {θ c' σ : ℝ} {Y : Ω' → ℝ} (hσ : 0 < σ)
    (hY : HasLaw Y (gaussianReal 0 (σ ^ 2).toNNReal) μ')
    (hT : TendstoInDistribution (fun (R : ℕ) ω => √R * (T R ω - θ)) atTop Y (fun _ => μ) μ')
    (hs : TendstoInMeasure μ (fun (R : ℕ) ω => √R * s R ω) atTop fun _ => σ)
    (hsm : ∀ R, AEMeasurable (s R) μ) (hc : Tendsto c atTop (𝓝 c')) :
    Tendsto (fun R => μ.real {ω | |T R ω - θ| ≤ c R * s R ω}) atTop
      (𝓝 ((gaussianReal 0 1).real {z | |z| ≤ c'})) := by
  refine (tendsto_coverage_of_scaled hσ hY hT hs
    (fun R => (hsm R).const_mul _) (C := fun R _ => c R)
    (tendstoInMeasure_of_tendsto_ae (fun _ => aestronglyMeasurable_const) (ae_of_all _ fun _ => hc))
    fun _ => aemeasurable_const).congr' ?_
  filter_upwards [eventually_gt_atTop 0] with R hR
  have hR' : 0 < √(R : ℝ) := Real.sqrt_pos.2 (by exact_mod_cast hR)
  congr 1
  ext ω
  rw [mem_ofPred_eq, mem_ofPred_eq, abs_mul, abs_of_pos hR', mul_left_comm,
    mul_le_mul_iff_right₀ hR']

variable {a : ℕ → Ω → ℝ}

theorem sqrt_mul_standardError (R : ℕ) (x : Fin R → ℝ) :
    √R * standardError x = √(sampleVariance x) := by
  rcases R.eq_zero_or_pos with rfl | hR
  · simp [sampleVariance, spread]
  · have h : (0 : ℝ) < R := Nat.cast_pos.2 hR
    rw [standardError, Fintype.card_fin, ← Real.sqrt_mul h.le, mul_div_cancel₀ _ h.ne']

theorem tendstoInDistribution_sqrt_mul_mean_sub (ha : MemLp (a 0) 2 μ) (hind : iIndepFun a μ)
    (hident : ∀ r, IdentDistrib (a r) (a 0) μ μ) :
    TendstoInDistribution (fun (R : ℕ) ω => √R * (mean (firstReplicates a R ω) - ∫ ω, a 0 ω ∂μ))
      atTop id (fun _ => μ) (gaussianReal 0 Var[a 0; μ].toNNReal) := by
  have hY : HasLaw id (gaussianReal 0 Var[a 0; μ].toNNReal)
      (gaussianReal 0 Var[a 0; μ].toNNReal) := HasLaw.id
  refine (tendstoInDistribution_inv_sqrt_mul_sum_sub hY ha hind hident).congr
    (fun R => ae_of_all _ fun ω => ?_) .rfl
  rcases eq_or_ne R 0 with rfl | hR
  · simp
  · beta_reduce
    rw [mean_firstReplicates, ← Real.sqrt_div_self]
    field_simp

omit [IsProbabilityMeasure μ] in
theorem aemeasurable_firstReplicates (hident : ∀ r, IdentDistrib (a r) (a 0) μ μ) (R : ℕ) :
    AEMeasurable (firstReplicates a R) μ :=
  AEMeasurable.of_eval fun r => (hident r).aemeasurable_fst

theorem tendstoInMeasure_sqrt_sampleVariance (ha : MemLp (a 0) 2 μ) (hind : iIndepFun a μ)
    (hident : ∀ r, IdentDistrib (a r) (a 0) μ μ) :
    TendstoInMeasure μ (fun R ω => √(sampleVariance (firstReplicates a R ω))) atTop
      fun _ => √Var[a 0; μ] := by
  refine tendstoInMeasure_of_tendsto_ae (fun R => (measurable_sampleVariance.comp_aemeasurable
    (aemeasurable_firstReplicates hident R)).sqrt.aestronglyMeasurable) ?_
  filter_upwards [ae_tendsto_sampleVariance ha (fun _ _ hrs => hind.indepFun hrs) hident] with ω h
  exact h.sqrt

/-- **The interval of the code in the limit.** Let the replicates be independent and identically
distributed with the mean `θ` and a finite and positive variance. If the multipliers `c R`
converge to `c`, then the probability that the interval of the first `R` replicates, their mean
plus and minus `c R` times their standard error, contains `θ` converges to `P(|Z| ≤ c)` for `Z`
standard normal. In Mathlib the variance of a variable without a finite second moment is 0, so the
condition `Var[a 0; μ] ≠ 0` says that the variance is finite and positive. -/
theorem tendsto_coverage_sampleMean (hind : iIndepFun a μ)
    (hident : ∀ r, IdentDistrib (a r) (a 0) μ μ) (hv : Var[a 0; μ] ≠ 0) {θ : ℝ}
    (hθ : ∫ ω, a 0 ω ∂μ = θ) {c : ℕ → ℝ} {c' : ℝ} (hc : Tendsto c atTop (𝓝 c')) :
    Tendsto (fun R => μ.real {ω | |mean (firstReplicates a R ω) - θ| ≤
        c R * standardError (firstReplicates a R ω)}) atTop
      (𝓝 ((gaussianReal 0 1).real {z | |z| ≤ c'})) := by
  have ha : MemLp (a 0) 2 μ :=
    memLp_two_of_variance_ne_zero (hident 0).aemeasurable_fst.aestronglyMeasurable hv
  have hv0 : 0 < Var[a 0; μ] := (variance_nonneg _ _).lt_of_ne' hv
  refine tendsto_coverage (σ := √Var[a 0; μ]) (Real.sqrt_pos.2 hv0)
    (by rw [Real.sq_sqrt hv0.le]; exact HasLaw.id)
    (hθ ▸ tendstoInDistribution_sqrt_mul_mean_sub ha hind hident) ?_
    (fun R => measurable_standardError.comp_aemeasurable (aemeasurable_firstReplicates hident R)) hc
  simpa only [sqrt_mul_standardError] using tendstoInMeasure_sqrt_sampleVariance ha hind hident

end Telescopic
