import Mathlib.Probability.Distributions.Binomial

/-!
# Replicates that are all 0 or all 1

The `marginal` warning compares the run's estimates of `P(x < q)` with a reference probability `p`.
When all `R` replicates give exactly 0, or exactly 1, their standard error is 0 and the code decides
by a bound on the chance of that outcome. This file proves the bound for independent replicates
whose estimates have the mean `p` and lie in `[0, 1]`.

An estimate lies in `[0, 1]` when it has no bias correction. Replicates with a correction are left
out here, and so is the comparison by the `t` distribution.

The file also shows that the number of events among independent replicates is binomial, which
`UpperLimit.lean` uses.

Code: `_marginal_miss` in `src/telescopic/diagnostics.py`.
-/

namespace Telescopic

open MeasureTheory ProbabilityTheory Set
open scoped unitInterval

variable {ι Ω : Type*} [Fintype ι] [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]

/-! ### Equal replicates -/

theorem measureReal_near_zero_le {H : Ω → ℝ} (hH : Integrable H μ) (h1 : ∀ᵐ ω ∂μ, H ω ≤ 1) {δ : ℝ}
    (hδ : δ < 1) : μ.real {ω | |H ω| ≤ δ} ≤ (1 - ∫ ω, H ω ∂μ) / (1 - δ) := by
  have h := mul_meas_ge_le_integral_of_nonneg (μ := μ) (f := fun ω => 1 - H ω)
    (h1.mono fun ω hω => by simpa using hω) ((integrable_const 1).sub hH) (1 - δ)
  rw [integral_sub (integrable_const 1) hH] at h
  rw [le_div_iff₀ (by linarith), mul_comm]
  simp only [integral_const, probReal_univ, smul_eq_mul, mul_one] at h
  refine le_trans ?_ h
  have : 0 ≤ 1 - δ := by linarith
  have hsub : {ω | |H ω| ≤ δ} ⊆ {ω | 1 - δ ≤ 1 - H ω} := fun ω hω =>
    sub_le_sub_left (abs_le.1 (show |H ω| ≤ δ from hω)).2 1
  exact mul_le_mul_of_nonneg_left (measureReal_mono hsub) this

/-- **Replicates that are all 0.** Let the estimates `H r` of `R` replicates be independent and at
most 1, each with the mean `p`, such as the estimates of the probability `p` of a region when every
pair meets in time with probability 1. Let `δ < 1`. Then all of them are within `δ` of 0 with
probability at most `((1 - p) / (1 - δ)) ^ R`. With `δ = 0` this is `(1 - p) ^ R`, the chance that
the `marginal` warning computes. The code takes `δ = 10⁻⁹` to allow for rounding. -/
theorem prob_all_zero_le {H : ι → Ω → ℝ} (hind : iIndepFun H μ) (hH : ∀ r, Integrable (H r) μ)
    (h1 : ∀ r, ∀ᵐ ω ∂μ, H r ω ≤ 1) {p : ℝ} (hp : ∀ r, ∫ ω, H r ω ∂μ = p) {δ : ℝ} (hδ : δ < 1) :
    μ.real {ω | ∀ r, |H r ω| ≤ δ} ≤ ((1 - p) / (1 - δ)) ^ Fintype.card ι := by
  have hm : ∀ r : ι, MeasurableSet[MeasurableSpace.comap (H r) inferInstance]
      {ω | |H r ω| ≤ δ} := fun r =>
    ⟨{x | |x| ≤ δ}, measurableSet_le (by fun_prop) (by fun_prop), rfl⟩
  rw [ofPred_forall, measureReal_def, hind.meas_iInter hm, ENNReal.toReal_prod, ← Finset.card_univ,
    ← Finset.prod_const]
  exact Finset.prod_le_prod₀ (fun _ _ => ENNReal.toReal_nonneg) fun r _ =>
    hp r ▸ measureReal_near_zero_le (hH r) (h1 r) hδ

/-- **Replicates that are all 1.** Let the estimates `H r` of `R` replicates be independent and at
least 0, each with the mean `p`. Let `δ < 1`. Then all of them are within `δ` of 1 with probability
at most `(p / (1 - δ)) ^ R`, which is `p ^ R` with `δ = 0`. -/
theorem prob_all_one_le {H : ι → Ω → ℝ} (hind : iIndepFun H μ) (hH : ∀ r, Integrable (H r) μ)
    (h0 : ∀ r, ∀ᵐ ω ∂μ, 0 ≤ H r ω) {p : ℝ} (hp : ∀ r, ∫ ω, H r ω ∂μ = p) {δ : ℝ} (hδ : δ < 1) :
    μ.real {ω | ∀ r, |H r ω - 1| ≤ δ} ≤ (p / (1 - δ)) ^ Fintype.card ι := by
  have h := prob_all_zero_le (H := fun r ω => 1 - H r ω) (p := 1 - p) (δ := δ)
    (hind.comp (fun _ x => 1 - x) fun _ => by fun_prop)
    (fun r => (integrable_const 1).sub (hH r)) (fun r => (h0 r).mono fun ω hω => by simpa using hω)
    (fun r => by rw [integral_sub (integrable_const 1) (hH r), hp]; simp) hδ
  simpa only [abs_sub_comm, sub_sub_cancel] using h

/-! ### The number of events among independent replicates -/

/-- The number of events among `R` independent ones that each have the probability `p` has the
binomial law. -/
theorem map_count_eq_binomial {E : ι → Set Ω} (hE : ∀ r, MeasurableSet (E r)) (hind : iIndepSet E μ)
    {p : I} (hp : ∀ r, μ.real (E r) = p) :
    μ.map (fun ω => {r | ω ∈ E r}.ncard) = Bin(Fintype.card ι, p) := by
  classical
  have hm : Measurable fun ω => {r | ω ∈ E r} := .of_mem fun r => (hE r).mem
  -- the set of the events that occur
  have hset : μ.map (fun ω => {r | ω ∈ E r}) = setBer(univ, p) := by
    refine Measure.ext_of_measureReal_singleton fun T => ?_
    rw [map_measureReal_apply hm (measurableSet_singleton T),
      setBernoulli_real_singleton p (subset_univ T) finite_univ]
    have h1 : (fun ω => {r | ω ∈ E r}) ⁻¹' {T} = ⋂ r, if r ∈ T then E r else (E r)ᶜ := by
      ext ω
      simp only [mem_preimage, mem_singleton_iff, Set.ext_iff, mem_iInter]
      refine forall_congr' fun r => ?_
      by_cases hr : r ∈ T <;> simp [hr]
    have h2 : ∀ r, MeasurableSet[MeasurableSpace.generateFrom {E r}]
        (if r ∈ T then E r else (E r)ᶜ) := fun r => by
      have := MeasurableSpace.measurableSet_generateFrom (mem_singleton (E r))
      split_ifs
      exacts [this, this.compl]
    have h3 : ∀ r, μ.real (if r ∈ T then E r else (E r)ᶜ) = if r ∈ T then (p : ℝ) else 1 - p :=
      fun r => by split_ifs <;> simp [hp, probReal_compl_eq_one_sub (hE r)]
    rw [h1, measureReal_def,
      ((iIndepSet_iff_iIndep _ _).1 hind).meas_iInter h2, ENNReal.toReal_prod]
    simp_rw [← measureReal_def, h3]
    rw [Finset.prod_ite, Finset.prod_const, Finset.prod_const, ← ncard_coe_finset,
      ← ncard_coe_finset]
    simp [← compl_eq_univ_sdiff, compl_def]
  refine Measure.ext_of_measureReal_singleton fun k => ?_
  have h := map_ncard_setBernoulli_real_singleton (u := (univ : Set ι)) finite_univ p k
  rw [← hset, Measure.map_map measurable_ncard hm, ncard_univ, Nat.card_eq_fintype_card] at h
  exact h.trans (binomial_real_singleton _ _ _).symm

end Telescopic
