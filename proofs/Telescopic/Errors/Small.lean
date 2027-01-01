import Telescopic.Errors.Mean

/-!
# No number of replicates is enough for every law

The interval of the code reaches its confidence level as the number of replicates grows. This file
proves that the number of replicates that it takes has no bound that holds for all laws, even among
laws on two points. When a rare value carries part of the mean, a run can miss it. All its
replicates are then equal, the standard error is 0, and the interval is one wrong point.

The first result gives the probability that a run misses an event. An event of probability 0.001
is absent from 1000 replicates with probability 0.37.

Code: `_estimate` in `src/telescopic/results.py`.
-/

namespace Telescopic

open MeasureTheory ProbabilityTheory
open scoped ENNReal

/-- **A rare event can be absent from a run.** Let the values of the replicates be independent, and
let each fall in the set `s` with the probability `p`. Then none of `R` replicates falls in `s` with
the probability `(1 - p) ^ R`. -/
theorem measureReal_forall_notMem {I Ω E : Type*} [Fintype I] [MeasurableSpace Ω]
    [MeasurableSpace E] {μ : Measure Ω} {X : I → Ω → E} (hind : iIndepFun X μ)
    (hX : ∀ r, AEMeasurable (X r) μ) {s : Set E} (hs : MeasurableSet s) {p : ℝ}
    (hp : ∀ r, μ.real {ω | X r ω ∈ s} = p) :
    μ.real {ω | ∀ r, X r ω ∉ s} = (1 - p) ^ Fintype.card I := by
  have := hind.isProbabilityMeasure
  have h := hind.measure_inter_preimage_eq_mul Finset.univ (sets := fun _ => sᶜ)
    fun _ _ => hs.compl
  have hset : {ω | ∀ r, X r ω ∉ s} = ⋂ r ∈ Finset.univ, X r ⁻¹' sᶜ := by
    ext ω; simp
  have hc : ∀ r, μ.real (X r ⁻¹' sᶜ) = 1 - p := fun r => by
    rw [← hp r, Set.preimage_compl]
    exact probReal_compl_eq_one_sub₀ ((hX r).nullMeasurable hs)
  rw [hset, Measure.real, h, ENNReal.toReal_prod]
  exact (Finset.prod_congr rfl fun r _ => hc r).trans (by simp)

theorem measureReal_le_one_sub_pow {I Ω E : Type*} [Fintype I] [MeasurableSpace Ω]
    [MeasurableSpace E] {μ : Measure Ω} {X : I → Ω → E} (hind : iIndepFun X μ)
    (hX : ∀ r, Measurable (X r)) {s : Set E} (hs : MeasurableSet s) {p : ℝ}
    (hp : ∀ r, μ.real {ω | X r ω ∈ s} = p) {B : Set Ω} (hB : ∀ ω ∈ B, ¬ ∀ r, X r ω ∈ s) :
    μ.real B ≤ 1 - p ^ Fintype.card I := by
  have := hind.isProbabilityMeasure
  have h := measureReal_forall_notMem hind (fun r => (hX r).aemeasurable) hs.compl (p := 1 - p)
    fun r => hp r ▸ probReal_compl_eq_one_sub (hX r hs)
  simp only [Set.mem_compl_iff, not_not, sub_sub_cancel] at h
  have hm : MeasurableSet {ω | ∀ r, X r ω ∈ s} := by
    rw [Set.ofPred_forall]
    exact .iInter fun r => hX r hs
  rw [← h, ← probReal_compl_eq_one_sub hm]
  exact measureReal_mono hB

/-- The law on the points 0 and 1 that gives 1 the probability `p`. -/
noncomputable def twoPoint (p : ℝ) : Measure ℝ :=
  ENNReal.ofReal (1 - p) • Measure.dirac 0 + ENNReal.ofReal p • Measure.dirac 1

theorem isProbabilityMeasure_twoPoint {p : ℝ} (h0 : 0 ≤ p) (h1 : p ≤ 1) :
    IsProbabilityMeasure (twoPoint p) := ⟨by
  simp [twoPoint, ← ENNReal.ofReal_add (sub_nonneg.2 h1) h0]⟩

theorem integral_twoPoint {p : ℝ} (h0 : 0 ≤ p) (h1 : p ≤ 1) (f : ℝ → ℝ) :
    ∫ x, f x ∂twoPoint p = (1 - p) * f 0 + p * f 1 := by
  have hi : ∀ q x : ℝ, Integrable f (ENNReal.ofReal q • Measure.dirac x) := fun q x =>
    (integrable_dirac (by simp)).smul_measure ENNReal.ofReal_ne_top
  rw [twoPoint, integral_add_measure (hi _ _) (hi _ _), integral_smul_measure,
    integral_smul_measure, integral_dirac, integral_dirac, ENNReal.toReal_ofReal (by linarith),
    ENNReal.toReal_ofReal h0, smul_eq_mul, smul_eq_mul]

/-- **No number of replicates is enough for every law.** For every `R ≥ 1` and `ε > 0` there is a
probability `p` strictly between 0 and 1 for which the following holds. The law on the points 0 and
1 that gives 1 the probability `p` has the mean `p` and the variance `p (1 - p) > 0`. For `R`
independent replicates with this law, the interval of the mean plus and minus `c` standard errors
contains `p` with probability at most `ε`, for every multiplier `c`, which may depend on the
replicates. The probability is an outer measure when `c` is not measurable. -/
theorem exists_coverage_le {R : ℕ} (hR₁ : 1 ≤ R) {ε : ℝ} (hε : 0 < ε) :
    ∃ p : ℝ, 0 < p ∧ p < 1 ∧ ∫ x, x ∂twoPoint p = p ∧ Var[id; twoPoint p] = p * (1 - p) ∧
      ∀ c : (Fin R → ℝ) → ℝ, (Measure.pi fun _ : Fin R => twoPoint p).real
        {x | |mean x - p| ≤ c x * standardError x} ≤ ε := by
  have : Nonempty (Fin R) := ⟨⟨0, by omega⟩⟩
  have hR : (0 : ℝ) < R + 1 := by positivity
  set p := min (1 / 2) (ε / (R + 1)) with hp
  have h0 : 0 < p := lt_min (by norm_num) (div_pos hε hR)
  have h1 : p ≤ 1 / 2 := min_le_left _ _
  have hpε : R * p ≤ ε := by
    have := (le_div_iff₀ hR).1 (min_le_right (1 / 2) (ε / (R + 1)))
    nlinarith
  have hp1 : p ≤ 1 := by linarith
  have := isProbabilityMeasure_twoPoint h0.le hp1
  have hmean : ∫ x, x ∂twoPoint p = p := by
    simpa using integral_twoPoint h0.le hp1 fun x => x
  refine ⟨p, h0, by linarith, hmean, ?_, fun c => ?_⟩
  · rw [variance_eq_integral aemeasurable_id]
    simp only [id_eq, hmean]
    rw [integral_twoPoint h0.le hp1]
    ring
  · -- The interval misses `p` when every replicate is 0.
    have h := measureReal_le_one_sub_pow (X := fun (r : Fin R) (x : Fin R → ℝ) => x r)
      (iIndepFun_pi (μ := fun _ : Fin R => twoPoint p) (X := fun _ x => x)
        fun _ => aemeasurable_id) measurable_pi_apply (measurableSet_singleton (0 : ℝ))
      (p := 1 - p) (fun r => ?_)
      (B := {x | |mean x - p| ≤ c x * standardError x}) fun x hx hx0 => ?_
    · refine h.trans ?_
      have hb := one_add_mul_le_pow (by linarith : -2 ≤ -p) R
      rw [← sub_eq_add_neg] at hb
      rw [Fintype.card_fin]
      linarith
    · refine ((measurePreserving_eval (fun _ : Fin R => twoPoint p) r).measureReal_preimage
        (measurableSet_singleton (0 : ℝ)).nullMeasurableSet).trans ?_
      simp [twoPoint, Measure.real, hp1]
    · have hx' : |mean x - p| ≤ c x * standardError x := hx
      rw [show x = fun _ => 0 from funext hx0, standardError_const, mean_const, zero_sub, abs_neg,
        abs_of_pos h0, mul_zero] at hx'
      exact hx'.not_gt h0

end Telescopic
