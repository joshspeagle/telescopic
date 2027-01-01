import Telescopic.Errors.Anscombe
import Telescopic.Errors.Small
import Telescopic.Errors.Student
import Telescopic.Kernels.FirstHit

/-!
# Extending a run until the error bar is small

The rule takes the first number of replicates, from a minimum `R₀` on, at which the standard error
is at most `w`. It reads the error bar alone. This file proves that the coverage of the interval at
that number converges to its level as `w` goes to 0 in two cases. In the first, the values of the
replicates have a law without atoms. In the second, the minimum grows without bound as `w` goes to
0, and more slowly than `1 / w²`. Without these conditions the coverage can stay below its level.
When a value other than the mean has a positive probability `p`, the first `R₀` replicates all take
it with the probability `p ^ R₀`. The standard error is then 0, the run stops at `R₀` for every `w`,
and the interval misses the mean.

Chow and Robbins (1965) treat such rules. The file leaves out rules that read the estimate. Some of
them break the interval, such as extending a run until its interval excludes a given value. The file
says nothing about the coverage at a given `w`.

Code: `_estimate` in `src/telescopic/results.py`, for a run that was extended. The rule is that of
`docs/theory.md` under "Fixed R". The package does not apply it itself.
-/

namespace Telescopic

open MeasureTheory ProbabilityTheory Filter Set
open scoped Topology Function

variable {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} {a : ℕ → Ω → ℝ} {θ : ℝ}

/-- The number of replicates at which the run stops: the first `R ≥ R₀` at which the standard error
of the first `R` replicates is at most `w`, and 0 if there is none. -/
noncomputable def stoppingNumber (a : ℕ → Ω → ℝ) (R₀ : ℕ) (w : ℝ) (ω : Ω) : ℕ :=
  sInf {R | R₀ ≤ R ∧ standardError (firstReplicates a R ω) ≤ w}

theorem measurable_stoppingNumber (ha : ∀ r, Measurable (a r)) (R₀ : ℕ) (w : ℝ) :
    Measurable (stoppingNumber a R₀ w) := by
  have hP : ∀ R, MeasurableSet {ω | R₀ ≤ R ∧ standardError (firstReplicates a R ω) ≤ w} :=
    fun R => (MeasurableSet.const _).inter (measurableSet_le
      (measurable_standardError.comp (measurable_firstReplicates ha R)) measurable_const)
  have h := (measurable_firstHit (measurableSet_singleton True)).comp
    (Measurable.of_eval fun R => measurableSet_setOfPred.1 (hP R))
  simpa [Function.comp_def, firstHit] using! h

theorem standardError_le_iff {R : ℕ} (hR : 0 < R) {w : ℝ} (hw : 0 ≤ w) (x : Fin R → ℝ) :
    standardError x ≤ w ↔ sampleVariance x ≤ R * w ^ 2 := by
  have h : (0 : ℝ) < R := by exact_mod_cast hR
  rw [standardError, Real.sqrt_le_left hw, Fintype.card_fin, div_le_iff₀' h]

section Path

omit [MeasurableSpace Ω]
variable {ω : Ω} {v : ℝ}

theorem stoppingNumber_spec {R₀ : ℕ} {w : ℝ}
    (h : ∃ R, R₀ ≤ R ∧ standardError (firstReplicates a R ω) ≤ w) :
    R₀ ≤ stoppingNumber a R₀ w ω ∧
      standardError (firstReplicates a (stoppingNumber a R₀ w ω) ω) ≤ w := by
  obtain ⟨R, hR⟩ := h
  exact Nat.sInf_mem (s := {R | R₀ ≤ R ∧ standardError (firstReplicates a R ω) ≤ w}) ⟨R, hR⟩

-- Along one sequence of replicates whose sample variance converges, the standard error
-- converges to 0, so the run stops.
theorem exists_standardError_le
    (hS : Tendsto (fun R => sampleVariance (firstReplicates a R ω)) atTop (𝓝 v)) (R₀ : ℕ) {w : ℝ}
    (hw : 0 < w) : ∃ R, R₀ ≤ R ∧ standardError (firstReplicates a R ω) ≤ w := by
  have h : Tendsto (fun R : ℕ => (R : ℝ) * w ^ 2) atTop atTop :=
    tendsto_natCast_atTop_atTop.atTop_mul_const (by positivity)
  obtain ⟨R, h1, h2, h3, h4⟩ := ((hS.eventually_lt_const (lt_add_one v)).and
    ((h.eventually_ge_atTop (v + 1)).and ((eventually_ge_atTop R₀).and
      (eventually_gt_atTop 0)))).exists
  exact ⟨R, h3, (standardError_le_iff h4 hw.le _).2 (h1.le.trans h2)⟩

theorem tendsto_stoppingNumber_mul_sq
    (hS : Tendsto (fun R => sampleVariance (firstReplicates a R ω)) atTop (𝓝 v)) (hv : 0 < v)
    {R₀ : ℕ → ℕ} {w : ℕ → ℝ} (hw : ∀ n, 0 < w n) (hw0 : Tendsto w atTop (𝓝 0))
    (hR₀ : Tendsto (fun n => R₀ n * w n ^ 2) atTop (𝓝 0))
    (hN : Tendsto (fun n => stoppingNumber a (R₀ n) (w n) ω) atTop atTop) :
    Tendsto (fun n => stoppingNumber a (R₀ n) (w n) ω * w n ^ 2) atTop (𝓝 v) := by
  have hw2 : Tendsto (fun n => w n ^ 2) atTop (𝓝 0) := by simpa using hw0.pow 2
  have hlow : ∀ᶠ n in atTop,
      sampleVariance (firstReplicates a (stoppingNumber a (R₀ n) (w n) ω) ω) ≤
        stoppingNumber a (R₀ n) (w n) ω * w n ^ 2 := by
    filter_upwards [hN.eventually_gt_atTop 0] with n hn
    exact (standardError_le_iff hn (hw n).le _).1
      (stoppingNumber_spec (exists_standardError_le hS (R₀ n) (hw n))).2
  have hS' := hS.comp hN
  have hS1 := (hS.comp ((tendsto_sub_atTop_nat 1).comp hN)).add hw2
  rw [add_zero] at hS1
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' hS' hS1 hlow ?_
  filter_upwards [hlow, hS'.eventually_const_lt (half_lt_self hv),
    hR₀.eventually_lt_const (half_pos hv), hN.eventually_gt_atTop 1] with n h1 h2 h3 h4
  set N := stoppingNumber a (R₀ n) (w n) ω with hNdef
  have hlt : R₀ n < N := by
    have h : (R₀ n : ℝ) * w n ^ 2 < N * w n ^ 2 := h3.trans (h2.trans_le h1)
    exact_mod_cast lt_of_mul_lt_mul_right h (sq_nonneg _)
  have hnot := Nat.notMem_of_lt_sInf (show N - 1 < stoppingNumber a (R₀ n) (w n) ω by omega)
  have h5 : ¬ standardError (firstReplicates a (N - 1) ω) ≤ w n := fun h =>
    hnot ⟨by omega, h⟩
  rw [standardError_le_iff (by omega) (hw n).le, not_le, Nat.cast_sub (by omega)] at h5
  simp only [Function.comp_apply, Nat.cast_one] at h5 ⊢
  linarith

-- If no standard error from `R₀` replicates on is 0, the run becomes long as `w` goes to 0.
theorem tendsto_stoppingNumber
    (hS : Tendsto (fun R => sampleVariance (firstReplicates a R ω)) atTop (𝓝 v)) {R₀ : ℕ}
    (hpos : ∀ R, R₀ ≤ R → 0 < standardError (firstReplicates a R ω)) {w : ℕ → ℝ}
    (hw : ∀ n, 0 < w n) (hw0 : Tendsto w atTop (𝓝 0)) :
    Tendsto (fun n => stoppingNumber a R₀ (w n) ω) atTop atTop := by
  refine tendsto_atTop.2 fun M => ?_
  have h : ∀ᶠ n in atTop, ∀ R ∈ Finset.Ico R₀ M,
      w n < standardError (firstReplicates a R ω) :=
    (Finset.eventually_all _).2 fun R hR =>
      hw0.eventually_lt_const (hpos R (Finset.mem_Ico.1 hR).1)
  filter_upwards [h] with n hn
  have hs := stoppingNumber_spec (exists_standardError_le hS R₀ (hw n))
  by_contra! hlt
  exact (hn _ (Finset.mem_Ico.2 ⟨hs.1, hlt⟩)).not_ge hs.2

end Path

-- The coverage along a sequence of widths, when the run becomes long.
theorem tendsto_coverage_stoppingNumber_seq (ha : ∀ r, Measurable (a r)) (hind : iIndepFun a μ)
    (hident : ∀ r, IdentDistrib (a r) (a 0) μ μ) (hv : Var[a 0; μ] ≠ 0)
    (hθ : ∫ ω, a 0 ω ∂μ = θ) {R₀ : ℕ → ℕ} {w : ℕ → ℝ} (hw : ∀ n, 0 < w n)
    (hw0 : Tendsto w atTop (𝓝 0)) (hR₀ : Tendsto (fun n => R₀ n * w n ^ 2) atTop (𝓝 0))
    (hR₁ : ∀ᶠ n in atTop, 1 ≤ R₀ n)
    (hN : ∀ᵐ ω ∂μ, Tendsto (fun n => stoppingNumber a (R₀ n) (w n) ω) atTop atTop)
    {c : ℕ → ℝ} {c' : ℝ} (hc : Tendsto c atTop (𝓝 c')) :
    Tendsto (fun n => μ.real {ω |
        |mean (firstReplicates a (stoppingNumber a (R₀ n) (w n) ω) ω) - θ| ≤
          c (stoppingNumber a (R₀ n) (w n) ω) *
            standardError (firstReplicates a (stoppingNumber a (R₀ n) (w n) ω) ω)}) atTop
      (𝓝 ((gaussianReal 0 1).real {z | |z| ≤ c'})) := by
  have := hind.isProbabilityMeasure
  have h2 : MemLp (a 0) 2 μ := memLp_two_of_variance_ne_zero (ha 0).aestronglyMeasurable hv
  have hv0 : 0 < Var[a 0; μ] := (variance_nonneg _ _).lt_of_ne' hv
  have hS := ae_tendsto_sampleVariance h2 (fun r s hrs => hind.indepFun hrs) hident
  -- The fixed number that the run length is close to.
  set k : ℕ → ℕ := fun n => ⌈Var[a 0; μ] / w n ^ 2⌉₊
  have hw2 : Tendsto (fun n => w n ^ 2) atTop (𝓝 0) := by simpa using hw0.pow 2
  have hdiv : Tendsto (fun n => Var[a 0; μ] / w n ^ 2) atTop atTop :=
    (tendsto_nhdsWithin_iff.2 ⟨hw2, .of_forall fun n => pow_pos (hw n) 2⟩).inv_tendsto_nhdsGT_zero
      |>.const_mul_atTop hv0
  have hk : Tendsto k atTop atTop := tendsto_nat_ceil_atTop.comp hdiv
  have hk2 : Tendsto (fun n => k n * w n ^ 2) atTop (𝓝 Var[a 0; μ]) := by
    have hup := (tendsto_const_nhds (x := Var[a 0; μ])).add hw2
    rw [add_zero] at hup
    refine tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds hup (fun n => ?_)
      fun n => ?_
    · exact (div_le_iff₀ (pow_pos (hw n) 2)).1 (Nat.le_ceil _)
    · have h := (Nat.ceil_lt_add_one (div_nonneg hv0.le (sq_nonneg (w n)))).le
      have h' := mul_le_mul_of_nonneg_right h (sq_nonneg (w n))
      rwa [add_mul, one_mul, div_mul_cancel₀ _ (pow_pos (hw n) 2).ne'] at h'
  refine tendsto_coverage_random ha hind hident hv hθ
    (fun n => measurable_stoppingNumber ha (R₀ n) (w n)) hk ?_ ?_ hc
  · filter_upwards [hS, hN] with ω h1 h3
    have h := (tendsto_stoppingNumber_mul_sq h1 hv0 hw hw0 hR₀ h3).div hk2 hv
    rw [div_self hv] at h
    refine h.congr fun n => ?_
    exact mul_div_mul_right _ _ (pow_pos (hw n) 2).ne'
  · filter_upwards [hR₁] with n hn
    filter_upwards [hS] with ω h1
    exact hn.trans (stoppingNumber_spec (exists_standardError_le h1 (R₀ n) (hw n))).1

-- A limit as `w` goes to 0 from above follows from the limits along sequences of positive numbers.
theorem tendsto_nhdsGT_of_seq {f : ℝ → ℝ} {y : ℝ}
    (h : ∀ w : ℕ → ℝ, (∀ n, 0 < w n) → Tendsto w atTop (𝓝[>] 0) → Tendsto (f ∘ w) atTop (𝓝 y)) :
    Tendsto f (𝓝[>] 0) (𝓝 y) := by
  rw [← map_coe_Ioi_atBot, tendsto_map'_iff]
  exact tendsto_of_seq_tendsto fun w hw => h (fun n => w n) (fun n => (w n).property)
    ((tendsto_Ioi_atBot (.of_dense _)).1 hw)

-- Values with a law without atoms are not all equal.
theorem ae_standardError_pos_of_noAtoms (ha : ∀ r, Measurable (a r)) (hind : iIndepFun a μ)
    [NullSingletonClass (μ.map (a 0))] :
    ∀ᵐ ω ∂μ, ∀ R, 2 ≤ R → 0 < standardError (firstReplicates a R ω) := by
  have := hind.isProbabilityMeasure
  have := (Measure.isProbabilityMeasure_map_iff (ha 1).aemeasurable).2 ‹_›
  have hdiag : ∀ᵐ q ∂(μ.map (a 1)).prod (μ.map (a 0)), q.1 ≠ q.2 := by
    have hm : MeasurableSet {q : ℝ × ℝ | q.1 = q.2} := measurableSet_eq_fun (by fun_prop)
      (by fun_prop)
    have h := (Measure.measure_prod_null (μ := μ.map (a 1)) (ν := μ.map (a 0)) hm).2
      (ae_of_all _ fun x => ?_)
    · simpa [ae_iff] using h
    · refine (congrArg (μ.map (a 0)) (?_ : _ = {x})).trans (measure_singleton x)
      ext y
      exact eq_comm
  rw [← (indepFun_iff_map_prod_eq_prod_map_map (ha 1).aemeasurable (ha 0).aemeasurable).1
    (hind.indepFun one_ne_zero)] at hdiag
  filter_upwards [ae_of_ae_map ((ha 1).prodMk (ha 0)).aemeasurable hdiag] with ω hω R hR
  exact standardError_pos_of_ne (x := firstReplicates a R ω) (r := ⟨1, by omega⟩)
    (s := ⟨0, by omega⟩) hω

/-- **Stopping when the error bar is small, for values without atoms.** Let the replicates be
independent and identically distributed with the mean `θ` and a finite and positive variance, and
let no single value have a positive probability. The run stops at the first `N ≥ R₀` at which the
standard error is at most `w`, with a fixed minimum `R₀ ≥ 2`. If the multipliers `c R` converge to
`c` as `R` grows, then the probability that the interval of these `N` replicates, with the
multiplier `c N`, contains `θ` converges to `P(|Z| ≤ c)` for `Z` standard normal, as `w > 0` goes to
0. -/
theorem tendsto_coverage_stoppingNumber (ha : ∀ r, Measurable (a r)) (hind : iIndepFun a μ)
    (hident : ∀ r, IdentDistrib (a r) (a 0) μ μ) [NullSingletonClass (μ.map (a 0))]
    (hv : Var[a 0; μ] ≠ 0) (hθ : ∫ ω, a 0 ω ∂μ = θ) {R₀ : ℕ} (hR₀ : 2 ≤ R₀) {c : ℕ → ℝ} {c' : ℝ}
    (hc : Tendsto c atTop (𝓝 c')) :
    Tendsto (fun w => μ.real {ω |
        |mean (firstReplicates a (stoppingNumber a R₀ w ω) ω) - θ| ≤
          c (stoppingNumber a R₀ w ω) *
            standardError (firstReplicates a (stoppingNumber a R₀ w ω) ω)}) (𝓝[>] 0)
      (𝓝 ((gaussianReal 0 1).real {z | |z| ≤ c'})) := by
  have := hind.isProbabilityMeasure
  have h2 : MemLp (a 0) 2 μ := memLp_two_of_variance_ne_zero (ha 0).aestronglyMeasurable hv
  refine tendsto_nhdsGT_of_seq fun w hw hw' => ?_
  have hw0 : Tendsto w atTop (𝓝 0) := hw'.mono_right nhdsWithin_le_nhds
  refine tendsto_coverage_stoppingNumber_seq ha hind hident hv hθ (R₀ := fun _ => R₀) hw hw0 ?_
    (.of_forall fun _ => by omega) ?_ hc
  · simpa using (hw0.pow 2).const_mul (R₀ : ℝ)
  · filter_upwards [ae_standardError_pos_of_noAtoms ha hind,
      ae_tendsto_sampleVariance h2 (fun r s hrs => hind.indepFun hrs) hident] with ω h1 h3
    exact tendsto_stoppingNumber h3 (fun R hR => h1 R (hR₀.trans hR)) hw hw0

/-- **Stopping when the error bar is small, with a growing minimum.** Let the replicates be
independent and identically distributed with the mean `θ` and a finite and positive variance. The
run stops at the first `N ≥ R₀ w` at which the standard error is at most `w`. Let the minimum `R₀ w`
grow without bound and `R₀ w * w²` go to 0 as `w > 0` goes to 0, as they do when `R₀ w` is `1 / w`
rounded up. If the multipliers `c R` converge to `c` as `R` grows, then the probability that the
interval of these `N` replicates, with the multiplier `c N`, contains `θ` converges to
`P(|Z| ≤ c)` for `Z` standard normal. The values may have atoms. -/
theorem tendsto_coverage_stoppingNumber_of_growing (ha : ∀ r, Measurable (a r))
    (hind : iIndepFun a μ) (hident : ∀ r, IdentDistrib (a r) (a 0) μ μ) (hv : Var[a 0; μ] ≠ 0)
    (hθ : ∫ ω, a 0 ω ∂μ = θ) {R₀ : ℝ → ℕ} (hR₀ : Tendsto R₀ (𝓝[>] 0) atTop)
    (hR₀' : Tendsto (fun w => R₀ w * w ^ 2) (𝓝[>] 0) (𝓝 0)) {c : ℕ → ℝ} {c' : ℝ}
    (hc : Tendsto c atTop (𝓝 c')) :
    Tendsto (fun w => μ.real {ω |
        |mean (firstReplicates a (stoppingNumber a (R₀ w) w ω) ω) - θ| ≤
          c (stoppingNumber a (R₀ w) w ω) *
            standardError (firstReplicates a (stoppingNumber a (R₀ w) w ω) ω)}) (𝓝[>] 0)
      (𝓝 ((gaussianReal 0 1).real {z | |z| ≤ c'})) := by
  have := hind.isProbabilityMeasure
  have h2 : MemLp (a 0) 2 μ := memLp_two_of_variance_ne_zero (ha 0).aestronglyMeasurable hv
  refine tendsto_nhdsGT_of_seq fun w hw hw' => ?_
  refine tendsto_coverage_stoppingNumber_seq ha hind hident hv hθ (R₀ := R₀ ∘ w) hw
    (hw'.mono_right nhdsWithin_le_nhds) (hR₀'.comp hw')
    ((hR₀.comp hw').eventually_ge_atTop 1) ?_ hc
  filter_upwards [ae_tendsto_sampleVariance h2 (fun r s hrs => hind.indepFun hrs) hident] with ω h
  exact tendsto_atTop_mono (fun n =>
    (stoppingNumber_spec (exists_standardError_le h (R₀ (w n)) (hw n))).1) (hR₀.comp hw')

/-- **The interval of the code after stopping.** Under the conditions of
`tendsto_coverage_stoppingNumber`, the probability that the interval of the code at the confidence
level `ℓ`, with `0 < ℓ < 1`, contains `θ` at the number of replicates at which the run stops
converges to `ℓ` as `w > 0` goes to 0. -/
theorem tendsto_coverage_stoppingNumber_studentMultiplier (ha : ∀ r, Measurable (a r))
    (hind : iIndepFun a μ) (hident : ∀ r, IdentDistrib (a r) (a 0) μ μ)
    [NullSingletonClass (μ.map (a 0))] (hv : Var[a 0; μ] ≠ 0) (hθ : ∫ ω, a 0 ω ∂μ = θ) {R₀ : ℕ}
    (hR₀ : 2 ≤ R₀) {ℓ : ℝ} (h0 : 0 < ℓ) (h1 : ℓ < 1) :
    Tendsto (fun w => μ.real {ω |
        |mean (firstReplicates a (stoppingNumber a R₀ w ω) ω) - θ| ≤
          studentMultiplier ℓ (stoppingNumber a R₀ w ω) *
            standardError (firstReplicates a (stoppingNumber a R₀ w ω) ω)}) (𝓝[>] 0) (𝓝 ℓ) := by
  have h := tendsto_coverage_stoppingNumber ha hind hident hv hθ hR₀
    (tendsto_studentMultiplier h0 h1)
  rwa [measureReal_abs_le_normalMultiplier h0 h1] at h

-- Normal replicates meet the conditions.
example (θ : ℝ) : ∃ P : Measure (ℕ → ℝ), ∀ ℓ, 0 < ℓ → ℓ < 1 →
    Tendsto (fun w => P.real {ω |
        |mean (firstReplicates (fun r ω => ω r) (stoppingNumber (fun r ω => ω r) 2 w ω) ω) -
          θ| ≤ studentMultiplier ℓ (stoppingNumber (fun r ω => ω r) 2 w ω) * standardError
            (firstReplicates (fun r ω => ω r) (stoppingNumber (fun r ω => ω r) 2 w ω) ω)})
      (𝓝[>] 0) (𝓝 ℓ) := by
  obtain ⟨P, hind, hlaw, hident, hmean, hvar⟩ := exists_normal_replicates θ one_ne_zero
  have : NullSingletonClass (P.map fun ω : ℕ → ℝ => ω 0) :=
    (hlaw 0).map_eq ▸ nullSingletonClass_gaussianReal one_ne_zero
  exact ⟨P, fun ℓ h0 h1 => tendsto_coverage_stoppingNumber_studentMultiplier measurable_pi_apply
    hind hident hvar hmean le_rfl h0 h1⟩

/-- **With atoms and a fixed minimum the rule can fail.** Let the replicates be independent, and let
each take a value `x ≠ θ` with the probability `p`. The run stops at the first `N ≥ R₀` at which
the standard error is at most `w`, with `R₀ ≥ 1`. Then the probability that the interval of these
`N` replicates contains `θ` is at most `1 - p ^ R₀`, for every `w ≥ 0` and all multipliers. -/
theorem coverage_stoppingNumber_le (ha : ∀ r, Measurable (a r)) (hind : iIndepFun a μ) {x p : ℝ}
    (hx : x ≠ θ) (hp : ∀ r, μ.real {ω | a r ω = x} = p) {R₀ : ℕ} (hR₀ : 1 ≤ R₀) {w : ℝ}
    (hw : 0 ≤ w) (c : ℕ → ℝ) :
    μ.real {ω | |mean (firstReplicates a (stoppingNumber a R₀ w ω) ω) - θ| ≤
      c (stoppingNumber a R₀ w ω) *
        standardError (firstReplicates a (stoppingNumber a R₀ w ω) ω)} ≤ 1 - p ^ R₀ := by
  have : Nonempty (Fin R₀) := ⟨⟨0, by omega⟩⟩
  -- The interval misses `θ` when the first `R₀` replicates are all `x`.
  refine (measureReal_le_one_sub_pow (X := fun r : Fin R₀ => a r)
    (hind.precomp Fin.val_injective) (fun r => ha r) (measurableSet_singleton x)
    (fun r => hp r) fun ω hω hωA => ?_).trans_eq (by rw [Fintype.card_fin])
  have hconst : firstReplicates a R₀ ω = fun _ => x := funext hωA
  have h0 : standardError (firstReplicates a R₀ ω) = 0 := by rw [hconst, standardError_const]
  have hN : stoppingNumber a R₀ w ω = R₀ :=
    le_antisymm (Nat.sInf_le ⟨le_rfl, h0.trans_le hw⟩)
      (stoppingNumber_spec ⟨R₀, le_rfl, h0.trans_le hw⟩).1
  have hω' : |mean (firstReplicates a (stoppingNumber a R₀ w ω) ω) - θ| ≤
    c (stoppingNumber a R₀ w ω) *
      standardError (firstReplicates a (stoppingNumber a R₀ w ω) ω) := hω
  rw [hN, h0, hconst, mean_const, mul_zero] at hω'
  exact hx (sub_eq_zero.1 (abs_nonpos_iff.1 hω'))

end Telescopic
