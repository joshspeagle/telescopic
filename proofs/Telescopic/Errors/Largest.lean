import Telescopic.Errors.Mean

/-!
# The largest share of one replicate in the variance

The diagnostics report the largest share that one replicate has in the sample variance, and warn
when it is large. This file proves that the share tends to 0 as the number of replicates grows when
the values have a finite variance. So a share that stays large points to heavy tails, or to a
number of replicates that is still small for these values.

The step behind it holds for every integrable quantity `v`. Among `R` independent copies of it, the
largest is a vanishing share of `R`. The other files of this folder use it for the leverages and for
the jackknife.

The results are about the limit. They give no rate, and a small share does not show that the
variance is finite.

Code: `variance_share` in `src/telescopic/diagnostics.py`.
-/

namespace Telescopic

open MeasureTheory ProbabilityTheory Filter Finset
open scoped Topology Function

theorem eventually_forall_le_of_tendsto_div {v : ℕ → ℝ}
    (hv : Tendsto (fun n : ℕ => v n / n) atTop (𝓝 0)) {δ : ℝ} (hδ : 0 < δ) :
    ∀ᶠ R : ℕ in atTop, ∀ r < R, v r ≤ δ * R := by
  obtain ⟨m, hm⟩ := eventually_atTop.1 ((hv.eventually_lt_const hδ).and (eventually_gt_atTop 0))
  have h1 : ∀ᶠ R : ℕ in atTop, ∀ r ∈ range m, v r ≤ δ * R :=
    (eventually_all_finset _).2 fun r _ =>
      (tendsto_natCast_atTop_atTop.const_mul_atTop hδ).eventually_ge_atTop _
  filter_upwards [h1] with R hR r hr
  rcases lt_or_ge r m with h | h
  · exact hR r (mem_range.2 h)
  · have h2 := hm r h
    rw [div_lt_iff₀ (Nat.cast_pos.2 h2.2)] at h2
    exact h2.1.le.trans (by gcongr)

theorem tendsto_div_of_tendsto_average {v : ℕ → ℝ} {a : ℝ}
    (h : Tendsto (fun n : ℕ => (∑ i ∈ range n, v i) / n) atTop (𝓝 a)) :
    Tendsto (fun n : ℕ => v n / n) atTop (𝓝 0) := by
  have h1 := h.comp (tendsto_add_atTop_nat 1)
  have h2 : Tendsto (fun n : ℕ => ((n + 1 : ℕ) : ℝ) / n) atTop (𝓝 1) := by
    simpa using (tendsto_natCast_div_add_atTop (1 : ℝ)).inv₀ one_ne_zero
  have h3 := (h1.mul h2).sub h
  rw [mul_one, sub_self] at h3
  refine h3.congr' ?_
  filter_upwards [eventually_gt_atTop 0] with n hn
  simp only [Function.comp_apply, sum_range_succ]
  push_cast
  field_simp
  ring

variable {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω}

/-- **The largest of `R` values is a vanishing share of `R`.** Let `V_0, V_1, ...` be pairwise
independent and identically distributed, with a finite mean. Then, with probability 1, for every
`δ > 0` all of `V_0, ..., V_(R-1)` are at most `δ R` once `R` is large enough. For `V = |v|²` this
says that the largest `|v_r|²` divided by `R` tends to 0 when `|v|²` has a finite mean. -/
theorem ae_eventually_forall_le {V : ℕ → Ω → ℝ} (hV : Integrable (V 0) μ)
    (hind : Pairwise ((· ⟂ᵢ[μ] ·) on V)) (hid : ∀ r, IdentDistrib (V r) (V 0) μ μ) :
    ∀ᵐ ω ∂μ, ∀ δ > 0, ∀ᶠ R : ℕ in atTop, ∀ r < R, V r ω ≤ δ * R := by
  filter_upwards [strong_law_ae_real V hV hind hid] with ω hω δ hδ
  exact eventually_forall_le_of_tendsto_div (tendsto_div_of_tendsto_average hω) hδ

open Classical in
/-- The largest share of one value in the spread of the values `a`: the largest of the squared
deviations from the mean, divided by their sum. It is 0 when the spread is at most the allowance
`n (ρ |a_n|)²` for rounding at some value `a_n`. The code takes `ρ` as 8 times the spacing of
floating point numbers at 1. -/
noncomputable def varianceShare {N : Type*} [Fintype N] (ρ : ℝ) (a : N → ℝ) : ℝ :=
  if ∀ n, Fintype.card N * (ρ * |a n|) ^ 2 < spread a
  then ⨆ n, (a n - mean a) ^ 2 / spread a else 0

section Finite

variable {N : Type*} [Fintype N]

theorem varianceShare_nonneg (ρ : ℝ) (a : N → ℝ) : 0 ≤ varianceShare ρ a := by
  unfold varianceShare
  split_ifs
  · exact Real.iSup_nonneg fun n => div_nonneg (sq_nonneg _) (spread_nonneg a)
  · exact le_rfl

/-- The test for heavy tails of the control variates asks whether the largest share exceeds one
half. -/
theorem heavyTail_iff (ρ : ℝ) (a : N → ℝ) : HeavyTail ρ a ↔ 1 / 2 < varianceShare ρ a := by
  unfold HeavyTail varianceShare
  split_ifs with h
  · simp only [h, implies_true, true_and]
    constructor
    · rintro ⟨n, hn⟩
      have h0 : 0 < spread a := lt_of_le_of_lt (by positivity) (h n)
      refine lt_of_lt_of_le ?_ (le_ciSup (Set.finite_range _).bddAbove n)
      rw [lt_div_iff₀ h0]
      linarith
    · intro hs
      cases isEmpty_or_nonempty N
      · norm_num at hs
      · obtain ⟨n, hn⟩ := exists_lt_of_lt_ciSup hs
        have h0 : 0 < spread a := lt_of_le_of_lt (by positivity) (h n)
        rw [lt_div_iff₀ h0] at hn
        exact ⟨n, by linarith⟩
  · simp only [h, false_and, false_iff]
    norm_num

end Finite

/-- **The largest share of one replicate tends to 0.** Let the values `V_0, V_1, ...` be pairwise
independent and identically distributed, with a finite variance. Then, with probability 1, the
largest share of one value in the spread of the first `R` tends to 0 as `R` grows, for every
allowance `ρ` for rounding. Values without variance have the share 0. -/
theorem ae_tendsto_varianceShare [IsProbabilityMeasure μ] {V : ℕ → Ω → ℝ} (hV : MemLp (V 0) 2 μ)
    (hind : Pairwise ((· ⟂ᵢ[μ] ·) on V)) (hid : ∀ r, IdentDistrib (V r) (V 0) μ μ) (ρ : ℝ) :
    ∀ᵐ ω ∂μ, Tendsto (fun R : ℕ => varianceShare ρ fun r : Fin R => V r ω) atTop (𝓝 0) := by
  have hsq : Measurable fun x : ℝ => x ^ 2 := by fun_prop
  rcases (variance_nonneg (V 0) μ).eq_or_lt with h0 | h0
  · -- all values are equal
    have h1 : ∀ᵐ ω ∂μ, ∀ r, V r ω = ∫ ω, V 0 ω ∂μ := ae_all_iff.2 fun r => by
      have h2 := ae_eq_integral_of_variance_eq_zero ((hid r).memLp_iff.2 hV)
        ((hid r).variance_eq.trans h0.symm)
      rwa [(hid r).integral_eq] at h2
    filter_upwards [h1] with ω hω
    exact tendsto_const_nhds.congr fun R => by simp [varianceShare, hω, spread_const]
  filter_upwards [ae_tendsto_sampleMean (hV.integrable one_le_two) hind hid,
    ae_tendsto_spread_div hV hind hid,
    ae_eventually_forall_le hV.integrable_sq (fun _ _ hij => (hind hij).comp hsq hsq)
      fun r => (hid r).comp hsq] with ω h1 hs h3
  refine tendsto_order.2 ⟨fun _ h => .of_forall fun R => h.trans_le (varianceShare_nonneg _ _),
    fun ε' hε' => ?_⟩
  obtain ⟨ε, hε, hεε'⟩ := exists_between hε'
  obtain ⟨v, hv⟩ : ∃ v, v = Var[V 0; μ] := ⟨_, rfl⟩
  rw [← hv] at h0 hs
  have hδ : 0 < ε * v / 8 := by positivity
  simp only [Function.comp_apply] at h3
  filter_upwards [h3 _ hδ, hs.eventually_const_lt (half_lt_self h0),
    (h1.pow 2).eventually_lt_const (lt_add_one _), eventually_gt_atTop 0,
    (tendsto_natCast_atTop_atTop.const_mul_atTop hδ).eventually_ge_atTop
      ((∫ ω, V 0 ω ∂μ) ^ 2 + 1)] with R hR1 hR2 hR3 hR4 hR5
  rw [lt_div_iff₀ (Nat.cast_pos.2 hR4)] at hR2
  have hs0 : 0 < spread (firstReplicates V R ω) := lt_trans (by positivity) hR2
  refine lt_of_le_of_lt ?_ hεε'
  unfold varianceShare
  split_ifs
  · refine Real.iSup_le (fun r => (div_le_iff₀ hs0).2 ?_) hε.le
    change (V r ω - mean (firstReplicates V R ω)) ^ 2 ≤ _
    nlinarith [hR1 r r.isLt, mul_le_mul_of_nonneg_left hR2.le hε.le,
      sq_nonneg (V r ω + mean (firstReplicates V R ω))]
  · exact hε.le

end Telescopic
