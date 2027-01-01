import Telescopic.Errors.Interval
import Telescopic.Errors.Maximal

/-!
# Intervals after a random number of replicates

A run can be extended until its error bar is small, so that the number `N` of replicates depends on
the replicates. This file proves that the interval after `N` replicates has the coverage
`P(|Z| ≤ c)` in the limit, with `Z` standard normal, when `N` is close to a number `k` that is fixed
in advance, which means that `N / k` converges to 1 with probability 1. Anscombe (1952) proves this
under convergence in probability. `Stopping.lean` applies it to the rule that reads the error bar.

It leaves out rules for which the ratio has a random limit, such as doubling the number of
replicates until the error bar is small.

Code: `_estimate` in `src/telescopic/results.py`, for a run that was extended.
-/

namespace Telescopic

open MeasureTheory ProbabilityTheory Filter Set
open scoped Topology NNReal Function

variable {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} {a : ℕ → Ω → ℝ} {θ : ℝ}

theorem measurable_comp_nat {E : Type*} [MeasurableSpace E] {f : ℕ → Ω → E} {N : Ω → ℕ}
    (hf : ∀ n, Measurable (f n)) (hN : Measurable N) : Measurable fun ω => f (N ω) ω :=
  (measurable_from_prod_countable_right (f := fun p : ℕ × Ω => f p.1 p.2) hf).comp
    (hN.prodMk measurable_id)

-- If `N` and `k` differ by at most `d`, a difference of two sums reaches `ε` only when a sum over
-- the block of `2 d` variables from `k - d` on reaches `ε / 2`.
theorem exists_block_sum {x : ℕ → ℝ} {N k d : ℕ} {ε : ℝ} (h1 : N ≤ k + d) (h2 : k ≤ N + d)
    (h : ε ≤ |∑ r ∈ Finset.range N, x r - ∑ r ∈ Finset.range k, x r|) :
    ∃ j ≤ 2 * d, ε / 2 ≤ |∑ r ∈ Finset.range j, x (k - d + r)| := by
  have hsplit : ∀ n, k - d ≤ n → ∑ r ∈ Finset.range n, x r =
      ∑ r ∈ Finset.range (k - d), x r + ∑ r ∈ Finset.range (n - (k - d)), x (k - d + r) := by
    intro n hn
    rw [← Finset.sum_range_add, Nat.add_sub_cancel' hn]
  rw [hsplit N (by omega), hsplit k (by omega), add_sub_add_left_eq_sub] at h
  by_contra! hc
  have hN := hc (N - (k - d)) (by omega)
  have hk := hc (k - (k - d)) (by omega)
  have := abs_sub (∑ r ∈ Finset.range (N - (k - d)), x (k - d + r))
    (∑ r ∈ Finset.range (k - (k - d)), x (k - d + r))
  linarith

/-- **Sums at a random time.** Let the variables `X r` be independent with the mean 0 and the same
finite variance. If the numbers `k n` grow without bound and the random numbers `N n / k n` converge
to 1 in probability, then the sums of the first `N n` and of the first `k n` variables, both divided
by `√(k n)`, differ by an amount that converges to 0 in probability. -/
theorem tendstoInMeasure_sum_sub {X : ℕ → Ω → ℝ} (hX : ∀ r, Measurable (X r))
    (h2 : ∀ r, MemLp (X r) 2 μ) (hind : iIndepFun X μ) (h0 : ∀ r, ∫ ω, X r ω ∂μ = 0) {v : ℝ}
    (hv : ∀ r, Var[X r; μ] = v) {N : ℕ → Ω → ℕ} {k : ℕ → ℕ} (hk : Tendsto k atTop atTop)
    (hN : TendstoInMeasure μ (fun n ω => (N n ω : ℝ) / k n) atTop fun _ => 1) :
    TendstoInMeasure μ (fun n ω => (√(k n))⁻¹ * ∑ r ∈ Finset.range (N n ω), X r ω -
      (√(k n))⁻¹ * ∑ r ∈ Finset.range (k n), X r ω) atTop fun _ => 0 := by
  have := hind.isProbabilityMeasure
  have hv0 : 0 ≤ v := hv 0 ▸ variance_nonneg _ _
  rw [tendstoInMeasure_iff_measureReal_norm] at hN ⊢
  intro ε hε
  refine tendsto_order.2 ⟨fun c hc => .of_forall fun n => hc.trans_le measureReal_nonneg,
    fun c hc => ?_⟩
  obtain ⟨δ, hδ, hδc⟩ : ∃ δ > 0, 8 * v / ε ^ 2 * (2 * δ) < c / 2 := by
    refine ⟨c / (4 * (8 * v / ε ^ 2 + 1)), by positivity, ?_⟩
    rw [show 8 * v / ε ^ 2 * (2 * (c / (4 * (8 * v / ε ^ 2 + 1)))) =
      c / 2 * (8 * v / ε ^ 2 / (8 * v / ε ^ 2 + 1)) by field_simp; ring]
    exact mul_lt_of_lt_one_right (by positivity) ((div_lt_one (by positivity)).2 (by linarith))
  have hk' : Tendsto (fun n => (k n : ℝ)) atTop atTop := tendsto_natCast_atTop_atTop.comp hk
  filter_upwards [(hN δ hδ).eventually_lt_const (half_pos hc),
    hk'.eventually_ge_atTop (1 / δ), hk.eventually_gt_atTop 0] with n hn hkn hk0
  have hk0' : (0 : ℝ) < k n := by exact_mod_cast hk0
  set d := ⌈δ * k n⌉₊
  have hd : (d : ℝ) ≤ 2 * δ * k n := by
    have h1 := (Nat.ceil_lt_add_one (by positivity : 0 ≤ δ * k n)).le
    have h2 : 1 ≤ δ * k n := by rwa [div_le_iff₀' hδ] at hkn
    linarith
  have hsub : {ω | ε ≤ ‖(√(k n))⁻¹ * ∑ r ∈ Finset.range (N n ω), X r ω -
      (√(k n))⁻¹ * ∑ r ∈ Finset.range (k n), X r ω - 0‖} ⊆
      {ω | δ ≤ ‖(N n ω : ℝ) / k n - 1‖} ∪ {ω | ∃ j ≤ 2 * d, ε * √(k n) / 2 ≤
        |∑ r ∈ Finset.range j, X (k n - d + r) ω|} := by
    intro ω (hω : ε ≤ _)
    by_cases hδ' : δ ≤ ‖(N n ω : ℝ) / k n - 1‖
    · exact .inl hδ'
    have hdiff : |(N n ω : ℝ) - k n| ≤ d := by
      rw [not_le, Real.norm_eq_abs, div_sub_one hk0'.ne', abs_div, abs_of_pos hk0',
        div_lt_iff₀ hk0'] at hδ'
      exact hδ'.le.trans (Nat.le_ceil _)
    rw [abs_le] at hdiff
    refine .inr (exists_block_sum (x := fun r => X r ω) (N := N n ω) (k := k n) ?_ ?_ ?_)
    · have : (N n ω : ℝ) ≤ k n + d := by linarith
      exact_mod_cast this
    · have : (k n : ℝ) ≤ N n ω + d := by linarith
      exact_mod_cast this
    · rw [sub_zero, ← mul_sub, Real.norm_eq_abs, abs_mul, abs_inv,
        abs_of_nonneg (Real.sqrt_nonneg _), ← div_eq_inv_mul,
        le_div_iff₀ (Real.sqrt_pos.2 hk0')] at hω
      exact hω
  have hmax := measureReal_exists_abs_sum_le (X := fun r => X (k n - d + r)) (fun r => hX _)
    (fun r => h2 _) (hind.precomp (add_right_injective _)) (fun r => h0 _) (fun r => hv _) (2 * d)
    (ε := ε * √(k n) / 2) (by positivity)
  refine ((measureReal_mono hsub).trans (measureReal_union_le _ _)).trans_lt ?_
  have hb : ((2 * d : ℕ) : ℝ) * v / (ε * √(k n) / 2) ^ 2 ≤ 8 * v / ε ^ 2 * (2 * δ) := by
    rw [div_pow, mul_pow, Real.sq_sqrt hk0'.le]
    push_cast
    rw [show 2 * (d : ℝ) * v / (ε ^ 2 * k n / 2 ^ 2) = 8 * v / ε ^ 2 * (d / k n) by
      field_simp; ring]
    exact mul_le_mul_of_nonneg_left ((div_le_iff₀ hk0').2 hd) (by positivity)
  linarith

/-- **Coverage after a random number of replicates.** Let the replicates be independent and
identically distributed with the mean `θ` and a finite and positive variance. Let `N n` be random
numbers of replicates, at least 1 for large `n`, which may depend on the replicates, and let `k n`
be fixed numbers that grow without bound. If `N n / k n` converges to 1 with probability 1, and the
multipliers `c R` converge to `c` as `R` grows, then the probability that the interval of the first
`N n` replicates, with the multiplier `c (N n)`, contains `θ` converges to `P(|Z| ≤ c)` for `Z`
standard normal. -/
theorem tendsto_coverage_random (ha : ∀ r, Measurable (a r)) (hind : iIndepFun a μ)
    (hident : ∀ r, IdentDistrib (a r) (a 0) μ μ) (hv : Var[a 0; μ] ≠ 0)
    (hθ : ∫ ω, a 0 ω ∂μ = θ) {N : ℕ → Ω → ℕ} (hNm : ∀ n, Measurable (N n)) {k : ℕ → ℕ}
    (hk : Tendsto k atTop atTop)
    (hN : ∀ᵐ ω ∂μ, Tendsto (fun n => (N n ω : ℝ) / k n) atTop (𝓝 1))
    (hN1 : ∀ᶠ n in atTop, ∀ᵐ ω ∂μ, 1 ≤ N n ω) {c : ℕ → ℝ} {c' : ℝ}
    (hc : Tendsto c atTop (𝓝 c')) :
    Tendsto (fun n => μ.real {ω | |mean (firstReplicates a (N n ω) ω) - θ| ≤
        c (N n ω) * standardError (firstReplicates a (N n ω) ω)}) atTop
      (𝓝 ((gaussianReal 0 1).real {z | |z| ≤ c'})) := by
  have := hind.isProbabilityMeasure
  have h2 : MemLp (a 0) 2 μ := memLp_two_of_variance_ne_zero (ha 0).aestronglyMeasurable hv
  have hv0 : 0 < Var[a 0; μ] := (variance_nonneg _ _).lt_of_ne' hv
  have hpair : Pairwise ((· ⟂ᵢ[μ] ·) on a) := fun r s hrs => hind.indepFun hrs
  have hkR : Tendsto (fun n => (k n : ℝ)) atTop atTop := tendsto_natCast_atTop_atTop.comp hk
  have hNtop : ∀ᵐ ω ∂μ, Tendsto (fun n => N n ω) atTop atTop := hN.mono fun ω hω => by
    refine tendsto_natCast_atTop_iff.1 ((hω.pos_mul_atTop one_pos hkR).congr' ?_)
    filter_upwards [hkR.eventually_gt_atTop 0] with n hn
    exact div_mul_cancel₀ _ hn.ne'
  -- The centered replicates and their scaled sums.
  set X : ℕ → Ω → ℝ := fun r ω => a r ω - θ
  have hXm : ∀ r, Measurable (X r) := fun r => (ha r).sub_const θ
  have hX2 : ∀ r, MemLp (X r) 2 μ := fun r => ((hident r).memLp_iff.2 h2).sub (memLp_const θ)
  have hXind : iIndepFun X μ := hind.comp (fun _ x => x - θ) fun _ => by fun_prop
  have hX0 : ∀ r, ∫ ω, X r ω ∂μ = 0 := fun r => by
    rw [integral_sub (((hident r).memLp_iff.2 h2).integrable one_le_two) (integrable_const _),
      (hident r).integral_eq, hθ]
    simp
  have hXv : ∀ r, Var[X r; μ] = Var[a 0; μ] := fun r => by
    rw [variance_sub_const (ha r).aestronglyMeasurable, (hident r).variance_eq]
  have hsum : ∀ n, Measurable fun ω => (√(k n))⁻¹ * ∑ r ∈ Finset.range (N n ω), X r ω := fun n =>
    (measurable_comp_nat (f := fun m ω => ∑ r ∈ Finset.range m, X r ω) (fun m => by fun_prop)
      (hNm n)).const_mul _
  have hY : HasLaw id (gaussianReal 0 Var[a 0; μ].toNNReal)
      (gaussianReal 0 Var[a 0; μ].toNNReal) := HasLaw.id
  have hclt := tendstoInDistribution_inv_sqrt_mul_sum_sub hY h2 hind hident
  have hD : TendstoInDistribution
      (fun n ω => (√(k n))⁻¹ * ∑ r ∈ Finset.range (N n ω), X r ω) atTop id (fun _ => μ)
      (gaussianReal 0 Var[a 0; μ].toNNReal) := by
    refine tendstoInDistribution_of_tendstoInMeasure_sub
      (X := fun n ω => (√(k n))⁻¹ * ∑ r ∈ Finset.range (k n), X r ω) _ _ ?_ ?_
      fun n => (hsum n).aemeasurable
    · refine TendstoInDistribution.congr (X := fun n ω => (√(k n))⁻¹ *
        (∑ r ∈ Finset.range (k n), a r ω - k n * ∫ ω, a 0 ω ∂μ)) (fun n => ?_) .rfl
        ⟨fun n => hclt.forall_aemeasurable (k n), hclt.aemeasurable_limit, hclt.tendsto.comp hk⟩
      exact ae_of_all _ fun ω => by simp [X, hθ, Finset.sum_sub_distrib]
    · exact tendstoInMeasure_sum_sub hXm hX2 hXind hX0 hXv hk
        (tendstoInMeasure_of_tendsto_ae (fun n => by
          have := hNm n
          exact Measurable.aestronglyMeasurable (by fun_prop)) hN)
  -- The scaled standard error.
  set V : ℕ → Ω → ℝ := fun n ω =>
    √((N n ω : ℝ) / k n) * √(sampleVariance (firstReplicates a (N n ω) ω))
  have hVm : ∀ n, Measurable (V n) := fun n => by
    have h1 := (measurable_comp_nat (fun m => measurable_sampleVariance.comp
      (measurable_firstReplicates ha m)) (hNm n)).sqrt
    have := hNm n
    exact Measurable.mul (by fun_prop) h1
  have hV : TendstoInMeasure μ V atTop fun _ => √Var[a 0; μ] := by
    refine tendstoInMeasure_of_tendsto_ae (fun n => (hVm n).aestronglyMeasurable) ?_
    filter_upwards [hN, hNtop, ae_tendsto_sampleVariance h2 hpair hident] with ω h1 h3 h4
    have h := h1.sqrt.mul (h4.comp h3).sqrt
    rwa [Real.sqrt_one, one_mul] at h
  have hC : TendstoInMeasure μ (fun n ω => c (N n ω)) atTop fun _ => c' := by
    refine tendstoInMeasure_of_tendsto_ae (fun n =>
      (measurable_from_nat.comp (hNm n)).aestronglyMeasurable) ?_
    filter_upwards [hNtop] with ω h1 using hc.comp h1
  have hlim := tendsto_coverage_of_scaled (σ := √Var[a 0; μ]) (Real.sqrt_pos.2 hv0)
    (by rwa [Real.sq_sqrt hv0.le]) hD hV (fun n => (hVm n).aemeasurable) hC
    fun n => (measurable_from_nat.comp (hNm n)).aemeasurable
  refine hlim.congr' ?_
  filter_upwards [hN1, hkR.eventually_gt_atTop 0] with n hn hkn
  refine measureReal_congr ?_
  filter_upwards [hn] with ω hω
  have hN0 : (0 : ℝ) < N n ω := by exact_mod_cast hω
  have hS : ∑ r ∈ Finset.range (N n ω), X r ω =
      N n ω * (mean (firstReplicates a (N n ω) ω) - θ) := by
    rw [mean_firstReplicates]
    simp only [X, Finset.sum_sub_distrib, Finset.sum_const, Finset.card_range, nsmul_eq_mul]
    field_simp
  have hV' : V n ω = (√(k n))⁻¹ * N n ω * standardError (firstReplicates a (N n ω) ω) := by
    have h := sqrt_mul_standardError (N n ω) (firstReplicates a (N n ω) ω)
    simp only [V]
    rw [← h, Real.sqrt_div hN0.le, div_eq_inv_mul, mul_assoc, ← mul_assoc √(N n ω : ℝ),
      Real.mul_self_sqrt hN0.le, mul_assoc]
  have hp : 0 < (√(k n))⁻¹ * N n ω := mul_pos (inv_pos.2 (Real.sqrt_pos.2 hkn)) hN0
  change |(√(k n))⁻¹ * ∑ r ∈ Finset.range (N n ω), X r ω| ≤ c (N n ω) * V n ω ↔
    |mean (firstReplicates a (N n ω) ω) - θ| ≤
      c (N n ω) * standardError (firstReplicates a (N n ω) ω)
  rw [hS, hV', ← mul_assoc, abs_mul, abs_of_pos hp, mul_left_comm, mul_le_mul_iff_right₀ hp]

end Telescopic
