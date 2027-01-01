import Mathlib.Analysis.Complex.ExponentialBounds
import Mathlib.Analysis.SpecialFunctions.ImproperIntegrals
import Mathlib.Analysis.SpecialFunctions.Trigonometric.DerivHyp
import Telescopic.Kernels.FirstHit

/-!
# The tail index that Hill's estimate reads

The `tail` warning fires when Hill's estimate of the tail index of `τ - L + 1`, from the largest
tenth of the values, is below 2. This file studies the same index for a law in place of a sample:
one over the mean of `log (T / u)` over the outcomes above the threshold `u`. `TailLimit.lean` shows
that the estimate tends to it for a law without atoms, and to a multiple of it for a law with atoms.

For a power tail the index is the exponent at every threshold. An exponential tail has an index of
at least `log (1 / s)` at the threshold that a share `s` exceeds, whatever its rate. At the share
`1 / 10` of the code this is above 2. For a geometric law the bound has a factor that is close to 1
for slow meetings and small for quick ones.

Code: `hill` in `src/telescopic/diagnostics.py`, `tail_index` in `Result._diagnostics`,
`src/telescopic/results.py`.
-/

namespace Telescopic

open MeasureTheory ProbabilityTheory Set
open scoped ENNReal

variable {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} {T : Ω → ℝ} {u : ℝ}

/-- The mean of `log (T / u)` over the outcomes with `T > u`. -/
noncomputable def logExcess (μ : Measure Ω) (T : Ω → ℝ) (u : ℝ) : ℝ :=
  ∫ ω, Real.log (T ω / u) ∂μ[|{ω | u < T ω}]

/-- The tail index of `T` at the threshold `u`: one over the mean of `log (T / u)` over the outcomes
with `T > u`. Hill's estimate from the `k` largest values of a sample without ties is this index for
the sample, with the threshold that `k` of the values exceed. -/
noncomputable def tailIndex (μ : Measure Ω) (T : Ω → ℝ) (u : ℝ) : ℝ := (logExcess μ T u)⁻¹

theorem ae_cond_lt (hT : Measurable T) : ∀ᵐ ω ∂μ[|{ω | u < T ω}], u < T ω :=
  ae_cond_mem (measurableSet_lt measurable_const hT)

theorem integrable_cond {f : Ω → ℝ} (hf : Integrable f μ) (s : Set Ω) : Integrable f μ[|s] := by
  obtain h | h := eq_or_ne (μ s) 0
  · simp [cond_eq_zero_of_meas_eq_zero h]
  · exact hf.restrict.smul_measure (ENNReal.inv_ne_top.2 h)

theorem integrable_max_log (hTm : Measurable T) (hT : Integrable T μ) (u : ℝ) :
    Integrable (fun ω => max 0 (Real.log (T ω / u))) μ := by
  refine (hT.div_const u).norm.mono' (measurable_const.max
    (Real.measurable_log.comp (hTm.div_const u))).aestronglyMeasurable (ae_of_all _ fun ω => ?_)
  rw [Real.norm_of_nonneg (le_max_left _ _), ← Real.log_abs]
  exact max_le (norm_nonneg _) (Real.log_le_self (abs_nonneg _))

theorem integrable_log_cond (hTm : Measurable T) (hT : Integrable T μ) (hu : 0 < u) :
    Integrable (fun ω => Real.log (T ω / u)) μ[|{ω | u < T ω}] :=
  (integrable_cond (integrable_max_log hTm hT u) _).congr <| (ae_cond_lt hTm).mono fun _ hω =>
    max_eq_right (Real.log_nonneg ((one_le_div hu).2 (le_of_lt hω)))

/-- **The index from the mean excess.** Let `T` have a finite mean and let `u > 0`. Then one over
the tail index at `u` is at most the mean of `T - u` over the outcomes with `T > u`, divided by
`u`. -/
theorem logExcess_le (hTm : Measurable T) (hT : Integrable T μ) (hu : 0 < u) :
    logExcess μ T u ≤ (∫ ω, (T ω - u) ∂μ[|{ω | u < T ω}]) / u := by
  rw [← integral_div]
  refine integral_mono_ae (integrable_log_cond hTm hT hu)
    (((integrable_cond hT _).sub (integrable_const u)).div_const u) ?_
  filter_upwards [ae_cond_lt hTm] with ω hω
  have h1 : 0 < T ω / u := div_pos (hu.trans hω) hu
  refine (Real.log_le_sub_one_of_pos h1).trans_eq ?_
  field_simp

variable [IsProbabilityMeasure μ]

theorem logExcess_pos (hTm : Measurable T) (hT : Integrable T μ) (hu : 0 < u)
    (hpos : μ {ω | u < T ω} ≠ 0) : 0 < logExcess μ T u := by
  have : IsProbabilityMeasure μ[|{ω | u < T ω}] := cond_isProbabilityMeasure hpos
  have hlog : ∀ᵐ ω ∂μ[|{ω | u < T ω}], 0 < Real.log (T ω / u) :=
    (ae_cond_lt hTm).mono fun ω hω => Real.log_pos ((one_lt_div hu).2 hω)
  have h0 := hlog.mono fun _ h => h.le
  refine (integral_nonneg_of_ae h0).lt_of_ne fun h => ?_
  obtain ⟨ω, h1, h2⟩ := (hlog.and ((integral_eq_zero_iff_of_nonneg_ae h0
    (integrable_log_cond hTm hT hu)).1 h.symm)).exists
  exact h1.ne' h2

/-! ### Exponential and Pareto tails -/

theorem integral_of_exp_tail {ν : Measure Ω} [IsProbabilityMeasure ν] {Y : Ω → ℝ}
    (hY : Measurable Y) (h0 : 0 ≤ᵐ[ν] Y) {a : ℝ} (ha : 0 < a)
    (h : ∀ x, 0 < x → ν.real {ω | x < Y ω} = Real.exp (-a * x)) : ∫ ω, Y ω ∂ν = 1 / a := by
  have hint := integrableOn_exp_mul_Ioi (neg_lt_zero.2 ha) 0
  rw [integral_eq_lintegral_of_nonneg_ae h0 hY.aestronglyMeasurable,
    lintegral_eq_lintegral_meas_lt ν h0 hY.aemeasurable,
    setLIntegral_congr_fun (g := fun x => ENNReal.ofReal (Real.exp (-a * x))) measurableSet_Ioi
      fun x hx => by beta_reduce; rw [← h x hx, ofReal_measureReal],
    ← ofReal_integral_eq_lintegral_ofReal hint (ae_of_all _ fun _ => (Real.exp_pos _).le),
    integral_exp_mul_Ioi (neg_lt_zero.2 ha)]
  simp [ha.le]

omit [IsProbabilityMeasure μ] in
theorem measure_ne_zero_of_real {s : Set Ω} {p : ℝ} (hp : 0 < p) (h : μ.real s = p) : μ s ≠ 0 :=
  fun h0 => by rw [measureReal_def, h0] at h; exact hp.ne h

omit [IsProbabilityMeasure μ] in
theorem cond_real_lt (hT : Measurable T) {A : Set Ω} {v : ℝ}
    (h : {ω | u < T ω} ∩ A = {ω | v < T ω}) :
    μ[|{ω | u < T ω}].real A = μ.real {ω | v < T ω} / μ.real {ω | u < T ω} := by
  rw [measureReal_def, cond_apply (measurableSet_lt measurable_const hT), h, ENNReal.toReal_mul,
    ENNReal.toReal_inv, div_eq_inv_mul]
  rfl

theorem pos_and_integrable_exponential (hTm : Measurable T) {lam : ℝ} (hlam : 0 < lam)
    (h : ∀ t, 0 ≤ t → μ.real {ω | t < T ω} = Real.exp (-lam * t)) :
    (∀ᵐ ω ∂μ, 0 < T ω) ∧ Integrable T μ := by
  have h0 : ∀ᵐ ω ∂μ, 0 < T ω := (prob_compl_eq_zero_iff (measurableSet_lt measurable_const hTm)).2
    (by simpa [measureReal_def, ENNReal.toReal_eq_one_iff] using h 0 le_rfl)
  refine ⟨h0, ?_⟩
  by_contra hn
  have := integral_of_exp_tail hTm (h0.mono fun _ h => h.le) hlam fun x hx => h x hx.le
  rw [integral_undef hn] at this
  exact (one_div_pos.2 hlam).ne this

/-- **Exponential tails do not cross the threshold.** Let `P(T > t) = exp(-λ t)` for `t ≥ 0`. Let a
share `s` of the mass lie above `u`, that is `P(T > u) = s < 1`. Then the tail index at `u` is at
least `log (1 / s)`, whatever the rate `λ`. At `s = 1 / 10` this is above 2. -/
theorem log_le_tailIndex_exponential (hTm : Measurable T) {lam : ℝ} (hlam : 0 < lam)
    (h : ∀ t, 0 ≤ t → μ.real {ω | t < T ω} = Real.exp (-lam * t)) (hu : 0 < u) :
    Real.log (1 / μ.real {ω | u < T ω}) ≤ tailIndex μ T u := by
  have hT := (pos_and_integrable_exponential hTm hlam h).2
  have hs := h u hu.le
  have hpos := measure_ne_zero_of_real (Real.exp_pos _) hs
  have := cond_isProbabilityMeasure hpos
  have hmean : ∫ ω, (T ω - u) ∂μ[|{ω | u < T ω}] = 1 / lam := by
    refine integral_of_exp_tail (by fun_prop)
      ((ae_cond_lt hTm).mono fun ω hω => sub_nonneg.2 (le_of_lt hω)) hlam fun x hx => ?_
    rw [cond_real_lt (v := u + x) hTm, h _ (by positivity), hs, ← Real.exp_sub]
    · ring_nf
    · ext ω
      simp only [mem_inter_iff, mem_ofPred_eq]
      constructor
      · rintro ⟨_, h2⟩; linarith
      · intro h2; constructor <;> linarith
  rw [hs, one_div, ← Real.exp_neg, Real.log_exp, tailIndex,
    le_inv_comm₀ (by nlinarith) (logExcess_pos hTm hT hu hpos)]
  refine (logExcess_le hTm hT hu).trans_eq ?_
  rw [hmean]
  field_simp

/-- At the share `1 / 10` that the code takes, `log (1 / s)` is above the threshold 2. -/
theorem two_lt_log_ten : 2 < Real.log (1 / (1 / 10)) := by
  rw [Real.lt_log_iff_exp_lt (by norm_num), show (2 : ℝ) = 1 + 1 by norm_num, Real.exp_add]
  have := Real.exp_one_lt_d9
  have := Real.exp_pos 1
  nlinarith

/-- **The index of a Pareto tail.** Let `P(T > t) = (t / t₀) ^ (-a)` for `t ≥ t₀`, with `t₀ > 0` and
`a > 0`. Then the tail index at every threshold `u ≥ t₀` is `a`. -/
theorem tailIndex_pareto (hTm : Measurable T) {a t₀ : ℝ} (ha : 0 < a) (ht₀ : 0 < t₀)
    (h : ∀ t, t₀ ≤ t → μ.real {ω | t < T ω} = (t / t₀) ^ (-a)) (hu : t₀ ≤ u) :
    tailIndex μ T u = a := by
  have hu0 := ht₀.trans_le hu
  have := cond_isProbabilityMeasure
    (measure_ne_zero_of_real (Real.rpow_pos_of_pos (div_pos hu0 ht₀) _) (h u hu))
  rw [tailIndex, logExcess, integral_of_exp_tail (a := a) (by fun_prop) ?_ ha fun x hx => ?_]
  · simp
  · exact (ae_cond_lt hTm).mono fun ω hω =>
      Real.log_nonneg ((one_le_div hu0).2 (le_of_lt hω))
  have hx1 : u ≤ u * Real.exp x := le_mul_of_one_le_right hu0.le (Real.one_le_exp hx.le)
  rw [cond_real_lt (v := u * Real.exp x) hTm, h _ (hu.trans hx1), h u hu,
    ← Real.div_rpow (by positivity) (by positivity), Real.rpow_def_of_pos (by positivity)]
  · congr 1
    rw [show u * Real.exp x / t₀ / (u / t₀) = Real.exp x by field_simp, Real.log_exp]
    ring
  · ext ω
    simp only [mem_inter_iff, mem_ofPred_eq]
    constructor
    · rintro ⟨h1, h2⟩
      have := (Real.lt_log_iff_exp_lt (div_pos (hu0.trans h1) hu0)).1 h2
      rwa [lt_div_iff₀ hu0, mul_comm] at this
    · intro h2
      have h1 := hx1.trans_lt h2
      refine ⟨h1, (Real.lt_log_iff_exp_lt (div_pos (hu0.trans h1) hu0)).2 ?_⟩
      rwa [lt_div_iff₀ hu0, mul_comm]

/-! ### Geometric tails -/

theorem log_one_div_le {ρ : ℝ} (h0 : 0 < ρ) (h1 : ρ < 1) :
    Real.log (1 / ρ) ≤ (1 - ρ) * (1 + ρ) / (2 * ρ) := by
  have h : 0 ≤ Real.log (1 / ρ) := Real.log_nonneg ((one_le_div h0).2 h1.le)
  refine (Real.self_le_sinh_iff.2 h).trans_eq ?_
  rw [Real.sinh_log (by positivity)]
  field_simp
  ring

theorem integral_geometric {N : Ω → ℕ} (hN : Measurable N) {ρ : ℝ} (hρ : ρ ∈ Ioo 0 1)
    (h : ∀ n : ℕ, μ.real {ω | n < N ω} = ρ ^ n) :
    Integrable (fun ω => (N ω : ℝ)) μ ∧ ∫ ω, (N ω : ℝ) ∂μ = 1 / (1 - ρ) := by
  have hm : AEStronglyMeasurable (fun ω => (N ω : ℝ)) μ :=
    (measurable_from_nat.comp hN).aestronglyMeasurable
  have h0 : 0 ≤ᵐ[μ] fun ω => (N ω : ℝ) := ae_of_all _ fun _ => Nat.cast_nonneg _
  have h1 : ∫⁻ ω, ENNReal.ofReal (N ω) ∂μ = ENNReal.ofReal (1 - ρ)⁻¹ := by
    have h2 := lintegral_sum_range μ hN fun _ => 1
    simp only [Finset.sum_const, Finset.card_range, nsmul_eq_mul, mul_one, one_mul,
      Nat.succ_le_iff] at h2
    have h3 : ∀ j : ℕ, μ {ω | j < N ω} = ENNReal.ofReal (ρ ^ j) := fun j => by
      rw [← h, ofReal_measureReal]
    simp only [ENNReal.ofReal_natCast, h2, h3]
    rw [← ENNReal.ofReal_tsum_of_nonneg (fun j => (pow_pos hρ.1 j).le)
      (summable_geometric_of_lt_one hρ.1.le hρ.2), tsum_geometric_of_lt_one hρ.1.le hρ.2]
  refine ⟨⟨hm, ?_⟩, ?_⟩
  · rw [hasFiniteIntegral_iff_ofReal h0, h1]
    exact ENNReal.ofReal_lt_top
  · rw [integral_eq_lintegral_of_nonneg_ae h0 hm, h1,
      ENNReal.toReal_ofReal (inv_nonneg.2 (sub_nonneg.2 hρ.2.le)), one_div]

omit [IsProbabilityMeasure μ] in
theorem cond_geometric {N : Ω → ℕ} (hN : Measurable N) {ρ : ℝ} (hρ : 0 < ρ)
    (h : ∀ n : ℕ, μ.real {ω | n < N ω} = ρ ^ n) (n j : ℕ) :
    μ[|{ω | (n : ℝ) < N ω}].real {ω | j < N ω - n} = ρ ^ j := by
  have hT : Measurable fun ω => (N ω : ℝ) := measurable_from_nat.comp hN
  rw [cond_real_lt (v := (n + j : ℕ)) hT]
  · simp only [Nat.cast_lt, h, pow_add]
    exact mul_div_cancel_left₀ _ (pow_pos hρ n).ne'
  · ext ω
    simp only [mem_inter_iff, mem_ofPred_eq, Nat.cast_lt]
    omega

/-- **Geometric tails.** Let `N` take the values 1, 2, and so on with `P(N > n) = ρ ^ n` for a `ρ`
in `(0, 1)`, as the number of steps `τ - L` does when every step after the lag meets with
probability `1 - ρ`. Let `s` be the share `P(N > n)` above the threshold `n ≥ 1`. Then the tail
index of `N` at `n` is at least `log (1 / s) * 2 ρ / (1 + ρ)`. The factor `2 ρ / (1 + ρ)` comes from
the spacing of the whole numbers and is close to 1 for slow meetings. At `s = 1 / 10` and for
`ρ ≥ 4 / 5` the bound is above 2. For a small `ρ` the index of `N` can be below 2, as in
`Example.exists_light_tail_below_two`. The code reads `τ - L + 1`, which is `N + 1`, and
`log_mul_le_tailIndex_meeting` is about that value. -/
theorem log_mul_le_tailIndex_geometric {N : Ω → ℕ} (hN : Measurable N) {ρ : ℝ} (hρ : ρ ∈ Ioo 0 1)
    (h : ∀ n : ℕ, μ.real {ω | n < N ω} = ρ ^ n) {n : ℕ} (hn : 1 ≤ n) :
    Real.log (1 / μ.real {ω | n < N ω}) * (2 * ρ / (1 + ρ)) ≤
      tailIndex μ (fun ω => (N ω : ℝ)) n := by
  have hT : Measurable fun ω => (N ω : ℝ) := measurable_from_nat.comp hN
  have hint := (integral_geometric hN hρ h).1
  obtain ⟨h0, h1⟩ := hρ
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  have h1' : 0 < 1 - ρ := sub_pos.2 h1
  have hpos : μ {ω | (n : ℝ) < N ω} ≠ 0 := by
    simpa only [Nat.cast_lt] using measure_ne_zero_of_real (pow_pos h0 n) (h n)
  have := cond_isProbabilityMeasure hpos
  have hle := logExcess_le hT hint hn'
  have hmean : ∫ ω, ((N ω : ℝ) - n) ∂μ[|{ω | (n : ℝ) < N ω}] = 1 / (1 - ρ) := by
    rw [← (integral_geometric (hN.sub_const n) ⟨h0, h1⟩ (cond_geometric hN h0 h n)).2]
    exact integral_congr_ae ((ae_cond_lt hT).mono fun ω hω =>
      (Nat.cast_sub (Nat.cast_le.1 (le_of_lt hω))).symm)
  rw [hmean] at hle
  have hlog := log_one_div_le h0 h1
  calc Real.log (1 / μ.real {ω | n < N ω}) * (2 * ρ / (1 + ρ))
      = n * (Real.log (1 / ρ) * (2 * ρ / (1 + ρ))) := by
        rw [h, ← one_div_pow, Real.log_pow, mul_assoc]
    _ ≤ n * (1 - ρ) := by
        refine mul_le_mul_of_nonneg_left ?_ hn'.le
        calc Real.log (1 / ρ) * (2 * ρ / (1 + ρ))
            ≤ (1 - ρ) * (1 + ρ) / (2 * ρ) * (2 * ρ / (1 + ρ)) := by gcongr
          _ = 1 - ρ := by field_simp
    _ ≤ tailIndex μ (fun ω => (N ω : ℝ)) n := by
        rw [tailIndex, le_inv_comm₀ (by positivity) (logExcess_pos hT hint hn' hpos)]
        refine hle.trans_eq ?_
        field_simp

/-- **Geometric meeting times as the code reads them.** Let `N`, the number of steps `τ - L`, be as
in `log_mul_le_tailIndex_geometric`. The code reads the value `N + 1`. Let `s` be the share
`P(N > n)` of these values above the threshold `n + 1`, with `n ≥ 1`. Then the tail index of `N + 1`
at `n + 1` is at least `log (1 / s) * 2 ρ / (1 + ρ)`, which is above 2 at `s = 1 / 10` for
`ρ ≥ 4 / 5`. The added 1 raises the index. -/
theorem log_mul_le_tailIndex_meeting {N : Ω → ℕ} (hN : Measurable N) {ρ : ℝ} (hρ : ρ ∈ Ioo 0 1)
    (h : ∀ n : ℕ, μ.real {ω | n < N ω} = ρ ^ n) {n : ℕ} (hn : 1 ≤ n) :
    Real.log (1 / μ.real {ω | n < N ω}) * (2 * ρ / (1 + ρ)) ≤
      tailIndex μ (fun ω => (N ω : ℝ) + 1) (n + 1) := by
  have hT : Measurable fun ω => (N ω : ℝ) := measurable_from_nat.comp hN
  have hint := (integral_geometric hN hρ h).1
  have hset : {ω | (n : ℝ) + 1 < (N ω : ℝ) + 1} = {ω | (n : ℝ) < N ω} := by ext; simp
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  have hpos : μ {ω | (n : ℝ) < N ω} ≠ 0 := by
    simpa only [Nat.cast_lt] using measure_ne_zero_of_real (pow_pos hρ.1 n) (h n)
  have hT1 : Measurable fun ω => (N ω : ℝ) + 1 := hT.add_const 1
  have hint1 : Integrable (fun ω => (N ω : ℝ) + 1) μ := hint.add (integrable_const 1)
  refine (log_mul_le_tailIndex_geometric hN hρ h hn).trans
    (inv_anti₀ (logExcess_pos hT1 hint1 (by positivity) (by rwa [hset])) ?_)
  have h1 := integrable_log_cond hT1 hint1 (u := (n : ℝ) + 1) (by positivity)
  unfold logExcess
  rw [hset] at h1 ⊢
  refine integral_mono_ae h1 (integrable_log_cond hT hint hn') ?_
  filter_upwards [ae_cond_lt (μ := μ) (u := (n : ℝ)) hT] with ω hω
  refine Real.log_le_log (by positivity) ?_
  rw [div_le_div_iff₀ (by positivity) hn']
  nlinarith

end Telescopic
