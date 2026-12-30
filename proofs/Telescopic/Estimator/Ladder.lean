import Telescopic.Estimator.Tails
import Mathlib.Probability.Kernel.Composition.IntegralCompProd

/-!
# A chain with a chosen tail

A chain climbs the integers one step at a time, and falls to 0 at a random time whose tail is
`t ^ (-κ)`. The test function `height` grows as fast as `p` bounded moments allow. This file proves
what `Sharp.lean` needs of the chain and of two copies that move independently: the coupling, the
moments, the convergence of the mean, and the tail of the meeting time.
-/

namespace Telescopic.Ladder

open MeasureTheory ProbabilityTheory Filter
open scoped ENNReal NNReal Topology

/-- The probability of climbing from `a` to `a + 1`. -/
noncomputable def climb (κ : ℝ) (a : ℕ) : ℝ≥0 := ((a : ℝ≥0) / (a + 1)) ^ κ

/-- The probability that a chain started at 1 has not fallen by time `t`. -/
noncomputable def alive (κ : ℝ) (t : ℕ) : ℝ≥0 := ((t : ℝ≥0) + 1) ^ (-κ)

/-- From `a`, climb to `a + 1` with probability `(a / (a + 1)) ^ κ`, and fall to 0 otherwise. The
state 0 is never left. -/
noncomputable def ladder (κ : ℝ) : Kernel ℕ ℕ :=
  Kernel.ofFunOfCountable fun a =>
    climb κ a • Measure.dirac (a + 1) + (1 - climb κ a) • Measure.dirac 0

/-- The initial distribution, 0 or 1 with probability 1/2 each. -/
noncomputable def start : Measure ℕ :=
  (1 / 2 : ℝ≥0) • Measure.dirac 1 + (1 / 2 : ℝ≥0) • Measure.dirac 0

/-- The test function, `a ^ (κ / p)` for `a ≥ 1` and 0 at 0. For `p = ∞` it is 1 for `a ≥ 1`. -/
noncomputable def height (κ : ℝ) (p : ℝ≥0∞) (a : ℕ) : ℝ :=
  if a = 0 then 0 else (a : ℝ) ^ (κ / p.toReal)

variable {κ : ℝ}

theorem climb_le_one (hκ : 0 < κ) (a : ℕ) : climb κ a ≤ 1 := by
  refine NNReal.rpow_le_one (div_le_one_of_le₀ ?_ zero_le) hκ.le
  exact le_add_of_nonneg_right zero_le

theorem alive_le_one (hκ : 0 < κ) (t : ℕ) : alive κ t ≤ 1 :=
  NNReal.rpow_le_one_of_one_le_of_nonpos (by simp) (by linarith)

theorem tendsto_alive (hκ : 0 < κ) : Tendsto (alive κ) atTop (𝓝 0) := by
  rw [← NNReal.tendsto_coe]
  simpa [alive, Function.comp_def] using (tendsto_rpow_neg_atTop hκ).comp
    (tendsto_atTop_add_const_right atTop (1 : ℝ) tendsto_natCast_atTop_atTop)

theorem alive_le (hκ : 0 < κ) {L s t : ℕ} (ht : 1 ≤ t) (h : t ≤ L * (s + 1)) :
    (alive κ s : ℝ≥0∞) ≤ (L : ℝ≥0∞) ^ κ * (t : ℝ≥0∞) ^ (-κ) := by
  have ht0 : (0 : ℝ≥0) < t := by exact_mod_cast ht
  have h' : (t : ℝ≥0) ≤ L * (s + 1) := by exact_mod_cast h
  have hL0 : (L : ℝ≥0) ≠ 0 := by rintro hL; simp [hL, ht0.ne'] at h'
  have key : alive κ s ≤ (L : ℝ≥0) ^ κ * (t : ℝ≥0) ^ (-κ) := by
    calc alive κ s = (L : ℝ≥0) ^ κ * (L * (s + 1)) ^ (-κ) := by
          rw [alive, NNReal.mul_rpow, ← mul_assoc, ← NNReal.rpow_add hL0, add_neg_cancel,
            NNReal.rpow_zero, one_mul]
      _ ≤ _ := mul_le_mul_right (NNReal.rpow_le_rpow_of_nonpos ht0 h' (neg_nonpos.2 hκ.le)) _
  refine (ENNReal.coe_le_coe.2 key).trans_eq ?_
  rw [ENNReal.coe_mul, ENNReal.coe_rpow_of_nonneg _ hκ.le, ENNReal.coe_rpow_of_ne_zero ht0.ne',
    ENNReal.coe_natCast, ENNReal.coe_natCast]

theorem alive_succ (t : ℕ) : alive κ (t + 1) = alive κ t * climb κ (t + 1) := by
  simp only [alive, climb, Nat.cast_add, Nat.cast_one]
  rw [NNReal.div_rpow, NNReal.rpow_neg, NNReal.rpow_neg]
  field_simp

theorem ladder_apply (a : ℕ) : ladder κ a =
    climb κ a • Measure.dirac (a + 1) + (1 - climb κ a) • Measure.dirac 0 := rfl

theorem ladder_zero (hκ : 0 < κ) : ladder κ 0 = Measure.dirac 0 := by
  simp [ladder_apply, climb, NNReal.zero_rpow hκ.ne']

theorem isMarkovKernel_ladder (hκ : 0 < κ) : IsMarkovKernel (ladder κ) := ⟨fun a => ⟨by
  rw [ladder_apply]
  simp only [add_apply, smul_apply, measure_univ, ENNReal.smul_def, smul_eq_mul,
    mul_one]
  rw [← ENNReal.coe_add, add_tsub_cancel_of_le (climb_le_one hκ a), ENNReal.coe_one]⟩⟩

instance : IsProbabilityMeasure start := ⟨by
  simp only [start, add_apply, smul_apply, measure_univ, ENNReal.smul_def,
    smul_eq_mul, mul_one]
  rw [← ENNReal.coe_add]; norm_num⟩

/-- The law of the chain at time `t`: at `t + 1` if it started at 1 and has not fallen, at 0
otherwise. -/
theorem chainLaw_eq (hκ : 0 < κ) (t : ℕ) : chainLaw start (ladder κ) t =
    (1 / 2 * alive κ t) • Measure.dirac (t + 1) + (1 - 1 / 2 * alive κ t) • Measure.dirac 0 := by
  induction t with
  | zero =>
    have h : (1 : ℝ≥0) - 1 / 2 = 1 / 2 := by
      rw [tsub_eq_iff_eq_add_of_le (by norm_num)]; norm_num
    have h0 : alive κ 0 = 1 := by simp [alive]
    rw [h0, mul_one, h]; rfl
  | succ t ih =>
    set c : ℝ≥0 := 1 / 2 * alive κ t
    set r : ℝ≥0 := climb κ (t + 1)
    have hr : r ≤ 1 := climb_le_one hκ _
    have hc : c ≤ 1 := mul_le_one (by norm_num) (alive_le_one hκ t)
    have hcr : 1 / 2 * alive κ (t + 1) = c * r := by rw [alive_succ, mul_assoc]
    have hsum : c * (1 - r) + (1 - c) = 1 - c * r := by
      refine (tsub_eq_of_eq_add ?_).symm
      apply NNReal.eq
      push_cast [NNReal.coe_sub hr, NNReal.coe_sub hc]
      ring
    have hsmul : ∀ (a : ℝ≥0) (ρ : Measure ℕ), ladder κ ∘ₘ (a • ρ) = a • (ladder κ ∘ₘ ρ) :=
      fun a ρ => Measure.comp_smul (a : ℝ≥0∞)
    rw [chainLaw, ih, Measure.comp_add, hsmul, hsmul, Measure.dirac_bind (Kernel.measurable _),
      Measure.dirac_bind (Kernel.measurable _), ladder_zero hκ, ladder_apply, hcr, ← hsum,
      smul_add, smul_smul, smul_smul, add_smul, add_assoc]

theorem chainLaw_ne_zero (hκ : 0 < κ) (t : ℕ) :
    chainLaw start (ladder κ) t {a | a ≠ 0} ≤ 1 / 2 * alive κ t := by
  rw [chainLaw_eq hκ]
  simp [ENNReal.smul_def]

theorem height_zero {p : ℝ≥0∞} : height κ p 0 = 0 := by simp [height]

theorem height_nonneg {p : ℝ≥0∞} (a : ℕ) : 0 ≤ height κ p a := by
  unfold height; split_ifs <;> positivity

theorem height_succ {p : ℝ≥0∞} (a : ℕ) :
    height κ p (a + 1) = ((a : ℝ) + 1) ^ (κ / p.toReal) := by simp [height]

/-- The test function has `p` moments, bounded in time. -/
theorem eLpNorm_height_le (hκ : 0 < κ) {p : ℝ≥0∞} (hp : 1 ≤ p) (t : ℕ) :
    eLpNorm (height κ p) p (chainLaw start (ladder κ) t) ≤ 1 := by
  have hp0 : p ≠ 0 := (zero_lt_one.trans_le hp).ne'
  rcases eq_or_ne p ∞ with rfl | hptop
  · refine (eLpNorm_le_of_ae_bound (C := 1) .of_discrete (ae_of_all _ fun a => ?_)).trans ?_
    · unfold height; split_ifs <;> simp
    · simp
  have hpos : 0 < p.toReal := ENNReal.toReal_pos hp0 hptop
  rw [eLpNorm_eq_lintegral_rpow_eNorm_toReal hp0 hptop .of_discrete, chainLaw_eq hκ]
  refine ENNReal.rpow_le_one ?_ (by positivity)
  rw [lintegral_add_measure, lintegral_smul_measure, lintegral_smul_measure, lintegral_dirac,
    lintegral_dirac, height_zero, height_succ]
  have h1 : ‖((t : ℝ) + 1) ^ (κ / p.toReal)‖ₑ ^ p.toReal =
      ((((t : ℝ≥0) + 1) ^ κ : ℝ≥0) : ℝ≥0∞) := by
    rw [Real.eNorm_eq_ofReal (by positivity), ENNReal.ofReal_rpow_of_nonneg (by positivity) hpos.le,
      ← Real.rpow_mul (by positivity), div_mul_cancel₀ _ hpos.ne', ← ENNReal.ofReal_coe_nnreal]
    norm_cast
  rw [h1]
  have h2 : (1 / 2 * alive κ t) * (((t : ℝ≥0) + 1) ^ κ) = 1 / 2 := by
    rw [alive, mul_assoc, ← NNReal.rpow_add (by positivity), neg_add_cancel, NNReal.rpow_zero,
      mul_one]
  simp only [eNorm_zero, ENNReal.zero_rpow_of_pos hpos, smul_zero, add_zero, ENNReal.smul_def,
    smul_eq_mul]
  rw [← ENNReal.coe_mul, h2]
  norm_num

/-- The mean of the test function converges to 0, its value at the state that is never left. -/
theorem tendsto_mean (hκ : 0 < κ) {p : ℝ≥0∞} (hp : 1 < p) :
    Tendsto (fun t => ∫ a, height κ p a ∂chainLaw start (ladder κ) t) atTop (𝓝 0) := by
  have hβ : 0 < κ * (1 - 1 / p.toReal) := mul_pos hκ (by simpa using exponent_pos le_rfl hp)
  have hmean : ∀ t : ℕ, ∫ a, height κ p a ∂chainLaw start (ladder κ) t =
      1 / 2 * alive (κ * (1 - 1 / p.toReal)) t := fun t => by
    have hint : ∀ (c : ℝ≥0) (a : ℕ), Integrable (height κ p) (c • Measure.dirac a) := fun c a =>
      (integrable_dirac (by simp)).smul_measure_nnreal
    rw [chainLaw_eq hκ, integral_add_measure (hint _ _) (hint _ _),
      integral_smul_nnreal_measure, integral_smul_nnreal_measure, integral_dirac, integral_dirac,
      height_zero, height_succ, smul_zero, add_zero, NNReal.smul_def, smul_eq_mul]
    push_cast [alive]
    rw [mul_assoc, ← Real.rpow_add (by positivity),
      show -κ + κ / p.toReal = -(κ * (1 - 1 / p.toReal)) by ring]
  simp_rw [hmean]
  simpa using (NNReal.tendsto_coe.2 (tendsto_alive hβ)).const_mul (1 / 2 : ℝ)

theorem isCoupling (hκ : 0 < κ) : IsCoupling (ladder κ) (ladder κ ∥ₖ ladder κ) := by
  have := isMarkovKernel_ladder hκ
  exact isCoupling_parallelComp _

variable {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} {W : ℕ → Ω → ℕ × ℕ} {L : ℕ}

/-- The meeting time has a power tail: for `t ≥ 1`, `ℙ(τ > t) ≤ L ^ κ t ^ (-κ)`. -/
theorem tail_le (hκ : 0 < κ) (hL : 1 ≤ L)
    (hW : IsReplicate (ladder κ) (ladder κ ∥ₖ ladder κ) start L μ W) {t : ℕ} (ht : 1 ≤ t) :
    μ {ω | (t : ℕ∞) < meetingTime L W ω} ≤ (L : ℝ≥0∞) ^ κ * (t : ℝ≥0∞) ^ (-κ) := by
  have := isMarkovKernel_ladder hκ
  have := hW.isProbabilityMeasure
  by_cases htL : t < L
  · refine prob_le_one.trans ?_
    simpa [alive] using alive_le (s := 0) hκ ht (by omega : t ≤ L * (0 + 1))
  obtain ⟨s, rfl⟩ := Nat.exists_eq_add_of_le' (not_lt.1 htL)
  have hm : MeasurableSet {a : ℕ | a ≠ 0} := .of_discrete
  rw [hW.measure_lt_meetingTime (by omega)]
  calc μ {ω | (W (s + L) ω).1 ≠ (W (s + L) ω).2}
      ≤ μ ({ω | (W (s + L) ω).1 ≠ 0} ∪ {ω | (W (s + L) ω).2 ≠ 0}) := by
        refine measure_mono fun ω hω => ?_
        by_contra hc
        simp only [Set.mem_union, Set.mem_ofPred_eq, not_or, not_not] at hc
        exact hω (hc.1.trans hc.2.symm)
    _ ≤ μ {ω | (W (s + L) ω).1 ≠ 0} + μ {ω | (W (s + L) ω).2 ≠ 0} := measure_union_le _ _
    _ = chainLaw start (ladder κ) (s + L) {a | a ≠ 0} +
          chainLaw start (ladder κ) s {a | a ≠ 0} := by
        rw [← hW.map_fst (isCoupling hκ), ← hW.map_snd (isCoupling hκ),
          Measure.map_apply (hW.measurable _).fst hm, Measure.map_apply (hW.measurable _).snd hm]
        rfl
    _ ≤ 1 / 2 * alive κ (s + L) + 1 / 2 * alive κ s :=
        add_le_add (chainLaw_ne_zero hκ _) (chainLaw_ne_zero hκ _)
    _ ≤ 1 / 2 * ((L : ℝ≥0∞) ^ κ * ((s + L : ℕ) : ℝ≥0∞) ^ (-κ)) +
          1 / 2 * ((L : ℝ≥0∞) ^ κ * ((s + L : ℕ) : ℝ≥0∞) ^ (-κ)) := by
        gcongr <;> exact alive_le hκ ht (by nlinarith)
    _ = _ := by rw [← add_mul, ENNReal.add_halves, one_mul]

/-- With probability 1, if the second chain is at 0 it stays there. -/
theorem ae_snd_zero (hκ : 0 < κ)
    (hW : IsReplicate (ladder κ) (ladder κ ∥ₖ ladder κ) start L μ W) :
    ∀ᵐ ω ∂μ, ∀ t, (W 0 ω).2 = 0 → (W t ω).2 = 0 := by
  have := isMarkovKernel_ladder hκ
  have hnext : ∀ᵐ ω ∂μ, ∀ t, (W t ω).2 = 0 → (W (t + 1) ω).2 = 0 := by
    refine ae_all_iff.2 fun t => hW.ae_step (p := fun w => w.1.2 = 0 → w.2.2 = 0) .of_discrete ?_
    rintro ⟨x, y⟩
    by_cases hy : y = 0
    · subst hy
      have hlaw : (laneStep (ladder κ) (ladder κ ∥ₖ ladder κ) L t (x, 0)).map Prod.snd =
          Measure.dirac 0 := by
        rw [← Kernel.map_apply _ measurable_snd]
        by_cases ht : t < L
        · rw [laneStep_map_snd_of_lt ht, Kernel.comap_apply, Kernel.id_apply]
        · rw [laneStep_map_snd (isCoupling hκ) (not_lt.1 ht), Kernel.comap_apply, ladder_zero hκ]
      have h0 : ∀ᵐ b ∂(laneStep (ladder κ) (ladder κ ∥ₖ ladder κ) L t (x, 0)).map Prod.snd,
          b = 0 := by rw [hlaw]; simp
      filter_upwards [ae_of_ae_map measurable_snd.aemeasurable h0] with b hb _ using hb
    · exact ae_of_all _ fun b hb => absurd hb hy
  filter_upwards [hnext] with ω hω t h0
  induction t with
  | zero => exact h0
  | succ t ih => exact hω t ih

end Telescopic.Ladder
