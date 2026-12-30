import Telescopic.Estimator.Unbiased
import Mathlib.Analysis.PSeries

/-!
# Which meeting-time tails are light enough

The main theorem asks that the probabilities `ℙ(τ > t)`, raised to the power `1 / q - 1 / p`, have
a finite sum. This file derives that from conditions that are easier to check. Geometric tails and
power tails are the conditions of Jacob, O'Leary and Atchadé (2020) and of Middleton et al. (2020),
which Theory quotes. A moment of the meeting time gives a power tail, and a least probability of
meeting at each coupled step gives a geometric one.

Code: `src/telescopic/diagnostics.py` (the tail index and its warning), `docs/theory.md`
(Guarantees).
-/

namespace Telescopic

open MeasureTheory ProbabilityTheory Filter
open scoped ENNReal Topology

section Series

theorem tsum_rpow_ne_top_of_shift {a : ℕ → ℝ≥0∞} (ha : ∀ t, a t ≤ 1) {r : ℝ} (hr : 0 < r) (N : ℕ)
    (h : ∑' n, a (n + N) ^ r ≠ ∞) : ∑' t, a t ^ r ≠ ∞ := by
  rw [← Summable.sum_add_tsum_nat_add' (f := fun t => a t ^ r) (k := N) CompleteLattice.summable]
  exact ENNReal.add_ne_top.2 ⟨ENNReal.sum_ne_top.2 fun t _ =>
    ne_top_of_le_ne_top ENNReal.one_ne_top (ENNReal.rpow_le_one (ha t) hr.le), h⟩

theorem tsum_rpow_ne_top_of_power {a : ℕ → ℝ≥0∞} (ha : ∀ t, a t ≤ 1) {C : ℝ≥0∞} (hC : C ≠ ∞)
    {κ r : ℝ} (hr : 0 < r) (hκ : 1 < κ * r)
    (h : ∀ t : ℕ, 1 ≤ t → a t ≤ C * (t : ℝ≥0∞) ^ (-κ)) : ∑' t, a t ^ r ≠ ∞ := by
  refine tsum_rpow_ne_top_of_shift ha hr 1 ?_
  have hterm : ∀ n : ℕ, a (n + 1) ^ r ≤
      C ^ r * ENNReal.ofReal (((n + 1 : ℕ) : ℝ) ^ (-(κ * r))) := by
    intro n
    have hpos : (0 : ℝ) < ((n + 1 : ℕ) : ℝ) := by positivity
    calc a (n + 1) ^ r ≤ (C * ((n + 1 : ℕ) : ℝ≥0∞) ^ (-κ)) ^ r :=
          ENNReal.rpow_le_rpow (h (n + 1) (by omega)) hr.le
      _ = C ^ r * ENNReal.ofReal (((n + 1 : ℕ) : ℝ) ^ (-(κ * r))) := by
          rw [ENNReal.mul_rpow_of_nonneg _ _ hr.le, ← ENNReal.rpow_mul,
            ← ENNReal.ofReal_rpow_of_pos hpos, ENNReal.ofReal_natCast, neg_mul]
  refine ne_top_of_le_ne_top ?_ (_root_.tsum_le_tsum hterm)
  rw [ENNReal.tsum_mul_left]
  refine ENNReal.mul_ne_top (ENNReal.rpow_ne_top_of_nonneg hr.le hC) ?_
  have hsummable : Summable fun n : ℕ => ((n + 1 : ℕ) : ℝ) ^ (-(κ * r)) :=
    (summable_nat_add_iff (f := fun n : ℕ => (n : ℝ) ^ (-(κ * r))) 1).2
      (Real.summable_nat_rpow.2 (by linarith))
  exact hsummable.tsum_ofReal_ne_top

theorem tsum_rpow_ne_top_of_geometric {a : ℕ → ℝ≥0∞} (ha : ∀ t, a t ≤ 1) {C ρ : ℝ≥0∞} (hC : C ≠ ∞)
    (hρ : ρ < 1) {r : ℝ} (hr : 0 < r) {N : ℕ} (h : ∀ n, a (n + N) ≤ C * ρ ^ n) :
    ∑' t, a t ^ r ≠ ∞ := by
  refine tsum_rpow_ne_top_of_shift ha hr N ?_
  have hterm : ∀ n, a (n + N) ^ r ≤ C ^ r * (ρ ^ r) ^ n := fun n =>
    calc a (n + N) ^ r ≤ (C * ρ ^ n) ^ r := ENNReal.rpow_le_rpow (h n) hr.le
      _ = C ^ r * (ρ ^ r) ^ n := by
        rw [ENNReal.mul_rpow_of_nonneg _ _ hr.le, ← ENNReal.rpow_natCast, ← ENNReal.rpow_natCast,
          ← ENNReal.rpow_mul, ← ENNReal.rpow_mul, mul_comm (n : ℝ)]
  refine ne_top_of_le_ne_top ?_ (_root_.tsum_le_tsum hterm)
  rw [ENNReal.tsum_mul_left, ENNReal.tsum_geometric]
  exact ENNReal.mul_ne_top (ENNReal.rpow_ne_top_of_nonneg hr.le hC)
    (ENNReal.inv_ne_top.2 (tsub_pos_of_lt (ENNReal.rpow_lt_one hρ hr)).ne')

end Series

variable {E Ω F : Type*} [MeasurableSpace E] [MeasurableEq E] [MeasurableSpace Ω]
  [NormedAddCommGroup F] [NormedSpace ℝ F]
  {P : Kernel E E} {Q : Kernel (E × E) (E × E)} {π₀ : Measure E} {L : ℕ}
  {μ : Measure Ω} {W : ℕ → Ω → E × E} [IsMarkovKernel P] [IsMarkovKernel Q]
  [IsProbabilityMeasure π₀]

namespace IsReplicate

/-- **Geometric tails are enough.** If `ℙ(τ > t) ≤ C ρ ^ t` with `ρ < 1`, `h` has `p > q ≥ 1`
moments bounded along the chain, and the mean of `h (X t)` converges to `c`, then the estimate has a
finite `q`-th moment and the mean `c`. With `q = 2` and `p = 2 + η` these are the conditions of
Jacob, O'Leary and Atchadé (2020), Proposition 3.1. -/
theorem memLp_and_integral_of_geometric_tail (hQ : IsCoupling P Q)
    (hW : IsReplicate P Q π₀ L μ W) (hL : 1 ≤ L) {S : Finset ℕ} (hS : S.Nonempty) {h : E → F}
    {p q : ℝ≥0∞} (hq : 1 ≤ q) (hqp : q < p) {M C ρ : ℝ≥0∞} (hM : M ≠ ∞) (hC : C ≠ ∞) (hρ : ρ < 1)
    (hmom : ∀ t, eLpNorm h p (chainLaw π₀ P t) ≤ M)
    (htail : ∀ t : ℕ, μ {ω | (t : ℕ∞) < meetingTime L W ω} ≤ C * ρ ^ t)
    {c : F} (hlim : Tendsto (fun t => ∫ x, h x ∂chainLaw π₀ P t) atTop (𝓝 c)) :
    MemLp (replicateEstimate S L W h) q μ ∧ ∫ ω, replicateEstimate S L W h ω ∂μ = c := by
  have := hW.isProbabilityMeasure
  refine hW.memLp_and_integral hQ hL hS hq hqp hM hmom ?_ hlim
  exact tsum_rpow_ne_top_of_geometric (fun t => prob_le_one) hC hρ (exponent_pos hq hqp) (N := 0)
    htail

/-- **Unbiased under power tails.** If `h` has `p > 1` moments bounded along the chain,
`ℙ(τ > t) ≤ C t ^ (-κ)` with `κ > p / (p - 1)`, and the mean of `h (X t)` converges to `c`, then the
estimate is integrable with mean `c`. For a bounded `h`, where `p` can be taken as large as one
likes, every `κ > 1` is enough. -/
theorem unbiased_of_power_tail (hQ : IsCoupling P Q) (hW : IsReplicate P Q π₀ L μ W)
    (hL : 1 ≤ L) {S : Finset ℕ} (hS : S.Nonempty) {h : E → F} {p κ : ℝ} (hp : 1 < p)
    (hκ : p / (p - 1) < κ) {M C : ℝ≥0∞} (hM : M ≠ ∞) (hC : C ≠ ∞)
    (hmom : ∀ t, eLpNorm h (ENNReal.ofReal p) (chainLaw π₀ P t) ≤ M)
    (htail : ∀ t : ℕ, 1 ≤ t → μ {ω | (t : ℕ∞) < meetingTime L W ω} ≤ C * (t : ℝ≥0∞) ^ (-κ))
    {c : F} (hlim : Tendsto (fun t => ∫ x, h x ∂chainLaw π₀ P t) atTop (𝓝 c)) :
    Integrable (replicateEstimate S L W h) μ ∧ ∫ ω, replicateEstimate S L W h ω ∂μ = c := by
  have := hW.isProbabilityMeasure
  have hp0 : 0 < p := by linarith
  have hr : 0 < 1 - 1 / p := by
    rw [sub_pos, div_lt_one hp0]; exact hp
  have hκr : 1 < κ * (1 - 1 / p) := by
    rw [div_lt_iff₀ (by linarith)] at hκ
    rw [one_sub_div hp0.ne', mul_div_assoc', lt_div_iff₀ hp0]
    linarith
  rw [← memLp_one_iff_integrable]
  refine hW.memLp_and_integral hQ hL hS le_rfl (ENNReal.one_lt_ofReal.2 hp) hM hmom ?_ hlim
  rw [ENNReal.toReal_ofReal hp0.le, ENNReal.toReal_one, div_one]
  exact tsum_rpow_ne_top_of_power (fun t => prob_le_one) hC hr hκr htail

/-- **Finite variance under power tails.** If `h` has `2 + η` moments bounded along the chain,
`ℙ(τ > t) ≤ C t ^ (-κ)` with `κ > 2 (2 / η + 1)`, and the mean of `h (X t)` converges to `c`, then
the estimate has a finite second moment and the mean `c`. These are the conditions of Middleton et
al. (2020), Theorem 1. For a bounded `h`, where `η` can be taken as large as one likes, every
`κ > 2` is enough. The `tail` warning of telescopic compares its estimate of `κ` with that 2. -/
theorem finite_variance_of_power_tail (hQ : IsCoupling P Q) (hW : IsReplicate P Q π₀ L μ W)
    (hL : 1 ≤ L) {S : Finset ℕ} (hS : S.Nonempty) {h : E → F} {η κ : ℝ} (hη : 0 < η)
    (hκ : 2 * (2 / η + 1) < κ) {M C : ℝ≥0∞} (hM : M ≠ ∞) (hC : C ≠ ∞)
    (hmom : ∀ t, eLpNorm h (ENNReal.ofReal (2 + η)) (chainLaw π₀ P t) ≤ M)
    (htail : ∀ t : ℕ, 1 ≤ t → μ {ω | (t : ℕ∞) < meetingTime L W ω} ≤ C * (t : ℝ≥0∞) ^ (-κ))
    {c : F} (hlim : Tendsto (fun t => ∫ x, h x ∂chainLaw π₀ P t) atTop (𝓝 c)) :
    MemLp (replicateEstimate S L W h) 2 μ ∧ ∫ ω, replicateEstimate S L W h ω ∂μ = c := by
  have := hW.isProbabilityMeasure
  have hp0 : 0 < 2 + η := by linarith
  have hr : 0 < 1 / 2 - 1 / (2 + η) := by
    rw [sub_pos]; exact one_div_lt_one_div_of_lt (by norm_num) (by linarith)
  have hκr : 1 < κ * (1 / 2 - 1 / (2 + η)) := by
    have hexponent : 1 / 2 - 1 / (2 + η) = η / (2 * (2 + η)) := by field_simp; ring
    have hthreshold : 2 * (2 / η + 1) = 2 * (2 + η) / η := by field_simp
    rw [hthreshold, div_lt_iff₀ hη] at hκ
    rw [hexponent, mul_div_assoc', lt_div_iff₀ (by linarith)]
    linarith
  have htwo : (2 : ℝ≥0∞) < ENNReal.ofReal (2 + η) := by
    rw [show (2 : ℝ≥0∞) = ENNReal.ofReal 2 by simp]
    exact (ENNReal.ofReal_lt_ofReal_iff hp0).2 (by linarith)
  refine hW.memLp_and_integral hQ hL hS one_le_two htwo hM hmom ?_ hlim
  rw [ENNReal.toReal_ofReal hp0.le, ENNReal.toReal_ofNat]
  exact tsum_rpow_ne_top_of_power (fun t => prob_le_one) hC hr hκr htail

omit [IsMarkovKernel P] [IsMarkovKernel Q] [IsProbabilityMeasure π₀] in
theorem measurable_meetingTime (hW : IsReplicate P Q π₀ L μ W) : Measurable (meetingTime L W) := by
  have hD : ∀ t, MeasurableSet {ω | L ≤ t ∧ (W t ω).1 = (W t ω).2} := fun t =>
    (MeasurableSet.const _).inter
      (measurableSet_eq_fun (hW.measurable t).fst (hW.measurable t).snd)
  rw [ENat.measurable_iff]
  intro n
  have h1 : meetingTime L W ⁻¹' {(n : ℕ∞)} = {ω | L ≤ n ∧ (W n ω).1 = (W n ω).2} ∩
      ⋂ s ∈ Finset.range n, {ω | L ≤ s ∧ (W s ω).1 = (W s ω).2}ᶜ := by
    ext ω
    simp only [Set.mem_preimage, Set.mem_singleton_iff, Set.mem_inter_iff, Set.mem_iInter,
      Finset.mem_range, Set.mem_compl_iff]
    constructor
    · intro h
      refine ⟨eq_of_meetingTime_eq h, fun s hs hc => ne_of_lt_meetingTime hc.1 ?_ hc.2⟩
      rw [h]
      exact_mod_cast hs
    · rintro ⟨h1, h2⟩
      refine le_antisymm (sInf_le ⟨n, h1, rfl⟩) (le_sInf ?_)
      rintro _ ⟨s, hs, rfl⟩
      by_contra hlt
      exact h2 s (Nat.cast_lt.1 (not_le.1 hlt)) hs
  rw [h1]
  exact (hD n).inter (Finset.measurableSet_biInter _ fun s _ => (hD s).compl)

omit [IsMarkovKernel P] [IsMarkovKernel Q] [IsProbabilityMeasure π₀] in
/-- **A moment of the meeting time gives a power tail** with the same exponent:
`ℙ(τ > t) ≤ E[τ ^ κ] t ^ (-κ)`. -/
theorem measure_lt_meetingTime_le_moment (hW : IsReplicate P Q π₀ L μ W) {κ : ℝ} (hκ : 0 < κ)
    {t : ℕ} (ht : 1 ≤ t) : μ {ω | (t : ℕ∞) < meetingTime L W ω} ≤
      (∫⁻ ω, (meetingTime L W ω : ℝ≥0∞) ^ κ ∂μ) * (t : ℝ≥0∞) ^ (-κ) := by
  have hm : Measurable fun ω => (meetingTime L W ω : ℝ≥0∞) ^ κ :=
    ((Measurable.of_discrete (f := ENat.toENNReal)).comp hW.measurable_meetingTime).pow_const κ
  have hpos : (t : ℝ≥0∞) ^ κ ≠ 0 :=
    (ENNReal.rpow_pos (by exact_mod_cast ht) (ENNReal.natCast_ne_top t)).ne'
  have hfin : (t : ℝ≥0∞) ^ κ ≠ ∞ := ENNReal.rpow_ne_top_of_nonneg hκ.le (ENNReal.natCast_ne_top t)
  calc μ {ω | (t : ℕ∞) < meetingTime L W ω}
      ≤ μ {ω | (t : ℝ≥0∞) ^ κ ≤ (meetingTime L W ω : ℝ≥0∞) ^ κ} := by
        refine measure_mono fun ω hω => ?_
        refine ENNReal.rpow_le_rpow ?_ hκ.le
        have := ENat.toENNReal_le.2 (le_of_lt hω)
        simpa using this
    _ ≤ (∫⁻ ω, (meetingTime L W ω : ℝ≥0∞) ^ κ ∂μ) / (t : ℝ≥0∞) ^ κ :=
        meas_ge_le_lintegral_div hm.aemeasurable hpos hfin
    _ = _ := by rw [ENNReal.rpow_neg, div_eq_mul_inv]

/-- **A least meeting probability gives geometric tails.** If from every pair of different states a
coupled step makes them equal with probability at least `ε`, then the pair has not met `n` steps
after the lag with probability at most `(1 - ε) ^ n`. -/
theorem measure_lt_meetingTime_le_geometric (hW : IsReplicate P Q π₀ L μ W) {ε : ℝ≥0∞}
    (hε : ∀ x y, x ≠ y → ε ≤ Q (x, y) {z | z.1 = z.2}) (n : ℕ) :
    μ {ω | ((n + L : ℕ) : ℕ∞) < meetingTime L W ω} ≤ (1 - ε) ^ n := by
  have := hW.isProbabilityMeasure
  have hD : MeasurableSet {z : E × E | z.1 = z.2} :=
    measurableSet_eq_fun (by fun_prop) (by fun_prop)
  rw [hW.measure_lt_meetingTime (by omega)]
  induction n with
  | zero => simpa using prob_le_one
  | succ n ih =>
    have hmap : ∀ s, μ {ω | (W s ω).1 ≠ (W s ω).2} = μ.map (W s) {z | z.1 = z.2}ᶜ := fun s =>
      (Measure.map_apply (hW.measurable s) hD.compl).symm
    have hstep : ∀ w : E × E, laneStep P Q L (n + L) w {z | z.1 = z.2}ᶜ ≤
        ({z : E × E | z.1 = z.2}ᶜ).indicator (fun _ => 1 - ε) w := by
      rintro ⟨x, y⟩
      by_cases hxy : x = y
      · subst hxy
        rw [laneStep_apply_eq (by omega), Measure.map_apply (by fun_prop) hD.compl]
        simp
      · rw [laneStep_apply_ne (by omega) hxy, Set.indicator_of_mem (by simpa using hxy),
          prob_compl_eq_one_sub hD]
        exact tsub_le_tsub_left (hε x y hxy) 1
    rw [hmap, show n + 1 + L = n + L + 1 by ring, hW.map_succ,
      Measure.bind_apply hD.compl (Kernel.aemeasurable _)]
    calc ∫⁻ w, laneStep P Q L (n + L) w {z | z.1 = z.2}ᶜ ∂μ.map (W (n + L))
        ≤ ∫⁻ w, ({z : E × E | z.1 = z.2}ᶜ).indicator (fun _ => 1 - ε) w ∂μ.map (W (n + L)) :=
          lintegral_mono hstep
      _ = (1 - ε) * μ.map (W (n + L)) {z | z.1 = z.2}ᶜ := lintegral_indicator_const hD.compl _
      _ ≤ (1 - ε) * (1 - ε) ^ n := by rw [← hmap]; gcongr
      _ = (1 - ε) ^ (n + 1) := (pow_succ' _ _).symm

/-- **A least meeting probability is enough.** If from every pair of different states a coupled step
makes them equal with probability at least `ε > 0`, `h` has `p > q ≥ 1` moments bounded along the
chain, and the mean of `h (X t)` converges to `c`, then the estimate has a finite `q`-th moment and
the mean `c`. The condition is strong. For a random walk with normal steps on `ℝ ^ d` the
probability of meeting falls to 0 as the chains move apart, so no such `ε` exists there. -/
theorem memLp_and_integral_of_meeting_floor (hQ : IsCoupling P Q)
    (hW : IsReplicate P Q π₀ L μ W) (hL : 1 ≤ L) {S : Finset ℕ} (hS : S.Nonempty) {h : E → F}
    {p q : ℝ≥0∞} (hq : 1 ≤ q) (hqp : q < p) {M ε : ℝ≥0∞} (hM : M ≠ ∞) (hε0 : 0 < ε)
    (hε : ∀ x y, x ≠ y → ε ≤ Q (x, y) {z | z.1 = z.2})
    (hmom : ∀ t, eLpNorm h p (chainLaw π₀ P t) ≤ M)
    {c : F} (hlim : Tendsto (fun t => ∫ x, h x ∂chainLaw π₀ P t) atTop (𝓝 c)) :
    MemLp (replicateEstimate S L W h) q μ ∧ ∫ ω, replicateEstimate S L W h ω ∂μ = c := by
  have := hW.isProbabilityMeasure
  refine hW.memLp_and_integral hQ hL hS hq hqp hM hmom ?_ hlim
  exact tsum_rpow_ne_top_of_geometric (fun t => prob_le_one) ENNReal.one_ne_top
    (ENNReal.sub_lt_self ENNReal.one_ne_top one_ne_zero hε0.ne') (exponent_pos hq hqp)
    fun n => (one_mul ((1 - ε) ^ n)).symm ▸ hW.measure_lt_meetingTime_le_geometric hε n

end IsReplicate

end Telescopic
