import Telescopic.Estimator.Tails
import Mathlib.Probability.Kernel.Composition.Lemmas

/-!
# Conditions on the target instead of the chain

The main theorem assumes that the mean of `h` converges along the chain and that its moments stay
bounded. This file derives both when the kernel leaves the target `π` invariant and the initial
distribution has a density with respect to `π` that is at most `B`. The moments of `h` are then
those under `π`, and the meeting time is that of two chains started independently from `π`. These
are the conditions of Douc, Jacob, Lee and Vats (2022), Theorem 17, which Theory quotes.
-/

namespace Telescopic

open MeasureTheory ProbabilityTheory Filter
open scoped ENNReal Topology

variable {E : Type*} [MeasurableSpace E]

theorem comp_le_smul {G : Type*} [MeasurableSpace G] {ρ σ : Measure E} {B : ℝ≥0∞}
    (h : ρ ≤ B • σ) (R : Kernel E G) : R ∘ₘ ρ ≤ B • (R ∘ₘ σ) := by
  rw [← Measure.comp_smul]
  refine Measure.le_iff.2 fun s hs => ?_
  rw [Measure.bind_apply hs R.aemeasurable, Measure.bind_apply hs R.aemeasurable]
  exact lintegral_mono' h le_rfl

theorem chainLaw_le_smul {P : Kernel E E} {π π₀ : Measure E} {B : ℝ≥0∞} (hπ : P ∘ₘ π = π)
    (hB : π₀ ≤ B • π) (t : ℕ) : chainLaw π₀ P t ≤ B • π := by
  induction t with
  | zero => exact hB
  | succ t ih => simpa only [chainLaw, hπ] using comp_le_smul ih P

theorem chainLaw_of_invariant {P : Kernel E E} {π : Measure E} (hπ : P ∘ₘ π = π) (t : ℕ) :
    chainLaw π P t = π := by
  induction t with
  | zero => rfl
  | succ t ih => rw [chainLaw, ih, hπ]

variable [MeasurableEq E]

/-- The law of a pair after `t` iterations without a lag, from the initial law `ρ`. -/
noncomputable def pairLaw (P : Kernel E E) (Q : Kernel (E × E) (E × E)) (ρ : Measure (E × E)) :
    ℕ → Measure (E × E)
  | 0 => ρ
  | t + 1 => laneStep P Q 0 t ∘ₘ pairLaw P Q ρ t

section pairLaw

variable {P : Kernel E E} {Q : Kernel (E × E) (E × E)}

theorem pairLaw_le_smul {ρ σ : Measure (E × E)} {B : ℝ≥0∞} (h : ρ ≤ B • σ) (t : ℕ) :
    pairLaw P Q ρ t ≤ B • pairLaw P Q σ t := by
  induction t with
  | zero => exact h
  | succ t ih => exact comp_le_smul ih _

theorem pairLaw_map {ρ : Measure (E × E)} {f : E × E → E} (hf : Measurable f)
    (hstep : ∀ t, (laneStep P Q 0 t).map f = P.comap f hf) (t : ℕ) :
    (pairLaw P Q ρ t).map f = chainLaw (ρ.map f) P t := by
  induction t with
  | zero => rfl
  | succ t ih =>
    rw [pairLaw, map_comp_of_map_eq_comap hf (hstep t), ih, chainLaw]

end pairLaw

variable {Ω Ω' F : Type*} [MeasurableSpace Ω] [MeasurableSpace Ω'] [NormedAddCommGroup F]
  {P : Kernel E E} {Q : Kernel (E × E) (E × E)} {π π₀ : Measure E} {L : ℕ}
  {μ : Measure Ω} {W : ℕ → Ω → E × E} {μ' : Measure Ω'} {W' : ℕ → Ω' → E × E}
  [IsMarkovKernel P] [IsMarkovKernel Q] [IsProbabilityMeasure π] [IsProbabilityMeasure π₀]

namespace IsReplicate

omit [IsProbabilityMeasure π] in
/-- At each time up to the lag, the two states of a pair with independent initial states are
independent, and the second has the law `π₀`. -/
theorem map_eq_prod (hW : IsReplicate P Q π₀ L μ W) (hind : μ.map (W 0) = π₀.prod π₀) {t : ℕ}
    (ht : t ≤ L) : μ.map (W t) = (chainLaw π₀ P t).prod π₀ := by
  induction t with
  | zero => exact hind
  | succ t ih =>
    rw [hW.map_succ, ih (by omega), laneStep, ite_eq_left (by omega : t < L), chainLaw,
      Measure.prod_comp_left]

/-- After the lag, the law of a pair is at most `B ^ 2` times the law of a pair without a lag whose
chains start independently from the target. -/
theorem map_le_pairLaw (hW : IsReplicate P Q π₀ L μ W) (hind : μ.map (W 0) = π₀.prod π₀)
    (hπ : P ∘ₘ π = π) {B : ℝ≥0∞} (hB : π₀ ≤ B • π) (n : ℕ) :
    μ.map (W (n + L)) ≤ (B * B) • pairLaw P Q (π.prod π) n := by
  induction n with
  | zero =>
    rw [zero_add, hW.map_eq_prod hind le_rfl]
    refine (Measure.prod_mono (chainLaw_le_smul hπ hB L) hB).trans ?_
    rw [Measure.prod_smul_left, Measure.prod_smul_right, smul_smul]; rfl
  | succ n ih =>
    have hlane : laneStep P Q L (n + L) = laneStep P Q 0 n := by
      rw [laneStep, laneStep, ite_eq_right (by omega), ite_eq_right (by omega)]
    rw [show n + 1 + L = n + L + 1 by omega, hW.map_succ, hlane]
    exact comp_le_smul ih _

theorem map_eq_pairLaw (hW' : IsReplicate P Q π 0 μ' W') (hind' : μ'.map (W' 0) = π.prod π)
    (t : ℕ) : μ'.map (W' t) = pairLaw P Q (π.prod π) t := by
  induction t with
  | zero => exact hind'
  | succ t ih => rw [hW'.map_succ, ih, pairLaw]

/-- The probability that a pair without a lag, started independently from the target, has not met
after `n` iterations. -/
theorem pairLaw_ne (hW' : IsReplicate P Q π 0 μ' W') (hind' : μ'.map (W' 0) = π.prod π) (n : ℕ) :
    pairLaw P Q (π.prod π) n {z | z.1 ≠ z.2} = μ' {ω | (n : ℕ∞) < meetingTime 0 W' ω} := by
  have hm : MeasurableSet {z : E × E | z.1 ≠ z.2} :=
    (measurableSet_eq_fun measurable_fst measurable_snd).compl
  rw [hW'.measure_lt_meetingTime (Nat.zero_le n), ← hW'.map_eq_pairLaw hind',
    Measure.map_apply (hW'.measurable n) hm]
  rfl

/-- **The tail of the meeting time, from that under the target.** If the initial states are
independent, `P` leaves `π` invariant and `π₀` is at most `B` times `π`, then
`ℙ(τ > n + L) ≤ B ^ 2 ℙ(τ' > n)`, where `τ'` is the time at which two chains started independently
from `π` and coupled without a lag meet. -/
theorem measure_lt_meetingTime_le_stationary (hW : IsReplicate P Q π₀ L μ W)
    (hind : μ.map (W 0) = π₀.prod π₀) (hW' : IsReplicate P Q π 0 μ' W')
    (hind' : μ'.map (W' 0) = π.prod π) (hπ : P ∘ₘ π = π) {B : ℝ≥0∞} (hB : π₀ ≤ B • π) (n : ℕ) :
    μ {ω | ((n + L : ℕ) : ℕ∞) < meetingTime L W ω} ≤
      B * B * μ' {ω | (n : ℕ∞) < meetingTime 0 W' ω} := by
  rw [hW.measure_lt_meetingTime (by omega), ← pairLaw_ne hW' hind']
  exact (Measure.le_map_apply (hW.measurable _).aemeasurable {z | z.1 ≠ z.2}).trans
    (hW.map_le_pairLaw hind hπ hB n _)

variable [NormedSpace ℝ F]

/-- **The mean converges.** If the coupling moves each chain by `P`, `P` leaves `π` invariant,
`π₀` is at most `B` times `π` for a finite `B`, two chains started independently from `π` meet with
probability 1 and `h` has `p > 1` moments under `π`, then the mean of `h` under the law of the chain
from `π₀` converges to its mean under `π`. -/
theorem tendsto_integral_chainLaw (hQ : IsCoupling P Q) (hW' : IsReplicate P Q π 0 μ' W')
    (hind' : μ'.map (W' 0) = π.prod π) (hπ : P ∘ₘ π = π) {B : ℝ≥0∞} (hBtop : B ≠ ∞)
    (hB : π₀ ≤ B • π) {h : E → F} {p : ℝ≥0∞} (hp : 1 < p) (hh : MemLp h p π)
    (hmeet : Tendsto (fun t : ℕ => μ' {ω | (t : ℕ∞) < meetingTime 0 W' ω}) atTop (𝓝 0)) :
    Tendsto (fun t => ∫ x, h x ∂chainLaw π₀ P t) atTop (𝓝 (∫ x, h x ∂π)) := by
  -- a pair whose first chain starts from `π₀` and whose second starts from `π`
  set ν : ℕ → Measure (E × E) := pairLaw P Q (π₀.prod π)
  have hfst : ∀ t, MeasurePreserving Prod.fst (ν t) (chainLaw π₀ P t) := fun t =>
    ⟨measurable_fst, by
      rw [pairLaw_map measurable_fst (laneStep_map_fst hQ 0), Measure.map_fst_prod, measure_univ,
        one_smul]⟩
  have hsnd : ∀ t, MeasurePreserving Prod.snd (ν t) π := fun t =>
    ⟨measurable_snd, by
      rw [pairLaw_map measurable_snd (fun t => laneStep_map_snd hQ (Nat.zero_le t)),
        Measure.map_snd_prod, measure_univ, one_smul, chainLaw_of_invariant hπ]⟩
  have hh₀ : ∀ t, Integrable h (chainLaw π₀ P t) := fun t =>
    ((hh.smul_measure hBtop).mono_measure (chainLaw_le_smul hπ hB t)).integrable hp.le
  have hdiff : ∀ t, ∫ x, h x ∂chainLaw π₀ P t - ∫ x, h x ∂π =
      ∫ z, (h z.1 - h z.2) ∂ν t := fun t => by
    rw [← integral_comp_measurePreserving (hfst t) (hh₀ t).aestronglyMeasurable,
      ← integral_comp_measurePreserving (hsnd t) hh.aestronglyMeasurable]
    exact (integral_sub ((hfst t).integrable_comp_of_integrable (hh₀ t))
      ((hsnd t).integrable_comp_of_integrable (hh.integrable hp.le))).symm
  have hν : ∀ t, ν t ≤ B • μ'.map (W' t) := fun t => by
    rw [hW'.map_eq_pairLaw hind']
    refine pairLaw_le_smul ?_ t
    rw [← Measure.prod_smul_left]
    exact Measure.prod_mono hB le_rfl
  have hmom : ∀ t, MemLp h p (chainLaw π P t) := fun t => by rwa [chainLaw_of_invariant hπ]
  have hbound : ∀ t, ‖∫ x, h x ∂chainLaw π₀ P t - ∫ x, h x ∂π‖ₑ ≤
      B * (2 * eLpNorm h p π) * μ' {ω | (t : ℕ∞) < meetingTime 0 W' ω} ^
        (1 / (1 : ℝ≥0∞).toReal - 1 / p.toReal) := fun t => by
    have hm : AEStronglyMeasurable (fun ω => h (W' t ω).1 - h (W' t ω).2) μ' :=
      ((hmom t).aestronglyMeasurable.comp_measurePreserving (hW'.measurePreserving_fst hQ t)).sub
        ((hmom t).aestronglyMeasurable.comp_measurePreserving (hW'.measurePreserving_snd hQ t))
    rw [hdiff, mul_assoc]
    calc ‖∫ z, (h z.1 - h z.2) ∂ν t‖ₑ ≤ ∫⁻ z, ‖h z.1 - h z.2‖ₑ ∂ν t :=
          eNorm_integral_le_lintegral_eNorm _
      _ ≤ ∫⁻ z, ‖h z.1 - h z.2‖ₑ ∂(B • μ'.map (W' t)) := lintegral_mono' (hν t) le_rfl
      _ ≤ B * eLpNorm (fun ω => h (W' t ω).1 - h (W' t ω).2) 1 μ' := by
          rw [lintegral_smul_measure, eLpNorm_one_eq_lintegral_eNorm hm, smul_eq_mul]
          gcongr
          exact lintegral_map_le _ (hW'.measurable t).aemeasurable
      _ ≤ _ := by
          gcongr
          exact hW'.eLpNorm_lagDiff_le hQ le_rfl hp.le hh.eLpNorm_ne_top
            (fun s => by rw [chainLaw_of_invariant hπ]) (Nat.zero_le t)
  have hpow := hmeet.ennrpow_const (1 / (1 : ℝ≥0∞).toReal - 1 / p.toReal)
  rw [ENNReal.zero_rpow_of_pos (exponent_pos le_rfl hp)] at hpow
  have hzero := ENNReal.Tendsto.const_mul (a := B * (2 * eLpNorm h p π)) hpow
    (Or.inr (ENNReal.mul_ne_top hBtop (ENNReal.mul_ne_top (by simp) hh.eLpNorm_ne_top)))
  rw [mul_zero] at hzero
  rw [tendsto_iff_eNorm_sub_tendsto_zero]
  exact tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds hzero (fun _ => zero_le) hbound

/-- **Unbiased, with conditions on the target.** Suppose that

* the coupling moves each chain by `P`,
* `P` leaves `π` invariant, and the initial distribution is at most `B` times `π` for a finite `B`,
* the two initial states of the replicate are independent,
* `h` has `p > q ≥ 1` moments under `π`, and
* the sum over `t` of `ℙ(τ' > t) ^ (1 / q - 1 / p)` is finite, where `τ'` is the time at which two
  chains started independently from `π` and coupled without a lag meet.

Then the estimate has a finite `q`-th moment and its mean is the expectation of `h` under `π`, for
every lag `L ≥ 1` and every nonempty averaging set. The convergence of the chain is a consequence
and is not assumed. -/
theorem memLp_and_integral_of_stationary (hQ : IsCoupling P Q) (hW : IsReplicate P Q π₀ L μ W)
    (hind : μ.map (W 0) = π₀.prod π₀) (hW' : IsReplicate P Q π 0 μ' W')
    (hind' : μ'.map (W' 0) = π.prod π) (hπ : P ∘ₘ π = π) {B : ℝ≥0∞} (hBtop : B ≠ ∞)
    (hB : π₀ ≤ B • π) (hL : 1 ≤ L) {S : Finset ℕ} (hS : S.Nonempty) {h : E → F} {p q : ℝ≥0∞}
    (hq : 1 ≤ q) (hqp : q < p) (hh : MemLp h p π)
    (htail : ∑' t : ℕ, μ' {ω | (t : ℕ∞) < meetingTime 0 W' ω} ^ (1 / q.toReal - 1 / p.toReal) ≠ ∞) :
    MemLp (replicateEstimate S L W h) q μ ∧ ∫ ω, replicateEstimate S L W h ω ∂μ = ∫ x, h x ∂π := by
  have := hW.isProbabilityMeasure
  set r : ℝ := 1 / q.toReal - 1 / p.toReal
  have hr : 0 < r := exponent_pos hq hqp
  have hmeet : Tendsto (fun t : ℕ => μ' {ω | (t : ℕ∞) < meetingTime 0 W' ω}) atTop (𝓝 0) := by
    have h0 := (ENNReal.tendsto_atTop_zero_of_tsum_ne_top htail).ennrpow_const r⁻¹
    rw [ENNReal.zero_rpow_of_pos (inv_pos.2 hr)] at h0
    refine h0.congr fun t => ?_
    rw [← ENNReal.rpow_mul, mul_inv_cancel₀ hr.ne', ENNReal.rpow_one]
  refine hW.memLp_and_integral hQ hL hS hq hqp (M := eLpNorm h p (B • π))
    (hh.smul_measure hBtop).eLpNorm_ne_top
    (fun t => eLpNorm_mono_measure _ (chainLaw_le_smul hπ hB t)) ?_
    (tendsto_integral_chainLaw hQ hW' hind' hπ hBtop hB (hq.trans_lt hqp) hh hmeet)
  refine tsum_rpow_ne_top_of_shift (fun t => prob_le_one) hr L ?_
  refine ne_top_of_le_ne_top ?_ (_root_.tsum_le_tsum fun n => (ENNReal.rpow_le_rpow
    (measure_lt_meetingTime_le_stationary hW hind hW' hind' hπ hB n) hr.le).trans_eq
      (ENNReal.mul_rpow_of_nonneg _ _ hr.le))
  rw [ENNReal.tsum_mul_left]
  exact ENNReal.mul_ne_top (ENNReal.rpow_ne_top_of_nonneg hr.le (ENNReal.mul_ne_top hBtop hBtop))
    htail

/-- **The conditions of Douc, Jacob, Lee and Vats (2022), Theorem 17.** In place of the sum over
the tail, the meeting time `τ'` of two chains started independently from `π` has a finite moment
`E[τ' ^ κ]` with `κ (1 / q - 1 / p) > 1`. With `q = 1` this is `κ > 1` and
`p > κ / (κ - 1)`, and with `q = 2` it is `κ > 2` and `p > 2 κ / (κ - 2)`.
The proof does not use that `P` is irreducible. -/
theorem memLp_and_integral_of_stationary_moment (hQ : IsCoupling P Q)
    (hW : IsReplicate P Q π₀ L μ W) (hind : μ.map (W 0) = π₀.prod π₀)
    (hW' : IsReplicate P Q π 0 μ' W') (hind' : μ'.map (W' 0) = π.prod π) (hπ : P ∘ₘ π = π)
    {B : ℝ≥0∞} (hBtop : B ≠ ∞) (hB : π₀ ≤ B • π) (hL : 1 ≤ L) {S : Finset ℕ} (hS : S.Nonempty)
    {h : E → F} {p q : ℝ≥0∞} (hq : 1 ≤ q) (hqp : q < p) (hh : MemLp h p π) {κ : ℝ} (hκ0 : 0 < κ)
    (hκ : 1 < κ * (1 / q.toReal - 1 / p.toReal))
    (hmoment : ∫⁻ ω, (meetingTime 0 W' ω : ℝ≥0∞) ^ κ ∂μ' ≠ ∞) :
    MemLp (replicateEstimate S L W h) q μ ∧ ∫ ω, replicateEstimate S L W h ω ∂μ = ∫ x, h x ∂π := by
  have := hW'.isProbabilityMeasure
  exact memLp_and_integral_of_stationary hQ hW hind hW' hind' hπ hBtop hB hL hS hq hqp hh
    (tsum_rpow_ne_top_of_power (fun t => prob_le_one) hmoment (exponent_pos hq hqp) hκ
      fun t ht => hW'.measure_lt_meetingTime_le_moment hκ0 ht)

end IsReplicate

end Telescopic
