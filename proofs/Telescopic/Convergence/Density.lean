import Telescopic.Convergence.Integral

/-!
# Starts with an unbounded density

The results with conditions on the target take the initial distribution to be at most a finite
multiple of the target `π`. A Gaussian start that is wider than a Gaussian target fails this. This
file replaces the bound by a moment of the density: `dπ₀/dπ` has a finite moment of order `r > 1`
under `π`. Hölder's inequality then carries moments and tails from the target to the chain, and
every exponent is divided by `s = r / (r - 1)`. The bound of Hölder's inequality is the definition
`HolderBound`. At `s = 1` it is the finite multiple, so the results here cover both kinds of start.

A start for which no moment of the density of order above 1 is finite is outside these results, such
as one with polynomial tails on a Gaussian target. `Meeting.lean` gives the convergence of its law,
and `Integral.lean` then covers bounded functions.

Code: `src/telescopic/initial.py`; `docs/theory.md` (Guarantees).
-/

namespace Telescopic

open MeasureTheory ProbabilityTheory Filter Set
open scoped ENNReal NNReal Topology

/-! ### Domination in the sense of Hölder's inequality -/

section Bound

variable {A B : Type*} [MeasurableSpace A] [MeasurableSpace B] {s : ℝ} {M : ℝ≥0∞}
  {ρ σ : Measure A}

/-- The mean of every nonnegative measurable function `φ` under `ρ` is at most `M` times the
`s`-norm of `φ` under `σ`, `(∫ φ ^ s dσ) ^ (1 / s)`. At `s = 1` this says that `ρ ≤ M σ`. For
`s > 1` it holds with the `r`-norm of the density of `ρ` with respect to `σ` as `M`, where
`1 / r + 1 / s = 1`. -/
def HolderBound (s : ℝ) (M : ℝ≥0∞) (ρ σ : Measure A) : Prop :=
  ∀ φ : A → ℝ≥0∞, Measurable φ → ∫⁻ x, φ x ∂ρ ≤ M * (∫⁻ x, φ x ^ s ∂σ) ^ (1 / s)

/-- A start that is at most `M` times the target satisfies the bound with `s = 1`. -/
theorem holderBound_of_le_smul (h : ρ ≤ M • σ) : HolderBound 1 M ρ σ := fun φ _ => by
  simpa using lintegral_mono' (f := φ) h le_rfl

theorem holderBound_withDensity {r : ℝ} (hrs : r.HolderConjugate s) {g : A → ℝ≥0∞}
    (hg : Measurable g) : HolderBound s ((∫⁻ x, g x ^ r ∂σ) ^ (1 / r)) (σ.withDensity g) σ :=
  fun φ hφ => by
    rw [lintegral_withDensity_eq_lintegral_mul _ hg hφ]
    exact ENNReal.lintegral_mul_le_Lp_mul_Lq σ hrs hg.aemeasurable hφ.aemeasurable

-- Jensen's inequality for a power.
theorem rpow_lintegral_le [IsProbabilityMeasure ρ] (hs : 1 ≤ s) {φ : A → ℝ≥0∞} (hφ : Measurable φ) :
    (∫⁻ x, φ x ∂ρ) ^ s ≤ ∫⁻ x, φ x ^ s ∂ρ := by
  have h0 : 0 < s := zero_lt_one.trans_le hs
  have h := eLpNorm'_le_eLpNorm'_of_exponent_le zero_lt_one hs ρ hφ.aestronglyMeasurable
  simp only [eLpNorm', eNorm_eq_self, ENNReal.rpow_one, div_one] at h
  refine (ENNReal.rpow_le_rpow h h0.le).trans_eq ?_
  rw [← ENNReal.rpow_mul, one_div_mul_cancel h0.ne', ENNReal.rpow_one]

theorem holderBound_self [IsProbabilityMeasure ρ] (hs : 1 ≤ s) : HolderBound s 1 ρ ρ :=
  fun φ hφ => by
    have h0 : 0 < s := zero_lt_one.trans_le hs
    rw [one_mul, ← ENNReal.rpow_le_rpow_iff h0, ← ENNReal.rpow_mul, one_div_mul_cancel h0.ne',
      ENNReal.rpow_one]
    exact rpow_lintegral_le hs hφ

/-- One step by the same kernel from both laws keeps the bound. -/
theorem HolderBound.comp (h : HolderBound s M ρ σ) (hs : 1 ≤ s) (K : Kernel A B)
    [IsMarkovKernel K] : HolderBound s M (K ∘ₘ ρ) (K ∘ₘ σ) := fun φ hφ => by
  rw [Measure.lintegral_bind (Kernel.aemeasurable _) hφ.aemeasurable,
    Measure.lintegral_bind (Kernel.aemeasurable _) (hφ.pow_const s).aemeasurable]
  refine (h _ hφ.lintegral_kernel).trans ?_
  gcongr with x
  exact rpow_lintegral_le hs hφ

/-- Independent draws multiply the bounds. -/
theorem HolderBound.prod {M' : ℝ≥0∞} {ρ' σ' : Measure B} [SFinite ρ'] [SFinite σ'] (hs : 1 ≤ s)
    (h : HolderBound s M ρ σ) (h' : HolderBound s M' ρ' σ') :
    HolderBound s (M * M') (ρ.prod ρ') (σ.prod σ') := fun φ hφ => by
  have h0 : 0 < s := zero_lt_one.trans_le hs
  have hm : Measurable fun x => (∫⁻ y, φ (x, y) ^ s ∂σ') ^ (1 / s) :=
    (hφ.pow_const s).lintegral_prod_right'.pow_const _
  rw [lintegral_prod _ hφ.aemeasurable, lintegral_prod _ (hφ.pow_const s).aemeasurable]
  calc ∫⁻ x, ∫⁻ y, φ (x, y) ∂ρ' ∂ρ
      ≤ ∫⁻ x, M' * (∫⁻ y, φ (x, y) ^ s ∂σ') ^ (1 / s) ∂ρ :=
        lintegral_mono fun x => h' _ (by fun_prop)
    _ = M' * ∫⁻ x, (∫⁻ y, φ (x, y) ^ s ∂σ') ^ (1 / s) ∂ρ := lintegral_const_mul _ hm
    _ ≤ M' * (M * (∫⁻ x, ((∫⁻ y, φ (x, y) ^ s ∂σ') ^ (1 / s)) ^ s ∂σ) ^ (1 / s)) := by
        gcongr
        exact h _ hm
    _ = _ := by
        simp_rw [← ENNReal.rpow_mul, one_div_mul_cancel h0.ne', ENNReal.rpow_one]
        ring

theorem HolderBound.measure_le (h : HolderBound s M ρ σ) (hs : 1 ≤ s) {t : Set A}
    (ht : MeasurableSet t) : ρ t ≤ M * σ t ^ (1 / s) := by
  have h0 : 0 < s := zero_lt_one.trans_le hs
  have h1 := h _ (measurable_one.indicator ht)
  rw [lintegral_indicator_one ht] at h1
  refine h1.trans_eq ?_
  congr 2
  rw [← lintegral_indicator_one ht]
  refine lintegral_congr fun x => ?_
  by_cases hx : x ∈ t <;> simp [hx, h0]

theorem HolderBound.absolutelyContinuous (h : HolderBound s M ρ σ) (hs : 1 ≤ s) : ρ ≪ σ :=
  .mk fun t ht h0 => by
    have h1 := h.measure_le hs ht
    rwa [h0, ENNReal.zero_rpow_of_pos (by positivity), mul_zero, nonpos_iff_eq_zero] at h1

/-- **Moments along the chain from those under the target.** The `p`-norm of `f` under `ρ` is at
most `M ^ (1 / p)` times its `p s`-norm under `σ`. At `p = ∞` both are the essential supremum. -/
theorem HolderBound.eLpNorm_le {F : Type*} [NormedAddCommGroup F] (h : HolderBound s M ρ σ)
    (hs : 1 ≤ s) {f : A → F} {p : ℝ≥0∞} (hp : p ≠ 0)
    (hf : AEStronglyMeasurable f σ) :
    eLpNorm f p ρ ≤ M ^ (1 / p.toReal) * eLpNorm f (p * ENNReal.ofReal s) σ := by
  have hac := h.absolutelyContinuous hs
  have h0 : 0 < s := zero_lt_one.trans_le hs
  rcases eq_or_ne p ∞ with rfl | hp'
  · rw [ENNReal.top_mul (by simpa using h0), ENNReal.toReal_top, div_zero, ENNReal.rpow_zero,
      one_mul, eLpNorm_exponent_top hf, eLpNorm_exponent_top (hf.mono_ac hac)]
    exact essSup_mono_measure hac
  have hp0 : 0 < p.toReal := ENNReal.toReal_pos hp hp'
  have hps : p * ENNReal.ofReal s ≠ ∞ := ENNReal.mul_ne_top hp' ENNReal.ofReal_ne_top
  rw [eLpNorm_congr_ae (hac.ae_le hf.ae_eq_mk), eLpNorm_congr_ae hf.ae_eq_mk,
    eLpNorm_eq_lintegral_rpow_eNorm_toReal hp hp' hf.stronglyMeasurable_mk.aestronglyMeasurable,
    eLpNorm_eq_lintegral_rpow_eNorm_toReal (mul_ne_zero hp (by simpa using h0)) hps
      hf.stronglyMeasurable_mk.aestronglyMeasurable,
    ENNReal.toReal_mul, ENNReal.toReal_ofReal h0.le]
  have h1 := h _ (hf.stronglyMeasurable_mk.eNorm.pow_const p.toReal)
  simp_rw [← ENNReal.rpow_mul] at h1
  refine (ENNReal.rpow_le_rpow h1 (by positivity)).trans_eq ?_
  rw [ENNReal.mul_rpow_of_nonneg _ _ (by positivity), ← ENNReal.rpow_mul]
  congr 2
  field_simp

end Bound

/-! ### The chain and the pair -/

section Chain

variable {E Ω Ω' F : Type*} [MeasurableSpace E] [MeasurableEq E] [MeasurableSpace Ω]
  [MeasurableSpace Ω'] [NormedAddCommGroup F] {P : Kernel E E} {Q : Kernel (E × E) (E × E)}
  {π₀ π : Measure E} {L : ℕ} {μ : Measure Ω} {W : ℕ → Ω → E × E} {μ' : Measure Ω'}
  {W' : ℕ → Ω' → E × E} [IsMarkovKernel P] [IsMarkovKernel Q] [IsProbabilityMeasure π]
  [IsProbabilityMeasure π₀] {s : ℝ} {M : ℝ≥0∞}

omit [MeasurableEq E] [IsProbabilityMeasure π] [IsProbabilityMeasure π₀] in
/-- The bound at the start holds at every time, when the kernel leaves `π` invariant. -/
theorem HolderBound.chainLaw (h : HolderBound s M π₀ π) (hs : 1 ≤ s) (hπ : P ∘ₘ π = π) (t : ℕ) :
    HolderBound s M (chainLaw π₀ P t) π := by
  induction t with
  | zero => exact h
  | succ t ih => simpa only [Telescopic.chainLaw, hπ] using ih.comp hs P

omit [MeasurableEq E] [IsProbabilityMeasure π] [IsProbabilityMeasure π₀] in
/-- **Moments along the chain.** Let `P` leave `π` invariant and let the start satisfy the bound of
Hölder's inequality with exponent `s ≥ 1` and constant `M`. Then the `p`-norm of `h` under the law
of the chain at every time is at most `M ^ (1 / p)` times its `p s`-norm under `π`. -/
theorem HolderBound.eLpNorm_chainLaw_le (hb : HolderBound s M π₀ π)
    (hs : 1 ≤ s) (hπ : P ∘ₘ π = π) {h : E → F} {p : ℝ≥0∞} (hp : p ≠ 0)
    (hh : AEStronglyMeasurable h π) (t : ℕ) :
    eLpNorm h p (Telescopic.chainLaw π₀ P t) ≤
      M ^ (1 / p.toReal) * eLpNorm h (p * ENNReal.ofReal s) π :=
  (hb.chainLaw hs hπ t).eLpNorm_le hs hp hh

omit [IsMarkovKernel P] in
theorem HolderBound.pairLaw [IsMarkovKernel P] {ρ σ : Measure (E × E)} (h : HolderBound s M ρ σ)
    (hs : 1 ≤ s) (t : ℕ) : HolderBound s M (pairLaw P Q ρ t) (pairLaw P Q σ t) := by
  induction t with
  | zero => exact h
  | succ t ih => exact ih.comp hs _

namespace IsReplicate

/-- **A rate from the meeting time under the target.** Let the coupling move each chain by `P`, let
`P` leave `π` invariant and let the start satisfy the bound of Hölder's inequality with exponent `s`
and constant `M`. Then the total variation distance from the law of the chain at time `t` to `π` is
at most `M ℙ(τ' > t) ^ (1 / s)`, where `τ'` is the time at which two chains started independently
from `π` and coupled without a lag meet. -/
theorem variation_le_holder (hQ : IsCoupling P Q) (hW' : IsReplicate P Q π 0 μ' W')
    (hind' : μ'.map (W' 0) = π.prod π) (hπ : P ∘ₘ π = π) (hs : 1 ≤ s) (h : HolderBound s M π₀ π)
    (t : ℕ) : variation (chainLaw π₀ P t) π ≤
      M * μ' {ω | (t : ℕ∞) < meetingTime 0 W' ω} ^ (1 / s) := by
  set ν := pairLaw P Q (π₀.prod π) t with hν
  have h1 : ν.map Prod.fst = chainLaw π₀ P t := by
    rw [hν, pairLaw_map measurable_fst (laneStep_map_fst hQ 0), Measure.map_fst_prod,
      measure_univ, one_smul]
  have h2 : ν.map Prod.snd = π := by
    rw [hν, pairLaw_map measurable_snd fun t => laneStep_map_snd hQ (Nat.zero_le t),
      Measure.map_snd_prod, measure_univ, one_smul, chainLaw_of_invariant hπ]
  have hb := ((h.prod hs (holderBound_self (ρ := π) hs)).pairLaw (P := P) (Q := Q) hs t).measure_le
    hs measurableSet_unmet
  rw [mul_one, pairLaw_ne hW' hind'] at hb
  calc variation (chainLaw π₀ P t) π
      = variation (ν.map Prod.fst) (ν.map Prod.snd) := by rw [h1, h2]
    _ ≤ ν {z | z.1 ≠ z.2} := variation_map_le measurable_fst measurable_snd
    _ ≤ _ := hb

/-- **The tail of the meeting time, from that under the target.** If the initial states are
independent, `P` leaves `π` invariant and the start satisfies the bound of Hölder's inequality with
exponent `s` and constant `M`, then `ℙ(τ > n + L) ≤ M ^ 2 ℙ(τ' > n) ^ (1 / s)`, where `τ'` is the
time at which two chains started independently from `π` and coupled without a lag meet. -/
theorem measure_lt_meetingTime_le_holder (hW : IsReplicate P Q π₀ L μ W)
    (hind : μ.map (W 0) = π₀.prod π₀) (hW' : IsReplicate P Q π 0 μ' W')
    (hind' : μ'.map (W' 0) = π.prod π) (hπ : P ∘ₘ π = π) (hs : 1 ≤ s) (h : HolderBound s M π₀ π)
    (n : ℕ) : μ {ω | ((n + L : ℕ) : ℕ∞) < meetingTime L W ω} ≤
      M * M * μ' {ω | (n : ℕ∞) < meetingTime 0 W' ω} ^ (1 / s) := by
  have hlaw : ∀ n, μ.map (W (n + L)) = pairLaw P Q ((chainLaw π₀ P L).prod π₀) n := by
    intro n
    induction n with
    | zero => rw [zero_add, hW.map_eq_prod hind le_rfl, pairLaw]
    | succ n ih =>
      have hlane : laneStep P Q L (n + L) = laneStep P Q 0 n := by
        rw [laneStep, laneStep, ite_eq_right (by omega), ite_eq_right (by omega)]
      rw [show n + 1 + L = n + L + 1 by omega, hW.map_succ, hlane, ih, pairLaw]
  have hb := (((h.chainLaw hs hπ L).prod hs h).pairLaw (P := P) (Q := Q) hs n).measure_le hs
    measurableSet_unmet
  rw [pairLaw_ne hW' hind', ← hlaw, Measure.map_apply (hW.measurable _) measurableSet_unmet] at hb
  rw [hW.measure_lt_meetingTime (by omega)]
  exact hb

variable [NormedSpace ℝ F]

-- The tail of the meeting time of a pair, summed, from that under the target.
theorem tsum_ne_top_of_start (hW : IsReplicate P Q π₀ L μ W) (hind : μ.map (W 0) = π₀.prod π₀)
    (hW' : IsReplicate P Q π 0 μ' W') (hind' : μ'.map (W' 0) = π.prod π) (hπ : P ∘ₘ π = π)
    (hs : 1 ≤ s) (hM : M ≠ ∞) (h : HolderBound s M π₀ π) {c : ℝ} (hc : 0 < c)
    (htail : ∑' t : ℕ, μ' {ω | (t : ℕ∞) < meetingTime 0 W' ω} ^ (c / s) ≠ ∞) :
    ∑' t : ℕ, μ {ω | (t : ℕ∞) < meetingTime L W ω} ^ c ≠ ∞ := by
  have := hW.isProbabilityMeasure
  refine tsum_rpow_ne_top_of_shift (fun t => prob_le_one) hc L ?_
  refine ne_top_of_le_ne_top ?_ (_root_.tsum_le_tsum fun n => (ENNReal.rpow_le_rpow
    (measure_lt_meetingTime_le_holder hW hind hW' hind' hπ hs h n) hc.le).trans_eq
      (ENNReal.mul_rpow_of_nonneg _ _ hc.le))
  simp_rw [← ENNReal.rpow_mul, one_div_mul_eq_div]
  rw [ENNReal.tsum_mul_left]
  exact ENNReal.mul_ne_top (ENNReal.rpow_ne_top_of_nonneg hc.le (ENNReal.mul_ne_top hM hM)) htail

theorem tendsto_variation_of_start (hQ : IsCoupling P Q) (hW' : IsReplicate P Q π 0 μ' W')
    (hind' : μ'.map (W' 0) = π.prod π) (hπ : P ∘ₘ π = π) (hs : 1 ≤ s) (hM : M ≠ ∞)
    (h : HolderBound s M π₀ π) {c : ℝ} (hc : 0 < c)
    (htail : ∑' t : ℕ, μ' {ω | (t : ℕ∞) < meetingTime 0 W' ω} ^ (c / s) ≠ ∞) :
    Tendsto (fun t => variation (chainLaw π₀ P t) π) atTop (𝓝 0) := by
  have hs0 : 0 < s := zero_lt_one.trans_le hs
  have hcs : 0 < c / s := div_pos hc hs0
  have hmeet := (ENNReal.tendsto_atTop_zero_of_tsum_ne_top htail).ennrpow_const
    ((c / s)⁻¹ * (1 / s))
  rw [ENNReal.zero_rpow_of_pos (by positivity)] at hmeet
  have h1 := ENNReal.Tendsto.const_mul hmeet (Or.inr hM)
  rw [mul_zero] at h1
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds h1 (fun _ => zero_le)
    fun t => (variation_le_holder hQ hW' hind' hπ hs h t).trans_eq ?_
  rw [← ENNReal.rpow_mul, mul_inv_cancel_left₀ hcs.ne']

/-- **Unbiased, from the meeting time under the target.** Suppose that

* the coupling moves each chain by `P`, and `P` leaves `π` invariant,
* the start satisfies the bound of Hölder's inequality with exponent `s ≥ 1` and a finite constant
  `M`,
* the two initial states of the replicate are independent,
* `1 ≤ q < p` and `h` has moments of order `p s` under `π`, and
* the sum over `t` of `ℙ(τ' > t) ^ ((1 / q - 1 / p) / s)` is finite, where `τ'` is the time at which
  two chains started independently from `π` and coupled without a lag meet.

Then the estimate has a finite `q`-th moment and its mean is the expectation of `h` under `π`, for
every lag `L ≥ 1` and every nonempty averaging set. The convergence of the chain is a consequence
and is not assumed. At `s = 1` the start is at most `M` times `π`, and this is
`IsReplicate.memLp_and_integral_of_stationary`.

Proof: Hölder's inequality bounds the moments of `h` along the chain and the tail of `τ`, and
Jensen's inequality carries the bound from one step to the next. -/
theorem memLp_and_integral_of_start (hQ : IsCoupling P Q)
    (hW : IsReplicate P Q π₀ L μ W) (hind : μ.map (W 0) = π₀.prod π₀)
    (hW' : IsReplicate P Q π 0 μ' W') (hind' : μ'.map (W' 0) = π.prod π) (hπ : P ∘ₘ π = π)
    (hs : 1 ≤ s) (hM : M ≠ ∞) (hb : HolderBound s M π₀ π) (hL : 1 ≤ L) {S : Finset ℕ}
    (hS : S.Nonempty) {h : E → F} {p q : ℝ≥0∞} (hq : 1 ≤ q) (hqp : q < p)
    (hh : MemLp h (p * ENNReal.ofReal s) π)
    (htail : ∑' t : ℕ, μ' {ω | (t : ℕ∞) < meetingTime 0 W' ω} ^
      ((1 / q.toReal - 1 / p.toReal) / s) ≠ ∞) :
    MemLp (replicateEstimate S L W h) q μ ∧ ∫ ω, replicateEstimate S L W h ω ∂μ = ∫ x, h x ∂π :=
  have hc := exponent_pos hq hqp
  hW.memLp_and_integral_of_variation hQ
    (tendsto_variation_of_start hQ hW' hind' hπ hs hM hb hc htail) hL hS hq hqp
    (hh.mono_exponent (le_mul_of_one_le_right' (by simpa using hs)))
    (ENNReal.mul_ne_top (ENNReal.rpow_ne_top_of_nonneg (by positivity) hM)
      hh.eLpNorm_ne_top) (hb.eLpNorm_chainLaw_le hs hπ (zero_lt_one.trans (hq.trans_lt hqp)).ne'
      hh.aestronglyMeasurable)
    (tsum_ne_top_of_start hW hind hW' hind' hπ hs hM hb hc htail)

/-- **Unbiased from a start with an unbounded density.** This is
`IsReplicate.memLp_and_integral_of_start` for a start with the density `g` with respect to `π`,
where `g` has a finite moment of order `r > 1` under `π` and `1 / r + 1 / s = 1`. The other
conditions are the same: the coupling moves each chain by `P`, `P` leaves `π` invariant, the two
initial states are independent, `1 ≤ q < p`, `h` has moments of order `p s` under `π`, and the sum
over `t` of `ℙ(τ' > t) ^ ((1 / q - 1 / p) / s)` is finite, where `τ'` is the time at which two
chains started independently from `π` and coupled without a lag meet. Then the estimate has a finite
`q`-th moment and its mean is the expectation of `h` under `π`, for every lag `L ≥ 1` and every
nonempty averaging set. -/
theorem memLp_and_integral_of_stationary_density (hQ : IsCoupling P Q)
    (hW : IsReplicate P Q π₀ L μ W) (hind : μ.map (W 0) = π₀.prod π₀)
    (hW' : IsReplicate P Q π 0 μ' W') (hind' : μ'.map (W' 0) = π.prod π) (hπ : P ∘ₘ π = π) {r : ℝ}
    (hrs : r.HolderConjugate s) {g : E → ℝ≥0∞} (hg : Measurable g) (hπ₀ : π₀ = π.withDensity g)
    (hgr : ∫⁻ x, g x ^ r ∂π ≠ ∞) (hL : 1 ≤ L) {S : Finset ℕ} (hS : S.Nonempty) {h : E → F}
    {p q : ℝ≥0∞} (hq : 1 ≤ q) (hqp : q < p) (hh : MemLp h (p * ENNReal.ofReal s) π)
    (htail : ∑' t : ℕ, μ' {ω | (t : ℕ∞) < meetingTime 0 W' ω} ^
      ((1 / q.toReal - 1 / p.toReal) / s) ≠ ∞) :
    MemLp (replicateEstimate S L W h) q μ ∧ ∫ ω, replicateEstimate S L W h ω ∂μ = ∫ x, h x ∂π :=
  hW.memLp_and_integral_of_start hQ hind hW' hind' hπ hrs.symm.lt.le
    (ENNReal.rpow_ne_top_of_nonneg (one_div_nonneg.2 hrs.nonneg) hgr)
    (hπ₀ ▸ holderBound_withDensity hrs hg) hL hS hq hqp hh htail

end IsReplicate

end Chain

end Telescopic
