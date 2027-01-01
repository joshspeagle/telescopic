import Telescopic.Diagnostics.Absent
import Mathlib.Analysis.Calculus.Deriv.MeanValue
import Mathlib.Analysis.Calculus.Deriv.Polynomial

/-!
# The upper limit for the fraction of late pairs

The result of a run reports the fraction of pairs that were still unmet `k` steps after the lag, and
an upper limit for the probability of this event, by the method of Clopper and Pearson. This file
shows that the limit is at least the true probability with probability at least `1 - α`, and that it
is the number that the code finds as a root. When no pair is late, the limit is `1 - α ^ (1 / R)`.

The replicates are independent. The code counts a pair that a cap stopped as late, which can raise
the count above the number of pairs that are late. The result on coverage allows for this.

Code: `late_fraction_upper` in `Result._diagnostics`, `src/telescopic/results.py`, which calls
`binomtest(...).proportion_ci(0.95).high` of SciPy.
-/

namespace Telescopic

open MeasureTheory ProbabilityTheory Set
open scoped unitInterval

/-- For a probability measure `ν` on the whole numbers, the number drawn from `ν` is one whose lower
tail `ν {0, ..., k}` is below `α` with probability at most `α`. -/
theorem measureReal_tail_lt_le (ν : Measure ℕ) [IsProbabilityMeasure ν] {α : ℝ} (hα : 0 ≤ α) :
    ν.real {k | ν.real (Iic k) < α} ≤ α := by
  have hS : {k | ν.real (Iic k) < α} = ⋃ n, {k | ν.real (Iic k) < α} ∩ Iic n := by
    rw [← inter_iUnion, iUnion_Iic, inter_univ]
  rw [measureReal_def, hS, Monotone.measure_iUnion fun a b hab =>
    inter_subset_inter_right _ (Iic_subset_Iic.2 hab)]
  refine ENNReal.toReal_le_of_le_ofReal hα (iSup_le fun n => ?_)
  obtain h | h := ({k | ν.real (Iic k) < α} ∩ Iic n).eq_empty_or_nonempty
  · simp [h]
  obtain ⟨k, hk, hmax⟩ := ((finite_Iic n).subset inter_subset_right).exists_maximal h
  refine (measure_mono fun j hj => ?_ : _ ≤ ν (Iic k)).trans ?_
  · exact (le_total j k).elim id fun hkj => hmax hj hkj
  · rw [← ofReal_measureReal]
    exact ENNReal.ofReal_le_ofReal hk.1.le

/-- The probability of at most `k` events among `R` independent ones of probability `q`. -/
noncomputable def lowerTail (R k : ℕ) (q : ℝ) : ℝ :=
  ∑ i ∈ Finset.range (k + 1), R.choose i * q ^ i * (1 - q) ^ (R - i)

theorem binomial_real_Iic (R k : ℕ) (p : I) : Bin(R, p).real (Iic k) = lowerTail R k p := by
  rw [show (Iic k : Set ℕ) = ↑(Finset.range (k + 1)) by ext; simp,
    ← sum_measureReal_singleton]
  exact Finset.sum_congr rfl fun i _ => binomial_real_singleton R i p

theorem lowerTail_eq_eval (R k : ℕ) (q : ℝ) :
    lowerTail R k q = (∑ i ∈ Finset.range (k + 1), bernsteinPolynomial ℝ R i).eval q := by
  simp [lowerTail, bernsteinPolynomial, Polynomial.eval_finsetSum]

theorem hasDerivAt_lowerTail (R k : ℕ) (q : ℝ) :
    HasDerivAt (lowerTail (R + 1) k) (-((R + 1) * (R.choose k * q ^ k * (1 - q) ^ (R - k)))) q := by
  have h : ∀ k, Polynomial.derivative
      (∑ i ∈ Finset.range (k + 1), bernsteinPolynomial ℝ (R + 1) i) =
        -((R + 1 : ℕ) * bernsteinPolynomial ℝ R k) := by
    intro k
    induction k with
    | zero =>
      simp [bernsteinPolynomial.derivative_zero]
      ring
    | succ k ih =>
      rw [Finset.sum_range_succ, Polynomial.derivative_add, ih, bernsteinPolynomial.derivative_succ,
        Nat.add_sub_cancel]
      ring
  rw [show lowerTail (R + 1) k = fun q => _ from funext (lowerTail_eq_eval (R + 1) k)]
  convert Polynomial.hasDerivAt _ q using 1
  rw [h]
  simp [bernsteinPolynomial]

theorem strictAntiOn_lowerTail {R k : ℕ} (hk : k < R) :
    StrictAntiOn (lowerTail R k) (Icc 0 1) := by
  obtain ⟨R, rfl⟩ : ∃ n, R = n + 1 := ⟨R - 1, by omega⟩
  refine strictAntiOn_of_deriv_neg (convex_Icc 0 1)
    (fun q _ => (hasDerivAt_lowerTail R k q).continuousAt.continuousWithinAt) fun q hq => ?_
  rw [interior_Icc] at hq
  have h1 := hq.1
  have h2 : 0 < 1 - q := sub_pos.2 hq.2
  have h3 : 0 < R.choose k := Nat.choose_pos (by omega)
  rw [(hasDerivAt_lowerTail R k q).deriv, neg_lt_zero]
  positivity

theorem lowerTail_zero (R k : ℕ) : lowerTail R k 0 = 1 := by
  rw [lowerTail, Finset.sum_range_succ']
  simp

theorem lowerTail_one {R k : ℕ} (hk : k < R) : lowerTail R k 1 = 0 :=
  Finset.sum_eq_zero fun i hi => by
    have := Finset.mem_range.1 hi
    simp [show R - i ≠ 0 by omega]

/-- The one-sided upper limit of Clopper and Pearson at the level `1 - α`: the largest `q` in
`[0, 1]` under which at most `k` events among `R` have a probability of at least `α`. -/
noncomputable def upperLimit (α : ℝ) (R k : ℕ) : ℝ := sSup {q ∈ Icc 0 1 | α ≤ lowerTail R k q}

theorem sSup_eq_iff_of_strictAntiOn {f : ℝ → ℝ} (hanti : StrictAntiOn f (Icc 0 1))
    (hcont : ContinuousOn f (Icc 0 1)) {α : ℝ} (hα : α ∈ Icc (f 1) (f 0)) {q : ℝ}
    (hq : q ∈ Icc 0 1) : sSup {q ∈ Icc 0 1 | α ≤ f q} = q ↔ f q = α := by
  have key : ∀ x ∈ Icc (0 : ℝ) 1, f x = α → sSup {q ∈ Icc 0 1 | α ≤ f q} = x := by
    intro x hx hxα
    have : {q ∈ Icc (0 : ℝ) 1 | α ≤ f q} = Icc 0 x := by
      ext y
      refine ⟨fun hy => ⟨hy.1.1, ?_⟩, fun hy => ?_⟩
      · exact (hanti.le_iff_ge hx hy.1).1 (hxα.trans_le hy.2)
      · have hy' : y ∈ Icc (0 : ℝ) 1 := ⟨hy.1, hy.2.trans hx.2⟩
        exact ⟨hy', hxα.symm.trans_le ((hanti.le_iff_ge hx hy').2 hy.2)⟩
    rw [this, csSup_Icc hx.1]
  refine ⟨fun h => ?_, key q hq⟩
  obtain ⟨x, hx, hxα⟩ := intermediate_value_Icc' zero_le_one hcont hα
  rw [← h, key x hx hxα, hxα]

/-- The upper limit is the number that the code computes. For `k < R` it is the one point `q` of
`[0, 1]` where the probability of at most `k` events is equal to `α`. -/
theorem upperLimit_eq_iff {α : ℝ} (hα : α ∈ Ioo 0 1) {R k : ℕ} (hk : k < R) {q : ℝ}
    (hq : q ∈ Icc 0 1) : upperLimit α R k = q ↔ lowerTail R k q = α := by
  have hcont : Continuous (lowerTail R k) := by
    unfold lowerTail; fun_prop
  have hα' : α ∈ Icc (lowerTail R k 1) (lowerTail R k 0) := by
    rw [lowerTail_one hk, lowerTail_zero]
    exact Ioo_subset_Icc_self hα
  exact sSup_eq_iff_of_strictAntiOn (strictAntiOn_lowerTail hk) hcont.continuousOn hα' hq

/-- When all `R` events occur, the upper limit is 1, for every `α ≤ 1`. -/
theorem upperLimit_self {α : ℝ} (hα : α ≤ 1) (R : ℕ) : upperLimit α R R = 1 := by
  have h : ∀ q, lowerTail R R q = 1 := fun q => by
    have := add_pow q (1 - q) R
    rw [add_sub_cancel, one_pow] at this
    rw [this]
    exact Finset.sum_congr rfl fun i _ => by ring
  have : {q ∈ Icc (0 : ℝ) 1 | α ≤ lowerTail R R q} = Icc 0 1 := by
    ext y
    exact ⟨fun hy => hy.1, fun hy => ⟨hy, hα.trans_eq (h y).symm⟩⟩
  rw [upperLimit, this, csSup_Icc zero_le_one]

/-- When none of `R ≥ 1` events occurs, the upper limit is `1 - α ^ (1 / R)`. -/
theorem upperLimit_zero {α : ℝ} (hα : α ∈ Ioo 0 1) {R : ℕ} (hR : 0 < R) :
    upperLimit α R 0 = 1 - α ^ (1 / R : ℝ) := by
  have h0 := Real.rpow_nonneg hα.1.le (1 / R : ℝ)
  have h1 := Real.rpow_le_one hα.1.le hα.2.le (by positivity : (0 : ℝ) ≤ 1 / R)
  refine (upperLimit_eq_iff hα hR ⟨by linarith, by linarith⟩).2 ?_
  simp only [lowerTail, zero_add, Finset.sum_range_one, Nat.choose_zero_right, Nat.cast_one,
    pow_zero, mul_one, one_mul, tsub_zero, sub_sub_cancel]
  rw [← Real.rpow_natCast, ← Real.rpow_mul hα.1.le, one_div_mul_cancel (by positivity),
    Real.rpow_one]

theorem lowerTail_le_lowerTail {R k l : ℕ} (h : k ≤ l) {q : ℝ} (hq : q ∈ Icc 0 1) :
    lowerTail R k q ≤ lowerTail R l q :=
  Finset.sum_le_sum_of_subset_of_nonneg (Finset.range_subset_range.2 (by omega)) fun i _ _ =>
    mul_nonneg (mul_nonneg (Nat.cast_nonneg _) (pow_nonneg hq.1 _))
      (pow_nonneg (sub_nonneg.2 hq.2) _)

/-- **The upper limit covers.** Let `E r` be `R` independent events of the same probability `p`,
such as the event that the pair of the replicate `r` is still unmet `k` steps after the lag. Let `K`
be the number of events that occur, or any larger count. Then the upper limit from `K` is at least
`p` with probability at least `1 - α`. The code takes `α = 0.05`. -/
theorem upperLimit_covers {ι Ω : Type*} [Fintype ι] [MeasurableSpace Ω] {μ : Measure Ω}
    [IsProbabilityMeasure μ] {E : ι → Set Ω} (hE : ∀ r, MeasurableSet (E r)) (hind : iIndepSet E μ)
    {p : I} (hp : ∀ r, μ.real (E r) = p) {K : Ω → ℕ} (hK : ∀ ω, {r | ω ∈ E r}.ncard ≤ K ω) {α : ℝ}
    (hα : 0 ≤ α) : 1 - α ≤ μ.real {ω | (p : ℝ) ≤ upperLimit α (Fintype.card ι) (K ω)} := by
  set R := Fintype.card ι
  have hm : Measurable fun ω => {r | ω ∈ E r}.ncard :=
    measurable_ncard.comp (.of_mem fun r => (hE r).mem)
  have hlaw := map_count_eq_binomial hE hind hp
  have hlow : μ.real {ω | lowerTail R {r | ω ∈ E r}.ncard p < α} ≤ α := by
    have h := measureReal_tail_lt_le Bin(R, p) hα
    simp only [binomial_real_Iic] at h
    rwa [← hlaw, map_measureReal_apply hm .of_discrete] at h
  have hms : MeasurableSet {ω | lowerTail R {r | ω ∈ E r}.ncard p < α} :=
    hm (.of_discrete : MeasurableSet {k | lowerTail R k p < α})
  have h1 := probReal_compl_eq_one_sub (μ := μ) hms
  refine le_trans (by linarith) (h1.symm.le.trans (measureReal_mono fun ω hω => ?_))
  have hbdd : BddAbove {q ∈ Icc (0 : ℝ) 1 | α ≤ lowerTail R (K ω) q} :=
    ⟨1, fun q hq => hq.1.2⟩
  exact le_csSup hbdd ⟨p.property, (not_lt.1 hω).trans (lowerTail_le_lowerTail (hK ω) p.property)⟩

end Telescopic
