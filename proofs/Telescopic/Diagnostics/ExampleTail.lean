import Telescopic.Diagnostics.TailLimit
import Mathlib.Probability.Distributions.Exponential
import Mathlib.Probability.Distributions.Geometric
import Mathlib.Probability.HasLawExists

/-!
# A light tail that Hill's estimate reads as a heavy one

A geometric law has all moments. When most of its mass is at 1, the largest tenth of the values are
a few small whole numbers whose logarithms are far apart. This file gives a geometric law for which
Hill's estimate has a limit below the threshold 2.

Code: `hill` in `src/telescopic/diagnostics.py`.
-/

namespace Telescopic.Example

open MeasureTheory ProbabilityTheory Set Filter
open scoped Topology unitInterval

theorem exponential_tail {lam : ℝ} (hlam : 0 < lam) (t : ℝ) (ht : 0 ≤ t) :
    (expMeasure lam).real {x | t < id x} = Real.exp (-lam * t) := by
  have := isProbabilityMeasure_expMeasure hlam
  have h := probReal_compl_eq_one_sub (μ := expMeasure lam) (measurableSet_Iic (a := t))
  rw [compl_Iic, ← cdf_eq_real, cdf_expMeasure_eq hlam, ite_eq_left ht, sub_sub_cancel] at h
  rw [neg_mul]
  exact h

/-- An example for the exponential and the Pareto tails. For every rate there is a value `T` with an
exponential tail, and for every exponent `a > 0` the value `exp(T)` with the rate `a` has the Pareto
tail `P(exp(T) > t) = t ^ (-a)` for `t ≥ 1`. Its tail index is `a` at every threshold `u ≥ 1`. -/
theorem exists_exponential_and_pareto {a : ℝ} (ha : 0 < a) :
    ∃ (μ : Measure ℝ), IsProbabilityMeasure μ ∧
      (∀ t, 0 ≤ t → μ.real {x | t < id x} = Real.exp (-a * t)) ∧
      (∀ t, 1 ≤ t → μ.real {x | t < Real.exp x} = (t / 1) ^ (-a)) ∧
      ∀ u, 1 ≤ u → tailIndex μ Real.exp u = a := by
  have := isProbabilityMeasure_expMeasure ha
  have h : ∀ t, 1 ≤ t → (expMeasure a).real {x | t < Real.exp x} = (t / 1) ^ (-a) := by
    intro t ht
    have h0 : 0 < t := by linarith
    have := exponential_tail ha (Real.log t) (Real.log_nonneg ht)
    simp only [id, Real.log_lt_iff_lt_exp h0] at this
    rw [this, div_one, Real.rpow_def_of_pos h0, mul_comm]
  exact ⟨expMeasure a, this, exponential_tail ha, h, fun u hu =>
    tailIndex_pareto Real.measurable_exp ha one_pos h hu⟩

theorem geometric_tail {p : I} (hp : p ≠ 0) (n : ℕ) :
    (geometricMeasure p).real {k | n < k + 1} = (1 - p) ^ n := by
  induction n with
  | zero => simp
  | succ n ih =>
    have h : {k : ℕ | n < k + 1} = {k | n + 1 < k + 1} ∪ {n} := by ext; simp; omega
    rw [h, measureReal_union (by simp) (measurableSet_singleton n),
      geometricMeasure_real_singleton hp] at ih
    rw [pow_succ]
    linarith

/-- The probability that a pair is still apart after a step, in the example below. -/
noncomputable def apart : ℝ := 39 / 125

theorem logExcess_geometric_ge {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω}
    [IsProbabilityMeasure μ] {N : Ω → ℕ} (hN : Measurable N)
    (h : ∀ n : ℕ, μ.real {ω | n < N ω} = apart ^ n) :
    103 / 200 ≤ logExcess μ (fun ω => (N ω : ℝ)) 2 := by
  have hρ : apart ∈ Ioo 0 1 := by unfold apart; constructor <;> norm_num
  have hT : Measurable fun ω => (N ω : ℝ) := measurable_from_nat.comp hN
  have := cond_isProbabilityMeasure (measure_ne_zero_of_real (pow_pos hρ.1 2) (h 2))
  simp only [← Nat.ofNat_lt_cast (α := ℝ)] at this
  have hm : ∀ j : ℕ, MeasurableSet {ω | j < N ω} := fun j => hN measurableSet_Ioi
  have hcond : ∀ j : ℕ, μ[|{ω | (2 : ℝ) < N ω}].real {ω | j + 2 < N ω} = apart ^ j := fun j => by
    simpa only [Nat.lt_sub_iff_add_lt, Nat.cast_ofNat] using cond_geometric hN hρ.1 h 2 j
  let g : Ω → ℝ := fun ω => (Real.log 3 - Real.log 2) * {ω | 0 + 2 < N ω}.indicator 1 ω +
    (2 * Real.log 2 - Real.log 3) * {ω | 1 + 2 < N ω}.indicator 1 ω +
    (Real.log 5 - 2 * Real.log 2) * {ω | 2 + 2 < N ω}.indicator 1 ω
  have hi : ∀ j : ℕ, Integrable ({ω | j + 2 < N ω}.indicator (1 : Ω → ℝ))
      μ[|{ω | (2 : ℝ) < N ω}] := fun j => (integrable_const (1 : ℝ)).indicator (hm _)
  have h01 : Integrable (fun ω => (Real.log 3 - Real.log 2) * {ω | 0 + 2 < N ω}.indicator 1 ω +
      (2 * Real.log 2 - Real.log 3) * {ω | 1 + 2 < N ω}.indicator 1 ω)
      μ[|{ω | (2 : ℝ) < N ω}] := ((hi 0).const_mul _).add ((hi 1).const_mul _)
  have hg : ∫ ω, g ω ∂μ[|{ω | (2 : ℝ) < N ω}] = Real.log 3 - Real.log 2 +
      (2 * Real.log 2 - Real.log 3) * apart + (Real.log 5 - 2 * Real.log 2) * apart ^ 2 := by
    simp only [g]
    rw [integral_add h01 ((hi 2).const_mul _),
      integral_add ((hi 0).const_mul _) ((hi 1).const_mul _), integral_const_mul,
      integral_const_mul, integral_const_mul, integral_indicator_one (hm _),
      integral_indicator_one (hm _), integral_indicator_one (hm _), hcond, hcond, hcond]
    ring
  have hlog2 := Real.log_two_lt_d9
  have hlog2' := Real.log_two_gt_d9
  have hlog3 := Real.log_three_gt_d9
  have hlog3' := Real.log_three_lt_d9
  have hlog5 := Real.log_five_gt_d9
  calc (103 / 200 : ℝ) ≤ ∫ ω, g ω ∂μ[|{ω | (2 : ℝ) < N ω}] := by
        rw [hg, apart]
        linarith
    _ ≤ logExcess μ (fun ω => (N ω : ℝ)) 2 := by
        refine integral_mono_ae (h01.add ((hi 2).const_mul _))
          (integrable_log_cond hT (integral_geometric hN hρ h).1 two_pos) ?_
        filter_upwards [ae_cond_lt (μ := μ) (u := 2) hT] with ω hω
        have hω' : 2 < N ω := by exact_mod_cast hω
        have h0 : (0 : ℝ) < N ω := by exact_mod_cast (by omega : 0 < N ω)
        rw [Real.log_div h0.ne' two_ne_zero]
        obtain h3 | h4 | h5 : N ω = 3 ∨ N ω = 4 ∨ 5 ≤ N ω := by omega
        · simp [g, h3]
        · have : Real.log 4 = 2 * Real.log 2 := by
            rw [show (4 : ℝ) = 2 ^ 2 by norm_num, Real.log_pow]; norm_num
          simp [g, h4, this]
        · have : Real.log 5 ≤ Real.log (N ω) :=
            Real.log_le_log (by norm_num) (by exact_mod_cast h5)
          have e0 : 2 < N ω := by omega
          have e1 : 1 + 2 < N ω := by omega
          have e2 : 2 + 2 < N ω := by omega
          simp [g, e0, e1, e2]
          linarith

/-- An example of a light tail that Hill's estimate reads as a heavy one. The values are geometric
with `P(N > n) = 0.312 ^ n`, and all their moments are finite. For independent values of this law,
Hill's estimate from the largest tenth tends with probability 1 to a limit below 2. So an estimate
below 2 does not show an infinite variance. The code reads `τ - L + 1`. It has this law when a pair
has equal states at the lag with probability 0.688, and then at each later step with the same
probability. For a pair with different states at the lag the value is larger by 1, which this
example does not cover. -/
theorem exists_light_tail_below_two :
    ∃ (Ω : Type) (_ : MeasurableSpace Ω) (μ : Measure Ω) (N : ℕ → Ω → ℕ),
      IsProbabilityMeasure μ ∧ (∀ i, Measurable (N i)) ∧ iIndepFun N μ ∧
      (∀ i, ∀ n : ℕ, μ.real {ω | n < N i ω} = (0.312 : ℝ) ^ n) ∧
      ∃ a < 2, ∀ᵐ ω ∂μ,
        Tendsto (fun n => hillEstimate (fun i => (N i ω : ℝ)) n (n / 10)) atTop (𝓝 a) := by
  have hρ : apart ∈ Ioo 0 1 := by unfold apart; constructor <;> norm_num
  let p : I := ⟨1 - apart, by linarith [hρ.2], by linarith [hρ.1]⟩
  have hp : p ≠ 0 := fun h => by
    have : 1 - apart = 0 := congrArg Subtype.val h
    linarith [hρ.2]
  obtain ⟨Ω, _, μ, X, hX, hlaw, hind, hμ⟩ := exists_iid ℕ (geometricMeasure p)
  have hN : ∀ i, Measurable fun ω => X i ω + 1 := fun i => (hX i).add_const 1
  have hT : ∀ i, Measurable fun ω => ((X i ω + 1 : ℕ) : ℝ) := fun i =>
    measurable_from_nat.comp (hN i)
  have htail : ∀ i, ∀ n : ℕ, μ.real {ω | n < X i ω + 1} = apart ^ n := fun i n => by
    have h := geometric_tail hp n
    rw [← (hlaw i).map_eq, map_measureReal_apply (hX i) .of_discrete] at h
    simpa [p] using h
  have h1 : μ.real {ω | (1 : ℝ) < ((X 0 ω + 1 : ℕ) : ℝ)} = apart := by
    simpa only [Nat.one_lt_cast, pow_one] using htail 0 1
  have h2 : μ.real {ω | (2 : ℝ) < ((X 0 ω + 1 : ℕ) : ℝ)} = apart ^ 2 := by
    simpa only [Nat.ofNat_lt_cast] using htail 0 2
  have hL := logExcess_geometric_ge (hN 0) (htail 0)
  have hlim := tendsto_hill (k := fun n => n / 10) hT
    (fun i => ae_of_all _ fun ω => by positivity)
    (fun i j hij => (hind.indepFun hij).comp (φ := fun n : ℕ => ((n + 1 : ℕ) : ℝ))
      (ψ := fun n : ℕ => ((n + 1 : ℕ) : ℝ)) .of_discrete .of_discrete)
    (fun i => ((hlaw i).identDistrib (hlaw 0)).comp (u := fun n : ℕ => ((n + 1 : ℕ) : ℝ))
      .of_discrete) (s := 1 / 10) (u := 2) (by constructor <;> norm_num) two_pos tendsto_tenth
    (fun v hv => ?_) (fun v hv => ?_) ?_ (by rw [h2]; exact (pow_pos hρ.1 2).ne')
  · refine ⟨Ω, _, μ, fun i ω => X i ω + 1, hμ, hN,
      hind.comp (fun _ n => n + 1) fun _ => .of_discrete, fun i n => ?_, _, ?_, hlim⟩
    · rw [htail, apart]; norm_num
    · rw [h2, tailIndex, ← div_eq_mul_inv, div_lt_iff₀ (by linarith), div_lt_iff₀ (by
        exact pow_pos hρ.1 2)]
      refine lt_of_lt_of_le ?_ (mul_le_mul_of_nonneg_right
        (mul_le_mul_of_nonneg_left hL zero_le_two) (sq_nonneg apart))
      unfold apart; norm_num
  · refine lt_of_lt_of_le (b := apart) (by unfold apart; norm_num) ?_
    rw [← h1]
    refine measureReal_mono fun ω hω => ?_
    have : 2 ≤ X 0 ω + 1 := by exact_mod_cast (show (1 : ℝ) < ((X 0 ω + 1 : ℕ) : ℝ) from hω)
    exact hv.trans_le (by exact_mod_cast this : (2 : ℝ) ≤ ((X 0 ω + 1 : ℕ) : ℝ))
  · refine lt_of_le_of_lt (b := apart ^ 2) ?_ (by unfold apart; norm_num)
    rw [← h2]
    exact measureReal_mono fun ω hω => hv.trans hω
  · exact integrable_max_log (hT 0) (integral_geometric (hN 0) hρ (htail 0)).1 2

end Telescopic.Example
