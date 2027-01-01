import Telescopic.Errors.Adjusted
import Mathlib.Probability.Independence.InfinitePi

/-!
# Rows that satisfy the conditions

Each replicate tosses two fair coins with the values `-1` and `1`. The first is its Stein term `z`,
and the sum of both is its estimate `a`. The best weight is 1, and it removes half of the variance
of `a`. The file shows that these rows satisfy all conditions on the interval of the adjusted
estimate, with the constants `l = L = 1`, so that every relative cutoff `ε < 1` is allowed. The
folds are those of the code.
-/

namespace Telescopic.Example

open MeasureTheory ProbabilityTheory Filter Finset
open scoped ENNReal Topology

/-- The value `1` or `-1` of a coin. -/
def coinSign (x : Bool) : ℝ := if x then 1 else -1

/-- The law of two independent fair coins. -/
noncomputable def coins : Measure (Bool × Bool) := (4 : ℝ≥0∞)⁻¹ • Measure.count

theorem integral_coins (f : Bool × Bool → ℝ) : ∫ x, f x ∂coins =
    (f (true, true) + f (true, false) + f (false, true) + f (false, false)) / 4 := by
  rw [coins, integral_smul_measure, integral_fintype .of_finite]
  simp [Fintype.sum_prod_type]
  ring

instance : IsProbabilityMeasure coins := ⟨by
  rw [coins, smul_apply, Measure.count_univ, ENat.card_eq_coe_fintype_card, smul_eq_mul]
  exact ENNReal.inv_mul_cancel (by norm_num) (by norm_num)⟩

/-- The row `(a, z)` of a replicate: the sum of its coins and the first coin. -/
def coinRow (x : Bool × Bool) : ℝ × (Unit → ℝ) :=
  (coinSign x.1 + coinSign x.2, fun _ => coinSign x.1)

theorem controlRows_coins : ControlRows (Measure.infinitePi fun _ : ℕ => coins)
    (fun r ω => coinRow (ω r)) 0 (fun _ => 1) 1 1 1 := by
  have hm : Measurable coinRow := measurable_of_finite _
  have hlaw := measurePreserving_eval_infinitePi fun _ : ℕ => coins
  have hint : ∀ f : Bool × Bool → ℝ,
      ∫ ω, f (ω 0) ∂(Measure.infinitePi fun _ : ℕ => coins) = ∫ x, f x ∂coins := fun f =>
    HasLaw.integral_comp ⟨(hlaw 0).aemeasurable, (hlaw 0).map_eq⟩
      (measurable_of_finite f).aestronglyMeasurable
  refine ⟨fun r => hm.comp (measurable_pi_apply r), iIndepFun_infinitePi fun _ => hm,
    fun r => IdentDistrib.comp ⟨(hlaw r).aemeasurable, (hlaw 0).aemeasurable,
      (hlaw r).map_eq.trans (hlaw 0).map_eq.symm⟩ hm, ?_, ?_, fun _ => ?_, fun _ => ?_, ?_,
    one_pos, one_pos, fun w => ?_, fun w => ?_⟩
  · obtain ⟨C, hC⟩ := (Set.finite_range fun x => ‖coinRow x‖).bddAbove
    exact MemLp.of_bound (hm.comp (measurable_pi_apply 0)).aestronglyMeasurable C
      (ae_of_all _ fun ω => hC ⟨ω 0, rfl⟩)
  · rw [hint fun x => (coinRow x).1, integral_coins]
    norm_num [coinRow, coinSign]
  · rw [hint fun x => (coinRow x).2 _, integral_coins]
    norm_num [coinRow, coinSign]
  · rw [hint fun x => (coinRow x).2 _ * ((coinRow x).1 - 0 - ∑ i, (coinRow x).2 i * 1),
      integral_coins]
    norm_num [coinRow, coinSign]
  · rw [hint fun x => ((coinRow x).1 - 0 - ∑ i, (coinRow x).2 i * 1) ^ 2, integral_coins]
    norm_num [coinRow, coinSign]
  · rw [hint fun x => rowDot (coinRow x).2 w ^ 2, integral_coins]
    simp only [rowDot_eq, coinRow, coinSign, Fintype.sum_option]
    norm_num
    linarith
  · rw [hint fun x => rowDot (coinRow x).2 w ^ 2, integral_coins]
    simp only [rowDot_eq, coinRow, coinSign, Fintype.sum_option]
    norm_num
    linarith

/-- The largest share of one replicate in the variance of these estimates `a` tends to 0 with
probability 1. -/
theorem ae_tendsto_varianceShare_coins (ρ : ℝ) :
    ∀ᵐ ω ∂Measure.infinitePi fun _ : ℕ => coins,
      Tendsto (fun R : ℕ => varianceShare ρ fun r : Fin R => (coinRow (ω r)).1) atTop (𝓝 0) :=
  ae_tendsto_varianceShare controlRows_coins.memLp.fst
    (fun _ _ hij => (controlRows_coins.indep.indepFun hij).comp measurable_fst measurable_fst)
    (fun r => (controlRows_coins.ident r).comp measurable_fst) ρ

/-- **The interval of the code for these rows.** With four folds by position, a relative cutoff `ε`
between 0 and 1, largest values `T n` of the first test that converge to `τ`, and multipliers that
converge to `c'`, the coverage differs from `P(|Z| ≤ c')` by at most `δ + 4 P(|Z| > τ)` from some
number of replicates on, for every `δ > 0`. -/
theorem eventually_abs_coverage_coins_sub_le {ε : ℝ} (hε : 0 < ε) (hε1 : ε < 1)
    {solve : FoldSolver Unit (positionFold 4)} (hs : SolvesFolds ε solve) {T : ℕ → ℝ} {τ : ℝ}
    (hT : Tendsto T atTop (𝓝 τ)) (ρ : ℝ) {η : ℝ} (hη : η < 1) {c : ℕ → ℝ} {c' : ℝ}
    (hc : Tendsto c atTop (𝓝 c')) {δ : ℝ} (hδ : 0 < δ) :
    ∀ᶠ R in atTop, |(Measure.infinitePi fun _ : ℕ => coins).real {ω |
        |crossFitEstimate (fun s : Fin R => positionFold 4 s)
            (fun c => codeWeights (solve R c) (testValue (positionFold 4) T R c) ρ η)
            (fun r => coinRow (ω r)) - 0| ≤
          c R * adjustedError solve (codeKeeps solve (testValue (positionFold 4) T) ρ η) R
            fun r => coinRow (ω r)} - (gaussianReal 0 1).real {z | |z| ≤ c'}| ≤
      δ + 4 * (gaussianReal 0 1).real {z | τ < |z|} := by
  have h := controlRows_coins.eventually_abs_coverage_code_sub_le_level
    (infinite_positionFold_ne (J := 4) (by norm_num)) hε (by nlinarith) hs hT ρ hη hc hδ
  have h4 : (Fintype.card (Fin 4) : ℝ) * Fintype.card Unit = 4 := by simp
  rw [h4] at h
  exact h

end Telescopic.Example
