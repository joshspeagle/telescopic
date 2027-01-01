import Telescopic.Errors.Distance
import Telescopic.Errors.FalseAlarm
import Telescopic.Errors.Student

/-!
# The coverage of the adjusted interval in the limit

The replicates give independent rows `(a_r, z_r)` with the same law, finite second moments and
`E[z_r] = 0`. The code adjusts the replicates of each fold with least-squares weights from the other
folds, and reports the mean of the adjusted values with the jackknife standard error. This file
proves that, as the number of replicates grows, the coverage of this interval differs from its
nominal value by at most the probability that the first test of the code rejects a fold, plus an
error that tends to 0.

The first theorem leaves out the test for a mean of `z` far from 0. It allows all other decisions of
the code. The second theorem is about the full rule. That test rejects a fold of a valid run with a
small probability that does not vanish, and a rejected fold is not adjusted. So the coverage differs
from the nominal one by at most the probability that the test rejects some fold, up to an error that
tends to 0. The third theorem bounds this probability by the size of the test. The last theorem
takes the multiplier and the largest value of the test from `Student.lean`, as the code does. The
coverage is then within `10⁻³` of the level of the interval in the limit.

The results say nothing about the coverage at a fixed number of replicates, and they leave out
rounding. Runs in which `a` is an affine function of `z` are left out too, because the error bar
then tends to 0 faster than `1 / √R`.

Code: `control_variate_estimate`, `_cross_fit` and `_with_errors` in
`src/telescopic/control_variates.py`.
-/

namespace Telescopic

open MeasureTheory ProbabilityTheory Filter Finset
open scoped Topology Function

variable {K Ω C : Type*} [Fintype K] [MeasurableSpace Ω] [DecidableEq C]
  {μ : Measure Ω} [IsProbabilityMeasure μ] {X : ℕ → Ω → ℝ × (K → ℝ)} {θ : ℝ} {b : K → ℝ}
  {σ l L : ℝ} {fold : ℕ → C}

/-- **The decisions of the code.** The weights of the fold `c` are kept if its training rows pass
the test for a mean of `z` far from 0, with the largest value `t R c`, and the other tests
(`Drops`). -/
def codeKeeps (solve : FoldSolver K fold) (t : ℕ → C → ℝ) (ρ η : ℝ) : FoldRule K fold :=
  fun R c x => ¬ (Rejects (t R c) x ∨ Drops (solve R c) ρ η x)

/-- With these decisions the adjusted estimate is the cross-fitted estimate with `codeWeights`. -/
theorem adjustedEstimate_codeKeeps (solve : FoldSolver K fold) (t : ℕ → C → ℝ) (ρ η : ℝ) (R : ℕ) :
    adjustedEstimate solve (codeKeeps solve t ρ η) R =
      crossFitEstimate (fun s : Fin R => fold s) fun c => codeWeights (solve R c) (t R c) ρ η := by
  simp only [codeWeights_eq]
  rfl

theorem measureReal_normalMultiplier_lt_abs {α : ℝ} (h0 : 0 < α) (h1 : α < 1) :
    (gaussianReal 0 1).real {z | normalMultiplier (1 - α) < |z|} = α := by
  have h := probReal_compl_eq_one_sub (μ := gaussianReal 0 1)
    (measurableSet_le (by fun_prop : Measurable fun z : ℝ => |z|)
      (measurable_const (a := normalMultiplier (1 - α))))
  rw [measureReal_abs_le_normalMultiplier (by linarith) (by linarith), sub_sub_cancel] at h
  refine (congrArg _ ?_).trans h
  ext z
  simp

namespace ControlRows

variable (h : ControlRows μ X θ b σ l L)

include h

/-- **The interval without the first test.** Let the rows satisfy `ControlRows`, and let infinitely
many replicates lie outside each fold. Let `solve` compute least squares through a pseudo-inverse
with a relative cutoff `ε > 0` such that `ε² L < l`, and let `η < 1`. The weights of a fold are kept
or set to 0 by the tests of the code, except the test for a mean of `z` far from 0. Let the
multipliers `c R` converge to `c'`. Then the probability that the interval of the adjusted estimate
with the jackknife standard error contains `θ` converges to `P(|Z| ≤ c')` for `Z` standard
normal. -/
theorem tendsto_coverage_adjusted [Fintype C] (hfold : ∀ c, {r | fold r ≠ c}.Infinite) {ε : ℝ}
    (hε : 0 < ε) (hεL : ε ^ 2 * L < l) {solve : FoldSolver K fold}
    (hs : SolvesFolds ε solve) (ρ : ℝ) {η : ℝ} (hη : η < 1) {c : ℕ → ℝ} {c' : ℝ}
    (hc : Tendsto c atTop (𝓝 c')) :
    Tendsto (fun R => μ.real {ω |
      |adjustedEstimate solve (fun R c x => ¬ Drops (solve R c) ρ η x) R (firstRows X R ω) - θ| ≤
        c R * adjustedError solve (fun R c x => ¬ Drops (solve R c) ρ η x) R (firstRows X R ω)})
      atTop (𝓝 ((gaussianReal 0 1).real {z | |z| ≤ c'})) := by
  obtain ⟨keep, hkeep⟩ : ∃ keep : FoldRule K fold, keep = fun R c x => ¬ Drops (solve R c) ρ η x :=
    ⟨_, rfl⟩
  rw [← hkeep]
  have hclose := h.ae_eventually_close hfold hεL hs ρ hη (keep := keep) fun R c => by rw [hkeep]
  have hkm : ∀ R c, MeasurableSet {x | keep R c x} := fun R c => by
    rw [hkeep]
    exact (measurableSet_drops (hs R c) hε ρ η).compl
  have hrow : ∀ R, Measurable fun ω => firstRows X R ω := fun R =>
    Measurable.of_eval fun r => h.measurable r
  have hest : ∀ R, Measurable fun ω => adjustedEstimate solve keep R (firstRows X R ω) := fun R =>
    (measurable_crossFitEstimate fun c => measurable_keptWeights (hs R c) hε (hkm R c)).comp
      (hrow R)
  have hps : ∀ R, Measurable fun ω =>
      pseudoValue (fun s : Fin R => fold s) (solve R) (keep R) (firstRows X R ω) := fun R =>
    Measurable.of_eval fun r => (measurable_pseudoValue (hs R) hε (hkm R) r).comp (hrow R)
  have hfix : Measurable (fixedValue b : ℝ × (K → ℝ) → ℝ) := by unfold fixedValue; fun_prop
  have hv : MemLp (fun ω => fixedValue b (X 0 ω)) 2 μ :=
    h.memLp.fst.sub (memLp_finsetSum _ fun k _ => (h.memLp.snd.eval k).mul_const (b k))
  have herr : ∀ ω, (X 0 ω).1 - θ - ∑ k, (X 0 ω).2 k * b k = fixedValue b (X 0 ω) - θ :=
    fun ω => by rw [fixedValue]; ring
  have hmean : ∫ ω, fixedValue b (X 0 ω) ∂μ = θ := by
    have h1 := h.integral_error
    simp only [rowDot_withIntercept, ← sub_sub, herr] at h1
    rw [integral_sub (hv.integrable one_le_two) (integrable_const _)] at h1
    simpa [sub_eq_zero] using h1
  have hvar : Var[fun ω => fixedValue b (X 0 ω); μ] = σ ^ 2 := by
    rw [variance_eq_integral hv.aestronglyMeasurable.aemeasurable, hmean, ← h.resid]
    simp only [herr]
  have hsize := fun R => h.integrable_foldSize (fold := fold) R
  have hsm : ∀ R, Measurable fun ω => foldSize fold R (firstRows X R ω) :=
    fun R => (measurable_foldSize R).comp (hrow R)
  have hs0 : ∀ R ω, 0 ≤ foldSize fold R (firstRows X R ω) :=
    fun R ω => zero_le_one.trans (one_le_foldSize R _)
  have hmain := tendsto_coverage_of_close (v := fun r ω => fixedValue b (X r ω)) hv
    (h.indep.comp (fun _ => fixedValue b) fun _ => hfix) (fun r => (h.ident r).comp hfix)
    (by rw [hvar]; exact (pow_pos h.pos 2).ne') hest hps
    (tendstoInMeasure_zero_of_abs_le (fun R => by
        have h1 : Measurable fun ω => mean fun r : Fin R => fixedValue b (X r ω) :=
          measurable_mean.comp (Measurable.of_eval fun r => hfix.comp (h.measurable r))
        exact ((hest R).sub h1).const_mul _) hsm hs0 (fun R => (hsize R).1) (fun R => (hsize R).2)
      fun δ hδ => by
        filter_upwards [hclose] with ω hω
        filter_upwards [hω δ hδ] with R hR using hR.1)
    (tendstoInMeasure_zero_of_abs_le (fun R => by
        have h1 := hps R
        have h2 : ∀ r : Fin R, Measurable fun ω => fixedValue b (X r ω) :=
          fun r => hfix.comp (h.measurable r)
        fun_prop) hsm hs0 (fun R => (hsize R).1) (fun R => (hsize R).2)
      fun δ hδ => by
        filter_upwards [hclose] with ω hω
        filter_upwards [hω δ hδ] with R hR
        rw [abs_of_nonneg (div_nonneg (sum_nonneg fun _ _ => sq_nonneg _) (Nat.cast_nonneg _))]
        exact hR.2)
    hc
  rw [hmean] at hmain
  exact hmain

/-- **The interval of the code.** Let the rows satisfy `ControlRows`, and let infinitely many
replicates lie outside each fold. Let `solve` compute least squares through a pseudo-inverse with a
relative cutoff `ε > 0` such that `ε² L < l`, and let `η < 1`. Let the multipliers `c R` converge to
`c'`. The estimate takes the weights of the code (`codeWeights`), and its standard error is that of
the mean of the pseudo-values. Then, for every `δ > 0` and from some `R` on, the coverage of the
interval differs from `P(|Z| ≤ c')` by at most `δ` plus the probability that the test for a mean of
`z` far from 0 rejects some fold. Here `Z` is standard normal. The largest values `t R c` of the
test can be any numbers. -/
theorem eventually_abs_coverage_code_sub_le [Fintype C] (hfold : ∀ c, {r | fold r ≠ c}.Infinite)
    {ε : ℝ} (hε : 0 < ε) (hεL : ε ^ 2 * L < l) {solve : FoldSolver K fold}
    (hs : SolvesFolds ε solve) (t : ℕ → C → ℝ) (ρ : ℝ) {η : ℝ} (hη : η < 1)
    {c : ℕ → ℝ} {c' : ℝ} (hc : Tendsto c atTop (𝓝 c')) {δ : ℝ} (hδ : 0 < δ) :
    ∀ᶠ R in atTop, |μ.real {ω | |crossFitEstimate (fun s : Fin R => fold s)
        (fun c => codeWeights (solve R c) (t R c) ρ η) (firstRows X R ω) - θ| ≤
          c R * adjustedError solve (codeKeeps solve t ρ η) R (firstRows X R ω)} -
        (gaussianReal 0 1).real {z | |z| ≤ c'}| ≤
      δ + μ.real {ω | ∃ c, Rejects (t R c) fun s : {s : Fin R // fold s ≠ c} => X s ω} := by
  have h1 := h.tendsto_coverage_adjusted hfold hε hεL hs ρ hη hc
  filter_upwards [(Metric.tendsto_nhds.1 h1 δ hδ)] with R hR
  rw [Real.dist_eq] at hR
  simp only [← adjustedEstimate_codeKeeps]
  -- the two intervals agree unless the test rejects some fold
  have h2 : ∀ ω, (¬ ∃ c, Rejects (t R c) fun s : {s : Fin R // fold s ≠ c} => X s ω) →
      adjustedEstimate solve (codeKeeps solve t ρ η) R (firstRows X R ω) =
        adjustedEstimate solve (fun R c x => ¬ Drops (solve R c) ρ η x) R (firstRows X R ω) ∧
      adjustedError solve (codeKeeps solve t ρ η) R (firstRows X R ω) =
        adjustedError solve (fun R c x => ¬ Drops (solve R c) ρ η x) R (firstRows X R ω) := by
    intro ω hω
    have h3 : ∀ c, codeKeeps solve t ρ η R c (fun s => firstRows X R ω s) ↔
        ¬ Drops (solve R c) ρ η fun s : {s : Fin R // fold s ≠ c} => firstRows X R ω s :=
      fun c => not_congr (or_iff_right fun h4 => hω ⟨c, h4⟩)
    exact ⟨adjustedEstimate_congr h3, congrArg standardError (pseudoValue_congr h3)⟩
  have h3 : ∀ {A B E : Set Ω}, (∀ ω ∉ E, ω ∈ A ↔ ω ∈ B) → |μ.real A - μ.real B| ≤ μ.real E := by
    intro A B E hAB
    have h4 : ∀ {A B : Set Ω}, (∀ ω ∉ E, ω ∈ A → ω ∈ B) → μ.real A ≤ μ.real B + μ.real E :=
      fun hAB => (measureReal_mono fun ω hω => or_iff_not_imp_right.2 fun hE => hAB ω hE hω).trans
        (measureReal_union_le _ _)
    rw [abs_le]
    constructor <;> linarith [h4 fun ω hE => (hAB ω hE).1, h4 fun ω hE => (hAB ω hE).2]
  refine (abs_sub_le _ _ _).trans ((add_le_add (h3 fun ω hω => ?_) hR.le).trans_eq (add_comm _ _))
  obtain ⟨h5, h6⟩ := h2 ω hω
  rw [Set.mem_ofPred_eq, Set.mem_ofPred_eq, h5, h6]

/-- **The interval of the code with the size of its first test.** Under the conditions of
`eventually_abs_coverage_code_sub_le`, let the largest value of the test for a mean of `z` far from
0 be `T n` for `n` training rows, and let `T n` converge to `τ`. Then, for every `δ > 0` and from
some `R` on, the coverage of the interval differs from `P(|Z| ≤ c')` by at most `δ` plus
`J q P(|Z| > τ)`, for `J` folds and `q` columns of `z`. `AdjustedExample.lean` applies this theorem
to rows that satisfy all conditions, and `Invertible.lean` shows when `ControlRows` holds. -/
theorem eventually_abs_coverage_code_sub_le_level [Fintype C]
    (hfold : ∀ c, {r | fold r ≠ c}.Infinite) {ε : ℝ} (hε : 0 < ε) (hεL : ε ^ 2 * L < l)
    {solve : FoldSolver K fold} (hs : SolvesFolds ε solve) {T : ℕ → ℝ} {τ : ℝ}
    (hT : Tendsto T atTop (𝓝 τ)) (ρ : ℝ) {η : ℝ} (hη : η < 1)
    {c : ℕ → ℝ} {c' : ℝ} (hc : Tendsto c atTop (𝓝 c')) {δ : ℝ} (hδ : 0 < δ) :
    ∀ᶠ R in atTop, |μ.real {ω | |crossFitEstimate (fun s : Fin R => fold s)
        (fun c => codeWeights (solve R c) (testValue fold T R c) ρ η) (firstRows X R ω) - θ| ≤
          c R * adjustedError solve (codeKeeps solve (testValue fold T) ρ η) R (firstRows X R ω)} -
        (gaussianReal 0 1).real {z | |z| ≤ c'}| ≤
      δ + Fintype.card C * Fintype.card K * (gaussianReal 0 1).real {z | τ < |z|} := by
  filter_upwards [h.eventually_abs_coverage_code_sub_le hfold hε hεL hs (testValue fold T) ρ hη hc
      (half_pos hδ),
    h.eventually_measure_rejects_le hfold hT (half_pos hδ)] with R h1 h2
  linarith

/-- **The interval of the code at its level.** Under the conditions of
`eventually_abs_coverage_code_sub_le`, let the multiplier be `studentMultiplier ℓ R`, and let the
largest value of the first test for `n` training rows be `studentMultiplier (1 - α / (J q)) n`, for
`J` folds and `q` columns of `z`, with `0 < ℓ < 1` and `0 < α < 1`. Then, for every `δ > 0` and from
some `R` on, the coverage of the interval differs from `ℓ` by at most `δ + α`. The code takes
`α = 10⁻³`. -/
theorem eventually_abs_coverage_code_sub_level_le [Nonempty K] [Fintype C] [Nonempty C]
    (hfold : ∀ c, {r | fold r ≠ c}.Infinite) {ε : ℝ} (hε : 0 < ε) (hεL : ε ^ 2 * L < l)
    {solve : FoldSolver K fold} (hs : SolvesFolds ε solve) (ρ : ℝ) {η : ℝ} (hη : η < 1) {α ℓ : ℝ}
    (hα : α ∈ Set.Ioo 0 1) (hℓ : ℓ ∈ Set.Ioo 0 1) {T : ℕ → ℝ}
    (hT : T = studentMultiplier (1 - α / (Fintype.card C * Fintype.card K))) {δ : ℝ} (hδ : 0 < δ) :
    ∀ᶠ R in atTop, |μ.real {ω | |crossFitEstimate (fun s : Fin R => fold s)
        (fun c => codeWeights (solve R c) (testValue fold T R c) ρ η) (firstRows X R ω) - θ| ≤
          studentMultiplier ℓ R *
            adjustedError solve (codeKeeps solve (testValue fold T) ρ η) R (firstRows X R ω)} -
        ℓ| ≤ δ + α := by
  have hc : (1 : ℝ) ≤ Fintype.card C * Fintype.card K := by
    exact_mod_cast Nat.mul_pos Fintype.card_pos Fintype.card_pos
  have h1 : 0 < α / (Fintype.card C * Fintype.card K) := div_pos hα.1 (by linarith)
  have h2 : α / (Fintype.card C * Fintype.card K) < 1 := by
    rw [div_lt_one (by linarith)]; linarith [hα.2]
  have key := h.eventually_abs_coverage_code_sub_le_level hfold hε hεL hs
    (hT ▸ tendsto_studentMultiplier (by linarith) (by linarith)) ρ hη
    (tendsto_studentMultiplier hℓ.1 hℓ.2) hδ
  rw [measureReal_abs_le_normalMultiplier hℓ.1 hℓ.2,
    measureReal_normalMultiplier_lt_abs h1 h2] at key
  rwa [mul_div_cancel₀ α (by linarith)] at key

end ControlRows

end Telescopic
