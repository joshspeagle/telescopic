import Telescopic.Errors.Folds
import Telescopic.Errors.Interval
import Telescopic.Errors.Jackknife

/-!
# How often the test for a mean far from 0 rejects a fold

The code does not adjust a fold when the mean of some column of `z` over its training rows is too
many standard errors away from 0. In a valid run the mean of `z` is 0, and the test rejects only by
chance. This file bounds the probability that it rejects some fold, in the limit of many replicates.
The rows satisfy `ControlRows`. The Stein terms need not be normal.

Code: `_cross_fit` and `_FALSE_ALARM` in `src/telescopic/control_variates.py`.
-/

namespace Telescopic

open MeasureTheory ProbabilityTheory Filter Finset
open scoped Topology Function

variable {K Ω C : Type*} [Fintype K] [MeasurableSpace Ω] [DecidableEq C]
  {μ : Measure Ω} [IsProbabilityMeasure μ] {X : ℕ → Ω → ℝ × (K → ℝ)} {θ : ℝ} {b : K → ℝ}
  {σ l L : ℝ} {fold : ℕ → C}

theorem farFromZero_iff {N : Type*} [Fintype N] (t : ℝ) (a : N → ℝ) :
    FarFromZero t a ↔ ¬ |mean a| ≤ t * standardError a := by
  rw [standardError, Real.sqrt_div' _ (Nat.cast_nonneg _), not_le]
  rfl

theorem standardError_eq_of_sums {I J : Type*} [Fintype I] [Fintype J] {x : I → ℝ} {y : J → ℝ}
    (h0 : Fintype.card I = Fintype.card J) (h1 : ∑ i, x i = ∑ j, y j)
    (h2 : ∑ i, x i ^ 2 = ∑ j, y j ^ 2) : mean x = mean y ∧ standardError x = standardError y := by
  have h3 : mean x = mean y := by rw [mean, mean, h0, h1]
  refine ⟨h3, ?_⟩
  simp only [standardError, sampleVariance, spread_eq _ 0, sub_zero, h0, h2, h3]

/-- The largest values of the first test, as the code takes them: a function `T` of the number of
training rows of the fold. In the code `T n` is a quantile of Student's t distribution with `n - 1`
degrees of freedom. -/
def testValue (fold : ℕ → C) (T : ℕ → ℝ) (R : ℕ) (c : C) : ℝ :=
  T (Fintype.card {s : Fin R // fold s ≠ c})

namespace ControlRows

variable (h : ControlRows μ X θ b σ l L)

include h

theorem tendsto_measure_farFromZero {c : C} (hc : {r | fold r ≠ c}.Infinite) {T : ℕ → ℝ} {τ : ℝ}
    (hT : Tendsto T atTop (𝓝 τ)) (k : K) : Tendsto (fun R => μ.real {ω |
      FarFromZero (testValue fold T R c) fun s : {s : Fin R // fold s ≠ c} => (X s ω).2 k}) atTop
        (𝓝 ((gaussianReal 0 1).real {z | τ < |z|})) := by
  classical
  have hk : Measurable fun x : ℝ × (K → ℝ) => x.2 k := by fun_prop
  obtain ⟨hind, hid⟩ := enumerated_training h.indep h.ident hc hk
  obtain ⟨e, he⟩ : ∃ e, e = Nat.nth fun r => fold r ≠ c := ⟨_, rfl⟩
  obtain ⟨v, hv⟩ : ∃ v : ℕ → Ω → ℝ, v = fun i ω => (X (e i) ω).2 k := ⟨_, rfl⟩
  rw [← he, ← hv] at hind
  replace hid : ∀ i, IdentDistrib (v i) (fun ω => (X 0 ω).2 k) μ μ := by rwa [hv, he]
  have hrep : ∀ R, Measurable fun ω => firstReplicates v R ω :=
    measurable_firstReplicates fun i => hv ▸ hk.comp (h.measurable _)
  have hvar : Var[v 0; μ] ≠ 0 := by
    have h1 := h.low (Pi.single (some k) 1)
    have h2 : ∀ ω, rowDot (X 0 ω).2 (Pi.single (some k) 1) = (X 0 ω).2 k := fun ω => by
      simp [rowDot, Pi.single_apply]
    have h3 : ∑ j : Option K, (Pi.single (some k) 1 : Option K → ℝ) j ^ 2 = 1 := by
      simp [Pi.single_apply]
    simp only [h2, h3, mul_one] at h1
    rw [(hid 0).variance_eq, variance_of_integral_eq_zero (h.memLp.snd.eval k).aemeasurable
      (h.mean_snd k)]
    exact (h.low_pos.trans_le h1).ne'
  have hcov := tendsto_coverage_sampleMean hind (fun i => (hid i).trans (hid 0).symm) hvar
    ((hid 0).integral_eq.trans (h.mean_snd k)) hT
  have h1 := (hcov.comp (tendsto_count _ hc)).const_sub 1
  have h2 : (gaussianReal 0 1).real {z | τ < |z|} = 1 - (gaussianReal 0 1).real {z | |z| ≤ τ} := by
    rw [← probReal_compl_eq_one_sub (measurableSet_le (by fun_prop) measurable_const)]
    congr 1
    ext z
    simp
  rw [h2]
  refine h1.congr fun R => ?_
  simp only [Function.comp_apply, sub_zero]
  obtain ⟨n, hn⟩ : ∃ n, n = Nat.count (fun r => fold r ≠ c) R := ⟨_, rfl⟩
  have hset : MeasurableSet {ω | |mean (firstReplicates v n ω)| ≤
      T n * standardError (firstReplicates v n ω)} := measurableSet_le
    (continuous_abs.measurable.comp (measurable_mean.comp (hrep n)))
    ((measurable_standardError.comp (hrep n)).const_mul _)
  rw [← hn, ← probReal_compl_eq_one_sub hset]
  congr 1
  ext ω
  have h3 : ∀ f : ℕ → ℝ, ∑ s : {s : Fin R // fold s ≠ c}, f s = ∑ i : Fin n, f (e i) := fun f => by
    rw [sum_training, ← hn, ← he, Fin.sum_univ_eq_sum_range fun i => f (e i)]
  have h4 := standardError_eq_of_sums
    (x := fun s : {s : Fin R // fold s ≠ c} => (X s ω).2 k) (y := firstReplicates v n ω)
    (by rw [card_training, Fintype.card_fin, hn]) (by rw [hv]; exact h3 fun r => (X r ω).2 k)
    (by rw [hv]; exact h3 fun r => (X r ω).2 k ^ 2)
  have h5 : testValue fold T R c = T n := by rw [testValue, card_training, hn]
  change ¬ |mean (firstReplicates v n ω)| ≤ T n * standardError (firstReplicates v n ω) ↔
    FarFromZero (testValue fold T R c) fun s : {s : Fin R // fold s ≠ c} => (X s ω).2 k
  rw [farFromZero_iff, h4.1, h4.2, h5]

/-- **The first test seldom rejects.** Let the rows satisfy `ControlRows`, and let infinitely many
replicates lie outside each fold. Let the largest values `T n` of the test for `n` training rows
converge to `τ` as `n` grows. For every `δ > 0` and from some `R` on, the probability that the test
for a mean of `z` far from 0 rejects some fold is at most `J q P(|Z| > τ) + δ`, for `J` folds, `q`
columns of `z` and `Z` standard normal. The code takes the quantiles for which `P(|Z| > τ)` is
`10⁻³ / (J q)`, so that the first part is `10⁻³`. -/
theorem eventually_measure_rejects_le [Fintype C] (hfold : ∀ c, {r | fold r ≠ c}.Infinite)
    {T : ℕ → ℝ} {τ : ℝ} (hT : Tendsto T atTop (𝓝 τ)) {δ : ℝ} (hδ : 0 < δ) : ∀ᶠ R in atTop,
      μ.real {ω | ∃ c, Rejects (testValue fold T R c) fun s : {s : Fin R // fold s ≠ c} => X s ω} ≤
        Fintype.card C * Fintype.card K * (gaussianReal 0 1).real {z | τ < |z|} + δ := by
  have hsum := tendsto_finsetSum univ fun c (_ : c ∈ univ) => tendsto_finsetSum univ fun k _ =>
    h.tendsto_measure_farFromZero (hfold c) hT k
  simp only [sum_const, card_univ, nsmul_eq_mul, ← mul_assoc] at hsum
  filter_upwards [hsum.eventually_lt_const (lt_add_of_pos_right _ hδ)] with R hR
  refine le_trans ?_ hR.le
  simp only [Rejects, Set.ofPred_exists]
  exact (measureReal_iUnion_fintype_le _).trans
    (sum_le_sum fun c _ => measureReal_iUnion_fintype_le _)

end ControlRows

end Telescopic
