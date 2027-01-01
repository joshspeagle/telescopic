import Mathlib.Probability.Martingale.OptionalStopping
import Mathlib.Probability.Moments.Variance

/-!
# Kolmogorov's maximal inequality

The probability that some sum of the first `j ≤ n` independent variables with mean 0 reaches a level
is at most the variance of the longest sum divided by the squared level. `Stopping.lean` uses this
for a number of replicates that depends on the error bar. The proof applies Doob's maximal
inequality, which Mathlib has, to the squares of the sums.

Code: none. This is a tool for the rule that `docs/theory.md` describes under "Fixed R".
-/

namespace Telescopic

open MeasureTheory ProbabilityTheory Finset
open scoped ENNReal NNReal Function

variable {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} {X : ℕ → Ω → ℝ}

/-- The events that the first `n` variables of the sequence determine. -/
def pastFiltration (X : ℕ → Ω → ℝ) (hX : ∀ r, Measurable (X r)) :
    Filtration ℕ (‹_› : MeasurableSpace Ω) where
  seq n := MeasurableSpace.comap (fun ω (r : range n) => X r ω) inferInstance
  mono' n m hnm := by
    refine MeasurableSpace.comap_le_iff_le_map.2 fun s hs => ?_
    have hr : Measurable fun (x : range m → ℝ) (r : range n) =>
        x ⟨r, mem_range.2 ((mem_range.1 r.property).trans_le hnm)⟩ := by fun_prop
    exact ⟨_, hr hs, rfl⟩
  le' n := (show Measurable fun ω (r : range n) => X r ω by fun_prop).comap_le

theorem submartingale_sum_sq (hX : ∀ r, Measurable (X r)) (h2 : ∀ r, MemLp (X r) 2 μ)
    (hind : iIndepFun X μ) (h0 : ∀ r, ∫ ω, X r ω ∂μ = 0) :
    Submartingale (fun n ω => (∑ r ∈ range n, X r ω) ^ 2) (pastFiltration X hX) μ := by
  have := hind.isProbabilityMeasure
  have hS : ∀ n, MemLp (fun ω => ∑ r ∈ range n, X r ω) 2 μ := fun n =>
    memLp_finsetSum _ fun r _ => h2 r
  have hsum : ∀ n, Measurable fun x : range n → ℝ => ∑ r, x r := fun n => by fun_prop
  have hS' : ∀ n ω, ∑ r ∈ range n, X r ω = ∑ r : range n, X r ω := fun n ω =>
    (sum_coe_sort (range n) fun r => X r ω).symm
  refine submartingale_of_setIntegral_le_succ (fun n => ?_) (fun n => (hS n).integrable_sq)
    fun n s hs => ?_
  · simp only [hS']
    exact (((hsum n).pow_const 2).comp (comap_measurable _)).stronglyMeasurable
  · have hs' : MeasurableSet s := (pastFiltration X hX).le n s hs
    obtain ⟨t, ht, rfl⟩ := hs
    set g : Ω → range n → ℝ := fun ω r => X r ω
    have hg : Measurable g := by fun_prop
    -- The sum so far on the event, and the next variable, are independent.
    have hi : IndepFun (fun ω => (g ⁻¹' t).indicator (fun ω => ∑ r ∈ range n, X r ω) ω)
        (X n) μ := by
      have h := hind.indepFun_finset (range n) {n} (by simp) hX
      have hn : Measurable fun x : ({n} : Finset ℕ) → ℝ => x ⟨n, by simp⟩ := measurable_pi_apply _
      have h' := h.comp ((hsum n).indicator ht) hn
      refine h'.congr (ae_of_all _ fun ω => ?_) .rfl
      change t.indicator (fun x => ∑ r, x r) (g ω) = (g ⁻¹' t).indicator _ ω
      simp only [hS']
      rfl
    have hcross : ∫ ω in g ⁻¹' t, (∑ r ∈ range n, X r ω) * X n ω ∂μ = 0 := by
      rw [← integral_indicator hs']
      have h := hi.integral_fun_mul_eq_mul_integral
        ((hS n).aestronglyMeasurable.indicator hs') (h2 n).aestronglyMeasurable
      rw [h0, mul_zero] at h
      rw [← h]
      congr 1
      ext ω
      by_cases hω : ω ∈ g ⁻¹' t <;> simp [hω]
    have hint := (hS n).integrable_sq.integrableOn (s := g ⁻¹' t)
    have hintc : IntegrableOn (fun ω => 2 * ((∑ r ∈ range n, X r ω) * X n ω)) (g ⁻¹' t) μ :=
      (((hS n).integrable_mul (h2 n)).const_mul 2).integrableOn
    have hintn := (h2 n).integrable_sq.integrableOn (s := g ⁻¹' t)
    have he : ∀ ω, (∑ r ∈ range (n + 1), X r ω) ^ 2 = (∑ r ∈ range n, X r ω) ^ 2 +
        2 * ((∑ r ∈ range n, X r ω) * X n ω) + X n ω ^ 2 := fun ω => by
      rw [sum_range_succ]; ring
    simp only [he]
    have h := integral_add (hint.add hintc) hintn
    simp only [Pi.add_apply] at h
    rw [h, integral_add hint hintc, integral_const_mul, hcross, mul_zero, add_zero]
    exact le_add_of_nonneg_right (integral_nonneg fun ω => sq_nonneg _)

/-- **Kolmogorov's maximal inequality.** Let the variables `X r` be independent, with the mean 0
and the variance `v`. Then for every `ε > 0`, the probability that the absolute value of some sum of
the first `j ≤ n` variables reaches `ε` is at most `n v / ε²`. -/
theorem measureReal_exists_abs_sum_le (hX : ∀ r, Measurable (X r)) (h2 : ∀ r, MemLp (X r) 2 μ)
    (hind : iIndepFun X μ) (h0 : ∀ r, ∫ ω, X r ω ∂μ = 0) {v : ℝ} (hv : ∀ r, Var[X r; μ] = v)
    (n : ℕ) {ε : ℝ} (hε : 0 < ε) :
    μ.real {ω | ∃ j ≤ n, ε ≤ |∑ r ∈ range j, X r ω|} ≤ n * v / ε ^ 2 := by
  have := hind.isProbabilityMeasure
  have hS : ∀ n, MemLp (fun ω => ∑ r ∈ range n, X r ω) 2 μ := fun n =>
    memLp_finsetSum _ fun r _ => h2 r
  have hmean : ∫ ω, ∑ r ∈ range n, X r ω ∂μ = 0 := by
    rw [integral_finsetSum _ fun r _ => (h2 r).integrable one_le_two]
    simp [h0]
  have hvar : ∫ ω, (∑ r ∈ range n, X r ω) ^ 2 ∂μ = n * v := by
    rw [← variance_of_integral_eq_zero (hS n).aestronglyMeasurable.aemeasurable hmean]
    have h := IndepFun.variance_sum (s := range n) (fun r _ => h2 r) fun r _ s _ hrs =>
      hind.indepFun hrs
    simpa [hv, sum_fn] using h
  have hmax := maximal_ineq (submartingale_sum_sq hX h2 hind h0) (fun n ω => sq_nonneg _)
    (ε := (ε ^ 2).toNNReal) n
  have hset : {ω | ((ε ^ 2).toNNReal : ℝ) ≤ (range (n + 1)).sup' nonempty_range_add_one
      fun k => (∑ r ∈ range k, X r ω) ^ 2} = {ω | ∃ j ≤ n, ε ≤ |∑ r ∈ range j, X r ω|} := by
    ext ω
    simp [Real.coe_toNNReal _ (sq_nonneg ε), le_sup'_iff, sq_le_sq, abs_of_pos hε]
  rw [hset] at hmax
  rw [le_div_iff₀ (by positivity), mul_comm, ← hvar]
  have hle := hmax.trans (ENNReal.ofReal_le_ofReal (setIntegral_le_integral (hS n).integrable_sq
    (ae_of_all _ fun ω => sq_nonneg _)))
  have h := ENNReal.toReal_mono ENNReal.ofReal_ne_top hle
  rwa [ENNReal.toReal_mul, ENNReal.coe_toReal, Real.coe_toNNReal _ (sq_nonneg ε),
    ENNReal.toReal_ofReal (integral_nonneg fun ω => sq_nonneg _)] at h

end Telescopic
