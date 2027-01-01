import Mathlib.MeasureTheory.SpecificCodomains.Pi
import Mathlib.Probability.Independence.Integration
import Mathlib.Probability.Kernel.Composition.IntegralCompProd

/-!
# Cross-fitted weights

Replicate `r` gives a row `(a_r, z_r)`: the estimate of the quantity of interest and the vector of
its Stein terms. The replicates fall into folds that are fixed before the run. The weights that
adjust the replicates of a fold are computed from the rows of the other folds.

This file proves that the adjusted estimate has the mean of `a_r` when `z_r` has mean 0, for every
rule that computes the weights, if they are integrable. The rule is a function of the rows of the
other folds alone, by its type. This covers rules that set the weights to 0. The file then treats a
choice between the plain and the adjusted estimate that is made before the run.

The adjusted rows are not independent of each other, and the file proves nothing about the standard
error. `h` is one column of the quantity of interest. The code treats each column alone.

Code: `_cross_fit` in `src/telescopic/control_variates.py`.
-/

namespace Telescopic

open MeasureTheory ProbabilityTheory

variable {I J K Ω : Type*} [Fintype K]

/-- The adjusted value of the replicate `r`: `a_r - ∑ k, z_{r,k} b_k`, with the weights that the
rule `b` gives the fold of `r`. The rule for the fold `c` is a function of the rows of the
replicates that are not in `c`. -/
def adjusted (fold : I → J) (b : (c : J) → ({s // fold s ≠ c} → ℝ × (K → ℝ)) → K → ℝ)
    (x : I → ℝ × (K → ℝ)) (r : I) : ℝ :=
  (x r).1 - ∑ k, (x r).2 k * b (fold r) (fun s => x s) k

/-- The adjusted estimate: the average of the adjusted values over all replicates. -/
noncomputable def crossFitEstimate [Fintype I] (fold : I → J)
    (b : (c : J) → ({s // fold s ≠ c} → ℝ × (K → ℝ)) → K → ℝ) (x : I → ℝ × (K → ℝ)) : ℝ :=
  (∑ r, adjusted fold b x r) / Fintype.card I

/-- The plain estimate: the average of the `a_r` over all replicates. -/
noncomputable def plainEstimate [Fintype I] (x : I → ℝ × (K → ℝ)) : ℝ :=
  (∑ r, (x r).1) / Fintype.card I

variable {fold : I → J} {b : (c : J) → ({s // fold s ≠ c} → ℝ × (K → ℝ)) → K → ℝ}
  [MeasurableSpace Ω] {μ : Measure Ω} {X : I → Ω → ℝ × (K → ℝ)}

/-- Let the rows of the replicates be independent and integrable, and let the weights of every fold
be measurable and integrable. Then the adjusted value of the replicate `r` is integrable, and its
mean is `E[a_r] - ∑ k, E[z_{r,k}] E[b_k]`, with the weights `b` of its fold. The rows need not have
the same law. -/
theorem integrable_and_integral_adjusted [Finite I] (hX : iIndepFun X μ)
    (hXi : ∀ r, Integrable (X r) μ) (hb : ∀ c, Measurable (b c))
    (hbi : ∀ c, Integrable (fun ω => b c fun s => X s ω) μ) (r : I) :
    Integrable (fun ω => adjusted fold b (fun s => X s ω) r) μ ∧
      ∫ ω, adjusted fold b (fun s => X s ω) r ∂μ =
        ∫ ω, (X r ω).1 ∂μ -
          ∑ k, (∫ ω, (X r ω).2 k ∂μ) * ∫ ω, b (fold r) (fun s => X s ω) k ∂μ := by
  classical
  have := Fintype.ofFinite I
  have hind : IndepFun (X r) (fun ω (s : {s // fold s ≠ fold r}) => X s ω) μ := by
    have h := hX.indepFun_finset₀ {r} (Finset.univ.filter fun s => fold s ≠ fold r)
      (by simp) fun s => (hXi s).aemeasurable
    let φ : (({r} : Finset I) → ℝ × (K → ℝ)) → ℝ × (K → ℝ) := fun x => x ⟨r, by simp⟩
    let ψ : ((Finset.univ.filter fun s => fold s ≠ fold r : Finset I) → ℝ × (K → ℝ)) →
        {s // fold s ≠ fold r} → ℝ × (K → ℝ) := fun x s => x ⟨s, by simpa using s.property⟩
    exact h.comp (φ := φ) (ψ := ψ) (by fun_prop) (by fun_prop)
  have hk : ∀ k, IndepFun (fun ω => (X r ω).2 k) (fun ω => b (fold r) (fun s => X s ω) k) μ :=
    fun k => hind.comp (φ := fun x : ℝ × (K → ℝ) => x.2 k) (ψ := fun x => b (fold r) x k)
      (by fun_prop) ((measurable_pi_apply k).comp (hb _))
  have hz : ∀ k, Integrable (fun ω => (X r ω).2 k) μ := fun k => Integrable.eval (hXi r).snd k
  have hbk : ∀ k, Integrable (fun ω => b (fold r) (fun s => X s ω) k) μ := fun k =>
    Integrable.eval (hbi (fold r)) k
  have hmul : ∀ k, Integrable (fun ω => (X r ω).2 k * b (fold r) (fun s => X s ω) k) μ :=
    fun k => (hk k).integrable_mul (hz k) (hbk k)
  have hsum := integrable_finsetSum Finset.univ fun k _ => hmul k
  refine ⟨(hXi r).fst.sub hsum, ?_⟩
  simp only [adjusted]
  rw [integral_sub (hXi r).fst hsum, integral_finsetSum _ fun k _ => hmul k]
  simp_rw [(hk _).integral_fun_mul_eq_mul_integral (hz _).1 (hbk _).1]

/-- **The mean of the adjusted estimate for any mean of `z`.** Let the rows be independent and
integrable, with the same means `α` of `a_r` and `ζ` of `z_r` for all replicates, as they have when
the rows are identically distributed. Let the weights of every fold be measurable and integrable.
Then the mean of the adjusted estimate is `α - ∑ k, ζ_k b̄_k`, where `b̄` is the average over the
replicates of the mean weights of their folds. -/
theorem integral_crossFitEstimate_eq [Fintype I] [Nonempty I] (hX : iIndepFun X μ)
    (hXi : ∀ r, Integrable (X r) μ) (hb : ∀ c, Measurable (b c))
    (hbi : ∀ c, Integrable (fun ω => b c fun s => X s ω) μ) {α : ℝ} {ζ : K → ℝ}
    (hα : ∀ r, ∫ ω, (X r ω).1 ∂μ = α) (hζ : ∀ r k, ∫ ω, (X r ω).2 k ∂μ = ζ k) :
    ∫ ω, crossFitEstimate fold b (fun s => X s ω) ∂μ =
      α - ∑ k, ζ k * ((∑ r, ∫ ω, b (fold r) (fun s => X s ω) k ∂μ) / Fintype.card I) := by
  have h := integrable_and_integral_adjusted hX hXi hb hbi
  simp only [crossFitEstimate]
  rw [integral_div, integral_finsetSum _ fun r _ => (h r).1]
  simp_rw [(h _).2, hα, hζ]
  have hcomm : ∑ r, ∑ k, ζ k * ∫ ω, b (fold r) (fun s => X s ω) k ∂μ =
      ∑ k, ζ k * ∑ r, ∫ ω, b (fold r) (fun s => X s ω) k ∂μ := by
    rw [Finset.sum_comm]
    simp_rw [Finset.mul_sum]
  rw [Finset.sum_sub_distrib, hcomm, sub_div]
  congr 1
  · simp
  · simp only [Finset.sum_div, mul_div_assoc]

/-- **The adjusted estimate is unbiased.** Let the rows of the replicates be independent and
integrable, with `E[a_r] = α` and `E[z_r] = 0` for every `r`. Then for every partition into folds
and every rule for the weights that is measurable in the rows of the other folds and gives
integrable weights, the adjusted estimate is integrable and has the mean `α`. -/
theorem integral_crossFitEstimate [Fintype I] [Nonempty I] (hX : iIndepFun X μ)
    (hXi : ∀ r, Integrable (X r) μ) (hb : ∀ c, Measurable (b c))
    (hbi : ∀ c, Integrable (fun ω => b c fun s => X s ω) μ) {α : ℝ}
    (hα : ∀ r, ∫ ω, (X r ω).1 ∂μ = α) (hz : ∀ r, ∫ ω, (X r ω).2 ∂μ = 0) :
    Integrable (fun ω => crossFitEstimate fold b (fun s => X s ω)) μ ∧
      ∫ ω, crossFitEstimate fold b (fun s => X s ω) ∂μ = α := by
  refine ⟨(integrable_finsetSum _ fun r _ =>
    (integrable_and_integral_adjusted hX hXi hb hbi r).1).div_const _, ?_⟩
  rw [integral_crossFitEstimate_eq hX hXi hb hbi hα (ζ := 0) fun r k => ?_]
  · simp
  · rw [← eval_integral fun k => Integrable.eval (hXi r).snd k, hz]

/-- Weights with `|b_k| ≤ C ∑ s, |a_s|`, where the sum is over the training rows, are integrable
when the rows are. `LeastSquares.lean` derives such a bound for least squares. -/
theorem integrable_weights [Fintype I] [DecidableEq J] (hXi : ∀ r, Integrable (X r) μ)
    (hb : ∀ c, Measurable (b c))
    {C : ℝ} (hC : ∀ c x k, |b c x k| ≤ C * ∑ s, |(x s).1|) (c : J) :
    Integrable (fun ω => b c fun s => X s ω) μ := by
  have hm : AEMeasurable (fun ω => b c fun s => X s ω) μ :=
    (hb c).comp_aemeasurable
      (AEMeasurable.of_eval fun s => (hXi s).aemeasurable)
  refine Integrable.of_eval fun k => ?_
  refine ((integrable_finsetSum Finset.univ fun (s : {s // fold s ≠ c}) _ =>
    (hXi s).fst.abs).const_mul C).mono' (hm.eval k).aestronglyMeasurable
    (ae_of_all _ fun ω => hC c _ k)

omit [Fintype K] in
/-- **Rules that set the weights to 0.** Let `A c` be a measurable set of training rows for each
fold `c`, such as those that pass a test. The rule that keeps the weights `b` when the training
rows are in `A c` and otherwise sets them to 0 is again measurable, and it satisfies the same
bound. So the results above cover it. -/
theorem measurable_and_abs_guarded_le [Fintype I] [DecidableEq J] (hb : ∀ c, Measurable (b c))
    {C : ℝ} (hC : ∀ c x k, |b c x k| ≤ C * ∑ s, |(x s).1|)
    {A : (c : J) → Set ({s // fold s ≠ c} → ℝ × (K → ℝ))} (hA : ∀ c, MeasurableSet (A c))
    [∀ c, DecidablePred (· ∈ A c)] :
    (∀ c, Measurable fun x => if x ∈ A c then b c x else 0) ∧
      ∀ c x k, |(if x ∈ A c then b c x else 0) k| ≤ C * ∑ s, |(x s).1| := by
  refine ⟨fun c => (hb c).ite (hA c) measurable_const, fun c x k => ?_⟩
  split_ifs
  · exact hC c x k
  · simpa using (abs_nonneg _).trans (hC c x k)

/-- Let `T₁` and `T₂` be two estimates with the same mean `α`, and let `d` be random numbers that
are independent of each of them. The estimate that is `T₁` when `d` falls in a set `A` and `T₂`
otherwise has the mean `α`. -/
theorem integral_ite_of_indepFun {D : Type*} [MeasurableSpace D] {d : Ω → D} (hd : Measurable d)
    {A : Set D} (hA : MeasurableSet A) [DecidablePred (· ∈ A)] {T₁ T₂ : Ω → ℝ} {α : ℝ}
    (h₁ : Integrable T₁ μ) (h₂ : Integrable T₂ μ) (hd₁ : IndepFun d T₁ μ) (hd₂ : IndepFun d T₂ μ)
    [IsProbabilityMeasure μ] (hT₁ : ∫ ω, T₁ ω ∂μ = α) (hT₂ : ∫ ω, T₂ ω ∂μ = α) :
    ∫ ω, (if d ω ∈ A then T₁ ω else T₂ ω) ∂μ = α := by
  have hA' : MeasurableSet (d ⁻¹' A) := hd hA
  have key : ∀ {T : Ω → ℝ} {A : Set D}, MeasurableSet A → Integrable T μ → IndepFun d T μ →
      ∫ ω, T ω ∂μ = α → ∫ ω in d ⁻¹' A, T ω ∂μ = μ.real (d ⁻¹' A) * α := by
    intro T A hA hT hdT hα
    have h := (hdT.comp (φ := A.indicator 1) (ψ := id) (measurable_one.indicator hA)
      measurable_id).integral_fun_mul_eq_mul_integral
        ((measurable_one.indicator hA).comp hd).aestronglyMeasurable hT.1
    rw [← hα, ← integral_indicator (hd hA)]
    refine (integral_congr_ae (ae_of_all _ fun ω => ?_)).trans (h.trans ?_)
    · by_cases hω : d ω ∈ A <;> simp [hω]
    · congr 1
      rw [← integral_indicator_one (hd hA)]
      rfl
  classical
  have h := integral_piecewise hA' h₁.integrableOn h₂.integrableOn
  rw [key hA h₁ hd₁ hT₁, ← Set.preimage_compl, key hA.compl h₂ hd₂ hT₂, ← add_mul,
    Set.preimage_compl, probReal_add_probReal_compl hA', one_mul] at h
  rw [← h]
  exact integral_congr_ae (ae_of_all _ fun ω => by by_cases hω : d ω ∈ A <;> simp [hω])

omit [Fintype K] in
theorem measurable_plainEstimate [Fintype I] :
    Measurable (plainEstimate : (I → ℝ × (K → ℝ)) → ℝ) := by
  unfold plainEstimate
  fun_prop

theorem measurable_crossFitEstimate [Fintype I] (hb : ∀ c, Measurable (b c)) :
    Measurable (crossFitEstimate fold b) := by
  have h : ∀ r k, Measurable fun x : I → ℝ × (K → ℝ) => b (fold r) (fun s => x s) k :=
    fun r k => (measurable_pi_apply k).comp ((hb _).comp (by fun_prop))
  unfold crossFitEstimate adjusted
  fun_prop

/-- **A choice made before the run.** Under the conditions of `integral_crossFitEstimate`, let `d`
be random numbers that are independent of the rows of all replicates. The estimate that is the
adjusted one when `d` falls in a set `A` and the plain one otherwise has the mean `α`. A choice
that depends on the replicates it is applied to can bias the estimate, as
`Example.integral_own_decision` shows. -/
theorem integral_ite_crossFitEstimate [Fintype I] [Nonempty I] (hX : iIndepFun X μ)
    (hXi : ∀ r, Integrable (X r) μ) (hb : ∀ c, Measurable (b c))
    (hbi : ∀ c, Integrable (fun ω => b c fun s => X s ω) μ) {α : ℝ}
    (hα : ∀ r, ∫ ω, (X r ω).1 ∂μ = α) (hz : ∀ r, ∫ ω, (X r ω).2 ∂μ = 0)
    {D : Type*} [MeasurableSpace D] {d : Ω → D} (hd : Measurable d)
    (hdX : IndepFun d (fun ω r => X r ω) μ) {A : Set D} (hA : MeasurableSet A)
    [DecidablePred (· ∈ A)] :
    ∫ ω, (if d ω ∈ A then crossFitEstimate fold b (fun s => X s ω)
      else plainEstimate fun s => X s ω) ∂μ = α := by
  have := hX.isProbabilityMeasure
  have h := integral_crossFitEstimate hX hXi hb hbi hα hz
  have hp : Integrable (fun ω => plainEstimate fun s => X s ω) μ :=
    (integrable_finsetSum _ fun r _ => (hXi r).fst).div_const _
  refine integral_ite_of_indepFun hd hA h.1 hp
    (hdX.comp measurable_id (measurable_crossFitEstimate hb))
    (hdX.comp measurable_id measurable_plainEstimate) h.2 ?_
  simp only [plainEstimate]
  rw [integral_div, integral_finsetSum _ fun r _ => (hXi r).fst]
  simp [hα]

/-- **A choice made in a pilot.** The pilot has the outcome `d`, drawn from `ν`, and the run has
the law `κ d`, which can depend on `d` through tuned settings. Let `T d` be the estimate used after
the outcome `d`. If `T` is integrable over pilot and run, and its mean over the run is `α` for
almost every outcome of the pilot, then its mean over pilot and run is `α`. So a pilot may choose
between the plain and the adjusted estimate when both are unbiased for the settings that it
chose. -/
theorem integral_of_pilot {D : Type*} [MeasurableSpace D] {ν : Measure D} [IsProbabilityMeasure ν]
    {κ : Kernel D Ω} [IsMarkovKernel κ] {T : D → Ω → ℝ} {α : ℝ}
    (hT : Integrable (fun p : D × Ω => T p.1 p.2) (ν ⊗ₘ κ)) (h : ∀ᵐ d ∂ν, ∫ ω, T d ω ∂κ d = α) :
    ∫ p, T p.1 p.2 ∂(ν ⊗ₘ κ) = α := by
  rw [Measure.integral_compProd hT, integral_congr_ae h]
  simp

end Telescopic
