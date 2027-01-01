import Telescopic.Errors.Mean

/-!
# The unbiased covariance from many replicates

Replicate `r` gives an estimate `a_{r,j}` of the expectation of `h_j` and an estimate `b_{r,jk}` of
the expectation of `h_j h_k` under the target. The code estimates the covariance of `h_j` and `h_k`
by the mean of the `b_{r,jk}`, less the product of the means of `a_{r,j}` and `a_{r,k}`, plus their
sample covariance divided by the number `R` of replicates. This file proves that the last two terms
are minus the average of the products `a_{r,j} a_{s,k}` over pairs of different replicates, and that
the estimate is unbiased for `R ≥ 2`. Only products of independent values remain, so finite means
are enough. The estimate has a mean even where the `a_{r,j}` have an infinite variance.

The file leaves out the sum over the atoms from which the code computes the mean of the `b_{r,jk}`,
and the update of a stored covariance from centers.

Code: `unbiased_covariance` and `unbiased_variance` in `src/telescopic/estimators.py`.
-/

namespace Telescopic

open MeasureTheory ProbabilityTheory

variable {I K Ω : Type*} [Fintype I]

/-- The sample covariance of two columns: the sum over the replicates of the products of the
distances to the two means, divided by the number of replicates less 1. -/
noncomputable def sampleCovariance (x y : I → ℝ) : ℝ :=
  (∑ r, (x r - mean x) * (y r - mean y)) / (Fintype.card I - 1)

/-- The estimate of the code for the covariance of `h_j` and `h_k` under the target. `first r j` is
the value `a_{r,j}`, and `second` holds the means over the replicates of the values `b_{r,jk}`. The
code averages `second` with its transpose, which changes nothing when `second` is symmetric. -/
noncomputable def unbiasedCovariance (first : I → K → ℝ) (second : K → K → ℝ) (j k : K) : ℝ :=
  (second j k + second k j) / 2 -
      mean (fun r => first r j) * mean (fun r => first r k) +
    sampleCovariance (fun r => first r j) (fun r => first r k) / Fintype.card I

/-- The estimate of the code for the variance of `h_j` under the target. `second j` is the mean over
the replicates of the estimates of the expectation of `h_j²`. -/
noncomputable def unbiasedVariance (first : I → K → ℝ) (second : K → ℝ) (j : K) : ℝ :=
  second j - mean (fun r => first r j) ^ 2 +
    sampleVariance (fun r => first r j) / Fintype.card I

/-- The variance estimate of the code is the diagonal of its covariance estimate. -/
theorem unbiasedVariance_eq (first : I → K → ℝ) (second : K → K → ℝ) (j : K) :
    unbiasedVariance first (fun j => second j j) j = unbiasedCovariance first second j j := by
  simp only [unbiasedVariance, unbiasedCovariance, sampleVariance, spread, sampleCovariance, sq]
  ring

open Classical in
/-- **The correction removes the products within a replicate.** For `R ≥ 2` replicates, the product
of the two means less the sample covariance divided by `R` is the sum of the products `x_r y_s` over
the pairs of different replicates, divided by their number `R (R - 1)`. -/
theorem mul_sampleMean_sub_sampleCovariance (hI : 2 ≤ Fintype.card I) (x y : I → ℝ) :
    mean x * mean y - sampleCovariance x y / Fintype.card I =
      (∑ r, ∑ s ∈ Finset.univ.erase r, x r * y s) /
        (Fintype.card I * (Fintype.card I - 1)) := by
  have hR : (2 : ℝ) ≤ Fintype.card I := by exact_mod_cast hI
  have h1 : (Fintype.card I : ℝ) - 1 ≠ 0 := by linarith
  have h0 : (Fintype.card I : ℝ) ≠ 0 := by linarith
  have hx := card_mul_mean x
  have hy := card_mul_mean y
  have hoff : ∑ r, ∑ s ∈ Finset.univ.erase r, x r * y s =
      (∑ r, x r) * ∑ s, y s - ∑ r, x r * y r := by
    rw [Finset.sum_mul_sum, ← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun r _ => ?_
    rw [← Finset.add_sum_erase _ _ (Finset.mem_univ r), add_sub_cancel_left]
  have hcov : ∑ r, (x r - mean x) * (y r - mean y) =
      ∑ r, x r * y r - Fintype.card I * (mean x * mean y) := by
    have h : ∀ r, (x r - mean x) * (y r - mean y) = x r * y r -
      mean y * x r - mean x * y r + mean x * mean y := fun r => by ring
    rw [Finset.sum_congr rfl fun r _ => h r]
    simp only [Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum, ← hx, ← hy,
      Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
    ring
  rw [hoff, sampleCovariance, hcov, ← hx, ← hy]
  field_simp
  ring

variable [MeasurableSpace Ω] {μ : Measure Ω}

/-- **The product of two expectations.** Let there be `R ≥ 2` replicates whose values `a r` and
`a' r` are integrable with the means `α` and `α'`, and let `a r` and `a' s` be independent for
different replicates `r` and `s`. Then the product of the two means over the replicates, less the
sample covariance divided by `R`, is integrable with the mean `α α'`. Nothing is asked of the
product of `a r` and `a' r` from one replicate. -/
theorem integral_mul_sampleMean_sub (hI : 2 ≤ Fintype.card I) {a a' : I → Ω → ℝ} {α α' : ℝ}
    (ha : ∀ r, Integrable (a r) μ) (ha' : ∀ r, Integrable (a' r) μ)
    (hind : ∀ r s, r ≠ s → IndepFun (a r) (a' s) μ) (hα : ∀ r, ∫ ω, a r ω ∂μ = α)
    (hα' : ∀ r, ∫ ω, a' r ω ∂μ = α') :
    Integrable (fun ω => mean (fun r => a r ω) * mean (fun r => a' r ω) -
        sampleCovariance (fun r => a r ω) (fun r => a' r ω) / Fintype.card I) μ ∧
      ∫ ω, (mean (fun r => a r ω) * mean (fun r => a' r ω) -
        sampleCovariance (fun r => a r ω) (fun r => a' r ω) / Fintype.card I) ∂μ = α * α' := by
  classical
  have hR : (2 : ℝ) ≤ Fintype.card I := by exact_mod_cast hI
  simp only [mul_sampleMean_sub_sampleCovariance hI]
  have hint : ∀ r, ∀ s ∈ Finset.univ.erase r, Integrable (fun ω => a r ω * a' s ω) μ :=
    fun r s hs => (hind r s (Finset.ne_of_mem_erase hs).symm).integrable_mul (ha r) (ha' s)
  have hsum := fun r => integrable_finsetSum _ (hint r)
  refine ⟨(integrable_finsetSum _ fun r _ => hsum r).div_const _, ?_⟩
  rw [integral_div, integral_finsetSum _ fun r _ => hsum r]
  have hE : ∀ r, ∫ ω, ∑ s ∈ Finset.univ.erase r, a r ω * a' s ω ∂μ =
      (Fintype.card I - 1) * (α * α') := fun r => by
    rw [integral_finsetSum _ (hint r), Finset.sum_congr rfl fun s hs =>
      ((hind r s (Finset.ne_of_mem_erase hs).symm).integral_fun_mul_eq_mul_integral
        (ha r).1 (ha' s).1).trans (by rw [hα, hα'])]
    rw [Finset.sum_const, Finset.card_erase_of_mem (Finset.mem_univ r), Finset.card_univ,
      nsmul_eq_mul, Nat.cast_sub (by omega), Nat.cast_one]
  simp only [hE, Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
  have h1 : (Fintype.card I : ℝ) - 1 ≠ 0 := by linarith
  have h0 : (Fintype.card I : ℝ) ≠ 0 := by linarith
  field_simp

/-- **The covariance estimate is unbiased.** Let there be `R ≥ 2` replicates. Let `a r ω j` be the
estimate of replicate `r` for the expectation of `h_j`, integrable with the mean `α j`, and let
`b r ω j k` be its estimate for the expectation of `h_j h_k`, integrable with the mean `β j k`,
where `β j k = β k j`. Let the vectors `a r` of different replicates be independent. Then the
estimate of the code for the pair `j, k` is integrable with the mean `β j k - α j α k`. This is the
covariance of `h_j` and `h_k` under the target when each replicate is unbiased. The values `a r` and
`b r` of one replicate may depend on each other, and no second moment is needed. -/
theorem integral_unbiasedCovariance (hI : 2 ≤ Fintype.card I) {a : I → Ω → K → ℝ}
    {b : I → Ω → K → K → ℝ} {α : K → ℝ} {β : K → K → ℝ} (hind : Pairwise ((a · ⟂ᵢ[μ] a ·)))
    (ha : ∀ r j, Integrable (fun ω => a r ω j) μ) (hb : ∀ r j k, Integrable (fun ω => b r ω j k) μ)
    (hα : ∀ r j, ∫ ω, a r ω j ∂μ = α j) (hβ : ∀ r j k, ∫ ω, b r ω j k ∂μ = β j k)
    (hsymm : ∀ j k, β j k = β k j) (j k : K) :
    Integrable (fun ω => unbiasedCovariance (fun r => a r ω)
        (fun j k => mean fun r => b r ω j k) j k) μ ∧
      ∫ ω, unbiasedCovariance (fun r => a r ω) (fun j k => mean fun r => b r ω j k) j k ∂μ =
        β j k - α j * α k := by
  have : Nonempty I := Fintype.card_pos_iff.1 (by omega)
  have hB := fun j k => integral_sampleMean (fun r => hb r j k) fun r => hβ r j k
  have hA := integral_mul_sampleMean_sub hI (fun r => ha r j) (fun r => ha r k)
    (fun r s hrs => (hind hrs).comp (measurable_pi_apply j) (measurable_pi_apply k))
    (fun r => hα r j) fun r => hα r k
  have hBB : Integrable (fun ω =>
      (mean (fun r => b r ω j k) + mean fun r => b r ω k j) / 2) μ :=
    ((hB j k).1.add (hB k j).1).div_const 2
  have hE : ∫ ω, (mean (fun r => b r ω j k) + mean fun r => b r ω k j) / 2 ∂μ =
      β j k := by
    rw [integral_div, integral_add (hB j k).1 (hB k j).1, (hB j k).2, (hB k j).2, hsymm k j]
    ring
  have h : ∀ ω, unbiasedCovariance (fun r => a r ω) (fun j k => mean fun r => b r ω j k) j k =
      (mean (fun r => b r ω j k) + mean fun r => b r ω k j) / 2 -
        (mean (fun r => a r ω j) * mean (fun r => a r ω k) -
          sampleCovariance (fun r => a r ω j) (fun r => a r ω k) / Fintype.card I) := fun ω => by
    rw [unbiasedCovariance]; ring
  simp only [h]
  exact ⟨hBB.sub hA.1, by rw [integral_sub hBB hA.1, hE, hA.2]⟩

/-- **The covariance under the target.** Let `π` be a probability measure and let `h_j` have finite
second moments under `π`. Let there be `R ≥ 2` replicates, whose estimates `a r` of `h` and `b r` of
the products `h_j h_k` are integrable and unbiased. The mean of `a r` is `∫ h ∂π`, and that of `b r`
is `∫ h_j h_k ∂π`. Let the vectors `a r` of different replicates be independent. Then the estimate
of the code for the pair `j, k` is integrable, and its mean is the covariance of `h_j` and `h_k`
under `π`. `IsReplicate.memLp_and_integral` with `q = 1`, applied to `h` and to the products, gives
the conditions on one replicate. They also hold when a replicate is one draw `x` from `π` with
`a r = h x` and `b r = h_j(x) h_k(x)`, which the example below proves. -/
theorem integral_unbiasedCovariance_eq_covariance [Fintype K] {E : Type*} [MeasurableSpace E]
    {π : Measure E} [IsProbabilityMeasure π] {h : E → K → ℝ} (hh : ∀ j, MemLp (fun x => h x j) 2 π)
    (hI : 2 ≤ Fintype.card I) {a : I → Ω → K → ℝ} {b : I → Ω → K → K → ℝ}
    (hind : Pairwise ((a · ⟂ᵢ[μ] a ·)))
    (ha : ∀ r, Integrable (a r) μ ∧ ∫ ω, a r ω ∂μ = ∫ x, h x ∂π)
    (hb : ∀ r, Integrable (b r) μ ∧ ∫ ω, b r ω ∂μ = ∫ x, (fun j k => h x j * h x k) ∂π) (j k : K) :
    Integrable (fun ω => unbiasedCovariance (fun r => a r ω)
        (fun j k => mean fun r => b r ω j k) j k) μ ∧
      ∫ ω, unbiasedCovariance (fun r => a r ω) (fun j k => mean fun r => b r ω j k) j k ∂μ =
        cov[fun x => h x j, fun x => h x k; π] := by
  have hi : ∀ j, Integrable (fun x => h x j) π := fun j => (hh j).integrable one_le_two
  have hi2 : ∀ j k, Integrable (fun x => h x j * h x k) π := fun j k =>
    (hh j).integrable_mul (hh k)
  have ha' : ∀ r j, Integrable (fun ω => a r ω j) μ := fun r j => Integrable.eval (ha r).1 j
  have hb' : ∀ r j, Integrable (fun ω => b r ω j) μ := fun r j => Integrable.eval (hb r).1 j
  have hb'' : ∀ r j k, Integrable (fun ω => b r ω j k) μ := fun r j k =>
    Integrable.eval (hb' r j) k
  rw [covariance_eq_sub (hh j) (hh k)]
  refine integral_unbiasedCovariance hI hind ha' hb'' (fun r j => ?_) (fun r j k => ?_)
    (α := fun j => ∫ x, h x j ∂π) (β := fun j k => ∫ x, h x j * h x k ∂π)
    (fun j k => by simp only [mul_comm]) j k
  · rw [← eval_integral (ha' r), (ha r).2, eval_integral hi]
  · rw [← eval_integral (hb'' r j), ← eval_integral (hb' r), (hb r).2,
      eval_integral fun j => Integrable.of_eval (hi2 j), eval_integral (hi2 j)]

theorem integrable_and_integral_eval {E F : Type*} [MeasurableSpace E] {π : Measure E}
    [IsProbabilityMeasure π] [NormedAddCommGroup F] [NormedSpace ℝ F] {f : E → F}
    (hf : Integrable f π) (r : I) :
    Integrable (fun x : I → E => f (x r)) (Measure.pi fun _ => π) ∧
      ∫ x : I → E, f (x r) ∂(Measure.pi fun _ => π) = ∫ x, f x ∂π :=
  ⟨(measurePreserving_eval (fun _ => π) r).integrable_comp_of_integrable hf,
    integral_comp_eval hf.1⟩

-- Two or more independent draws from `π` meet the conditions.
example {I K : Type*} [Fintype I] [Fintype K] {E : Type*} [MeasurableSpace E] {π : Measure E}
    [IsProbabilityMeasure π] {h : E → K → ℝ} (hm : Measurable h)
    (hh : ∀ j, MemLp (fun x => h x j) 2 π) (hI : 2 ≤ Fintype.card I) (j k : K) :
    ∫ x, unbiasedCovariance (fun r : I => h (x r))
        (fun j k => mean fun r => h (x r) j * h (x r) k) j k ∂Measure.pi (fun _ : I => π) =
      cov[fun x => h x j, fun x => h x k; π] := by
  have hi : Integrable h π := Integrable.of_eval fun j => (hh j).integrable one_le_two
  have hi2 : Integrable (fun x j k => h x j * h x k) π := Integrable.of_eval fun j =>
    Integrable.of_eval fun k => (hh j).integrable_mul (hh k)
  have hind : iIndepFun (fun (r : I) (x : I → E) => h (x r)) (Measure.pi fun _ : I => π) :=
    iIndepFun_pi (X := fun _ => h) fun _ => hm.aemeasurable
  exact (integral_unbiasedCovariance_eq_covariance hh hI (fun r s hrs => hind.indepFun hrs)
    (integrable_and_integral_eval hi) (integrable_and_integral_eval hi2) j k).2

end Telescopic
