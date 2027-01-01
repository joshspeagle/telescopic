import Mathlib.Probability.StrongLaw
import Telescopic.Control.Rule

/-!
# The mean over replicates and its standard error

Replicate `r` gives a number `a_r`, which is one column of the estimates of the replicates. The code
reports the mean over `R` replicates and the standard error `S / √R`, where `S²` is the sample
variance with the divisor `R - 1`. This file defines `S²` and the standard error. The mean is the
function `mean` of `Control/Rule.lean`. The file proves that the mean has the mean of one replicate
and the variance `σ² / R`, that the square of the standard error has the mean `σ² / R`, and that the
mean and the sample variance converge with probability 1.

It leaves out floating-point arithmetic. With one replicate the code gives `nan` for the standard
error, where the definitions below give 0. The results on the standard error ask for two.

Code: `_estimate` in `src/telescopic/results.py`, with `scipy.stats.sem`.
-/

namespace Telescopic

open MeasureTheory ProbabilityTheory Filter
open scoped Topology ENNReal Function

section Definitions

variable {I : Type*} [Fintype I]

/-- The sample variance: the sum of the squared distances to the mean, `spread x`, divided by the
number of replicates less 1. -/
noncomputable def sampleVariance (x : I → ℝ) : ℝ := spread x / (Fintype.card I - 1)

/-- The standard error of the mean: the square root of the sample variance divided by the number of
replicates. -/
noncomputable def standardError (x : I → ℝ) : ℝ := √(sampleVariance x / Fintype.card I)

/-- The values of the first `R` replicates of a sequence. -/
def firstReplicates {Ω : Type*} (a : ℕ → Ω → ℝ) (R : ℕ) (ω : Ω) : Fin R → ℝ := fun r => a r ω

@[fun_prop]
theorem measurable_mean : Measurable (mean : (I → ℝ) → ℝ) := by unfold mean; fun_prop

@[fun_prop]
theorem measurable_spread : Measurable (spread : (I → ℝ) → ℝ) := by unfold spread; fun_prop

@[fun_prop]
theorem measurable_sampleVariance : Measurable (sampleVariance : (I → ℝ) → ℝ) := by
  unfold sampleVariance; fun_prop

@[fun_prop]
theorem measurable_standardError : Measurable (standardError : (I → ℝ) → ℝ) := by
  unfold standardError; fun_prop

theorem card_mul_mean (x : I → ℝ) : Fintype.card I * mean x = ∑ r, x r := by
  cases isEmpty_or_nonempty I
  · simp
  · rw [mean, mul_div_cancel₀ _ (Nat.cast_ne_zero.2 Fintype.card_ne_zero)]

theorem spread_eq (x : I → ℝ) (c : ℝ) :
    spread x = ∑ r, (x r - c) ^ 2 - Fintype.card I * (mean x - c) ^ 2 := by
  have h : ∀ r, (x r - mean x) ^ 2 =
      (x r - c) ^ 2 - 2 * (mean x - c) * x r + (mean x ^ 2 - c ^ 2) := fun r => by ring
  rw [spread, Finset.sum_congr rfl fun r _ => h r, Finset.sum_add_distrib, Finset.sum_sub_distrib,
    ← Finset.mul_sum, ← card_mul_mean x, Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
  ring

theorem spread_nonneg (x : I → ℝ) : 0 ≤ spread x := Finset.sum_nonneg fun _ _ => sq_nonneg _

theorem sampleVariance_nonneg (x : I → ℝ) : 0 ≤ sampleVariance x := by
  cases isEmpty_or_nonempty I
  · simp [sampleVariance, spread]
  · have : (1 : ℝ) ≤ Fintype.card I := by exact_mod_cast Fintype.card_pos
    exact div_nonneg (spread_nonneg x) (by linarith)

theorem standardError_sq (x : I → ℝ) :
    standardError x ^ 2 = sampleVariance x / Fintype.card I :=
  Real.sq_sqrt (div_nonneg (sampleVariance_nonneg x) (Nat.cast_nonneg _))

theorem mean_const [Nonempty I] (c : ℝ) : mean (fun _ : I => c) = c := by
  simp [mean]

theorem spread_const (c : ℝ) : spread (fun _ : I => c) = 0 := by
  cases isEmpty_or_nonempty I <;> simp [spread, mean_const]

theorem standardError_const (c : ℝ) : standardError (fun _ : I => c) = 0 := by
  simp [standardError, sampleVariance, spread_const]

theorem standardError_pos_of_ne {x : I → ℝ} {r s : I} (h : x r ≠ x s) : 0 < standardError x := by
  have hrs : r ≠ s := fun hrs => h (hrs ▸ rfl)
  have hR : (1 : ℝ) < Fintype.card I := by exact_mod_cast Fintype.one_lt_card_iff.2 ⟨r, s, hrs⟩
  refine Real.sqrt_pos.2 (div_pos (div_pos ?_ (by linarith)) (by linarith))
  refine (Finset.sum_nonneg fun _ _ => sq_nonneg _).lt_of_ne' fun h0 => h ?_
  have h' := (Finset.sum_eq_zero_iff_of_nonneg fun _ _ => sq_nonneg _).1 h0
  have e : ∀ r, x r = mean x := fun r =>
    sub_eq_zero.1 ((pow_eq_zero_iff two_ne_zero).1 (h' r (Finset.mem_univ r)))
  rw [e r, e s]

theorem mean_firstReplicates {Ω : Type*} (a : ℕ → Ω → ℝ) (R : ℕ) (ω : Ω) :
    mean (firstReplicates a R ω) = (∑ r ∈ Finset.range R, a r ω) / R := by
  simp [mean, firstReplicates, ← Fin.sum_univ_eq_sum_range]

end Definitions

section Finite

variable {I Ω : Type*} [Fintype I] [MeasurableSpace Ω] {μ : Measure Ω} {a : I → Ω → ℝ} {θ v : ℝ}

/-- **The mean over replicates is unbiased.** If there is at least one replicate and every replicate
is integrable with the mean `θ`, then the mean over the replicates is integrable with the mean `θ`.
The replicates need not be independent. -/
theorem integral_sampleMean [Nonempty I] (ha : ∀ r, Integrable (a r) μ)
    (hθ : ∀ r, ∫ ω, a r ω ∂μ = θ) :
    Integrable (fun ω => mean fun r => a r ω) μ ∧
      ∫ ω, mean (fun r => a r ω) ∂μ = θ := by
  refine ⟨(integrable_finsetSum _ fun r _ => ha r).div_const _, ?_⟩
  simp only [mean]
  rw [integral_div, integral_finsetSum _ fun r _ => ha r]
  simp [hθ]

/-- **The variance of the mean.** If the replicates are pairwise independent, with finite second
moments and the same variance `v`, then the variance of their mean is `v / R` for `R`
replicates. -/
theorem variance_sampleMean (ha : ∀ r, MemLp (a r) 2 μ) (hind : Pairwise ((· ⟂ᵢ[μ] ·) on a))
    (hv : ∀ r, Var[a r; μ] = v) :
    Var[fun ω => mean fun r => a r ω; μ] = v / Fintype.card I := by
  have hsum : Var[fun ω => ∑ r, a r ω; μ] = Fintype.card I * v := by
    have h := IndepFun.variance_sum (s := Finset.univ) (fun r _ => ha r) fun r _ s _ hrs =>
      hind hrs
    simpa [hv, Finset.sum_fn] using h
  simp only [mean, div_eq_mul_inv]
  rw [variance_mul_const, hsum]
  by_cases h : (Fintype.card I : ℝ) = 0
  · simp [h]
  · field_simp

/-- **The sample variance is unbiased.** Let there be at least two replicates. If they are pairwise
independent, with finite second moments, the same mean `θ` and the same variance `v`, then the
sample variance is integrable with the mean `v`. -/
theorem integral_sampleVariance [IsProbabilityMeasure μ] (hI : 2 ≤ Fintype.card I)
    (ha : ∀ r, MemLp (a r) 2 μ)
    (hind : Pairwise ((· ⟂ᵢ[μ] ·) on a)) (hθ : ∀ r, ∫ ω, a r ω ∂μ = θ)
    (hv : ∀ r, Var[a r; μ] = v) :
    Integrable (fun ω => sampleVariance fun r => a r ω) μ ∧
      ∫ ω, sampleVariance (fun r => a r ω) ∂μ = v := by
  have : Nonempty I := Fintype.card_pos_iff.1 (by omega)
  have hR : (2 : ℝ) ≤ Fintype.card I := by exact_mod_cast hI
  have hmean := integral_sampleMean (fun r => (ha r).integrable one_le_two) hθ
  have hmean2 : MemLp (fun ω => mean fun r => a r ω) 2 μ := by
    have h := (memLp_finsetSum Finset.univ fun r _ => ha r).mul_const (Fintype.card I : ℝ)⁻¹
    simpa only [mean, div_eq_mul_inv] using h
  have hdev : ∀ r, Integrable (fun ω => (a r ω - θ) ^ 2) μ := fun r =>
    ((ha r).sub (memLp_const θ)).integrable_sq
  have hdev' : Integrable (fun ω => (mean (fun r => a r ω) - θ) ^ 2) μ :=
    (hmean2.sub (memLp_const θ)).integrable_sq
  have hEdev : ∀ r, ∫ ω, (a r ω - θ) ^ 2 ∂μ = v := fun r => by
    rw [← hv r, variance_eq_integral (ha r).aestronglyMeasurable.aemeasurable, hθ]
  have hEdev' : ∫ ω, (mean (fun r => a r ω) - θ) ^ 2 ∂μ = v / Fintype.card I := by
    rw [← variance_sampleMean ha hind hv,
      variance_eq_integral hmean2.aestronglyMeasurable.aemeasurable, hmean.2]
  have hint := (integrable_finsetSum Finset.univ fun r _ => hdev r).sub
    (hdev'.const_mul (Fintype.card I : ℝ))
  simp only [sampleVariance, spread_eq _ θ]
  refine ⟨hint.div_const _, ?_⟩
  rw [integral_div, integral_sub (integrable_finsetSum _ fun r _ => hdev r) (hdev'.const_mul _),
    integral_finsetSum _ fun r _ => hdev r, integral_const_mul, hEdev']
  simp only [hEdev, Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
  have h1 : (Fintype.card I : ℝ) - 1 ≠ 0 := by linarith
  have h0 : (Fintype.card I : ℝ) ≠ 0 := by linarith
  field_simp

/-- **The square of the standard error is unbiased for the variance of the mean.** Under the
conditions of `integral_sampleVariance`, its mean is the variance of the mean over the
replicates. -/
theorem integral_standardError_sq [IsProbabilityMeasure μ] (hI : 2 ≤ Fintype.card I)
    (ha : ∀ r, MemLp (a r) 2 μ) (hind : Pairwise ((· ⟂ᵢ[μ] ·) on a))
    (hθ : ∀ r, ∫ ω, a r ω ∂μ = θ) (hv : ∀ r, Var[a r; μ] = v) :
    ∫ ω, standardError (fun r => a r ω) ^ 2 ∂μ = Var[fun ω => mean fun r => a r ω; μ] := by
  simp only [standardError_sq]
  rw [integral_div, (integral_sampleVariance hI ha hind hθ hv).2, variance_sampleMean ha hind hv]

end Finite

section Sequence

variable {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} {a : ℕ → Ω → ℝ}

theorem measurable_firstReplicates (ha : ∀ r, Measurable (a r)) (R : ℕ) :
    Measurable (firstReplicates a R) := Measurable.of_eval fun r => ha r

theorem ae_tendsto_average {E : Type*} [MeasurableSpace E] {X : ℕ → Ω → E}
    (hind : Pairwise ((· ⟂ᵢ[μ] ·) on X)) (hident : ∀ r, IdentDistrib (X r) (X 0) μ μ) {g : E → ℝ}
    (hg : Measurable g) (hint : Integrable (fun ω => g (X 0 ω)) μ) :
    ∀ᵐ ω ∂μ, Tendsto (fun R : ℕ => (∑ r ∈ Finset.range R, g (X r ω)) / R) atTop
      (𝓝 (∫ ω, g (X 0 ω) ∂μ)) :=
  strong_law_ae_real _ hint (fun _ _ hrs => (hind hrs).comp hg hg) fun r => (hident r).comp hg

/-- **The mean converges.** If the replicates are pairwise independent and identically distributed
and have a finite mean, then the mean of the first `R` converges to it with probability 1 as `R`
grows. -/
theorem ae_tendsto_sampleMean (hint : Integrable (a 0) μ) (hind : Pairwise ((· ⟂ᵢ[μ] ·) on a))
    (hident : ∀ r, IdentDistrib (a r) (a 0) μ μ) :
    ∀ᵐ ω ∂μ, Tendsto (fun R => mean (firstReplicates a R ω)) atTop (𝓝 (∫ ω, a 0 ω ∂μ)) := by
  simpa only [mean_firstReplicates] using
    ae_tendsto_average hind hident (g := fun x => x) measurable_id hint

theorem ae_tendsto_spread_div [IsProbabilityMeasure μ] (ha : MemLp (a 0) 2 μ)
    (hind : Pairwise ((· ⟂ᵢ[μ] ·) on a)) (hident : ∀ r, IdentDistrib (a r) (a 0) μ μ) :
    ∀ᵐ ω ∂μ, Tendsto (fun R : ℕ => spread (firstReplicates a R ω) / R) atTop (𝓝 Var[a 0; μ]) := by
  set θ := ∫ ω, a 0 ω ∂μ with hθ
  filter_upwards [ae_tendsto_average hind hident (g := fun x => (x - θ) ^ 2) (by fun_prop)
    (ha.sub (memLp_const θ)).integrable_sq,
    ae_tendsto_sampleMean (ha.integrable one_le_two) hind hident] with ω h1 h2
  have h := h1.sub ((h2.sub_const θ).pow 2)
  rw [← hθ, sub_self, zero_pow two_ne_zero, sub_zero,
    ← variance_eq_integral ha.aestronglyMeasurable.aemeasurable] at h
  refine h.congr' ?_
  filter_upwards [eventually_gt_atTop 0] with R hR
  rw [spread_eq _ θ, Fintype.card_fin, ← Fin.sum_univ_eq_sum_range fun r => (a r ω - θ) ^ 2]
  simp only [firstReplicates]
  field_simp

/-- **The sample variance converges.** If the replicates are pairwise independent and identically
distributed with a finite second moment, then the sample variance of the first `R` converges to
the variance of one replicate with probability 1 as `R` grows. -/
theorem ae_tendsto_sampleVariance [IsProbabilityMeasure μ] (ha : MemLp (a 0) 2 μ)
    (hind : Pairwise ((· ⟂ᵢ[μ] ·) on a)) (hident : ∀ r, IdentDistrib (a r) (a 0) μ μ) :
    ∀ᵐ ω ∂μ, Tendsto (fun R => sampleVariance (firstReplicates a R ω)) atTop
      (𝓝 Var[a 0; μ]) := by
  filter_upwards [ae_tendsto_spread_div ha hind hident] with ω h
  have h1 : Tendsto (fun R : ℕ => (R : ℝ) / (R - 1)) atTop (𝓝 1) := by
    simpa [sub_eq_add_neg] using tendsto_natCast_div_add_atTop (-1 : ℝ)
  refine (mul_one Var[a 0; μ] ▸ h.mul h1).congr' ?_
  filter_upwards [eventually_gt_atTop 0] with R hR
  have : (R : ℝ) ≠ 0 := Nat.cast_ne_zero.2 hR.ne'
  rw [sampleVariance, Fintype.card_fin, div_mul_div_cancel₀ this]

end Sequence

end Telescopic
