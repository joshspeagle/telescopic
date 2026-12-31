import Mathlib.Probability.Distributions.Gaussian.Multivariate

/-!
# The density of the standard Gaussian

The normal draws `z ~ N(0, I)` of the kernels have Mathlib's law `stdGaussian E` on a
finite-dimensional real inner product space `E`. This file gives its density with respect to
Lebesgue measure and the ratio of the density at two points, from which the kernels compute their
acceptance ratios and their meeting tests.

It leaves out Gaussians with another mean or covariance, which the kernels obtain as images of
`stdGaussian E` under affine maps.

Code: `Draws.normal` in `src/telescopic/_random.py`; `_log_alpha` in
`src/telescopic/kernels/metropolis.py`; `_reflection` in `src/telescopic/couplings.py`.
-/

namespace Telescopic

open MeasureTheory ProbabilityTheory Module
open scoped ENNReal NNReal RealInnerProductSpace

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- The density of the standard Gaussian on `E` at `x`, `(2π)^(-d/2) exp(-‖x‖²/2)` with `d` the
dimension of `E`. -/
noncomputable def gaussianWeight (x : E) : ℝ≥0 :=
  ((2 * Real.pi) ^ (-(finrank ℝ E : ℝ) / 2) * Real.exp (-‖x‖ ^ 2 / 2)).toNNReal

theorem coe_gaussianWeight (x : E) : (gaussianWeight x : ℝ) =
    (2 * Real.pi) ^ (-(finrank ℝ E : ℝ) / 2) * Real.exp (-‖x‖ ^ 2 / 2) :=
  Real.coe_toNNReal _ (by positivity)

theorem gaussianWeight_pos (x : E) : 0 < gaussianWeight x :=
  Real.toNNReal_pos.2 (by positivity)

theorem gaussianWeight_congr {x y : E} (h : ‖x‖ = ‖y‖) : gaussianWeight x = gaussianWeight y := by
  simp only [gaussianWeight, h]

theorem gaussianWeight_le_iff {x y : E} : gaussianWeight x ≤ gaussianWeight y ↔ ‖y‖ ≤ ‖x‖ := by
  rw [← NNReal.coe_le_coe, coe_gaussianWeight, coe_gaussianWeight,
    mul_le_mul_iff_right₀ (by positivity), Real.exp_le_exp, div_le_div_iff_of_pos_right two_pos,
    neg_le_neg_iff, sq_le_sq₀ (norm_nonneg _) (norm_nonneg _)]

theorem gaussianWeight_mul_exp (x y : E) : (gaussianWeight x : ℝ≥0∞) *
    ENNReal.ofReal (Real.exp ((‖x‖ ^ 2 - ‖y‖ ^ 2) / 2)) = gaussianWeight y := by
  rw [← ENNReal.ofReal_coe_nnreal, ← ENNReal.ofReal_mul (by positivity),
    ← ENNReal.ofReal_coe_nnreal, coe_gaussianWeight, coe_gaussianWeight, mul_assoc, ← Real.exp_add]
  ring_nf

/-- The ratio of the standard Gaussian density at `y` to the one at `x` is
`exp((‖x‖² - ‖y‖²)/2)`. -/
theorem gaussianWeight_div (x y : E) : (gaussianWeight y : ℝ≥0∞) / gaussianWeight x =
    ENNReal.ofReal (Real.exp ((‖x‖ ^ 2 - ‖y‖ ^ 2) / 2)) := by
  rw [← gaussianWeight_mul_exp x y, mul_comm, ENNReal.mul_div_cancel_right
    (by simpa using (gaussianWeight_pos x).ne') ENNReal.coe_ne_top]

variable [MeasurableSpace E] [BorelSpace E]

@[fun_prop]
theorem measurable_gaussianWeight : Measurable (gaussianWeight : E → ℝ≥0) := by
  unfold gaussianWeight; fun_prop

variable [FiniteDimensional ℝ E]

theorem integrable_gaussianWeight : Integrable (fun x : E => (gaussianWeight x : ℝ)) := by
  simp_rw [coe_gaussianWeight]
  refine Integrable.const_mul ?_ _
  have := GaussianFourier.integral_rexp_neg_mul_sq_norm (V := E) (b := 1 / 2) (by norm_num)
  have h0 : ∫ v : E, Real.exp (-(1 / 2) * ‖v‖ ^ 2) ≠ 0 := by rw [this]; positivity
  refine (Integrable.of_integral_ne_zero h0).congr (ae_of_all _ fun x => ?_)
  ring_nf

/-- The standard Gaussian law on `E` has the density `gaussianWeight` with respect to Lebesgue
measure. -/
theorem stdGaussian_eq_withDensity :
    stdGaussian E = volume.withDensity fun x => (gaussianWeight x : ℝ≥0∞) := by
  have : IsFiniteMeasure (volume.withDensity fun x : E => (gaussianWeight x : ℝ≥0∞)) := by
    refine isFiniteMeasure_withDensity ?_
    simpa [hasFiniteIntegral_iff_eNorm] using integrable_gaussianWeight.2.ne
  refine Measure.ext_of_charFun (funext fun t => ?_)
  rw [charFun_stdGaussian, charFun_apply, integral_withDensity_eq_integral_smul (by fun_prop)]
  have h := GaussianFourier.integral_cexp_neg_mul_sq_norm_add (V := E) (b := 1 / 2) (by norm_num)
    Complex.I t
  have hc : (((2 * Real.pi) ^ (-(finrank ℝ E : ℝ) / 2) : ℝ) : ℂ) *
      (Real.pi / (1 / 2 : ℂ)) ^ (finrank ℝ E / 2 : ℂ) = 1 := by
    rw [show (Real.pi / (1 / 2 : ℂ)) = ((2 * Real.pi : ℝ) : ℂ) by push_cast; ring,
      show (finrank ℝ E / 2 : ℂ) = ((finrank ℝ E / 2 : ℝ) : ℂ) by push_cast; rfl,
      ← Complex.ofReal_cpow (by positivity), ← Complex.ofReal_mul,
      ← Real.rpow_add (by positivity)]
    simp [neg_div]
  calc Complex.exp (-‖t‖ ^ 2 / 2)
      = ((2 * Real.pi) ^ (-(finrank ℝ E : ℝ) / 2) : ℝ) *
          ∫ v : E, Complex.exp (-(1 / 2) * ‖v‖ ^ 2 + Complex.I * ⟪t, v⟫) := by
        rw [h, ← mul_assoc, hc, one_mul, Complex.I_sq]
        ring_nf
    _ = _ := by
        rw [← integral_const_mul]
        refine integral_congr_ae (ae_of_all _ fun x => ?_)
        simp only [NNReal.smul_def, coe_gaussianWeight, Complex.real_smul, Complex.ofReal_mul,
          Complex.ofReal_exp, mul_assoc, ← Complex.exp_add, real_inner_comm x t]
        push_cast
        ring_nf

theorem lintegral_stdGaussian {f : E → ℝ≥0∞} (hf : Measurable f) :
    ∫⁻ z, f z ∂stdGaussian E = ∫⁻ z, gaussianWeight z * f z := by
  rw [stdGaussian_eq_withDensity, lintegral_withDensity_eq_lintegral_mul _ (by fun_prop) hf]
  rfl

end Telescopic
