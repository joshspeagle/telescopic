import Telescopic.Control.Example

/-!
# A jump or a wrong gradient gives the Stein terms another mean

A density with a step is compared with the gradient of its smooth pieces, which is what a program
reports for such a density. The mean of the first Stein term is then the size of the jump with a
minus sign, for a density with total mass 1. A gradient that is off by a constant gives a first
Stein term whose mean is this constant. In both cases the mean of the adjusted estimate is off by
the product of this mean and the mean weight (`integral_crossFitEstimate_eq`).
-/

namespace Telescopic.Example

open MeasureTheory ProbabilityTheory Set Filter
open scoped ENNReal Topology RealInnerProductSpace

variable {f g : ℝ → ℝ}

theorem tendsto_zero_of_integral (hf : Integrable f) (hfg : Integrable fun x => f x * g x)
    (h : ∀ a b, a < b → f b - f a = ∫ x in a..b, f x * g x) : Tendsto f atTop (𝓝 0) := by
  have h1 : Tendsto f atTop (𝓝 (f 0 + ∫ x in Ioi 0, f x * g x)) := by
    refine ((intervalIntegral_tendsto_integral_Ioi 0 hfg.integrableOn tendsto_id).const_add
      (f 0)).congr' ?_
    filter_upwards [eventually_gt_atTop 0] with b hb
    rw [id, ← h 0 b hb]
    ring
  have h2 := IntegrableAtFilter.eq_zero_of_tendsto (hf.integrableAtFilter atTop) (fun s hs => by
    obtain ⟨b, hb⟩ := mem_atTop_sets.1 hs
    exact top_le_iff.1 ((Real.volume_Ici (a := b)).symm.trans_le (measure_mono hb))) h1
  rwa [h2] at h1

/-- **A step shifts the mean of the first Stein term.** Let `f` and `f g` be integrable on `ℝ`, and
let `f b - f a = ∫ x in a..b, f x g x` for all `a < b`. Multiply `f` by `α` on the left of 0 and by
`α + s` on the right, and keep the reported derivative `g` of the log-density. The integral of `g`
against the new function is `-s f(0)`, the size of the jump at 0 with a minus sign. With `α = 0`,
`s = 1` and `f x = exp(-x)` on the right of 0, the new function is the exponential density. -/
theorem integral_step (hf : Integrable f) (hfg : Integrable fun x => f x * g x)
    (h : ∀ a b, a < b → f b - f a = ∫ x in a..b, f x * g x) (α s : ℝ) :
    ∫ x, (α + if 0 < x then s else 0) * f x * g x = -(s * f 0) := by
  have h0 : ∫ x, f x * g x = 0 := by
    have hl : HasLineIntegral f (fun x => f x * g x) (1 : ℝ) :=
      hasLineIntegral_of_forall (ae_of_all _ fun x a b hab => by
        simpa [intervalIntegral.integral_comp_add_left (fun y => f y * g y)] using
          h (x + a) (x + b) (by linarith))
    simpa using (hl.isWeakDeriv one_ne_zero hf hfg).integral_affine hf 0 1 (by simpa using hfg)
  have h1 : ∫ x in Ioi 0, f x * g x = -f 0 := by
    have h2 : Tendsto (fun b => ∫ x in (0 : ℝ)..b, f x * g x) atTop (𝓝 (-f 0)) := by
      have := (tendsto_zero_of_integral hf hfg h).sub_const (f 0)
      rw [zero_sub] at this
      exact this.congr' ((eventually_gt_atTop 0).mono fun b hb => h 0 b hb)
    exact tendsto_nhds_unique
      (intervalIntegral_tendsto_integral_Ioi 0 hfg.integrableOn tendsto_id) h2
  have h3 : ∀ x, (α + if 0 < x then s else 0) * f x * g x =
      α * (f x * g x) + s * (Ioi (0 : ℝ)).indicator (fun x => f x * g x) x := fun x => by
    by_cases hx : 0 < x <;> simp [hx] <;> ring
  simp_rw [h3]
  rw [integral_add (hfg.const_mul α) ((hfg.indicator measurableSet_Ioi).const_mul s),
    integral_const_mul, integral_const_mul, h0, integral_indicator measurableSet_Ioi, h1]
  ring

/-- **A gradient that is off by a constant.** If the integral of `g` against `f` is 0, then the
integral of `g + c` against `f` is `c` times the integral of `f`. -/
theorem integral_offset (hf : Integrable f) (hfg : Integrable fun x => f x * g x)
    (h : ∫ x, f x * g x = 0) (c : ℝ) : ∫ x, f x * (g x + c) = c * ∫ x, f x := by
  simp_rw [mul_add]
  rw [integral_add hfg (hf.mul_const c), h, integral_mul_const]
  ring

theorem integrable_exp_neg_abs : Integrable fun x : ℝ => Real.exp (-|x|) := by
  simpa using integrable_exp_neg_mul_abs one_pos

theorem integrable_exp_neg_abs_mul :
    Integrable fun x : ℝ => Real.exp (-|x|) * -(x / |x|) := by
  have hm : Measurable fun x : ℝ => -(x / |x|) := by fun_prop
  exact integrable_exp_neg_abs.mul_bdd (c := 1) hm.aestronglyMeasurable
    (ae_of_all _ fun x => by rw [norm_neg]; exact abs_div_abs_le x)

/-- The differences of `exp(-|x|)` are the integrals of `exp(-|x|)` times `-x / |x|`, across the
kink at 0 too. -/
theorem exp_neg_abs_sub (a b : ℝ) : Real.exp (-|b|) - Real.exp (-|a|) =
    ∫ x in a..b, Real.exp (-|x|) * -(x / |x|) := by
  refine (integral_eq_of_hasDerivAt_off_countable (fun x : ℝ => Real.exp (-|x|)) _
    (s := {0}) (countable_singleton _) (by fun_prop) (fun x hx => ?_)
    integrable_exp_neg_abs_mul.intervalIntegrable).symm
  exact (hasDerivAt_abs_div fun h => hx.2 h).neg.exp

/-- **A step in a positive density.** The function `exp(-|x|)` is multiplied by `α > 0` on the left
of 0 and by `α + s > 0` on the right, with `s ≠ 0`, and the reported derivative of the logarithm is
`-x / |x|`, which is right at every point other than 0. The integral of the first Stein term
against the function is `-s`. The condition along lines fails, and the pairs of points that fail
the condition on their segment have positive Lebesgue measure. -/
theorem step_fails {α s : ℝ} (hα : 0 < α) (hαs : 0 < α + s) (hs : s ≠ 0) :
    let f : ℝ → ℝ := fun x => (α + if 0 < x then s else 0) * Real.exp (-|x|)
    let g : ℝ → ℝ := fun x => -(x / |x|)
    ∫ x, f x * g x = -s ∧ ¬ HasLineIntegral f (fun x => f x * g x) 1 ∧
      ¬ ∀ᵐ p : ℝ × ℝ, SegmentIntegral f g p.1 p.2 := by
  intro f g
  have h0 : ∫ x, f x * g x = -s := by
    have h := integral_step integrable_exp_neg_abs integrable_exp_neg_abs_mul
      (fun a b _ => exp_neg_abs_sub a b) α s
    rwa [abs_zero, neg_zero, Real.exp_zero, mul_one] at h
  have hc : Measurable fun x : ℝ => α + if 0 < x then s else 0 :=
    measurable_const.add (measurable_const.ite measurableSet_Ioi measurable_const)
  have hc' : ∀ x : ℝ, ‖α + if 0 < x then s else 0‖ ≤ |α| + |s| := fun x => by
    refine (norm_add_le _ _).trans (add_le_add le_rfl ?_)
    split_ifs <;> simp
  have hf : Integrable f :=
    integrable_exp_neg_abs.bdd_mul hc.aestronglyMeasurable (ae_of_all _ hc')
  have hfg : Integrable fun x => f x * g x :=
    (integrable_exp_neg_abs_mul.bdd_mul hc.aestronglyMeasurable (ae_of_all _ hc')).congr
      (ae_of_all _ fun x => (mul_assoc _ _ _).symm)
  have hpos : ∀ x, 0 < f x := fun x => by
    refine mul_pos ?_ (Real.exp_pos _)
    split_ifs <;> simpa
  have key : ¬ IsWeakDeriv f (fun x => f x * g x) (1 : ℝ) := fun h => hs <| by
    have h1 := h.integral_affine hf 0 1 (by simpa using hfg)
    simp only [zero_apply, zero_add, one_mul, zero_mul, add_zero, h0] at h1
    linarith
  refine ⟨h0, fun h => key (h.isWeakDeriv one_ne_zero hf hfg), fun h => key ?_⟩
  simpa using isWeakDeriv_of_segments (ae_of_all _ hpos) h hf hfg (1 : ℝ)

/-- The exponential density on the right of 0 with the reported derivative `-1` of its logarithm.
The integral of the first Stein term against the density is `-1`. -/
theorem integral_exponential : ∫ x : ℝ, (if 0 < x then Real.exp (-x) else 0) * (-1) = -1 := by
  have h := integral_step integrable_exp_neg_abs integrable_exp_neg_abs_mul
    (fun a b _ => exp_neg_abs_sub a b) 0 1
  rw [abs_zero, neg_zero, Real.exp_zero, mul_one] at h
  refine (integral_congr_ae (ae_of_all _ fun x => ?_)).trans h
  by_cases hx : 0 < x
  · simp [hx, abs_of_pos hx, hx.ne']
  · simp [hx]

/-- The density `exp(-|x|) / 2` with a reported derivative that is off by `c` at every point. The
mean of the first Stein term is `c`. -/
theorem integral_offset_laplace (c : ℝ) :
    ∫ x : ℝ, Real.exp (-|x|) / 2 * (-(x / |x|) + c) = c := by
  have h := integral_step integrable_exp_neg_abs integrable_exp_neg_abs_mul
    (fun a b _ => exp_neg_abs_sub a b) 2⁻¹ 0
  have h1 : ∀ x : ℝ, (2⁻¹ + if 0 < x then (0 : ℝ) else 0) * Real.exp (-|x|) * -(x / |x|) =
      Real.exp (-|x|) / 2 * -(x / |x|) := fun x => by
    rw [ite_self]
    ring
  simp only [h1, zero_mul, neg_zero] at h
  rw [integral_offset (integrable_exp_neg_abs.div_const 2) ?_ h, integral_exp_neg_abs, mul_one]
  exact (integrable_exp_neg_abs_mul.div_const 2).congr (ae_of_all _ fun x => by ring)

end Telescopic.Example
