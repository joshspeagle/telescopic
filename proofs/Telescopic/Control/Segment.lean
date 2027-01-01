import Telescopic.Control.Line
import Mathlib.MeasureTheory.Function.L2Space

/-!
# Segments between random points

A program can compare a log-density with its reported gradient on the segment between two points.
This file proves what the comparison shows when it succeeds for almost every pair of points: the
reported gradient times the density is the weak derivative of the density in every direction.
`Stein.lean` states the result for pairs drawn from any law that charges every set of positive
measure.

The proofs concern exact integrals on the segments that are drawn. They leave out the error of a
quadrature rule and the chance that finitely many segments miss a jump.

Code: `src/telescopic/control_variates.py`, `docs/theory.md` (Control variates).
-/

namespace Telescopic

open MeasureTheory Set Filter
open scoped Topology RealInnerProductSpace

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]
  [MeasurableSpace E] [BorelSpace E] {f : E → ℝ} {v : E}

/-- The check of one segment. The gradient `G` that the user reports, taken along the segment from
`x` to `y`, has an integrable inner product with `y - x`, and its integral is the difference of the
log-density: `log f y - log f x` is the integral of `⟪G (x + s (y - x)), y - x⟫` over `s` from 0 to
1. -/
def SegmentIntegral (f : E → ℝ) (G : E → E) (x y : E) : Prop :=
  IntervalIntegrable (fun s : ℝ => ⟪G (x + s • (y - x)), y - x⟫) volume 0 1 ∧
    Real.log (f y) - Real.log (f x) = ∫ s in (0 : ℝ)..1, ⟪G (x + s • (y - x)), y - x⟫

omit [FiniteDimensional ℝ E] [MeasurableSpace E] [BorelSpace E] in
theorem SegmentIntegral.line {G : E → E} {x : E} {t : ℝ} (h : SegmentIntegral f G x (x + t • v)) :
    IntervalIntegrable (fun s : ℝ => ⟪G (x + s • v), v⟫) volume 0 t ∧
      Real.log (f (x + t • v)) - Real.log (f x) = ∫ s in 0..t, ⟪G (x + s • v), v⟫ := by
  rcases eq_or_ne t 0 with rfl | ht
  · simp
  have hk : ∀ s : ℝ, ⟪G (x + s • (x + t • v - x)), x + t • v - x⟫ =
      t * ⟪G (x + (s * t) • v), v⟫ := fun s => by
    rw [add_sub_cancel_left, smul_smul, inner_smul_right]
  simp only [SegmentIntegral, hk] at h
  constructor
  · have := (h.1.const_mul t⁻¹).comp_mul_right (c := t⁻¹)
    simpa [ht, mul_assoc] using this
  · rw [h.2, intervalIntegral.integral_const_mul]
    simpa using intervalIntegral.mul_integral_comp_mul_right (a := 0) (b := 1)
      (f := fun r => ⟪G (x + r • v), v⟫) t

/-- What holds for almost every pair of points holds along almost every line in almost every
direction: for almost every `v`, almost every `x` and almost every `t` it holds for the pair of `x`
and `x + t v`. -/
theorem ae_line_of_ae_prod {p : E × E → Prop} (h : ∀ᵐ q ∂volume.prod volume, p q) :
    ∀ᵐ v, ∀ᵐ x, ∀ᵐ t : ℝ, p (x, x + t • v) := by
  have h1 : ∀ t : ℝ, t ≠ 0 → QuasiMeasurePreserving (fun q : E × E => (q.2, q.2 + t • q.1))
      (volume.prod volume) (volume.prod volume) := fun t ht => by
    have hs : QuasiMeasurePreserving (fun v : E => t • v) volume volume :=
      ⟨by fun_prop, by rw [Measure.map_addHaar_smul _ ht]; exact Measure.smul_absolutelyContinuous⟩
    exact (measurePreserving_prod_add_swap volume volume).quasiMeasurePreserving.comp
      (hs.prodMap (.id _))
  have h2 : QuasiMeasurePreserving
      (fun q : ℝ × (E × E) => (q.2.2, q.2.2 + q.1 • q.2.1))
      (volume.prod (volume.prod volume)) (volume.prod volume) :=
    .prod_of_right (by fun_prop) ((Measure.ae_ne volume (0 : ℝ)).mono h1)
  exact Measure.ae_ae_of_ae_prod (Measure.ae_ae_of_ae_prod
    ((h2.comp Measure.measurePreserving_swap.quasiMeasurePreserving).ae h))

-- The test integral is a continuous linear function of the direction.
theorem exists_test_eq {G : E → E} (hf : Integrable f) (hfG : Integrable fun x => f x • G x)
    {ψ : E → ℝ} (hψ : ContDiff ℝ 1 ψ) (hψ' : HasCompactSupport ψ) :
    ∃ T : E →L[ℝ] ℝ, ∀ w, ∫ x, (ψ x * (f x * ⟪G x, w⟫) + fderiv ℝ ψ x w * f x) = T w := by
  obtain ⟨C, hC⟩ := hψ'.exists_bound_of_continuous hψ.continuous
  have hdψ := hψ.continuous_fderiv one_ne_zero
  obtain ⟨D, hD⟩ := (hψ'.fderiv (𝕜 := ℝ)).exists_bound_of_continuous hdψ
  have h1 : Integrable fun x => ψ x • f x • G x :=
    hfG.bdd_smul C hψ.continuous.aestronglyMeasurable (ae_of_all _ hC)
  have h2 : Integrable fun x => f x • fderiv ℝ ψ x :=
    hf.smul_bdd D hdψ.aestronglyMeasurable (ae_of_all _ hD)
  refine ⟨innerSL ℝ (∫ x, ψ x • f x • G x) + ∫ x, f x • fderiv ℝ ψ x, fun w => ?_⟩
  have h3 : Integrable fun x => ⟪w, ψ x • f x • G x⟫ := Integrable.const_inner w h1
  have h4 : Integrable fun x => (f x • fderiv ℝ ψ x) w := h2.apply_continuousLinearMap w
  rw [add_apply, innerSL_apply_apply, ContinuousLinearMap.integral_apply h2, real_inner_comm,
    ← integral_inner h1, ← integral_add h3 h4]
  refine integral_congr_ae (ae_of_all _ fun x => ?_)
  simp only [inner_smul_right, real_inner_comm, smul_apply, smul_eq_mul, mul_comm (f x)]

/-- **What the check of random segments shows.** Let `f` be integrable and positive almost
everywhere, let `f G` be integrable, and suppose that almost every pair of points of `E` passes the
check of `SegmentIntegral`, in the sense of Lebesgue measure on `E × E`. Then for every direction
`v` the function `f ⟪G, v⟫` is the weak derivative of `f` in the direction `v`.

In dimension 2 or more, the pairs whose difference is parallel to a given `v` have measure 0, so
the check does not test the lines parallel to that `v`. It gives `HasLineIntegral` for almost every
direction, hence the weak derivative in almost every direction. The integrals that define a weak
derivative are linear in the direction, so a set of directions of full measure gives all of them. -/
theorem isWeakDeriv_of_segments {G : E → E} (hpos : ∀ᵐ x, 0 < f x)
    (h : ∀ᵐ q ∂volume.prod volume, SegmentIntegral f G q.1 q.2) (hf : Integrable f)
    (hfG : Integrable fun x => f x • G x) (v : E) :
    IsWeakDeriv f (fun x => f x * ⟪G x, v⟫) v := by
  intro ψ hψ hψ'
  obtain ⟨T, hT⟩ := exists_test_eq hf hfG hψ hψ'
  have hae : (fun w => T w) =ᵐ[volume] fun _ => (0 : ℝ) := by
    filter_upwards [ae_line_of_ae_prod h] with w hw
    rcases eq_or_ne w 0 with rfl | hw0
    · simp
    · have h1 : Integrable fun x => f x * ⟪G x, w⟫ :=
        (Integrable.inner_const hfG w).congr (ae_of_all _ fun x => real_inner_smul_left _ _ _)
      have h2 : HasLineIntegral f (fun x => f x * ⟪G x, w⟫) w :=
        hasLineIntegral_of_log hpos (hw.mono fun x hx => hx.mono fun t ht => ht.line)
      rw [← hT w]
      exact h2.isWeakDeriv hw0 hf h1 ψ hψ hψ'
  rw [hT v]
  exact congrFun (Measure.eq_of_ae_eq hae T.continuous continuous_const) v

end Telescopic
