import Mathlib.Analysis.Calculus.BumpFunction.InnerProduct
import Mathlib.Analysis.InnerProductSpace.Dual
import Mathlib.Analysis.SpecialFunctions.Gaussian.GaussianIntegral
import Mathlib.MeasureTheory.Constructions.BorelSpace.ContinuousLinearMap
import Mathlib.MeasureTheory.Integral.IntervalIntegral.AbsolutelyContinuousFun
import Mathlib.MeasureTheory.Integral.IntervalIntegral.LebesgueDifferentiationThm
import Mathlib.MeasureTheory.Measure.Haar.InnerProductSpace

/-!
# Integrals of a density and of its derivative along lines

The Stein terms of the control variates have mean 0 by an integration by parts. This file proves
the integration by parts for functions `f` on a finite-dimensional real inner product space `E`,
under a condition on the differences of `f` along lines. The condition allows kinks and excludes
jumps. The kernels of the package are stated on the same spaces `E`.

`HasLineIntegral f f' v` is the condition on the lines parallel to `v`. `integral_test_real` is the
integration by parts on `ℝ`, against a smooth function that vanishes outside a bounded interval.
`HasLineIntegral.isWeakDeriv` extends it to `E` by Fubini's theorem. `IsWeakDeriv.integral_affine`
removes the smooth function by a limit, for which the integrability of `f` and of the integrand is
enough. The density need not be assumed to vanish at infinity.

`Segment.lean` relates the condition to segments between random points, and `Stein.lean` applies
the results to the control variates.

Code: `src/telescopic/control_variates.py`, `docs/theory.md` (Control variates).
-/

namespace Telescopic

open MeasureTheory Set Filter Function
open scoped Topology RealInnerProductSpace

section Real

variable {f f' g : ℝ → ℝ}

theorem ae_hasDerivAt_primitive (hf' : ∀ a b, IntervalIntegrable f' volume a b) (c : ℝ) :
    ∀ᵐ t, HasDerivAt (fun t => c + ∫ s in 0..t, f' s) (f' t) t := by
  have h : LocallyIntegrable f' := fun x => ⟨Ioc (x - 1) (x + 1),
    Ioc_mem_nhds (by linarith) (by linarith), (hf' _ _).1⟩
  filter_upwards [LocallyIntegrable.ae_hasDerivAt_integral h] with t ht
  exact (ht 0).const_add c

theorem absolutelyContinuous_primitive (hf' : ∀ a b, IntervalIntegrable f' volume a b)
    (c a b : ℝ) : AbsolutelyContinuousOnInterval (fun t => c + ∫ s in 0..t, f' s) a b := by
  have hle : min a (min b 0) ≤ max a (max b 0) := (min_le_left _ _).trans (le_max_left _ _)
  have h := (hf' (min a (min b 0))
    (max a (max b 0))).absolutelyContinuousOnInterval_intervalIntegral (c := 0) (by simp)
  have h1 : AbsolutelyContinuousOnInterval (fun _ : ℝ => c) a b :=
    contDiffOn_const.absolutelyContinuousOnInterval
  refine h1.fun_add (h.mono ?_)
  rw [uIcc_of_le hle]
  exact uIcc_subset_Icc (by simp) (by simp)

/-- **Integration by parts on the line.** Let `f'` be integrable on every bounded interval, and let
`f t = c + ∫ s in 0..t, f' s` for almost every `t`. Then the integral of `ψ f' + ψ' f` over `ℝ` is
0 for every continuously differentiable `ψ` that vanishes outside a bounded interval. -/
theorem integral_test_real (hf' : ∀ a b, IntervalIntegrable f' volume a b) {c : ℝ}
    (hf : ∀ᵐ t, f t = c + ∫ s in 0..t, f' s) {ψ : ℝ → ℝ} (hψ : ContDiff ℝ 1 ψ)
    (hψ' : HasCompactSupport ψ) : ∫ t, (ψ t * f' t + deriv ψ t * f t) = 0 := by
  set F : ℝ → ℝ := fun t => c + ∫ s in 0..t, f' s
  obtain ⟨R, hR⟩ := hψ'.isCompact.isBounded.subset_ball 0
  have hR' : ∀ t, R ≤ |t| → ψ t = 0 := fun t ht => image_eq_zero_of_notMem_tsupport fun h =>
    absurd (hR h) (by simpa using ht)
  have h0 : ∀ t, t ∉ Ioc (-R) R → ψ t = 0 ∧ deriv ψ t = 0 := by
    intro t ht
    have hn : t ∉ tsupport ψ := fun h => ht <| by
      have := abs_lt.1 (by simpa using hR h : |t| < R)
      exact ⟨this.1, this.2.le⟩
    exact ⟨image_eq_zero_of_notMem_tsupport hn,
      image_eq_zero_of_notMem_tsupport fun h => hn (tsupport_deriv_subset h)⟩
  calc ∫ t, (ψ t * f' t + deriv ψ t * f t) = ∫ t, (ψ t * f' t + deriv ψ t * F t) :=
        integral_congr_ae (hf.mono fun t ht => by simp only [ht, F])
    _ = ∫ t in (-R)..R, (ψ t * f' t + deriv ψ t * F t) :=
        (intervalIntegral.integral_eq_integral_of_support_subset fun t ht => by
          by_contra h
          simp [h0 t h] at ht).symm
    _ = ∫ t in (-R)..R, (deriv ψ t * F t + ψ t * deriv F t) := by
        refine intervalIntegral.integral_congr_ae ?_
        filter_upwards [ae_hasDerivAt_primitive hf' c] with t ht _
        rw [ht.deriv, add_comm]
    _ = 0 := by
        rw [AbsolutelyContinuousOnInterval.integral_deriv_mul_eq_sub
          hψ.contDiffOn.absolutelyContinuousOnInterval (absolutelyContinuous_primitive hf' c _ _),
          hR' R (le_abs_self R), hR' (-R) (by simpa using le_abs_self R)]
        simp

theorem exp_sub_exp_primitive (hg : ∀ a b, IntervalIntegrable g volume a b) (c t : ℝ) :
    Real.exp (c + ∫ s in 0..t, g s) - Real.exp c =
      ∫ s in 0..t, Real.exp (c + ∫ r in 0..s, g r) * g s := by
  have hac := absolutelyContinuous_primitive hg c 0 t
  obtain ⟨M, hM⟩ := hac.exists_bound
  obtain ⟨K, hK⟩ := (Real.contDiff_exp (n := 1)).contDiffOn.exists_lipschitzOnWith (by decide)
    (convex_Icc (-M) M) isCompact_Icc
  have h := (hK.comp_absolutelyContinuousOnInterval
    (fun s hs => by simpa [abs_le] using hM s hs) hac).integral_deriv_eq_sub
  simp only [comp_apply, intervalIntegral.integral_same, add_zero] at h
  rw [← h]
  refine intervalIntegral.integral_congr_ae ?_
  filter_upwards [ae_hasDerivAt_primitive hg c] with s hs _
  exact ((Real.hasDerivAt_exp _).comp s hs).deriv

theorem ae_sub_eq_of_log {F : ℝ → ℝ} (h0 : 0 < F 0) (hF : ∀ᵐ t, 0 < F t)
    (h : ∀ᵐ t, IntervalIntegrable g volume 0 t ∧
      Real.log (F t) - Real.log (F 0) = ∫ s in 0..t, g s) :
    ∀ᵐ t, F t - F 0 = ∫ s in 0..t, F s * g s := by
  have hgt : ∀ T : ℝ, ∃ t, T < t ∧ IntervalIntegrable g volume 0 t := fun T => by
    have : (ae (volume.restrict (Ioi T))).NeBot := ae_restrict_neBot.2 (by simp)
    obtain ⟨t, ht, ht'⟩ := ((ae_restrict_of_ae (s := Ioi T) h).and
      (ae_restrict_mem measurableSet_Ioi)).exists
    exact ⟨t, ht', ht.1⟩
  have hlt : ∀ T : ℝ, ∃ t, t < T ∧ IntervalIntegrable g volume 0 t := fun T => by
    have : (ae (volume.restrict (Iio T))).NeBot := ae_restrict_neBot.2 (by simp)
    obtain ⟨t, ht, ht'⟩ := ((ae_restrict_of_ae (s := Iio T) h).and
      (ae_restrict_mem measurableSet_Iio)).exists
    exact ⟨t, ht', ht.1⟩
  have hg0 : ∀ b, IntervalIntegrable g volume 0 b := fun b => by
    obtain ⟨t, ht, htg⟩ := hgt (max b 0)
    obtain ⟨u, hu, hug⟩ := hlt (min b 0)
    have hu0 := hu.trans_le (min_le_right _ _)
    have ht0 := (le_max_right b 0).trans_lt ht
    refine (hug.symm.trans htg).mono_set ?_
    rw [uIcc_of_le (hu0.trans ht0).le]
    exact uIcc_subset_Icc ⟨hu0.le, ht0.le⟩
      ⟨(hu.trans_le (min_le_left _ _)).le, ((le_max_left _ _).trans_lt ht).le⟩
  have hexp : ∀ᵐ t, F t = Real.exp (Real.log (F 0) + ∫ s in 0..t, g s) := by
    filter_upwards [hF, h] with t ht ht'
    rw [← ht'.2, add_sub_cancel, Real.exp_log ht]
  filter_upwards [hexp] with t ht
  have := exp_sub_exp_primitive (fun a b => (hg0 a).symm.trans (hg0 b)) (Real.log (F 0)) t
  rw [← ht, Real.exp_log h0] at this
  rw [this]
  refine intervalIntegral.integral_congr_ae ?_
  filter_upwards [hexp] with s hs _
  rw [← hs]

end Real

theorem integrable_line_weight {X : Type*} [MeasurableSpace X] {μ : Measure X} [SFinite μ]
    {F : X → ℝ} (hF : Integrable F μ) {u : X → ℝ} (hu : Measurable u) {w : ℝ → ℝ}
    (hw : Measurable w) (hw' : Integrable w) :
    Integrable (fun p : ℝ × X => w (u p.2 - p.1) * F p.2) (volume.prod μ) := by
  have h1 : AEStronglyMeasurable (fun p : ℝ × X => F p.2) (volume.prod μ) := hF.1.comp_snd
  have h2 : Measurable fun p : ℝ × X => w (u p.2 - p.1) := by fun_prop
  have h3 : ∀ y, ∫ x, ‖w (u y - x) * F y‖ = (∫ t, ‖w t‖) * ‖F y‖ := fun y => by
    simp_rw [norm_mul, integral_mul_const]
    rw [integral_sub_left_eq_self (fun t => ‖w t‖) volume (u y)]
  have h4 : ∀ y, Integrable fun x => w (u y - x) := fun y => hw'.comp_sub_left (u y)
  exact (integrable_prod_iff' (h2.aestronglyMeasurable.mul h1)).2
    ⟨ae_of_all _ fun y => (h4 y).mul_const (F y),
      (hF.norm.const_mul _).congr (ae_of_all _ fun y => (h3 y).symm)⟩

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]
  [MeasurableSpace E] [BorelSpace E]

/-- Along almost every line parallel to `v`, the function `f'` integrates to the differences of
`f`: for almost every `x` in `E` and almost every real `t`, `f (x + t v) - f x` is the integral of
`f' (x + s v)` over `s` from 0 to `t`. For a density `f` and `f' = f g`, where `g` is the reported
derivative of `log f` in the direction `v`, this says that `f` has no jumps along these lines, up
to changes on a set of measure 0, and that `g` is right almost everywhere. Kinks are allowed. Lean
gives an integral that does not converge the value 0. The results below ask for an integrable `f'`,
which excludes this case on almost every line. -/
def HasLineIntegral (f f' : E → ℝ) (v : E) : Prop :=
  ∀ᵐ x, ∀ᵐ t : ℝ, f (x + t • v) - f x = ∫ s in 0..t, f' (x + s • v)

/-- `f'` is the weak derivative of `f` in the direction `v`: the integral of `ψ f' + (∂ᵥψ) f` is 0
for every continuously differentiable `ψ` that vanishes outside a bounded set. -/
def IsWeakDeriv (f f' : E → ℝ) (v : E) : Prop :=
  ∀ ψ : E → ℝ, ContDiff ℝ 1 ψ → HasCompactSupport ψ →
    ∫ x, (ψ x * f' x + fderiv ℝ ψ x v * f x) = 0

variable {f f' F g : E → ℝ} {v : E}

theorem measurePreserving_line (v : E) :
    MeasurePreserving (fun p : ℝ × E => (p.1, p.2 + p.1 • v)) (volume.prod volume)
      (volume.prod volume) :=
  (MeasurePreserving.id volume).skew_product (g := fun t x => x + t • v) (by fun_prop)
    (ae_of_all _ fun t => map_add_right_eq_self volume (t • v))

theorem ae_ae_line {p : E → Prop} (h : ∀ᵐ x, p x) (v : E) :
    ∀ᵐ x, ∀ᵐ t : ℝ, p (x + t • v) :=
  Measure.ae_ae_of_ae_prod (((measurePreserving_line v).quasiMeasurePreserving.snd.comp
    Measure.measurePreserving_swap.quasiMeasurePreserving).ae h)

/-- The condition as a check of lines states it. If for almost every `x` the difference
`f (x + b v) - f (x + a v)` is the integral of `f' (x + s v)` over `s` from `a` to `b` for all
`a < b`, then `HasLineIntegral f f' v` holds. -/
theorem hasLineIntegral_of_forall (h : ∀ᵐ x, ∀ a b : ℝ, a < b →
    f (x + b • v) - f (x + a • v) = ∫ s in a..b, f' (x + s • v)) : HasLineIntegral f f' v := by
  refine h.mono fun x hx => ae_of_all _ fun t => ?_
  rcases lt_trichotomy t 0 with ht | rfl | ht
  · rw [intervalIntegral.integral_symm, ← hx t 0 ht]
    simp
  · simp
  · simpa using hx 0 t ht

/-- **The condition stated for the log-density.** Let `f` be positive almost everywhere. Suppose
that for almost every `x` and almost every real `t` the function `g (x + s v)` of `s` is integrable
from 0 to `t`, and its integral is `log f (x + t v) - log f x`. Then `f g` integrates to the
differences of `f` along almost every line parallel to `v`. -/
theorem hasLineIntegral_of_log (hpos : ∀ᵐ x, 0 < f x) (h : ∀ᵐ x, ∀ᵐ t : ℝ,
      IntervalIntegrable (fun s : ℝ => g (x + s • v)) volume 0 t ∧
      Real.log (f (x + t • v)) - Real.log (f x) = ∫ s in 0..t, g (x + s • v)) :
    HasLineIntegral f (fun x => f x * g x) v := by
  filter_upwards [hpos, ae_ae_line hpos v, h] with x hx hx' hx''
  simpa using ae_sub_eq_of_log (F := fun t => f (x + t • v)) (by simpa using hx) hx'
    (by simpa using hx'')

theorem ae_integrable_line (hF : Integrable F) (hv : v ≠ 0) :
    ∀ᵐ x, Integrable fun t : ℝ => F (x + t • v) := by
  obtain ⟨ℓ, hℓ⟩ := SeparatingDual.exists_eq_one (R := ℝ) hv
  have h := ((measurePreserving_line v).integrable_comp_of_integrable
    (integrable_line_weight hF ℓ.measurable
      (w := fun t => Real.exp (-1 * t ^ 2)) (by fun_prop)
      (integrable_exp_neg_mul_sq one_pos))).prod_left_ae
  filter_upwards [h] with x hx
  simpa [hℓ, integrable_const_mul_iff (Real.exp_ne_zero _).isUnit] using hx

theorem integral_eq_zero_of_line (hF : Integrable F) (hv : v ≠ 0)
    (h : ∀ᵐ x, (Integrable fun t : ℝ => F (x + t • v)) → ∫ t : ℝ, F (x + t • v) = 0) :
    ∫ x, F x = 0 := by
  obtain ⟨ℓ, hℓ⟩ := SeparatingDual.exists_eq_one (R := ℝ) hv
  have hK := integrable_line_weight hF ℓ.measurable
      (w := fun t => Real.exp (-1 * t ^ 2)) (by fun_prop)
    (integrable_exp_neg_mul_sq one_pos)
  have hS := measurePreserving_line v
  have h1 : ∫ p, Real.exp (-1 * (ℓ p.2 - p.1) ^ 2) * F p.2 ∂(volume.prod volume) = 0 := by
    have hH : Integrable (fun p : ℝ × E => Real.exp (-1 * (ℓ (p.2 + p.1 • v) - p.1) ^ 2) *
        F (p.2 + p.1 • v)) (volume.prod volume) := hS.integrable_comp_of_integrable hK
    rw [← hS.map_eq, integral_map hS.aemeasurable (hS.map_eq.symm ▸ hK.1), integral_prod_symm _ hH]
    refine integral_eq_zero_of_ae ?_
    filter_upwards [h, ae_integrable_line hF hv] with x hx hx'
    simp [hℓ, integral_const_mul, hx hx']
  rw [integral_prod_symm _ hK] at h1
  simp_rw [integral_mul_const, integral_sub_left_eq_self (fun t => Real.exp (-1 * t ^ 2)) volume,
    integral_const_mul, integral_gaussian] at h1
  exact (mul_eq_zero.1 h1).resolve_left (by positivity)

/-- If `f` and `f'` are integrable over `E`, `v` is not 0, and `f'` integrates to the differences
of `f` along almost every line parallel to `v`, then `f'` is the weak derivative of `f` in the
direction `v`. The proof applies `integral_test_real` on almost every line and integrates over the
lines. -/
theorem HasLineIntegral.isWeakDeriv (h : HasLineIntegral f f' v) (hv : v ≠ 0) (hf : Integrable f)
    (hf' : Integrable f') : IsWeakDeriv f f' v := by
  intro ψ hψ hψ'
  obtain ⟨C, hC⟩ := hψ'.exists_bound_of_continuous hψ.continuous
  have hd : Continuous fun x => fderiv ℝ ψ x v := (hψ.continuous_fderiv one_ne_zero).clm_apply
    continuous_const
  obtain ⟨D, hD⟩ := (hψ'.fderiv_apply (𝕜 := ℝ) v).exists_bound_of_continuous hd
  refine integral_eq_zero_of_line
    ((hf'.bdd_mul hψ.continuous.aestronglyMeasurable (ae_of_all _ hC)).add
      (hf.bdd_mul hd.aestronglyMeasurable (ae_of_all _ hD))) hv ?_
  filter_upwards [h, ae_integrable_line hf' hv] with x hx hx' _
  have hline : ∀ t : ℝ, HasDerivAt (fun t : ℝ => x + t • v) v t := fun t => by
    simpa using ((hasDerivAt_id t).smul_const v).const_add x
  have hderiv : ∀ t : ℝ, deriv (fun t : ℝ => ψ (x + t • v)) t = fderiv ℝ ψ (x + t • v) v :=
    fun t => ((hψ.differentiable one_ne_zero _).hasFDerivAt.comp_hasDerivAt t (hline t)).deriv
  have hcl : Topology.IsClosedEmbedding fun t : ℝ => x + t • v :=
    (Homeomorph.addLeft x).isClosedEmbedding.comp (isClosedEmbedding_smul_left hv)
  have := integral_test_real (fun a b => hx'.intervalIntegrable) (c := f x)
    (f := fun t => f (x + t • v)) (hx.mono fun t ht => by rw [← ht]; ring)
    (ψ := fun t => ψ (x + t • v)) (hψ.comp (by fun_prop)) (hψ'.comp_isClosedEmbedding hcl)
  simpa only [hderiv] using this

/-- **Integration by parts without a boundary term.** Let `f'` be the weak derivative of `f` in the
direction `v`, `ℓ` a linear function and `a` a real number. If `f` and `(ℓ + a) f'` are integrable,
then the integral of `(ℓ + a) f' + ℓ(v) f` is 0. With `ℓ = 0` and `a = 1` the integral of `f'` is
0. With `a = 0` and `ℓ` the coordinate `x_j` along `v = e_j`, the integral of `x_j f' + f` is 0.
The theorem asks for no decay of `f` at infinity and no integrability of `ℓ f`. The proof takes `ψ`
equal to `ℓ + a` times a smooth function that is 1 on a ball and 0 outside a larger one, and lets
the balls grow. -/
theorem IsWeakDeriv.integral_affine (h : IsWeakDeriv f f' v) (hf : Integrable f) (ℓ : E →L[ℝ] ℝ)
    (a : ℝ) (hf' : Integrable fun x => (ℓ x + a) * f' x) :
    ∫ x, ((ℓ x + a) * f' x + ℓ v * f x) = 0 := by
  let χ : ContDiffBump (0 : E) := ⟨1, 2, one_pos, one_lt_two⟩
  have hχ : ContDiff ℝ 1 χ := χ.contDiff
  have hD : Continuous fun x => fderiv ℝ χ x v :=
    (hχ.continuous_fderiv one_ne_zero).clm_apply continuous_const
  have hDs := χ.hasCompactSupport.fderiv_apply (𝕜 := ℝ) v
  obtain ⟨M, hM⟩ := hDs.exists_bound_of_continuous hD
  obtain ⟨N, hN⟩ := (hDs.mul_left (f := ℓ)).exists_bound_of_continuous (ℓ.continuous.mul hD)
  let c : ℕ → ℝ := fun n => 1 / ((n : ℝ) + 1)
  have hc : Tendsto c atTop (𝓝 0) := tendsto_one_div_add_atTop_nhds_zero_nat
  have hc0 : ∀ n, 0 < c n := fun n => by positivity
  have hc1 : ∀ n, c n ≤ 1 := fun n => (div_le_one (by positivity)).2 (by simp)
  have hcx : ∀ x : E, Tendsto (fun n => c n • x) atTop (𝓝 0) := fun x => by
    simpa using hc.smul_const x
  have key : ∀ n, ∫ x, (χ (c n • x) * ((ℓ x + a) * f' x + ℓ v * f x) +
      (ℓ (c n • x) * fderiv ℝ χ (c n • x) v + c n * a * fderiv ℝ χ (c n • x) v) * f x) = 0 := by
    intro n
    have hψ : ContDiff ℝ 1 fun x => χ (c n • x) * (ℓ x + a) := by fun_prop
    rw [← h _ hψ ((χ.hasCompactSupport.comp_smul (hc0 n).ne').mul_right)]
    refine integral_congr_ae (ae_of_all _ fun x => ?_)
    have h1 : HasFDerivAt (fun x => χ (c n • x)) (c n • fderiv ℝ χ (c n • x)) x :=
      ((hχ.differentiable one_ne_zero _).hasFDerivAt.comp x
        ((hasFDerivAt_id x).const_smul (c n))).congr_fderiv (by ext; simp)
    have h2 := (h1.fun_mul (ℓ.hasFDerivAt.add_const a)).fderiv
    simp only [h2, add_apply, smul_apply, smul_eq_mul, map_smul]
    ring
  have hlim := tendsto_integral_of_dominated_convergence (μ := volume)
    (f := fun x => (ℓ x + a) * f' x + ℓ v * f x)
    (F := fun n x => χ (c n • x) * ((ℓ x + a) * f' x + ℓ v * f x) +
      (ℓ (c n • x) * fderiv ℝ χ (c n • x) v + c n * a * fderiv ℝ χ (c n • x) v) * f x)
    (fun x => ‖(ℓ x + a) * f' x + ℓ v * f x‖ + (N + |a| * M) * ‖f x‖) ?_ ?_ ?_ ?_
  · simp_rw [key] at hlim
    exact (tendsto_nhds_unique hlim tendsto_const_nhds)
  · intro n
    have hcn : Continuous fun x : E => c n • x := by fun_prop
    exact ((hχ.continuous.comp hcn).aestronglyMeasurable.mul (hf'.1.add (hf.1.const_mul _))).add
      ((((ℓ.continuous.comp hcn).mul (hD.comp hcn)).add
        (continuous_const.mul (hD.comp hcn))).aestronglyMeasurable.mul hf.1)
  · exact (hf'.add (hf.const_mul _)).norm.add (hf.norm.const_mul _)
  · refine fun n => ae_of_all _ fun x => (norm_add_le _ _).trans (add_le_add ?_ ?_)
    · rw [norm_mul, Real.norm_of_nonneg χ.nonneg]
      exact mul_le_of_le_one_left (norm_nonneg _) χ.le_one
    · rw [norm_mul]
      refine mul_le_mul_of_nonneg_right ((norm_add_le _ _).trans (add_le_add (hN _) ?_))
        (norm_nonneg _)
      rw [norm_mul, norm_mul, Real.norm_of_nonneg (hc0 n).le]
      exact mul_le_mul (mul_le_of_le_one_left (abs_nonneg _) (hc1 n)) (hM _) (norm_nonneg _)
        (abs_nonneg _)
  · refine ae_of_all _ fun x => ?_
    have h1 := (hχ.continuous.tendsto 0).comp (hcx x)
    have h2 := (hD.tendsto 0).comp (hcx x)
    have h3 := (ℓ.continuous.tendsto 0).comp (hcx x)
    have h4 : χ (0 : E) = 1 := χ.one_of_mem_closedBall (by simp [χ])
    rw [h4] at h1
    simpa using (h1.mul_const _).add (((h3.mul h2).add ((hc.mul_const a).mul h2)).mul_const (f x))

end Telescopic
