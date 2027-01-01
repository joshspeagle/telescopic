import Telescopic.Control.Estimate
import Mathlib.Analysis.SpecialFunctions.ImproperIntegrals
import Mathlib.MeasureTheory.Integral.DivergenceTheorem
import Mathlib.MeasureTheory.Integral.Pi

/-!
# An example with kinks

The density on `ℝ ^ d` whose coordinates are independent with the density `exp(-|x|) / 2` has a
kink wherever a coordinate is 0. Its reported gradient has the coordinates `-1` and `1`. The file
shows that all conditions on the density and on the Stein terms hold. `ExampleRun.lean` runs a
chain on this density.
-/

namespace Telescopic.Example

open MeasureTheory ProbabilityTheory Set
open scoped ENNReal RealInnerProductSpace

variable {ι : Type*} [Fintype ι]

/-- The product over the coordinates `j` of `exp(-|u_j|) / 2`. -/
noncomputable def laplace (u : EuclideanSpace ℝ ι) : ℝ := ∏ j, Real.exp (-|u j|) / 2

/-- The reported gradient of `log laplace`: the coordinate `j` is `-u_j / |u_j|`, which Lean takes
to be 0 at `u_j = 0`, where the derivative does not exist. -/
noncomputable def laplaceGrad (u : EuclideanSpace ℝ ι) : EuclideanSpace ℝ ι :=
  WithLp.toLp 2 fun j => -(u j / |u j|)

theorem integrable_exp_neg_mul_abs {c : ℝ} (hc : 0 < c) :
    Integrable fun x : ℝ => Real.exp (-c * |x|) := by
  have h1 : IntegrableOn (fun x : ℝ => Real.exp (-c * |x|)) (Ioi 0) :=
    (exp_neg_integrableOn_Ioi 0 hc).congr_fun (fun x hx => by
      simp only [abs_of_pos (mem_Ioi.1 hx)]) measurableSet_Ioi
  have h2 : IntegrableOn (fun x : ℝ => Real.exp (-c * |x|)) (Iic 0) := by
    refine (integrableOn_exp_mul_Iic hc 0).congr_fun (fun x hx => ?_) measurableSet_Iic
    simp only [abs_of_nonpos (mem_Iic.1 hx), mul_neg, neg_mul, neg_neg]
  rw [← integrableOn_univ, ← Iic_union_Ioi (a := (0 : ℝ))]
  exact h2.union h1

theorem integral_exp_neg_abs : ∫ x : ℝ, Real.exp (-|x|) / 2 = 1 := by
  rw [integral_div, integral_comp_abs (f := fun x => Real.exp (-x)), integral_exp_neg_Ioi_zero]
  simp

theorem integrable_prod_eval {g : ℝ → ℝ} (hg : Integrable g) :
    Integrable fun u : EuclideanSpace ℝ ι => ∏ j, g (u j) := by
  have h : Integrable (fun x : ι → ℝ => ∏ j, g (x j)) (Measure.pi fun _ => volume) :=
    Integrable.fintype_prod fun _ => hg
  have h' := (PiLp.volume_preserving_ofLp ι).integrable_comp_of_integrable h
  exact h'

theorem laplace_pos (u : EuclideanSpace ℝ ι) : 0 < laplace u :=
  Finset.prod_pos fun _ _ => by positivity

theorem integrable_laplace : Integrable (laplace : EuclideanSpace ℝ ι → ℝ) :=
  integrable_prod_eval (g := fun x => Real.exp (-|x|) / 2)
    (by simpa using (integrable_exp_neg_mul_abs one_pos).div_const 2)

theorem integral_laplace : ∫ u : EuclideanSpace ℝ ι, laplace u = 1 := by
  have h := (PiLp.volume_preserving_ofLp ι).integral_comp
    (MeasurableEquiv.toLp 2 (ι → ℝ)).symm.measurableEmbedding
    fun x => ∏ j, Real.exp (-|x j|) / 2
  refine h.trans ?_
  rw [integral_fintype_prod_volume_eq_prod (fun _ x => Real.exp (-|x|) / 2)]
  simp [integral_exp_neg_abs]

instance : IsProbabilityMeasure (realDensity (laplace : EuclideanSpace ℝ ι → ℝ)) := ⟨by
  rw [realDensity, withDensity_apply _ .univ, setLIntegral_univ,
    ← ofReal_integral_eq_lintegral_ofReal integrable_laplace
      (ae_of_all _ fun u => (laplace_pos u).le), integral_laplace, ENNReal.ofReal_one]⟩

theorem abs_div_abs_le (x : ℝ) : |x / abs x| ≤ 1 := by
  rw [abs_div, abs_abs]
  exact div_self_le_one _

theorem hasDerivAt_abs_div {x : ℝ} (hx : x ≠ 0) : HasDerivAt (fun x : ℝ => |x|) (x / |x|) x := by
  rcases lt_or_gt_of_ne hx with h | h
  · rw [abs_of_neg h, div_neg, div_self hx]
    exact (hasDerivAt_neg x).congr_of_eventuallyEq
      ((eventually_lt_nhds h).mono fun y hy => abs_of_neg hy)
  · rw [abs_of_pos h, div_self hx]
    exact (hasDerivAt_id x).congr_of_eventuallyEq
      ((eventually_gt_nhds h).mono fun y hy => abs_of_pos hy)

theorem integral_segment_abs (a w : ℝ) :
    IntervalIntegrable (fun s : ℝ => -((a + s * w) / |a + s * w|) * w) volume 0 1 ∧
      ∫ s in (0 : ℝ)..1, -((a + s * w) / |a + s * w|) * w = |a| - |a + w| := by
  have hi : IntervalIntegrable (fun s : ℝ => -((a + s * w) / |a + s * w|) * w) volume 0 1 := by
    have hm : Measurable fun s : ℝ => -((a + s * w) / |a + s * w|) * w := by fun_prop
    refine (intervalIntegrable_const (c := |w|)).mono_fun hm.aestronglyMeasurable
      (ae_of_all _ fun s => ?_)
    beta_reduce
    rw [norm_mul, norm_neg, Real.norm_eq_abs, Real.norm_eq_abs, Real.norm_eq_abs, abs_abs]
    exact mul_le_of_le_one_left (abs_nonneg _) (abs_div_abs_le _)
  refine ⟨hi, ?_⟩
  have h := integral_eq_of_hasDerivAt_off_countable (fun s : ℝ => -|a + s * w|) _
    (a := 0) (b := 1) (s := {-a / w}) (countable_singleton _) (by fun_prop) (fun s hs => ?_) hi
  · rw [h, one_mul, zero_mul, add_zero]
    ring
  · rcases eq_or_ne w 0 with rfl | hw
    · simpa using hasDerivAt_const s (-|a|)
    · have hne : a + s * w ≠ 0 := fun h0 => hs.2 (by
        rw [mem_singleton_iff, eq_div_iff hw]
        linarith)
      have h1 : HasDerivAt (fun s : ℝ => a + s * w) w s := by
        simpa using ((hasDerivAt_id s).mul_const w).const_add a
      have h2 := hasDerivAt_abs_div hne
      exact ((h2.comp s h1).neg).congr_deriv (neg_mul _ _).symm

/-- Every segment satisfies the condition. For all points `x` and `y` the reported gradient
integrates to the difference of the log-density, also across the kinks. -/
theorem segmentIntegral_laplace (x y : EuclideanSpace ℝ ι) :
    SegmentIntegral laplace laplaceGrad x y := by
  have hinner : ∀ s : ℝ, ⟪laplaceGrad (x + s • (y - x)), y - x⟫ =
      ∑ j, -((x j + s * (y j - x j)) / |x j + s * (y j - x j)|) * (y j - x j) := fun s => by
    simp [PiLp.inner_apply, laplaceGrad, mul_comm]
  have hlog : ∀ u : EuclideanSpace ℝ ι, Real.log (laplace u) = ∑ j, (-|u j| - Real.log 2) :=
    fun u => by
      rw [laplace, Real.log_prod fun _ _ => by positivity]
      exact Finset.sum_congr rfl fun j _ => by
        rw [Real.log_div (Real.exp_ne_zero _) two_ne_zero, Real.log_exp]
  have h := fun j => integral_segment_abs (x j) (y j - x j)
  simp only [SegmentIntegral, hinner]
  refine ⟨(IntervalIntegrable.sum Finset.univ fun j _ => (h j).1).congr fun s _ => by
    simp only [Finset.sum_apply], ?_⟩
  rw [intervalIntegral.integral_finsetSum fun j _ => (h j).1, hlog, hlog,
    ← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [(h j).2, add_sub_cancel]
  ring

omit [Fintype ι] in
theorem measurable_steinTerms_laplace :
    Measurable (steinTerms (laplaceGrad : EuclideanSpace ℝ ι → EuclideanSpace ℝ ι)) := by
  have hm : Measurable (laplaceGrad : EuclideanSpace ℝ ι → EuclideanSpace ℝ ι) := by
    unfold laplaceGrad
    fun_prop
  refine measurable_pi_iff.2 fun i => ?_
  rcases i with j | j <;> simp only [steinTerms, Sum.elim_inl, Sum.elim_inr] <;> fun_prop

/-- The Stein terms have finite moments of every order under this density. -/
theorem memLp_steinTerms_laplace {n : ℕ} (hn : n ≠ 0) :
    MemLp (steinTerms laplaceGrad) n (realDensity (laplace : EuclideanSpace ℝ ι → ℝ)) := by
  have hbound : MemLp (fun u : EuclideanSpace ℝ ι => 1 + ∑ j, |u j|) n (realDensity laplace) := by
    rw [← integrable_norm_rpow_iff (Measurable.aestronglyMeasurable (by fun_prop))
      (Nat.cast_ne_zero.2 hn) (ENNReal.natCast_ne_top n),
      integrable_realDensity_iff integrable_laplace (ae_of_all _ fun u => (laplace_pos u).le)]
    refine ((integrable_prod_eval (integrable_exp_neg_mul_abs one_half_pos)).const_mul
      ((2 * n : ℝ) ^ n)).mono' (integrable_laplace.1.mul
        (Measurable.aestronglyMeasurable (by fun_prop))) (ae_of_all _ fun u => ?_)
    set T := ∑ j, |u j|
    have hT : 0 ≤ T := Finset.sum_nonneg fun _ _ => abs_nonneg _
    have h1 : laplace u ≤ Real.exp (-T) := by
      rw [← Finset.sum_neg_distrib, Real.exp_sum]
      exact Finset.prod_le_prod₀ (fun _ _ => by positivity) fun j _ =>
        half_le_self (Real.exp_pos _).le
    have hn' : (1 : ℝ) ≤ n := Nat.one_le_cast.2 (Nat.one_le_iff_ne_zero.2 hn)
    have h2 : ∏ j, Real.exp (-(1 / 2) * |u j|) = Real.exp (-T) * Real.exp (T / (2 * n)) ^ n := by
      rw [← Real.exp_sum, ← Finset.mul_sum, ← Real.exp_natCast_mul, ← Real.exp_add]
      congr 1
      field_simp
      ring
    have h3 : 1 + T ≤ 2 * n * Real.exp (T / (2 * n)) := by
      have h4 := mul_le_mul_of_nonneg_left (Real.add_one_le_exp (T / (2 * n)))
        (by positivity : (0 : ℝ) ≤ 2 * n)
      rw [mul_add, mul_div_cancel₀ _ (by positivity)] at h4
      linarith
    rw [ENNReal.toReal_natCast, Real.rpow_natCast, Real.norm_of_nonneg (by positivity : 0 ≤ 1 + T),
      Real.norm_of_nonneg (mul_nonneg (laplace_pos u).le (by positivity)), h2]
    calc laplace u * (1 + T) ^ n ≤ Real.exp (-T) * (2 * n * Real.exp (T / (2 * n))) ^ n := by gcongr
      _ = _ := by ring
  refine hbound.mono measurable_steinTerms_laplace.aestronglyMeasurable (ae_of_all _ fun u => ?_)
  · have hT : ∀ j, |u j| ≤ ∑ j, |u j| := fun j =>
      Finset.single_le_sum (f := fun j => |u j|) (fun _ _ => abs_nonneg _) (Finset.mem_univ j)
    have hT0 : 0 ≤ ∑ j, |u j| := Finset.sum_nonneg fun _ _ => abs_nonneg _
    rw [Real.norm_of_nonneg (by positivity)]
    refine (pi_norm_le_iff_of_nonneg (by positivity)).2 fun i => ?_
    have hG : ∀ j, |laplaceGrad u j| ≤ 1 := fun j => by
      simpa [laplaceGrad] using abs_div_abs_le (u j)
    rcases i with j | j
    · exact (hG j).trans (by linarith)
    · refine (abs_add_le _ _).trans ?_
      rw [abs_mul, abs_one]
      linarith [mul_le_of_le_one_right (abs_nonneg (u j)) (hG j), hT j]

theorem integrable_steinTerms_laplace :
    Integrable (steinTerms laplaceGrad) (realDensity (laplace : EuclideanSpace ℝ ι → ℝ)) :=
  (memLp_steinTerms_laplace (ι := ι) one_ne_zero).integrable (by simp)

/-- The product of the density and the coordinate `j` of the reported gradient is the weak
derivative of the density along the coordinate `j`. -/
theorem isWeakDeriv_laplace [DecidableEq ι] (j : ι) : IsWeakDeriv (laplace : EuclideanSpace ℝ ι → ℝ)
    (fun u => laplace u * laplaceGrad u j) (EuclideanSpace.single j 1) :=
  isWeakDeriv_of_segments_ae .rfl integrable_laplace (ae_of_all _ laplace_pos)
    (ae_of_all _ fun p => segmentIntegral_laplace p.1 p.2)
    integrable_steinTerms_laplace j

/-- The Stein terms have mean 0 under this density. -/
theorem integral_steinTerms_laplace :
    ∫ u : EuclideanSpace ℝ ι, steinTerms laplaceGrad u ∂realDensity laplace = 0 := by
  classical
  exact integral_steinTerms integrable_laplace (ae_of_all _ fun u => (laplace_pos u).le)
    isWeakDeriv_laplace integrable_steinTerms_laplace

end Telescopic.Example
