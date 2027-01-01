import Telescopic.Convergence.Automatic
import Telescopic.Convergence.Example

/-!
# Examples for HMC, mixtures and warps

HMC with two leapfrog steps on a Gaussian has a step size at which every trajectory from a point
ends at the same point, whatever the momentum. The first example shows that it still converges from
every point. The others run HMC on the uniform law of an interval, a mixture through the warp `exp`,
and HMC beside a kernel that only changes the sign of the state.
-/

namespace Telescopic.Example

open MeasureTheory ProbabilityTheory Set Filter
open scoped ENNReal NNReal Topology RealInnerProductSpace

/-- A pair of a run with the kernel `P`, the coupling `Q`, the start `π₀` and the lag `L` exists for
which `RunConverges` holds with the target `π`. -/
def SomeRunConverges {E : Type*} [MeasurableSpace E] [MeasurableEq E] (P : Kernel E E)
    (Q : Kernel (E × E) (E × E)) (π₀ π : Measure E) (L : ℕ) : Prop :=
  ∃ μ : Measure (ℕ → E × E), IsReplicate P Q π₀ L μ (fun t ω => ω t) ∧
    RunConverges P π₀ π L μ fun t ω => ω t

theorem someRunConverges {E : Type*} [MeasurableSpace E] [MeasurableEq E] {P : Kernel E E}
    [IsMarkovKernel P] {Q : Kernel (E × E) (E × E)} (hQ : Couples P Q) {π₀ π : Measure E}
    [IsProbabilityMeasure π₀] {L : ℕ} (h : ∀ μ : Measure (ℕ → E × E),
      IsReplicate P Q π₀ L μ (fun t ω => ω t) → RunConverges P π₀ π L μ fun t ω => ω t) :
    SomeRunConverges P Q π₀ π L := by
  have := hQ.isMarkovKernel
  obtain ⟨μ, hW, -⟩ := exists_isReplicate P Q π₀ L
  exact ⟨μ, hW, h μ hW⟩

/-! ### A step size at which trajectories are deterministic -/

theorem bell_curvature {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] (x y : E) :
    -‖x‖ ^ 2 / 2 + ⟪-x, y - x⟫ - 1 / 2 * ‖y - x‖ ^ 2 ≤ -‖y‖ ^ 2 / 2 := by
  rw [norm_sub_sq_real, inner_neg_left, inner_sub_right, real_inner_self_eq_norm_sq,
    real_inner_comm x y]
  linarith

theorem resonance (x p : ℝ) :
    ((leap (√2 • ContinuousLinearMap.id ℝ ℝ) (√2 • fun y : ℝ => -y))^[2] (x, p)).1 = -x := by
  have h2 : √2 * √2 = (2 : ℝ) := Real.mul_self_sqrt (by norm_num)
  simp [leap, Function.iterate_succ]
  linear_combination (x / 2 * √2 * √2 - x - p * √2) * h2

theorem coin_false : coin {false} ≠ 0 := by simp [coin_singleton]

/-- **HMC from a point, with trajectories that all end at one point.** The target is the standard
Gaussian on `ℝ`, with its gradient `-y`. A trajectory has two leapfrog steps of size `√2`. Each step
of the kernel is a trajectory or a standard Gaussian random walk, with probability 1 / 2 each.

* From every `x` and for every momentum, the trajectory ends at `-x`.
* So the condition of `runConverges_hmc_of_end` on the first trajectory fails from every point `x₀`.
* For every point `x₀` and every lag `L ≥ 1` there is a replicate that starts at `x₀` and for which
  `RunConverges` holds, by `runConverges_hmc_of_curvature`. -/
theorem exists_hmc_resonance (x₀ : ℝ) {L : ℕ} (hL : 1 ≤ L) :
    (∀ x p : ℝ,
      ((leap (√2 • ContinuousLinearMap.id ℝ ℝ) (√2 • fun y : ℝ => -y))^[2] (x, p)).1 = -x) ∧
    (¬ ∀ s : Set ℝ, MeasurableSet s → volume s = 0 →
      ∀ᵐ x ∂Measure.dirac x₀, ∀ᵐ ε ∂Measure.dirac √2, stdGaussian ℝ
        {p | ((leap (ε • .id ℝ ℝ) (ε • fun y : ℝ => -y))^[2] (x, p)).1 ∈ s} = 0) ∧
    SomeRunConverges (hmc (.id ℝ ℝ) (fun y => -y) bell 2 (ContinuousLinearEquiv.refl ℝ ℝ)
        (Measure.dirac √2) coin)
      (coupledHmc (.id ℝ ℝ) (fun y => -y) bell 2 (.refl ℝ ℝ) (Measure.dirac √2) coin)
      (Measure.dirac x₀) (stdGaussian ℝ) L := by
  refine ⟨resonance, fun h => ?_, ?_⟩
  · have h1 := h {-x₀} (measurableSet_singleton _) (by simp)
    rw [ae_dirac_eq, ae_dirac_eq] at h1
    simp only [Filter.eventually_pure] at h1
    simp only [resonance, mem_singleton_iff, ofPred_true, measure_univ] at h1
    exact one_ne_zero h1
  · have := isMarkovKernel_hmc (.id ℝ ℝ) (fun y : ℝ => -y) 2 measurable_bell measurable_neg
      (ContinuousLinearEquiv.refl ℝ ℝ : ℝ →L[ℝ] ℝ) (Measure.dirac √2) coin
    refine someRunConverges (couples_hmc _ _ 2 measurable_bell measurable_neg _ _ _) fun μ hW => ?_
    rw [← normalized_bell]
    exact runConverges_hmc_of_curvature (ℓ := fun x => -‖x‖ ^ 2 / 2) (G := fun x => -x) (M := 1)
      (ContinuousLinearEquiv.refl ℝ ℝ) _ 2 _ _ (by fun_prop) lintegral_bell.2 zero_le_one
      bell_curvature measurable_neg coin_false hW hL

/-! ### A density on an interval -/

/-- **HMC on the uniform law of `[0, 1]`, from a point.** The density is 1 on `[0, 1]` and 0
elsewhere. The function `g` is any measurable one, the number `n` of leapfrog steps is arbitrary,
and the step size has any law `ν`. Half of the steps on average are standard Gaussian random walks.
For every point `x₀` of `[0, 1]` and every lag `L ≥ 1` there is a replicate that starts at `x₀` and
for which `RunConverges` holds, by `runConverges_hmc_of_balls`. -/
theorem exists_hmc_uniform {g : ℝ → ℝ} (hg : Measurable g) (n : ℕ) (ν : Measure ℝ)
    [IsProbabilityMeasure ν] {x₀ : ℝ} (hx₀ : x₀ ∈ Icc (0 : ℝ) 1) {L : ℕ} (hL : 1 ≤ L) :
    SomeRunConverges (hmc (.id ℝ ℝ) g ((Icc 0 1).indicator 1) n (ContinuousLinearEquiv.refl ℝ ℝ)
        ν coin)
      (coupledHmc (.id ℝ ℝ) g ((Icc 0 1).indicator 1) n (.refl ℝ ℝ) ν coin)
      (Measure.dirac x₀) (volume.restrict (Icc 0 1)) L := by
  have hf : Measurable ((Icc (0 : ℝ) 1).indicator (1 : ℝ → ℝ≥0∞)) :=
    measurable_one.indicator measurableSet_Icc
  have hint : ∫⁻ x, (Icc (0 : ℝ) 1).indicator (1 : ℝ → ℝ≥0∞) x = 1 := by
    rw [lintegral_indicator_one measurableSet_Icc]
    simp
  have := isMarkovKernel_hmc (.id ℝ ℝ) g n hf hg
    (ContinuousLinearEquiv.refl ℝ ℝ : ℝ →L[ℝ] ℝ) ν coin
  refine someRunConverges (couples_hmc _ _ n hf hg _ _ _) fun μ hW => ?_
  rw [← withDensity_indicator_one measurableSet_Icc, ← normalized_eq hint]
  refine runConverges_hmc_of_balls (ContinuousLinearEquiv.refl ℝ ℝ) _ n ν coin hf (fun x => ?_)
    (by simp [hint]) (by simp [hint]) hg coin_false (r := 1 / 2) (D := 1 / 2) one_half_pos
    (κ := 1) one_ne_zero
    (fun x hx => ⟨1 / 2, ?_, fun y hy => ?_⟩) ?_ hW hL
  · by_cases hx : x ∈ Icc (0 : ℝ) 1 <;> simp [indicator, hx]
  · have hx' := mem_of_indicator_ne_zero hx
    rw [Real.norm_eq_abs, abs_le]
    constructor <;> linarith [hx'.1, hx'.2]
  · rw [Real.norm_eq_abs, abs_le] at hy
    have hy' : y ∈ Icc (0 : ℝ) 1 := ⟨by linarith, by linarith⟩
    rw [indicator_of_mem hy', one_mul]
    exact indicator_le_self' (fun _ _ => zero_le) x |>.trans (by simp)
  · rw [ae_dirac_eq, Filter.eventually_pure, indicator_of_mem hx₀]
    exact one_ne_zero

/-! ### A mixture through a warp -/

/-- The exponential density: `exp(-x)` for `x > 0`, and 0 elsewhere. -/
noncomputable def expDensity : ℝ → ℝ≥0∞ :=
  (Ioi 0).indicator fun x => ENNReal.ofReal (Real.exp (-x))

/-- The density of `u = log x` when `x` has the density `expDensity`: `exp(u - exp(u))`. -/
noncomputable def logDensity (u : ℝ) : ℝ≥0∞ := ENNReal.ofReal (Real.exp (u - Real.exp u))

@[fun_prop]
theorem measurable_logDensity : Measurable logDensity := by unfold logDensity; fun_prop

theorem lintegral_expDensity : ∫⁻ x, expDensity x = 1 := by
  rw [expDensity, lintegral_indicator measurableSet_Ioi, ← ofReal_integral_eq_lintegral_ofReal
    (by simpa [IntegrableOn] using exp_neg_integrableOn_Ioi 0 one_pos)
    (ae_of_all _ fun x => (Real.exp_pos _).le), integral_exp_neg_Ioi_zero, ENNReal.ofReal_one]

instance : IsProbabilityMeasure
    ((volume : Measure ℝ).withDensity fun u => (gaussianWeight u : ℝ≥0∞)) := by
  rw [← stdGaussian_eq_withDensity]; infer_instance

/-- The two components with probability 1 / 2 each. -/
noncomputable def fairPair : Measure (Unit ⊕ Unit) :=
  (1 / 2 : ℝ≥0∞) • Measure.dirac (.inl ()) + (1 / 2 : ℝ≥0∞) • Measure.dirac (.inr ())

instance : IsProbabilityMeasure fairPair := ⟨by simp [fairPair, ENNReal.inv_two_add_inv_two]⟩

/-- **A mixture through a warp, from a point.** The target is the exponential law on `x > 0`, and
the warp is `x = exp(u)`. In the coordinate `u` the density is `logDensity`. Each step is, with
probability 1 / 2 each, one of MALA with the step size 1 and the gradient `1 - exp(u)`, or one that
proposes `u` from the standard Gaussian. For every point `x₀ > 0` and every lag `L ≥ 1` there is a
replicate of the run through the warp that starts at `x₀` and for which `RunConverges` holds, by
`runConverges_pullback_blend`. -/
theorem exists_mixture_warp {x₀ : ℝ} (hx₀ : 0 < x₀) {L : ℕ} (hL : 1 ≤ L) :
    SomeRunConverges
      (pullback Real.exp Real.measurable_log (mixture fairPair (family
        (blend (fun _ : Unit => .refl ℝ ℝ) (fun _ u => 1 - Real.exp u)
          (fun (_ : Unit) u => gaussianWeight u) logDensity))))
      (pullback (Prod.map Real.exp Real.exp) (Real.measurable_log.prodMap Real.measurable_log)
        (mixture fairPair (family (coupledBlend (fun _ : Unit => .refl ℝ ℝ)
          (fun _ u => 1 - Real.exp u) (fun (_ : Unit) u => gaussianWeight u) logDensity))))
      (Measure.dirac x₀) (volume.withDensity expDensity) L := by
  have hK := isMarkovKernel_blend (fun _ : Unit => .refl ℝ ℝ) (h := fun _ u => 1 - Real.exp u)
    (q := fun (_ : Unit) u => gaussianWeight u) measurable_logDensity (fun _ => by fun_prop)
    fun _ => by fun_prop
  have hC := couples_blend (fun _ : Unit => .refl ℝ ℝ) (h := fun _ u => 1 - Real.exp u)
    (q := fun (_ : Unit) u => gaussianWeight u) measurable_logDensity (fun _ => by fun_prop)
    fun _ => by fun_prop
  have := isMarkovKernel_family hK
  have := isMarkovKernel_mixture fairPair (family (blend (fun _ : Unit => .refl ℝ ℝ)
    (fun _ u => 1 - Real.exp u) (fun (_ : Unit) u => gaussianWeight u) logDensity))
  have := isMarkovKernel_pullback Real.measurable_exp Real.measurable_log (mixture fairPair (family
    (blend (fun _ : Unit => .refl ℝ ℝ) (fun _ u => 1 - Real.exp u)
      (fun (_ : Unit) u => gaussianWeight u) logDensity)))
  refine someRunConverges (couples_pullback Real.measurable_exp Real.measurable_log
    (couples_family hC)) fun μ hW => ?_
  rw [← normalized_eq lintegral_expDensity]
  refine runConverges_pullback_blend _ (fun x => ?_) (by simp [lintegral_expDensity])
    (by simp [lintegral_expDensity]) (T' := fun u => .toSpanSingleton ℝ (Real.exp u))
    Real.measurable_exp Real.measurable_log Real.log_exp (D := univ) .univ (by simp)
    (fun u _ => (Real.hasDerivAt_exp u).hasFDerivAt.hasFDerivWithinAt) (ae_of_all _ fun x hx => ?_)
    ?_ measurable_logDensity (fun _ => by fun_prop) (fun _ => by fun_prop)
    (fun _ _ => ENNReal.coe_ne_top) (i := ()) (by simp [fairPair]) ?_ hW hL
  · by_cases hx : x ∈ Ioi (0 : ℝ) <;> simp [expDensity, indicator, hx]
  · rw [image_univ, Real.range_exp] at hx
    exact indicator_of_notMem hx _
  · ext u
    rw [ContinuousLinearMap.det_toSpanSingleton, abs_of_pos (Real.exp_pos u), expDensity,
      indicator_of_mem (Real.exp_pos u), ← ENNReal.ofReal_mul (Real.exp_pos _).le, ← Real.exp_add,
      logDensity, sub_eq_neg_add]
  · rw [ae_dirac_eq, Filter.eventually_pure, Real.exp_log hx₀]

/-! ### Beside HMC -/

/-- **HMC beside a kernel that moves from a point to a point.** On the standard Gaussian on `ℝ`,
half of the steps change the sign of the state, for both chains of a pair, and the other half are
those of the HMC of `exists_hmc_resonance`. For every point `x₀` and every lag `L ≥ 1` there is a
replicate that starts at `x₀` and for which `RunConverges` holds, by `runConverges_beside_hmc`. -/
theorem exists_beside_hmc (x₀ : ℝ) {L : ℕ} (hL : 1 ≤ L) :
    SomeRunConverges
      (mixture coin (family fun b => bif b
        then Kernel.deterministic (fun x : ℝ => -x) measurable_neg
        else hmc (.id ℝ ℝ) (fun y => -y) bell 2 (ContinuousLinearEquiv.refl ℝ ℝ)
          (Measure.dirac √2) coin))
      (mixture coin (family fun b => bif b
        then Kernel.deterministic (Prod.map (fun x : ℝ => -x) fun x : ℝ => -x) (by fun_prop)
        else coupledHmc (.id ℝ ℝ) (fun y => -y) bell 2 (.refl ℝ ℝ) (Measure.dirac √2) coin))
      (Measure.dirac x₀) (stdGaussian ℝ) L := by
  have hH := isMarkovKernel_hmc (.id ℝ ℝ) (fun y : ℝ => -y) 2 measurable_bell measurable_neg
    (ContinuousLinearEquiv.refl ℝ ℝ : ℝ →L[ℝ] ℝ) (Measure.dirac √2) coin
  have hP : Couples (Kernel.deterministic (fun x : ℝ => -x) measurable_neg)
      (Kernel.deterministic (Prod.map (fun x : ℝ => -x) fun x : ℝ => -x) (by fun_prop)) := by
    constructor <;> intro x y <;>
      simp [Kernel.deterministic_apply, Measure.map_dirac' measurable_fst,
        Measure.map_dirac' measurable_snd]
  have hI : (Kernel.deterministic (fun x : ℝ => -x) measurable_neg).Invariant
      (normalized volume bell) := by
    rw [normalized_bell, Kernel.Invariant, Measure.deterministic_comp_eq_map]
    exact stdGaussian_map (LinearIsometryEquiv.neg ℝ)
  have hK : ∀ b, IsMarkovKernel (bif b then Kernel.deterministic (fun x : ℝ => -x) measurable_neg
      else hmc (.id ℝ ℝ) (fun y => -y) bell 2 (ContinuousLinearEquiv.refl ℝ ℝ : ℝ →L[ℝ] ℝ)
        (Measure.dirac √2) coin) := by
    rintro (_ | _)
    exacts [hH, Kernel.isMarkovKernel_deterministic measurable_neg]
  have hC : ∀ b, Couples (bif b then Kernel.deterministic (fun x : ℝ => -x) measurable_neg
      else hmc (.id ℝ ℝ) (fun y => -y) bell 2 (ContinuousLinearEquiv.refl ℝ ℝ : ℝ →L[ℝ] ℝ)
        (Measure.dirac √2) coin) (bif b
        then Kernel.deterministic (Prod.map (fun x : ℝ => -x) fun x : ℝ => -x) (by fun_prop)
        else coupledHmc (.id ℝ ℝ) (fun y => -y) bell 2 (.refl ℝ ℝ) (Measure.dirac √2) coin) := by
    rintro (_ | _)
    exacts [couples_hmc _ _ 2 measurable_bell measurable_neg _ _ _, hP]
  have := isMarkovKernel_family hK
  have := isMarkovKernel_mixture coin (family fun b => bif b
    then Kernel.deterministic (fun x : ℝ => -x) measurable_neg
    else hmc (.id ℝ ℝ) (fun y => -y) bell 2 (ContinuousLinearEquiv.refl ℝ ℝ : ℝ →L[ℝ] ℝ)
      (Measure.dirac √2) coin)
  obtain ⟨a, ha, hacc⟩ := exists_le_walkAcceptance_of_curvature
    (ContinuousLinearEquiv.refl ℝ ℝ : ℝ →L[ℝ] ℝ) zero_le_one bell_curvature
  refine someRunConverges (couples_family hC) fun μ hW => ?_
  rw [← normalized_bell]
  exact runConverges_beside_hmc (.refl ℝ ℝ) _ 2 _ coin measurable_bell
    (fun _ => ENNReal.ofReal_ne_top) lintegral_bell.1 lintegral_bell.2 measurable_neg coin_false ha
    hacc hI hP coin_false hW hL

end Telescopic.Example
