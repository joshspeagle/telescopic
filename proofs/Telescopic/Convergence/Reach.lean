import Telescopic.Convergence.Local
import Telescopic.Convergence.Start

/-!
# The random walk, MALA, HMC and the independence kernel converge

This file puts together the two parts of the convergence of a chain. The coupled steps of the
package can meet from most states of the target (`Local.lean`), and the law of the chain loses the
part that has no density with respect to the target (`Start.lean`). The random walk, MALA and tamed
MALA converge from every start, point masses and points outside the support included. The
independence kernel does so from every start that avoids the points where the proposal density
vanishes and the target density does not. `Mixture.lean` covers mixtures of these kernels.

HMC converges from every start with a density with respect to Lebesgue measure. From a start without
one, this file asks that the end of the first trajectory has a law with a density, which holds for
one leapfrog step. `Walk.lean` gives conditions on `f` in place of this one, for any number of
steps. Some condition is needed, for a measurable `f` and any function `g` in place of the gradient.
Take two leapfrog steps of size 1 on the line and `g(y) = v(y) - 2 y`. A trajectory from `x` ends at
`v(x₁) - x`, where `x₁` is its middle point. If `v` takes the values 0 and 1, a chain that starts at
an integer has trajectories that end at integers. The integers have volume 0, so `f` can take any
finite values there. When these grow fast enough along the path of the chain, all its random-walk
steps are rejected with positive probability, and its law never gets a density. The file does not
prove this example in Lean.

No statement gives a rate.

Code: `src/telescopic/kernels/`, `src/telescopic/initial.py`.
-/

namespace Telescopic

open MeasureTheory ProbabilityTheory Filter Set
open scoped ENNReal NNReal Topology

/-! ### The normalized target -/

section Normalized

variable {X : Type*} [MeasurableSpace X] {m : Measure X} {f : X → ℝ≥0∞}

/-- The probability measure whose density with respect to `m` is `f` divided by its integral. It is
the target of a run on the density `f`. When the integral is 0 or infinite it is not a probability
measure. -/
noncomputable def normalized (m : Measure X) (f : X → ℝ≥0∞) : Measure X :=
  (∫⁻ x, f x ∂m)⁻¹ • m.withDensity f

theorem isProbabilityMeasure_normalized (h0 : ∫⁻ x, f x ∂m ≠ 0) (h1 : ∫⁻ x, f x ∂m ≠ ∞) :
    IsProbabilityMeasure (normalized m f) := ⟨by
  rw [normalized, smul_apply, withDensity_apply _ .univ, setLIntegral_univ, smul_eq_mul,
    ENNReal.inv_mul_cancel h0 h1]⟩

/-- When `f` already has the integral 1, the target is the measure with the density `f`. -/
theorem normalized_eq (h : ∫⁻ x, f x ∂m = 1) : normalized m f = m.withDensity f := by
  rw [normalized, h, inv_one, one_smul]

/-- The target does not depend on the constant that normalizes the density. -/
theorem normalized_const_mul (hf : Measurable f) {c : ℝ≥0∞} (hc : c ≠ 0) (hc' : c ≠ ∞) :
    normalized m (fun x => c * f x) = normalized m f := by
  have h : m.withDensity (fun x => c * f x) = c • m.withDensity f := withDensity_smul c hf
  rw [normalized, normalized, h, lintegral_const_mul c hf, smul_smul,
    ENNReal.mul_inv (Or.inl hc) (Or.inl hc'), mul_right_comm,
    ENNReal.inv_mul_cancel hc hc', one_mul]

theorem normalized_null_iff (h1 : ∫⁻ x, f x ∂m ≠ ∞) (s : Set X) :
    normalized m f s = 0 ↔ m.withDensity f s = 0 := by
  simp [normalized, h1]

theorem comp_normalized {P : Kernel X X} (h : P.Invariant (m.withDensity f)) :
    P ∘ₘ normalized m f = normalized m f := by
  rw [normalized, Measure.comp_smul, h.def]

theorem MeetsLocally.normalized {Q : Kernel (X × X) (X × X)}
    (h : MeetsLocally Q (m.withDensity f)) (h0 : ∫⁻ x, f x ∂m ≠ 0) :
    MeetsLocally Q (normalized m f) := h.smul (ENNReal.inv_ne_top.2 h0)

end Normalized

/-! ### The random walk and the Langevin kernels -/

section Langevin

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]
  [MeasurableSpace E] [BorelSpace E] (B : E ≃L[ℝ] E) {h g : E → E} {f : E → ℝ≥0∞}
  {π₀ : Measure E} [IsProbabilityMeasure π₀]

theorem langevin_moves (hf : Measurable f) (hf' : ∀ x, f x ≠ ∞) (h0 : ∫⁻ x, f x ≠ 0)
    (hh : Measurable h) (x : E) :
    (∀ s, MeasurableSet s → volume.withDensity f s = 0 → langevin B h f x (s \ {x}) = 0) ∧
      (volume.withDensity f {x} = 0 → langevin B h f x {x} ≠ 1) := by
  have := isMarkovKernel_langevinProposal B hh
  have hq : ∀ y, (langevinDensity B h (x, y) : ℝ≥0∞) ≠ 0 := fun y =>
    (ENNReal.coe_pos.2 (mul_pos (det_pos B) (gaussianWeight_pos _))).ne'
  rw [langevin_eq_metropolis B hf hh]
  refine metropolis_moves hf h0 (by fun_prop) ?_ ?_ fun y => ?_
  · rw [langevinProposal_eq_withDensity B hh]
    exact withDensity_absolutelyContinuous _ _
  · rw [langevinProposal_eq_withDensity B hh]
    exact withDensity_absolutelyContinuous' (by fun_prop) (ae_of_all _ hq)
  · simp only [langevinMoveRatio, langevinRatio, langevinProposal_residual B h (x, y)]
    simp [hf' x, Real.exp_pos]

/-- **MALA, tamed MALA and the random walk converge from every start.** The target has a measurable
density `f` that is finite at every point and has a finite and positive integral, normalized or not.
The drift `h` is any measurable function and `B` is invertible. From every initial distribution, a
single point included, the law of the chain converges to the normalized target in total
variation. The start can have density 0 under the target. -/
theorem tendsto_variation_langevin (hf : Measurable f) (hf' : ∀ x, f x ≠ ∞) (h0 : ∫⁻ x, f x ≠ 0)
    (h1 : ∫⁻ x, f x ≠ ∞) (hh : Measurable h) :
    Tendsto (fun t => variation (chainLaw π₀ (langevin B h f) t) (normalized volume f)) atTop
      (𝓝 0) := by
  have := isProbabilityMeasure_normalized h0 h1
  have : IsMarkovKernel (langevin (B : E →L[ℝ] E) h f) :=
    isMarkovKernel_metropolis _ (by fun_prop) (by fun_prop)
  have hQ := couples_langevin h B hf hh
  have := hQ.isMarkovKernel
  have hπ := comp_normalized (isReversible_langevin (B : E →L[ℝ] E) h hf hf' hh).invariant
  refine tendsto_variation_chainLaw hQ.isCoupling hπ
    ((meetsLocally_langevin B hf h0 h1 hh).normalized h0)
    (tendsto_singularPart_chainLaw hπ (fun s hs hπs => ae_of_all _ fun x => ?_)
      (ae_of_all _ fun x hx => ?_))
  · exact (langevin_moves B hf hf' h0 hh x).1 s hs ((normalized_null_iff h1 s).1 hπs)
  · exact (langevin_moves B hf hf' h0 hh x).2 ((normalized_null_iff h1 _).1 hx)

-- A trajectory reaches a set of probability 0 under the target only by staying in place, when its
-- end has a law with a density.
theorem trajectory_sdiff_eq_zero (A : E →L[ℝ] E) (hf : Measurable f) (hh : Measurable h) (n : ℕ)
    {x : E} {s : Set E} (hs : MeasurableSet s)
    (h0 : stdGaussian E {p | ((leap A h)^[n] (x, p)).1 ∈ s ∩ {y | f y ≠ 0}} = 0) :
    trajectory A h f n x (s \ {x}) = 0 := by
  rw [trajectory, metropolis_apply_of_notMem _ (by fun_prop) (by fun_prop)
    (hs.diff (measurableSet_singleton x)) (by simp), Kernel.const_apply]
  refine (lintegral_congr_ae ((measure_eq_zero_iff_ae_notMem.1 h0).mono fun p hp => ?_)).trans
    lintegral_zero
  by_cases hp1 : ((leap A h)^[n] (x, p)).1 ∈ s
  · have hp2 : f ((leap A h)^[n] (x, p)).1 = 0 := by_contra fun hc => hp ⟨hp1, hc⟩
    simp [leapRatio, indicator, hp2]
  · simp [hp1]

/-! ### HMC -/

variable (C : E →L[ℝ] E) (n : ℕ) (ν : Measure ℝ) [IsProbabilityMeasure ν] (γ : Measure Bool)
  [IsProbabilityMeasure γ]

omit [IsProbabilityMeasure γ] in
theorem hmc_apply (hf : Measurable f) (hg : Measurable g) (x : E) {s : Set E}
    (hs : MeasurableSet s) : hmc C g f n B ν γ x s =
      (∫⁻ ε, trajectory (ε • C) (ε • g) f n x s ∂ν) * γ {true} +
        randomWalk B f x s * γ {false} := by
  have htrue : mixture ν (trajectories C g f n) x s =
      ∫⁻ ε, trajectory (ε • C) (ε • g) f n x s ∂ν := by
    rw [mixture_apply, Measure.bind_apply hs (Kernel.aemeasurable _)]
    exact lintegral_congr fun ε => by rw [← trajectories_sectR C g n hf hg]; rfl
  rw [hmc, mixture_apply, Measure.bind_apply hs (Kernel.aemeasurable _), lintegral_fintype,
    Fintype.sum_bool, ← htrue]
  rfl

/-- **HMC converges when the first trajectory ends in a law with a density.** The target is as in
`tendsto_variation_langevin`, the random-walk step is taken with positive probability, and `g` is
any measurable function. Suppose that for every set `s` of volume 0, from almost every state of the
start and for almost every step size, a trajectory ends in `s` with probability 0. Then the law of
the chain converges to the normalized target in total variation. The condition is only on the states
where the chain starts, a single point for example. The factor `B` of the random walk is invertible.
-/
theorem tendsto_variation_hmc (hf : Measurable f) (hf' : ∀ x, f x ≠ ∞) (h0 : ∫⁻ x, f x ≠ 0)
    (h1 : ∫⁻ x, f x ≠ ∞) (hg : Measurable g) (hγ : γ {false} ≠ 0)
    (hend : ∀ s : Set E, MeasurableSet s → volume s = 0 → ∀ᵐ x ∂π₀, ∀ᵐ ε ∂ν,
      stdGaussian E {p | ((leap (ε • C) (ε • g))^[n] (x, p)).1 ∈ s} = 0) :
    Tendsto (fun t => variation (chainLaw π₀ (hmc C g f n B ν γ) t) (normalized volume f)) atTop
      (𝓝 0) := by
  have := isProbabilityMeasure_normalized h0 h1
  have := isMarkovKernel_hmc C g n hf hg (B : E →L[ℝ] E) ν γ
  have hQ := couples_hmc C g n hf hg B ν γ
  have := hQ.isMarkovKernel
  have hπ := comp_normalized (invariant_hmc C g n hf hg hf' (B : E →L[ℝ] E) ν γ)
  have hwalk := langevin_moves B hf hf' h0 (h := 0) measurable_const
  rw [← randomWalk_eq_langevin] at hwalk
  refine tendsto_variation_chainLaw hQ.isCoupling hπ
    ((meetsLocally_hmc B C g n hf h0 h1 ν hγ).normalized h0)
    (tendsto_singularPart_chainLaw hπ (fun s hs hπs => ?_) (ae_of_all _ fun x hx hx1 => ?_))
  · rw [normalized_null_iff h1] at hπs
    have hN : MeasurableSet (s ∩ {y | f y ≠ 0}) := hs.inter (hf (measurableSet_singleton 0).compl)
    have hvol : volume (s ∩ {y | f y ≠ 0}) = 0 := by
      rw [inter_comm]; exact (withDensity_apply_eq_zero hf).1 hπs
    filter_upwards [hend _ hN hvol] with x hx
    rw [hmc_apply B C n ν γ hf hg x (hs.diff (measurableSet_singleton x)), (hwalk x).1 s hs hπs,
      zero_mul, add_zero, lintegral_congr_ae (hx.mono fun ε hε =>
        trajectory_sdiff_eq_zero (ε • C) hf (by fun_prop) n hs hε), lintegral_zero, zero_mul]
  · have hc := (measurableSet_singleton x).compl
    rw [normalized_null_iff h1] at hx
    have h2 := (prob_compl_eq_zero_iff (measurableSet_singleton x)).2 hx1
    rw [hmc_apply B C n ν γ hf hg x hc, add_eq_zero, mul_eq_zero] at h2
    have : IsMarkovKernel (randomWalk (B : E →L[ℝ] E) f) :=
      isMarkovKernel_metropolis _ (by fun_prop) (by fun_prop)
    exact (hwalk x).2 hx ((prob_compl_eq_zero_iff (measurableSet_singleton x)).1
      ((mul_eq_zero.1 h2.2).resolve_right hγ))

omit [IsProbabilityMeasure π₀] in
-- From a start with a density, trajectories end in a law with a density.
theorem hmc_end_of_ac (hg : Measurable g) (hπ₀ : π₀ ≪ volume) (s : Set E) (hs : MeasurableSet s)
    (hs0 : volume s = 0) : ∀ᵐ x ∂π₀, ∀ᵐ ε ∂ν,
      stdGaussian E {p | ((leap (ε • C) (ε • g))^[n] (x, p)).1 ∈ s} = 0 := by
  refine hπ₀.ae_le ?_
  have hm : Measurable fun q : (ℝ × E) × E =>
      ((leap (q.1.1 • C) (q.1.1 • g))^[n] (q.1.2, q.2)).1 :=
    (measurable_iterate_leap_smul C g hg (ε := fun q : (ℝ × E) × E => q.1.1)
      (W := fun q => (q.1.2, q.2)) (by fun_prop) (by fun_prop) n).fst
  have hset : MeasurableSet {q : ℝ × E |
      stdGaussian E {p | ((leap (q.1 • C) (q.1 • g))^[n] (q.2, p)).1 ∈ s} = 0} :=
    measurable_measure_prodMk_left (hm hs) (measurableSet_singleton 0)
  refine (Measure.ae_ae_comm (μ := ν) (ν := volume)
    (p := fun ε x => stdGaussian E {p | ((leap (ε • C) (ε • g))^[n] (x, p)).1 ∈ s} = 0) hset).1
      (ae_of_all _ fun ε => ?_)
  have hmp := (measurePreserving_leap (ε • C) (ε • g) (by fun_prop)).iterate n
  have hs1 : MeasurableSet (Prod.fst ⁻¹' s : Set (E × E)) := measurable_fst hs
  have hnull : (volume.prod volume) (((leap (ε • C) (ε • g))^[n]) ⁻¹' (Prod.fst ⁻¹' s)) = 0 := by
    refine (hmp.measure_preimage hs1.nullMeasurableSet).trans ?_
    rw [← prod_univ, Measure.volume_eq_prod, Measure.prod_prod, hs0, zero_mul]
  filter_upwards [Measure.ae_ae_of_ae_prod (measure_eq_zero_iff_ae_notMem.1 hnull)] with x hx
  refine measure_eq_zero_iff_ae_notMem.2 ?_
  rw [stdGaussian_eq_withDensity]
  exact (withDensity_absolutelyContinuous _ _).ae_le hx

omit [IsProbabilityMeasure π₀] [IsProbabilityMeasure ν] in
/-- **One leapfrog step always ends in a law with a density,** when the factor `C` is invertible and
the step size is 0 with probability 0. The condition of `tendsto_variation_hmc` on the first
trajectory then holds for `n = 1` from every start, a single point included. -/
theorem hmc_end_one (C : E ≃L[ℝ] E) (hg : Measurable g) (hν : ν {0} = 0) (s : Set E)
    (hs : MeasurableSet s) (hs0 : volume s = 0) : ∀ᵐ x ∂π₀, ∀ᵐ ε ∂ν,
      stdGaussian E {p | ((leap (ε • (C : E →L[ℝ] E)) (ε • g))^[1] (x, p)).1 ∈ s} = 0 := by
  refine ae_of_all _ fun x => (measure_eq_zero_iff_ae_notMem.1 hν).mono fun ε hε => ?_
  -- the factor `ε C` as an invertible map
  set B : E ≃L[ℝ] E := (ContinuousLinearEquiv.smulLeft (Units.mk0 ε hε)).trans C with hB
  have hBC : (B : E →L[ℝ] E) = ε • (C : E →L[ℝ] E) := by
    ext y
    exact map_smul C ε y
  have h := langevinProposal_eq_withDensity B (h := ε • g) (by fun_prop) x
  rw [moved_apply _ (by fun_prop), Kernel.const_apply] at h
  have h1 := congrArg (· s) h
  simp only [Measure.map_apply (f := fun p => langevinProposal (B : E →L[ℝ] E) (ε • g) (x, p))
    (by fun_prop) hs, withDensity_absolutelyContinuous _ _ hs0] at h1
  simp only [Function.iterate_one, leap_eq_langevin, ← hBC]
  exact h1

end Langevin

/-! ### The independence kernel -/

/-- The independence kernel that proposes from `ν` and accepts with the ratio of the weights `w`
leaves `ν` weighted by `w` invariant, when `w` is measurable and has a finite mean under `ν`. The
weights can be infinite on a set of probability 0. -/
theorem invariant_independence {X : Type*} [MeasurableSpace X] {ν : Measure X}
    [IsProbabilityMeasure ν] {w : X → ℝ≥0∞} (hw : Measurable w) (h1 : ∫⁻ x, w x ∂ν ≠ ∞) :
    (independence ν fun e => w e.2 / w e.1).Invariant (ν.withDensity w) := by
  -- the weights without their infinite values, which the kernel meets with probability 0
  set v : X → ℝ≥0∞ := {x | w x ≠ ∞}.indicator w
  have hfin : MeasurableSet {x | w x ≠ ∞} := hw (measurableSet_singleton ∞).compl
  have hv : Measurable v := hw.indicator hfin
  have hwv : v =ᵐ[ν] w := (ae_lt_top hw h1).mono fun x hx => indicator_of_mem hx.ne w
  have hv' : ∀ x, v x ≠ ∞ := fun x => by by_cases hx : w x = ∞ <;> simp [v, hx]
  have : IsMarkovKernel (metropolis (Kernel.const X ν) Prod.snd fun e => w e.2 / w e.1) :=
    isMarkovKernel_metropolis _ measurable_snd (by fun_prop)
  rw [← withDensity_congr_ae hwv]
  refine (isReversible_density (q := fun _ => 1) hv hv' measurable_const (by simp) (by simp)
    (by fun_prop) (Measure.ae_compProd_of_ae_ae (measurableSet_eq_fun (by fun_prop) (by fun_prop))
      ?_)).invariant
  filter_upwards [(withDensity_absolutelyContinuous _ _).ae_le hwv] with x hx
  rw [Kernel.const_apply]
  filter_upwards [hwv] with y hy
  simp [hx, hy]

/-- **The weights give the target.** Let the proposal have the density `q` and the target the
density `f` with respect to `m`, with `q` finite, and suppose that `q` is positive at almost every
point where `f` is. Then the proposal law weighted by `f / q` is the target, with the same
normalizing constant. -/
theorem withDensity_weight {X : Type*} [MeasurableSpace X] {m : Measure X} {f q : X → ℝ≥0∞}
    (hf : Measurable f) (hq : Measurable q) (hq' : ∀ x, q x ≠ ∞)
    (hpos : ∀ᵐ x ∂m, f x ≠ 0 → q x ≠ 0) :
    (m.withDensity q).withDensity (fun x => f x / q x) = m.withDensity f := by
  rw [show (fun x => f x / q x) = f / q from rfl, ← withDensity_mul _ hq (hf.div hq)]
  refine withDensity_congr_ae (hpos.mono fun x hx => ?_)
  by_cases h : f x = 0
  · simp [h]
  · exact ENNReal.mul_div_cancel (hx h) (hq' x)

/-- **The independence kernel converges.** It proposes from `ν` and accepts with the ratio of the
measurable weights `w`, which have a finite and positive mean under `ν`. The law of the chain
converges to the normalized target, which is `ν` weighted by `w`, in total variation from every
start that gives probability 0 to the states of infinite weight. A chain at such a state never
moves. The weights can be unbounded. -/
theorem tendsto_variation_independence {X : Type*} [MeasurableSpace X] [MeasurableEq X]
    {ν π₀ : Measure X} [IsProbabilityMeasure ν] [IsProbabilityMeasure π₀] {w : X → ℝ≥0∞}
    (hw : Measurable w) (h0 : ∫⁻ x, w x ∂ν ≠ 0) (h1 : ∫⁻ x, w x ∂ν ≠ ∞)
    (hstart : ∀ᵐ x ∂π₀, w x ≠ ∞) :
    Tendsto (fun t => variation (chainLaw π₀ (independence ν fun e => w e.2 / w e.1) t)
      (normalized ν w)) atTop (𝓝 0) := by
  have := isProbabilityMeasure_normalized h0 h1
  have hr : Measurable fun e : X × X => w e.2 / w e.1 := by fun_prop
  have := isMarkovKernel_independence (ν := ν) hr
  have := isMarkovKernel_sharedIndependence (ν := ν) hr
  have hπ : independence ν (fun e => w e.2 / w e.1) ∘ₘ normalized ν w = normalized ν w :=
    comp_normalized (invariant_independence hw h1)
  have hmoves := fun x (hx : w x ≠ ∞) => metropolis_moves (κ := Kernel.const X ν) hw h0 hr (x := x)
    Measure.AbsolutelyContinuous.rfl .rfl fun y => by simp [hx]
  refine tendsto_variation_chainLaw (couples_independence hr).isCoupling hπ
    ((meetsLocally_independence hw h0 h1).normalized h0)
    (tendsto_singularPart_chainLaw hπ (fun s hs hπs => hstart.mono fun x hx => ?_)
      (hstart.mono fun x hx hx0 => ?_))
  · exact (hmoves x hx).1 s hs ((normalized_null_iff h1 s).1 hπs)
  · exact (hmoves x hx).2 ((normalized_null_iff h1 _).1 hx0)

end Telescopic
