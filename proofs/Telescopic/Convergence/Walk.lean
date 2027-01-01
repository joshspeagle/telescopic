import Telescopic.Convergence.Mixture

/-!
# HMC converges from every start

A trajectory of HMC can take a point to a point, so `Reach.lean` asks something of the start. This
file removes the condition when the random-walk step of the kernel is accepted with a probability
that is bounded below. A random walk that is accepted ends in a law with a density, so the part of
the law of the chain without one loses at least a fixed share in each step, wherever the
trajectories go.

Two conditions on the density `f` give such a bound. In the first, `f` is positive and `log f` bends
down at a bounded rate. In the second, there is a ball of a fixed radius within a fixed distance of
every state on which `f` is at least a fixed share of its value at the state. The second covers
densities with lighter tails than a Gaussian, such as `exp(-x^4)`, and densities on a box.

Code: `HMC` in `src/telescopic/kernels/hmc.py`.
-/

namespace Telescopic

open MeasureTheory ProbabilityTheory Filter Set
open scoped ENNReal NNReal Topology RealInnerProductSpace

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]
  [MeasurableSpace E] [BorelSpace E]

/-! ### How often a random walk is accepted -/

/-- The probability that a random-walk step from `x` is accepted. The proposal is `x + B z`, with
`z` standard Gaussian, and is accepted with probability `min(1, f(x + B z) / f(x))`. -/
noncomputable def walkAcceptance (B : E →L[ℝ] E) (f : E → ℝ≥0∞) (x : E) : ℝ≥0∞ :=
  ∫⁻ z, min 1 (f (x + B z) / f x) ∂stdGaussian E

variable (B : E ≃L[ℝ] E) {f : E → ℝ≥0∞}

theorem measurable_walkAcceptance (B : E →L[ℝ] E) (hf : Measurable f) :
    Measurable (walkAcceptance B f) :=
  (by fun_prop : Measurable fun p : E × E => min 1 (f (p.1 + B p.2) / f p.1)).lintegral_prod_right'

-- An accepted step ends outside every set of probability 0 under the target.
theorem walkAcceptance_le (hf : Measurable f) (x : E) {s : Set E} (hs : MeasurableSet s)
    (h0 : volume.withDensity f s = 0) : walkAcceptance B f x ≤ randomWalk B f x sᶜ := by
  rw [randomWalk, metropolis_apply _ (by fun_prop) (by fun_prop) x hs.compl, Kernel.const_apply,
    walkAcceptance]
  -- the proposal avoids the part of `s` where `f` is positive
  have hac : ∀ᵐ z ∂stdGaussian E, x + B z ∉ {y | f y ≠ 0} ∩ s := by
    have h := langevinProposal_eq_withDensity B (h := 0) measurable_const x
    rw [moved_apply _ (by fun_prop), Kernel.const_apply] at h
    have hm : MeasurableSet ({y | f y ≠ 0} ∩ s) :=
      (hf (measurableSet_singleton 0).compl).inter hs
    have h2 := withDensity_absolutelyContinuous (μ := volume)
      (fun y => (langevinDensity B 0 (x, y) : ℝ≥0∞)) ((withDensity_apply_eq_zero hf).1 h0)
    rw [← h, Measure.map_apply (by fun_prop) hm] at h2
    have h3 := measure_eq_zero_iff_ae_notMem.1 h2
    simpa [langevinProposal] using h3
  refine lintegral_mono_ae (hac.mono fun z hz => ?_)
  by_cases hy : x + B z ∈ s
  · have : f (x + B z) = 0 := by_contra fun hc => hz ⟨hc, hy⟩
    simp [this]
  · refine le_add_right (le_of_eq ?_)
    simp [hy]

/-- **A bound from the curvature.** The density is `exp(ℓ)`, normalized or not, and there are a
function `g` and an `M ≥ 0` such that `ℓ(y) ≥ ℓ(x) + ⟪g(x), y - x⟫ - (M / 2) ‖y - x‖²` for all `x`
and `y`. Then from every state the random walk is accepted with probability at least
`(1 / 2) E exp(-(M / 2) ‖B z‖²)`, with `z` standard Gaussian. The bound does not depend on the
state.

Proof: half of the steps have `⟪g(x), B z⟫ ≥ 0`, and for those the ratio is at least
`exp(-(M / 2) ‖B z‖²)`. -/
theorem half_le_walkAcceptance (B : E →L[ℝ] E) {ℓ : E → ℝ} {g : E → E} {M : ℝ} (hM : 0 ≤ M)
    (h : ∀ x y, ℓ x + ⟪g x, y - x⟫ - M / 2 * ‖y - x‖ ^ 2 ≤ ℓ y) (x : E) :
    2⁻¹ * ∫⁻ z, ENNReal.ofReal (Real.exp (-(M / 2) * ‖B z‖ ^ 2)) ∂stdGaussian E ≤
      walkAcceptance B (fun x => ENNReal.ofReal (Real.exp (ℓ x))) x := by
  set φ : E → ℝ≥0∞ := fun z => ENNReal.ofReal (Real.exp (-(M / 2) * ‖B z‖ ^ 2))
  have hφ : Measurable φ := by fun_prop
  set H : Set E := {z | 0 ≤ ⟪g x, B z⟫}
  have hH : MeasurableSet H := measurableSet_le measurable_const (by fun_prop)
  -- the steps with `⟪g x, B z⟫ < 0` are the opposites of steps in `H`
  have hneg : ∫⁻ z in Hᶜ, φ z ∂stdGaussian E ≤ ∫⁻ z in H, φ z ∂stdGaussian E := by
    have hmp : MeasurePreserving (fun z : E => -z) (stdGaussian E) (stdGaussian E) :=
      ⟨measurable_neg, stdGaussian_map (LinearIsometryEquiv.neg ℝ)⟩
    rw [← hmp.setLIntegral_comp_preimage hH hφ]
    refine (lintegral_mono_set (t := (fun z : E => -z) ⁻¹' H) fun z hz => ?_).trans_eq ?_
    · have hz' : ⟪g x, B z⟫ < 0 := not_le.1 hz
      simp only [H, mem_preimage, mem_ofPred_eq, map_neg, inner_neg_right]
      linarith
    · simp [φ]
  have hle : ∫⁻ z in H, φ z ∂stdGaussian E ≤
      walkAcceptance B (fun x => ENNReal.ofReal (Real.exp (ℓ x))) x := by
    refine le_trans (setLIntegral_mono' hH fun z hz => ?_) (setLIntegral_le_lintegral H _)
    rw [← ENNReal.ofReal_div_of_pos (Real.exp_pos _), ← Real.exp_sub]
    refine le_min (ENNReal.ofReal_le_one.2 (Real.exp_le_one_iff.2 ?_))
      (ENNReal.ofReal_le_ofReal (Real.exp_le_exp.2 ?_))
    · have : 0 ≤ M / 2 * ‖B z‖ ^ 2 := by positivity
      linarith
    · have h1 := h x (x + B z)
      rw [add_sub_cancel_left] at h1
      have : 0 ≤ ⟪g x, B z⟫ := hz
      linarith
  refine le_trans ?_ hle
  rw [← lintegral_add_compl φ hH]
  calc 2⁻¹ * (∫⁻ z in H, φ z ∂stdGaussian E + ∫⁻ z in Hᶜ, φ z ∂stdGaussian E)
      ≤ 2⁻¹ * (2 * ∫⁻ z in H, φ z ∂stdGaussian E) := by rw [two_mul]; gcongr
    _ = _ := by rw [← mul_assoc, ENNReal.inv_mul_cancel (by simp) (by simp), one_mul]

theorem exists_le_walkAcceptance_of_curvature (B : E →L[ℝ] E) {ℓ : E → ℝ} {g : E → E} {M : ℝ}
    (hM : 0 ≤ M) (h : ∀ x y, ℓ x + ⟪g x, y - x⟫ - M / 2 * ‖y - x‖ ^ 2 ≤ ℓ y) :
    ∃ a : ℝ≥0∞, a ≠ 0 ∧ ∀ x, a ≤ walkAcceptance B (fun x => ENNReal.ofReal (Real.exp (ℓ x))) x := by
  refine ⟨_, mul_ne_zero (by simp) fun h0 => ?_, half_le_walkAcceptance B hM h⟩
  obtain ⟨z, hz⟩ := ((lintegral_eq_zero_iff (by fun_prop)).1 h0).exists
  exact (ENNReal.ofReal_pos.2 (Real.exp_pos _)).ne' hz

omit [FiniteDimensional ℝ E] [MeasurableSpace E] [BorelSpace E] in
/-- **When the curvature is bounded.** Let `ℓ` have the gradient `g` at every point, and suppose
that `⟪g(y) - g(x), y - x⟫ ≥ -M ‖y - x‖²` for all `x` and `y`. A Lipschitz gradient with the
constant `M` has this property. Then `ℓ` meets the condition of `half_le_walkAcceptance`. The
condition limits how fast `ℓ` bends down. It holds with `M = 0` for a convex `ℓ`, and with `M = 1`
for the standard Gaussian. -/
theorem le_of_gradient {ℓ : E → ℝ} {g : E → E} {M : ℝ}
    (hℓ : ∀ x, HasFDerivAt ℓ (innerSL ℝ (g x)) x)
    (hg : ∀ x y, -M * ‖y - x‖ ^ 2 ≤ ⟪g y - g x, y - x⟫) (x y : E) :
    ℓ x + ⟪g x, y - x⟫ - M / 2 * ‖y - x‖ ^ 2 ≤ ℓ y := by
  set v := y - x
  set φ : ℝ → ℝ := fun t => ℓ (x + t • v) - t * ⟪g x, v⟫ + M / 2 * ‖v‖ ^ 2 * t ^ 2
  have hφ : ∀ t, HasDerivAt φ (⟪g (x + t • v), v⟫ - ⟪g x, v⟫ + M / 2 * ‖v‖ ^ 2 * (2 * t)) t := by
    intro t
    have h1 : HasDerivAt (fun t : ℝ => x + t • v) v t := by
      simpa using ((hasDerivAt_id t).smul_const v).const_add x
    have h2 := (hℓ (x + t • v)).comp_hasDerivAt t h1
    have h3 := (hasDerivAt_id t).mul_const ⟪g x, v⟫
    have h4 := (hasDerivAt_pow 2 t).const_mul (M / 2 * ‖v‖ ^ 2)
    refine ((h2.sub h3).add h4).congr_deriv ?_
    simp
  have hmono : MonotoneOn φ (Icc 0 1) := by
    refine monotoneOn_of_deriv_nonneg (convex_Icc 0 1)
      (fun t _ => (hφ t).continuousAt.continuousWithinAt)
      (fun t _ => (hφ t).differentiableAt.differentiableWithinAt) fun t ht => ?_
    rw [interior_Icc] at ht
    have h1 := hg x (x + t • v)
    rw [add_sub_cancel_left, inner_smul_right, norm_smul, Real.norm_of_nonneg ht.1.le,
      inner_sub_left] at h1
    rw [(hφ t).deriv]
    refine nonneg_of_mul_nonneg_right (a := t) ?_ ht.1
    linarith
  have h := hmono (left_mem_Icc.2 zero_le_one) (right_mem_Icc.2 zero_le_one) zero_le_one
  simp only [φ, zero_smul, add_zero, one_smul, v, add_sub_cancel] at h
  linarith

/-- **A bound from balls near every state.** Suppose that there are a radius `r > 0`, a distance `D`
and a `κ > 0` such that every point `x` with `f(x) ≠ 0` lies within distance `D` of the center of
some ball of radius `r` on which `f` is at least `κ f(x)`. Then the probability that the random walk
is accepted from such a point is bounded below by a positive number that does not depend on the
point. The density can vanish outside a box, for example. -/
theorem exists_le_walkAcceptance (hf' : ∀ x, f x ≠ ∞) {r D : ℝ} (hr : 0 < r) {κ : ℝ≥0∞}
    (hκ : κ ≠ 0) (h : ∀ x, f x ≠ 0 → ∃ c, ‖c - x‖ ≤ D ∧ ∀ y, ‖y - c‖ ≤ r → κ * f x ≤ f y) :
    ∃ a : ℝ≥0∞, a ≠ 0 ∧ ∀ x, f x ≠ 0 → a ≤ walkAcceptance B f x := by
  set V : Set E := {z | ‖B z‖ ≤ r}
  have hVm : MeasurableSet V := measurableSet_le (by fun_prop) measurable_const
  have hV : volume V ≠ 0 := by
    have ho : IsOpen {z : E | ‖B z‖ < r} := isOpen_lt (by fun_prop) continuous_const
    exact ((ho.measure_pos volume ⟨0, by simpa using hr⟩).trans_le
      (measure_mono fun z hz => le_of_lt (show ‖B z‖ < r from hz))).ne'
  set R : ℝ := ‖(B.symm : E →L[ℝ] E)‖ * (r + D)
  set k : ℝ≥0 := Real.toNNReal
    ((2 * Real.pi) ^ (-(Module.finrank ℝ E : ℝ) / 2) * Real.exp (-R ^ 2 / 2))
  have hk : 0 < k := Real.toNNReal_pos.2 (by positivity)
  refine ⟨min 1 κ * (k * volume V), mul_ne_zero (lt_min one_pos (pos_iff_ne_zero.2 hκ)).ne'
    (mul_ne_zero (by simpa using hk.ne') hV), fun x hx => ?_⟩
  obtain ⟨c, hc, hball⟩ := h x hx
  set T : Set E := {z | ‖x + B z - c‖ ≤ r}
  have hTm : MeasurableSet T := measurableSet_le (by fun_prop) measurable_const
  have hT : volume T = volume V := by
    have he : T = (fun z => B.symm (x - c) + z) ⁻¹' V := by
      ext z
      simp only [T, V, mem_ofPred_eq, mem_preimage, map_add, B.apply_symm_apply]
      rw [add_sub_right_comm]
    rw [he, measure_preimage_add]
  have hTk : ∀ z ∈ T, (k : ℝ≥0∞) ≤ gaussianWeight z := fun z hz => by
    have h1 : ‖B z‖ ≤ r + D := by
      calc ‖B z‖ = ‖(x + B z - c) + (c - x)‖ := by congr 1; abel
        _ ≤ r + D := (norm_add_le _ _).trans (add_le_add hz hc)
    have h2 : ‖z‖ ≤ R := by
      calc ‖z‖ = ‖(B.symm : E →L[ℝ] E) (B z)‖ := by simp
        _ ≤ ‖(B.symm : E →L[ℝ] E)‖ * ‖B z‖ := ContinuousLinearMap.le_opNorm _ _
        _ ≤ R := mul_le_mul_of_nonneg_left h1 (norm_nonneg _)
    refine ENNReal.coe_le_coe.2 (Real.toNNReal_le_toNNReal ?_)
    gcongr
  have hTg : k * volume V ≤ stdGaussian E T := by
    rw [stdGaussian_eq_withDensity, withDensity_apply _ hTm, ← hT, ← setLIntegral_const]
    exact setLIntegral_mono' hTm hTk
  calc min 1 κ * (k * volume V) ≤ min 1 κ * stdGaussian E T := by gcongr
    _ = ∫⁻ _ in T, min 1 κ ∂stdGaussian E := (setLIntegral_const _ _).symm
    _ ≤ ∫⁻ z in T, min 1 (f (x + B z) / f x) ∂stdGaussian E := by
        refine setLIntegral_mono' hTm fun z hz => min_le_min le_rfl ?_
        exact (ENNReal.le_div_iff_mul_le (Or.inl hx) (Or.inl (hf' x))).2 (hball _ hz)
    _ ≤ _ := setLIntegral_le_lintegral _ _

/-! ### HMC -/

variable {g : E → E} {π₀ : Measure E} [IsProbabilityMeasure π₀] (C : E →L[ℝ] E) (n : ℕ)
  (ν : Measure ℝ) [IsProbabilityMeasure ν] (γ : Measure Bool) [IsProbabilityMeasure γ]

omit [IsProbabilityMeasure γ] in
theorem mul_walkAcceptance_le_hmc (hf : Measurable f) (hg : Measurable g) (x : E) {s : Set E}
    (hs : MeasurableSet s) (h0 : volume.withDensity f s = 0) :
    γ {false} * walkAcceptance B f x ≤ hmc C g f n B ν γ x sᶜ := by
  rw [hmc_apply B C n ν γ hf hg x hs.compl, mul_comm]
  exact le_add_left (mul_le_mul_left (walkAcceptance_le B hf x hs h0) _)

/-- **HMC converges when its random walk is accepted often enough.** The target has a measurable
density `f` that is finite at every point and has a finite and positive integral. The random-walk
step is taken with positive probability. It is accepted with probability at least `a > 0` from every
point where `f` is positive and from almost every state of the start. The number `n` of leapfrog
steps, the law of the step size and the measurable function `g` are arbitrary. Then the law of the
chain converges to the normalized target in total variation. The start can be a single point. The
factor `B` of the random walk is invertible. -/
theorem tendsto_variation_hmc_of_acceptance (hf : Measurable f) (hf' : ∀ x, f x ≠ ∞)
    (h0 : ∫⁻ x, f x ≠ 0) (h1 : ∫⁻ x, f x ≠ ∞) (hg : Measurable g) (hγ : γ {false} ≠ 0)
    {a : ℝ≥0∞} (ha : a ≠ 0) (hacc : ∀ x, f x ≠ 0 → a ≤ walkAcceptance B f x)
    (hstart : ∀ᵐ x ∂π₀, a ≤ walkAcceptance B f x) :
    Tendsto (fun t => variation (chainLaw π₀ (hmc C g f n B ν γ) t) (normalized volume f)) atTop
      (𝓝 0) := by
  have := isProbabilityMeasure_normalized h0 h1
  have : IsMarkovKernel (trajectories C g f n) :=
    isMarkovKernel_moved _ (measurable_trajectoryMap C g n hf hg)
  have hwalk : IsMarkovKernel (randomWalk (B : E →L[ℝ] E) f) :=
    isMarkovKernel_metropolis _ (by fun_prop) (by fun_prop)
  set A : Set E := {x | a ≤ walkAcceptance B f x}
  have hA : MeasurableSet A := measurableSet_le measurable_const (measurable_walkAcceptance _ hf)
  -- `f` is 0 outside `A`, so no component leaves `A`
  have hAf : ∀ x ∈ Aᶜ, f x = 0 := fun x hx =>
    by_contra fun hc => hx (hacc x hc)
  set K : Bool → Kernel E E := fun b =>
    bif b then mixture ν (trajectories C g f n) else randomWalk B f
  set Q : Bool → Kernel (E × E) (E × E) := fun b =>
    bif b then mixture ν (coupledTrajectories C g f n) else coupledLangevin 0 B f
  have hK : ∀ b, IsMarkovKernel (K b) := by
    rintro (_ | _)
    exacts [hwalk, isMarkovKernel_mixture _ _]
  have hπ : ∀ b, (K b).Invariant (normalized volume f) := by
    rintro (_ | _)
    · exact comp_normalized (isReversible_randomWalk (B : E →L[ℝ] E) hf hf').invariant
    · refine comp_normalized (invariant_mixture fun ε => ?_)
      have h2 := isReversible_trajectory (ε • C) (ε • g) hf hf' (by fun_prop) n
      rw [← trajectories_sectR C g n hf hg] at h2
      exact h2.invariant
  have hQ : ∀ b, Couples (K b) (Q b) := by
    rintro (_ | _)
    · simp only [K, Q, Bool.cond_false, randomWalk_eq_langevin]
      exact couples_langevin 0 B hf measurable_const
    · refine couples_mixture fun ε => ?_
      rw [trajectories_sectR C g n hf hg, coupledTrajectories_sectR C g n hf hg]
      exact couples_trajectory _ _ hf (by fun_prop) n
  have hstay : ∀ b, ∀ x ∈ A, K b x Aᶜ = 0 := by
    rintro (_ | _) x hx <;> rw [← sdiff_singleton_eq_self (show x ∉ Aᶜ from fun h => h hx)]
    · simp only [K, Bool.cond_false, randomWalk_eq_langevin]
      refine (langevin_moves B hf hf' h0 (h := 0) measurable_const x).1 _ hA.compl
        ((withDensity_apply_eq_zero hf).2 ?_)
      rw [show {x | f x ≠ 0} ∩ Aᶜ = ∅ from
        eq_empty_of_forall_notMem fun y hy => hy.1 (hAf y hy.2), measure_empty]
    · simp only [K, Bool.cond_true]
      rw [mixture_apply, Measure.bind_apply (hA.compl.diff (measurableSet_singleton x))
        (Kernel.aemeasurable _)]
      refine (lintegral_congr fun ε => ?_).trans lintegral_zero
      have h2 := trajectory_sdiff_eq_zero (ε • C) hf (h := ε • g) (by fun_prop) n (x := x) hA.compl
        (by
          rw [show {p | ((leap (ε • C) (ε • g))^[n] (x, p)).1 ∈ Aᶜ ∩ {y | f y ≠ 0}} = ∅ from
            eq_empty_of_forall_notMem fun p hp => hp.2 (hAf _ hp.1), measure_empty])
      rw [← trajectories_sectR C g n hf hg] at h2
      exact h2
  exact tendsto_variation_family_of_escape hK hπ hQ hstart hA hstay hγ ha
    (fun x hx s hs hπs => hx.trans (walkAcceptance_le B hf x hs ((normalized_null_iff h1 s).1 hπs)))
    hγ ((meetsLocally_langevin B hf h0 h1 measurable_const).normalized h0)

end Telescopic
