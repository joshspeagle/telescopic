import Telescopic.Convergence.Reach

/-!
# Mixtures converge from every start

The automatic mode of the package runs a mixture of a Langevin kernel and an independence kernel.
`Local.lean` shows that chains can meet under a mixture when they can under one component. This file
adds the start. Two results cover it. In the first, every component reaches a set of probability 0
under the target only by staying in place. The Langevin, random-walk and independence kernels all do
so, and one component that moves is enough. In the second, one component lands outside every such
set with a probability that is bounded below, and the other components are arbitrary. It covers
mixtures with HMC (`Walk.lean`).

Code: `src/telescopic/kernels/mixture.py`, `src/telescopic/_strategies.py`.
-/

namespace Telescopic

open MeasureTheory ProbabilityTheory Filter Set
open scoped ENNReal NNReal Topology

instance {ι κ : Type*} [MeasurableSpace ι] [MeasurableSpace κ] [MeasurableSingletonClass ι]
    [MeasurableSingletonClass κ] : MeasurableSingletonClass (ι ⊕ κ) := ⟨fun c => by
  rcases c with i | k
  · simpa using (measurableSet_singleton i).inl_image (β := κ)
  · simpa using (measurableSet_singleton k).inr_image (α := ι)⟩

/-! ### Any mixture -/

section Family

variable {ι X : Type*} [Countable ι] [MeasurableSpace ι] [MeasurableSingletonClass ι]
  [MeasurableSpace X] {γ : Measure ι} {K : ι → Kernel X X}

theorem mixture_family_apply [SFinite γ] (x : X) {s : Set X} (hs : MeasurableSet s) :
    mixture γ (family K) x s = ∫⁻ i, K i x s ∂γ := by
  rw [mixture_apply, Measure.bind_apply hs (Kernel.aemeasurable _)]
  rfl

theorem mul_le_mixture_family [SFinite γ] (i : ι) (x : X) {s : Set X} (hs : MeasurableSet s) :
    γ {i} * K i x s ≤ mixture γ (family K) x s := by
  rw [mixture_family_apply x hs, mul_comm, ← lintegral_singleton (fun i => K i x s)]
  exact setLIntegral_le_lintegral _ _

variable [MeasurableEq X] {Q : ι → Kernel (X × X) (X × X)} {π₀ π : Measure X}
  [IsProbabilityMeasure γ] [IsProbabilityMeasure π₀] [IsProbabilityMeasure π]
  (hK : ∀ i, IsMarkovKernel (K i)) (hπ : ∀ i, (K i).Invariant π) (hQ : ∀ i, Couples (K i) (Q i))
include hK hπ hQ

theorem tendsto_variation_family_of_singularPart {j : ι} (hj : γ {j} ≠ 0)
    (hloc : MeetsLocally (Q j) π)
    (hsing : Tendsto (fun t => (chainLaw π₀ (mixture γ (family K)) t).singularPart π univ) atTop
      (𝓝 0)) :
    Tendsto (fun t => variation (chainLaw π₀ (mixture γ (family K)) t) π) atTop (𝓝 0) := by
  have := isMarkovKernel_family hK
  have := isMarkovKernel_mixture γ (family K)
  have hC := couples_family (ν := γ) hQ
  have := hC.isMarkovKernel
  exact tendsto_variation_chainLaw hC.isCoupling
    (invariant_mixture fun i => by simpa using hπ i).def (hloc.family hj) hsing

/-- **A mixture whose components reach a set of probability 0 only by staying.** The mixture has
finitely or countably many components, and both chains of a pair take the same one. Suppose that
every component leaves the probability `π` invariant and its coupled step couples it, and that, for
every set `s` of probability 0 under `π`, a step of any component from almost every state of the
start reaches `s` only by staying in place. Let one component `j` with positive weight let chains
meet from most states, and let one component `i` with positive weight move with positive probability
from almost every state of the start that has probability 0 under `π`. Then the law of the chain
converges to `π` in total variation. -/
theorem tendsto_variation_family
    (hac : ∀ i s, MeasurableSet s → π s = 0 → ∀ᵐ x ∂π₀, K i x (s \ {x}) = 0)
    {i : ι} (hi : γ {i} ≠ 0) (hmove : ∀ᵐ x ∂π₀, π {x} = 0 → K i x {x} ≠ 1)
    {j : ι} (hj : γ {j} ≠ 0) (hloc : MeetsLocally (Q j) π) :
    Tendsto (fun t => variation (chainLaw π₀ (mixture γ (family K)) t) π) atTop (𝓝 0) := by
  have := isMarkovKernel_family hK
  have := isMarkovKernel_mixture γ (family K)
  refine tendsto_variation_family_of_singularPart hK hπ hQ hj hloc
    (tendsto_singularPart_chainLaw (invariant_mixture fun i => by simpa using hπ i).def
      (fun s hs hπs => ?_) (hmove.mono fun x hx hx0 h1 => hx hx0 ?_))
  · filter_upwards [ae_all_iff.2 fun i => hac i s hs hπs] with x hx
    rw [mixture_family_apply x (hs.diff (measurableSet_singleton x))]
    simp [hx]
  · have hc := (measurableSet_singleton x).compl
    have h2 := mul_le_mixture_family (γ := γ) (K := K) i x hc
    rw [(prob_compl_eq_zero_iff (measurableSet_singleton x)).2 h1, nonpos_iff_eq_zero,
      mul_eq_zero] at h2
    exact (prob_compl_eq_zero_iff (measurableSet_singleton x)).1 (h2.resolve_left hi)

/-- **A mixture with one component that can leave every set of probability 0.** The mixture has
finitely or countably many components, and both chains of a pair take the same one. Suppose that
every component leaves the probability `π` invariant and its coupled step couples it, and that the
chain starts in a set `A` that no component leaves. Let one component `j` with positive weight let
chains meet from most states. Let one component `i` with positive weight have an `a > 0` such that,
from every state in `A` and for every set `s` of probability 0 under `π`, one step ends outside `s`
with probability at least `a`. Then the law of the chain converges to `π` in total variation. The
other components can move from a point to a point. -/
theorem tendsto_variation_family_of_escape {A : Set X} (hstart : ∀ᵐ x ∂π₀, x ∈ A)
    (hA : MeasurableSet A) (hstay : ∀ i, ∀ x ∈ A, K i x Aᶜ = 0)
    {i : ι} (hi : γ {i} ≠ 0) {a : ℝ≥0∞} (ha : a ≠ 0)
    (hesc : ∀ x ∈ A, ∀ s, MeasurableSet s → π s = 0 → a ≤ K i x sᶜ)
    {j : ι} (hj : γ {j} ≠ 0) (hloc : MeetsLocally (Q j) π) :
    Tendsto (fun t => variation (chainLaw π₀ (mixture γ (family K)) t) π) atTop (𝓝 0) := by
  have := isMarkovKernel_family hK
  have := isMarkovKernel_mixture γ (family K)
  refine tendsto_variation_family_of_singularPart hK hπ hQ hj hloc
    (tendsto_singularPart_of_escape (invariant_mixture fun i => by simpa using hπ i).def hstart hA
      (fun x hx => ?_) (mul_ne_zero hi ha) fun x hx s hs hπs => ?_)
  · simp [mixture_family_apply x hA.compl, hstay _ x hx]
  · exact (mul_le_mul_right (hesc x hx s hs hπs) _).trans (mul_le_mixture_family i x hs.compl)

end Family

/-! ### Langevin and independence kernels -/

section Blend

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]
  [MeasurableSpace E] [BorelSpace E] {ι κ : Type*} (B : ι → E ≃L[ℝ] E) (h : ι → E → E)
  (q : κ → E → ℝ≥0∞) (f : E → ℝ≥0∞)

/-- The components of a mixture of Langevin and independence kernels on the target of density `f`.
The component `i : ι` is the Langevin kernel with the factor `B i` and the drift `h i`, which is
MALA, tamed MALA or, for `h i = 0`, the random walk. The component `k : κ` proposes from the density
`q k` and accepts with the ratio of the weights `f / q k`. The mixture of the automatic mode has one
component of each kind. -/
noncomputable def blend : ι ⊕ κ → Kernel E E :=
  Sum.elim (fun i => langevin (B i) (h i) f) fun k =>
    independence (volume.withDensity (q k)) fun e => f e.2 / q k e.2 / (f e.1 / q k e.1)

/-- The coupled components of `blend`: the reflection coupling of the proposals for a Langevin
component, one shared proposal for an independence component, and one uniform in both. -/
noncomputable def coupledBlend : ι ⊕ κ → Kernel (E × E) (E × E) :=
  Sum.elim (fun i => coupledLangevin (h i) (B i) f) fun k =>
    sharedIndependence (volume.withDensity (q k)) fun e => f e.2 / q k e.2 / (f e.1 / q k e.1)

variable {h q f} [hq1 : ∀ k, IsProbabilityMeasure (volume.withDensity (q k))]
  (hf : Measurable f) (hh : ∀ i, Measurable (h i)) (hq : ∀ k, Measurable (q k))
include hf hh hq

theorem isMarkovKernel_blend (c : ι ⊕ κ) : IsMarkovKernel (blend B h q f c) := by
  rcases c with i | k
  · have := hh i
    exact isMarkovKernel_metropolis _ (by fun_prop) (by fun_prop)
  · have := hq k
    exact isMarkovKernel_independence (by fun_prop)

omit hq1 in
theorem couples_blend (c : ι ⊕ κ) : Couples (blend B h q f c) (coupledBlend B h q f c) := by
  rcases c with i | k
  · exact couples_langevin (h i) (B i) hf (hh i)
  · have := hq k
    exact couples_independence (by fun_prop)

theorem invariant_blend (hf' : ∀ x, f x ≠ ∞) (hq' : ∀ k x, q k x ≠ ∞) (c : ι ⊕ κ) :
    (blend B h q f c).Invariant (volume.withDensity f) := by
  have := isMarkovKernel_blend B hf hh hq c
  refine Kernel.IsReversible.invariant ?_
  rcases c with i | k
  · exact isReversible_langevin (B i : E →L[ℝ] E) (h i) hf hf' (hh i)
  · exact isReversible_independence hf hf' (hq k) (hq' k)

omit hh in
-- An independence kernel reaches a set of probability 0 under its target only by staying.
theorem independence_sdiff_eq_zero (k : κ) {s : Set E} (hs : MeasurableSet s)
    (h0 : volume.withDensity f s = 0) (x : E) :
    independence (volume.withDensity (q k)) (fun e => f e.2 / q k e.2 / (f e.1 / q k e.1)) x
      (s \ {x}) = 0 := by
  have := hq k
  rw [independence_apply (by fun_prop) x (hs.diff (measurableSet_singleton x)) (by simp)]
  rw [withDensity_apply_eq_zero hf] at h0
  rw [setLIntegral_eq_zero_iff (hs.diff (measurableSet_singleton x)) (by fun_prop)]
  refine (withDensity_absolutelyContinuous _ _).ae_le ?_
  filter_upwards [measure_eq_zero_iff_ae_notMem.1 h0] with y hy hys
  have : f y = 0 := by_contra fun hc => hy ⟨hc, hys.1⟩
  simp [this]

variable [Countable ι] [Countable κ] [MeasurableSpace ι] [MeasurableSpace κ]
  [MeasurableSingletonClass ι] [MeasurableSingletonClass κ] {γ : Measure (ι ⊕ κ)}
  [IsProbabilityMeasure γ] {π₀ : Measure E} [IsProbabilityMeasure π₀]

/-- **A mixture of Langevin and independence kernels converges from every start.** The target has a
measurable density `f` that is finite at every point and has a finite and positive integral. The
components are those of `blend`, with invertible `B i`, measurable drifts `h i`, and proposal
densities `q k` that are measurable, finite and have integral 1. At least one Langevin component has
positive weight. Nothing is asked of the weights `f / q k`, and `q k` can vanish where `f` does not.
From every initial distribution, a single point included, the law of the chain converges to the
normalized target in total variation. -/
theorem tendsto_variation_blend (hf' : ∀ x, f x ≠ ∞) (h0 : ∫⁻ x, f x ≠ 0) (h1 : ∫⁻ x, f x ≠ ∞)
    (hq' : ∀ k x, q k x ≠ ∞) {i : ι} (hi : γ {.inl i} ≠ 0) :
    Tendsto (fun t => variation (chainLaw π₀ (mixture γ (family (blend B h q f))) t)
      (normalized volume f)) atTop (𝓝 0) := by
  have := isProbabilityMeasure_normalized h0 h1
  refine tendsto_variation_family (isMarkovKernel_blend B hf hh hq)
    (fun c => comp_normalized (invariant_blend B hf hh hq hf' hq' c)) (couples_blend B hf hh hq)
    (fun c s hs hπs => ae_of_all _ fun x => ?_) hi (ae_of_all _ fun x hx => ?_) hi
    ((meetsLocally_langevin (B i) hf h0 h1 (hh i)).normalized h0)
  · rw [normalized_null_iff h1] at hπs
    rcases c with i | k
    · exact (langevin_moves (B i) hf hf' h0 (hh i) x).1 s hs hπs
    · exact independence_sdiff_eq_zero hf hq k hs hπs x
  · exact (langevin_moves (B i) hf hf' h0 (hh i) x).2 ((normalized_null_iff h1 _).1 hx)

end Blend

end Telescopic
