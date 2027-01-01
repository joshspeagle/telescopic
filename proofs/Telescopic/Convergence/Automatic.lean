import Telescopic.Convergence.Summary
import Telescopic.Convergence.Warp

/-!
# The runs of the automatic mode

The automatic mode runs a Langevin kernel or its mixture with an independence kernel, and it runs
the mixture through a warp when it finds one that fits. In one strategy a tenth of the steps are
those of HMC without the warp. This file states `RunConverges` for these runs. Without HMC, the
start and the proposal densities are arbitrary. With HMC, its random walk has to be accepted with a
probability that is bounded below.

The settings of the kernels, the warp and the weights are fixed before the run. The file leaves out
how the package chooses them, and floating-point arithmetic.

Code: `src/telescopic/auto.py`, `src/telescopic/_strategies.py`,
`src/telescopic/warps/pullback.py`.
-/

namespace Telescopic

open MeasureTheory ProbabilityTheory Filter Set
open scoped ENNReal NNReal Topology

variable {Ω : Type*} [MeasurableSpace Ω] {L : ℕ} {μ : Measure Ω}

/-! ### Through a warp -/

section Warp

variable {X U : Type*} [MeasurableSpace X] [MeasurableSpace U] [MeasurableEq X] [MeasurableEq U]
  {T : U → X} {S : X → U} {K : Kernel U U} [IsMarkovKernel K] {Q : Kernel (U × U) (U × U)}
  [IsMarkovKernel Q] {π₀ : Measure X} [IsProbabilityMeasure π₀] {W : ℕ → Ω → X × X}

/-- **What holds in the coordinates holds through the warp.** Let `T` be measurable with the
measurable left inverse `S`, and let the start `π₀` lie in the image of `T` with probability 1. Let
`W` be a replicate of the kernel `K` and its coupling `Q` run through the warp. If `RunConverges`
holds in the coordinates `u = S x`, for the pairs `(S X, S Y)`, the start `S(π₀)` and the target
`π'`, then it holds for `W`, with the start `π₀` and the target `T(π')`. By
`IsReplicate.of_pullback` the pairs `(S X, S Y)` are a replicate of `K` and `Q`, so the results for
runs without a warp give the assumption. -/
theorem RunConverges.pullback (hT : Measurable T) (hS : Measurable S)
    (hST : Function.LeftInverse S T) (hstart : ∀ᵐ x ∂π₀, T (S x) = x)
    (hW : IsReplicate (pullback T hS K) (pullback (Prod.map T T) (hS.prodMap hS) Q) π₀ L μ W)
    {π' : Measure U}
    (hrun : RunConverges K (π₀.map S) π' L μ fun t ω => (S (W t ω).1, S (W t ω).2)) :
    RunConverges (pullback T hS K) π₀ (π'.map T) L μ W := by
  have himage := hW.ae_eq_image hT hS hST hstart
  have hmeet := himage.mono fun ω hω => meetingTime_comp_injOn (L := L) hω
  have hlaw := fun t => chainLaw_pullback (K := K) hT hS hST hstart t
  refine ⟨?_, ?_, fun A hA h p q hq hqp hh M hM hmom htail => ?_⟩
  · refine tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds hrun.tendsto_variation
      (fun _ => zero_le) fun t => ?_
    beta_reduce
    rw [hlaw t]
    exact variation_map_map_le hT
  · filter_upwards [hrun.meets, hmeet] with ω h1 h2
    rwa [← h2]
  · have hp : p ≠ 0 := (zero_lt_one.trans (hq.trans_lt hqp)).ne'
    have hest : replicateEstimate A L W h =ᵐ[μ]
        replicateEstimate A L (fun t ω => (S (W t ω).1, S (W t ω).2)) fun u => h (T u) := by
      filter_upwards [himage, hmeet] with ω h1 h2
      simp [replicateEstimate, h2, Telescopic.estimate, lagDiff, pathX, pathY, h1]
    have hmom' : ∀ t, eLpNorm (fun u => h (T u)) p (chainLaw (π₀.map S) K t) ≤ M := fun t => by
      have h1 := hmom t
      rw [hlaw t] at h1
      have h2 : MemLp h p ((chainLaw (π₀.map S) K t).map T) :=
        (memLp_iff_eLpNorm_of_ne_zero hp).2 (h1.trans_lt hM.lt_top)
      rwa [eLpNorm_map_measure h2.aestronglyMeasurable hT.aemeasurable] at h1
    have htail' : ∑' t : ℕ, μ {ω | (t : ℕ∞) < meetingTime L
        (fun t ω => (S (W t ω).1, S (W t ω).2)) ω} ^ (1 / q.toReal - 1 / p.toReal) ≠ ∞ := by
      convert htail using 4 with t
      refine measure_congr (hmeet.mono fun ω hω => ?_)
      rw [mem_ofPred_eq, mem_ofPred_eq, hω]
    obtain ⟨h1, h2⟩ := hrun.estimate A hA (fun u => h (T u)) p q hq hqp
      ((memLp_map_measure_iff hh.aestronglyMeasurable hT.aemeasurable).1 hh) M hM hmom' htail'
    refine ⟨(memLp_congr_ae hest).2 h1, ?_⟩
    rw [integral_congr_ae hest, h2, integral_map hT.aemeasurable hh.aestronglyMeasurable]

end Warp

/-! ### Mixtures of Langevin and independence kernels -/

section Blend

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]
  [MeasurableSpace E] [BorelSpace E] {ι κ : Type*} [Countable ι] [Countable κ] [MeasurableSpace ι]
  [MeasurableSpace κ] [MeasurableSingletonClass ι] [MeasurableSingletonClass κ]
  (B : ι → E ≃L[ℝ] E) {h : ι → E → E} {q : κ → E → ℝ≥0∞} {f : E → ℝ≥0∞}
  [∀ k, IsProbabilityMeasure (volume.withDensity (q k))] {γ : Measure (ι ⊕ κ)}
  [IsProbabilityMeasure γ] {π₀ : Measure E} [IsProbabilityMeasure π₀] {W : ℕ → Ω → E × E}

/-- **A mixture of Langevin and independence kernels, from every start.** The density `f` of the
target is measurable, finite at every point, and has a finite and positive integral. The components
are those of `blend`: Langevin kernels with invertible factors `B i` and measurable drifts `h i`,
and independence kernels with proposal densities `q k` that are measurable, finite and have
integral 1. The two chains of a pair take the same component, and at least one Langevin component
has positive weight. The lag is at least 1. The start is arbitrary, the weights `f / q k` can be
unbounded, and `q k` can vanish where `f` does not. This covers the unwarped mixtures of the
automatic mode, a Langevin kernel alone, and the random walk. -/
theorem runConverges_blend (hf : Measurable f) (hf' : ∀ x, f x ≠ ∞) (h0 : ∫⁻ x, f x ≠ 0)
    (h1 : ∫⁻ x, f x ≠ ∞) (hh : ∀ i, Measurable (h i)) (hq : ∀ k, Measurable (q k))
    (hq' : ∀ k x, q k x ≠ ∞) {i : ι} (hi : γ {.inl i} ≠ 0)
    (hW : IsReplicate (mixture γ (family (blend B h q f)))
      (mixture γ (family (coupledBlend B h q f))) π₀ L μ W) (hL : 1 ≤ L) :
    RunConverges (mixture γ (family (blend B h q f))) π₀ (normalized volume f) L μ W :=
  have := isProbabilityMeasure_normalized h0 h1
  have := isMarkovKernel_family (isMarkovKernel_blend B hf hh hq)
  have := isMarkovKernel_mixture γ (family (blend B h q f))
  have hQ := couples_family (ν := γ) (couples_blend B hf hh hq)
  have := hQ.isMarkovKernel
  runConverges_of_variation hQ.isCoupling hW hL
    (.family (Q := coupledBlend B h q f) hi
      ((meetsLocally_langevin (B i) hf h0 h1 (hh i)).normalized h0))
    (tendsto_variation_blend B hf hh hq hf' h0 h1 hq' hi)

/-- **The same mixture through a warp.** The target in `x` has the density `f`, finite at every
point, with a finite and positive integral. The warp `T` is measurable and one-to-one, with the
measurable left inverse `S`. It has the derivative `T'` on a measurable set `D` that holds almost
every point, and `f` is 0 at almost every point outside `T(D)`. The kernel is the mixture of
`runConverges_blend` in the coordinates `u`, on the density `f(T u) |det T'(u)|`, which is
measurable, and the coupling is that of the mixture. The start lies in the image of `T` with
probability 1 and is otherwise arbitrary. The lag is at least 1. Then `RunConverges` holds for the
run in `x`, with the target `f`, normalized. This theorem and `runConverges_blend` cover the runs of
the automatic mode that do not use HMC. -/
theorem runConverges_pullback_blend (hf' : ∀ x, f x ≠ ∞) (h0 : ∫⁻ x, f x ≠ 0)
    (h1 : ∫⁻ x, f x ≠ ∞) {T S : E → E} {T' : E → E →L[ℝ] E}
    (hT : Measurable T) (hS : Measurable S) (hST : Function.LeftInverse S T) {D : Set E}
    (hD : MeasurableSet D) (hD0 : volume Dᶜ = 0) (hT' : ∀ u ∈ D, HasFDerivWithinAt T (T' u) D u)
    (hsupp : ∀ᵐ x, x ∉ T '' D → f x = 0) {p : E → ℝ≥0∞}
    (hp : p = fun u => f (T u) * ENNReal.ofReal |(T' u).det|) (hpm : Measurable p)
    (hh : ∀ i, Measurable (h i)) (hq : ∀ k, Measurable (q k)) (hq' : ∀ k u, q k u ≠ ∞) {i : ι}
    (hi : γ {.inl i} ≠ 0) (hstart : ∀ᵐ x ∂π₀, T (S x) = x)
    (hW : IsReplicate (pullback T hS (mixture γ (family (blend B h q p))))
      (pullback (Prod.map T T) (hS.prodMap hS) (mixture γ (family (coupledBlend B h q p))))
      π₀ L μ W) (hL : 1 ≤ L) :
    RunConverges (pullback T hS (mixture γ (family (blend B h q p)))) π₀ (normalized volume f)
      L μ W := by
  obtain ⟨hmap, hint⟩ := normalized_map_pullback hT hST.injective volume hD hD0 hT' hsupp
  rw [← hp] at hmap
  have hint' : ∫⁻ u, p u = ∫⁻ x, f x := by rw [hp, hint]
  have := isMarkovKernel_family (isMarkovKernel_blend B hpm hh hq)
  have := isMarkovKernel_mixture γ (family (blend B h q p))
  have := (couples_family (ν := γ) (couples_blend B hpm hh hq)).isMarkovKernel
  have : IsProbabilityMeasure (π₀.map S) := 
    (Measure.isProbabilityMeasure_map_iff hS.aemeasurable).2 inferInstance
  rw [← hmap]
  exact .pullback hT hS hST hstart hW (runConverges_blend B hpm
    (fun u => hp ▸ ENNReal.mul_ne_top (hf' _) ENNReal.ofReal_ne_top) (hint' ▸ h0) (hint' ▸ h1) hh hq
    hq' hi (hW.of_pullback hT hS hST hstart) hL)

end Blend

/-! ### Another kernel beside HMC -/

/-- **A mixture with one component that can leave every set of probability 0.** The kernels, the
target `π` and the start are as in `tendsto_variation_family_of_escape`, the two chains of a pair
take the same component, and the lag is at least 1. -/
theorem runConverges_family_of_escape {ι X : Type*} [Countable ι] [MeasurableSpace ι]
    [MeasurableSingletonClass ι] [MeasurableSpace X] [MeasurableEq X] {γ : Measure ι}
    [IsProbabilityMeasure γ] {K : ι → Kernel X X} {Q : ι → Kernel (X × X) (X × X)}
    {π₀ π : Measure X} [IsProbabilityMeasure π₀] [IsProbabilityMeasure π] {W : ℕ → Ω → X × X}
    (hK : ∀ i, IsMarkovKernel (K i)) (hπ : ∀ i, (K i).Invariant π)
    (hQ : ∀ i, Couples (K i) (Q i)) {A : Set X} (hstart : ∀ᵐ x ∂π₀, x ∈ A)
    (hA : MeasurableSet A) (hstay : ∀ i, ∀ x ∈ A, K i x Aᶜ = 0) {i : ι} (hi : γ {i} ≠ 0)
    {a : ℝ≥0∞} (ha : a ≠ 0) (hesc : ∀ x ∈ A, ∀ s, MeasurableSet s → π s = 0 → a ≤ K i x sᶜ)
    {j : ι} (hj : γ {j} ≠ 0) (hloc : MeetsLocally (Q j) π)
    (hW : IsReplicate (mixture γ (family K)) (mixture γ (family Q)) π₀ L μ W) (hL : 1 ≤ L) :
    RunConverges (mixture γ (family K)) π₀ π L μ W :=
  have := isMarkovKernel_family hK
  have := isMarkovKernel_mixture γ (family K)
  have hC := couples_family (ν := γ) hQ
  have := hC.isMarkovKernel
  runConverges_of_variation hC.isCoupling hW hL (hloc.family hj)
    (tendsto_variation_family_of_escape hK hπ hQ hstart hA hstay hi ha hesc hj hloc)

section Beside

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]
  [MeasurableSpace E] [BorelSpace E] (B : E ≃L[ℝ] E) {g : E → E} {f : E → ℝ≥0∞} {π₀ : Measure E}
  [IsProbabilityMeasure π₀] {W : ℕ → Ω → E × E} (C : E →L[ℝ] E) (n : ℕ) (ν : Measure ℝ)
  [IsProbabilityMeasure ν] (γ : Measure Bool) [IsProbabilityMeasure γ]

/-- **Any kernel beside HMC, from every start.** The target has a measurable density `f`, finite at
every point, with a finite and positive integral. A step is one of the kernel `P` or, with positive
probability, one of HMC, and both chains of a pair take the same one. The kernel `P` leaves the
target invariant and `Q` couples it, and nothing else is asked of them. HMC takes its random-walk
step with positive probability, and from every state that step is accepted with probability at least
`a > 0`. The lag is at least 1. The start is arbitrary. This covers the strategy that runs a mixture
through a warp and a tenth of its steps with HMC. The factor `B` of the random walk is invertible.
-/
theorem runConverges_beside_hmc (hf : Measurable f) (hf' : ∀ x, f x ≠ ∞) (h0 : ∫⁻ x, f x ≠ 0)
    (h1 : ∫⁻ x, f x ≠ ∞) (hg : Measurable g) (hγ : γ {false} ≠ 0) {a : ℝ≥0∞} (ha : a ≠ 0)
    (hacc : ∀ x, a ≤ walkAcceptance B f x) {P : Kernel E E} [IsMarkovKernel P]
    {Q : Kernel (E × E) (E × E)} (hP : P.Invariant (normalized volume f)) (hQ : Couples P Q)
    {δ : Measure Bool} [IsProbabilityMeasure δ] (hδ : δ {false} ≠ 0)
    (hW : IsReplicate (mixture δ (family fun b => bif b then P else hmc C g f n B ν γ))
      (mixture δ (family fun b => bif b then Q else coupledHmc C g f n B ν γ)) π₀ L μ W)
    (hL : 1 ≤ L) :
    RunConverges (mixture δ (family fun b => bif b then P else hmc C g f n B ν γ)) π₀
      (normalized volume f) L μ W := by
  have := isProbabilityMeasure_normalized h0 h1
  have hH := isMarkovKernel_hmc C g n hf hg (B : E →L[ℝ] E) ν γ
  have hM : ∀ b, IsMarkovKernel (bif b then P else hmc C g f n B ν γ) := by
    rintro (_ | _) <;> assumption
  have hI : ∀ b, (bif b then P else hmc C g f n B ν γ).Invariant (normalized volume f) := by
    rintro (_ | _)
    exacts [comp_normalized (invariant_hmc C g n hf hg hf' (B : E →L[ℝ] E) ν γ), hP]
  have hC : ∀ b, Couples (bif b then P else hmc C g f n B ν γ)
      (bif b then Q else coupledHmc C g f n B ν γ) := by
    rintro (_ | _)
    exacts [couples_hmc C g n hf hg B ν γ, hQ]
  refine runConverges_family_of_escape hM hI hC (ae_of_all _ mem_univ) .univ (by simp) hδ
    (mul_ne_zero hγ ha) (fun x _ s hs hπs => ?_) hδ
    ((meetsLocally_hmc B C g n hf h0 h1 ν hγ).normalized h0) hW hL
  exact (mul_le_mul_right (hacc x) _).trans
    (mul_walkAcceptance_le_hmc B C n ν γ hf hg x hs ((normalized_null_iff h1 s).1 hπs))

end Beside

end Telescopic
