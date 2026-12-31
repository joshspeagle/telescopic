import Telescopic.Convergence.Mixture

/-!
# A run through a warp

`Pullback` runs a kernel on the coordinates `u` with `x = T u`. This file compares the pairs of
such a run with the pairs in the coordinates `u`. When the start lies in the image of `T`, the
coordinates of the pairs are a replicate of the kernel in `u`, the pairs meet at the same time, and
the law of the chain in `x` is the image of that in `u`. `Summary.lean` concludes that what holds
for a run in `u` holds for the run in `x`.

Code: `src/telescopic/warps/pullback.py`.
-/

namespace Telescopic

open MeasureTheory ProbabilityTheory Filter Set
open scoped ENNReal Topology

variable {X U Ω : Type*} [MeasurableSpace X] [MeasurableSpace U] [MeasurableSpace Ω]
  {T : U → X} {S : X → U} {K : Kernel U U} {Q : Kernel (U × U) (U × U)} {π₀ : Measure X}

-- One step from a random state, seen through a map of the state and a map of the next state.
theorem map_compProd_of_ae {A B C D : Type*} [MeasurableSpace A] [MeasurableSpace B]
    [MeasurableSpace C] [MeasurableSpace D] {ρ : Measure A} [SFinite ρ] {κ : Kernel A B}
    [IsSFiniteKernel κ] {η : Kernel C D} [IsSFiniteKernel η] {f : A → C} {g : B → D}
    (hf : Measurable f) (hg : Measurable g) (h : ∀ᵐ x ∂ρ, (κ x).map g = η (f x)) :
    (ρ ⊗ₘ κ).map (Prod.map f g) = ρ.map f ⊗ₘ η := by
  refine Measure.ext_of_lintegral _ fun φ hφ => ?_
  rw [lintegral_map hφ (by fun_prop), Measure.lintegral_compProd (by fun_prop),
    Measure.lintegral_compProd hφ, lintegral_map hφ.lintegral_kernel_prod_right' hf]
  refine lintegral_congr_ae (h.mono fun x hx => ?_)
  beta_reduce
  rw [← hx, lintegral_map (by fun_prop) hg]
  rfl

theorem variation_map_map_le {ρ σ : Measure U} (hT : Measurable T) :
    variation (ρ.map T) (σ.map T) ≤ variation ρ σ := by
  refine iSup₂_le fun t ht => ?_
  rw [Measure.map_apply hT ht, Measure.map_apply hT ht]
  exact sub_le_variation (hT ht)

/-- The law of the chain of a pulled-back kernel is the image under `T` of the law of the chain in
the coordinates `u`, when `S` inverts `T` and almost every state of the start lies in the image
of `T`. -/
theorem chainLaw_pullback (hT : Measurable T) (hS : Measurable S)
    (hST : Function.LeftInverse S T) (hstart : ∀ᵐ x ∂π₀, T (S x) = x) (t : ℕ) :
    chainLaw π₀ (pullback T hS K) t = (chainLaw (π₀.map S) K t).map T := by
  induction t with
  | zero =>
    rw [chainLaw, chainLaw, Measure.map_map hT hS]
    exact (Measure.map_id.symm).trans (Measure.map_congr (hstart.mono fun x hx => hx.symm))
  | succ t ih =>
    rw [chainLaw, ih, chainLaw]
    refine Measure.ext fun s hs => ?_
    rw [Measure.bind_apply hs (Kernel.aemeasurable _),
      lintegral_map (Kernel.measurable_coe _ hs) hT, Measure.map_apply hT hs,
      Measure.bind_apply (hT hs) (Kernel.aemeasurable _)]
    refine lintegral_congr fun u => ?_
    rw [pullback_apply hT hS, hST, Measure.map_apply hT hs]

variable [MeasurableEq X] [MeasurableEq U] {L : ℕ} [IsMarkovKernel K] [IsMarkovKernel Q]

omit [IsMarkovKernel Q] in
theorem laneStep_pullback (hT : Measurable T) (hS : Measurable S) (t : ℕ) {x y : X}
    (hx : T (S x) = x) (hy : T (S y) = y) :
    laneStep (pullback T hS K) (pullback (Prod.map T T) (hS.prodMap hS) Q) L t (x, y) =
      (laneStep K Q L t (S x, S y)).map (Prod.map T T) := by
  have hTT := hT.prodMap hT
  have := isMarkovKernel_pullback hT hS K
  rcases lt_or_ge t L with ht | ht
  · rw [laneStep, laneStep, ite_eq_left ht, ite_eq_left ht, Kernel.parallelComp_apply,
      Kernel.parallelComp_apply, pullback_apply hT hS, Kernel.id_apply, Kernel.id_apply,
      ← Measure.map_prod_map _ _ hT hT, Measure.map_dirac' hT, hy]
  · by_cases hxy : x = y
    · subst hxy
      rw [laneStep_apply_eq ht, laneStep_apply_eq ht, pullback_apply hT hS,
        Measure.map_map (by fun_prop) hT, Measure.map_map hTT (by fun_prop)]
      rfl
    · have hne : S x ≠ S y := fun h => hxy (by rw [← hx, ← hy, h])
      rw [laneStep_apply_ne ht hxy, laneStep_apply_ne ht hne, pullback_apply hTT]
      rfl

namespace IsReplicate

variable {μ : Measure Ω} {W : ℕ → Ω → X × X} [IsProbabilityMeasure π₀]

omit [MeasurableEq U] [IsMarkovKernel Q] in
theorem measurableSet_image (hT : Measurable T) (hS : Measurable S) :
    MeasurableSet {z : X × X | T (S z.1) = z.1 ∧ T (S z.2) = z.2} :=
  (measurableSet_eq_fun (by fun_prop) (by fun_prop)).inter
    (measurableSet_eq_fun (by fun_prop) (by fun_prop))

-- A pair that starts in the image of `T` stays there.
theorem ae_mem_image (hT : Measurable T) (hS : Measurable S)
    (hST : Function.LeftInverse S T) (hstart : ∀ᵐ x ∂π₀, T (S x) = x)
    (hW : IsReplicate (pullback T hS K) (pullback (Prod.map T T) (hS.prodMap hS) Q) π₀ L μ W)
    (t : ℕ) : ∀ᵐ z ∂μ.map (W t), T (S z.1) = z.1 ∧ T (S z.2) = z.2 := by
  have hm := measurableSet_image hT hS
  induction t with
  | zero =>
    rw [ae_map_iff (hW.measurable 0).aemeasurable hm]
    have h1 := hW.fst_zero ▸ hstart
    have h2 := hW.snd_zero ▸ hstart
    exact (ae_of_ae_map (hW.measurable 0).fst.aemeasurable h1).and
      (ae_of_ae_map (hW.measurable 0).snd.aemeasurable h2)
  | succ t ih =>
    have := isMarkovKernel_pullback hT hS K
    have := isMarkovKernel_pullback (hT.prodMap hT) (hS.prodMap hS) Q
    rw [hW.map_succ]
    refine Measure.ae_comp_of_ae_ae hm (ih.mono fun z hz => ?_)
    rw [laneStep_pullback hT hS t hz.1 hz.2, ae_map_iff (by fun_prop) hm]
    exact ae_of_all _ fun u => ⟨congrArg T (hST _), congrArg T (hST _)⟩

/-- **The coordinates of a run through a warp are a run.** Let `T` be measurable with the measurable
left inverse `S`. Take a replicate `W` of the kernel `K` and its coupling `Q` run through the warp,
from a start that lies in the image of `T` with probability 1. Then the pairs `(S X, S Y)` are a
replicate of `K` and `Q` themselves, from the image of the start under `S` and with the same
lag. -/
theorem of_pullback (hT : Measurable T) (hS : Measurable S) (hST : Function.LeftInverse S T)
    (hstart : ∀ᵐ x ∂π₀, T (S x) = x)
    (hW : IsReplicate (pullback T hS K) (pullback (Prod.map T T) (hS.prodMap hS) Q) π₀ L μ W) :
    IsReplicate K Q (π₀.map S) L μ fun t ω => (S (W t ω).1, S (W t ω).2) where
  measurable t := by have := hW.measurable t; fun_prop
  fst_zero := by
    rw [← hW.fst_zero, Measure.map_map hS (hW.measurable 0).fst]
    rfl
  snd_zero := by
    rw [← hW.snd_zero, Measure.map_map hS (hW.measurable 0).snd]
    rfl
  step t := by
    have := hW.isProbabilityMeasure
    have hSS := hS.prodMap hS
    have hTT := hT.prodMap hT
    have hK := isMarkovKernel_pullback hT hS K
    have hQ := isMarkovKernel_pullback hTT hSS Q
    have h := map_compProd_of_ae (κ := laneStep (pullback T hS K)
      (pullback (Prod.map T T) (hS.prodMap hS) Q) L t) (η := laneStep K Q L t) hSS hSS
      ((hW.ae_mem_image hT hS hST hstart t).mono fun z hz => by
        rw [laneStep_pullback hT hS t hz.1 hz.2, Measure.map_map hSS hTT, Prod.map_comp_map,
          hST.comp_eq_id, Prod.map_id, Measure.map_id]
        rfl)
    rw [← hW.step t, Measure.map_map (hSS.prodMap hSS)
      ((hW.measurable t).prodMk (hW.measurable (t + 1))),
      Measure.map_map hSS (hW.measurable t)] at h
    exact h

-- The pairs of a run through a warp are the images of the pairs in the coordinates.
theorem ae_eq_image (hT : Measurable T) (hS : Measurable S)
    (hST : Function.LeftInverse S T) (hstart : ∀ᵐ x ∂π₀, T (S x) = x)
    (hW : IsReplicate (pullback T hS K) (pullback (Prod.map T T) (hS.prodMap hS) Q) π₀ L μ W) :
    ∀ᵐ ω ∂μ, ∀ t, T (S (W t ω).1) = (W t ω).1 ∧ T (S (W t ω).2) = (W t ω).2 :=
  ae_all_iff.2 fun t => ae_of_ae_map (hW.measurable t).aemeasurable
    (hW.ae_mem_image hT hS hST hstart t)

end IsReplicate

omit [MeasurableSpace X] [MeasurableSpace U] [MeasurableSpace Ω] [MeasurableEq X]
  [MeasurableEq U] in
theorem meetingTime_comp_injOn {W : ℕ → Ω → X × X} {ω : Ω}
    (h : ∀ t, T (S (W t ω).1) = (W t ω).1 ∧ T (S (W t ω).2) = (W t ω).2) :
    meetingTime L (fun t ω => (S (W t ω).1, S (W t ω).2)) ω = meetingTime L W ω := by
  have hiff : ∀ t, S (W t ω).1 = S (W t ω).2 ↔ (W t ω).1 = (W t ω).2 := fun t =>
    ⟨fun he => by rw [← (h t).1, ← (h t).2, he], fun he => by rw [he]⟩
  simp only [meetingTime, hiff]

/-! ### The density that the package gives the coordinates -/

section Density

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [FiniteDimensional ℝ E]
  [MeasurableSpace E] [BorelSpace E]

/-- **The pulled-back density gives the target.** Let `T` satisfy the conditions of
`map_pullback_density`: it is measurable and one-to-one, it has the derivative `T'` on a measurable
set `D` that holds almost every point, and `f` is 0 at almost every point outside `T(D)`. Then the
image under `T` of the normalized density `f(T u) |det T'(u)|` is the normalized density `f`, and
the two densities have the same integral. -/
theorem normalized_map_pullback {T : E → E} {T' : E → E →L[ℝ] E} (hTm : Measurable T)
    (hT : Function.Injective T) (m : Measure E) [m.IsAddHaarMeasure] {D : Set E}
    (hD : MeasurableSet D) (hD0 : m Dᶜ = 0) (hT' : ∀ u ∈ D, HasFDerivWithinAt T (T' u) D u)
    {f : E → ℝ≥0∞} (hsupp : ∀ᵐ x ∂m, x ∉ T '' D → f x = 0) :
    (normalized m fun u => f (T u) * ENNReal.ofReal |(T' u).det|).map T = normalized m f ∧
      ∫⁻ u, f (T u) * ENNReal.ofReal |(T' u).det| ∂m = ∫⁻ x, f x ∂m := by
  have h := map_pullback_density hTm hT m hD hD0 hT' hsupp
  have hint : ∫⁻ u, f (T u) * ENNReal.ofReal |(T' u).det| ∂m = ∫⁻ x, f x ∂m := by
    have h2 := congrArg (· univ) h
    simpa only [Measure.map_apply hTm MeasurableSet.univ, preimage_univ,
      withDensity_apply _ MeasurableSet.univ, Measure.restrict_univ] using h2
  exact ⟨by rw [normalized, normalized, Measure.map_smul _ hTm.aemeasurable, h, hint], hint⟩

end Density

end Telescopic
