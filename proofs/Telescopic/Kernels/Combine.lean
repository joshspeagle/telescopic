import Telescopic.Kernels.Coupling
import Mathlib.MeasureTheory.Function.Jacobian
import Mathlib.Probability.Kernel.Disintegration.StandardBorel
import Mathlib.Probability.Kernel.Invariance

/-!
# Kernels built from others: mixtures, Gibbs sweeps and warps

Three constructions turn kernels that leave the target invariant into new ones, and couplings of
their parts into couplings of the whole. A mixture picks one of several kernels at random, a Gibbs
sweep redraws one block of coordinates after another, and a warp runs a kernel on other coordinates.

The choice of a mixture must not depend on the state. The full conditionals of a Gibbs sweep must be
those of the target, which the code takes from its user. The file leaves out floating-point
arithmetic, so it does not cover a warp that rounds.

Code: `src/telescopic/kernels/mixture.py`, `src/telescopic/kernels/gibbs.py`,
`src/telescopic/warps/pullback.py`.
-/

namespace Telescopic

open MeasureTheory ProbabilityTheory Set
open scoped ENNReal

variable {X Y R U Θ : Type*} [MeasurableSpace X] [MeasurableSpace Y] [MeasurableSpace R]
  [MeasurableSpace U] [MeasurableSpace Θ]

/-! ### Mixtures -/

/-- The mixture of the kernels `K (θ, ·)`: draw `θ` from `ν`, whatever the state, and move by
`K (θ, ·)`. The index `θ` can be the component of a finite mixture or the jittered step size of a
trajectory. -/
noncomputable def mixture (ν : Measure Θ) (K : Kernel (Θ × X) Y) : Kernel X Y :=
  K ∘ₖ (Kernel.const X ν ×ₖ Kernel.id)

theorem mixture_apply {ν : Measure Θ} [SFinite ν] (K : Kernel (Θ × X) Y) (x : X) :
    mixture ν K x = K.sectL x ∘ₘ ν := by
  rw [mixture, Kernel.comp_apply, Kernel.prod_apply, Kernel.const_apply, Kernel.id_apply,
    Measure.prod_dirac, Measure.bind_map (by fun_prop) (Kernel.aemeasurable _)]
  rfl

theorem setLIntegral_mixture {ν : Measure Θ} [SFinite ν] {π : Measure X} [SFinite π]
    (K : Kernel (Θ × X) Y) (A : Set X) {B : Set Y} (hB : MeasurableSet B) :
    ∫⁻ x in A, mixture ν K x B ∂π = ∫⁻ θ, ∫⁻ x in A, K (θ, x) B ∂π ∂ν := by
  simp_rw [mixture_apply, Measure.bind_apply hB (Kernel.aemeasurable _), Kernel.sectL_apply]
  exact lintegral_lintegral_swap (f := fun x θ => K (θ, x) B)
    ((Kernel.measurable_coe K hB).comp measurable_swap).aemeasurable

theorem isMarkovKernel_mixture (ν : Measure Θ) [IsProbabilityMeasure ν] (K : Kernel (Θ × X) Y)
    [IsMarkovKernel K] : IsMarkovKernel (mixture ν K) := by unfold mixture; infer_instance

/-- A mixture of kernels that are reversible with respect to `π` is reversible with respect to
`π`. -/
theorem isReversible_mixture {ν : Measure Θ} [SFinite ν] {π : Measure X} [SFinite π]
    {K : Kernel (Θ × X) X} (h : ∀ θ, (K.sectR θ).IsReversible π) :
    (mixture ν K).IsReversible π := by
  intro A B hA hB
  rw [setLIntegral_mixture K A hB, setLIntegral_mixture K B hA]
  exact lintegral_congr fun θ => h θ hA hB

/-- A mixture of kernels that leave `π` invariant leaves `π` invariant. -/
theorem invariant_mixture {ν : Measure Θ} [IsProbabilityMeasure ν] {π : Measure X} [SFinite π]
    {K : Kernel (Θ × X) X} (h : ∀ θ, (K.sectR θ).Invariant π) : (mixture ν K).Invariant π := by
  ext s hs
  have h' (θ : Θ) : ∫⁻ x, K (θ, x) s ∂π = π s := by
    simpa [Measure.bind_apply hs (Kernel.aemeasurable _)] using congrArg (· s) (h θ).def
  rw [Measure.bind_apply hs (Kernel.aemeasurable _), ← setLIntegral_univ,
    setLIntegral_mixture K univ hs]
  simp [h']

/-- The coupled mixture gives both chains the same `θ`. When each `Q (θ, ·)` couples `K (θ, ·)`,
each chain moves by the mixture. -/
theorem couples_mixture {ν : Measure Θ} [SFinite ν] {K : Kernel (Θ × X) Y}
    {Q : Kernel (Θ × (X × X)) (Y × Y)} (h : ∀ θ, Couples (K.sectR θ) (Q.sectR θ)) :
    Couples (mixture ν K) (mixture ν Q) := by
  constructor <;> intro x y <;>
    rw [mixture_apply, mixture_apply, Measure.map_comp _ _ (by fun_prop)] <;>
    congr 1 <;> ext θ : 1 <;> rw [Kernel.map_apply _ (by fun_prop)]
  exacts [(h θ).fst x y, (h θ).snd x y]

/-- When every component keeps equal states equal, so does the mixture. -/
theorem faithful_mixture [MeasurableEq Y] {ν : Measure Θ} [SFinite ν]
    {Q : Kernel (Θ × (X × X)) (Y × Y)} (h : ∀ θ, Faithful (Q.sectR θ)) :
    Faithful (mixture ν Q) := by
  intro x
  rw [mixture_apply]
  exact Measure.ae_comp_of_ae_ae measurableSet_diagonal (ae_of_all _ fun θ => h θ x)

/-! ### Gibbs sweeps -/

/-- Redraw one block. The map `e` splits a state into the coordinates outside the block and the
block, and `c` gives the law of the block from the others. -/
noncomputable def redraw (e : X ≃ᵐ R × Y) (c : Kernel R Y) : Kernel X X :=
  moved (c.comap (fun x => (e x).1) (by fun_prop)) fun q => e.symm ((e q.1).1, q.2)

theorem isMarkovKernel_redraw (e : X ≃ᵐ R × Y) (c : Kernel R Y) [IsMarkovKernel c] :
    IsMarkovKernel (redraw e c) :=
  isMarkovKernel_moved _ (e.symm.measurable.comp (by fun_prop))

/-- Redrawing a block from its full conditional leaves the target invariant. The assumption says
that `c` is the full conditional: under `π`, the block given the other coordinates has the law
`c`. -/
theorem invariant_redraw {π : Measure X} [SFinite π] (e : X ≃ᵐ R × Y) {c : Kernel R Y}
    [IsMarkovKernel c] (h : π.map e = (π.map fun x => (e x).1) ⊗ₘ c) :
    (redraw e c).Invariant π := by
  ext s hs
  have hs' : MeasurableSet (e.symm ⁻¹' s) := e.symm.measurable hs
  rw [Measure.bind_apply hs (Kernel.aemeasurable _)]
  have hF : Measurable fun q : X × Y => e.symm ((e q.1).1, q.2) :=
    e.symm.measurable.comp (by fun_prop)
  have h1 : ∀ x, redraw e c x s = c (e x).1 (Prod.mk (e x).1 ⁻¹' (e.symm ⁻¹' s)) := fun x => by
    rw [redraw, moved_apply _ hF]
    exact Measure.map_apply (hF.comp measurable_prodMk_left) hs
  simp_rw [h1]
  have h2 : π s = π.map e (e.symm ⁻¹' s) := by
    rw [e.map_apply]; congr 1; ext x; simp
  rw [h2, h, Measure.compProd_apply hs',
    lintegral_map (Kernel.measurable_kernel_prodMk_left hs') (by fun_prop)]

/-- Full conditionals exist for every finite target whose block takes values in a standard Borel
space, such as `ℝ^k`, so the assumption of `invariant_redraw` can be met. -/
theorem exists_conditional {π : Measure X} [IsFiniteMeasure π] [StandardBorelSpace Y] [Nonempty Y]
    (e : X ≃ᵐ R × Y) : ∃ c : Kernel R Y, IsMarkovKernel c ∧
      π.map e = (π.map fun x => (e x).1) ⊗ₘ c := by
  refine ⟨(π.map e).condKernel, inferInstance, ?_⟩
  nth_rw 1 [← (π.map e).disintegrate (π.map e).condKernel]
  rw [Measure.fst, Measure.map_map measurable_fst e.measurable]
  rfl

/-- The coupled redraw of a block: the two draws come from a coupling `Γ` of the conditionals. -/
noncomputable def coupledRedraw (e : X ≃ᵐ R × Y) (Γ : Kernel (R × R) (Y × Y)) :
    Kernel (X × X) (X × X) :=
  moved (Γ.comap (Prod.map (fun x => (e x).1) fun x => (e x).1) (by fun_prop))
    (both fun q : X × Y => e.symm ((e q.1).1, q.2))

/-- Each chain of a coupled redraw moves by the single redraw. -/
theorem couples_redraw (e : X ≃ᵐ R × Y) {c : Kernel R Y} [IsSFiniteKernel c]
    {Γ : Kernel (R × R) (Y × Y)} [IsSFiniteKernel Γ] (h : Couples c Γ) :
    Couples (redraw e c) (coupledRedraw e Γ) :=
  (h.comap (f := fun x => (e x).1) (by fun_prop)).moved (e.symm.measurable.comp (by fun_prop))

/-- When the coupling of the conditionals gives equal draws from equal coordinates, the coupled
redraw keeps equal states equal. -/
theorem faithful_redraw [MeasurableEq X] (e : X ≃ᵐ R × Y) {Γ : Kernel (R × R) (Y × Y)}
    [IsSFiniteKernel Γ] (h : Faithful Γ) : Faithful (coupledRedraw e Γ) :=
  (h.comap (f := fun x => (e x).1) (by fun_prop)).moved (e.symm.measurable.comp (by fun_prop))

/-- Apply the kernels of a list in turn, the first one first. -/
noncomputable def sweep : List (Kernel X X) → Kernel X X
  | [] => Kernel.id
  | K :: l => sweep l ∘ₖ K

theorem isMarkovKernel_sweep {l : List (Kernel X X)} (h : ∀ K ∈ l, IsMarkovKernel K) :
    IsMarkovKernel (sweep l) := by
  induction l with
  | nil => unfold sweep; infer_instance
  | cons K l ih =>
    obtain ⟨_, hl⟩ := List.forall_mem_cons.1 h
    have := ih hl
    unfold sweep; infer_instance

/-- A sweep of kernels that leave `π` invariant leaves `π` invariant. -/
theorem invariant_sweep {π : Measure X} {l : List (Kernel X X)} (h : ∀ K ∈ l, K.Invariant π) :
    (sweep l).Invariant π := by
  induction l with
  | nil => exact Measure.bind_dirac
  | cons K l ih =>
    exact (ih fun K' hK' => h K' (List.mem_cons_of_mem _ hK')).comp (h K List.mem_cons_self)

/-- A sweep of coupled steps moves each chain by the sweep of the single steps. -/
theorem couples_sweep {l : List (Kernel X X × Kernel (X × X) (X × X))}
    (h : ∀ K ∈ l, Couples K.1 K.2) : Couples (sweep (l.map Prod.fst)) (sweep (l.map Prod.snd)) := by
  induction l with
  | nil =>
    refine ⟨fun x y => ?_, fun x y => ?_⟩ <;>
      simp [sweep, Kernel.id_apply, Measure.map_dirac' measurable_fst,
        Measure.map_dirac' measurable_snd]
  | cons K l ih =>
    exact (ih fun K' hK' => h K' (List.mem_cons_of_mem _ hK')).comp (h K List.mem_cons_self)

/-- A sweep of coupled steps that keep equal states equal does the same. -/
theorem faithful_sweep [MeasurableEq X] {l : List (Kernel (X × X) (X × X))}
    (h : ∀ K ∈ l, Faithful K) : Faithful (sweep l) := by
  induction l with
  | nil =>
    intro x
    rw [sweep, Kernel.id_apply, ae_dirac_iff measurableSet_diagonal]
  | cons K l ih =>
    exact (ih fun K' hK' => h K' (List.mem_cons_of_mem _ hK')).comp (h K List.mem_cons_self)

/-! ### Warps -/

/-- Run the kernel `K` of the coordinates `u` on `x = T u`: map `x` to `u = S x`, move `u` by `K`,
and map back by `T`. -/
noncomputable def pullback (T : U → X) {S : X → U} (hS : Measurable S) (K : Kernel U U) :
    Kernel X X :=
  (K.comap S hS).map T

theorem pullback_apply {T : U → X} (hT : Measurable T) {S : X → U} (hS : Measurable S)
    (K : Kernel U U) (x : X) : pullback T hS K x = (K (S x)).map T := by
  rw [pullback, Kernel.map_apply _ hT, Kernel.comap_apply]

theorem isMarkovKernel_pullback {T : U → X} (hT : Measurable T) {S : X → U} (hS : Measurable S)
    (K : Kernel U U) [IsMarkovKernel K] : IsMarkovKernel (pullback T hS K) :=
  Kernel.IsMarkovKernel.map _ hT

/-- If `K` leaves the law `π'` of `u` invariant, then the kernel through the warp leaves the law of
`T u` invariant. The map `S` need only invert `T` on the image of `T`. -/
theorem invariant_pullback {T : U → X} (hT : Measurable T) {S : X → U} (hS : Measurable S)
    (hST : Function.LeftInverse S T) {K : Kernel U U} {π' : Measure U} (h : K.Invariant π') :
    (pullback T hS K).Invariant (π'.map T) := by
  ext s hs
  rw [Measure.bind_apply hs (Kernel.aemeasurable _),
    lintegral_map (Kernel.measurable_coe _ hs) hT]
  simp_rw [pullback_apply hT hS, Measure.map_apply hT hs, hST _]
  rw [← Measure.bind_apply (hT hs) (Kernel.aemeasurable _), h.def]

/-- A coupling of `K` becomes a coupling of the kernel through the warp. -/
theorem couples_pullback {T : U → X} (hT : Measurable T) {S : X → U} (hS : Measurable S)
    {K : Kernel U U} {Q : Kernel (U × U) (U × U)} (h : Couples K Q) :
    Couples (pullback T hS K) (pullback (Prod.map T T) (hS.prodMap hS) Q) := by
  constructor <;> intro x y <;>
    rw [pullback_apply (hT.prodMap hT), pullback_apply hT,
      Measure.map_map (by fun_prop) (hT.prodMap hT)]
  · rw [Prod.map_apply, ← h.fst, Measure.map_map hT measurable_fst]; rfl
  · rw [Prod.map_apply, ← h.snd, Measure.map_map hT measurable_snd]; rfl

/-- When `Q` keeps equal states equal, so does the coupled kernel through the warp. -/
theorem faithful_pullback [MeasurableEq X] {T : U → X} (hT : Measurable T) {S : X → U}
    (hS : Measurable S) {Q : Kernel (U × U) (U × U)} (h : Faithful Q) :
    Faithful (pullback (Prod.map T T) (hS.prodMap hS) Q) := by
  intro x
  rw [pullback_apply (hT.prodMap hT), ae_map_iff (by fun_prop) measurableSet_diagonal]
  filter_upwards [h (S x)] with p hp
  simp [hp]

/-- Two chains meet in `x` exactly when they meet in `u`, so the warp keeps the probability of a
meeting. -/
theorem pullback_meet [MeasurableEq X] {T : U → X} (hT : Measurable T) {S : X → U}
    (hS : Measurable S) (hST : Function.LeftInverse S T) (Q : Kernel (U × U) (U × U))
    (p : X × X) : pullback (Prod.map T T) (hS.prodMap hS) Q p {q | q.1 = q.2} =
      Q (Prod.map S S p) {q | q.1 = q.2} := by
  rw [pullback_apply (hT.prodMap hT)]
  refine (Measure.map_apply (hT.prodMap hT) measurableSet_diagonal).trans (congrArg _ ?_)
  ext q
  exact hST.injective.eq_iff

section Density

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [FiniteDimensional ℝ E]
  [MeasurableSpace E] [BorelSpace E]

/-- The density that the package gives the coordinates `u` is right. Let `T` be measurable and
one-to-one, with the derivative `T'` on a measurable set `D` that holds almost every point, and let
the density `f` be zero at almost every point outside `T(D)`. If `u` has the density `f(T u) |det
T'(u)|`, then `x = T u` has the density `f`. The set `D` leaves out the points where a warp has a
kink. -/
theorem map_pullback_density {T : E → E} {T' : E → E →L[ℝ] E} (hTm : Measurable T)
    (hT : Function.Injective T) (μ : Measure E) [μ.IsAddHaarMeasure] {D : Set E}
    (hD : MeasurableSet D) (hD0 : μ Dᶜ = 0) (hT' : ∀ u ∈ D, HasFDerivWithinAt T (T' u) D u)
    {f : E → ℝ≥0∞} (hsupp : ∀ᵐ x ∂μ, x ∉ T '' D → f x = 0) :
    (μ.withDensity fun u => f (T u) * ENNReal.ofReal |(T' u).det|).map T = μ.withDensity f := by
  have hμ : μ.restrict D = μ := Measure.restrict_eq_self_of_ae_mem hD0
  ext s hs
  rw [Measure.map_apply hTm hs, withDensity_apply _ (hTm hs), withDensity_apply _ hs,
    ← lintegral_indicator (hTm hs), ← lintegral_indicator hs]
  calc ∫⁻ u, (T ⁻¹' s).indicator (fun u => f (T u) * ENNReal.ofReal |(T' u).det|) u ∂μ
      = ∫⁻ u in D, ENNReal.ofReal |(T' u).det| * s.indicator f (T u) ∂μ := by
        rw [hμ]
        exact lintegral_congr fun u => by by_cases h : T u ∈ s <;> simp [h, mul_comm]
    _ = ∫⁻ x in T '' D, s.indicator f x ∂μ :=
        (lintegral_image_eq_lintegral_abs_det_fderiv_mul μ hD hT' hT.injOn _).symm
    _ = ∫⁻ x, s.indicator f x ∂μ := by
        rw [← lintegral_indicator (measurable_image_of_fderivWithin hD hT' hT.injOn)]
        exact lintegral_congr_ae <| hsupp.mono fun x hx => by
          by_cases h : x ∈ T '' D <;> simp [indicator, h, hx]

end Density

end Telescopic
