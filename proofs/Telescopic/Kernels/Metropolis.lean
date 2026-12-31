import Telescopic.Kernels.Coupling
import Telescopic.Kernels.Uniform
import Mathlib.Probability.Kernel.Composition.WithDensity
import Mathlib.Probability.Kernel.Invariance

/-!
# Metropolis-Hastings steps

A Metropolis-Hastings step draws a proposal and accepts it with a probability that makes the target
invariant. This file proves the invariance once, for a proposal given by a map `S` of the state and
its random numbers that undoes itself. The swap of the two points gives the usual step with
proposal densities, and `Leapfrog.lean` takes for `S` a trajectory followed by a change of sign of
the momentum. The form with such a map is that of Tierney (1998) and Andrieu, Lee and
Livingstone (2020).

The ratio takes the place of `exp(log_alpha)`, with values in `[0, ∞]`. The convention `0 / 0 = 0`
is the code's rule that a NaN ratio rejects, and `c / 0 = ∞` its rule that a chain outside the
support accepts any proposal inside.

Code: `src/telescopic/kernels/metropolis.py`, `MetropolisHastings.step` and `.coupled_step`.
-/

namespace Telescopic

open MeasureTheory ProbabilityTheory Set
open scoped ENNReal unitInterval

variable {X V : Type*} [MeasurableSpace X] [MeasurableSpace V]

open Classical in
/-- The acceptance test: go to `next (x, v)` when the uniform number `u` is below the ratio
`r (x, v)`, and stay at `x` otherwise. The code writes the test as `log u < log_alpha`. -/
noncomputable def settle (next : X × V → X) (r : X × V → ℝ≥0∞) (p : X × (V × I)) : X :=
  if ENNReal.ofReal p.2.2 < r (p.1, p.2.1) then next (p.1, p.2.1) else p.1

/-- One Metropolis-Hastings step: draw `v` from `κ x` and a uniform `u`, propose `next (x, v)`, and
accept it when `u < r (x, v)`. -/
noncomputable def metropolis (κ : Kernel X V) (next : X × V → X) (r : X × V → ℝ≥0∞) :
    Kernel X X :=
  moved (κ ×ₖ Kernel.const X volume) (settle next r)

/-- The random numbers of a coupled step: a coupled pair of draws, and one uniform for both. -/
noncomputable def sharedUniform (Γ : Kernel (X × X) (V × V)) :
    Kernel (X × X) ((V × I) × (V × I)) :=
  (Γ ×ₖ Kernel.const _ (volume : Measure I)).map fun q => ((q.1.1, q.2), (q.1.2, q.2))

/-- One coupled step: each chain proposes from its half of a coupled pair of draws, and both use the
same uniform for their acceptance tests. -/
noncomputable def coupledMetropolis (Γ : Kernel (X × X) (V × V)) (next : X × V → X)
    (r : X × V → ℝ≥0∞) : Kernel (X × X) (X × X) :=
  moved (sharedUniform Γ) (both (settle next r))

@[fun_prop]
theorem measurable_settle {next : X × V → X} {r : X × V → ℝ≥0∞} (hnext : Measurable next)
    (hr : Measurable r) : Measurable (settle next r) := by
  unfold settle
  exact Measurable.ite (measurableSet_lt (by fun_prop) (by fun_prop)) (by fun_prop) (by fun_prop)

theorem metropolis_apply (κ : Kernel X V) [IsSFiniteKernel κ] {next : X × V → X}
    {r : X × V → ℝ≥0∞} (hnext : Measurable next) (hr : Measurable r) (x : X) {s : Set X}
    (hs : MeasurableSet s) :
    metropolis κ next r x s = ∫⁻ v, min 1 (r (x, v)) * s.indicator 1 (next (x, v))
      + (1 - min 1 (r (x, v))) * s.indicator 1 x ∂κ x := by
  have hm := measurable_settle hnext hr
  have hs' : MeasurableSet ((fun n => settle next r (x, n)) ⁻¹' s) := hs.preimage (by fun_prop)
  rw [metropolis, moved_apply _ hm, Measure.map_apply (by fun_prop) hs, Kernel.prod_apply,
    Kernel.const_apply, Measure.prod_apply hs']
  refine lintegral_congr fun v => ?_
  rw [← lintegral_indicator_one (hs'.preimage measurable_prodMk_left)]
  change ∫⁻ u, s.indicator 1 (settle next r (x, (v, u))) = _
  exact lintegral_uniform (fun u hu => by simp [settle, hu]) fun u hu => by simp [settle, hu]

theorem isMarkovKernel_metropolis (κ : Kernel X V) [IsMarkovKernel κ] {next : X × V → X}
    {r : X × V → ℝ≥0∞} (hnext : Measurable next) (hr : Measurable r) :
    IsMarkovKernel (metropolis κ next r) :=
  isMarkovKernel_moved _ (measurable_settle hnext hr)

/-! ### Invariance -/

/-- The accepted moves decide the balance. Let `S` send a state and its random numbers to another
such pair and undo itself, and let the step propose the state of `S (x, v)`. If `S` keeps the law of
the accepted pairs, which is that of `(x, v)` weighted by the probability `min(1, r)` of acceptance,
then the step is reversible with respect to `π`. -/
theorem isReversible_of_flow {π : Measure X} [SFinite π] {κ : Kernel X V} [IsMarkovKernel κ]
    {S : X × V → X × V} (hS : Measurable S) (hSS : ∀ e, S (S e) = e) {r : X × V → ℝ≥0∞}
    (hr : Measurable r)
    (hflow : MeasurePreserving S ((π ⊗ₘ κ).withDensity fun e => min 1 (r e))
      ((π ⊗ₘ κ).withDensity fun e => min 1 (r e))) :
    (metropolis κ (fun e => (S e).1) r).IsReversible π := by
  have hE {A B : Set X} (hA : MeasurableSet A) (hB : MeasurableSet B) :
      MeasurableSet {e : X × V | e.1 ∈ A ∧ (S e).1 ∈ B} :=
    (measurable_fst hA).inter ((measurable_fst.comp hS) hB)
  have key {A B : Set X} (hA : MeasurableSet A) (hB : MeasurableSet B) :
      ∫⁻ x in A, metropolis κ (fun e => (S e).1) r x B ∂π =
        (π ⊗ₘ κ).withDensity (fun e => min 1 (r e)) {e | e.1 ∈ A ∧ (S e).1 ∈ B}
        + ∫⁻ e, (1 - min 1 (r e)) * (A ∩ B).indicator 1 e.1 ∂(π ⊗ₘ κ) := by
    rw [withDensity_apply _ (hE hA hB), ← lintegral_indicator (hE hA hB),
      ← lintegral_add_left (by measurability), Measure.lintegral_compProd ?_,
      ← lintegral_indicator hA]
    · refine lintegral_congr fun x => ?_
      by_cases hx : x ∈ A
      · rw [indicator_of_mem hx, metropolis_apply κ (by fun_prop) hr x hB]
        refine lintegral_congr fun v => ?_
        by_cases h1 : (S (x, v)).1 ∈ B <;> by_cases h2 : x ∈ B <;> simp [indicator, hx, h1, h2]
      · rw [indicator_of_notMem hx]
        simp [indicator, hx]
    · have := (measurable_one (α := ℝ≥0∞) (β := X)).indicator (hA.inter hB)
      exact ((measurable_const.min hr).indicator (hE hA hB)).add (by fun_prop)
  intro A B hA hB
  rw [key hA hB, key hB hA, inter_comm A B]
  congr 1
  rw [← hflow.measure_preimage (hE hA hB).nullMeasurableSet]
  congr 1
  ext e
  simp [hSS, and_comm]

/-- The Metropolis-Hastings ratio of a map `S` that undoes itself. Let `ρ` be a measure on pairs of
a state and its random numbers that `S` keeps, such as volume, and let `g` be the density of the
pairs with respect to `ρ`, finite everywhere. The step that proposes the state of `S e` and accepts
it with the ratio `g (S e) / g e` is reversible with respect to `π`. The step may also reject every
pair outside a set `G`, if `S` keeps `G` wherever the density is positive at both ends. The ratio
can have other values on a set of pairs that the step draws with probability zero. -/
theorem isReversible_metropolis {π : Measure X} [SFinite π] {κ : Kernel X V} [IsMarkovKernel κ]
    {S : X × V → X × V} {ρ : Measure (X × V)} (hS : MeasurePreserving S ρ ρ)
    (hSS : ∀ e, S (S e) = e) {g : X × V → ℝ≥0∞} (hg : Measurable g) (hg' : ∀ e, g e ≠ ∞)
    (hπ : π ⊗ₘ κ = ρ.withDensity g) {G : Set (X × V)} (hG : MeasurableSet G)
    (hSG : ∀ e, g e ≠ 0 → g (S e) ≠ 0 → e ∈ G → S e ∈ G) {r : X × V → ℝ≥0∞} (hr : Measurable r)
    (hrg : r =ᵐ[π ⊗ₘ κ] G.indicator fun e => g (S e) / g e) :
    (metropolis κ (fun e => (S e).1) r).IsReversible π := by
  have hSm := hS.measurable
  refine isReversible_of_flow hSm hSS hr ?_
  set F : X × V → ℝ≥0∞ := G.indicator fun e => min (g e) (g (S e)) with hF
  have hm : Measurable F := Measurable.indicator (by fun_prop) hG
  have hw : (π ⊗ₘ κ).withDensity (fun e => min 1 (r e)) = ρ.withDensity F := by
    rw [withDensity_congr_ae (hrg.mono fun e he => congrArg (min 1) he), hπ,
      ← withDensity_mul _ hg (measurable_const.min (Measurable.indicator (by fun_prop) hG))]
    congr 1
    ext e
    by_cases he : e ∈ G
    · simp only [hF, Pi.mul_apply, indicator_of_mem he]
      by_cases h0 : g e = 0
      · simp [h0]
      · rw [mul_min, mul_one, ENNReal.mul_div_cancel h0 (hg' e)]
    · simp [hF, he]
  rw [hw]
  have hsymm : ∀ e, F (S e) = F e := by
    intro e
    simp only [hF, indicator, hSS]
    by_cases h0 : g e = 0
    · simp [h0]
    by_cases h1 : g (S e) = 0
    · simp [h1]
    have : S e ∈ G ↔ e ∈ G :=
      ⟨fun h => by simpa [hSS] using hSG (S e) h1 (by rwa [hSS]) h, hSG e h0 h1⟩
    by_cases he : e ∈ G <;> simp [this, he, min_comm]
  refine ⟨hSm, ?_⟩
  ext s hs
  rw [Measure.map_apply hSm hs, withDensity_apply _ (hSm hs), withDensity_apply _ hs,
    ← hS.setLIntegral_comp_preimage hs hm]
  exact setLIntegral_congr_fun (hSm hs) fun e _ => (hsymm e).symm

/-! ### Proposals with a density -/

section Density

variable {μ : Measure X} [SFinite μ] {f : X → ℝ≥0∞} {q : X × X → ℝ≥0∞}

theorem compProd_withDensity {κ : Kernel X X} [IsMarkovKernel κ] (hf : Measurable f)
    (hq : Measurable q) (hκ : ∀ x, κ x = μ.withDensity fun y => q (x, y)) :
    μ.withDensity f ⊗ₘ κ = (μ.prod μ).withDensity fun e => f e.1 * q e := by
  have hq' : Measurable (Function.uncurry fun x y => q (x, y)) := hq
  have h : κ = (Kernel.const X μ).withDensity fun x y => q (x, y) := by
    ext x : 1
    rw [hκ, Kernel.withDensity_apply _ hq', Kernel.const_apply]
  have : IsSFiniteKernel ((Kernel.const X μ).withDensity fun x y => q (x, y)) := h ▸ inferInstance
  rw [h, Measure.withDensity_compProd_withDensity hf hq', Measure.compProd_const]

/-- The Metropolis-Hastings step is reversible. The target has the density `f` and the proposal from
`x` the density `q (x, y)` at `y`, both with respect to the same measure `μ` and both finite. The
target need not be normalized. The step accepts `y` with the ratio
`f(y) q(y, x) / (f(x) q(x, y))`, which may differ on pairs that are drawn with probability zero. -/
theorem isReversible_density {κ : Kernel X X} [IsMarkovKernel κ] (hf : Measurable f)
    (hf' : ∀ x, f x ≠ ∞) (hq : Measurable q) (hq' : ∀ e, q e ≠ ∞)
    (hκ : ∀ x, κ x = μ.withDensity fun y => q (x, y)) {r : X × X → ℝ≥0∞} (hr : Measurable r)
    (hrq : r =ᵐ[μ.withDensity f ⊗ₘ κ] fun e => f e.2 * q (e.2, e.1) / (f e.1 * q e)) :
    (metropolis κ Prod.snd r).IsReversible (μ.withDensity f) := by
  have := isReversible_metropolis (S := Prod.swap) (r := r) (G := univ)
    Measure.measurePreserving_swap (fun e => e.swap_swap) (g := fun e => f e.1 * q e)
    (by fun_prop) (fun e => ENNReal.mul_ne_top (hf' _) (hq' _)) (compProd_withDensity hf hq hκ)
    MeasurableSet.univ (fun _ _ _ _ => mem_univ _) hr (by rw [indicator_univ]; exact hrq)
  exact this

/-- A symmetric proposal, such as a random walk, needs only the ratio `f(y) / f(x)`. -/
theorem isReversible_symmetric {κ : Kernel X X} [IsMarkovKernel κ] (hf : Measurable f)
    (hf' : ∀ x, f x ≠ ∞) (hq : Measurable q) (hq' : ∀ e, q e ≠ ∞)
    (hκ : ∀ x, κ x = μ.withDensity fun y => q (x, y)) (hsymm : ∀ x y, q (x, y) = q (y, x)) :
    (metropolis κ Prod.snd fun e => f e.2 / f e.1).IsReversible (μ.withDensity f) := by
  refine isReversible_density hf hf' hq hq' hκ (by fun_prop) ?_
  rw [compProd_withDensity hf hq hκ, Filter.EventuallyEq,
    ae_withDensity_iff (by fun_prop)]
  refine ae_of_all _ fun e he => ?_
  rw [hsymm e.2 e.1]
  exact (ENNReal.mul_div_mul_right _ _ (right_ne_zero_of_mul he) (hq' _)).symm

/-- The independence step is reversible. It proposes from the density `q` whatever the state, and
its ratio is that of the weights `f / q` at the proposal and at the state. The code also rejects a
proposal where `q` is zero, which is drawn with probability zero.
The density `q` may be zero where the target is not. A chain that starts there never moves. -/
theorem isReversible_independence {q : X → ℝ≥0∞} [IsProbabilityMeasure (μ.withDensity q)]
    (hf : Measurable f) (hf' : ∀ x, f x ≠ ∞) (hq : Measurable q) (hq' : ∀ x, q x ≠ ∞) :
    (metropolis (Kernel.const X (μ.withDensity q)) Prod.snd fun e =>
      (f e.2 / q e.2) / (f e.1 / q e.1)).IsReversible (μ.withDensity f) := by
  have hq2 : Measurable fun e : X × X => q e.2 := by fun_prop
  refine isReversible_density hf hf' hq2 (fun _ => hq' _) (fun _ => rfl) (by fun_prop) ?_
  rw [compProd_withDensity hf hq2 (fun _ => rfl), Filter.EventuallyEq,
    ae_withDensity_iff (by fun_prop)]
  refine ae_of_all _ fun e he => ?_
  have h1 := left_ne_zero_of_mul he
  have h2 := right_ne_zero_of_mul he
  by_cases h0 : q e.1 = 0
  · simp [h0, ENNReal.div_zero h1]
  · rw [ENNReal.div_eq_inv_mul, ENNReal.div_eq_inv_mul, ENNReal.div_eq_inv_mul,
      ENNReal.div_eq_inv_mul, ENNReal.mul_inv (Or.inl (by simpa using hq' e.1))
        (Or.inl (by simpa using h0)), inv_inv, ENNReal.mul_inv (Or.inl h1) (Or.inl (hf' _))]
    ring

end Density

/-! ### The coupled step -/

theorem sharedUniform_apply (Γ : Kernel (X × X) (V × V)) [IsSFiniteKernel Γ] (p : X × X) :
    sharedUniform Γ p =
      ((Γ p).prod volume).map fun q : (V × V) × I => ((q.1.1, q.2), (q.1.2, q.2)) := by
  rw [sharedUniform, Kernel.map_apply _ (by fun_prop), Kernel.prod_apply, Kernel.const_apply]

instance (Γ : Kernel (X × X) (V × V)) : IsSFiniteKernel (sharedUniform Γ) := by
  unfold sharedUniform; infer_instance

theorem map_prod_uniform {W : Type*} [MeasurableSpace W] {k : V → W} (hk : Measurable k)
    (ρ : Measure V) : (ρ.map k).prod (volume : Measure I) =
      (ρ.prod volume).map fun q : V × I => (k q.1, q.2) := by
  nth_rw 1 [← Measure.map_id (μ := (volume : Measure I))]
  exact Measure.map_prod_map _ _ hk measurable_id

theorem couples_sharedUniform {κ : Kernel X V} [IsSFiniteKernel κ] {Γ : Kernel (X × X) (V × V)}
    [IsSFiniteKernel Γ] (h : Couples κ Γ) :
    Couples (κ ×ₖ Kernel.const X volume) (sharedUniform Γ) := by
  constructor <;> intro x y <;>
    rw [sharedUniform_apply, Kernel.prod_apply, Measure.map_map (by fun_prop) (by fun_prop),
      Kernel.const_apply]
  · rw [← h.fst x y, map_prod_uniform measurable_fst]; rfl
  · rw [← h.snd x y, map_prod_uniform measurable_snd]; rfl

theorem faithful_sharedUniform [MeasurableEq V] {Γ : Kernel (X × X) (V × V)} [IsSFiniteKernel Γ]
    (h : Faithful Γ) : Faithful (sharedUniform Γ) := by
  intro x
  have hs : MeasurableSet {p : (V × I) × (V × I) | p.1 = p.2} := by
    simp only [Prod.ext_iff]
    exact (measurableSet_eq_fun (by fun_prop) (by fun_prop)).inter
      (measurableSet_eq_fun (by fun_prop) (by fun_prop))
  rw [sharedUniform_apply, ae_map_iff (by fun_prop) hs]
  filter_upwards [Measure.quasiMeasurePreserving_fst.ae (h x)] with q hq
  rw [hq]

theorem coupledMetropolis_common_apply (ν : Measure V) [SFinite ν] {next : X × V → X}
    {r : X × V → ℝ≥0∞} (hnext : Measurable next) (hr : Measurable r) (p : X × X) :
    coupledMetropolis (common X ν) next r p =
      (ν.prod volume).map fun n => (settle next r (p.1, n), settle next r (p.2, n)) := by
  have hm := measurable_settle hnext hr
  rw [coupledMetropolis, moved_apply _ (measurable_both hm), sharedUniform_apply, common,
    Kernel.const_apply, map_prod_uniform (by fun_prop), Measure.map_map (by fun_prop) (by fun_prop),
    Measure.map_map (by fun_prop) (by fun_prop)]
  rfl

/-- When the draws of the two chains are coupled, each chain of the coupled step moves by the
single step, although both use one uniform number. -/
theorem couples_metropolis {κ : Kernel X V} [IsSFiniteKernel κ] {Γ : Kernel (X × X) (V × V)}
    [IsSFiniteKernel Γ] (h : Couples κ Γ) {next : X × V → X} {r : X × V → ℝ≥0∞}
    (hnext : Measurable next) (hr : Measurable r) :
    Couples (metropolis κ next r) (coupledMetropolis Γ next r) :=
  (couples_sharedUniform h).moved (measurable_settle hnext hr)

/-- When the coupled draws are equal from equal states, the coupled step keeps equal states
equal. -/
theorem faithful_metropolis [MeasurableEq X] [MeasurableEq V] {Γ : Kernel (X × X) (V × V)}
    [IsSFiniteKernel Γ] (h : Faithful Γ) {next : X × V → X} {r : X × V → ℝ≥0∞}
    (hnext : Measurable next) (hr : Measurable r) : Faithful (coupledMetropolis Γ next r) :=
  (faithful_sharedUniform h).moved (measurable_settle hnext hr)

end Telescopic
