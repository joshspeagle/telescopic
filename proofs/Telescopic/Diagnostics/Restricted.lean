import Telescopic.Diagnostics.Silent
import Telescopic.Kernels.Combine
import Telescopic.Kernels.Metropolis

/-!
# The kernels for a target restricted to a region

`Silent.lean` compares a run with one whose kernels make the same moves inside a set `A` and never
leave it. This file gives such kernels. Any kernel can stay put in place of a move that leaves `A`.
If the kernel is reversible with respect to `π`, the new one is reversible with respect to `π`
restricted to `A`. For a Metropolis-Hastings kernel it is, from every state in `A`, the same kernel
with the density set to zero outside `A`. The coupled step and the whole iteration of the engine
make the same moves inside `A` as before, also when a pair stops.

A trajectory of `HMC` is rejected when one of its leapfrog points lies where the density is zero.
For the density set to zero outside `A`, this also rejects a trajectory that passes outside `A` and
ends in `A`. `confined` keeps such a trajectory, so for `HMC` it is another kernel than the code's.
It is reversible with respect to the same restricted target.

The last theorem is about one Metropolis-Hastings kernel. A mixture makes the same moves inside `A`
when its components do (`movesWithin_mixture`), and `IsRun.prob_replicates_le` then gives the same
result. Sweeps of `Gibbs` and the trajectories of `HMC`, by the rule above, are left out.

Code: `MetropolisHastings.step` and `.coupled_step` in `src/telescopic/kernels/metropolis.py`;
`_Batch.advance` and `.finish` in `src/telescopic/engine.py`.
-/

namespace Telescopic

open MeasureTheory ProbabilityTheory Set
open scoped ENNReal unitInterval

variable {S V Ω Ω' : Type*} [MeasurableSpace S] [MeasurableSpace V] [MeasurableSpace Ω]
  [MeasurableSpace Ω'] {A : Set S}

/-! ### A kernel that cannot leave a set -/

open Classical in
/-- The kernel `K` with every move that ends outside `A` replaced by staying put. -/
noncomputable def confined (A : Set S) (K : Kernel S S) : Kernel S S :=
  moved K fun p => if p.2 ∈ A then p.2 else p.1

open Classical in
theorem measurable_keepInside (hA : MeasurableSet A) :
    Measurable fun p : S × S => if p.2 ∈ A then p.2 else p.1 :=
  Measurable.ite (measurable_snd hA) measurable_snd measurable_fst

theorem isMarkovKernel_confined (hA : MeasurableSet A) (K : Kernel S S) [IsMarkovKernel K] :
    IsMarkovKernel (confined A K) := isMarkovKernel_moved K (measurable_keepInside hA)

open Classical in
theorem confined_apply (hA : MeasurableSet A) (K : Kernel S S) [IsSFiniteKernel K] (x : S)
    {B : Set S} (hB : MeasurableSet B) :
    confined A K x B = K x (A ∩ B) + K x Aᶜ * B.indicator 1 x := by
  have hs : Measurable fun n : S => if (x, n).2 ∈ A then (x, n).2 else (x, n).1 :=
    (measurable_keepInside hA).comp measurable_prodMk_left
  rw [confined, moved_apply K (measurable_keepInside hA), Measure.map_apply hs hB,
    ← measure_inter_add_sdiff _ hA]
  congr 1
  · congr 1
    ext y
    by_cases hy : y ∈ A <;> simp [hy]
  · by_cases hx : x ∈ B
    · rw [indicator_of_mem hx, Pi.one_apply, mul_one]
      congr 1
      ext y
      by_cases hy : y ∈ A <;> simp [hy, hx]
    · rw [indicator_of_notMem hx, mul_zero]
      refine measure_mono_null (t := ∅) (fun y hy => ?_) (by simp)
      have h1 : y ∉ A := hy.2
      have h2 := hy.1
      simp only [mem_preimage, h1, ite_false] at h2
      exact hx h2

/-- From a state in `A`, the confined kernel stays in `A` with probability one. -/
theorem confined_compl (hA : MeasurableSet A) (K : Kernel S S) [IsSFiniteKernel K] {x : S}
    (hx : x ∈ A) : confined A K x Aᶜ = 0 := by
  rw [confined_apply hA K x hA.compl]
  simp [hx]

/-- The confined kernel makes the moves of `K` that stay in `A`. -/
theorem movesWithin_confined (hA : MeasurableSet A) (K : Kernel S S) [IsSFiniteKernel K] :
    MovesWithin A K (confined A K) := fun x _ => Measure.le_iff.2 fun B hB => by
  rw [Measure.restrict_apply hB, confined_apply hA K x hB, inter_comm]
  exact le_self_add

/-- If `K` is reversible with respect to `π`, then the confined kernel is reversible with respect to
`π` restricted to `A`. -/
theorem isReversible_confined (hA : MeasurableSet A) {K : Kernel S S} [IsSFiniteKernel K]
    {π : Measure S} (h : K.IsReversible π) : (confined A K).IsReversible (π.restrict A) := by
  have key : ∀ {B C : Set S}, MeasurableSet B → MeasurableSet C →
      ∫⁻ x in B, confined A K x C ∂(π.restrict A) =
        ∫⁻ x in A ∩ B, K x (A ∩ C) ∂π + ∫⁻ x in A ∩ (B ∩ C), K x Aᶜ ∂π := by
    intro B C hB hC
    have h1 : ∀ x, confined A K x C = K x (A ∩ C) + C.indicator (fun x => K x Aᶜ) x := fun x => by
      rw [confined_apply hA K x hC]
      by_cases hx : x ∈ C <;> simp [hx]
    simp_rw [h1]
    rw [lintegral_add_left (K.measurable_coe (hA.inter hC)), Measure.restrict_restrict hB,
      setLIntegral_indicator hC, inter_comm B A, inter_left_comm, inter_comm C B]
  intro B C hB hC
  rw [key hB hC, key hC hB, inter_comm B C, h (hA.inter hB) (hA.inter hC)]

/-! ### Metropolis-Hastings steps -/

open Classical in
/-- The acceptance ratio `r`, set to zero for a proposal outside `A`. -/
noncomputable def rejectOutside (A : Set S) (next : S × V → S) (r : S × V → ℝ≥0∞) (e : S × V) :
    ℝ≥0∞ := if next e ∈ A then r e else 0

theorem measurable_rejectOutside (hA : MeasurableSet A) {next : S × V → S} {r : S × V → ℝ≥0∞}
    (hnext : Measurable next) (hr : Measurable r) : Measurable (rejectOutside A next r) :=
  Measurable.ite (hnext hA) hr measurable_const

omit [MeasurableSpace S] [MeasurableSpace V] in
open Classical in
theorem settle_rejectOutside (next : S × V → S) (r : S × V → ℝ≥0∞) (p : S × (V × I)) :
    settle next (rejectOutside A next r) p =
      if settle next r p ∈ A then settle next r p else p.1 := by
  by_cases h : next (p.1, p.2.1) ∈ A <;>
    by_cases hu : ENNReal.ofReal p.2.2 < r (p.1, p.2.1) <;>
      simp [settle, rejectOutside, h, hu]

/-- A Metropolis-Hastings kernel that cannot leave `A` is the same kernel with the ratio zero for
proposals outside `A`. -/
theorem confined_metropolis (hA : MeasurableSet A) (κ : Kernel S V)
    {next : S × V → S} {r : S × V → ℝ≥0∞} (hnext : Measurable next) (hr : Measurable r) :
    confined A (metropolis κ next r) = metropolis κ next (rejectOutside A next r) := by
  classical
  ext1 x
  have hm := measurable_settle hnext hr
  have hm' := measurable_settle hnext (measurable_rejectOutside hA hnext hr)
  have : IsSFiniteKernel (metropolis κ next r) := by unfold metropolis; infer_instance
  have hs : Measurable fun n : S => if (x, n).2 ∈ A then (x, n).2 else (x, n).1 :=
    (measurable_keepInside hA).comp measurable_prodMk_left
  rw [confined, moved_apply _ (measurable_keepInside hA), metropolis, moved_apply _ hm, metropolis,
    moved_apply _ hm', Measure.map_map hs (by fun_prop)]
  congr 1
  ext1 n
  exact (settle_rejectOutside next r (x, n)).symm

/-- Let the target have the density `f` and the proposal the density `q`. The ratio for the density
that is `f` in `A` and zero outside is, from a state in `A`, the ratio for `f` set to zero for a
proposal outside `A`. So from there the step of the code for the restricted target is the step for
`f` that cannot leave `A`. -/
theorem metropolis_indicator (hA : MeasurableSet A) (κ : Kernel S S) [IsSFiniteKernel κ]
    {f : S → ℝ≥0∞} (hf : Measurable f) {q : S × S → ℝ≥0∞} (hq : Measurable q) {x : S}
    (hx : x ∈ A) :
    metropolis κ Prod.snd
        (fun e => A.indicator f e.2 * q (e.2, e.1) / (A.indicator f e.1 * q e)) x =
      confined A (metropolis κ Prod.snd fun e => f e.2 * q (e.2, e.1) / (f e.1 * q e)) x := by
  have hr : Measurable fun e : S × S => f e.2 * q (e.2, e.1) / (f e.1 * q e) := by fun_prop
  have hfA := hf.indicator hA
  have hr' : Measurable fun e : S × S =>
      A.indicator f e.2 * q (e.2, e.1) / (A.indicator f e.1 * q e) := by fun_prop
  rw [confined_metropolis hA κ measurable_snd hr]
  ext B hB
  rw [metropolis_apply κ measurable_snd hr' x hB, metropolis_apply κ measurable_snd
    (measurable_rejectOutside hA measurable_snd hr) x hB]
  refine lintegral_congr fun y => ?_
  have : A.indicator f y * q (y, x) / (A.indicator f x * q (x, y)) =
      rejectOutside A Prod.snd (fun e => f e.2 * q (e.2, e.1) / (f e.1 * q e)) (x, y) := by
    by_cases hy : y ∈ A <;> simp [rejectOutside, hx, hy]
  simp only [this]

/-- The coupled step for the ratio that is zero outside `A` makes the moves of the coupled step for
`r` that keep both chains in `A`. -/
theorem movesWithin_coupledMetropolis (hA : MeasurableSet A) (Γ : Kernel (S × S) (V × V))
    {next : S × V → S} {r : S × V → ℝ≥0∞} (hnext : Measurable next)
    (hr : Measurable r) : MovesWithin (A ×ˢ A) (coupledMetropolis Γ next r)
      (coupledMetropolis Γ next (rejectOutside A next r)) := by
  classical
  intro p _
  have hm := measurable_both (measurable_settle hnext hr)
  have hm' := measurable_both (measurable_settle hnext (measurable_rejectOutside hA hnext hr))
  refine Measure.le_iff.2 fun B hB => ?_
  rw [Measure.restrict_apply hB, coupledMetropolis, moved_apply _ hm, coupledMetropolis,
    moved_apply _ hm', Measure.map_apply (by fun_prop) (hB.inter (hA.prod hA)),
    Measure.map_apply (by fun_prop) hB]
  refine measure_mono fun n hn => ?_
  obtain ⟨hnB, h1, h2⟩ := hn
  have h1' : settle next r (p.1, n.1) ∈ A := h1
  have h2' : settle next r (p.2, n.2) ∈ A := h2
  simpa [both, settle_rejectOutside, h1', h2'] using hnB

/-! ### The iterations of the engine -/

theorem movesWithin_iff {K K' : Kernel S S} (hA : MeasurableSet A) :
    MovesWithin A K K' ↔
      ∀ x ∈ A, ∀ B, MeasurableSet B → B ⊆ A → K x B ≤ K' x B := by
  refine forall₂_congr fun x _ => ⟨fun h B hB hBA => ?_, fun h => Measure.le_iff.2 fun B hB => ?_⟩
  · simpa [Measure.restrict_apply hB, inter_eq_left.2 hBA] using h B
  · rw [Measure.restrict_apply hB]
    exact (h _ (hB.inter hA) inter_subset_right).trans (measure_mono inter_subset_left)

/-- A mixture of kernels draws a component whatever the state. If the moves of every component
`K (θ, ·)` that stay in `A` are moves of `K' (θ, ·)`, then the same holds for the mixtures. With
`A ×ˢ A` for `A` this covers the coupled step of a mixture, whose two chains take the same
component. -/
theorem movesWithin_mixture {Θ : Type*} [MeasurableSpace Θ] (hA : MeasurableSet A) {ρ : Measure Θ}
    [SFinite ρ] {K K' : Kernel (Θ × S) S}
    (h : ∀ θ, ∀ x ∈ A, (K (θ, x)).restrict A ≤ K' (θ, x)) :
    MovesWithin A (mixture ρ K) (mixture ρ K') := by
  refine (movesWithin_iff hA).2 fun x hx B hB hBA => ?_
  rw [mixture_apply K x, mixture_apply K' x, Measure.bind_apply hB (Kernel.aemeasurable _),
    Measure.bind_apply hB (Kernel.aemeasurable _)]
  refine lintegral_mono fun θ => ?_
  have := h θ x hx B
  rw [Measure.restrict_apply hB, inter_eq_left.2 hBA] at this
  simpa using this

/-- One iteration of the engine on a pair keeps the property. If the moves of `P` that stay in `A`
are moves of `P'`, and the moves of `Q` that keep both chains in `A` are moves of `Q'`, then the
same holds for the iterations with `P` and `Q` and with `P'` and `Q'`, at every time and every
lag. -/
theorem movesWithin_laneStep [MeasurableEq S] (hA : MeasurableSet A) {P P' : Kernel S S}
    [IsMarkovKernel P] [IsMarkovKernel P'] {Q Q' : Kernel (S × S) (S × S)}
    (hP : MovesWithin A P P') (hQ : MovesWithin (A ×ˢ A) Q Q') (L t : ℕ) :
    MovesWithin (A ×ˢ A) (laneStep P Q L t) (laneStep P' Q' L t) := by
  rintro ⟨x, y⟩ ⟨hx, hy⟩
  by_cases ht : t < L
  · rw [laneStep, ite_eq_left ht, laneStep, ite_eq_left ht, Kernel.parallelComp_apply,
      Kernel.parallelComp_apply, ← Measure.prod_restrict]
    exact Measure.prod_mono (hP x hx) Measure.restrict_le_self
  obtain rfl | hxy := eq_or_ne x y
  · refine Measure.le_iff.2 fun B hB => ?_
    rw [laneStep_apply_eq (by omega), laneStep_apply_eq (by omega), Measure.restrict_apply hB,
      Measure.map_apply (by fun_prop) (hB.inter (hA.prod hA)), Measure.map_apply (by fun_prop) hB]
    exact ((movesWithin_iff hA).1 hP x hx _ ((hB.inter (hA.prod hA)).preimage (by fun_prop))
      fun z hz => hz.2.1).trans (measure_mono fun z hz => hz.1)
  · rw [laneStep_apply_ne (by omega) hxy, laneStep_apply_ne (by omega) hxy]
    exact hQ _ ⟨hx, hy⟩

/-- A run of the engine's iterations, started from a pair whose two states each have the law `π₀`,
is a replicate in the sense of `IsReplicate`. -/
theorem IsRun.isReplicate [MeasurableEq S] {P : Kernel S S} {Q : Kernel (S × S) (S × S)}
    [IsMarkovKernel P] [IsMarkovKernel Q] {π₀ : Measure S} {ρ : Measure (S × S)}
    [IsProbabilityMeasure ρ] (h1 : ρ.map Prod.fst = π₀) (h2 : ρ.map Prod.snd = π₀) {L : ℕ}
    {μ : Measure Ω} {W : ℕ → Ω → S × S} (h : IsRun (laneStep P Q L) ρ μ W) :
    IsReplicate P Q π₀ L μ W := by
  have hW := h.measurable
  have := h.isProbabilityMeasure
  refine ⟨hW, ?_, ?_, fun t => ?_⟩
  · rw [← h1, ← h.zero, Measure.map_map measurable_fst (hW 0)]
    rfl
  · rw [← h2, ← h.zero, Measure.map_map measurable_snd (hW 0)]
    rfl
  have hs := congrArg (Measure.map
    (Prod.map (fun x : Finset.Iic t → S × S => x ⟨t, Finset.mem_Iic.2 le_rfl⟩) id)) (h.step t)
  rw [Measure.map_map (by fun_prop) (by fun_prop)] at hs
  refine hs.trans ?_
  have hm : μ.map (W t) = (μ.map fun ω (i : Finset.Iic t) => W i ω).map
      fun x => x ⟨t, Finset.mem_Iic.2 le_rfl⟩ := by
    rw [Measure.map_map (by fun_prop) (by fun_prop)]
    rfl
  rw [hm]
  ext s hs
  rw [Measure.map_apply (by fun_prop) hs, Measure.compProd_apply (by measurability),
    Measure.compProd_apply hs, lintegral_map (Kernel.measurable_kernel_prodMk_left hs)
      (by fun_prop)]
  rfl

open Classical in
/-- The kernel `K t` for a run that stops: from a state in the stopping set `D t` the state stays
what it is. The engine stops a pair at the first time `t ≥ max L m` with equal states, and at
`max_iter`. -/
noncomputable def stopAt {D : ℕ → Set S} (hD : ∀ t, MeasurableSet (D t)) (K : ℕ → Kernel S S)
    (t : ℕ) : Kernel S S := Kernel.piecewise (hD t) Kernel.id (K t)

instance {D : ℕ → Set S} (hD : ∀ t, MeasurableSet (D t)) (K : ℕ → Kernel S S)
    [∀ t, IsMarkovKernel (K t)] (t : ℕ) : IsMarkovKernel (stopAt hD K t) := by
  unfold stopAt; infer_instance

theorem movesWithin_stopAt {D : ℕ → Set S} (hD : ∀ t, MeasurableSet (D t)) {K K' : ℕ → Kernel S S}
    (h : ∀ t, MovesWithin A (K t) (K' t)) (t : ℕ) :
    MovesWithin A (stopAt hD K t) (stopAt hD K' t) := by
  classical
  intro x hx
  rw [stopAt, stopAt, Kernel.piecewise_apply, Kernel.piecewise_apply]
  split_ifs
  exacts [Measure.restrict_le_self, h t x hx]

/-- **Every diagnostic has nearly the same probability under the restricted target.** Let `W r` be
`R` independent replicates of the package for a Metropolis-Hastings kernel with the ratio `r`, whose
coupled step draws the two proposals from any coupling `Γ` of the proposal `κ` and uses one uniform
for both chains. Let `W' r` be the same for the ratio set to zero for proposals outside `A`, the
kernel for the target restricted to `A`. Both have the same law of the initial pair, and a pair
stops by the same rule `D`. Let `F` be any event about all pairs of states of all replicates, such
as the event that a warning fires or that an interval misses the value under the restricted target.
Its probabilities under the two targets differ by at most the sum over the replicates of the
probability that one of the two chains is outside `A` at some time up to the stop of its pair. -/
theorem prob_diagnostic_le {ι : Type*} [Fintype ι] [MeasurableEq S] {μ : Measure Ω}
    {μ' : Measure Ω'} {ρ : Measure (S × S)} [IsProbabilityMeasure ρ] (hA : MeasurableSet A)
    {κ : Kernel S V} [IsMarkovKernel κ] {Γ : Kernel (S × S) (V × V)} [IsMarkovKernel Γ]
    (hΓ : Couples κ Γ) {next : S × V → S} {r : S × V → ℝ≥0∞} (hnext : Measurable next)
    (hr : Measurable r) (L : ℕ) {D : ℕ → Set (S × S)} (hD : ∀ t, MeasurableSet (D t))
    {W : ι → ℕ → Ω → S × S} {W' : ι → ℕ → Ω' → S × S}
    (hW : ∀ i, IsRun (stopAt hD (laneStep (metropolis κ next r) (coupledMetropolis Γ next r) L))
      ρ μ (W i))
    (hW' : ∀ i, IsRun (stopAt hD (laneStep (metropolis κ next (rejectOutside A next r))
      (coupledMetropolis Γ next (rejectOutside A next r)) L)) ρ μ' (W' i))
    (hind : iIndepFun (fun i ω t => W i t ω) μ) (hind' : iIndepFun (fun i ω t => W' i t ω) μ')
    {F : Set (ι → ℕ → S × S)} (hF : MeasurableSet F) :
    μ {ω | (fun i t => W i t ω) ∈ F} ≤ μ' {ω | (fun i t => W' i t ω) ∈ F} +
        ∑ i, μ {ω | ∃ t, W i t ω ∉ A ×ˢ A} ∧
      μ' {ω | (fun i t => W' i t ω) ∈ F} ≤ μ {ω | (fun i t => W i t ω) ∈ F} +
        ∑ i, μ {ω | ∃ t, W i t ω ∉ A ×ˢ A} := by
  have hr' := measurable_rejectOutside hA hnext hr
  have := isMarkovKernel_metropolis κ hnext hr
  have := isMarkovKernel_metropolis κ hnext hr'
  have := (couples_metropolis hΓ hnext hr).isMarkovKernel
  have := (couples_metropolis hΓ hnext hr').isMarkovKernel
  refine IsRun.prob_replicates_le hW hW' hind hind' (hA.prod hA) (fun t => ?_) hF
  refine movesWithin_stopAt hD (fun t => movesWithin_laneStep hA ?_
    (movesWithin_coupledMetropolis hA Γ hnext hr) L t) t
  rw [← confined_metropolis hA κ hnext hr]
  exact movesWithin_confined hA _

end Telescopic
