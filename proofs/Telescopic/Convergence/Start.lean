import Telescopic.Convergence.Meeting
import Telescopic.Kernels.Metropolis
import Telescopic.Meeting.Limits

/-!
# Starts without a density

A chain started at a point, or from a cloud of points, has no density with respect to a continuous
target. This file gives two conditions under which its law loses the part without a density. In the
first, each step either stays in place or moves to a law with a density, and staying forever has
probability 0. This is the behavior of a Metropolis kernel whose proposal has a positive density.
Its accepted moves land where the target has mass, and from every state some move is accepted with
positive probability. In the second, every step lands outside any given set of probability 0 with a
probability that is bounded below, whatever the kernel does otherwise.

Code: `src/telescopic/initial.py`, `src/telescopic/kernels/metropolis.py`.
-/

namespace Telescopic

open MeasureTheory ProbabilityTheory Filter Set
open scoped ENNReal Topology unitInterval

section Moves

variable {E : Type*} [MeasurableSpace E] [MeasurableEq E] {P : Kernel E E} [IsMarkovKernel P]
  {π₀ π : Measure E}

-- On a set of probability 0 under `π`, the chain can only be where it started.
theorem chainLaw_null_le [SFinite π₀] (hπ : P ∘ₘ π = π)
    (hac : ∀ s, MeasurableSet s → π s = 0 → ∀ᵐ x ∂π₀, P x (s \ {x}) = 0) (t : ℕ) :
    ∀ s, MeasurableSet s → π s = 0 → chainLaw π₀ P t s ≤ ∫⁻ x in s, P x {x} ^ t ∂π₀ := by
  induction t with
  | zero => intro s _ _; simp [chainLaw]
  | succ t ih =>
    intro s hs hπs
    -- the states outside `N` cannot reach `s` in one step
    set N : Set E := s ∪ {x | P x s ≠ 0}
    have hm := Kernel.measurable_coe P hs
    have hN : MeasurableSet N := hs.union (hm (measurableSet_singleton 0).compl)
    have hπN : π N = 0 := by
      refine measure_union_null hπs ?_
      have h : ∫⁻ x, P x s ∂π = 0 := by
        rw [← Measure.bind_apply hs (Kernel.aemeasurable _), hπ, hπs]
      exact ae_iff.1 ((lintegral_eq_zero_iff hm).1 h)
    have hstay : Measurable fun x => P x {x} ^ t := measurable_stay.pow_const t
    have hle : (chainLaw π₀ P t).restrict N ≤ (π₀.withDensity fun x => P x {x} ^ t).restrict N := by
      refine Measure.le_iff.2 fun u hu => ?_
      rw [Measure.restrict_apply hu, Measure.restrict_apply hu,
        withDensity_apply _ (hu.inter hN)]
      exact ih _ (hu.inter hN) (measure_mono_null inter_subset_right hπN)
    calc chainLaw π₀ P (t + 1) s = ∫⁻ x, P x s ∂chainLaw π₀ P t :=
          Measure.bind_apply hs (Kernel.aemeasurable _)
      _ = ∫⁻ x in N, P x s ∂chainLaw π₀ P t := by
          rw [← lintegral_add_compl _ hN, setLIntegral_congr_fun hN.compl
            (g := fun _ => 0) fun x hx => by_contra fun h => hx (Or.inr h)]
          simp
      _ ≤ ∫⁻ x in N, P x s ∂π₀.withDensity fun x => P x {x} ^ t := lintegral_mono' hle le_rfl
      _ ≤ ∫⁻ x, P x s ∂π₀.withDensity fun x => P x {x} ^ t := setLIntegral_le_lintegral _ _
      _ = ∫⁻ x, P x {x} ^ t * P x s ∂π₀ := lintegral_withDensity_eq_lintegral_mul _ hstay hm
      _ ≤ ∫⁻ x, s.indicator (fun x => P x {x} ^ (t + 1)) x ∂π₀ := by
          refine lintegral_mono_ae ((hac s hs hπs).mono fun x hx => ?_)
          by_cases hxs : x ∈ s
          · rw [indicator_of_mem hxs, pow_succ]
            gcongr 1
            calc P x s ≤ P x (s \ {x} ∪ {x}) := measure_mono (by simp)
              _ ≤ P x (s \ {x}) + P x {x} := measure_union_le _ _
              _ = P x {x} := by rw [hx, zero_add]
          · rw [sdiff_singleton_eq_self hxs] at hx
            simp [hx]
      _ = _ := lintegral_indicator hs _

/-- **The part without a density vanishes.** Let `P` leave `π` invariant. Suppose that from `π₀`-
almost every state, a step reaches a set of probability 0 under `π` only by staying in place, and
that a state which has probability 0 under `π` is not absorbing. Then the mass of the part of the
law of the chain that is singular with respect to `π` converges to 0. The conditions are only on the
states where the chain starts.

Proof: the singular part at time `t` is at most the law of the chains that have not moved in `t`
steps, which has mass `∫ P(x, {x}) ^ t dπ₀(x)`. -/
theorem tendsto_singularPart_chainLaw [IsFiniteMeasure π₀] (hπ : P ∘ₘ π = π)
    (hac : ∀ s, MeasurableSet s → π s = 0 → ∀ᵐ x ∂π₀, P x (s \ {x}) = 0)
    (hmove : ∀ᵐ x ∂π₀, π {x} = 0 → P x {x} ≠ 1) :
    Tendsto (fun t => (chainLaw π₀ P t).singularPart π univ) atTop (𝓝 0) := by
  set A : Set E := {x | P x {x} ≠ 1}
  have hA : MeasurableSet A := measurable_stay (measurableSet_singleton 1).compl
  have hle : ∀ t, (chainLaw π₀ P t).singularPart π univ ≤
      ∫⁻ x, A.indicator (fun x => P x {x} ^ t) x ∂π₀ := fun t => by
    obtain ⟨s, hs, hπs, hle⟩ := exists_singularPart_le (chainLaw π₀ P t) π
    calc (chainLaw π₀ P t).singularPart π univ ≤ chainLaw π₀ P t s := hle
      _ ≤ ∫⁻ x in s, P x {x} ^ t ∂π₀ := chainLaw_null_le hπ hac t _ hs hπs
      _ ≤ ∫⁻ x in s, A.indicator (fun x => P x {x} ^ t) x ∂π₀ := by
          refine setLIntegral_mono_ae' hs (hmove.mono fun x hx hxs => ?_)
          rw [indicator_of_mem (hx (measure_mono_null (by simpa using hxs) hπs))]
      _ ≤ _ := setLIntegral_le_lintegral _ _
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds ?_ (fun _ => zero_le) hle
  have h := tendsto_lintegral_of_dominated_convergence (μ := π₀) (f := fun _ => 0) (fun _ => 1)
    (F := fun t => A.indicator fun x => P x {x} ^ t)
    (fun t => (measurable_stay.pow_const t).indicator hA)
    (fun t => ae_of_all _ fun x => ?_) (by simp) (ae_of_all _ fun x => ?_)
  · simpa using h
  · by_cases hx : x ∈ A
    · simpa [hx] using pow_le_one₀ zero_le prob_le_one
    · simp [hx]
  · by_cases hx : x ∈ A
    · simpa [hx] using ENNReal.tendsto_pow_atTop_nhds_zero_of_lt_one
        (lt_of_le_of_ne prob_le_one hx)
    · simp [hx]

omit [MeasurableEq E] in
/-- **When every step can leave a set of probability 0.** Let `P` leave the probability `π`
invariant. Suppose that the chain starts in a set `A` that it never leaves, and that there is an
`a > 0` such that from every state in `A`, and for every set `s` of probability 0 under `π`, one
step ends outside `s` with probability at least `a`. Then the mass of the part of the law of the
chain that is singular with respect to `π` converges to 0.

Proof: a step from the part with a density keeps a density, so the singular part loses at least the
share `a` of its mass in each step. -/
theorem tendsto_singularPart_of_escape [IsProbabilityMeasure π₀] [IsProbabilityMeasure π]
    (hπ : P ∘ₘ π = π) {A : Set E} (hstart : ∀ᵐ x ∂π₀, x ∈ A) (hA : MeasurableSet A)
    (hstay : ∀ x ∈ A, P x Aᶜ = 0) {a : ℝ≥0∞} (ha : a ≠ 0)
    (hesc : ∀ x ∈ A, ∀ s, MeasurableSet s → π s = 0 → a ≤ P x sᶜ) :
    Tendsto (fun t => (chainLaw π₀ P t).singularPart π univ) atTop (𝓝 0) := by
  have hin : ∀ t, ∀ᵐ x ∂chainLaw π₀ P t, x ∈ A := fun t => by
    induction t with
    | zero => exact hstart
    | succ t ih =>
      exact Measure.ae_comp_of_ae_ae hA (ih.mono fun x hx => ae_iff.2 (hstay x hx))
  have step : ∀ t, (chainLaw π₀ P (t + 1)).singularPart π univ ≤
      (1 - a) * (chainLaw π₀ P t).singularPart π univ := fun t => by
    obtain ⟨s, hs, hπs, hle⟩ := exists_singularPart_le (chainLaw π₀ P (t + 1)) π
    refine hle.trans ?_
    set ρ := chainLaw π₀ P t
    have hm := Kernel.measurable_coe P hs
    have h0 : ∫⁻ x, P x s ∂π = 0 := by
      rw [← Measure.bind_apply hs (Kernel.aemeasurable _), hπ, hπs]
    have h1 : ∫⁻ x, P x s ∂π.withDensity (ρ.rnDeriv π) = 0 :=
      (lintegral_eq_zero_iff hm).2 ((withDensity_absolutelyContinuous _ _).ae_le
        ((lintegral_eq_zero_iff hm).1 h0))
    have hsub : ∀ᵐ x ∂ρ.singularPart π, x ∈ A :=
      (Measure.absolutelyContinuous_of_le (Measure.singularPart_le _ _)).ae_le (hin t)
    rw [show chainLaw π₀ P (t + 1) s = ∫⁻ x, P x s ∂ρ from
      Measure.bind_apply hs (Kernel.aemeasurable _)]
    nth_rw 1 [ρ.haveLebesgueDecomposition_add π]
    rw [lintegral_add_measure, h1, add_zero, ← lintegral_const]
    refine lintegral_mono_ae (hsub.mono fun x hx => ?_)
    have h2 := prob_compl_eq_one_sub (μ := P x) hs.compl
    rw [compl_compl] at h2
    rw [h2]
    exact tsub_le_tsub_left (hesc x hx s hs hπs) 1
  have hpow : ∀ t, (chainLaw π₀ P t).singularPart π univ ≤ (1 - a) ^ t := fun t => by
    induction t with
    | zero => simpa [chainLaw] using (Measure.singularPart_le π₀ π univ).trans prob_le_one
    | succ t ih => rw [pow_succ']; exact (step t).trans (by gcongr)
  exact tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds
    (ENNReal.tendsto_pow_atTop_nhds_zero_of_lt_one
      (ENNReal.sub_lt_self ENNReal.one_ne_top one_ne_zero ha)) (fun _ => zero_le) hpow

end Moves

/-! ### Metropolis kernels -/

section Metropolis

variable {X V : Type*} [MeasurableSpace X] [MeasurableSpace V]

theorem metropolis_apply_of_notMem (κ : Kernel X V) [IsSFiniteKernel κ] {next : X × V → X}
    {r : X × V → ℝ≥0∞} (hnext : Measurable next) (hr : Measurable r) {x : X} {s : Set X}
    (hs : MeasurableSet s) (hx : x ∉ s) :
    metropolis κ next r x s = ∫⁻ v, min 1 (r (x, v)) * s.indicator 1 (next (x, v)) ∂κ x := by
  simp [metropolis_apply κ hnext hr x hs, hx]

/-- The two conditions of `tendsto_singularPart_chainLaw` for a Metropolis kernel that proposes the
next state itself. The proposal law `κ x` and the reference measure `m` have the same sets of
measure 0, and the ratio `r (x, y)` is positive exactly where the target density `f` is. Then a step
from `x` reaches a set of probability 0 under the target only by staying in place. If `x` itself has
probability 0 under the target, and the target is not zero, the step moves with positive
probability. -/
theorem metropolis_moves [MeasurableEq X] {κ : Kernel X X} [IsMarkovKernel κ] {m : Measure X}
    [SFinite m] {f : X → ℝ≥0∞} (hf : Measurable f) (hf0 : ∫⁻ y, f y ∂m ≠ 0) {r : X × X → ℝ≥0∞}
    (hr : Measurable r) {x : X} (h1 : κ x ≪ m) (h2 : m ≪ κ x)
    (hrf : ∀ y, r (x, y) ≠ 0 ↔ f y ≠ 0) :
    (∀ s, MeasurableSet s → m.withDensity f s = 0 → metropolis κ Prod.snd r x (s \ {x}) = 0) ∧
      (m.withDensity f {x} = 0 → metropolis κ Prod.snd r x {x} ≠ 1) := by
  have := isMarkovKernel_metropolis κ measurable_snd hr
  have hx := measurableSet_singleton x
  have key : ∀ s, MeasurableSet s → x ∉ s →
      (metropolis κ Prod.snd r x s = 0 ↔ m.withDensity f s = 0) := fun s hs hxs => by
    rw [metropolis_apply_of_notMem κ measurable_snd hr hs hxs,
      lintegral_eq_zero_iff (f := fun v => min 1 (r (x, v)) * s.indicator 1 v)
        ((by fun_prop : Measurable fun v => min 1 (r (x, v))).mul (measurable_one.indicator hs)),
      withDensity_apply _ hs, setLIntegral_eq_zero_iff hs hf]
    have hiff : ∀ y, (min 1 (r (x, y)) * s.indicator 1 y = (0 : ℝ≥0∞)) ↔ (y ∈ s → f y = 0) :=
      fun y => by
        have := hrf y
        by_cases hy : y ∈ s <;> simp [hy]
        tauto
    constructor
    · intro h
      exact h2.ae_le (h.mono fun y hy => (hiff y).1 hy)
    · intro h
      exact h1.ae_le (h.mono fun y hy => (hiff y).2 hy)
  refine ⟨fun s hs hs0 => (key _ (hs.diff hx) (by simp)).2 (measure_mono_null sdiff_subset hs0),
    fun hx0 h => hf0 ?_⟩
  have h3 := (key {x}ᶜ hx.compl (by simp)).1 ((prob_compl_eq_zero_iff hx).2 h)
  rw [← setLIntegral_univ, ← withDensity_apply _ .univ, ← measure_add_measure_compl hx, hx0, h3,
    add_zero]

end Metropolis

end Telescopic
