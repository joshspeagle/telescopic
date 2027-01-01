import Telescopic.Estimator.Existence
import Telescopic.Meeting.Distance

/-!
# Chains that can meet from most states do meet, and their law converges

The results on the estimator ask that the chain converges and that the two chains of a pair meet.
This file derives both from one property of the coupled step. On sets that hold almost all of the
target `π`, two chains in different states become equal in one step with a probability that is
bounded below on the set. The bound can depend on the set and can fall to 0 as the set grows, as it
does for a random walk. No rate follows from the property, and no drift condition is needed.

The chain also has to reach the region where `π` lives. It does so from exactly those starts for
which the part of its law that lies on sets of probability 0 under `π` vanishes with time.

Code: `src/telescopic/engine.py`, `src/telescopic/kernels/base.py`; `docs/theory.md`, on the
convergence of the chain.
-/

namespace Telescopic

open MeasureTheory ProbabilityTheory Filter Set
open scoped ENNReal Topology

variable {E : Type*} [MeasurableSpace E]

/-- **Chains can meet from most states.** For every `δ > 0` there are a measurable set `C` and an
`ε > 0` such that `C` misses at most `δ` of the mass of `π`, and from any two different states in
`C` one coupled step `Q` makes the chains equal with probability at least `ε`. Nothing is asked of
equal states, of states outside `C`, or of how `ε` depends on `δ`. -/
def MeetsLocally (Q : Kernel (E × E) (E × E)) (π : Measure E) : Prop :=
  ∀ δ : ℝ≥0∞, δ ≠ 0 → ∃ C, MeasurableSet C ∧ π Cᶜ ≤ δ ∧ ∃ ε : ℝ≥0∞, ε ≠ 0 ∧
    ∀ x ∈ C, ∀ y ∈ C, x ≠ y → ε ≤ Q (x, y) {z | z.1 = z.2}

theorem MeetsLocally.smul {Q : Kernel (E × E) (E × E)} {π : Measure E} (h : MeetsLocally Q π)
    {c : ℝ≥0∞} (hc : c ≠ ∞) : MeetsLocally Q (c • π) := by
  intro δ hδ
  obtain ⟨C, hC, hπ, hε⟩ := h (δ / c) (ENNReal.div_ne_zero.2 ⟨hδ, hc⟩)
  refine ⟨C, hC, ?_, hε⟩
  rw [smul_apply, smul_eq_mul]
  exact (mul_le_mul_right hπ c).trans ENNReal.mul_div_le

theorem le_add_variation {B : Type*} [MeasurableSpace B] (P Q : Measure B) {s : Set B}
    (hs : MeasurableSet s) : P s ≤ Q s + variation P Q :=
  tsub_le_iff_left.1 (sub_le_variation hs)

section Recursion

variable [MeasurableEq E] {P : Kernel E E} {Q : Kernel (E × E) (E × E)} {π : Measure E}
  [IsMarkovKernel P] [IsMarkovKernel Q]

theorem measurableSet_unmet : MeasurableSet {z : E × E | z.1 ≠ z.2} :=
  measurableSet_diagonal.compl

omit [IsMarkovKernel P] in
theorem laneStep_unmet_le {L t : ℕ} (ht : L ≤ t) {C : Set E} {ε : ℝ≥0∞}
    (hε : ∀ x ∈ C, ∀ y ∈ C, x ≠ y → ε ≤ Q (x, y) {z | z.1 = z.2}) (z : E × E) :
    laneStep P Q L t z {z | z.1 ≠ z.2} + ε * {z : E × E | z.1 ≠ z.2}.indicator 1 z ≤
      {z : E × E | z.1 ≠ z.2}.indicator 1 z +
        ε * ((Prod.fst ⁻¹' Cᶜ).indicator 1 z + (Prod.snd ⁻¹' Cᶜ).indicator 1 z) := by
  obtain ⟨x, y⟩ := z
  by_cases hxy : x = y
  · subst hxy
    rw [laneStep_apply_eq ht, Measure.map_apply (by fun_prop) measurableSet_unmet]
    simp
  have hD : (x, y) ∈ {z : E × E | z.1 ≠ z.2} := hxy
  rw [laneStep_apply_ne ht hxy, indicator_of_mem hD, Pi.one_apply, mul_one]
  by_cases hC : x ∈ C ∧ y ∈ C
  · refine le_add_right ?_
    grw [hε x hC.1 y hC.2 hxy, add_comm]
    exact (measure_add_measure_compl measurableSet_diagonal).trans_le measure_univ.le
  · refine add_le_add prob_le_one (le_mul_of_one_le_right' ?_)
    rcases not_and_or.1 hC with h | h
    · exact le_add_right (by simp [h])
    · exact le_add_left (by simp [h])

omit [IsMarkovKernel P] in
-- One step loses at least the share `ε` of the unmet pairs that lie in `C`.
theorem comp_unmet_le {L t : ℕ} (ht : L ≤ t) {C : Set E} (hC : MeasurableSet C) {ε : ℝ≥0∞}
    (hε : ∀ x ∈ C, ∀ y ∈ C, x ≠ y → ε ≤ Q (x, y) {z | z.1 = z.2}) (ρ : Measure (E × E)) :
    (laneStep P Q L t ∘ₘ ρ) {z | z.1 ≠ z.2} + ε * ρ {z | z.1 ≠ z.2} ≤
      ρ {z | z.1 ≠ z.2} + ε * (ρ (Prod.fst ⁻¹' Cᶜ) + ρ (Prod.snd ⁻¹' Cᶜ)) := by
  have hD := measurableSet_unmet (E := E)
  have h1 : MeasurableSet (Prod.fst ⁻¹' Cᶜ : Set (E × E)) := measurable_fst hC.compl
  have h2 : MeasurableSet (Prod.snd ⁻¹' Cᶜ : Set (E × E)) := measurable_snd hC.compl
  have hi {s : Set (E × E)} (hs : MeasurableSet s) : Measurable (s.indicator (1 : E × E → ℝ≥0∞)) :=
    measurable_one.indicator hs
  have h := lintegral_mono (μ := ρ) (laneStep_unmet_le (P := P) (Q := Q) ht hε)
  rw [lintegral_add_right _ ((hi hD).const_mul _), lintegral_add_left (hi hD),
    lintegral_const_mul _ (hi hD),
    lintegral_const_mul (f := fun z => (Prod.fst ⁻¹' Cᶜ).indicator 1 z +
      (Prod.snd ⁻¹' Cᶜ).indicator 1 z) _ ((hi h1).add (hi h2)),
    lintegral_add_left (hi h1), lintegral_indicator_one hD, lintegral_indicator_one h1,
    lintegral_indicator_one h2] at h
  rwa [Measure.bind_apply hD (Kernel.aemeasurable _)]

omit [IsMarkovKernel P] in
-- A sequence of laws of pairs that moves by the engine's iteration, and whose two marginals come
-- close to `π`, loses its unmet pairs.
theorem tendsto_unmet (hloc : MeetsLocally Q π) {L : ℕ} {ρ : ℕ → Measure (E × E)}
    [∀ t, IsFiniteMeasure (ρ t)] (hstep : ∀ t, L ≤ t → ρ (t + 1) = laneStep P Q L t ∘ₘ ρ t)
    {v : ℕ → ℝ≥0∞} (hv : Tendsto v atTop (𝓝 0))
    (hfst : ∀ t, L ≤ t → ∀ s, MeasurableSet s → ρ t (Prod.fst ⁻¹' s) ≤ π s + v t)
    (hsnd : ∀ t, L ≤ t → ∀ s, MeasurableSet s → ρ t (Prod.snd ⁻¹' s) ≤ π s + v t) :
    Tendsto (fun t => ρ t {z | z.1 ≠ z.2}) atTop (𝓝 0) := by
  set u : ℕ → ℝ≥0∞ := fun n => ρ (n + L) {z | z.1 ≠ z.2}
  have hnext : ∀ n, ρ (n + L + 1) = laneStep P Q L (n + L) ∘ₘ ρ (n + L) :=
    fun n => hstep _ (Nat.le_add_left L n)
  have hanti : Antitone u := antitone_nat_of_succ_le fun n => by
    have h := comp_unmet_le (P := P) (Q := Q) (Nat.le_add_left L n) (C := ∅) .empty (ε := 0)
      (by simp) (ρ (n + L))
    simp only [zero_mul, add_zero] at h
    simpa only [u, add_right_comm n 1 L, hnext] using h
  have hlim := tendsto_atTop_iInf hanti
  set l := ⨅ n, u n
  have hl : l ≠ ∞ := ne_top_of_le_ne_top (measure_ne_top _ _) (iInf_le u 0)
  suffices h : l = 0 by
    rw [h] at hlim
    exact (tendsto_add_atTop_iff_nat L).1 hlim
  have key : ∀ δ : ℝ≥0∞, δ ≠ 0 → l ≤ δ + δ := by
    intro δ hδ
    obtain ⟨C, hC, hπC, ε, hε0, hε⟩ := hloc δ hδ
    obtain ⟨e, he⟩ : ∃ e, e = min ε 1 := ⟨_, rfl⟩
    have he0 : e ≠ 0 := he ▸ (lt_min (pos_iff_ne_zero.2 hε0) one_pos).ne'
    have he1 : e ≠ ∞ := ne_top_of_le_ne_top ENNReal.one_ne_top (he ▸ min_le_right _ _)
    have hrec : ∀ n, u (n + 1) + e * u n ≤
        u n + e * ((δ + v (n + L)) + (δ + v (n + L))) := fun n => by
      have h := comp_unmet_le (P := P) (Q := Q) (Nat.le_add_left L n) hC (ε := e)
        (fun x hx y hy hxy => (he ▸ min_le_left _ _).trans (hε x hx y hy hxy)) (ρ (n + L))
      rw [← hnext, add_right_comm n L 1] at h
      refine h.trans ?_
      have hn := Nat.le_add_left L n
      gcongr
      · exact (hfst _ hn _ hC.compl).trans (by gcongr)
      · exact (hsnd _ hn _ hC.compl).trans (by gcongr)
    have hv' : Tendsto (fun n => δ + v (n + L)) atTop (𝓝 δ) := by
      simpa using ((tendsto_add_atTop_iff_nat L).2 hv).const_add δ
    have h := le_of_tendsto_of_tendsto'
      ((hlim.comp (tendsto_add_atTop_nat 1)).add
        (ENNReal.Tendsto.const_mul hlim (Or.inr he1)))
      (hlim.add (ENNReal.Tendsto.const_mul (hv'.add hv') (Or.inr he1))) hrec
    rw [ENNReal.add_le_add_iff_left hl] at h
    exact (ENNReal.mul_le_mul_iff_right he0 he1).1 h
  refine le_antisymm (le_of_forall_pos_le_add fun δ hδ => ?_) zero_le
  rw [zero_add]
  have := key (δ / 2) (ENNReal.div_ne_zero.2 ⟨hδ.ne', by simp⟩)
  rwa [ENNReal.add_halves] at this

end Recursion

/-! ### Two chains meet -/

section Replicate

variable [MeasurableEq E] {Ω : Type*} [MeasurableSpace Ω] {P : Kernel E E}
  {Q : Kernel (E × E) (E × E)} {π₀ π : Measure E} {L : ℕ} {μ : Measure Ω} {W : ℕ → Ω → E × E}
  [IsMarkovKernel P] [IsMarkovKernel Q]

namespace IsReplicate

/-- **Pairs meet when the chain converges.** Suppose that the coupling moves each chain by `P`, that
chains can meet from most states of `π` (`MeetsLocally`), and that the law of the chain from `π₀`
converges to `π` in total variation. Then the probability that a pair has not met by time `t`
converges to 0, for every lag, `L = 0` included. The two initial states may depend on each other.

Proof: a pair is outside `C × C` with probability at most `2 δ` plus terms that vanish, so the
probability `u` of not having met falls by at least `ε (u - 2 δ)` at each step in the limit. Its
limit is therefore at most `2 δ`, for every `δ`. -/
theorem tendsto_measure_lt_meetingTime [IsProbabilityMeasure π₀] (hQ : IsCoupling P Q)
    (hW : IsReplicate P Q π₀ L μ W) (hloc : MeetsLocally Q π)
    (hlim : Tendsto (fun t => variation (chainLaw π₀ P t) π) atTop (𝓝 0)) :
    Tendsto (fun t : ℕ => μ {ω | (t : ℕ∞) < meetingTime L W ω}) atTop (𝓝 0) := by
  have := hW.isProbabilityMeasure
  have : ∀ t, IsFiniteMeasure (μ.map (W t)) := fun t => inferInstance
  have hv : Tendsto (fun t => variation (chainLaw π₀ P t) π +
      variation (chainLaw π₀ P (t - L)) π) atTop (𝓝 0) := by
    simpa using hlim.add (hlim.comp (tendsto_sub_atTop_nat L))
  have h := tendsto_unmet (P := P) hloc (L := L) (ρ := fun t => μ.map (W t))
    (fun t _ => hW.map_succ t) hv (fun t _ s hs => ?_) (fun t ht s hs => ?_)
  · refine h.congr' ?_
    filter_upwards [eventually_ge_atTop L] with t ht
    rw [hW.measure_lt_meetingTime ht, Measure.map_apply (hW.measurable t) measurableSet_unmet]
    rfl
  · rw [← Measure.map_apply measurable_fst hs, Measure.map_map measurable_fst (hW.measurable t)]
    refine (congrArg (· s) (hW.map_fst hQ t)).trans_le ((le_add_variation _ π hs).trans ?_)
    gcongr
    exact le_self_add
  · obtain ⟨n, rfl⟩ := Nat.exists_eq_add_of_le' ht
    rw [← Measure.map_apply measurable_snd hs, Measure.map_map measurable_snd (hW.measurable _)]
    refine (congrArg (· s) (hW.map_snd hQ n)).trans_le ((le_add_variation _ π hs).trans ?_)
    gcongr
    rw [Nat.add_sub_cancel]
    exact le_add_self

omit [MeasurableEq E] [MeasurableSpace E] in
theorem ae_ne_top_of_tendsto
    (h : Tendsto (fun t : ℕ => μ {ω | (t : ℕ∞) < meetingTime L W ω}) atTop (𝓝 0)) :
    ∀ᵐ ω ∂μ, meetingTime L W ω ≠ ⊤ := by
  rw [ae_iff]
  refine le_antisymm (ge_of_tendsto' h fun t => measure_mono fun ω hω => ?_) zero_le
  rw [mem_ofPred_eq, not_not] at hω
  rw [mem_ofPred_eq, hω]
  exact ENat.natCast_lt_top t

/-- **Pairs meet with probability 1** under the conditions of
`IsReplicate.tendsto_measure_lt_meetingTime`. -/
theorem ae_meetingTime_ne_top_of_variation [IsProbabilityMeasure π₀] (hQ : IsCoupling P Q)
    (hW : IsReplicate P Q π₀ L μ W) (hloc : MeetsLocally Q π)
    (hlim : Tendsto (fun t => variation (chainLaw π₀ P t) π) atTop (𝓝 0)) :
    ∀ᵐ ω ∂μ, meetingTime L W ω ≠ ⊤ :=
  ae_ne_top_of_tendsto (hW.tendsto_measure_lt_meetingTime hQ hloc hlim)

/-- **Two chains started from the target meet.** If `P` leaves the probability `π` invariant, the
coupling moves each chain by `P` and chains can meet from most states of `π`, then two chains
started from `π` and coupled without a lag meet with probability 1. The probability that they have
not met by time `t` converges to 0, which is the hypothesis of
`IsReplicate.tendsto_integral_chainLaw` and `IsReplicate.tendsto_chainLaw`. -/
theorem tendsto_measure_lt_meetingTime_stationary [IsProbabilityMeasure π] (hQ : IsCoupling P Q)
    (hW : IsReplicate P Q π 0 μ W) (hπ : P ∘ₘ π = π) (hloc : MeetsLocally Q π) :
    Tendsto (fun t : ℕ => μ {ω | (t : ℕ∞) < meetingTime 0 W ω}) atTop (𝓝 0) :=
  hW.tendsto_measure_lt_meetingTime hQ hloc (by simp [chainLaw_of_invariant hπ, variation])

end IsReplicate

end Replicate

/-! ### The law of the chain converges -/

section Convergence

-- A function that is finite almost everywhere is at most a finite `K` outside a small set.
theorem exists_measure_lt_le {ν : Measure E} [IsFiniteMeasure ν] {g : E → ℝ≥0∞}
    (hg : Measurable g) (hg' : ∀ᵐ x ∂ν, g x ≠ ∞) {δ : ℝ≥0∞} (hδ : δ ≠ 0) :
    ∃ K : ℕ, ν {x | (K : ℝ≥0∞) < g x} ≤ δ := by
  have hanti : Antitone fun n : ℕ => {x | (n : ℝ≥0∞) < g x} := fun m n hmn x hx =>
    lt_of_le_of_lt (Nat.cast_le.2 hmn) (show (n : ℝ≥0∞) < g x from hx)
  have h := tendsto_measure_iInter_atTop (μ := ν)
    (fun n : ℕ => (measurableSet_lt measurable_const hg).nullMeasurableSet) hanti
    ⟨0, measure_ne_top _ _⟩
  have h0 : ν (⋂ n : ℕ, {x | (n : ℝ≥0∞) < g x}) = 0 := by
    refine measure_mono_null (fun x hx => ?_) (ae_iff.1 hg')
    rw [mem_iInter] at hx
    rw [mem_ofPred_eq, not_not]
    exact ENNReal.eq_top_of_forall_nnreal_le fun r =>
      (ENNReal.coe_le_coe.2 (Nat.le_ceil r)).trans (hx _).le
  rw [h0] at h
  exact ((h.eventually (gt_mem_nhds (pos_iff_ne_zero.2 hδ))).exists).imp fun n hn => hn.le

-- The singular part lies on a set of measure 0.
theorem exists_singularPart_le (ρ π : Measure E) :
    ∃ s, MeasurableSet s ∧ π s = 0 ∧ ρ.singularPart π univ ≤ ρ s := by
  obtain ⟨s, hs, h1, h2⟩ := Measure.mutuallySingular_singularPart ρ π
  refine ⟨sᶜ, hs.compl, h2, ?_⟩
  rw [← measure_add_measure_compl hs, h1, zero_add]
  exact Measure.singularPart_le _ _ _

theorem chainLaw_add (π₀ : Measure E) (P : Kernel E E) (s n : ℕ) :
    chainLaw (chainLaw π₀ P s) P n = chainLaw π₀ P (s + n) := by
  induction n with
  | zero => rfl
  | succ n ih => rw [chainLaw, ih]; rfl

variable [MeasurableEq E] {P : Kernel E E} {Q : Kernel (E × E) (E × E)} {π₀ π : Measure E}

theorem pairLaw_add (ρ σ : Measure (E × E)) (t : ℕ) :
    pairLaw P Q (ρ + σ) t = pairLaw P Q ρ t + pairLaw P Q σ t := by
  induction t with
  | zero => rfl
  | succ t ih => simp only [pairLaw, ih, Measure.comp_add]

theorem pairLaw_univ [IsMarkovKernel P] [IsMarkovKernel Q] (ρ : Measure (E × E)) (t : ℕ) :
    pairLaw P Q ρ t univ = ρ univ := by
  induction t with
  | zero => rfl
  | succ t ih => rw [pairLaw, Measure.bind_apply .univ (Kernel.aemeasurable _)]; simp [ih]

omit [MeasurableEq E] in
-- A law with a density with respect to `π` is at most a multiple of `π`, up to a small part.
theorem exists_le_add_smul (ρ : Measure E) [IsFiniteMeasure ρ] [IsFiniteMeasure π] {δ : ℝ≥0∞}
    (hδ : δ ≠ 0) : ∃ σ : Measure E, ∃ K : ℕ, IsFiniteMeasure σ ∧
      σ univ ≤ ρ.singularPart π univ + δ ∧ ρ ≤ σ + (K : ℝ≥0∞) • π := by
  set g := ρ.rnDeriv π
  have hg : Measurable g := Measure.measurable_rnDeriv _ _
  have hdec := ρ.haveLebesgueDecomposition_add π
  have : IsFiniteMeasure (π.withDensity g) :=
    ⟨(hdec ▸ Measure.le_add_left le_rfl : π.withDensity g ≤ ρ) univ |>.trans_lt
      (measure_lt_top ρ _)⟩
  obtain ⟨K, hK⟩ := exists_measure_lt_le (ν := π.withDensity g) hg
    ((withDensity_absolutelyContinuous _ _).ae_le (ρ.rnDeriv_ne_top π)) hδ
  have hs : MeasurableSet {x | (K : ℝ≥0∞) < g x} := measurableSet_lt measurable_const hg
  refine ⟨ρ.singularPart π + (π.withDensity g).restrict {x | (K : ℝ≥0∞) < g x}, K, inferInstance,
    ?_, ?_⟩
  · rw [add_apply, Measure.restrict_apply_univ]
    gcongr
  · nth_rw 1 [hdec]
    rw [add_assoc]
    nth_rw 1 [← Measure.restrict_add_restrict_compl (μ := π.withDensity g) hs]
    gcongr
    refine Measure.le_iff.2 fun t ht => ?_
    rw [Measure.restrict_apply ht, withDensity_apply _ (ht.inter hs.compl), smul_apply,
      smul_eq_mul, ← setLIntegral_const]
    refine (setLIntegral_mono (g := fun _ => (K : ℝ≥0∞)) measurable_const ?_).trans
      (lintegral_mono_set inter_subset_left)
    exact fun x hx => not_lt.1 hx.2

variable [IsMarkovKernel P] [IsMarkovKernel Q] [IsProbabilityMeasure π₀] [IsProbabilityMeasure π]

/-- **The law of the chain converges in total variation.** Suppose that `P` leaves the probability
`π` invariant, that a coupling that moves each chain by `P` can make chains meet from most states of
`π` (`MeetsLocally`), and that the mass of the part of the law of the chain that is singular with
respect to `π` converges to 0. Then the total variation distance from the law of the chain at time
`t` to `π` converges to 0. No bound on the density of `π₀` is needed, and no rate is claimed.

Proof: from some time on, the law of the chain is at most `K π` for a finite `K`, up to a part of
mass at most `2 δ`. Start a second chain from `π`. The unmet pairs then have mass at most `2 δ` plus
`K` times the probability that two chains started from `π` have not met, which vanishes. -/
theorem tendsto_variation_chainLaw (hQ : IsCoupling P Q) (hπ : P ∘ₘ π = π)
    (hloc : MeetsLocally Q π)
    (hsing : Tendsto (fun t => (chainLaw π₀ P t).singularPart π univ) atTop (𝓝 0)) :
    Tendsto (fun t => variation (chainLaw π₀ P t) π) atTop (𝓝 0) := by
  obtain ⟨μ', hW', hind', -⟩ := exists_isReplicate P Q π 0
  have hstat : Tendsto (fun n => pairLaw P Q (π.prod π) n {z | z.1 ≠ z.2}) atTop (𝓝 0) := by
    simp_rw [IsReplicate.pairLaw_ne hW' hind']
    exact hW'.tendsto_measure_lt_meetingTime_stationary hQ hπ hloc
  have hbound : ∀ δ : ℝ≥0∞, δ ≠ 0 → ∃ s, ∃ K : ℕ, ∀ n,
      variation (chainLaw π₀ P (s + n)) π ≤
        δ + δ + K * pairLaw P Q (π.prod π) n {z | z.1 ≠ z.2} := by
    intro δ hδ
    obtain ⟨s, hs⟩ := (hsing.eventually (gt_mem_nhds (pos_iff_ne_zero.2 hδ))).exists
    obtain ⟨σ, K, hfin, hσ, hle⟩ := exists_le_add_smul (π := π) (chainLaw π₀ P s) hδ
    refine ⟨s, K, fun n => ?_⟩
    set ν := pairLaw P Q ((chainLaw π₀ P s).prod π) n with hν
    have h1 : ν.map Prod.fst = chainLaw π₀ P (s + n) := by
      rw [hν, pairLaw_map measurable_fst (laneStep_map_fst hQ 0), Measure.map_fst_prod,
        measure_univ, one_smul, chainLaw_add]
    have h2 : ν.map Prod.snd = π := by
      rw [hν, pairLaw_map measurable_snd fun t => laneStep_map_snd hQ (Nat.zero_le t),
        Measure.map_snd_prod, measure_univ, one_smul, chainLaw_of_invariant hπ]
    have hprod : (chainLaw π₀ P s).prod π ≤
        (1 : ℝ≥0∞) • (σ.prod π + (K : ℝ≥0∞) • π.prod π) := by
      rw [one_smul, ← Measure.prod_smul_left, ← Measure.add_prod]
      exact Measure.prod_mono hle le_rfl
    calc variation (chainLaw π₀ P (s + n)) π ≤ ν {z | z.1 ≠ z.2} := by
          rw [← h1, ← h2]
          simpa using variation_map_le (μ := ν) measurable_fst measurable_snd
      _ ≤ pairLaw P Q (σ.prod π) n {z | z.1 ≠ z.2} +
            pairLaw P Q ((K : ℝ≥0∞) • π.prod π) n {z | z.1 ≠ z.2} := by
          have := pairLaw_le_smul (P := P) (Q := Q) hprod n {z | z.1 ≠ z.2}
          rwa [one_smul, pairLaw_add, add_apply] at this
      _ ≤ _ := by
          refine add_le_add ((measure_mono (subset_univ _)).trans ?_)
            (pairLaw_le_smul le_rfl n _)
          rw [pairLaw_univ, ← univ_prod_univ, Measure.prod_prod, measure_univ (μ := π), mul_one]
          exact hσ.trans (by gcongr)
  refine ENNReal.tendsto_atTop_zero.2 fun η hη => ?_
  obtain ⟨s, K, h⟩ := hbound (η / 3) (ENNReal.div_ne_zero.2 ⟨hη.ne', by simp⟩)
  have hK : Tendsto (fun n => K * pairLaw P Q (π.prod π) n {z | z.1 ≠ z.2}) atTop (𝓝 0) := by
    simpa using ENNReal.Tendsto.const_mul hstat (Or.inr (ENNReal.natCast_ne_top K))
  obtain ⟨N, hN⟩ := ENNReal.tendsto_atTop_zero.1 hK (η / 3)
    (ENNReal.div_pos hη.ne' (by simp))
  refine ⟨s + N, fun t ht => ?_⟩
  obtain ⟨n, rfl⟩ := Nat.exists_eq_add_of_le (show s ≤ t by omega)
  exact ((h n).trans (by gcongr; exact hN n (by omega))).trans (ENNReal.add_thirds η).le

/-- **Which starts converge.** Under the conditions of `tendsto_variation_chainLaw` on the kernel
and the coupling, the law of the chain from `π₀` converges to `π` in total variation exactly when
the mass of its part that is singular with respect to `π` converges to 0. -/
theorem tendsto_variation_chainLaw_iff (hQ : IsCoupling P Q) (hπ : P ∘ₘ π = π)
    (hloc : MeetsLocally Q π) :
    Tendsto (fun t => variation (chainLaw π₀ P t) π) atTop (𝓝 0) ↔
      Tendsto (fun t => (chainLaw π₀ P t).singularPart π univ) atTop (𝓝 0) := by
  refine ⟨fun h => tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds h
    (fun _ => zero_le) fun t => ?_, tendsto_variation_chainLaw hQ hπ hloc⟩
  obtain ⟨s, hs, hπs, hle⟩ := exists_singularPart_le (chainLaw π₀ P t) π
  exact hle.trans ((le_add_variation _ _ hs).trans_eq (by rw [hπs, zero_add]))

/-- **Convergence from every start with a density.** Under the conditions of
`tendsto_variation_chainLaw` on the kernel and the coupling, the law of the chain converges to `π`
in total variation from every `π₀` that is absolutely continuous with respect to `π`. The density
of `π₀` need not be bounded. -/
theorem tendsto_variation_chainLaw_of_ac (hQ : IsCoupling P Q) (hπ : P ∘ₘ π = π)
    (hloc : MeetsLocally Q π) (hπ₀ : π₀ ≪ π) :
    Tendsto (fun t => variation (chainLaw π₀ P t) π) atTop (𝓝 0) := by
  have hac : ∀ t, chainLaw π₀ P t ≪ π := fun t => by
    induction t with
    | zero => exact hπ₀
    | succ t ih => simpa only [chainLaw, hπ] using ih.comp_right P
  exact tendsto_variation_chainLaw hQ hπ hloc
    (by simp [Measure.singularPart_eq_zero_of_ac (hac _)])

end Convergence

end Telescopic
