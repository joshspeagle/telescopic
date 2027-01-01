import Mathlib.MeasureTheory.Measure.MeasuredSets
import Mathlib.Probability.HasLawExists

/-!
# What the output of a run can show about a region that it did not reach

Let a run stay in a set `A`, such as the neighborhood of one mode. This file compares it with a run
of other kernels that make the same moves inside `A` and never leave it, such as the kernels for
the target restricted to `A`. Every event about the states has nearly the same probability for both
runs. The two probabilities differ by at most the probability that the first run leaves `A`.

The results hold for every rule that is a function of the states of the run. The warnings that read
the tuning report are such functions for a fixed report. If a rule is silent with probability
`1 - α` on the run that cannot leave `A`, where it has nothing to report, then it is silent with at
least that probability minus the chance of leaving `A` on the run for the whole target. So a run
that seldom leaves `A` cannot show that it missed the rest.

The settings of the run, such as a step size from a pilot, are fixed here. The pilot itself is left
out, because its chains adapt to their history, so its kernels are not functions of the present
state alone.

The space `S` is any measurable space and the kernels can depend on the time. `Restricted.lean`
takes for `S` the pairs of states and for the kernels those of the engine.

The `marginal` warning compares the run with a reference that the tuning step computed from the
density. For a fixed reference it is a rule about the states, so it fires with nearly the same
probability on both runs. It can fire on both, because the reference can hold mass that neither run
reached. The file does not say how often it does.

Code: `issues` in `src/telescopic/diagnostics.py`, `Result.diagnostics` in
`src/telescopic/results.py`; the section "A run that never left one mode" of
`docs/reference/warnings.md`.
-/

namespace Telescopic

open MeasureTheory ProbabilityTheory Set
open scoped ENNReal symmDiff

universe u

variable {S : Type u} {Ω Ω' : Type*} [MeasurableSpace S] [MeasurableSpace Ω] [MeasurableSpace Ω']

/-! ### Two laws that agree on a set of outcomes -/

theorem le_add_compl_of_restrict_le {P P' : Measure S} [IsProbabilityMeasure P]
    [IsProbabilityMeasure P'] {G D : Set S} (hG : MeasurableSet G) (hD : MeasurableSet D)
    (h : P.restrict G ≤ P') : P D ≤ P' D + P Gᶜ ∧ P' D ≤ P D + P Gᶜ := by
  have key : ∀ D, MeasurableSet D → P D ≤ P' D + P Gᶜ := fun D hD => by
    rw [← measure_inter_add_sdiff D hG, ← Measure.restrict_apply hD]
    exact add_le_add (h D) (measure_mono fun _ hx => hx.2)
  refine ⟨key D hD, (ENNReal.add_le_add_iff_right (measure_ne_top P' Dᶜ)).1 ?_⟩
  calc P' D + P' Dᶜ = P D + P Dᶜ := by rw [prob_add_prob_compl hD, prob_add_prob_compl hD]
    _ ≤ P D + (P' Dᶜ + P Gᶜ) := add_le_add le_rfl (key Dᶜ hD.compl)
    _ = P D + P Gᶜ + P' Dᶜ := by ring

theorem pi_le_pi {ι : Type*} [Fintype ι] {P P' : ι → Measure S} [∀ i, SigmaFinite (P i)]
    (h : ∀ i, P i ≤ P' i) : Measure.pi P ≤ Measure.pi P' := by
  have hle : (Measure.pi P).toOuterMeasure ≤ OuterMeasure.pi fun i => (P' i).toOuterMeasure :=
    OuterMeasure.le_pi.2 fun s _ => by
      change Measure.pi P _ ≤ _
      rw [Measure.pi_pi]
      exact Finset.prod_le_prod fun i _ => h i _
  refine Measure.le_iff.2 fun D hD => (hle D).trans_eq ?_
  rw [Measure.pi, toMeasure_apply _ _ hD]

/-! ### Runs -/

/-- `W` is a run of the kernels `K 0`, `K 1`, and so on from the initial law `π₀`: given all states
up to time `t`, the next state is drawn by `K t` from the state at time `t`. -/
structure IsRun (K : ℕ → Kernel S S) (π₀ : Measure S) (μ : Measure Ω) (W : ℕ → Ω → S) : Prop where
  /-- Every state is a random variable. -/
  measurable : ∀ t, Measurable (W t)
  /-- The first state has the initial law. -/
  zero : μ.map (W 0) = π₀
  /-- The joint law of the states up to time `t` and of the state at time `t + 1`. -/
  step : ∀ t, μ.map (fun ω => (fun i : Finset.Iic t => W i ω, W (t + 1) ω)) =
    μ.map (fun ω (i : Finset.Iic t) => W i ω) ⊗ₘ
      (K t).comap (fun x : Finset.Iic t → S => x ⟨t, Finset.mem_Iic.2 le_rfl⟩) (by fun_prop)

/-- The moves of `K` that stay in `A` are moves of `K'` too: from a state in `A`, `K` goes to any
part of `A` with at most the probability that `K'` has. -/
def MovesWithin (A : Set S) (K K' : Kernel S S) : Prop := ∀ x ∈ A, (K x).restrict A ≤ K' x

variable {K K' : ℕ → Kernel S S} {π₀ : Measure S} {μ : Measure Ω} {μ' : Measure Ω'}
  {W : ℕ → Ω → S} {W' : ℕ → Ω' → S} {A : Set S}

theorem IsRun.isProbabilityMeasure [IsProbabilityMeasure π₀] (h : IsRun K π₀ μ W) :
    IsProbabilityMeasure μ :=
  have : IsProbabilityMeasure (μ.map (W 0)) := h.zero ▸ inferInstance
  Measure.isProbabilityMeasure_of_map (h.measurable 0).aemeasurable

open Classical in
private noncomputable def snocPath (n : ℕ) (p : (Finset.Iic n → S) × S) (i : Finset.Iic (n + 1)) :
    S := if h : (i : ℕ) ≤ n then p.1 ⟨i, Finset.mem_Iic.2 h⟩ else p.2

private theorem measurable_snocPath (n : ℕ) : Measurable (snocPath (S := S) n) := by
  refine .of_eval fun i => ?_
  unfold snocPath
  split_ifs <;> fun_prop

omit [MeasurableSpace S] in
private theorem snocPath_eq (x : ℕ → S) (n : ℕ) :
    snocPath n (fun i : Finset.Iic n => x i, x (n + 1)) = fun i : Finset.Iic (n + 1) => x i := by
  ext i
  have := Finset.mem_Iic.1 i.property
  unfold snocPath
  split_ifs with h
  · rfl
  · rw [show (i : ℕ) = n + 1 by omega]

private theorem IsRun.map_path_succ (h : IsRun K π₀ μ W) (n : ℕ) :
    μ.map (fun ω (i : Finset.Iic (n + 1)) => W i ω) =
      (μ.map (fun ω (i : Finset.Iic n) => W i ω) ⊗ₘ (K n).comap
        (fun x : Finset.Iic n → S => x ⟨n, Finset.mem_Iic.2 le_rfl⟩) (by fun_prop)).map
          (snocPath n) := by
  have hW := h.measurable
  rw [← h.step n, Measure.map_map (measurable_snocPath n) (by fun_prop)]
  congr 1
  ext1 ω
  exact (snocPath_eq (fun t => W t ω) n).symm

theorem measurableSet_stay {ι : Type*} [Countable ι] (hA : MeasurableSet A) :
    MeasurableSet {x : ι → S | ∀ i, x i ∈ A} := by
  simp only [ofPred_forall]
  exact .iInter fun i => measurable_pi_apply i hA

theorem IsRun.restrict_path_le [IsProbabilityMeasure π₀] [∀ t, IsMarkovKernel (K t)]
    [∀ t, IsMarkovKernel (K' t)] (h : IsRun K π₀ μ W)
    (h' : IsRun K' π₀ μ' W') (hA : MeasurableSet A) (hKA : ∀ t, MovesWithin A (K t) (K' t))
    (n : ℕ) : (μ.map fun ω (i : Finset.Iic n) => W i ω).restrict {x | ∀ i, x i ∈ A} ≤
      μ'.map fun ω (i : Finset.Iic n) => W' i ω := by
  have := h.isProbabilityMeasure
  have := h'.isProbabilityMeasure
  have hC : ∀ n : ℕ, MeasurableSet {x : Finset.Iic n → S | ∀ i, x i ∈ A} := fun n =>
    measurableSet_stay hA
  have hW := h.measurable
  have hW' := h'.measurable
  induction n with
  | zero =>
    let e : S → Finset.Iic 0 → S := fun x _ => x
    have he : Measurable e := by fun_prop
    have h0 : ∀ i : Finset.Iic 0, (i : ℕ) = 0 := fun i =>
      Nat.le_zero.1 (Finset.mem_Iic.1 i.property)
    have h1 : (μ.map fun ω (i : Finset.Iic 0) => W i ω) = π₀.map e := by
      rw [← h.zero, Measure.map_map he (hW 0)]
      congr 1; ext ω i; simp [e, h0 i]
    have h2 : (μ'.map fun ω (i : Finset.Iic 0) => W' i ω) = π₀.map e := by
      rw [← h'.zero, Measure.map_map he (hW' 0)]
      congr 1; ext ω i; simp [e, h0 i]
    rw [h1, h2]
    exact Measure.restrict_le_self
  | succ n ih =>
    refine Measure.le_iff.2 fun D hD => ?_
    have hm := measurable_snocPath (S := S) n
    rw [Measure.restrict_apply hD, h.map_path_succ, h'.map_path_succ, Measure.map_apply hm hD,
      Measure.map_apply hm (hD.inter (hC _)), Measure.compProd_apply (hm hD),
      Measure.compProd_apply (hm (hD.inter (hC _)))]
    refine le_trans ?_ (lintegral_mono' ih le_rfl)
    rw [← lintegral_indicator (hC n)]
    refine lintegral_mono fun x => ?_
    by_cases hx : ∀ i, x i ∈ A
    · rw [indicator_of_mem hx, Kernel.comap_apply, Kernel.comap_apply]
      refine le_trans ?_ (hKA n _ (hx ⟨n, Finset.mem_Iic.2 le_rfl⟩) _)
      rw [Measure.restrict_apply ((hm hD).preimage (by fun_prop))]
      refine measure_mono fun y hy => ⟨hy.1, ?_⟩
      simpa [snocPath] using hy.2 ⟨n + 1, Finset.mem_Iic.2 le_rfl⟩
    · rw [indicator_of_notMem hx, nonpos_iff_eq_zero]
      refine measure_mono_null (t := ∅) (fun y hy => hx fun i => ?_) (by simp)
      have hi := Finset.mem_Iic.1 i.property
      simpa [snocPath, hi] using hy.2 ⟨i, Finset.mem_Iic.2 (by omega)⟩

theorem IsRun.restrict_law_le [IsProbabilityMeasure π₀] [∀ t, IsMarkovKernel (K t)]
    [∀ t, IsMarkovKernel (K' t)] (h : IsRun K π₀ μ W)
    (h' : IsRun K' π₀ μ' W') (hA : MeasurableSet A) (hKA : ∀ t, MovesWithin A (K t) (K' t)) :
    (μ.map fun ω t => W t ω).restrict {x | ∀ t, x t ∈ A} ≤ μ'.map fun ω t => W' t ω := by
  have := h.isProbabilityMeasure
  have := h'.isProbabilityMeasure
  have hW := h.measurable
  have hW' := h'.measurable
  set P := (μ.map fun ω t => W t ω).restrict {x | ∀ t, x t ∈ A} with hP
  set P' := μ'.map fun ω t => W' t ω with hP'
  have hcyl : ∀ B ∈ measurableCylinders fun _ : ℕ => S, P B ≤ P' B := by
    intro B hB
    simp only [measurableCylinders_nat, mem_iUnion, mem_singleton_iff] at hB
    obtain ⟨n, D, hD, rfl⟩ := hB
    have hr : MeasurableSet (cylinder (Finset.Iic n) D) := .cylinder (α := fun _ : ℕ => S) _ hD
    have key := h.restrict_path_le h' hA hKA n D
    rw [Measure.restrict_apply hD, Measure.map_apply (by fun_prop)
      (hD.inter (measurableSet_stay hA)), Measure.map_apply (by fun_prop) hD] at key
    rw [hP, hP', Measure.restrict_apply hr, Measure.map_apply (by fun_prop) hr,
      Measure.map_apply (by fun_prop) (hr.inter (measurableSet_stay hA))]
    refine (measure_mono ?_).trans key
    exact fun ω hω => ⟨hω.1, fun i => hω.2 i⟩
  have hfin : IsFiniteMeasure P := by rw [hP]; infer_instance
  refine Measure.le_iff.2 fun D hD => ENNReal.le_of_forall_pos_le_add fun ε hε _ => ?_
  have hε2 : (0 : ℝ≥0∞) < ε := by exact_mod_cast hε
  obtain ⟨B, hB, hBD⟩ := exists_measure_symmDiff_lt_of_generateFrom_isSetRing (μ := P + P')
    (isSetRing_measurableCylinders (α := fun _ : ℕ => S))
    ⟨{univ}, countable_singleton _,
      singleton_subset_iff.2 (univ_mem_measurableCylinders _), by simp⟩
    generateFrom_measurableCylinders.symm hD hε2
  rw [add_apply] at hBD
  calc P D ≤ P (B ∆ D) + P B :=
        (measure_mono (le_symmDiff_sup_left B D)).trans (measure_union_le _ _)
    _ ≤ P (B ∆ D) + P' B := add_le_add le_rfl (hcyl B hB)
    _ ≤ P (B ∆ D) + (P' (B ∆ D) + P' D) := add_le_add le_rfl
        ((measure_mono (le_symmDiff_sup_right B D)).trans (measure_union_le _ _))
    _ = (P (B ∆ D) + P' (B ∆ D)) + P' D := (add_assoc _ _ _).symm
    _ ≤ ε + P' D := add_le_add hBD.le le_rfl
    _ = P' D + ε := add_comm _ _
/-! ### What the results of a run can show -/

/-- **A run of `n` steps.** Let `W` be a run of the kernels `K t` and `W'` one of the kernels
`K' t` with the same initial law, where the moves of `K t` that stay in `A` are moves of `K' t`.
Then every event `D` about the states up to time `n` has nearly the same probability for both runs.
The two probabilities differ by at most the probability that one of the states
`W 0`, ..., `W n` is outside `A`. So a rule that reads these states and is silent on `W'` with
probability `1 - α` is silent on `W` with at least this probability minus that one. -/
theorem IsRun.prob_path_le [IsProbabilityMeasure π₀] [∀ t, IsMarkovKernel (K t)]
    [∀ t, IsMarkovKernel (K' t)] (h : IsRun K π₀ μ W) (h' : IsRun K' π₀ μ' W')
    (hA : MeasurableSet A) (hKA : ∀ t, MovesWithin A (K t) (K' t)) {n : ℕ}
    {D : Set (Finset.Iic n → S)} (hD : MeasurableSet D) :
    μ {ω | (fun i : Finset.Iic n => W i ω) ∈ D} ≤
        μ' {ω | (fun i : Finset.Iic n => W' i ω) ∈ D} + μ {ω | ∃ t ≤ n, W t ω ∉ A} ∧
      μ' {ω | (fun i : Finset.Iic n => W' i ω) ∈ D} ≤
        μ {ω | (fun i : Finset.Iic n => W i ω) ∈ D} + μ {ω | ∃ t ≤ n, W t ω ∉ A} := by
  have := h.isProbabilityMeasure
  have := h'.isProbabilityMeasure
  have hm : Measurable fun ω (i : Finset.Iic n) => W i ω := .of_eval fun i => h.measurable i
  have hm' : Measurable fun ω (i : Finset.Iic n) => W' i ω := .of_eval fun i => h'.measurable i
  have key := le_add_compl_of_restrict_le (measurableSet_stay hA) hD
    (h.restrict_path_le h' hA hKA n)
  rw [Measure.map_apply hm hD, Measure.map_apply hm' hD,
    Measure.map_apply hm (measurableSet_stay hA).compl] at key
  have hset : (fun ω (i : Finset.Iic n) => W i ω) ⁻¹' {x | ∀ i, x i ∈ A}ᶜ =
      {ω | ∃ t ≤ n, W t ω ∉ A} := by
    ext ω; simp
  rw [hset] at key
  exact key

/-- **`R` replicates.** Let the runs `W r` of the kernels `K t` be independent, and likewise the
runs `W' r` of the kernels `K' t`, all with the initial law `π₀`. Let the moves of `K t` that stay
in `A` be moves of `K' t`. Then every event `D` about all states of all runs has nearly the same
probability for both sets of runs. The two probabilities differ by at most the sum over the runs of
the probability that `W r` has a state outside `A` at some time. A run that stops counts as one
whose kernels keep the state from the stop on, as in `stopAt`, so only the states up to the stop
count. -/
theorem IsRun.prob_replicates_le {ι : Type*} [Fintype ι] [IsProbabilityMeasure π₀]
    [∀ t, IsMarkovKernel (K t)] [∀ t, IsMarkovKernel (K' t)] {W : ι → ℕ → Ω → S}
    {W' : ι → ℕ → Ω' → S} (h : ∀ r, IsRun K π₀ μ (W r)) (h' : ∀ r, IsRun K' π₀ μ' (W' r))
    (hind : iIndepFun (fun r ω t => W r t ω) μ) (hind' : iIndepFun (fun r ω t => W' r t ω) μ')
    (hA : MeasurableSet A) (hKA : ∀ t, MovesWithin A (K t) (K' t)) {D : Set (ι → ℕ → S)}
    (hD : MeasurableSet D) :
    μ {ω | (fun r t => W r t ω) ∈ D} ≤
        μ' {ω | (fun r t => W' r t ω) ∈ D} + ∑ r, μ {ω | ∃ t, W r t ω ∉ A} ∧
      μ' {ω | (fun r t => W' r t ω) ∈ D} ≤
        μ {ω | (fun r t => W r t ω) ∈ D} + ∑ r, μ {ω | ∃ t, W r t ω ∉ A} := by
  have := hind.isProbabilityMeasure
  have := hind'.isProbabilityMeasure
  have hm : ∀ r, Measurable fun ω t => W r t ω := fun r => .of_eval (h r).measurable
  have hm' : ∀ r, Measurable fun ω t => W' r t ω := fun r => .of_eval (h' r).measurable
  have hG : MeasurableSet {x : ℕ → S | ∀ t, x t ∈ A} := measurableSet_stay hA
  have hle : (Measure.pi fun r => μ.map fun ω t => W r t ω).restrict
      (univ.pi fun _ => {x | ∀ t, x t ∈ A}) ≤ Measure.pi fun r => μ'.map fun ω t => W' r t ω := by
    rw [Measure.restrict_pi_pi]
    exact pi_le_pi fun r => (h r).restrict_law_le (h' r) hA hKA
  have key := le_add_compl_of_restrict_le (.univ_pi fun _ => hG) hD hle
  have hM : Measurable fun ω r t => W r t ω := .of_eval hm
  have hM' : Measurable fun ω r t => W' r t ω := .of_eval hm'
  rw [← (iIndepFun_iff_map_fun_eq_pi_map fun r => (hm r).aemeasurable).1 hind,
    ← (iIndepFun_iff_map_fun_eq_pi_map fun r => (hm' r).aemeasurable).1 hind',
    Measure.map_apply hM hD, Measure.map_apply hM' hD,
    Measure.map_apply hM (MeasurableSet.univ_pi fun _ => hG).compl] at key
  have hexit : μ ((fun ω r t => W r t ω) ⁻¹' (univ.pi fun _ => {x : ℕ → S | ∀ t, x t ∈ A})ᶜ) ≤
      ∑ r, μ {ω | ∃ t, W r t ω ∉ A} := by
    refine (measure_mono fun ω hω => ?_).trans (measure_iUnion_fintype_le μ _)
    simpa using hω
  exact ⟨key.1.trans (add_le_add le_rfl hexit), key.2.trans (add_le_add le_rfl hexit)⟩

/-- **The chance of leaving.** Let a run start in `A`, and from every state in `A` let each kernel
`K t` leave `A` with probability at most `ε`. Then a run of `n` steps leaves `A` with probability at
most `n ε`. -/
theorem IsRun.prob_leave_le [IsProbabilityMeasure π₀] [∀ t, IsSFiniteKernel (K t)]
    (h : IsRun K π₀ μ W) (hA : MeasurableSet A) (h0 : π₀ Aᶜ = 0) {ε : ℝ≥0∞}
    (hε : ∀ t, ∀ x ∈ A, K t x Aᶜ ≤ ε) (n : ℕ) : μ {ω | ∃ t ≤ n, W t ω ∉ A} ≤ n * ε := by
  have := h.isProbabilityMeasure
  have hW := h.measurable
  induction n with
  | zero =>
    rw [← h.zero, Measure.map_apply (hW 0) hA.compl] at h0
    rw [show {ω | ∃ t ≤ 0, W t ω ∉ A} = W 0 ⁻¹' Aᶜ by ext; simp, h0]
    exact zero_le
  | succ n ih =>
    have hstep : μ {ω | W n ω ∈ A ∧ W (n + 1) ω ∉ A} ≤ ε := by
      have hm : MeasurableSet {p : (Finset.Iic n → S) × S |
          p.1 ⟨n, Finset.mem_Iic.2 le_rfl⟩ ∈ A ∧ p.2 ∉ A} :=
        (hA.preimage (by fun_prop)).inter (hA.compl.preimage (by fun_prop))
      have hs := congrArg (fun ρ => ρ {p : (Finset.Iic n → S) × S |
          p.1 ⟨n, Finset.mem_Iic.2 le_rfl⟩ ∈ A ∧ p.2 ∉ A}) (h.step n)
      rw [Measure.map_apply (by fun_prop) hm, Measure.compProd_apply hm] at hs
      refine hs.trans_le ((lintegral_mono (g := fun _ => ε) fun x => ?_).trans_eq ?_)
      swap
      · rw [lintegral_const, measure_univ, mul_one]
      by_cases hx : x ⟨n, Finset.mem_Iic.2 le_rfl⟩ ∈ A
      · exact le_trans (measure_mono fun y (hy : _ ∧ y ∉ A) => hy.2) (hε n _ hx)
      · refine (measure_mono_null (t := ∅) ?_ (by simp)).trans_le zero_le
        exact fun y (hy : _ ∧ y ∉ A) => hx hy.1
    calc μ {ω | ∃ t ≤ n + 1, W t ω ∉ A}
        ≤ μ ({ω | ∃ t ≤ n, W t ω ∉ A} ∪ {ω | W n ω ∈ A ∧ W (n + 1) ω ∉ A}) := by
          refine measure_mono ?_
          rintro ω ⟨t, ht, hω⟩
          by_cases hn : W n ω ∈ A
          · obtain ht | rfl := Nat.le_succ_iff.1 ht
            exacts [Or.inl ⟨t, ht, hω⟩, Or.inr ⟨hn, hω⟩]
          · exact Or.inl ⟨n, le_rfl, hn⟩
      _ ≤ n * ε + ε := (measure_union_le _ _).trans (add_le_add ih hstep)
      _ = (n + 1 : ℕ) * ε := by push_cast; ring

/-- Runs exist for all Markov kernels and every initial law. -/
theorem exists_isRun (K : ℕ → Kernel S S) [∀ t, IsMarkovKernel (K t)] (π₀ : Measure S)
    [IsProbabilityMeasure π₀] : ∃ μ : Measure (ℕ → S), IsRun K π₀ μ fun t ω => ω t := by
  let κ : (n : ℕ) → Kernel ((i : Finset.Iic n) → S) S := fun n =>
    (K n).comap (fun x => x ⟨n, Finset.mem_Iic.2 le_rfl⟩) (by fun_prop)
  refine ⟨Kernel.trajMeasure (X := fun _ => S) π₀ κ, fun t => measurable_pi_apply t, ?_, fun t =>
    (Kernel.map_frestrictLe_trajMeasure_compProd_eq_map_trajMeasure
      (X := fun _ => S) (μ₀ := π₀) (κ := κ) (a := t)).symm⟩
  have h1 : (fun ω : ℕ → S => ω 0) =
      (MeasurableEquiv.piUnique fun _ : Finset.Iic 0 => S) ∘ Preorder.frestrictLe 0 := rfl
  rw [h1, ← Measure.map_map (MeasurableEquiv.measurable _) (by fun_prop), Kernel.trajMeasure,
    Measure.map_comp _ _ (by fun_prop), Kernel.traj_map_frestrictLe, Kernel.partialTraj_self,
    Measure.id_comp, Measure.map_map (MeasurableEquiv.measurable _) (MeasurableEquiv.measurable _),
    MeasurableEquiv.self_comp_symm, Measure.map_id]

theorem IsRun.comp_of_map_eq {μ₀ : Measure (ℕ → S)} (h : IsRun K π₀ μ₀ fun t ω => ω t)
    {X : Ω → ℕ → S} (hX : Measurable X) (hlaw : μ.map X = μ₀) :
    IsRun K π₀ μ fun t ω => X ω t := by
  have key : ∀ {T : Type _} [MeasurableSpace T] {f : (ℕ → S) → T}, Measurable f →
      μ.map (fun ω => f (X ω)) = μ₀.map f := fun hf => by
    rw [← hlaw, Measure.map_map hf hX]
    rfl
  refine ⟨fun t => (measurable_pi_apply t).comp hX,
    (key (measurable_pi_apply 0)).trans h.zero, fun t => ?_⟩
  rw [key (f := fun x => (fun i : Finset.Iic t => x i, x (t + 1))) (by fun_prop),
    key (f := fun x (i : Finset.Iic t) => x i) (by fun_prop)]
  exact h.step t

/-- Independent runs exist, for every number of them. So the conditions of `prob_replicates_le` can
hold for all Markov kernels. -/
theorem exists_independent_runs (ι : Type) (K : ℕ → Kernel S S) [∀ t, IsMarkovKernel (K t)]
    (π₀ : Measure S) [IsProbabilityMeasure π₀] :
    ∃ (Ω : Type u) (_ : MeasurableSpace Ω) (μ : Measure Ω) (W : ι → ℕ → Ω → S),
      (∀ r, IsRun K π₀ μ (W r)) ∧ iIndepFun (fun r ω t => W r t ω) μ := by
  obtain ⟨μ₀, h⟩ := exists_isRun K π₀
  have := h.isProbabilityMeasure
  obtain ⟨Ω, _, μ, X, hX, hlaw, hind, -⟩ := exists_iid ι μ₀
  exact ⟨Ω, _, μ, fun r t ω => X r ω t, fun r => h.comp_of_map_eq (hX r) (hlaw r).map_eq, hind⟩

end Telescopic
