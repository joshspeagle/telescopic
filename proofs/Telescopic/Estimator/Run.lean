import Mathlib.Probability.Kernel.Composition.MeasureComp
import Mathlib.Probability.Kernel.Composition.ParallelComp

/-!
# One replicate: a pair of chains run as the engine runs it

This file models what `telescopic.engine` does with one replicate, and proves the facts that the
estimator needs. At every time each chain has the law of `P` run from the initial distribution, and
once the pair has met it stays equal. `Existence.lean` constructs a replicate for every kernel and
every coupling.

The engine keeps a pair of states in each lane. At time `t` the first is `X t`. The second is `Y 0`
up to time `L` and `Y (t - L)` from there on. `W t` is that pair.

The model leaves out these parts of the package:

* the cap `max_iter`, so it describes runs with `max_iter=None`. `Meeting/Dropped.lean` covers the
  bias that a cap causes.
* floating-point arithmetic and the random number generator. States are compared with `=` where the
  code uses `==`, which also takes `-0.0` and `0.0` for equal.
* the average over several replicates, and choices made before the run, such as tuned step sizes.

`E` is the space of the whole Markov state. For a kernel that carries more than the position from
step to step, it holds those fields too.

Code: `src/telescopic/engine.py`, `_Start`, `_Batch.advance`; `Kernel.step` and
`Kernel.coupled_step` in `src/telescopic/kernels/base.py`.
-/

namespace Telescopic

open MeasureTheory ProbabilityTheory Set

variable {E : Type*} [MeasurableSpace E]

/-- What the engine needs of `coupled_step`: from two different states, the first state alone moves
by `P` and so does the second. Nothing is asked of a pair of equal states, since the engine never
calls `coupled_step` on one. -/
structure IsCoupling (P : Kernel E E) (Q : Kernel (E × E) (E × E)) : Prop where
  /-- The first chain moves by `P`. -/
  fst : ∀ x y, x ≠ y → (Q (x, y)).map Prod.fst = P x
  /-- The second chain moves by `P`. -/
  snd : ∀ x y, x ≠ y → (Q (x, y)).map Prod.snd = P y

/-- Moving the two chains independently is a coupling. -/
theorem isCoupling_parallelComp (P : Kernel E E) [IsMarkovKernel P] : IsCoupling P (P ∥ₖ P) where
  fst x y _ := by
    rw [Kernel.parallelComp_apply, Measure.map_fst_prod, measure_univ, one_smul]
  snd x y _ := by
    rw [Kernel.parallelComp_apply, Measure.map_snd_prod, measure_univ, one_smul]

/-- The law of `X t`, and of `Y t`: the initial distribution moved `t` times by `P`. -/
noncomputable def chainLaw (π₀ : Measure E) (P : Kernel E E) : ℕ → Measure E
  | 0 => π₀
  | t + 1 => P ∘ₘ chainLaw π₀ P t

/-- If one step by `K` moves the function `f` of the state by the kernel `R`, then it moves the law
of `f` by `R`. -/
theorem map_comp_of_map_eq_comap {G : Type*} [MeasurableSpace G] {K : Kernel G G} {R : Kernel E E}
    {f : G → E} (hf : Measurable f) (h : K.map f = R.comap f hf) (ρ : Measure G) :
    (K ∘ₘ ρ).map f = R ∘ₘ ρ.map f := by
  rw [Measure.map_comp _ _ hf, h, ← Kernel.comp_deterministic_eq_comap, ← Measure.comp_assoc,
    Measure.deterministic_comp_eq_map]

variable [MeasurableEq E]

open Classical in
/-- One iteration of the engine on a lane, from time `t` to `t + 1`. Before the lag, the first
chain moves alone. After it, a pair of equal states moves together by one draw of `P`, and a pair
of different states moves by `coupled_step`. -/
noncomputable def laneStep (P : Kernel E E) (Q : Kernel (E × E) (E × E)) (L t : ℕ) :
    Kernel (E × E) (E × E) :=
  if t < L then P ∥ₖ Kernel.id
  else Kernel.piecewise (measurableSet_diagonal (α := E))
    ((P.map fun x => (x, x)).comap Prod.fst measurable_fst) Q

/-- `W` is a replicate: the pair starts with both states drawn from `π₀`, and moves from each time
to the next by the engine's iteration. The two initial states may depend on each other. The engine
draws them independently, which is one such case. The structure fixes the joint law of consecutive
pairs. The results with conditions on the target also assume independent initial states. -/
structure IsReplicate {Ω : Type*} [MeasurableSpace Ω] (P : Kernel E E)
    (Q : Kernel (E × E) (E × E)) (π₀ : Measure E) (L : ℕ) (μ : Measure Ω) (W : ℕ → Ω → E × E) :
    Prop where
  /-- Every state is a random variable. -/
  measurable : ∀ t, Measurable (W t)
  /-- `X 0` has the initial law. -/
  fst_zero : μ.map (fun ω => (W 0 ω).1) = π₀
  /-- `Y 0` has the initial law. -/
  snd_zero : μ.map (fun ω => (W 0 ω).2) = π₀
  /-- The joint law of the pair at times `t` and `t + 1` is that of one iteration of the engine. -/
  step : ∀ t, μ.map (fun ω => (W t ω, W (t + 1) ω)) = μ.map (W t) ⊗ₘ laneStep P Q L t

section laneStep

variable {P : Kernel E E} {Q : Kernel (E × E) (E × E)}

open Classical in
theorem laneStep_apply_eq {L t : ℕ} (ht : L ≤ t) (x : E) :
    laneStep P Q L t (x, x) = (P x).map fun z => (z, z) := by
  rw [laneStep, ite_eq_right (by omega), Kernel.piecewise_apply, ite_eq_left (by simp),
    Kernel.comap_apply, Kernel.map_apply _ (by fun_prop)]

open Classical in
theorem laneStep_apply_ne {L t : ℕ} (ht : L ≤ t) {x y : E} (hxy : x ≠ y) :
    laneStep P Q L t (x, y) = Q (x, y) := by
  rw [laneStep, ite_eq_right (by omega), Kernel.piecewise_apply, ite_eq_right (by simpa using hxy)]

variable [IsMarkovKernel P]

theorem laneStep_map_snd_of_lt {L t : ℕ} (ht : t < L) :
    (laneStep P Q L t).map Prod.snd = Kernel.id.comap Prod.snd measurable_snd := by
  ext1 ⟨x, y⟩
  rw [Kernel.map_apply _ measurable_snd, Kernel.comap_apply, laneStep, ite_eq_left ht,
    Kernel.parallelComp_apply, Measure.map_snd_prod]
  simp

theorem laneStep_map_fst (hQ : IsCoupling P Q) (L t : ℕ) :
    (laneStep P Q L t).map Prod.fst = P.comap Prod.fst measurable_fst := by
  ext1 ⟨x, y⟩
  rw [Kernel.map_apply _ measurable_fst, Kernel.comap_apply]
  by_cases ht : t < L
  · rw [laneStep, ite_eq_left ht, Kernel.parallelComp_apply, Measure.map_fst_prod]
    simp
  · by_cases hxy : x = y
    · subst hxy
      rw [laneStep_apply_eq (by omega), Measure.map_map measurable_fst (by fun_prop)]
      exact Measure.map_id
    · rw [laneStep_apply_ne (by omega) hxy, hQ.fst x y hxy]

omit [IsMarkovKernel P] in
theorem laneStep_map_snd (hQ : IsCoupling P Q) {L t : ℕ} (ht : L ≤ t) :
    (laneStep P Q L t).map Prod.snd = P.comap Prod.snd measurable_snd := by
  ext1 ⟨x, y⟩
  rw [Kernel.map_apply _ measurable_snd, Kernel.comap_apply]
  by_cases hxy : x = y
  · subst hxy
    rw [laneStep_apply_eq ht, Measure.map_map measurable_snd (by fun_prop)]
    exact Measure.map_id
  · rw [laneStep_apply_ne ht hxy, hQ.snd x y hxy]

instance [IsMarkovKernel Q] (L t : ℕ) : IsMarkovKernel (laneStep P Q L t) := by
  have : IsMarkovKernel (P.map fun x => (x, x)) := Kernel.IsMarkovKernel.map P (by fun_prop)
  unfold laneStep
  split_ifs <;> infer_instance

end laneStep

instance {π₀ : Measure E} [IsProbabilityMeasure π₀] {P : Kernel E E} [IsMarkovKernel P] (t : ℕ) :
    IsProbabilityMeasure (chainLaw π₀ P t) := by
  induction t with
  | zero => assumption
  | succ t ih => unfold chainLaw; infer_instance

namespace IsReplicate

variable {Ω : Type*} [MeasurableSpace Ω] {P : Kernel E E} {Q : Kernel (E × E) (E × E)}
  {π₀ : Measure E} {L : ℕ} {μ : Measure Ω} {W : ℕ → Ω → E × E}

theorem isProbabilityMeasure [IsProbabilityMeasure π₀] (hW : IsReplicate P Q π₀ L μ W) :
    IsProbabilityMeasure μ := by
  have hmap : IsProbabilityMeasure (μ.map fun ω => (W 0 ω).1) := hW.fst_zero ▸ inferInstance
  exact Measure.isProbabilityMeasure_of_map (hW.measurable 0).fst.aemeasurable

variable [IsMarkovKernel P] [IsMarkovKernel Q]

theorem map_succ [IsProbabilityMeasure π₀] (hW : IsReplicate P Q π₀ L μ W) (t : ℕ) :
    μ.map (W (t + 1)) = laneStep P Q L t ∘ₘ μ.map (W t) := by
  have := hW.isProbabilityMeasure
  have h := congrArg (Measure.map Prod.snd) (hW.step t)
  rw [Measure.map_map measurable_snd ((hW.measurable t).prodMk (hW.measurable (t + 1)))] at h
  rw [← Measure.snd_compProd, Measure.snd, ← h]
  rfl

/-- If a function `f` of the pair moves by the kernel `R` in one iteration, so does its law. -/
theorem map_comp_succ [IsProbabilityMeasure π₀] (hW : IsReplicate P Q π₀ L μ W) {t : ℕ}
    {f : E × E → E} (hf : Measurable f) {R : Kernel E E}
    (hstep : (laneStep P Q L t).map f = R.comap f hf) :
    μ.map (fun ω => f (W (t + 1) ω)) = R ∘ₘ μ.map (fun ω => f (W t ω)) := by
  have hcomp : ∀ s, μ.map (fun ω => f (W s ω)) = (μ.map (W s)).map f := fun s =>
    (Measure.map_map hf (hW.measurable s)).symm
  rw [hcomp, hcomp, hW.map_succ, map_comp_of_map_eq_comap hf hstep]

-- If `f` moves by the kernel `R` in one iteration, the joint law of its values at times `t` and
-- `t + 1` is its law at time `t` followed by `R`.
theorem measure_comp_succ [IsProbabilityMeasure π₀] (hW : IsReplicate P Q π₀ L μ W)
    {t : ℕ} {f : E × E → E} (hf : Measurable f) {R : Kernel E E} [IsSFiniteKernel R]
    (hstep : (laneStep P Q L t).map f = R.comap f hf) {s : Set (E × E)} (hs : MeasurableSet s) :
    μ {ω | (f (W t ω), f (W (t + 1) ω)) ∈ s} = (μ.map (fun ω => f (W t ω)) ⊗ₘ R) s := by
  have := hW.isProbabilityMeasure
  have hs' := hs.preimage (hf.prodMap hf)
  have hmap : μ.map (fun ω => f (W t ω)) = (μ.map (W t)).map f :=
    (Measure.map_map hf (hW.measurable t)).symm
  rw [hmap, Measure.compProd_apply hs,
    lintegral_map (Kernel.measurable_kernel_prodMk_left hs) hf]
  refine (Measure.map_apply ((hW.measurable t).prodMk (hW.measurable _)) hs').symm.trans ?_
  rw [hW.step, Measure.compProd_apply hs']
  refine lintegral_congr fun z => ?_
  rw [← Kernel.comap_apply R hf, ← hstep, Kernel.map_apply' _ hf _ (hs.preimage (by fun_prop))]
  rfl

/-- **The law of the first chain:** at every time `t`, `X t` has the law `π₀ Pᵗ`. -/
theorem map_fst [IsProbabilityMeasure π₀] (hQ : IsCoupling P Q) (hW : IsReplicate P Q π₀ L μ W)
    (t : ℕ) : μ.map (fun ω => (W t ω).1) = chainLaw π₀ P t := by
  induction t with
  | zero => exact hW.fst_zero
  | succ t ih => rw [hW.map_comp_succ measurable_fst (laneStep_map_fst hQ L t), ih, chainLaw]

/-- **The law of the second chain:** at every time `t`, `Y t` has the law `π₀ Pᵗ`, the same as
`X t`. -/
theorem map_snd [IsProbabilityMeasure π₀] (hQ : IsCoupling P Q) (hW : IsReplicate P Q π₀ L μ W)
    (t : ℕ) : μ.map (fun ω => (W (t + L) ω).2) = chainLaw π₀ P t := by
  have start : ∀ s ≤ L, μ.map (fun ω => (W s ω).2) = π₀ := by
    intro s hs
    induction s with
    | zero => exact hW.snd_zero
    | succ s ih =>
      rw [hW.map_comp_succ measurable_snd (laneStep_map_snd_of_lt hs), ih (by omega),
        Measure.id_comp]
  induction t with
  | zero => simpa [chainLaw] using start L le_rfl
  | succ t ih =>
    rw [show t + 1 + L = t + L + 1 by omega,
      hW.map_comp_succ measurable_snd (laneStep_map_snd hQ (by omega)), ih, chainLaw]

omit [IsMarkovKernel P] [IsMarkovKernel Q] in
/-- What holds with probability 1 for one iteration from every pair of states holds with
probability 1 for the pairs at times `t` and `t + 1`. -/
theorem ae_step [IsProbabilityMeasure π₀] (hW : IsReplicate P Q π₀ L μ W) {t : ℕ}
    {p : (E × E) × (E × E) → Prop} (hp : MeasurableSet {w | p w})
    (h : ∀ a, ∀ᵐ b ∂laneStep P Q L t a, p (a, b)) : ∀ᵐ ω ∂μ, p (W t ω, W (t + 1) ω) := by
  have := hW.isProbabilityMeasure
  refine ae_of_ae_map ((hW.measurable t).prodMk (hW.measurable (t + 1))).aemeasurable ?_
  rw [hW.step t]
  exact Measure.ae_compProd_of_ae_ae hp (ae_of_all _ h)

omit [IsMarkovKernel P] [IsMarkovKernel Q] in
/-- **The pair stays together:** with probability 1, a pair that is equal at some time `t ≥ L` is
equal at every later time. The engine enforces this itself, whatever `coupled_step` does with equal
states. -/
theorem ae_faithful [IsProbabilityMeasure π₀] (hW : IsReplicate P Q π₀ L μ W) :
    ∀ᵐ ω ∂μ, ∀ s t, L ≤ s → s ≤ t → (W s ω).1 = (W s ω).2 → (W t ω).1 = (W t ω).2 := by
  have hnext : ∀ᵐ ω ∂μ, ∀ t, L ≤ t → (W t ω).1 = (W t ω).2 →
      (W (t + 1) ω).1 = (W (t + 1) ω).2 := by
    refine ae_all_iff.2 fun t => ?_
    by_cases ht : L ≤ t
    swap
    · exact ae_of_all _ fun ω h => absurd h ht
    have hm : MeasurableSet {w : (E × E) × (E × E) | w.1.1 = w.1.2 → w.2.1 = w.2.2} :=
      (measurableSet_eq_fun (by fun_prop) (by fun_prop)).imp
        (measurableSet_eq_fun (by fun_prop) (by fun_prop))
    refine (hW.ae_step hm ?_).mono fun ω hω _ => hω
    rintro ⟨x, y⟩
    by_cases hxy : x = y
    · subst hxy
      rw [laneStep_apply_eq ht]
      exact (ae_map_iff (by fun_prop) (hm.preimage measurable_prodMk_left)).2
        (ae_of_all _ fun _ _ => rfl)
    · exact ae_of_all _ fun b hb => absurd hb hxy
  filter_upwards [hnext] with ω hω s t hs hst heq
  induction t, hst using Nat.le_induction with
  | base => exact heq
  | succ t hst ih => exact hω t (by omega) ih

end IsReplicate

end Telescopic
