import Telescopic.Diagnostics.Restricted
import Telescopic.Meeting.Example

/-!
# Examples for the results on diagnostics

A chain on two states that seldom changes its state meets the conditions of `IsRun.prob_path_le`,
with the kernel of `confined` as the second one. Replicates as in `prob_diagnostic_le` exist by
`exists_independent_runs`. Its target gives each state the mass `1 / 2`, and a run of it looks like
a run that has one state alone.
-/

namespace Telescopic.Example

open MeasureTheory ProbabilityTheory Set
open scoped ENNReal unitInterval

/-- An example of a missed region. The chain on two states changes its state with probability `δ`
at every step, so its target gives each state the mass `1 / 2` (`invariant_flipChain`). A run of
`n` steps from the state `true` exists. For every rule that is silent when all `n + 1` states are
`true`, it is silent with probability at least `1 - n δ`. With `δ = 10⁻⁶` and a thousand steps this
is 0.999, although the run has missed half of the target. -/
theorem exists_silent_run (δ : I) :
    ∃ μ : Measure (ℕ → Bool), IsRun (fun _ => flipChain δ) (Measure.dirac true) μ (fun t ω => ω t) ∧
      ∀ (n : ℕ) (D : Set (Finset.Iic n → Bool)), (fun _ => true) ∈ D →
        1 ≤ μ {ω | (fun i : Finset.Iic n => ω i) ∈ D} + n * ENNReal.ofReal δ := by
  have hA : MeasurableSet ({true} : Set Bool) := measurableSet_singleton true
  have hc : ({true} : Set Bool)ᶜ = {!true} := by ext c; cases c <;> simp
  have := isMarkovKernel_confined hA (flipChain δ)
  obtain ⟨μ, h⟩ := exists_isRun (fun _ => flipChain δ) (Measure.dirac true)
  obtain ⟨μ', h'⟩ := exists_isRun (fun _ => confined {true} (flipChain δ)) (Measure.dirac true)
  have := h'.isProbabilityMeasure
  refine ⟨μ, h, fun n D hD => ?_⟩
  have hleave := h.prob_leave_le hA (by simp) (ε := ENNReal.ofReal δ) (fun _ x hx => by
    rw [mem_singleton_iff.1 hx, hc, flipChain_not]) n
  have hstay := h'.prob_leave_le hA (by simp) (ε := 0) (fun _ x hx => by
    exact (confined_compl hA _ hx).le) n
  rw [mul_zero, nonpos_iff_eq_zero] at hstay
  have hone : 1 ≤ μ' {ω | (fun i : Finset.Iic n => ω i) ∈ D} := by
    rw [← measure_univ (μ := μ')]
    refine (measure_mono (t := {ω | (fun i : Finset.Iic n => ω i) ∈ D} ∪
      {ω | ∃ t ≤ n, ω t ∉ ({true} : Set Bool)}) fun ω _ => ?_).trans
        ((measure_union_le _ _).trans_eq (by rw [hstay, add_zero]))
    by_cases hω : ∃ t ≤ n, ω t ∉ ({true} : Set Bool)
    · exact Or.inr hω
    · push Not at hω
      have : (fun i : Finset.Iic n => ω i) = fun _ => true := by
        ext i
        simpa using hω i (Finset.mem_Iic.1 i.property)
      exact Or.inl (by rw [mem_ofPred_eq, this]; exact hD)
  exact hone.trans ((h.prob_path_le h' hA (fun _ => movesWithin_confined hA _)
    (.of_discrete : MeasurableSet D)).2.trans (add_le_add le_rfl hleave))

/-- Independent events of the same probability exist, for every number of them and every probability
`p`. With them the conditions of `upperLimit_covers` hold, and with the estimates `H r` that are 1
on `E r` and 0 elsewhere also those of `prob_all_zero_le` and `prob_all_one_le`. -/
theorem exists_independent_events (ι : Type) (p : I) :
    ∃ (Ω : Type) (_ : MeasurableSpace Ω) (μ : Measure Ω) (E : ι → Set Ω),
      IsProbabilityMeasure μ ∧ (∀ r, MeasurableSet (E r)) ∧ iIndepSet E μ ∧
        (∀ r, μ.real (E r) = p) ∧ iIndepFun (fun r => (E r).indicator (1 : Ω → ℝ)) μ := by
  obtain ⟨Ω, _, μ, X, hX, hlaw, hind, hμ⟩ := exists_iid ι (volume : Measure I)
  have hE : ∀ r, MeasurableSet {ω | X r ω < p} := fun r => (hX r) measurableSet_Iio
  have hset : iIndepSet (fun r => {ω | X r ω < p}) μ := by
    refine (iIndepSet_iff_meas_biInter hE).2 fun s => ?_
    exact hind.meas_biInter fun r _ => ⟨Iio p, measurableSet_Iio, rfl⟩
  refine ⟨Ω, _, μ, fun r => {ω | X r ω < p}, hμ, hE, hset, fun r => ?_, ?_⟩
  · change μ.real (X r ⁻¹' Iio p) = p
    rw [← map_measureReal_apply (hX r) measurableSet_Iio, (hlaw r).map_eq, measureReal_def,
      unitInterval.volume_Iio, ENNReal.toReal_ofReal p.property.1]
  · exact hset.iIndepFun_indicator

end Telescopic.Example
