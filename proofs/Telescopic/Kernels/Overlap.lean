import Mathlib.MeasureTheory.Measure.WithDensity

/-!
# The largest probability that two draws are equal

Two draws with given laws `P` and `Q` can be equal with a probability of at most the overlap of `P`
and `Q`. This file defines the overlap for any two measures, proves this bound (the coupling
inequality), and computes the overlap of two laws with densities as the integral of the smaller
density. A coupling that attains the bound is called maximal. One minus the overlap is the total
variation distance.

It leaves out the existence of a maximal coupling of two arbitrary laws. `Reflection.lean` gives one
for two Gaussians with a shared covariance.

Code: `reflection_maximal`, `maximal` and `discrete_maximal` in `src/telescopic/couplings.py`.
-/

namespace Telescopic

open MeasureTheory Set
open scoped ENNReal

variable {B C : Type*} [MeasurableSpace B] [MeasurableSpace C]

/-- The common mass of `P` and `Q`: the infimum of `P t + Q tᶜ` over the measurable sets `t`. -/
noncomputable def overlap (P Q : Measure B) : ℝ≥0∞ :=
  ⨅ t, ⨅ (_ : MeasurableSet t), P t + Q tᶜ

theorem overlap_le {P Q : Measure B} {t : Set B} (ht : MeasurableSet t) :
    overlap P Q ≤ P t + Q tᶜ := iInf₂_le t ht

theorem overlap_self (P : Measure B) : overlap P P = P univ :=
  le_antisymm ((overlap_le .univ).trans (by simp))
    (le_iInf₂ fun _ ht => (measure_add_measure_compl ht).ge)

/-- The coupling inequality: under any joint law `γ` of two draws, the probability that they are
equal is at most the overlap of the laws of the first and of the second draw. -/
theorem measure_eq_le_overlap (γ : Measure (B × B)) :
    γ {p | p.1 = p.2} ≤ overlap (γ.map Prod.fst) (γ.map Prod.snd) := by
  refine le_iInf₂ fun t ht => ?_
  rw [Measure.map_apply measurable_fst ht, Measure.map_apply measurable_snd ht.compl]
  have hsub : {p : B × B | p.1 = p.2} ⊆ Prod.fst ⁻¹' t ∪ Prod.snd ⁻¹' tᶜ := by
    rintro ⟨x, y⟩ (rfl : x = y)
    exact em (x ∈ t)
  exact (measure_mono hsub).trans (measure_union_le _ _)

/-- The joint law `γ` of two draws is a maximal coupling: the draws are equal with a probability
that is the overlap of the laws that `γ` gives to the first and to the second draw. -/
def IsMaximal (γ : Measure (B × B)) : Prop :=
  γ {p | p.1 = p.2} = overlap (γ.map Prod.fst) (γ.map Prod.snd)

/-- Under a maximal coupling `γ` the two draws are equal at least as often as under any other joint
law `γ'` with the same two laws of the draws. -/
theorem IsMaximal.measure_eq_le {γ γ' : Measure (B × B)} (h : IsMaximal γ)
    (h₁ : γ'.map Prod.fst = γ.map Prod.fst) (h₂ : γ'.map Prod.snd = γ.map Prod.snd) :
    γ' {p | p.1 = p.2} ≤ γ {p | p.1 = p.2} := by
  rw [h, ← h₁, ← h₂]
  exact measure_eq_le_overlap γ'

/-- The same change of coordinates in both laws keeps their overlap. -/
theorem overlap_map (e : B ≃ᵐ C) (P Q : Measure B) :
    overlap (P.map e) (Q.map e) = overlap P Q := by
  refine le_antisymm (le_iInf₂ fun t ht => ?_) (le_iInf₂ fun t ht => ?_)
  · refine (overlap_le (e.symm.measurable ht)).trans_eq ?_
    simp only [e.map_apply, ← preimage_compl, ← preimage_comp, e.symm_comp_self, preimage_id]
  · rw [e.map_apply, e.map_apply, preimage_compl]
    exact overlap_le (e.measurable ht)

theorem lintegral_min_eq_add (μ : Measure B) {p q : B → ℝ≥0∞} (hp : Measurable p)
    (hq : Measurable q) : ∫⁻ x, min (p x) (q x) ∂μ =
      μ.withDensity p {x | p x ≤ q x} + μ.withDensity q {x | p x ≤ q x}ᶜ := by
  have ht : MeasurableSet {x | p x ≤ q x} := measurableSet_le hp hq
  rw [withDensity_apply _ ht, withDensity_apply _ ht.compl, ← lintegral_add_compl _ ht]
  congr 1
  · exact setLIntegral_congr_fun ht fun x hx => min_eq_left hx
  · exact setLIntegral_congr_fun ht.compl fun x hx => min_eq_right (not_le.1 hx).le

/-- The overlap of two laws with densities `p` and `q` is the integral of the smaller of the two
densities. -/
theorem overlap_withDensity (μ : Measure B) {p q : B → ℝ≥0∞} (hp : Measurable p)
    (hq : Measurable q) :
    overlap (μ.withDensity p) (μ.withDensity q) = ∫⁻ x, min (p x) (q x) ∂μ := by
  refine le_antisymm ?_ (le_iInf₂ fun t ht => ?_)
  · rw [lintegral_min_eq_add μ hp hq]
    exact overlap_le (measurableSet_le hp hq)
  · rw [withDensity_apply _ ht, withDensity_apply _ ht.compl, ← lintegral_add_compl _ ht]
    exact add_le_add (lintegral_mono fun x => min_le_left _ _)
      (lintegral_mono fun x => min_le_right _ _)

/-- The total variation distance between two probability measures, in `[0, 1]`: the largest amount
by which the probability of a set under `P` exceeds that under `Q`. -/
noncomputable def variation (P Q : Measure B) : ℝ≥0∞ :=
  ⨆ t, ⨆ (_ : MeasurableSet t), P t - Q t

theorem sub_le_variation {P Q : Measure B} {t : Set B} (ht : MeasurableSet t) :
    P t - Q t ≤ variation P Q := le_iSup₂ (f := fun t (_ : MeasurableSet t) => P t - Q t) t ht

/-- One minus the overlap of two laws is their total variation distance. -/
theorem one_sub_overlap (P Q : Measure B) [IsProbabilityMeasure P] :
    1 - overlap P Q = variation P Q := by
  simp only [variation, overlap, ENNReal.sub_iInf]
  rw [← compl_surjective.iSup_comp]
  refine iSup_congr fun t => iSup_congr_Prop MeasurableSet.compl_iff fun ht => ?_
  rw [compl_compl, ← tsub_tsub, prob_compl_eq_one_sub ht,
    ENNReal.sub_sub_cancel ENNReal.one_ne_top prob_le_one]

end Telescopic
