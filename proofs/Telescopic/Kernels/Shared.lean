import Telescopic.Kernels.Metropolis
import Telescopic.Kernels.Overlap

/-!
# The shared proposal of the independence kernel

Two chains of an independence kernel can use the same proposal and the same uniform number. They
meet when both accept. This file proves that no other coupling of the two kernels makes the chains
equal more often after one step, when the proposal law gives no mass to single points.

Code: `Shared` in `src/telescopic/couplings.py`; `src/telescopic/kernels/independence.py`.
-/

namespace Telescopic

open MeasureTheory ProbabilityTheory Set
open scoped ENNReal unitInterval

variable {X : Type*} [MeasurableSpace X] {ν : Measure X} {r : X × X → ℝ≥0∞}

/-- The independence kernel: propose `y` from `ν` whatever the state `x`, and accept it with the
ratio `r (x, y)`. -/
noncomputable def independence (ν : Measure X) (r : X × X → ℝ≥0∞) : Kernel X X :=
  metropolis (Kernel.const X ν) Prod.snd r

/-- The coupled independence step, with one proposal and one uniform for both chains. -/
noncomputable def sharedIndependence (ν : Measure X) (r : X × X → ℝ≥0∞) :
    Kernel (X × X) (X × X) :=
  coupledMetropolis (common X ν) Prod.snd r

/-- Each chain of the coupled independence step moves by the single step. -/
theorem couples_independence [SFinite ν] (hr : Measurable r) :
    Couples (independence ν r) (sharedIndependence ν r) :=
  couples_metropolis (couples_common ν) measurable_snd hr

/-- The coupled independence step keeps equal states equal. -/
theorem faithful_independence [MeasurableEq X] [SFinite ν] (hr : Measurable r) :
    Faithful (sharedIndependence ν r) :=
  faithful_metropolis (faithful_common ν) measurable_snd hr

variable [IsProbabilityMeasure ν]

theorem isMarkovKernel_independence (hr : Measurable r) : IsMarkovKernel (independence ν r) :=
  isMarkovKernel_metropolis _ measurable_snd hr

theorem isMarkovKernel_sharedIndependence (hr : Measurable r) :
    IsMarkovKernel (sharedIndependence ν r) :=
  have := isMarkovKernel_independence (ν := ν) hr
  (couples_independence hr).isMarkovKernel

/-- From the states `x` and `y`, both chains accept the shared proposal, and so are equal after the
step, with probability at least `∫ min(1, r (x, v), r (y, v)) dν(v)`. -/
theorem le_sharedIndependence [MeasurableEq X] (hr : Measurable r) (x y : X) :
    ∫⁻ v, min (min 1 (r (x, v))) (min 1 (r (y, v))) ∂ν ≤
      sharedIndependence ν r (x, y) {p | p.1 = p.2} := by
  have hm := measurable_settle (next := Prod.snd) measurable_snd hr
  have hD : MeasurableSet {p : X × X | p.1 = p.2} := measurableSet_diagonal
  rw [sharedIndependence, coupledMetropolis_common_apply ν measurable_snd hr,
    Measure.map_apply (by fun_prop) hD, Measure.prod_apply (hD.preimage (by fun_prop))]
  refine lintegral_mono fun v => ?_
  rw [← min_min_min_comm, min_self, ← volume_lt]
  refine measure_mono fun u hu => ?_
  obtain ⟨h1, h2⟩ := lt_min_iff.1 (show ENNReal.ofReal u < min (r (x, v)) (r (y, v)) from hu)
  simp [settle, h1, h2]

theorem independence_apply (hr : Measurable r) (x : X) {s : Set X} (hs : MeasurableSet s)
    (hx : x ∉ s) : independence ν r x s = ∫⁻ v in s, min 1 (r (x, v)) ∂ν := by
  rw [independence, metropolis_apply _ measurable_snd hr x hs, ← lintegral_indicator hs]
  refine lintegral_congr fun v => ?_
  by_cases hv : v ∈ s <;> simp [hx, hv]

/-- The shared proposal and uniform give a maximal coupling of the two independence steps from any
two different states, when `ν` gives no mass to single points. The chains are then equal after the
step with probability `∫ min(1, r (x, v), r (y, v)) dν(v)`. -/
theorem isMaximal_independence [MeasurableEq X]
    [NullSingletonClass ν] (hr : Measurable r) {x y : X} (hxy : x ≠ y) :
    IsMaximal (sharedIndependence ν r (x, y)) ∧
      sharedIndependence ν r (x, y) {p | p.1 = p.2} =
        ∫⁻ v, min (min 1 (r (x, v))) (min 1 (r (y, v))) ∂ν := by
  have hC := couples_independence (ν := ν) hr
  have hle := measure_eq_le_overlap (sharedIndependence ν r (x, y))
  rw [hC.fst, hC.snd] at hle
  have hlower := le_sharedIndependence (ν := ν) hr x y
  set a : X → ℝ≥0∞ := fun v => min 1 (r (x, v))
  set b : X → ℝ≥0∞ := fun v => min 1 (r (y, v))
  have ha : Measurable a := by fun_prop
  have hb : Measurable b := by fun_prop
  have hab : MeasurableSet {v | a v ≤ b v} := measurableSet_le ha hb
  set t : Set X := insert y ({v | a v ≤ b v} \ {x}) with ht
  have htm : MeasurableSet t := (hab.diff (measurableSet_singleton x)).insert y
  have hae : Filter.EventuallyEqSet (ae ν) t {v | a v ≤ b v} :=
    (insert_ae_eq_self _ _).trans (sdiff_null_ae_eq_self (measure_singleton x))
  have hover : overlap (independence ν r x) (independence ν r y) ≤ ∫⁻ v, min (a v) (b v) ∂ν := by
    refine (overlap_le htm).trans_eq ?_
    rw [independence_apply hr x htm (by simp [ht, hxy]),
      independence_apply hr y htm.compl (by simp [ht]), setLIntegral_congr hae,
      setLIntegral_congr hae.compl, lintegral_min_eq_add ν ha hb, withDensity_apply _ hab,
      withDensity_apply _ hab.compl]
  refine ⟨?_, le_antisymm (hle.trans hover) hlower⟩
  rw [IsMaximal, hC.fst, hC.snd]
  exact le_antisymm hle (hover.trans hlower)

end Telescopic
