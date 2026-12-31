import Telescopic.Estimator.Tails
import Telescopic.Kernels.Combine
import Telescopic.Kernels.Shared

/-!
# Kernels whose chains meet with a least probability at every step

If the chains meet with probability at least `ε` at every step and from any two states, the meeting
time has a geometric tail (`IsReplicate.measure_lt_meetingTime_le_geometric`). An independence
kernel whose chains share the proposal and the uniform has such an `ε` when its importance weights
are bounded. A mixture that draws the same kernel for both chains has one when a part that it draws
with positive probability does. This file proves both.

Code: `src/telescopic/kernels/independence.py`, `src/telescopic/kernels/mixture.py`;
`docs/concepts/shape.md` and `docs/guide/kernels.md`.
-/

namespace Telescopic

open MeasureTheory ProbabilityTheory Set
open scoped ENNReal

variable {X Θ Ω : Type*} [MeasurableSpace X] [MeasurableEq X] [MeasurableSpace Θ]
  [MeasurableSpace Ω]

section Independence

variable {ν : Measure X} [IsProbabilityMeasure ν] {w : X → ℝ≥0∞}

/-- **Bounded importance weights.** Let the independence kernel propose from `ν` and accept with the
ratio of the weights `w` at the proposal and at the state, and let `w ≤ M`. From any two states, one
coupled step with a shared proposal and a shared uniform makes the chains equal with probability at
least the mean of `w` under `ν` divided by `M`. For weights that are normalized to have mean 1, this
is `1 / M`. -/
theorem div_le_sharedIndependence (hw : Measurable w) {M : ℝ≥0∞} (hM : ∀ x, w x ≤ M) (x y : X) :
    (∫⁻ v, w v ∂ν) / M ≤
      sharedIndependence ν (fun e => w e.2 / w e.1) (x, y) {p | p.1 = p.2} := by
  refine le_trans ?_ (le_sharedIndependence (by fun_prop) x y)
  rw [div_eq_mul_inv, ← lintegral_mul_const _ hw]
  refine lintegral_mono fun v => ?_
  have h : ∀ z, w v / M ≤ min 1 (w v / w z) := fun z =>
    le_min (ENNReal.div_le_of_le_mul (by simpa using hM v)) (ENNReal.div_le_div_left (hM z) _)
  exact le_min (h x) (h y)

/-- **Bounded weights give a geometric tail.** For an independence kernel with weights at most `M`
and chains that share the proposal and the uniform, a pair has not met `n` steps after the lag with
probability at most `(1 - m / M) ^ n`, where `m` is the mean of the weights under the proposal. -/
theorem independence_tail_le (hw : Measurable w) {M : ℝ≥0∞} (hM : ∀ x, w x ≤ M) {π₀ : Measure X}
    [IsProbabilityMeasure π₀] {L : ℕ} {μ : Measure Ω} {W : ℕ → Ω → X × X}
    (hW : IsReplicate (independence ν fun e => w e.2 / w e.1)
      (sharedIndependence ν fun e => w e.2 / w e.1) π₀ L μ W) (n : ℕ) :
    μ {ω | ((n + L : ℕ) : ℕ∞) < meetingTime L W ω} ≤ (1 - (∫⁻ v, w v ∂ν) / M) ^ n := by
  have hr : Measurable fun e : X × X => w e.2 / w e.1 := by fun_prop
  have := isMarkovKernel_independence (ν := ν) hr
  have := isMarkovKernel_sharedIndependence (ν := ν) hr
  exact hW.measure_lt_meetingTime_le_geometric (fun x y _ => div_le_sharedIndependence hw hM x y) n

end Independence

/-- **A mixture keeps the least probability of its parts.** Let a mixture draw the kernel `θ` from
`ρ`, the same for both chains. If the coupled steps of the kernels in `T` make two states `p` equal
with probability at least `ε`, the coupled step of the mixture does so with probability at least `ρ
T * ε`, whatever the other kernels do. -/
theorem mul_le_mixture {ρ : Measure Θ} [SFinite ρ] (K : Kernel (Θ × (X × X)) (X × X)) {T : Set Θ}
    {ε : ℝ≥0∞} {p : X × X} (hε : ∀ θ ∈ T, ε ≤ K (θ, p) {z | z.1 = z.2}) (hT : MeasurableSet T) :
    ρ T * ε ≤ mixture ρ K p {z | z.1 = z.2} := by
  have hD : MeasurableSet {z : X × X | z.1 = z.2} := measurableSet_diagonal
  rw [mixture_apply K p, Measure.bind_apply hD (Kernel.aemeasurable _), mul_comm,
    ← setLIntegral_const]
  exact (setLIntegral_mono' hT hε).trans (setLIntegral_le_lintegral _ _)

end Telescopic
