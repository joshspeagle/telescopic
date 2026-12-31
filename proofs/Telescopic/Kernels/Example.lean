import Telescopic.Estimator.Existence
import Telescopic.Kernels.Estimate
import Telescopic.Kernels.Hmc
import Telescopic.Kernels.Shared

/-!
# Examples

The standard Gaussian on `E` meets the conditions of the results on MALA and HMC, with the right
gradient and with a wrong one. The conditions of the result on the estimate hold together for an
independence kernel that proposes from the target, whose coupled chains meet in one step.
-/

namespace Telescopic.Example

open MeasureTheory ProbabilityTheory
open scoped ENNReal

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]
  [MeasurableSpace E] [BorelSpace E]

/-- MALA on the standard Gaussian, whose gradient `∇ log f` is `-x`, with the step size `ε`. It is
reversible with respect to the Gaussian. -/
theorem isReversible_mala_gaussian (ε : ℝ) :
    (langevin (ε • ContinuousLinearMap.id ℝ E) (fun x => -(ε • x))
      fun x => gaussianWeight x).IsReversible (stdGaussian E) := by
  rw [stdGaussian_eq_withDensity]
  exact isReversible_langevin _ _ (by fun_prop) (fun _ => ENNReal.coe_ne_top) (by fun_prop)

/-- HMC with a gradient of the wrong sign leaves the standard Gaussian invariant too. The random
step size here is uniform on `[0, 1]`, a trajectory has three leapfrog steps, and every other step
on average is a random walk. -/
theorem invariant_hmc_wrong_gradient : (hmc (ContinuousLinearMap.id ℝ E) (fun x => x)
    (fun x => gaussianWeight x) 3 (ContinuousLinearMap.id ℝ E) (volume.restrict (Set.Icc 0 1))
      ((2⁻¹ : ℝ≥0∞) • Measure.count)).Invariant (stdGaussian E) := by
  have h1 : IsProbabilityMeasure (volume.restrict (Set.Icc (0 : ℝ) 1)) := ⟨by simp⟩
  have h2 : IsProbabilityMeasure ((2⁻¹ : ℝ≥0∞) • (Measure.count : Measure Bool)) := ⟨by
    rw [smul_apply, Measure.count_univ]
    simpa using ENNReal.inv_mul_cancel two_ne_zero ENNReal.ofNat_ne_top⟩
  rw [stdGaussian_eq_withDensity]
  exact invariant_hmc _ _ 3 (by fun_prop) measurable_id (fun _ => ENNReal.coe_ne_top) _ _ _

theorem invariant_independence_one {X : Type*} [MeasurableSpace X] {π : Measure X}
    [IsProbabilityMeasure π] : (independence π fun _ => 1).Invariant π := by
  ext s hs
  simp [Measure.bind_apply hs (Kernel.aemeasurable _), independence,
    metropolis_apply _ measurable_snd measurable_const _ hs, lintegral_indicator_one hs]

/-- **The conditions of `estimate_of_invariant` hold together.** The kernel proposes from the target
`π` itself and accepts, and the two chains share the proposal. A replicate exists from every start
`π₀` that is at most a finite multiple of `π`, and its estimate has a finite second moment and the
mean of `h` under `π`. This holds for every bounded measurable `h`, every lag `L ≥ 1` and every
nonempty set `S` of averaged times. -/
theorem exists_estimate_independence {X : Type*} [MeasurableSpace X] [MeasurableEq X]
    {π₀ π : Measure X} [IsProbabilityMeasure π₀] [IsProbabilityMeasure π] {B : ℝ≥0∞} (hB : B ≠ ∞)
    (hπ₀ : π₀ ≤ B • π) {h : X → ℝ} (hh : Measurable h) {C : ℝ} (hC : ∀ x, ‖h x‖ ≤ C) {L : ℕ}
    (hL : 1 ≤ L) {S : Finset ℕ} (hS : S.Nonempty) :
    ∃ μ : Measure (ℕ → X × X),
      IsReplicate (independence π fun _ => 1) (sharedIndependence π fun _ => 1) π₀ L μ
        (fun t ω => ω t) ∧
      MemLp (replicateEstimate S L (fun t (ω : ℕ → X × X) => ω t) h) 2 μ ∧
      ∫ ω, replicateEstimate S L (fun t (ω : ℕ → X × X) => ω t) h ω ∂μ = ∫ x, h x ∂π := by
  have hr : Measurable fun _ : X × X => (1 : ℝ≥0∞) := measurable_const
  have := isMarkovKernel_independence (ν := π) hr
  have hQ := couples_independence (ν := π) hr
  have := hQ.isMarkovKernel
  obtain ⟨μ, hW, hind, -⟩ :=
    exists_isReplicate (independence π fun _ => 1) (sharedIndependence π fun _ => 1) π₀ L
  obtain ⟨μ', hW', hind', -⟩ :=
    exists_isReplicate (independence π fun _ => 1) (sharedIndependence π fun _ => 1) π 0
  have := hW'.isProbabilityMeasure
  have hone : ∀ᵐ ω ∂μ', meetingTime 0 (fun t (ω : ℕ → X × X) => ω t) ω ≤ 1 := by
    have := hW'.measure_lt_meetingTime_le_geometric (ε := 1)
      (fun x y _ => by simpa using le_sharedIndependence (ν := π) hr x y) 1
    simpa [ae_iff] using this
  refine ⟨μ, hW, estimate_of_invariant invariant_independence_one hQ hW hind hW' hind' hB hπ₀ hL
    hS (p := ∞) one_le_two (by simp) (.of_bound hh.aestronglyMeasurable C (ae_of_all _ hC)) (κ := 3)
    (by norm_num) (ne_top_of_le_ne_top ENNReal.one_ne_top ?_)⟩
  exact (lintegral_mono_ae <| hone.mono fun ω hω => ENNReal.rpow_le_one
    (by simpa using ENat.toENNReal_le.2 hω) (by norm_num)).trans_eq (by simp)

end Telescopic.Example
