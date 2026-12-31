import Telescopic.Estimator.Stationary
import Telescopic.Kernels.Leapfrog

/-!
# From the kernels to an unbiased estimate

The results on the estimator assume a kernel that leaves the target invariant and a coupling that
moves each chain by it. The kernels of the package have both properties, so what is left are
conditions on the start, the test function and the meeting time. This file states the result for
any kernel with these two properties. It then applies the result to the coupled Langevin step, which
covers MALA, tamed MALA and the random walk.

Whether the meeting time has the moment that the results ask for depends on the target. The file
does not prove it for any target.

Code: `src/telescopic/kernels/`, `src/telescopic/engine.py`.
-/

namespace Telescopic

open MeasureTheory ProbabilityTheory Set
open scoped ENNReal

variable {X F Ω Ω' : Type*} [MeasurableSpace X] [NormedAddCommGroup F] [NormedSpace ℝ F]
  [MeasurableSpace Ω] [MeasurableSpace Ω'] {π₀ π : Measure X}
  [IsProbabilityMeasure π₀] [IsProbabilityMeasure π] {L : ℕ} {μ : Measure Ω} {W : ℕ → Ω → X × X}
  {μ' : Measure Ω'} {W' : ℕ → Ω' → X × X}

/-- A kernel `P` that leaves the target `π` invariant, with a coupled step `Q` whose chains each
move by `P`, gives an estimate with a finite `q`-th moment and the mean of `h` under `π`, for every
lag `L ≥ 1` and every nonempty set `S` of averaged times. The conditions left are on the start, the
test function and the meeting time. The two chains start independently from `π₀`, which is at most a
finite `B` times `π`, `h` has `p > q ≥ 1` moments under `π`, and the meeting time of two chains
started independently from `π` and coupled without a lag has the moment of order `κ`, with `κ (1 / q
- 1 / p) > 1`. -/
theorem estimate_of_invariant [MeasurableEq X] {P : Kernel X X} [IsMarkovKernel P]
    {Q : Kernel (X × X) (X × X)} (hP : P.Invariant π) (hQ : Couples P Q)
    (hW : IsReplicate P Q π₀ L μ W) (hind : μ.map (W 0) = π₀.prod π₀)
    (hW' : IsReplicate P Q π 0 μ' W') (hind' : μ'.map (W' 0) = π.prod π) {B : ℝ≥0∞}
    (hBtop : B ≠ ∞) (hB : π₀ ≤ B • π) (hL : 1 ≤ L) {S : Finset ℕ} (hS : S.Nonempty)
    {h : X → F} {p q : ℝ≥0∞}
    (hq : 1 ≤ q) (hqp : q < p) (hh : MemLp h p π) {κ : ℝ}
    (hκ : 1 < κ * (1 / q.toReal - 1 / p.toReal))
    (hmoment : ∫⁻ ω, (meetingTime 0 W' ω : ℝ≥0∞) ^ κ ∂μ' ≠ ∞) :
    MemLp (replicateEstimate S L W h) q μ ∧ ∫ ω, replicateEstimate S L W h ω ∂μ = ∫ x, h x ∂π := by
  have := hQ.isMarkovKernel
  exact IsReplicate.memLp_and_integral_of_stationary_moment hQ.isCoupling hW hind hW' hind'
    hP.def hBtop hB hL hS hq hqp hh
    (pos_of_mul_pos_left (zero_lt_one.trans hκ) (exponent_pos hq hqp).le) hκ hmoment

section Langevin

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]
  [MeasurableSpace E] [BorelSpace E] (B : E ≃L[ℝ] E) (g : E → E) {f : E → ℝ≥0∞}

omit [BorelSpace E] in
/-- The Langevin kernel does not depend on the constant that normalizes the target density, so the
next result covers a density that is known up to a constant. -/
theorem langevin_const_mul (B : E →L[ℝ] E) (g : E → E) (f : E → ℝ≥0∞) {c : ℝ≥0∞} (hc : c ≠ 0)
    (hc' : c ≠ ∞) : langevin B g (fun x => c * f x) = langevin B g f :=
  congrArg (metropolis _ _) <| funext fun e => by
    simp only [langevinRatio, ENNReal.mul_div_mul_left _ _ hc hc']

/-- One replicate of the coupled Langevin step with a normalized target density `f` gives an
estimate with a finite `q`-th moment and the mean of `h` under the target. This covers MALA, tamed
MALA and the random walk, for every measurable `g` and every invertible `B`, under the same
conditions on the run. -/
theorem estimate_langevin (hf : Measurable f) (hf' : ∀ x, f x ≠ ∞) (hg : Measurable g)
    [IsProbabilityMeasure (volume.withDensity f)] {π₀ : Measure E} [IsProbabilityMeasure π₀]
    {W : ℕ → Ω → E × E} {W' : ℕ → Ω' → E × E}
    (hW : IsReplicate (langevin B g f) (coupledLangevin g B f) π₀ L μ W)
    (hind : μ.map (W 0) = π₀.prod π₀)
    (hW' : IsReplicate (langevin B g f) (coupledLangevin g B f) (volume.withDensity f) 0 μ' W')
    (hind' : μ'.map (W' 0) = (volume.withDensity f).prod (volume.withDensity f)) {c : ℝ≥0∞}
    (hc : c ≠ ∞) (hπ₀ : π₀ ≤ c • volume.withDensity f) (hL : 1 ≤ L) {S : Finset ℕ}
    (hS : S.Nonempty) {h : E → F} {p q : ℝ≥0∞} (hq : 1 ≤ q) (hqp : q < p)
    (hh : MemLp h p (volume.withDensity f)) {κ : ℝ}
    (hκ : 1 < κ * (1 / q.toReal - 1 / p.toReal))
    (hmoment : ∫⁻ ω, (meetingTime 0 W' ω : ℝ≥0∞) ^ κ ∂μ' ≠ ∞) :
    MemLp (replicateEstimate S L W h) q μ ∧
      ∫ ω, replicateEstimate S L W h ω ∂μ = ∫ x, h x ∂volume.withDensity f := by
  have : IsMarkovKernel (langevin (B : E →L[ℝ] E) g f) :=
    isMarkovKernel_metropolis _ (by fun_prop) (by fun_prop)
  exact estimate_of_invariant (isReversible_langevin _ g hf hf' hg).invariant
    (couples_langevin g B hf hg) hW hind hW' hind' hc hπ₀ hL hS hq hqp hh hκ hmoment

end Langevin

end Telescopic
