import Telescopic.Control.CrossFit
import Telescopic.Control.Stein
import Telescopic.Convergence.Density
import Mathlib.Probability.Kernel.Invariance

/-!
# The adjusted estimate of a run is unbiased

This file puts the parts together: the results on one replicate, the Stein terms and the
cross-fitted weights. `crossFitEstimate_unbiased` takes the convergence of the chain and a condition
on the meeting time of the replicates. `Convergence/Summary.lean` gives the convergence for the
kernels of the package, from a point for example. `crossFitEstimate_unbiased_of_start` puts the
conditions on the target. Its start can be wider than the target.

The condition on the reported gradient `G` is that `f G_j` is the weak derivative of the density `f`
along every coordinate `j`. `isWeakDeriv_of_segments_ae` derives it from the condition on random
segments, for a density that is positive almost everywhere. The weak derivative also covers a
density that is 0 outside a region, when `f` falls to 0 at the edge without a jump.

The state of the chain is the position. The results leave out kernels whose state holds more
fields, the cap `max_iter`, the fallback of the code to the plain estimate after a look at the
whole run, and the standard error.

Code: `control_variate_estimate` in `src/telescopic/control_variates.py`, `docs/theory.md` (Control
variates).
-/

namespace Telescopic

open MeasureTheory ProbabilityTheory Filter
open scoped ENNReal Topology

/-- A replicate stays one when its probability space is replaced by a larger one, such as the space
of several replicates: `W t (φ ω)` is a replicate if `W t ω` is and `φ` preserves the measure. -/
theorem IsReplicate.comp_measurePreserving {E Ω Ω' : Type*} [MeasurableSpace E] [MeasurableEq E]
    [MeasurableSpace Ω] [MeasurableSpace Ω'] {P : Kernel E E} {Q : Kernel (E × E) (E × E)}
    {π₀ : Measure E} {L : ℕ} {μ : Measure Ω} {μ' : Measure Ω'} {W : ℕ → Ω → E × E}
    (hW : IsReplicate P Q π₀ L μ W) {φ : Ω' → Ω} (hφ : MeasurePreserving φ μ' μ) :
    IsReplicate P Q π₀ L μ' fun t ω => W t (φ ω) where
  measurable t := (hW.measurable t).comp hφ.measurable
  fst_zero := by
    rw [← hW.fst_zero, ← hφ.map_eq, Measure.map_map (hW.measurable 0).fst hφ.measurable]
    rfl
  snd_zero := by
    rw [← hW.snd_zero, ← hφ.map_eq, Measure.map_map (hW.measurable 0).snd hφ.measurable]
    rfl
  step t := by
    have h := hW.step t
    rw [← hφ.map_eq, Measure.map_map (hW.measurable t) hφ.measurable, Measure.map_map
      ((hW.measurable t).prodMk (hW.measurable (t + 1))) hφ.measurable] at h
    exact h

variable {ι I J Ω Ω' : Type*} [Fintype ι] [Fintype I] [Nonempty I] [DecidableEq J]
  [MeasurableSpace Ω] [MeasurableSpace Ω'] {f : EuclideanSpace ℝ ι → ℝ}
  {G : EuclideanSpace ℝ ι → EuclideanSpace ℝ ι} {π₀ : Measure (EuclideanSpace ℝ ι)}
  [IsProbabilityMeasure π₀] [IsProbabilityMeasure (realDensity f)] {L : ℕ} {μ : Measure Ω}
  {W : I → ℕ → Ω → EuclideanSpace ℝ ι × EuclideanSpace ℝ ι}
  {μ' : Measure Ω'} {W' : ℕ → Ω' → EuclideanSpace ℝ ι × EuclideanSpace ℝ ι}

/-- The row `(a_r, z_r)` of a replicate: its estimate of `h` and its estimates of the Stein terms
for the reported gradient `G`, from the same pair of chains. -/
noncomputable def replicateRow (S : Finset ℕ) (L : ℕ)
    (W : ℕ → Ω → EuclideanSpace ℝ ι × EuclideanSpace ℝ ι) (h : EuclideanSpace ℝ ι → ℝ)
    (G : EuclideanSpace ℝ ι → EuclideanSpace ℝ ι) (ω : Ω) : ℝ × (ι ⊕ ι → ℝ) :=
  (replicateEstimate S L W h ω, replicateEstimate S L W (steinTerms G) ω)

omit [Fintype ι] [MeasurableSpace Ω] in
theorem replicateRow_comp {Ω'' : Type*} (S : Finset ℕ) (L : ℕ)
    (W : ℕ → Ω → EuclideanSpace ℝ ι × EuclideanSpace ℝ ι) (h : EuclideanSpace ℝ ι → ℝ)
    (G : EuclideanSpace ℝ ι → EuclideanSpace ℝ ι) (φ : Ω'' → Ω) :
    replicateRow S L (fun t ω => W t (φ ω)) h G = fun ω => replicateRow S L W h G (φ ω) := rfl

/-- **The row of one replicate.** Let the coupling `Q` move each chain by `P`, let the law of the
chain converge to the normalized density `f` in total variation, and let the lag be `L ≥ 1`. Let `h`
and the Stein terms have `p > 1` moments under the target, and `p`-norms under the law of the chain
that are at most a finite `M` at every time. Let the sum over `t` of `ℙ(τ > t) ^ (1 - 1 / p)` be
finite, where `τ` is the meeting time of the replicate. Let `f` be integrable and nonnegative almost
everywhere, and let `f G_j` be its weak derivative along every coordinate `j`. Then the row of the
replicate is integrable, `a_r` has the mean of `h` under the target, and `z_r` has the mean 0. The
start can be a point, and the two initial states may depend on each other. -/
theorem integrable_and_integral_replicateRow [DecidableEq ι]
    {P : Kernel (EuclideanSpace ℝ ι) (EuclideanSpace ℝ ι)} [IsMarkovKernel P]
    {Q : Kernel (EuclideanSpace ℝ ι × EuclideanSpace ℝ ι)
      (EuclideanSpace ℝ ι × EuclideanSpace ℝ ι)} [IsMarkovKernel Q] (hQ : IsCoupling P Q)
    {W : ℕ → Ω → EuclideanSpace ℝ ι × EuclideanSpace ℝ ι} (hW : IsReplicate P Q π₀ L μ W)
    (hlim : Tendsto (fun t => variation (chainLaw π₀ P t) (realDensity f)) atTop (𝓝 0))
    (hL : 1 ≤ L) {S : Finset ℕ} (hS : S.Nonempty) (hf : Integrable f) (hf0 : ∀ᵐ u, 0 ≤ f u)
    (hD : ∀ j, IsWeakDeriv f (fun u => f u * G u j) (EuclideanSpace.single j 1))
    {h : EuclideanSpace ℝ ι → ℝ} {p : ℝ≥0∞} (hp : 1 < p) (hh : MemLp h p (realDensity f))
    (hz : MemLp (steinTerms G) p (realDensity f)) {M : ℝ≥0∞} (hM : M ≠ ∞)
    (hhM : ∀ t, eLpNorm h p (chainLaw π₀ P t) ≤ M)
    (hzM : ∀ t, eLpNorm (steinTerms G) p (chainLaw π₀ P t) ≤ M)
    (htail : ∑' t : ℕ, μ {ω | (t : ℕ∞) < meetingTime L W ω} ^ (1 - 1 / p.toReal) ≠ ∞) :
    Integrable (replicateRow S L W h G) μ ∧
      ∫ ω, (replicateRow S L W h G ω).1 ∂μ = ∫ u, h u ∂realDensity f ∧
      ∫ ω, (replicateRow S L W h G ω).2 ∂μ = 0 := by
  have htail' : ∑' t : ℕ, μ {ω | (t : ℕ∞) < meetingTime L W ω} ^
      (1 / (1 : ℝ≥0∞).toReal - 1 / p.toReal) ≠ ∞ := by simpa using htail
  have ha := hW.memLp_and_integral_of_variation hQ hlim hL hS le_rfl hp hh hM hhM htail'
  have hz' := estimate_steinTerms hQ hW hlim hL hS hf hf0 hD le_rfl hp hz hM hzM htail'
  exact ⟨(memLp_one_iff_integrable.1 ha.1).prodMk (memLp_one_iff_integrable.1 hz'.1), ha.2, hz'.2⟩

/-- **The adjusted estimate is unbiased.** Let every replicate meet the conditions of
`integrable_and_integral_replicateRow`, and let the rows of the replicates be independent. Take any
partition into folds that is fixed before the run, and any rule for the weights of a fold that is a
measurable function of the rows of the other folds, with `|b_k| ≤ C ∑ s, |a_s|` over these rows.
Then the adjusted estimate is integrable and its mean is the mean of `h` under the target. The rule
of the code meets both conditions (`Rule.lean`). -/
theorem crossFitEstimate_unbiased [DecidableEq ι]
    {P : Kernel (EuclideanSpace ℝ ι) (EuclideanSpace ℝ ι)} [IsMarkovKernel P]
    {Q : Kernel (EuclideanSpace ℝ ι × EuclideanSpace ℝ ι)
      (EuclideanSpace ℝ ι × EuclideanSpace ℝ ι)} [IsMarkovKernel Q] (hQ : IsCoupling P Q)
    (hW : ∀ r, IsReplicate P Q π₀ L μ (W r))
    (hlim : Tendsto (fun t => variation (chainLaw π₀ P t) (realDensity f)) atTop (𝓝 0))
    (hL : 1 ≤ L) {S : Finset ℕ} (hS : S.Nonempty) (hf : Integrable f) (hf0 : ∀ᵐ u, 0 ≤ f u)
    (hD : ∀ j, IsWeakDeriv f (fun u => f u * G u j) (EuclideanSpace.single j 1))
    {h : EuclideanSpace ℝ ι → ℝ} {p : ℝ≥0∞} (hp : 1 < p) (hh : MemLp h p (realDensity f))
    (hz : MemLp (steinTerms G) p (realDensity f)) {M : ℝ≥0∞} (hM : M ≠ ∞)
    (hhM : ∀ t, eLpNorm h p (chainLaw π₀ P t) ≤ M)
    (hzM : ∀ t, eLpNorm (steinTerms G) p (chainLaw π₀ P t) ≤ M)
    (htail : ∀ r, ∑' t : ℕ, μ {ω | (t : ℕ∞) < meetingTime L (W r) ω} ^ (1 - 1 / p.toReal) ≠ ∞)
    (hrows : iIndepFun (fun r => replicateRow S L (W r) h G) μ) {fold : I → J}
    {b : (c : J) → ({s // fold s ≠ c} → ℝ × (ι ⊕ ι → ℝ)) → ι ⊕ ι → ℝ}
    (hb : ∀ c, Measurable (b c)) {C : ℝ} (hC : ∀ c x k, |b c x k| ≤ C * ∑ s, |(x s).1|) :
    Integrable (fun ω => crossFitEstimate fold b fun r => replicateRow S L (W r) h G ω) μ ∧
      ∫ ω, crossFitEstimate fold b (fun r => replicateRow S L (W r) h G ω) ∂μ =
        ∫ u, h u ∂realDensity f := by
  have hX := fun r => integrable_and_integral_replicateRow hQ (hW r) hlim hL hS hf hf0 hD hp hh hz
    hM hhM hzM (htail r)
  exact integral_crossFitEstimate hrows (fun r => (hX r).1) hb
    (integrable_weights (fun r => (hX r).1) hb hC) (fun r => (hX r).2.1) fun r => (hX r).2.2

/-- **The row of one replicate, with conditions on the target.** Let `P` leave the normalized
density `f` invariant and let `Q` couple it. Let the two chains start independently from `π₀`, which
satisfies the bound of Hölder's inequality with exponent `s ≥ 1` and a finite constant `B`
(`HolderBound`), with a lag `L ≥ 1`. At `s = 1` the start is at most `B` times the target. For `s >
1` it is enough that its density with respect to the target has a finite moment of order `s / (s -
1)`, as for a start that is somewhat wider than the target. Let `h` and the Stein terms have moments
of order `p s` under the target, with `p > 1`. Let the sum over `t` of `ℙ(τ' > t) ^ ((1 - 1 / p) /
s)` be finite, where `τ'` is the time at which two chains started independently from the target and
coupled without a lag meet. The conditions on `f` and `G` are those of
`integrable_and_integral_replicateRow`. Then the row of the replicate is integrable, `a_r` has the
mean of `h` under the target, and `z_r` has the mean 0. -/
theorem integrable_and_integral_replicateRow_of_start [DecidableEq ι]
    {P : Kernel (EuclideanSpace ℝ ι) (EuclideanSpace ℝ ι)} [IsMarkovKernel P]
    {Q : Kernel (EuclideanSpace ℝ ι × EuclideanSpace ℝ ι)
      (EuclideanSpace ℝ ι × EuclideanSpace ℝ ι)}
    (hP : P.Invariant (realDensity f)) (hQ : Couples P Q)
    {W : ℕ → Ω → EuclideanSpace ℝ ι × EuclideanSpace ℝ ι} (hW : IsReplicate P Q π₀ L μ W)
    (hind : μ.map (W 0) = π₀.prod π₀) (hW' : IsReplicate P Q (realDensity f) 0 μ' W')
    (hind' : μ'.map (W' 0) = (realDensity f).prod (realDensity f)) {s : ℝ} (hs : 1 ≤ s)
    {B : ℝ≥0∞} (hB : B ≠ ∞) (hstart : HolderBound s B π₀ (realDensity f)) (hL : 1 ≤ L)
    {S : Finset ℕ} (hS : S.Nonempty) (hf : Integrable f) (hf0 : ∀ᵐ u, 0 ≤ f u)
    (hD : ∀ j, IsWeakDeriv f (fun u => f u * G u j) (EuclideanSpace.single j 1))
    {h : EuclideanSpace ℝ ι → ℝ} {p : ℝ≥0∞} (hp : 1 < p)
    (hh : MemLp h (p * ENNReal.ofReal s) (realDensity f))
    (hz : MemLp (steinTerms G) (p * ENNReal.ofReal s) (realDensity f))
    (htail : ∑' t : ℕ, μ' {ω | (t : ℕ∞) < meetingTime 0 W' ω} ^ ((1 - 1 / p.toReal) / s) ≠ ∞) :
    Integrable (replicateRow S L W h G) μ ∧
      ∫ ω, (replicateRow S L W h G ω).1 ∂μ = ∫ u, h u ∂realDensity f ∧
      ∫ ω, (replicateRow S L W h G ω).2 ∂μ = 0 := by
  have := hQ.isMarkovKernel
  have hc : 0 < 1 - 1 / p.toReal := by simpa using exponent_pos le_rfl hp
  have hp0 : p ≠ 0 := (zero_lt_one.trans hp).ne'
  have hle : p ≤ p * ENNReal.ofReal s := le_mul_of_one_le_right' (by simpa using hs)
  have hbound := fun t => hstart.eLpNorm_chainLaw_le hs hP.def hp0 hh.aestronglyMeasurable t
  have hbound' := fun t => hstart.eLpNorm_chainLaw_le hs hP.def hp0 hz.aestronglyMeasurable t
  have hK := ENNReal.rpow_ne_top_of_nonneg (y := 1 / p.toReal) (by positivity) hB
  exact integrable_and_integral_replicateRow hQ.isCoupling hW
    (IsReplicate.tendsto_variation_of_start hQ.isCoupling hW' hind' hP.def hs hB hstart hc htail)
    hL hS hf hf0 hD hp (hh.mono_exponent hle) (hz.mono_exponent hle)
    (max_lt (ENNReal.mul_lt_top hK.lt_top hh.eLpNorm_lt_top)
      (ENNReal.mul_lt_top hK.lt_top hz.eLpNorm_lt_top)).ne
    (fun t => (hbound t).trans (le_max_left _ _)) (fun t => (hbound' t).trans (le_max_right _ _))
    (hW.tsum_ne_top_of_start hind hW' hind' hP.def hs hB hstart hc htail)

/-- **The adjusted estimate is unbiased, with conditions on the target.** Let every replicate meet
the conditions of `integrable_and_integral_replicateRow_of_start`, and let the rows of the
replicates be independent. The start can be wider than the target. Take folds that are fixed before
the run and a rule for the weights as in `crossFitEstimate_unbiased`: measurable in the rows of the
other folds, with `|b_k| ≤ C ∑ s, |a_s|`. Then the adjusted estimate is integrable and its mean is
the mean of `h` under the target. -/
theorem crossFitEstimate_unbiased_of_start [DecidableEq ι]
    {P : Kernel (EuclideanSpace ℝ ι) (EuclideanSpace ℝ ι)} [IsMarkovKernel P]
    {Q : Kernel (EuclideanSpace ℝ ι × EuclideanSpace ℝ ι)
      (EuclideanSpace ℝ ι × EuclideanSpace ℝ ι)}
    (hP : P.Invariant (realDensity f)) (hQ : Couples P Q)
    (hW : ∀ r, IsReplicate P Q π₀ L μ (W r)) (hind : ∀ r, μ.map (W r 0) = π₀.prod π₀)
    (hW' : IsReplicate P Q (realDensity f) 0 μ' W')
    (hind' : μ'.map (W' 0) = (realDensity f).prod (realDensity f)) {s : ℝ} (hs : 1 ≤ s)
    {B : ℝ≥0∞} (hB : B ≠ ∞) (hstart : HolderBound s B π₀ (realDensity f)) (hL : 1 ≤ L)
    {S : Finset ℕ} (hS : S.Nonempty) (hf : Integrable f) (hf0 : ∀ᵐ u, 0 ≤ f u)
    (hD : ∀ j, IsWeakDeriv f (fun u => f u * G u j) (EuclideanSpace.single j 1))
    {h : EuclideanSpace ℝ ι → ℝ} {p : ℝ≥0∞} (hp : 1 < p)
    (hh : MemLp h (p * ENNReal.ofReal s) (realDensity f))
    (hz : MemLp (steinTerms G) (p * ENNReal.ofReal s) (realDensity f))
    (htail : ∑' t : ℕ, μ' {ω | (t : ℕ∞) < meetingTime 0 W' ω} ^ ((1 - 1 / p.toReal) / s) ≠ ∞)
    (hrows : iIndepFun (fun r => replicateRow S L (W r) h G) μ) {fold : I → J}
    {b : (c : J) → ({s // fold s ≠ c} → ℝ × (ι ⊕ ι → ℝ)) → ι ⊕ ι → ℝ}
    (hb : ∀ c, Measurable (b c)) {C : ℝ} (hC : ∀ c x k, |b c x k| ≤ C * ∑ s, |(x s).1|) :
    Integrable (fun ω => crossFitEstimate fold b fun r => replicateRow S L (W r) h G ω) μ ∧
      ∫ ω, crossFitEstimate fold b (fun r => replicateRow S L (W r) h G ω) ∂μ =
        ∫ u, h u ∂realDensity f := by
  have hX := fun r => integrable_and_integral_replicateRow_of_start hP hQ (hW r) (hind r) hW' hind'
    hs hB hstart hL hS hf hf0 hD hp hh hz htail
  exact integral_crossFitEstimate hrows (fun r => (hX r).1) hb
    (integrable_weights (fun r => (hX r).1) hb hC) (fun r => (hX r).2.1) fun r => (hX r).2.2

end Telescopic
