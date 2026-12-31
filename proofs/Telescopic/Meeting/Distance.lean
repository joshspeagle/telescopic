import Telescopic.Estimator.Stationary
import Telescopic.Kernels.Overlap
import Mathlib.MeasureTheory.Measure.TotalVariation.Basic

/-!
# Bounds on the distance to the target from the meeting times

Let `π_t` be the law of the chain at time `t`. In a pair with lag `L`, the first chain at time `t +
L` has the law `π_(t + L)`, the second has the law `π_t`, and the two states differ only if the pair
has not met. So the distance between the two laws is at most the probability of not having met by
time `t + L`. Adding this over the times `t`, `t + L`, `t + 2 L`, ... bounds the distance from `π_t`
to the limit of the laws. This file proves the bound for the total variation distance and for the
mean of a 1-Lipschitz function, which gives the Wasserstein bound. It also shows that both sums are
means over pairs, which the package estimates by averages over replicates. Every bound by a sum over
`j` assumes a lag `L ≥ 1` (Biswas, Jacob and Vanetti 2019, Theorem 2.5).

It leaves out the Monte Carlo error of the average over replicates, and the duality by which the
Wasserstein distance is the largest difference in the mean of a 1-Lipschitz function.

Code: `tv_bound` and `w1_bound` in `src/telescopic/diagnostics.py`.
-/

namespace Telescopic

open MeasureTheory ProbabilityTheory Filter Finset
open scoped ENNReal Topology

section Variation

variable {B Ω : Type*} [MeasurableSpace B] [MeasurableSpace Ω]

/-- Mathlib's total variation distance `etvDist` is twice `variation`. -/
theorem etvDist_eq_two_mul_variation (P Q : Measure B) [IsProbabilityMeasure P]
    [IsProbabilityMeasure Q] : etvDist P Q = 2 * variation P Q := by
  obtain ⟨s, hs⟩ := exists_isHahnDecomposition P Q
  have hsm := hs.measurableSet
  have hle : variation P Q = P sᶜ - Q sᶜ := by
    refine le_antisymm (iSup₂_le fun t ht => ?_) (sub_le_variation hsm.compl)
    calc P t - Q t = P.restrict s t + P.restrict sᶜ t - (Q.restrict s t + Q.restrict sᶜ t) := by
          simp_rw [← add_apply, Measure.restrict_add_restrict_compl hsm]
      _ ≤ P.restrict s t - Q.restrict s t + (P.restrict sᶜ t - Q.restrict sᶜ t) :=
          add_tsub_add_le_tsub_add_tsub
      _ = (P.restrict sᶜ - Q.restrict sᶜ) t := by
          rw [tsub_eq_zero_of_le (hs.le_on t), zero_add, Measure.sub_apply ht hs.ge_on_compl]
      _ ≤ (P.restrict sᶜ - Q.restrict sᶜ) Set.univ := measure_mono (Set.subset_univ t)
      _ = P sᶜ - Q sᶜ := by simp [Measure.sub_apply .univ hs.ge_on_compl]
  rw [hs.etvDist_eq, hle, two_mul, prob_compl_eq_one_sub hsm, prob_compl_eq_one_sub hsm,
    ENNReal.sub_sub_sub_cancel_left ENNReal.one_ne_top prob_le_one]

/-- The distance from `P` to `R` is at most the distance from `P` to `Q` plus that from `Q` to `R`.
-/
theorem variation_triangle (P Q R : Measure B) :
    variation P R ≤ variation P Q + variation Q R :=
  iSup₂_le fun _ ht => (tsub_le_tsub_add_tsub).trans
    (add_le_add (sub_le_variation ht) (sub_le_variation ht))

/-- The coupling inequality for the distance: if `f` and `g` are defined on one probability space,
the distance between their laws is at most the probability that they differ. -/
theorem variation_map_le {μ : Measure Ω} {f g : Ω → B} (hf : Measurable f) (hg : Measurable g) :
    variation (μ.map f) (μ.map g) ≤ μ {ω | f ω ≠ g ω} := by
  refine iSup₂_le fun t ht => ?_
  rw [Measure.map_apply hf ht, Measure.map_apply hg ht]
  exact le_measure_sdiff.trans (measure_mono fun ω hω (h : f ω = g ω) =>
    hω.2 (show g ω ∈ t from h ▸ hω.1))

end Variation

/-- The number of steps of length `L` that the package counts for the meeting time `τ` at time `t`,
`max(0, ⌈(τ - L - t) / L⌉)`. Subtraction of natural numbers stops at 0. -/
def lagSteps (L t τ : ℕ) : ℕ := (τ - L - t) ⌈/⌉ L

theorem lt_lagSteps_iff {L : ℕ} (hL : 1 ≤ L) (t τ j : ℕ) :
    j < lagSteps L t τ ↔ t + (j + 1) * L < τ := by
  rw [← not_le, lagSteps, ceilDiv_le_iff_le_mul (show 0 < L from hL), add_mul, mul_comm L j]
  omega

/-- A smaller meeting time gives a count that is no larger. So a pair stopped at a cap `c` before it
met, and counted as meeting at `c + 1`, makes the estimated bounds no larger than those without a
cap. -/
theorem lagSteps_mono {L : ℕ} (hL : 1 ≤ L) (t : ℕ) : Monotone (lagSteps L t) := fun a b hab => by
  refine le_of_forall_lt fun j hj => ?_
  rw [lt_lagSteps_iff hL] at hj ⊢
  omega

theorem tsum_ite_lt_meetingTime {E Ω : Type*} {L : ℕ} {W : ℕ → Ω → E × E} (hL : 1 ≤ L) {ω : Ω}
    (hτ : meetingTime L W ω ≠ ⊤) (t : ℕ) (f : ℕ → ℝ≥0∞) :
    ∑' j, (if ((t + (j + 1) * L : ℕ) : ℕ∞) < meetingTime L W ω then f j else 0) =
      ∑ j ∈ range (lagSteps L t (meetingTime L W ω).toNat), f j := by
  rw [sum_eq_tsum_indicator, ← ENat.natCast_toNat hτ]
  simp_rw [Nat.cast_lt, ENat.toNat_natCast]
  simp [Set.indicator_apply, lt_lagSteps_iff hL]

variable {E Ω Ω' F : Type*} [MeasurableSpace E] [MeasurableEq E] [MeasurableSpace Ω]
  [MeasurableSpace Ω'] [NormedAddCommGroup F] {P : Kernel E E} {Q : Kernel (E × E) (E × E)}
  {π₀ π : Measure E} {L : ℕ} {μ : Measure Ω} {W : ℕ → Ω → E × E} {μ' : Measure Ω'}
  {W' : ℕ → Ω' → E × E} [IsMarkovKernel P] [IsMarkovKernel Q] [IsProbabilityMeasure π₀]

namespace IsReplicate

/-- **One lag.** The distance between the laws of the chain at times `t` and `t + L` is at most the
probability that the pair has not met by time `t + L`. So no coupling makes the pairs meet faster
than these laws approach each other. -/
theorem variation_lag_le (hQ : IsCoupling P Q) (hW : IsReplicate P Q π₀ L μ W) (t : ℕ) :
    variation (chainLaw π₀ P t) (chainLaw π₀ P (t + L)) ≤
      μ {ω | ((t + L : ℕ) : ℕ∞) < meetingTime L W ω} := by
  rw [hW.measure_lt_meetingTime (Nat.le_add_left L t), ← hW.map_snd hQ, ← hW.map_fst hQ]
  simpa only [ne_comm] using
    variation_map_le (hW.measurable (t + L)).snd (hW.measurable (t + L)).fst

theorem variation_lags_le (hQ : IsCoupling P Q) (hW : IsReplicate P Q π₀ L μ W) (t n : ℕ) :
    variation (chainLaw π₀ P t) (chainLaw π₀ P (t + n * L)) ≤
      ∑ j ∈ range n, μ {ω | ((t + (j + 1) * L : ℕ) : ℕ∞) < meetingTime L W ω} := by
  induction n with
  | zero => simp [variation]
  | succ n ih =>
    rw [sum_range_succ, show t + (n + 1) * L = t + n * L + L by ring]
    exact (variation_triangle _ _ _).trans (add_le_add ih (hW.variation_lag_le hQ _))

/-- **The total variation bound.** If the law of the chain converges to `π` on every measurable set,
its distance from `π` at time `t` is at most the sum over `j ≥ 1` of `ℙ(τ > t + j L)`. -/
theorem variation_le (hQ : IsCoupling P Q) (hW : IsReplicate P Q π₀ L μ W) (hL : 1 ≤ L)
    (hlim : ∀ s, MeasurableSet s → Tendsto (fun t => chainLaw π₀ P t s) atTop (𝓝 (π s))) (t : ℕ) :
    variation (chainLaw π₀ P t) π ≤
      ∑' j : ℕ, μ {ω | ((t + (j + 1) * L : ℕ) : ℕ∞) < meetingTime L W ω} := by
  refine iSup₂_le fun s hs => ?_
  refine le_of_tendsto' (ENNReal.Tendsto.sub (tendsto_const_nhds (x := chainLaw π₀ P t s))
    ((hlim s hs).comp (tendsto_add_mul hL t)) (Or.inl (measure_ne_top _ _))) fun n => ?_
  exact ((sub_le_variation hs).trans (hW.variation_lags_le hQ t n)).trans (_root_.sum_le_tsum _)

omit [IsMarkovKernel P] [IsMarkovKernel Q] [IsProbabilityMeasure π₀] in
/-- **The bound is the mean that the package estimates.** For pairs that meet with probability 1,
the sum over `j ≥ 1` of `ℙ(τ > t + j L)` is the mean of `max(0, ⌈(τ - L - t) / L⌉)`. The package
reports 1 where its estimate of this mean is larger. -/
theorem tsum_measure_eq_lintegral (hW : IsReplicate P Q π₀ L μ W) (hL : 1 ≤ L)
    (hmeet : ∀ᵐ ω ∂μ, meetingTime L W ω ≠ ⊤) (t : ℕ) :
    ∑' j : ℕ, μ {ω | ((t + (j + 1) * L : ℕ) : ℕ∞) < meetingTime L W ω} =
      ∫⁻ ω, lagSteps L t (meetingTime L W ω).toNat ∂μ := by
  have hm : ∀ j : ℕ, MeasurableSet {ω | ((t + (j + 1) * L : ℕ) : ℕ∞) < meetingTime L W ω} :=
    fun j => hW.measurable_meetingTime (.of_discrete (s := Set.Ioi _))
  simp_rw [← fun j => lintegral_indicator_one (μ := μ) (hm j)]
  rw [← lintegral_tsum fun j => (measurable_one.indicator (hm j)).aemeasurable]
  refine lintegral_congr_ae (hmeet.mono fun ω hω => ?_)
  simpa [Set.indicator_apply] using tsum_ite_lt_meetingTime hL hω t fun _ => 1

omit [IsProbabilityMeasure π₀] in
/-- **The law of the chain converges on every measurable set.** Suppose that `P` leaves `π`
invariant, that the initial distribution is at most `B` times `π` for a finite `B`, and that two
chains started independently from `π` and coupled without a lag meet with probability 1. Then the
probability of every measurable set at time `t` converges to that under `π`. -/
theorem tendsto_chainLaw [IsProbabilityMeasure π₀] [IsProbabilityMeasure π] (hQ : IsCoupling P Q)
    (hW' : IsReplicate P Q π 0 μ' W') (hind' : μ'.map (W' 0) = π.prod π) (hπ : P ∘ₘ π = π)
    {B : ℝ≥0∞} (hBtop : B ≠ ∞) (hB : π₀ ≤ B • π)
    (hmeet : Tendsto (fun t : ℕ => μ' {ω | (t : ℕ∞) < meetingTime 0 W' ω}) atTop (𝓝 0))
    {s : Set E} (hs : MeasurableSet s) :
    Tendsto (fun t => chainLaw π₀ P t s) atTop (𝓝 (π s)) := by
  have h := tendsto_integral_chainLaw hQ hW' hind' hπ hBtop hB (h := s.indicator (1 : E → ℝ))
    (p := ∞) (by simp) ((memLp_const 1).indicator hs.nullMeasurableSet) hmeet
  simp_rw [integral_indicator_one hs, Measure.real] at h
  simpa using (ENNReal.tendsto_toReal_iff (fun _ => measure_ne_top _ _) (measure_ne_top _ _)).1 h

/-- **The total variation bound, with conditions on the target.** Under the conditions of
`tendsto_chainLaw`, the total variation bound holds at every `t`. -/
theorem variation_le_of_invariant [IsProbabilityMeasure π] (hQ : IsCoupling P Q)
    (hW : IsReplicate P Q π₀ L μ W) (hL : 1 ≤ L) (hW' : IsReplicate P Q π 0 μ' W')
    (hind' : μ'.map (W' 0) = π.prod π) (hπ : P ∘ₘ π = π) {B : ℝ≥0∞} (hBtop : B ≠ ∞)
    (hB : π₀ ≤ B • π)
    (hmeet : Tendsto (fun t : ℕ => μ' {ω | (t : ℕ∞) < meetingTime 0 W' ω}) atTop (𝓝 0)) (t : ℕ) :
    variation (chainLaw π₀ P t) π ≤
      ∑' j : ℕ, μ {ω | ((t + (j + 1) * L : ℕ) : ℕ∞) < meetingTime L W ω} :=
  hW.variation_le hQ hL (fun _ hs => tendsto_chainLaw hQ hW' hind' hπ hBtop hB hmeet hs) t

section Means

variable [NormedSpace ℝ F] {h : E → F} {m : F}

/-- **The bound for one function.** If the mean of `h` under the law of the chain is finite at every
time and converges to `m`, it differs from `m` at time `t` by at most the sum over `j ≥ 1` of the
mean distance between `h (X (t + j L))` and `h (Y (t + (j - 1) L))`. -/
theorem edist_integral_le (hQ : IsCoupling P Q) (hW : IsReplicate P Q π₀ L μ W) (hL : 1 ≤ L)
    (hint : ∀ s, Integrable h (chainLaw π₀ P s))
    (hlim : Tendsto (fun s => ∫ x, h x ∂chainLaw π₀ P s) atTop (𝓝 m)) (t : ℕ) :
    edist (∫ x, h x ∂chainLaw π₀ P t) m ≤
      ∑' j : ℕ, ∫⁻ ω, edist (h (W (t + (j + 1) * L) ω).1) (h (W (t + (j + 1) * L) ω).2) ∂μ := by
  have hlag : ∀ s, edist (∫ x, h x ∂chainLaw π₀ P s) (∫ x, h x ∂chainLaw π₀ P (s + L)) ≤
      ∫⁻ ω, edist (h (W (s + L) ω).1) (h (W (s + L) ω).2) ∂μ := fun s => by
    rw [edist_comm, ← hW.integral_snd hQ (hint s).aestronglyMeasurable,
      ← hW.integral_fst hQ (hint (s + L)).aestronglyMeasurable]
    exact edist_integral_le_lintegral_edist
      ((hW.measurePreserving_fst hQ _).integrable_comp_of_integrable (hint _))
      ((hW.measurePreserving_snd hQ _).integrable_comp_of_integrable (hint _))
  have hsum := edist_le_tsum_of_edist_le_of_tendsto₀
    (f := fun n => ∫ x, h x ∂chainLaw π₀ P (t + n * L)) _
    (fun n => by simpa only [Nat.succ_mul, add_assoc] using hlag (t + n * L))
    (hlim.comp (tendsto_add_mul hL t))
  simpa only [Nat.succ_mul, add_assoc, zero_mul, add_zero] using hsum

/-- **The bound for a bounded function.** If moreover `‖h‖ ≤ C`, the mean at time `t` differs from
`m` by at most `2 C` times the sum over `j ≥ 1` of `ℙ(τ > t + j L)`. -/
theorem edist_integral_le_of_bounded (hQ : IsCoupling P Q) (hW : IsReplicate P Q π₀ L μ W)
    (hL : 1 ≤ L) (hint : ∀ s, Integrable h (chainLaw π₀ P s))
    (hlim : Tendsto (fun s => ∫ x, h x ∂chainLaw π₀ P s) atTop (𝓝 m))
    {C : ℝ≥0∞} (hC : ∀ x, ‖h x‖ₑ ≤ C) (t : ℕ) :
    edist (∫ x, h x ∂chainLaw π₀ P t) m ≤
      2 * C * ∑' j : ℕ, μ {ω | ((t + (j + 1) * L : ℕ) : ℕ∞) < meetingTime L W ω} := by
  rw [← ENNReal.tsum_mul_left]
  refine (hW.edist_integral_le hQ hL hint hlim t).trans (_root_.tsum_le_tsum fun j => ?_)
  have hD : MeasurableSet {ω | (W (t + (j + 1) * L) ω).1 ≠ (W (t + (j + 1) * L) ω).2} :=
    (measurableSet_eq_fun (hW.measurable _).fst (hW.measurable _).snd).compl
  rw [hW.measure_lt_meetingTime ((Nat.le_mul_of_pos_left L j.succ_pos).trans (Nat.le_add_left _ t)),
    ← lintegral_indicator_const hD]
  refine lintegral_mono fun ω => ?_
  by_cases hω : (W (t + (j + 1) * L) ω).1 = (W (t + (j + 1) * L) ω).2
  · simp [hω]
  · rw [Set.indicator_of_mem (by exact hω), eDist_eq_eNorm_sub, two_mul]
    exact eNorm_sub_le.trans (add_le_add (hC _) (hC _))

variable [PseudoEMetricSpace E]

/-- **The Wasserstein bound.** If `h` is 1-Lipschitz and its mean under the law of the chain is
finite at every time and converges to `m`, it differs from `m` at time `t` by at most the sum over
`j ≥ 1` of the mean distance between `X (t + j L)` and `Y (t + (j - 1) L)`. This sum does not depend
on `h`. -/
theorem edist_integral_le_of_lipschitz (hQ : IsCoupling P Q) (hW : IsReplicate P Q π₀ L μ W)
    (hL : 1 ≤ L) (hint : ∀ s, Integrable h (chainLaw π₀ P s))
    (hlim : Tendsto (fun s => ∫ x, h x ∂chainLaw π₀ P s) atTop (𝓝 m))
    (hh : LipschitzWith 1 h) (t : ℕ) :
    edist (∫ x, h x ∂chainLaw π₀ P t) m ≤
      ∑' j : ℕ, ∫⁻ ω, edist (W (t + (j + 1) * L) ω).1 (W (t + (j + 1) * L) ω).2 ∂μ :=
  (hW.edist_integral_le hQ hL hint hlim t).trans
    (_root_.tsum_le_tsum fun _ => lintegral_mono fun ω => by simpa using hh (W _ ω).1 (W _ ω).2)

omit [IsMarkovKernel P] [IsMarkovKernel Q] in
/-- **The Wasserstein bound is the mean that the package estimates.** For pairs that meet with
probability 1, the sum over `j ≥ 1` of the mean distances at the times `t + j L` is the mean of the
sum of the distances over the first `max(0, ⌈(τ - L - t) / L⌉)` of these times, all of which come
before the meeting. -/
theorem tsum_edist_eq_lintegral [OpensMeasurableSpace E] [SecondCountableTopology E]
    (hW : IsReplicate P Q π₀ L μ W) (hL : 1 ≤ L) (hmeet : ∀ᵐ ω ∂μ, meetingTime L W ω ≠ ⊤) (t : ℕ) :
    ∑' j : ℕ, ∫⁻ ω, edist (W (t + (j + 1) * L) ω).1 (W (t + (j + 1) * L) ω).2 ∂μ =
      ∫⁻ ω, ∑ j ∈ range (lagSteps L t (meetingTime L W ω).toNat),
        edist (W (t + (j + 1) * L) ω).1 (W (t + (j + 1) * L) ω).2 ∂μ := by
  rw [← lintegral_tsum fun j => ((hW.measurable _).fst.edist (hW.measurable _).snd).aemeasurable]
  refine lintegral_congr_ae ?_
  filter_upwards [hmeet, hW.ae_faithful] with ω hω hf
  rw [← tsum_ite_lt_meetingTime hL hω]
  refine tsum_congr fun j => ?_
  split_ifs with hj
  · rfl
  · rw [eq_of_meetingTime_le hf (not_lt.1 hj), edist_self]

end Means

end IsReplicate

end Telescopic
