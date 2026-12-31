import Telescopic.Convergence.Summary
import Telescopic.Estimator.Example
import Telescopic.Meeting.Example
import Telescopic.Convergence.Kept

/-!
# Leaving out the stopped pairs gives a wrong mean from the invariant law

A chain on two states starts from its invariant law, so its mean is right at every time and nothing
has to converge. The mean of the estimate over the pairs that met by the cap is still wrong, and the
mean of the estimate that keeps the stopped pairs is right. A second example has a chain that starts
from a point, for which the bias of the estimate that keeps the stopped pairs vanishes as the cap
grows.
-/

namespace Telescopic.Example

open MeasureTheory ProbabilityTheory Filter
open scoped ENNReal NNReal Topology unitInterval

/-- The law on two states that gives `true` the probability 1/5. -/
noncomputable def rareLaw : Measure Bool :=
  (4 / 5 : ℝ≥0) • Measure.dirac false + (1 / 5 : ℝ≥0) • Measure.dirac true

/-- From either state, stay with probability 3/4, and otherwise draw a new state from `rareLaw`. -/
noncomputable def lazyDraw : Kernel Bool Bool :=
  Kernel.ofFunOfCountable fun x => (3 / 4 : ℝ≥0) • Measure.dirac x + (1 / 4 : ℝ≥0) • rareLaw

instance : IsProbabilityMeasure rareLaw := ⟨by
  simp only [rareLaw, add_apply, smul_apply, measure_univ, ENNReal.smul_def, smul_eq_mul, mul_one]
  rw [← ENNReal.coe_add]
  norm_num⟩

theorem lazyDraw_apply (x : Bool) : lazyDraw x =
    (3 / 4 : ℝ≥0) • Measure.dirac x + (1 / 4 : ℝ≥0) • rareLaw := rfl

instance : IsMarkovKernel lazyDraw := ⟨fun x => ⟨by
  rw [lazyDraw_apply]
  simp only [add_apply, smul_apply, measure_univ, ENNReal.smul_def, smul_eq_mul, mul_one]
  rw [← ENNReal.coe_add]
  norm_num⟩⟩

theorem lintegral_rareLaw (f : Bool → ℝ≥0∞) :
    ∫⁻ x, f x ∂rareLaw = (4 / 5 : ℝ≥0) * f false + (1 / 5 : ℝ≥0) * f true := by
  simp [rareLaw, ENNReal.smul_def]

theorem lazyDraw_comp : lazyDraw ∘ₘ rareLaw = rareLaw := by
  ext s hs
  rw [Measure.bind_apply hs (Kernel.aemeasurable _)]
  simp only [lazyDraw_apply, add_apply, smul_apply, ENNReal.smul_def, smul_eq_mul,
    Measure.dirac_apply' _ hs]
  rw [lintegral_add_right _ measurable_const, lintegral_const_mul _ .of_discrete,
    lintegral_indicator_one hs, lintegral_const, measure_univ, mul_one, ← add_mul,
    ← ENNReal.coe_add]
  norm_num

theorem integral_isTrue_rareLaw : ∫ x, isTrue x ∂rareLaw = 1 / 5 := by
  rw [rareLaw, integral_add_measure .of_finite .of_finite, integral_smul_nnreal_measure,
    integral_smul_nnreal_measure, integral_dirac, integral_dirac]
  simp [isTrue, NNReal.smul_def]

theorem lazyDraw_singleton (x y : Bool) : lazyDraw x {y} =
    ((3 / 4 * (if x = y then 1 else 0) + 1 / 4 * (if y then 1 / 5 else 4 / 5) : ℝ≥0) : ℝ≥0∞) := by
  cases x <;> cases y <;> simp [lazyDraw_apply, rareLaw, ENNReal.smul_def]

theorem meetingTime_le_one_iff {W : ℕ → (ℕ → Bool × Bool) → Bool × Bool} (ω : ℕ → Bool × Bool) :
    meetingTime 1 W ω ≤ (1 : ℕ) ↔ (W 1 ω).1 = (W 1 ω).2 := by
  refine ⟨fun h => ?_, fun h => sInf_le ⟨1, ⟨le_rfl, h⟩, rfl⟩⟩
  obtain ⟨n, hn⟩ := ENat.ne_top_iff_exists.1 (ne_top_of_le_ne_top (ENat.natCast_ne_top 1) h)
  obtain ⟨h1, h2⟩ := eq_of_meetingTime_eq hn.symm
  rw [← hn, Nat.cast_le] at h
  obtain rfl : n = 1 := le_antisymm h h1
  exact h2

-- The probability that the first chain starts in `t` and the pair meets at time 1.
theorem measure_start_meet {Q : Kernel (Bool × Bool) (Bool × Bool)} {μ : Measure (ℕ → Bool × Bool)}
    {W : ℕ → (ℕ → Bool × Bool) → Bool × Bool} (hW : IsReplicate lazyDraw Q rareLaw 1 μ W)
    (hind : μ.map (W 0) = rareLaw.prod rareLaw) (t : Set Bool) :
    μ {ω | (W 0 ω).1 ∈ t ∧ (W 1 ω).1 = (W 1 ω).2} =
      ∫⁻ x, ∫⁻ y, t.indicator 1 x * lazyDraw x {y} ∂rareLaw ∂rareLaw := by
  have hs : MeasurableSet {p : (Bool × Bool) × (Bool × Bool) | p.1.1 ∈ t ∧ p.2.1 = p.2.2} :=
    .of_discrete
  have h := congrArg (· {p : (Bool × Bool) × (Bool × Bool) | p.1.1 ∈ t ∧ p.2.1 = p.2.2}) (hW.step 0)
  simp only [Measure.map_apply ((hW.measurable 0).prodMk (hW.measurable (0 + 1))) hs] at h
  refine h.trans ?_
  rw [hind, laneStep, ite_eq_left zero_lt_one, Measure.compProd_apply hs,
    lintegral_prod _ (Measurable.of_discrete.aemeasurable)]
  refine lintegral_congr fun x => lintegral_congr fun y => ?_
  rw [Kernel.parallelComp_apply, Kernel.id_apply, Measure.prod_apply_symm .of_discrete,
    lintegral_dirac]
  by_cases hx : x ∈ t
  · simp only [Set.preimage_ofPred_eq, hx, true_and, Set.indicator_of_mem, Pi.one_apply, one_mul]
    rfl
  · simp [hx]

/-- **Leaving out the stopped pairs gives a wrong mean, and keeping them gives the right one.** The
chain `lazyDraw` starts from its invariant law `rareLaw`, under which `true` has the probability
1/5. The lag is 1, the only averaged time is 0, and the cap is 1. For every coupled step `Q` that
moves each chain by `lazyDraw`, such as the independent one, there is a replicate whose pair meets
by the cap with probability 17/25. The mean of the estimate of the probability of `true` is 8/85
over the pairs that met by the cap. It is 1/5 when the stopped pairs are kept. -/
theorem exists_dropped_wrong_kept_right {Q : Kernel (Bool × Bool) (Bool × Bool)} [IsMarkovKernel Q]
    (hQ : IsCoupling lazyDraw Q) :
    lazyDraw ∘ₘ rareLaw = rareLaw ∧ ∫ x, isTrue x ∂rareLaw = 1 / 5 ∧
    ∃ (μ : Measure (ℕ → Bool × Bool)) (W : ℕ → (ℕ → Bool × Bool) → Bool × Bool),
      IsReplicate lazyDraw Q rareLaw 1 μ W ∧
      μ.real {ω | meetingTime 1 W ω ≤ (1 : ℕ)} = 17 / 25 ∧
      ∫ ω, replicateEstimate {0} 1 W isTrue ω ∂μ[|{ω | meetingTime 1 W ω ≤ (1 : ℕ)}] = 8 / 85 ∧
      ∫ ω, cappedEstimate {0} 1 1 W isTrue ω ∂μ = 1 / 5 := by
  refine ⟨lazyDraw_comp, integral_isTrue_rareLaw, ?_⟩
  obtain ⟨μ, hW, hind, -⟩ := exists_isReplicate lazyDraw Q rareLaw 1
  have hA : {ω | meetingTime 1 (fun t (ω : ℕ → Bool × Bool) => ω t) ω ≤ (1 : ℕ)} =
      {ω | (ω 1).1 = (ω 1).2} := Set.ext fun ω => meetingTime_le_one_iff ω
  have hAm : MeasurableSet {ω : ℕ → Bool × Bool | (ω 1).1 = (ω 1).2} :=
    measurableSet_eq_fun (by fun_prop) (by fun_prop)
  have hmet : μ.real {ω | (ω 1).1 = (ω 1).2} = 17 / 25 := by
    have h := measure_start_meet hW hind Set.univ
    simp only [Set.mem_univ, true_and, lintegral_rareLaw, lazyDraw_singleton] at h
    rw [show (17 / 25 : ℝ) = ((17 / 25 : ℝ≥0) : ℝ≥0∞).toReal by simp, Measure.real, h]
    congr 1
    simp only [Set.indicator_univ, Pi.one_apply, one_mul]
    norm_cast
    norm_num
  have hstart : μ.real {ω | (ω 0).1 ∈ ({true} : Set Bool) ∧ (ω 1).1 = (ω 1).2} = 8 / 125 := by
    have h := measure_start_meet hW hind {true}
    simp only [lintegral_rareLaw, lazyDraw_singleton] at h
    rw [show (8 / 125 : ℝ) = ((8 / 125 : ℝ≥0) : ℝ≥0∞).toReal by simp, Measure.real, h]
    congr 1
    simp only [Set.indicator_apply, Set.mem_singleton_iff, reduceCtorEq, ite_true, ite_false,
      Pi.one_apply, one_mul, zero_mul, mul_zero, add_zero, zero_add]
    norm_cast
    norm_num
  refine ⟨μ, _, hW, hA ▸ hmet, ?_, ?_⟩
  · have hH : ∀ ω ∈ {ω : ℕ → Bool × Bool | (ω 1).1 = (ω 1).2},
        replicateEstimate {0} 1 (fun t (ω : ℕ → Bool × Bool) => ω t) isTrue ω =
          {ω : ℕ → Bool × Bool | (ω 0).1 ∈ ({true} : Set Bool)}.indicator 1 ω := fun ω hω => by
      have hτ : meetingTime 1 (fun t (ω : ℕ → Bool × Bool) => ω t) ω = (1 : ℕ) :=
        le_antisymm ((meetingTime_le_one_iff ω).2 hω) (le_sInf (by
          rintro _ ⟨n, ⟨hn, -⟩, rfl⟩; exact Nat.cast_le.2 hn))
      rw [replicateEstimate, hτ]
      cases h : (ω 0).1 <;> simp [estimate, pathX, isTrue, h]
    have hm : MeasurableSet {ω : ℕ → Bool × Bool | (ω 0).1 ∈ ({true} : Set Bool)} :=
      (by fun_prop : Measurable fun ω : ℕ → Bool × Bool => (ω 0).1) .of_discrete
    rw [hA, integral_cond, setIntegral_congr_fun hAm hH, integral_indicator_one hm,
      measureReal_restrict_apply hm, hmet, ← Set.ofPred_and, hstart]
    norm_num
  · rw [hW.integral_cappedEstimate_of_invariant hQ lazyDraw_comp le_rfl (by simp) (by simp)
      .of_finite, integral_isTrue_rareLaw]

/-- **The bias vanishes from a point.** The chain is the one of `exists_bounded_weights`, whose
target has the density `1 / 2 + u` on `[0, 1]`, and both chains of a pair start at the point `u₀`.
For every lag `L ≥ 1` and every nonempty set `S` of averaged times there is a replicate for which
the mean of the estimate of the mean of `u` that keeps the stopped pairs has two properties. For
every cap `c` that is at least each averaged time, its bias is at most twice the largest total
variation distance between the target and the law of the chain at a time `t` with `t ≤ c` and
`c < t + L`. As `c` grows, it converges to the mean of `u` under the target. -/
theorem exists_kept_from_point (u₀ : I) {L : ℕ} (hL : 1 ≤ L) {S : Finset ℕ} (hS : S.Nonempty) :
    ∃ (μ : Measure (ℕ → I × I)) (W : ℕ → (ℕ → I × I) → I × I),
      IsReplicate tiltStep tiltPair (Measure.dirac u₀) L μ W ∧
      (∀ c, (∀ l ∈ S, l ≤ c) →
        edist (∫ ω, cappedEstimate S L c W (fun u => (u : ℝ)) ω ∂μ) (∫ u, (u : ℝ) ∂tiltLaw) ≤
          2 * ⨆ t ∈ {t : ℕ | t ≤ c ∧ c < t + L},
            variation (chainLaw (Measure.dirac u₀) tiltStep t) tiltLaw) ∧
      Tendsto (fun c => ∫ ω, cappedEstimate S L c W (fun u => (u : ℝ)) ω ∂μ) atTop
        (𝓝 (∫ u, (u : ℝ) ∂tiltLaw)) := by
  obtain ⟨μ, hW, -⟩ := exists_isReplicate tiltStep tiltPair (Measure.dirac u₀) L
  have hrun := runConverges_independence measurable_tilt (by simp [lintegral_tilt])
    (by simp [lintegral_tilt]) (ae_of_all _ fun _ => ENNReal.ofReal_ne_top) hW hL
  rw [normalized_eq lintegral_tilt] at hrun
  have hm : StronglyMeasurable fun u : I => (u : ℝ) := by fun_prop
  have hbound : ∀ u : I, ‖(u : ℝ)‖ ≤ 1 := fun u => by
    rw [Real.norm_of_nonneg (unitInterval.nonneg u)]; exact unitInterval.le_one u
  refine ⟨μ, fun t ω => ω t, hW, fun c hc => ?_, ?_⟩
  · simpa using hW.edist_integral_cappedEstimate_le_variation (π := tiltLaw) isCoupling_tilt hL hS
      hc hm hbound
  · exact hW.tendsto_integral_cappedEstimate_of_variation isCoupling_tilt hL hS
      hrun.tendsto_variation ENNReal.one_lt_top
      (.of_bound hm.aestronglyMeasurable 1 (ae_of_all _ hbound)) ENNReal.one_ne_top fun t =>
        (eLpNorm_le_of_ae_bound hm.aestronglyMeasurable (ae_of_all _ hbound)).trans (by simp)

end Telescopic.Example
