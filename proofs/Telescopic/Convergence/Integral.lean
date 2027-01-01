import Telescopic.Convergence.Meeting
import Telescopic.Kernels.Rejection

/-!
# Convergence of means, and what is left to assume

Two laws have a maximal coupling, under which the two draws differ with a probability that is the
total variation distance. So when the law of the chain converges in total variation and a function
has a bounded moment of some order above 1 along the chain, its mean converges as well. The result
on the estimator then needs no assumption on convergence. For a bounded function only the tail of
the meeting time is left.

Code: `src/telescopic/engine.py`; `docs/theory.md` (Guarantees).
-/

namespace Telescopic

open MeasureTheory ProbabilityTheory Filter Set
open scoped ENNReal NNReal Topology

section Coupling

variable {B : Type*} [MeasurableSpace B] [MeasurableEq B]

/-- **A maximal coupling of any two laws exists.** For two probability measures `P` and `Q` there is
a joint law of two draws, the first with the law `P` and the second with the law `Q`, under which
the draws differ with probability equal to the total variation distance between `P` and `Q`. -/
theorem exists_maximal_coupling (P Q : Measure B) [IsProbabilityMeasure P]
    [IsProbabilityMeasure Q] : ∃ γ : Measure (B × B), IsProbabilityMeasure γ ∧
      γ.map Prod.fst = P ∧ γ.map Prod.snd = Q ∧ γ {z | z.1 ≠ z.2} = variation P Q := by
  set m := P + Q
  have key : ∀ R : Measure B, IsProbabilityMeasure R → R ≪ m →
      m.withDensity (fun x => ((R.rnDeriv m x).toNNReal : ℝ≥0∞)) = R := fun R _ hR =>
    (withDensity_congr_ae ((R.rnDeriv_ne_top m).mono fun x hx => ENNReal.coe_toNNReal hx)).trans
      (Measure.withDensity_rnDeriv_eq _ _ hR)
  have hP := key P inferInstance (Measure.AbsolutelyContinuous.rfl.add_right Q)
  have hQ := key Q inferInstance
    ((Measure.AbsolutelyContinuous.rfl.add_right P).trans (by rw [add_comm]))
  set p : B → ℝ≥0 := fun x => (P.rnDeriv m x).toNNReal
  set q : B → ℝ≥0 := fun x => (Q.rnDeriv m x).toNNReal
  have hp : Measurable p := (Measure.measurable_rnDeriv _ _).ennreal_toNNReal
  have hq : Measurable q := (Measure.measurable_rnDeriv _ _).ennreal_toNNReal
  have h1 : IsProbabilityMeasure (m.withDensity fun x => (p x : ℝ≥0∞)) := hP ▸ inferInstance
  have h2 : IsProbabilityMeasure (m.withDensity fun x => (q x : ℝ≥0∞)) := hQ ▸ inferInstance
  have hfst := (rejectionCoupling_map_fst (m := m) (η := 1) hp hq).trans hP
  have hsnd := (rejectionCoupling_map_snd (m := m) hp hq le_rfl).trans hQ
  have hγ : IsProbabilityMeasure (rejectionCoupling m 1 p q) := by
    have : IsProbabilityMeasure ((rejectionCoupling m 1 p q).map Prod.fst) := hfst ▸ inferInstance
    exact Measure.isProbabilityMeasure_of_map measurable_fst.aemeasurable
  refine ⟨_, hγ, hfst, hsnd, ?_⟩
  have hmax := isMaximal_rejectionCoupling (m := m) hp hq
  rw [IsMaximal, hfst, hsnd] at hmax
  rw [← one_sub_overlap, ← hmax]
  exact prob_compl_eq_one_sub measurableSet_diagonal

variable {F : Type*} [NormedAddCommGroup F] [NormedSpace ℝ F]

/-- **Close laws give close means.** If `h` has `p > 1` moments under the probability measures `ρ`
and `σ`, then its two means differ by at most the sum of its two `p`-norms times the total variation
distance between `ρ` and `σ` to the power `1 - 1 / p`. -/
theorem enorm_integral_sub_le_variation {ρ σ : Measure B} [IsProbabilityMeasure ρ]
    [IsProbabilityMeasure σ] {h : B → F} {p : ℝ≥0∞} (hp : 1 < p) (hρ : MemLp h p ρ)
    (hσ : MemLp h p σ) : ‖∫ x, h x ∂ρ - ∫ x, h x ∂σ‖ₑ ≤
      (eLpNorm h p ρ + eLpNorm h p σ) * variation ρ σ ^ (1 - 1 / p.toReal) := by
  obtain ⟨γ, hγ, h1, h2, hne⟩ := exists_maximal_coupling ρ σ
  have hfst : MeasurePreserving Prod.fst γ ρ := ⟨measurable_fst, h1⟩
  have hsnd : MeasurePreserving Prod.snd γ σ := ⟨measurable_snd, h2⟩
  have hX : MemLp (fun z : B × B => h z.1) p γ := hρ.comp_measurePreserving hfst
  have hY : MemLp (fun z : B × B => h z.2) p γ := hσ.comp_measurePreserving hsnd
  set D : B × B → F := fun z => h z.1 - h z.2 with hD
  have hDm : AEStronglyMeasurable D γ := (hX.sub hY).aestronglyMeasurable
  have hA : MeasurableSet {z : B × B | z.1 ≠ z.2} := measurableSet_unmet
  have hind : {z : B × B | z.1 ≠ z.2}.indicator D = D := by
    refine indicator_eq_self.2 fun z hz hc => ?_
    exact hz (by simp only [hD, show z.1 = z.2 from hc, sub_self])
  rw [← integral_comp_measurePreserving hfst hρ.aestronglyMeasurable,
    ← integral_comp_measurePreserving hsnd hσ.aestronglyMeasurable,
    ← integral_sub (hX.integrable hp.le) (hY.integrable hp.le), ← hne]
  calc ‖∫ z, h z.1 - h z.2 ∂γ‖ₑ ≤ ∫⁻ z, ‖D z‖ₑ ∂γ := eNorm_integral_le_lintegral_eNorm _
    _ = eLpNorm D 1 γ := (eLpNorm_one_eq_lintegral_eNorm hDm).symm
    _ = eLpNorm D 1 (γ.restrict {z | z.1 ≠ z.2}) := by
        conv_lhs => rw [← hind]
        exact eLpNorm_indicator_eq_eLpNorm_restrict hA.nullMeasurableSet
    _ ≤ eLpNorm D p (γ.restrict {z | z.1 ≠ z.2}) *
          (γ.restrict {z | z.1 ≠ z.2}) univ ^ (1 / (1 : ℝ≥0∞).toReal - 1 / p.toReal) :=
        eLpNorm_le_eLpNorm_mul_rpow_measure_univ hp.le hDm.restrict
    _ ≤ _ := by
        rw [Measure.restrict_apply_univ, ENNReal.toReal_one, div_one]
        gcongr
        calc eLpNorm D p (γ.restrict {z | z.1 ≠ z.2}) ≤ eLpNorm D p γ :=
              eLpNorm_mono_measure _ Measure.restrict_le_self
          _ ≤ eLpNorm (h ∘ Prod.fst) p γ + eLpNorm (h ∘ Prod.snd) p γ := eLpNorm_sub_le hp.le
          _ = _ := by
              rw [eLpNorm_comp_measurePreserving hρ.aestronglyMeasurable hfst,
                eLpNorm_comp_measurePreserving hσ.aestronglyMeasurable hsnd]

/-- **The mean converges when the law does.** If the laws `ρ t` converge to `π` in total variation,
and `h` has `p > 1` moments under `π` and `p`-norms under `ρ t` that are bounded in `t`, then the
mean of `h` under `ρ t` converges to its mean under `π`. -/
theorem tendsto_integral_of_variation {ρ : ℕ → Measure B} {π : Measure B}
    [∀ t, IsProbabilityMeasure (ρ t)] [IsProbabilityMeasure π]
    (hlim : Tendsto (fun t => variation (ρ t) π) atTop (𝓝 0)) {h : B → F} {p : ℝ≥0∞} (hp : 1 < p)
    (hh : MemLp h p π) {M : ℝ≥0∞} (hM : M ≠ ∞) (hmom : ∀ t, eLpNorm h p (ρ t) ≤ M) :
    Tendsto (fun t => ∫ x, h x ∂ρ t) atTop (𝓝 (∫ x, h x ∂π)) := by
  have hmem : ∀ t, MemLp h p (ρ t) := fun t =>
    (memLp_iff_eLpNorm_of_ne_zero (zero_lt_one.trans hp).ne').2 ((hmom t).trans_lt hM.lt_top)
  have hr : 0 < 1 - 1 / p.toReal := by simpa using exponent_pos le_rfl hp
  have hpow := hlim.ennrpow_const (1 - 1 / p.toReal)
  rw [ENNReal.zero_rpow_of_pos hr] at hpow
  have hzero := ENNReal.Tendsto.const_mul (a := M + eLpNorm h p π) hpow
    (Or.inr (ENNReal.add_ne_top.2 ⟨hM, hh.eLpNorm_ne_top⟩))
  rw [mul_zero] at hzero
  rw [tendsto_iff_eNorm_sub_tendsto_zero]
  exact tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds hzero (fun _ => zero_le)
    fun t => (enorm_integral_sub_le_variation hp (hmem t) hh).trans (by gcongr; exact hmom t)

end Coupling

section Estimate

variable {E Ω F : Type*} [MeasurableSpace E] [MeasurableEq E] [MeasurableSpace Ω]
  [NormedAddCommGroup F] [NormedSpace ℝ F] {P : Kernel E E} {Q : Kernel (E × E) (E × E)}
  {π₀ π : Measure E} {L : ℕ} {μ : Measure Ω} {W : ℕ → Ω → E × E} [IsMarkovKernel P]
  [IsMarkovKernel Q] [IsProbabilityMeasure π₀] [IsProbabilityMeasure π]

namespace IsReplicate

/-- **Unbiased, with the convergence of the law.** Suppose that the coupling moves each chain by
`P`, that the law of the chain converges to `π` in total variation, that `h` has `p > q ≥ 1` moments
under `π` and `p`-norms along the chain that are bounded in time, and that the sum over `t` of
`ℙ(τ > t) ^ (1 / q - 1 / p)` is finite. Then the estimate has a finite `q`-th moment and its mean is
the expectation of `h` under `π`, for every lag `L ≥ 1` and every nonempty averaging set. -/
theorem memLp_and_integral_of_variation (hQ : IsCoupling P Q) (hW : IsReplicate P Q π₀ L μ W)
    (hlim : Tendsto (fun t => variation (chainLaw π₀ P t) π) atTop (𝓝 0)) (hL : 1 ≤ L)
    {S : Finset ℕ} (hS : S.Nonempty) {h : E → F} {p q : ℝ≥0∞} (hq : 1 ≤ q) (hqp : q < p)
    (hh : MemLp h p π) {M : ℝ≥0∞} (hM : M ≠ ∞) (hmom : ∀ t, eLpNorm h p (chainLaw π₀ P t) ≤ M)
    (htail : ∑' t : ℕ, μ {ω | (t : ℕ∞) < meetingTime L W ω} ^ (1 / q.toReal - 1 / p.toReal) ≠ ∞) :
    MemLp (replicateEstimate S L W h) q μ ∧ ∫ ω, replicateEstimate S L W h ω ∂μ = ∫ x, h x ∂π :=
  hW.memLp_and_integral hQ hL hS hq hqp hM hmom htail
    (tendsto_integral_of_variation hlim (hq.trans_lt hqp) hh hM hmom)

/-- **Unbiased for a bounded function.** Suppose that the coupling moves each chain by `P` and that
the law of the chain converges to `π` in total variation. Let `h` be measurable and bounded, let
`1 ≤ q < ∞`, and suppose that the sum over `t` of `ℙ(τ > t) ^ (1 / q)` is finite. Then the estimate
has a finite `q`-th moment and its mean is the expectation of `h` under `π`. At `q = 1` the sum is
the mean of the meeting time, and `q = 2` gives a finite variance. -/
theorem memLp_and_integral_of_bounded (hQ : IsCoupling P Q) (hW : IsReplicate P Q π₀ L μ W)
    (hlim : Tendsto (fun t => variation (chainLaw π₀ P t) π) atTop (𝓝 0)) (hL : 1 ≤ L)
    {S : Finset ℕ} (hS : S.Nonempty) {h : E → F} (hh : StronglyMeasurable h) {C : ℝ}
    (hC : ∀ x, ‖h x‖ ≤ C) {q : ℝ≥0∞} (hq : 1 ≤ q) (hq' : q ≠ ∞)
    (htail : ∑' t : ℕ, μ {ω | (t : ℕ∞) < meetingTime L W ω} ^ (1 / q.toReal) ≠ ∞) :
    MemLp (replicateEstimate S L W h) q μ ∧ ∫ ω, replicateEstimate S L W h ω ∂μ = ∫ x, h x ∂π :=
  hW.memLp_and_integral_of_variation hQ hlim hL hS hq (p := ∞) hq'.lt_top
    (.of_bound hh.aestronglyMeasurable C (ae_of_all _ hC)) (M := ENNReal.ofReal C)
    ENNReal.ofReal_ne_top (fun t => by
      simpa using eLpNorm_le_of_ae_bound (p := ∞) (μ := chainLaw π₀ P t) hh.aestronglyMeasurable
        (ae_of_all _ hC)) (by simpa using htail)

end IsReplicate

end Estimate

end Telescopic
