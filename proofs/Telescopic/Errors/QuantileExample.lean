import Mathlib.Probability.Independence.InfinitePi
import Telescopic.Convergence.Example
import Telescopic.Errors.QuantileRun

/-!
# An example for the quantiles

The target has the density `1 / 2 + u` on `[0, 1]`, and its `(q + q²) / 2`-quantile is `q`. This
file constructs infinitely many independent replicates from a fixed start and applies
`ae_tendsto_runQuantile` to them. So the assumptions of that theorem hold together.
-/

namespace Telescopic.Example

open MeasureTheory ProbabilityTheory Filter Set
open scoped ENNReal Topology unitInterval

theorem cdf_tiltLaw {t : ℝ} (ht : t ∈ Icc (0 : ℝ) 1) :
    cdf (tiltLaw.map Subtype.val) t = (t + t ^ 2) / 2 := by
  have : IsProbabilityMeasure (tiltLaw.map (Subtype.val : I → ℝ)) :=
    (Measure.isProbabilityMeasure_map_iff (by fun_prop)).2 inferInstance
  have hint : IntegrableOn (fun x : ℝ => 1 / 2 + x) (Icc 0 t) :=
    (by fun_prop : Continuous fun x : ℝ => 1 / 2 + x).integrableOn_Icc
  have hset : Icc (0 : ℝ) 1 ∩ Iic t = Icc 0 t := by
    ext x; simp only [mem_inter_iff, mem_Icc, mem_Iic]
    exact ⟨fun h => ⟨h.1.1, h.2⟩, fun h => ⟨⟨h.1, h.2.trans ht.2⟩, h.2⟩⟩
  have hval : tiltLaw (Subtype.val ⁻¹' Iic t) = ∫⁻ x in Icc 0 t, ENNReal.ofReal (1 / 2 + x) := by
    rw [tiltLaw, withDensity_apply _ (measurable_subtypeVal measurableSet_Iic),
      ← lintegral_indicator (measurable_subtypeVal measurableSet_Iic)]
    refine (unitInterval.measurePreserving_subtypeVal.lintegral_comp_emb
      unitInterval.measurableEmbedding_subtypeVal
      ((Iic t).indicator fun x => ENNReal.ofReal (1 / 2 + x))).trans ?_
    rw [lintegral_indicator measurableSet_Iic, Measure.restrict_restrict measurableSet_Iic,
      inter_comm, hset]
  rw [cdf_eq_real, measureReal_def, Measure.map_apply (by fun_prop) measurableSet_Iic, hval,
    ← ofReal_integral_eq_lintegral_ofReal hint
      (ae_restrict_of_forall_mem measurableSet_Icc fun x hx => by
        have := hx.1; change (0 : ℝ) ≤ 1 / 2 + x; linarith),
    integral_Icc_eq_integral_Ioc, ← intervalIntegral.integral_of_le ht.1,
    intervalIntegral.integral_add (by simp) (by simp), integral_id,
    intervalIntegral.integral_const, smul_eq_mul,
    show (t - 0) * (1 / 2) + (t ^ 2 - 0 ^ 2) / 2 = (t + t ^ 2) / 2 by ring]
  exact ENNReal.toReal_ofReal (by have := ht.1; positivity)

/-- **The assumptions hold together.** The target has the density `1 / 2 + u` on `[0, 1]`, and the
kernel is the independence kernel with uniform proposals. Each pair starts with both chains at
`u₀`. For every lag `L ≥ 1` there is a law `ν` of a replicate for which independent draws
`ω 0, ω 1, ...` have this property: for every nonempty set `S` of averaged times and every `q` with
`0 < q < 1`, the reported `(q + q²) / 2`-quantile converges to `q` with probability 1. -/
theorem exists_quantile_from_point (u₀ : I) {L : ℕ} (hL : 1 ≤ L) :
    ∃ (ν : Measure (ℕ → I × I)) (_ : IsProbabilityMeasure ν),
      IsReplicate tiltStep tiltPair (Measure.dirac u₀) L ν (fun t p => p t) ∧
      ∀ S : Finset ℕ, S.Nonempty → ∀ q ∈ Ioo (0 : ℝ) 1,
        ∀ᵐ ω ∂Measure.infinitePi fun _ : ℕ => ν, Tendsto (fun R => runQuantile S L Subtype.val
          ((q + q ^ 2) / 2) (fun r t (ω : ℕ → ℕ → I × I) => ω r t) R ω) atTop (𝓝 q) := by
  obtain ⟨ν, hW, hrun, htail⟩ := exists_runConverges_tilt (Measure.dirac u₀) hL
  have hν := hW.isProbabilityMeasure
  refine ⟨ν, hν, hW, fun S hS q hq => ?_⟩
  refine ae_tendsto_runQuantile hS measurable_subtypeVal
    (fun i j hij => (iIndepFun_infinitePi (P := fun _ : ℕ => ν) (X := fun _ p => p)
      fun _ => measurable_id).indepFun hij)
    (fun r => measurePreserving_eval_infinitePi (fun _ : ℕ => ν) r) hrun
    (by simpa using htail 1 one_pos) (fun t ht => ?_) fun t ht => ?_
  · have hm : max t 0 ∈ Icc (0 : ℝ) 1 := ⟨le_max_right _ _, max_le (ht.trans hq.2).le zero_le_one⟩
    refine (monotone_cdf _ (le_max_left t 0)).trans_lt ?_
    rw [cdf_tiltLaw hm]
    have : max t 0 < q := max_lt ht hq.1
    nlinarith [hm.1]
  · have hm : min t 1 ∈ Icc (0 : ℝ) 1 := ⟨le_min (hq.1.trans ht).le zero_le_one, min_le_right _ _⟩
    refine lt_of_lt_of_le ?_ (monotone_cdf _ (min_le_left t 1))
    rw [cdf_tiltLaw hm]
    have : q < min t 1 := lt_min ht hq.2
    nlinarith [hq.1]

end Telescopic.Example
