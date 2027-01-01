import Mathlib.Probability.CDF

/-!
# The quantile of a law on the real line

The interval of the code multiplies the standard error by a quantile. This file defines the quantile
of a law on the real line, and proves that a law without atoms has the probability `ℓ` up to its
`ℓ`-quantile and that quantiles converge when the distribution functions do. It does not treat the
quantiles that the package estimates from a run.

Code: `stats.t.ppf` in `_estimate`, `src/telescopic/results.py`.
-/

namespace Telescopic

open MeasureTheory ProbabilityTheory Filter Set
open scoped Topology

/-- The `ℓ`-quantile of a law on the real line: the infimum of the numbers `c` at which the
probability of `(-∞, c]` is at least `ℓ`. -/
noncomputable def lawQuantile (ν : Measure ℝ) (ℓ : ℝ) : ℝ := sInf {c | ℓ ≤ ν.real (Iic c)}

variable {ν : Measure ℝ} [IsProbabilityMeasure ν] {ℓ : ℝ}

theorem bddBelow_lawQuantile (h0 : 0 < ℓ) : BddBelow {c | ℓ ≤ ν.real (Iic c)} := by
  obtain ⟨b, hb⟩ := eventually_atBot.1 ((tendsto_cdf_atBot ν).eventually_lt_const h0)
  refine ⟨b, fun c hc => le_of_not_ge fun hcb => ?_⟩
  have := hb c hcb
  rw [cdf_eq_real] at this
  exact this.not_ge hc

theorem lawQuantile_le (h0 : 0 < ℓ) {c : ℝ} (hc : ℓ ≤ ν.real (Iic c)) : lawQuantile ν ℓ ≤ c :=
  csInf_le (bddBelow_lawQuantile h0) hc

theorem le_lawQuantile (h1 : ℓ < 1) {c : ℝ} (hc : ν.real (Iic c) < ℓ) : c ≤ lawQuantile ν ℓ := by
  obtain ⟨b, hb⟩ := ((tendsto_cdf_atTop ν).eventually_const_lt h1).exists
  refine le_csInf ⟨b, by rw [cdf_eq_real] at hb; exact hb.le⟩ fun d hd => le_of_not_ge fun hdc => ?_
  exact (hd.trans (measureReal_mono (Iic_subset_Iic.2 hdc))).not_gt hc

theorem real_Iio_lawQuantile_le (h0 : 0 < ℓ) : ν.real (Iio (lawQuantile ν ℓ)) ≤ ℓ := by
  have h := (cdf ν).measure_Iio (tendsto_cdf_atBot ν) (lawQuantile ν ℓ)
  rw [measure_cdf, sub_zero] at h
  rw [measureReal_def, h]
  refine ENNReal.toReal_le_of_le_ofReal h0.le (ENNReal.ofReal_le_ofReal ?_)
  refine le_of_tendsto ((monotone_cdf ν).tendsto_leftLim _) ?_
  filter_upwards [self_mem_nhdsWithin] with c hc
  rw [cdf_eq_real]
  exact le_of_not_gt fun h => (lawQuantile_le h0 h.le).not_gt hc

theorem le_real_Iic_lawQuantile (h1 : ℓ < 1) : ℓ ≤ ν.real (Iic (lawQuantile ν ℓ)) := by
  rw [← cdf_eq_real]
  refine ge_of_tendsto (((cdf ν).right_continuous _).mono_left
    (nhdsWithin_mono _ Ioi_subset_Ici_self)) ?_
  filter_upwards [self_mem_nhdsWithin] with c hc
  rw [cdf_eq_real]
  exact le_of_not_gt fun h => (le_lawQuantile h1 h).not_gt hc

/-- For a law without atoms and `0 < ℓ < 1`, the probability up to the `ℓ`-quantile is `ℓ`. -/
theorem real_Iic_lawQuantile [NullSingletonClass ν] (h0 : 0 < ℓ) (h1 : ℓ < 1) :
    ν.real (Iic (lawQuantile ν ℓ)) = ℓ :=
  le_antisymm ((measureReal_congr Iio_ae_eq_Iic).symm.trans_le (real_Iio_lawQuantile_le h0))
    (le_real_Iic_lawQuantile h1)

/-- **Convergence of quantiles.** Let the distribution functions of the laws `ν i` converge to that
of `ν` at every point. If the distribution function of `ν` exceeds `ℓ` at every point above its
`ℓ`-quantile, where `0 < ℓ < 1`, then the `ℓ`-quantiles of the `ν i` converge to that of `ν`. -/
theorem tendsto_lawQuantile {ι : Type*} {l : Filter ι} {νs : ι → Measure ℝ}
    (hνs : ∀ᶠ i in l, IsProbabilityMeasure (νs i))
    (h : ∀ c, Tendsto (fun i => (νs i).real (Iic c)) l (𝓝 (ν.real (Iic c)))) (h0 : 0 < ℓ)
    (h1 : ℓ < 1) (hν : ∀ c, lawQuantile ν ℓ < c → ℓ < ν.real (Iic c)) :
    Tendsto (fun i => lawQuantile (νs i) ℓ) l (𝓝 (lawQuantile ν ℓ)) := by
  refine tendsto_order.2 ⟨fun c hc => ?_, fun c hc => ?_⟩
  · obtain ⟨d, hcd, hd⟩ := exists_between hc
    have hd' : ν.real (Iic d) < ℓ := lt_of_not_ge fun h => (lawQuantile_le h0 h).not_gt hd
    filter_upwards [hνs, (h d).eventually_lt_const hd'] with i _ hi
    exact hcd.trans_le (le_lawQuantile h1 hi)
  · obtain ⟨d, hd, hdc⟩ := exists_between hc
    filter_upwards [hνs, (h d).eventually_const_lt (hν d hd)] with i _ hi
    exact (lawQuantile_le h0 hi.le).trans_lt hdc

end Telescopic
