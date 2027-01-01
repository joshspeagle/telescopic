import Telescopic.Convergence.Integral
import Telescopic.Meeting.Dropped

/-!
# The bias of an estimate that keeps the stopped pairs

A pair that is stopped at the cap `c` has recorded the terms of its estimate up to the cap. The
estimate that keeps them is `cappedEstimate`. By `IsReplicate.cappedEstimate_memLp_and_integral` it
has the moments that `h` has along the chain, and its mean is an average of the means of `h` under
the chain at times `t` with `c - L < t ≤ c`. This file draws the conclusions for its bias. The bias
is 0 when the chain has the right mean at these times, as it has when it starts from its invariant
law. In general it is at most the largest error of the chain at these times. It vanishes as the cap
grows when the law of the chain converges. None of the results asks anything of the meeting time.

`KeptExample.lean` has a chain that starts from its invariant law and for which leaving the stopped
pairs out gives a wrong mean.

Code: `finish` in `src/telescopic/engine.py`; `Result` in `src/telescopic/results.py`.
-/

namespace Telescopic

open MeasureTheory ProbabilityTheory Filter Finset
open scoped ENNReal Topology

variable {E Ω F : Type*} [NormedAddCommGroup F] [NormedSpace ℝ F] {L : ℕ} {W : ℕ → Ω → E × E}
  [MeasurableSpace E] [MeasurableEq E] [MeasurableSpace Ω] {P : Kernel E E}
  {Q : Kernel (E × E) (E × E)} {π₀ π : Measure E} {μ : Measure Ω} [IsMarkovKernel P]
  [IsMarkovKernel Q] {S : Finset ℕ} {h : E → F} {m : F}

namespace IsReplicate

/-- **The bias when the stopped pairs are kept.** Let the lag `L` be at least 1, and let `c` be at
least every time in the nonempty set `S` of averaged times. Let `h` have a finite mean under the
law of the chain at every time. The mean of the estimate with the cap `c` differs from any `m` by at
most the largest distance between `m` and the mean of `h` under the chain at a time `t` with `t ≤ c`
and `c < t + L`. Nothing is asked of the meeting time. -/
theorem edist_integral_cappedEstimate_le_window [IsProbabilityMeasure π₀] (hQ : IsCoupling P Q)
    (hW : IsReplicate P Q π₀ L μ W) (hL : 1 ≤ L) (hS : S.Nonempty) {c : ℕ} (hc : ∀ l ∈ S, l ≤ c)
    (hh : ∀ t, Integrable h (chainLaw π₀ P t)) (m : F) :
    edist (∫ ω, cappedEstimate S L c W h ω ∂μ) m ≤
      ⨆ t ∈ {t : ℕ | t ≤ c ∧ c < t + L}, edist (∫ x, h x ∂chainLaw π₀ P t) m := by
  set r := ⨆ t ∈ {t : ℕ | t ≤ c ∧ c < t + L}, edist (∫ x, h x ∂chainLaw π₀ P t) m
  rw [(hW.cappedEstimate_memLp_and_integral hQ hL hc le_rfl fun t =>
    memLp_one_iff_integrable.2 (hh t)).2, smul_sum]
  exact (convex_closedEBall m r).sum_mem (fun _ _ => by positivity) (by simp [hS.ne_empty])
    fun l hl => le_iSup₂ (f := fun t (_ : t ∈ {t : ℕ | t ≤ c ∧ c < t + L}) =>
      edist (∫ x, h x ∂chainLaw π₀ P t) m) (lastTime L c l) (lastTime_le_and_lt hL (hc l hl))

/-- **Keeping the stopped pairs gives the right mean near the target.** Let the lag `L` be at least
1, let `c` be at least every time in the nonempty set `S` of averaged times, and let `h` have a
finite mean under the law of the chain at every time. If this mean equals `m` at every time `t` with
`t ≤ c` and `c < t + L`, then the estimate with the cap `c` has the mean `m`. Nothing is asked of
the meeting time. -/
theorem integral_cappedEstimate_eq [IsProbabilityMeasure π₀] (hQ : IsCoupling P Q)
    (hW : IsReplicate P Q π₀ L μ W) (hL : 1 ≤ L) (hS : S.Nonempty) {c : ℕ} (hc : ∀ l ∈ S, l ≤ c)
    (hh : ∀ t, Integrable h (chainLaw π₀ P t))
    (hm : ∀ t, t ≤ c → c < t + L → ∫ x, h x ∂chainLaw π₀ P t = m) :
    ∫ ω, cappedEstimate S L c W h ω ∂μ = m := by
  refine edist_le_zero.1 ((hW.edist_integral_cappedEstimate_le_window hQ hL hS hc hh m).trans ?_)
  exact iSup₂_le fun t ht => (edist_eq_zero.2 (hm t ht.1 ht.2)).le

/-- **No bias from the invariant law.** Let `P` leave the probability `π` invariant, let the chain
start from `π`, and let `h` have a finite mean under `π`. For every lag `L ≥ 1`, every nonempty set
`S` of averaged times and every cap `c` that is at least each of them, the estimate that keeps the
stopped pairs has the mean of `h` under `π`. Nothing is asked of the meeting time. -/
theorem integral_cappedEstimate_of_invariant [IsProbabilityMeasure π] (hQ : IsCoupling P Q)
    (hW : IsReplicate P Q π L μ W) (hπ : P ∘ₘ π = π) (hL : 1 ≤ L) (hS : S.Nonempty) {c : ℕ}
    (hc : ∀ l ∈ S, l ≤ c) (hh : Integrable h π) :
    ∫ ω, cappedEstimate S L c W h ω ∂μ = ∫ x, h x ∂π :=
  hW.integral_cappedEstimate_eq hQ hL hS hc (fun t => by rwa [chainLaw_of_invariant hπ])
    fun t _ _ => by rw [chainLaw_of_invariant hπ]

/-- **The bias for a bounded function.** Let the lag `L` be at least 1, let `c` be at least every
time in the nonempty set `S` of averaged times, let `π` be a probability, and let `h` be strongly
measurable with `‖h‖ ≤ C`. The mean of the estimate with the cap `c` differs from the mean of `h`
under `π` by at most `2 C` times the largest total variation distance between `π` and the law of the
chain at a time `t` with `t ≤ c` and `c < t + L`. Nothing is asked of the meeting time. -/
theorem edist_integral_cappedEstimate_le_variation [IsProbabilityMeasure π₀]
    [IsProbabilityMeasure π] (hQ : IsCoupling P Q) (hW : IsReplicate P Q π₀ L μ W) (hL : 1 ≤ L)
    (hS : S.Nonempty) {c : ℕ} (hc : ∀ l ∈ S, l ≤ c) (hh : StronglyMeasurable h) {C : ℝ}
    (hC : ∀ x, ‖h x‖ ≤ C) :
    edist (∫ ω, cappedEstimate S L c W h ω ∂μ) (∫ x, h x ∂π) ≤
      2 * ENNReal.ofReal C *
        ⨆ t ∈ {t : ℕ | t ≤ c ∧ c < t + L}, variation (chainLaw π₀ P t) π := by
  have hmem : ∀ (ρ : Measure E) [IsProbabilityMeasure ρ],
      MemLp h ∞ ρ ∧ eLpNorm h ∞ ρ ≤ ENNReal.ofReal C := fun ρ _ =>
    ⟨.of_bound hh.aestronglyMeasurable C (ae_of_all _ hC),
      (eLpNorm_le_of_ae_bound hh.aestronglyMeasurable (ae_of_all _ hC)).trans (by simp)⟩
  refine (hW.edist_integral_cappedEstimate_le_window hQ hL hS hc
    (fun t => (hmem _).1.integrable le_top) _).trans (iSup₂_le fun t ht => ?_)
  have hle := enorm_integral_sub_le_variation ENNReal.one_lt_top (hmem (chainLaw π₀ P t)).1
    (hmem π).1
  rw [eDist_eq_eNorm_sub]
  refine hle.trans ?_
  simp only [ENNReal.toReal_top, div_zero, sub_zero, ENNReal.rpow_one, two_mul]
  gcongr
  · exact (hmem _).2
  · exact (hmem _).2
  · exact le_iSup₂ (f := fun t (_ : t ∈ {t : ℕ | t ≤ c ∧ c < t + L}) =>
      variation (chainLaw π₀ P t) π) t ht

/-- **The bias vanishes as the cap grows.** Let the lag `L` be at least 1 and `S` nonempty. If the
mean of `h` under the law of the chain is finite at every time and converges to `m`, then the mean
of the estimate with the cap `c` converges to `m` as `c` grows. Nothing is asked of the meeting
time. -/
theorem tendsto_integral_cappedEstimate [IsProbabilityMeasure π₀] (hQ : IsCoupling P Q)
    (hW : IsReplicate P Q π₀ L μ W) (hL : 1 ≤ L) (hS : S.Nonempty)
    (hh : ∀ t, Integrable h (chainLaw π₀ P t))
    (hlim : Tendsto (fun t => ∫ x, h x ∂chainLaw π₀ P t) atTop (𝓝 m)) :
    Tendsto (fun c => ∫ ω, cappedEstimate S L c W h ω ∂μ) atTop (𝓝 m) := by
  refine EMetric.tendsto_atTop.2 fun ε hε => ?_
  obtain ⟨r, hr, hrε⟩ := exists_between hε
  obtain ⟨N, hN⟩ := EMetric.tendsto_atTop.1 hlim r hr
  refine ⟨N + L + S.sup id, fun c hc => ?_⟩
  refine (hW.edist_integral_cappedEstimate_le_window hQ hL hS (fun l hl => ?_) hh m).trans_lt
    (lt_of_le_of_lt (iSup₂_le fun t ht => (hN t ?_).le) hrε)
  · have := le_sup (f := id) hl
    simp only [id] at this
    omega
  · have := ht.2
    omega

/-- **The same from the convergence of the law.** Let the lag `L` be at least 1 and `S` nonempty.
Suppose that the law of the chain converges to the probability `π` in total variation, and that `h`
has `p > 1` moments under `π` and `p`-norms under the chain that are bounded in time. A bounded
strongly measurable `h` is the case `p = ∞`. Then the mean of the estimate with the cap `c`
converges to the mean of `h` under `π` as `c` grows. Nothing is asked of the meeting time. -/
theorem tendsto_integral_cappedEstimate_of_variation [IsProbabilityMeasure π₀]
    [IsProbabilityMeasure π] (hQ : IsCoupling P Q) (hW : IsReplicate P Q π₀ L μ W) (hL : 1 ≤ L)
    (hS : S.Nonempty) (hlim : Tendsto (fun t => variation (chainLaw π₀ P t) π) atTop (𝓝 0))
    {p : ℝ≥0∞} (hp : 1 < p) (hh : MemLp h p π) {M : ℝ≥0∞} (hM : M ≠ ∞)
    (hmom : ∀ t, eLpNorm h p (chainLaw π₀ P t) ≤ M) :
    Tendsto (fun c => ∫ ω, cappedEstimate S L c W h ω ∂μ) atTop (𝓝 (∫ x, h x ∂π)) :=
  hW.tendsto_integral_cappedEstimate hQ hL hS (fun t =>
    ((memLp_iff_eLpNorm_of_ne_zero (zero_lt_one.trans hp).ne').2
      ((hmom t).trans_lt hM.lt_top)).integrable hp.le)
    (tendsto_integral_of_variation hlim hp hh hM hmom)

end IsReplicate

end Telescopic
