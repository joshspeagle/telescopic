import Telescopic.Estimator.Tails
import Telescopic.Meeting.Distance
import Mathlib.Probability.Moments.Variance

/-!
# Pairs that have not met at the cap

With `max_iter = c`, the engine stops a pair that has not met by time `c`. The package leaves such
pairs out, so its average estimates the mean of the estimate given that the pair met in time. This
file gives the bias that this causes, and a bound on it by the standard deviation of the estimate
and the probability of being stopped. For a general random variable in place of the estimate, no
smaller bound holds.

A stopped pair has recorded the terms of its bias correction up to the cap. Kept with these terms,
it gives an estimate with a different bias, the average of those of the chain at times within one
lag of the cap. This estimate has the moments that `h` has, whatever the tail of the meeting time.

Code: `finish` in `src/telescopic/engine.py`; `Result` in `src/telescopic/results.py`.
-/

namespace Telescopic

open MeasureTheory ProbabilityTheory Filter Finset
open scoped ENNReal Topology

section Conditional

variable {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ] {H : Ω → ℝ}
  {A : Set Ω}

omit [IsProbabilityMeasure μ] in
theorem integral_cond (A : Set Ω) (H : Ω → ℝ) :
    ∫ ω, H ω ∂μ[|A] = (∫ ω in A, H ω ∂μ) / μ.real A := by
  rw [ProbabilityTheory.cond, integral_smul_measure, ENNReal.toReal_inv, smul_eq_mul,
    div_eq_inv_mul]
  rfl

/-- **The bias from dropping replicates.** Let `H` have a finite mean and keep only the replicates
in the event `A`, which has a positive probability. The mean of `H` over those kept differs from the
mean of `H` by the odds of being dropped, `ℙ(Aᶜ) / ℙ(A)`, times the difference between the mean of
`H` and its mean over those dropped. -/
theorem integral_cond_sub (hA : MeasurableSet A) (hH : Integrable H μ) (hpos : μ A ≠ 0) :
    ∫ ω, H ω ∂μ[|A] - ∫ ω, H ω ∂μ =
      μ.real Aᶜ / μ.real A * (∫ ω, H ω ∂μ - ∫ ω, H ω ∂μ[|Aᶜ]) := by
  have hp : μ.real A ≠ 0 := (measureReal_ne_zero_iff).2 hpos
  have hq := probReal_compl_eq_one_sub (μ := μ) hA
  rw [integral_cond, integral_cond, ← integral_add_compl hA hH]
  rcases eq_or_ne (μ.real Aᶜ) 0 with h0 | h0
  · have h1 : ∫ ω in Aᶜ, H ω ∂μ = 0 := setIntegral_measure_zero _
      ((measureReal_eq_zero_iff).1 h0)
    rw [h1, h0, show μ.real A = 1 by linarith]; simp
  · field_simp
    rw [hq]; ring

/-- The square of the covariance of two variables with finite variances is at most the product of
the variances. -/
theorem covariance_sq_le {X Y : Ω → ℝ} (hX : MemLp X 2 μ) (hY : MemLp Y 2 μ) :
    cov[X, Y; μ] ^ 2 ≤ Var[X; μ] * Var[Y; μ] := by
  have h := discrim_le_zero (a := Var[Y; μ]) (b := -2 * cov[X, Y; μ]) (c := Var[X; μ]) fun t => by
    have := variance_nonneg (X - t • Y) μ
    rw [variance_sub hX (hY.const_smul t), covariance_smul_right, variance_smul] at this
    linarith
  rw [discrim] at h
  linarith

theorem memLp_indicator_one (hA : MeasurableSet A) : MemLp (A.indicator (1 : Ω → ℝ)) 2 μ :=
  (memLp_const 1).indicator hA.nullMeasurableSet

theorem variance_indicator (hA : MeasurableSet A) :
    Var[A.indicator (1 : Ω → ℝ); μ] = μ.real A * μ.real Aᶜ := by
  have hsq : A.indicator (1 : Ω → ℝ) ^ 2 = A.indicator 1 := by
    ext ω; by_cases h : ω ∈ A <;> simp [h]
  rw [variance_eq_sub (memLp_indicator_one hA), hsq, integral_indicator_one hA,
    probReal_compl_eq_one_sub hA]
  ring

/-- **A bound on the bias from dropping replicates.** Let `H` have a finite variance and keep only
the replicates in the event `A`, which has a positive probability. The mean of those kept differs
from the mean of `H` by at most the standard deviation of `H` times the square root of the odds of
being dropped, `ℙ(Aᶜ) / ℙ(A)`. -/
theorem abs_integral_cond_sub_le (hA : MeasurableSet A) (hH : MemLp H 2 μ) (hpos : μ A ≠ 0) :
    |∫ ω, H ω ∂μ[|A] - ∫ ω, H ω ∂μ| ≤ √Var[H; μ] * √(μ.real Aᶜ / μ.real A) := by
  have hp : 0 < μ.real A := measureReal_nonneg.lt_of_ne' ((measureReal_ne_zero_iff).2 hpos)
  have hI := memLp_indicator_one (μ := μ) hA
  have hcov : cov[H, A.indicator 1; μ] =
      μ.real A * (∫ ω, H ω ∂μ[|A] - ∫ ω, H ω ∂μ) := by
    have hmul : H * A.indicator 1 = A.indicator H := by
      ext ω; by_cases h : ω ∈ A <;> simp [h]
    rw [covariance_eq_sub hH hI, hmul, integral_indicator hA, integral_indicator_one hA,
      integral_cond]
    field_simp
  rw [← Real.sqrt_mul (variance_nonneg _ _)]
  refine Real.abs_le_sqrt ?_
  have h := covariance_sq_le hH hI
  rw [hcov, variance_indicator hA] at h
  rw [← mul_div_assoc, le_div_iff₀ hp]
  nlinarith

/-- **The bound is attained** by the indicator of the replicates that are dropped, so no smaller
bound holds for every `H`. -/
theorem abs_integral_cond_sub_eq (hA : MeasurableSet A) (hpos : μ A ≠ 0) :
    |∫ ω, Aᶜ.indicator (1 : Ω → ℝ) ω ∂μ[|A] - ∫ ω, Aᶜ.indicator (1 : Ω → ℝ) ω ∂μ| =
      √Var[Aᶜ.indicator (1 : Ω → ℝ); μ] * √(μ.real Aᶜ / μ.real A) := by
  have hp : 0 < μ.real A := measureReal_nonneg.lt_of_ne' ((measureReal_ne_zero_iff).2 hpos)
  have h0 : ∫ ω, Aᶜ.indicator (1 : Ω → ℝ) ω ∂μ[|A] = 0 := by
    rw [integral_cond, setIntegral_indicator hA.compl]; simp
  rw [h0, integral_indicator_one hA.compl, variance_indicator hA.compl, compl_compl,
    ← Real.sqrt_mul (by positivity), zero_sub, abs_neg, abs_of_nonneg measureReal_nonneg,
    show μ.real Aᶜ * μ.real A * (μ.real Aᶜ / μ.real A) = μ.real Aᶜ ^ 2 by field_simp,
    Real.sqrt_sq measureReal_nonneg]

end Conditional

variable {E Ω F : Type*} [NormedAddCommGroup F] [NormedSpace ℝ F] {L : ℕ} {W : ℕ → Ω → E × E}

/-- The estimate that a pair has recorded when it met or was stopped at the cap `c`. The meeting
time in the estimate is replaced by `c + 1` where it is larger. -/
noncomputable def cappedEstimate (S : Finset ℕ) (L c : ℕ) (W : ℕ → Ω → E × E) (h : E → F) (ω : Ω) :
    F := estimate S L (min (meetingTime L W ω) (c + 1 : ℕ)).toNat (pathX W ω) (pathY L W ω) h

/-- A pair that met by the cap has recorded its whole estimate. -/
theorem cappedEstimate_eq (S : Finset ℕ) {c : ℕ} (h : E → F) {ω : Ω}
    (hω : meetingTime L W ω ≤ c) : cappedEstimate S L c W h ω = replicateEstimate S L W h ω := by
  rw [cappedEstimate, replicateEstimate, min_eq_left (hω.trans (by simp))]

/-- The last of the times `l`, `l + L`, `l + 2 L`, ... that is at most `c`, for `l ≤ c` and `L ≥ 1`.
It is `l` otherwise. -/
def lastTime (L c l : ℕ) : ℕ := l + (c - l) / L * L

theorem lastTime_le_and_lt {c l : ℕ} (hL : 1 ≤ L) (hl : l ≤ c) :
    lastTime L c l ≤ c ∧ c < lastTime L c l + L := by
  have h1 := Nat.div_add_mod (c - l) L
  have h2 := Nat.mod_lt (c - l) (show 0 < L from hL)
  rw [lastTime, mul_comm]
  omega

omit [NormedSpace ℝ F] in
theorem singleTime_capped (hL : 1 ≤ L) {ω : Ω}
    (hf : ∀ s t, L ≤ s → s ≤ t → (W s ω).1 = (W s ω).2 → (W t ω).1 = (W t ω).2)
    (h : E → F) {c l : ℕ} (hl : l ≤ c) :
    singleTime L (min (meetingTime L W ω) (c + 1 : ℕ)).toNat (pathX W ω) (pathY L W ω) h l =
      h (W l ω).1 + ∑ j ∈ range ((c - l) / L),
        (h (W (l + (j + 1) * L) ω).1 - h (W (l + (j + 1) * L) ω).2) := by
  have hlt : ∀ t : ℕ, t < (min (meetingTime L W ω) (c + 1 : ℕ)).toNat ↔
      (t : ℕ∞) < meetingTime L W ω ∧ t < c + 1 := fun t => by
    rw [← Nat.cast_lt (α := ℕ∞), ENat.natCast_toNat (ne_top_of_le_ne_top (ENat.natCast_ne_top _)
      (min_le_right _ _)), lt_min_iff, Nat.cast_lt]
  have hn : ∀ j, j ≤ (c - l) / L ↔ l + j * L ≤ c := fun j => by
    rw [Nat.le_div_iff_mul_le (show 0 < L from hL)]; omega
  refine singleTime_eq_sum_range hL h (fun j hj => ?_) fun j hj _ hT => ?_
  · exact (hn j).2 (Nat.lt_succ_iff.1 ((hlt _).1 hj).2)
  · refine eq_of_meetingTime_le hf (not_lt.1 fun h => not_lt.2 hT ?_)
    exact (hlt _).2 ⟨h, Nat.lt_succ_iff.2 ((hn j).1 hj)⟩

variable [MeasurableSpace E] [MeasurableEq E] [MeasurableSpace Ω] {P : Kernel E E}
  {Q : Kernel (E × E) (E × E)} {π₀ : Measure E} {μ : Measure Ω} [IsMarkovKernel P]
  [IsMarkovKernel Q] [IsProbabilityMeasure π₀]

namespace IsReplicate

/-- **Keeping the stopped pairs gives the mean of the chain near the cap.** Let `h` have a finite
`q`-th moment under the law of the chain at every time, for some `q ≥ 1`. The estimate with a cap
`c` that is at least every averaged time has a finite `q`-th moment. Its mean is the average, over
the averaged times `l`, of the mean of `h` under the chain at the last of the times `l`, `l + L`, `l
+ 2 L`, ... that is at most `c`. This asks nothing of the meeting time. -/
theorem cappedEstimate_memLp_and_integral (hQ : IsCoupling P Q) (hW : IsReplicate P Q π₀ L μ W)
    (hL : 1 ≤ L) {S : Finset ℕ} {c : ℕ} (hc : ∀ l ∈ S, l ≤ c) {h : E → F} {q : ℝ≥0∞}
    (hq : 1 ≤ q) (hh : ∀ t, MemLp h q (chainLaw π₀ P t)) :
    MemLp (cappedEstimate S L c W h) q μ ∧ ∫ ω, cappedEstimate S L c W h ω ∂μ =
      (S.card : ℝ)⁻¹ • ∑ l ∈ S, ∫ x, h x ∂chainLaw π₀ P (lastTime L c l) := by
  have := hW.isProbabilityMeasure
  have hX : ∀ t, MemLp (fun ω => h (W t ω).1) q μ := fun t =>
    (hh t).comp_measurePreserving (hW.measurePreserving_fst hQ t)
  have hY : ∀ l j, MemLp (fun ω => h (W (l + (j + 1) * L) ω).2) q μ := fun l j => by
    rw [show l + (j + 1) * L = l + j * L + L by ring]
    exact (hh _).comp_measurePreserving (hW.measurePreserving_snd hQ _)
  set G : ℕ → Ω → F := fun l ω => h (W l ω).1 + ∑ j ∈ range ((c - l) / L),
    (h (W (l + (j + 1) * L) ω).1 - h (W (l + (j + 1) * L) ω).2)
  have hGm : ∀ l, MemLp (G l) q μ := fun l =>
    (hX l).add (memLp_finsetSum _ fun j _ => (hX _).sub (hY l j))
  have heq : cappedEstimate S L c W h =ᵐ[μ] fun ω => (S.card : ℝ)⁻¹ • ∑ l ∈ S, G l ω := by
    filter_upwards [hW.ae_faithful] with ω hω
    rw [cappedEstimate, estimate_eq_average S hL]
    congr 1
    exact sum_congr rfl fun l hl => singleTime_capped hL hω h (hc l hl)
  refine ⟨((memLp_finsetSum _ fun l _ => hGm l).const_smul _).ae_eq heq.symm, ?_⟩
  rw [integral_congr_ae heq, integral_smul, integral_finsetSum _ fun l _ => (hGm l).integrable hq]
  congr 1
  exact sum_congr rfl fun l _ =>
    hW.integral_partialSum hQ (fun t => (hh t).integrable hq) l ((c - l) / L)

/-- **The bias when the stopped pairs are kept.** Let moreover `‖h‖ ≤ C`, let the mean of `h` under
the chain converge to `m`, and let `S` be nonempty. Then the mean of the estimate with a cap `c`
differs from `m` by at most `2 C` times the sum over `j ≥ 0` of `ℙ(τ > c + j L)`. The first term is
the probability that the pair is stopped. -/
theorem edist_integral_cappedEstimate_le {m : F} (hQ : IsCoupling P Q)
    (hW : IsReplicate P Q π₀ L μ W) (hL : 1 ≤ L) {S : Finset ℕ} (hS : S.Nonempty) {c : ℕ}
    (hc : ∀ l ∈ S, l ≤ c) {h : E → F} (hint : ∀ t, Integrable h (chainLaw π₀ P t))
    (hlim : Tendsto (fun t => ∫ x, h x ∂chainLaw π₀ P t) atTop (𝓝 m))
    {C : ℝ≥0∞} (hC : ∀ x, ‖h x‖ₑ ≤ C) :
    edist (∫ ω, cappedEstimate S L c W h ω ∂μ) m ≤
      2 * C * ∑' j : ℕ, μ {ω | ((c + j * L : ℕ) : ℕ∞) < meetingTime L W ω} := by
  set R := 2 * C * ∑' j : ℕ, μ {ω | ((c + j * L : ℕ) : ℕ∞) < meetingTime L W ω}
  have hone : ∀ l ∈ S, edist (∫ x, h x ∂chainLaw π₀ P (lastTime L c l)) m ≤ R := by
    intro l hl
    refine (hW.edist_integral_le_of_bounded hQ hL hint hlim hC _).trans ?_
    refine mul_le_mul_right (_root_.tsum_le_tsum fun j => measure_mono fun ω hω => ?_) _
    refine lt_of_le_of_lt (Nat.cast_le.2 ?_) (Set.mem_ofPred_eq ▸ hω : _ < _)
    have := lastTime_le_and_lt hL (hc l hl)
    rw [add_mul]
    omega
  rw [(hW.cappedEstimate_memLp_and_integral hQ hL hc le_rfl fun t =>
    memLp_one_iff_integrable.2 (hint t)).2, smul_sum]
  exact (convex_closedEBall _ R).sum_mem (fun _ _ => by positivity) (by simp [hS.ne_empty]) hone

omit [IsMarkovKernel P] [IsMarkovKernel Q] in
/-- **The bias of the average over the pairs that met.** Let the estimate have a finite variance,
and let some pairs meet by the cap `c`. The mean of the estimate over the pairs that met by then
differs from the mean over all pairs by at most the standard deviation of the estimate times the
square root of `ℙ(τ > c) / ℙ(τ ≤ c)`. -/
theorem abs_integral_dropped_sub_le (hW : IsReplicate P Q π₀ L μ W) {S : Finset ℕ} {h : E → ℝ}
    (hH : MemLp (replicateEstimate S L W h) 2 μ) (c : ℕ)
    (hpos : μ {ω | meetingTime L W ω ≤ c} ≠ 0) :
    |∫ ω, replicateEstimate S L W h ω ∂μ[|{ω | meetingTime L W ω ≤ c}] -
        ∫ ω, replicateEstimate S L W h ω ∂μ| ≤
      √Var[replicateEstimate S L W h; μ] *
        √(μ.real {ω | (c : ℕ∞) < meetingTime L W ω} /
          μ.real {ω | meetingTime L W ω ≤ c}) := by
  have := hW.isProbabilityMeasure
  have hA : MeasurableSet {ω | meetingTime L W ω ≤ c} :=
    hW.measurable_meetingTime (.of_discrete (s := Set.Iic _))
  simpa only [Set.compl_ofPred, not_le] using abs_integral_cond_sub_le hA hH hpos

end IsReplicate

end Telescopic
