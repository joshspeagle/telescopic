import Telescopic.Convergence.Summary

/-!
# The independence kernel with bounded weights, from every start

`RunConverges` leaves two conditions on an unbounded function: its moments along the chain are
bounded, and the meeting time has a light enough tail. For the independence kernel with bounded
weights both hold from every start under which the function has the moment, a point included. This
file proves the bound on the moments and puts it together with the geometric tail of `Floor.lean`.

Code: `src/telescopic/kernels/independence.py`.
-/

namespace Telescopic

open MeasureTheory ProbabilityTheory Set
open scoped ENNReal

variable {X Ω : Type*} [MeasurableSpace X] [MeasurableSpace Ω] {ν π₀ : Measure X}
  [IsProbabilityMeasure ν] [IsProbabilityMeasure π₀] {w : X → ℝ≥0∞} {M : ℝ≥0∞}

-- A step proposes from `ν`, or stays with probability at most `1 - m / M`.
theorem independence_le (hw : Measurable w) (hM : ∀ x, w x ≤ M) (x : X) :
    independence ν (fun e => w e.2 / w e.1) x ≤
      ν + (1 - (∫⁻ v, w v ∂ν) / M) • Measure.dirac x := by
  have hr : Measurable fun e : X × X => w e.2 / w e.1 := by fun_prop
  have hmin : Measurable fun v => min 1 (w v / w x) := by fun_prop
  refine Measure.le_iff.2 fun s hs => ?_
  rw [independence, metropolis_apply _ measurable_snd hr x hs, Kernel.const_apply,
    lintegral_add_left (f := fun v => min 1 (w v / w x) * s.indicator 1 v)
      (hmin.mul (measurable_one.indicator hs)), add_apply, smul_apply,
    Measure.dirac_apply' _ hs, smul_eq_mul]
  refine add_le_add ?_ ?_
  · rw [← lintegral_indicator_one hs]
    exact lintegral_mono fun v => mul_le_of_le_one_left' (min_le_left _ _)
  · rw [lintegral_mul_const (f := fun v => 1 - min 1 (w v / w x)) _ (measurable_const.sub hmin)]
    gcongr
    rw [lintegral_sub hmin (ne_top_of_le_ne_top ENNReal.one_ne_top
      ((lintegral_mono fun v => min_le_left _ _).trans_eq (by simp)))
      (ae_of_all _ fun v => min_le_left _ _), lintegral_one, measure_univ, div_eq_mul_inv,
      ← lintegral_mul_const _ hw]
    refine tsub_le_tsub_left (lintegral_mono fun v => le_min ?_ ?_) 1
    · exact ENNReal.div_le_of_le_mul (by simpa using hM v)
    · exact ENNReal.div_le_div_left (hM x) _

/-- **Means along the chain are bounded.** Let the independence kernel propose from `ν` and accept
with the ratio of measurable weights `w ≤ M`, with `M` finite, and let `m`, the mean of `w` under
`ν`, be positive. Then for every nonnegative measurable `V` and every start `π₀`, the mean of `V`
under the law of the chain at every time is at most `∫ V dπ₀ + (M / m) ∫ V dν`.

Proof: one step takes the mean `a` of `V` to at most `(1 - m / M) a + ∫ V dν`. -/
theorem lintegral_chainLaw_independence_le (hw : Measurable w) (hM : ∀ x, w x ≤ M) (hM' : M ≠ ∞)
    (h0 : ∫⁻ x, w x ∂ν ≠ 0) {V : X → ℝ≥0∞} (hV : Measurable V) (t : ℕ) :
    ∫⁻ x, V x ∂chainLaw π₀ (independence ν fun e => w e.2 / w e.1) t ≤
      ∫⁻ x, V x ∂π₀ + M / (∫⁻ x, w x ∂ν) * ∫⁻ x, V x ∂ν := by
  set m := ∫⁻ x, w x ∂ν
  have hmM : m ≤ M := (lintegral_mono hM).trans_eq (by simp)
  have hM0 : M ≠ 0 := fun h => h0 (nonpos_iff_eq_zero.1 (hmM.trans_eq h))
  have hm' : m ≠ ∞ := ne_top_of_le_ne_top hM' hmM
  have hle1 : m / M ≤ 1 := ENNReal.div_le_of_le_mul (by simpa using hmM)
  have := isMarkovKernel_independence (ν := ν) (r := fun e => w e.2 / w e.1) (by fun_prop)
  induction t with
  | zero => exact le_self_add
  | succ t ih =>
    set D := ∫⁻ x, V x ∂π₀ + M / m * ∫⁻ x, V x ∂ν
    have hD : ∫⁻ x, V x ∂ν ≤ m / M * D := by
      refine le_trans (le_of_eq ?_) (mul_le_mul_right (le_add_self (a := M / m * ∫⁻ x, V x ∂ν)) _)
      rw [← mul_assoc, ← mul_div_assoc, ENNReal.div_mul_cancel hM0 hM', ENNReal.div_self h0 hm',
        one_mul]
    rw [chainLaw, Measure.lintegral_bind (Kernel.aemeasurable _) hV.aemeasurable]
    calc ∫⁻ x, ∫⁻ y, V y ∂independence ν (fun e => w e.2 / w e.1) x ∂chainLaw π₀ _ t
        ≤ ∫⁻ x, (∫⁻ y, V y ∂ν + (1 - m / M) * V x) ∂chainLaw π₀ _ t := by
          refine lintegral_mono fun x =>
            (lintegral_mono' (independence_le hw hM x) le_rfl).trans_eq ?_
          rw [lintegral_add_measure, lintegral_smul_measure, lintegral_dirac' _ hV, smul_eq_mul]
      _ = ∫⁻ y, V y ∂ν + (1 - m / M) * ∫⁻ x, V x ∂chainLaw π₀ _ t := by
          rw [lintegral_add_left measurable_const, lintegral_const, measure_univ, mul_one,
            lintegral_const_mul _ hV]
      _ ≤ m / M * D + (1 - m / M) * D := by gcongr
      _ = D := by rw [← add_mul, add_tsub_cancel_of_le hle1, one_mul]

-- So the `p`-norms along the chain are bounded.
theorem exists_eLpNorm_chainLaw_independence_le {F : Type*} [NormedAddCommGroup F]
    (hw : Measurable w) (hM : ∀ x, w x ≤ M) (hM' : M ≠ ∞) (h0 : ∫⁻ x, w x ∂ν ≠ 0) {h : X → F}
    (hh : StronglyMeasurable h) {p : ℝ≥0∞} (hp0 : p ≠ 0) (hp : p ≠ ∞) (hν : MemLp h p ν)
    (hπ₀ : MemLp h p π₀) : ∃ C : ℝ≥0∞, C ≠ ∞ ∧
      ∀ t, eLpNorm h p (chainLaw π₀ (independence ν fun e => w e.2 / w e.1) t) ≤ C := by
  have hfin : ∀ {σ : Measure X}, MemLp h p σ → ∫⁻ x, ‖h x‖ₑ ^ p.toReal ∂σ ≠ ∞ := fun hσ =>
    (lintegral_rpow_eNorm_lt_top_of_eLpNorm_lt_top hp0 hp hσ.eLpNorm_lt_top).ne
  refine ⟨_, ENNReal.rpow_ne_top_of_nonneg (y := 1 / p.toReal) (by positivity)
    (ENNReal.add_ne_top.2 ⟨hfin hπ₀, ENNReal.mul_ne_top (ENNReal.div_ne_top hM' h0) (hfin hν)⟩),
    fun t => ?_⟩
  rw [eLpNorm_eq_lintegral_rpow_eNorm_toReal hp0 hp hh.aestronglyMeasurable]
  gcongr
  exact lintegral_chainLaw_independence_le hw hM hM' h0 (hh.eNorm.pow_const _) t

variable [MeasurableEq X] {L : ℕ} {μ : Measure Ω} {W : ℕ → Ω → X × X}

/-- **No condition on the run is left.** The independence kernel proposes from `ν` and accepts with
the ratio of measurable weights `w`, which are at most a finite `M` and have a positive mean under
`ν`. The two chains of a pair share the proposal and the uniform. Let `1 ≤ q < p < ∞`, and let `h`
have a finite `p`-th moment under the proposal and under the start, which can be a point. Then for
every lag `L ≥ 1` and every nonempty set `S` of averaged times the estimate has a finite `q`-th
moment, and its mean is the expectation of `h` under the normalized target, which is `ν` weighted
by `w`. -/
theorem estimate_independence_bounded (hw : Measurable w) (hM : ∀ x, w x ≤ M) (hM' : M ≠ ∞)
    (h0 : ∫⁻ x, w x ∂ν ≠ 0) (hW : IsReplicate (independence ν fun e => w e.2 / w e.1)
      (sharedIndependence ν fun e => w e.2 / w e.1) π₀ L μ W) (hL : 1 ≤ L) {S : Finset ℕ}
    (hS : S.Nonempty) {h : X → ℝ} (hh : Measurable h) {p q : ℝ≥0∞} (hq : 1 ≤ q) (hqp : q < p)
    (hp : p ≠ ∞) (hν : MemLp h p ν) (hπ₀ : MemLp h p π₀) :
    MemLp (replicateEstimate S L W h) q μ ∧
      ∫ ω, replicateEstimate S L W h ω ∂μ = ∫ x, h x ∂normalized ν w := by
  set m := ∫⁻ x, w x ∂ν
  have hmM : m ≤ M := (lintegral_mono hM).trans_eq (by simp)
  have hm' : m ≠ ∞ := ne_top_of_le_ne_top hM' hmM
  have hCm : M / m ≠ ∞ := ENNReal.div_ne_top hM' h0
  have hp0 : p ≠ 0 := (zero_lt_one.trans (hq.trans_lt hqp)).ne'
  have := hW.isProbabilityMeasure
  have hrun := runConverges_independence hw h0 hm'
    (ae_of_all _ fun x => ne_top_of_le_ne_top hM' (hM x)) hW hL
  have hle : normalized ν w ≤ (M / m) • ν := by
    have h1 : ν.withDensity w ≤ M • ν := by
      rw [← withDensity_const]; exact withDensity_mono (ae_of_all _ hM)
    refine Measure.le_iff'.2 fun s => ?_
    rw [normalized, smul_apply, smul_apply, smul_eq_mul, smul_eq_mul, ENNReal.div_eq_inv_mul,
      mul_assoc]
    exact mul_le_mul_right (h1 s) _
  obtain ⟨C, hC, hmom⟩ := exists_eLpNorm_chainLaw_independence_le hw hM hM' h0
    hh.stronglyMeasurable hp0 hp hν hπ₀
  exact hrun.estimate S hS h p q hq hqp (hν.of_measure_le_smul hCm hle) C hC hmom
    (tsum_rpow_ne_top_of_geometric (fun t => prob_le_one) ENNReal.one_ne_top
      (ENNReal.sub_lt_self ENNReal.one_ne_top one_ne_zero (ENNReal.div_ne_zero.2 ⟨h0, hM'⟩))
      (exponent_pos hq hqp) fun n => by simpa using independence_tail_le hw hM hW n)

end Telescopic
