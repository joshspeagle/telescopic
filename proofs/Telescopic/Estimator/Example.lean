import Telescopic.Estimator.Existence
import Telescopic.Estimator.Tails
import Mathlib.Probability.Kernel.Composition.IntegralCompProd

/-!
# An example with a biased start

A chain on two states that switches with probability 1/4 at each step, started from one of them.
Its mean is wrong at every finite time, and the two chains of a pair move independently until they
meet. All conditions of the main theorem hold, and the estimate has the mean 1/2 of the target.
-/

namespace Telescopic.Example

open MeasureTheory ProbabilityTheory Filter
open scoped ENNReal NNReal Topology

/-- From either state, stay with probability 3/4 and switch with probability 1/4. -/
noncomputable def switch : Kernel Bool Bool :=
  Kernel.ofFunOfCountable fun x =>
    (3 / 4 : ℝ≥0) • Measure.dirac x + (1 / 4 : ℝ≥0) • Measure.dirac (!x)

/-- The coupling that moves the two chains independently. -/
noncomputable def independent : Kernel (Bool × Bool) (Bool × Bool) := switch ∥ₖ switch

/-- The test function: 1 on `true` and 0 on `false`, whose mean under the target is 1/2. -/
def isTrue (x : Bool) : ℝ := if x then 1 else 0

theorem switch_apply (x : Bool) : switch x =
    (3 / 4 : ℝ≥0) • Measure.dirac x + (1 / 4 : ℝ≥0) • Measure.dirac (!x) := rfl

instance : IsMarkovKernel switch := ⟨fun x => ⟨by
  rw [switch_apply]
  simp only [add_apply, smul_apply, measure_univ, ENNReal.smul_def, smul_eq_mul,
    mul_one]
  rw [← ENNReal.coe_add]
  norm_num⟩⟩

instance : IsMarkovKernel independent := by unfold independent; infer_instance

theorem isCoupling : IsCoupling switch independent := isCoupling_parallelComp switch

theorem meeting_floor (x y : Bool) (hxy : x ≠ y) :
    ((3 / 16 : ℝ≥0) : ℝ≥0∞) ≤ independent (x, y) {z | z.1 = z.2} := by
  have hsub : ({x} : Set Bool) ×ˢ {x} ⊆ {z : Bool × Bool | z.1 = z.2} := by
    rintro ⟨a, b⟩ ⟨ha, hb⟩
    simp only [Set.mem_singleton_iff] at ha hb
    simp [ha, hb]
  refine le_trans ?_ (measure_mono hsub)
  have hy : (!y) = x := by cases x <;> cases y <;> simp_all
  rw [independent, Kernel.parallelComp_apply, Measure.prod_prod, switch_apply, switch_apply, hy]
  have hstay : ((3 / 4 : ℝ≥0) : ℝ≥0∞) ≤
      ((3 / 4 : ℝ≥0) • Measure.dirac x + (1 / 4 : ℝ≥0) • Measure.dirac (!x)) {x} := by
    simp [ENNReal.smul_def]
  have hswitch : ((1 / 4 : ℝ≥0) : ℝ≥0∞) ≤
      ((3 / 4 : ℝ≥0) • Measure.dirac y + (1 / 4 : ℝ≥0) • Measure.dirac x) {x} := by
    simp [ENNReal.smul_def]
  refine le_trans (le_of_eq ?_) (mul_le_mul' hstay hswitch)
  rw [← ENNReal.coe_mul]
  norm_num

theorem integral_switch (x : Bool) : ∫ y, isTrue y ∂switch x = 1 / 4 + 1 / 2 * isTrue x := by
  rw [switch_apply, integral_add_measure (Integrable.of_finite) (Integrable.of_finite),
    integral_smul_nnreal_measure, integral_smul_nnreal_measure, integral_dirac, integral_dirac]
  cases x
  · simp [isTrue, NNReal.smul_def]
  · simp [isTrue, NNReal.smul_def]; norm_num

/-- The mean of the chain is `1/2 + (1/2) ^ (t + 1)`, which is not 1/2 at any time `t`. -/
theorem mean_chain (t : ℕ) :
    ∫ x, isTrue x ∂chainLaw (Measure.dirac true) switch t = 1 / 2 + (1 / 2) ^ (t + 1) := by
  induction t with
  | zero => simp [chainLaw, isTrue]; norm_num
  | succ t ih =>
    rw [chainLaw, Measure.comp_eq_comp_const_apply, Kernel.integral_comp Integrable.of_finite,
      Kernel.const_apply]
    simp_rw [integral_switch]
    rw [integral_add (integrable_const _) Integrable.of_finite, integral_const_mul, ih,
      integral_const, probReal_univ, one_smul]
    ring

/-- **The conditions hold together, and the estimate removes the bias of the start.** A replicate
of this chain exists, and with lag 3 and the averaged times 2, 4, 6, 8 and 10 its estimate has a
finite second moment and the mean 1/2, although the chain itself has a mean above 1/2 at every
time. -/
theorem exists_unbiased :
    ∃ μ : Measure (ℕ → Bool × Bool),
      IsReplicate switch independent (Measure.dirac true) 3 μ (fun t ω => ω t) ∧
      MemLp (replicateEstimate (averagingTimes 2 10 2) 3 (fun t (ω : ℕ → Bool × Bool) => ω t)
        isTrue) 2 μ ∧
      ∫ ω, replicateEstimate (averagingTimes 2 10 2) 3 (fun t (ω : ℕ → Bool × Bool) => ω t)
        isTrue ω ∂μ = 1 / 2 ∧
      ∀ t, 1 / 2 < ∫ x, isTrue x ∂chainLaw (Measure.dirac true) switch t := by
  obtain ⟨μ, hμ, -, -⟩ := exists_isReplicate switch independent (Measure.dirac true) 3
  have h := hμ.memLp_and_integral_of_meeting_floor isCoupling (by norm_num)
    (averagingTimes_nonempty (k := 2) (m := 10) (s := 2) (by norm_num)) (h := isTrue)
    (p := ∞) (q := 2) one_le_two (by simp) (M := 1) ENNReal.one_ne_top (ε := (3 / 16 : ℝ≥0))
    (by norm_num) meeting_floor ?_ (c := 1 / 2) ?_
  · refine ⟨μ, hμ, h.1, h.2, fun t => ?_⟩
    rw [mean_chain]
    have : (0 : ℝ) < (1 / 2) ^ (t + 1) := by positivity
    linarith
  · intro t
    refine (eLpNorm_le_of_ae_bound (C := 1) .of_discrete
      (ae_of_all _ fun x => ?_)).trans ?_
    · cases x <;> simp [isTrue]
    · simp
  · simp_rw [mean_chain]
    have hpow : Tendsto (fun t : ℕ => (1 / 2 : ℝ) ^ (t + 1)) atTop (𝓝 0) :=
      (tendsto_pow_atTop_nhds_zero_of_lt_one (by norm_num) (by norm_num)).comp
        (tendsto_add_atTop_nat 1)
    simpa using hpow.const_add (1 / 2 : ℝ)

end Telescopic.Example
