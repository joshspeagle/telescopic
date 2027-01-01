import Mathlib.MeasureTheory.Measure.Haar.Disintegration
import Mathlib.Probability.Independence.InfinitePi
import Telescopic.Errors.Interval
import Telescopic.Errors.LawQuantile
import Telescopic.Kernels.Gaussian

/-!
# The multiplier of the code: Student's t

The interval of the code at the confidence level `ℓ` is the mean plus and minus `t` standard errors,
where `t` is the quantile of Student's t with `R - 1` degrees of freedom at `(1 + ℓ) / 2`. This file
proves that the interval covers with probability exactly `ℓ` at every `R ≥ 2` when the replicates
are normal, that the multiplier converges to the one of the normal distribution, and that the
coverage converges to `ℓ` for all independent and identically distributed replicates of finite and
positive variance.

The multiplier is defined here from the ratio of the mean to the standard error of `R` standard
normal values. That this ratio has the density of Student's t with `R - 1` degrees of freedom is a
classical fact, which the code relies on and the file does not prove.

Code: `_estimate` in `src/telescopic/results.py`.
-/

namespace Telescopic

open MeasureTheory ProbabilityTheory Filter Set
open scoped Topology NNReal Function

variable {I : Type*} [Fintype I]

/-- The ratio of the mean to the standard error. For standard normal values it is the statistic of
Student's t. It is 0 where the standard error is 0. -/
noncomputable def studentRatio (z : I → ℝ) : ℝ := mean z / standardError z

@[fun_prop]
theorem measurable_studentRatio : Measurable (studentRatio : (I → ℝ) → ℝ) := by
  unfold studentRatio; fun_prop

/-- The joint law of independent standard normal values, one for each replicate. -/
noncomputable def normalReplicates (I : Type*) [Fintype I] : Measure (I → ℝ) :=
  Measure.pi fun _ => gaussianReal 0 1

instance : IsProbabilityMeasure (normalReplicates I) := by
  unfold normalReplicates; infer_instance

/-- The law of the absolute value of `studentRatio` for `R` independent standard normal values. For
`R ≥ 2` this is the law of `|T|` for `T` with Student's t distribution with `R - 1` degrees of
freedom, a classical fact that is not proved here. -/
noncomputable def absStudentLaw (R : ℕ) : Measure ℝ :=
  (normalReplicates (Fin R)).map fun z => |studentRatio z|

/-- The multiplier of the code for the confidence level `ℓ`, with `0 < ℓ < 1`, and `R ≥ 2`
replicates: the `ℓ`-quantile of `|T|`, where `T` has Student's t distribution with `R - 1` degrees
of freedom. As this distribution is symmetric and has no atoms, it is the quantile of `T` at
`(1 + ℓ) / 2`. -/
noncomputable def studentMultiplier (ℓ : ℝ) (R : ℕ) : ℝ := lawQuantile (absStudentLaw R) ℓ

/-- The multiplier of the normal distribution for the confidence level `ℓ`: the `ℓ`-quantile of
`|Z|` for `Z` standard normal. -/
noncomputable def normalMultiplier (ℓ : ℝ) : ℝ :=
  lawQuantile ((gaussianReal 0 1).map fun z => |z|) ℓ

instance (R : ℕ) : IsProbabilityMeasure (absStudentLaw R) :=
  (Measure.isProbabilityMeasure_map_iff (by fun_prop)).2 inferInstance

instance : IsProbabilityMeasure ((gaussianReal 0 1).map fun z => |z|) :=
  (Measure.isProbabilityMeasure_map_iff (by fun_prop)).2 inferInstance

theorem mean_affine [Nonempty I] (θ s : ℝ) (z : I → ℝ) :
    mean (fun r => θ + s * z r) = θ + s * mean z := by
  have h : (Fintype.card I : ℝ) ≠ 0 := Nat.cast_ne_zero.2 Fintype.card_ne_zero
  simp only [mean, Finset.sum_add_distrib, ← Finset.mul_sum, Finset.sum_const,
    Finset.card_univ, nsmul_eq_mul]
  field_simp

theorem standardError_affine [Nonempty I] (θ s : ℝ) (z : I → ℝ) :
    standardError (fun r => θ + s * z r) = |s| * standardError z := by
  rw [standardError, standardError, ← Real.sqrt_sq_eq_abs, ← Real.sqrt_mul (sq_nonneg s)]
  congr 1
  simp only [sampleVariance, spread, mean_affine, add_sub_add_left_eq_sub, ← mul_sub, mul_pow,
    ← Finset.mul_sum]
  ring

-- A property that holds for almost every shift of every point along one direction holds with
-- probability 1 for independent standard normal values.
theorem ae_normalReplicates_of_shift {A : Set (I → ℝ)} (hA : MeasurableSet A) (w : I → ℝ)
    (h : ∀ z : I → ℝ, ∀ᵐ t : ℝ, (fun r => z r + t * w r) ∈ A) :
    ∀ᵐ z ∂normalReplicates I, z ∈ A := by
  classical
  have hm : Measurable (WithLp.ofLp : EuclideanSpace ℝ I → I → ℝ) := by fun_prop
  have hA' := hm hA
  have hvol : ∀ᵐ x : EuclideanSpace ℝ I, x ∈ WithLp.ofLp ⁻¹' A := by
    refine ae_mem_of_ae_add_linearMap_mem (LinearMap.toSpanSingleton ℝ _ (WithLp.toLp 2 w))
      volume volume hA' fun z => ?_
    filter_upwards [h z.ofLp] with t ht
    simpa [Pi.add_def] using! ht
  have hstd : ∀ᵐ x ∂stdGaussian (EuclideanSpace ℝ I), x ∈ WithLp.ofLp ⁻¹' A := by
    rw [stdGaussian_eq_withDensity]
    exact (withDensity_absolutelyContinuous _ _).ae_le hvol
  rw [← map_pi_eq_stdGaussian] at hstd
  exact ae_of_ae_map (f := WithLp.toLp 2) (by fun_prop) hstd

theorem ae_standardError_pos (hI : 2 ≤ Fintype.card I) :
    ∀ᵐ z ∂normalReplicates I, 0 < standardError z := by
  classical
  obtain ⟨r, s, hrs⟩ := Fintype.one_lt_card_iff.1 (by omega : 1 < Fintype.card I)
  have hne : ∀ᵐ z ∂normalReplicates I, z ∈ {z : I → ℝ | z r ≠ z s} := by
    refine ae_normalReplicates_of_shift (measurableSet_eq_fun (by fun_prop) (by fun_prop)).compl
      (Pi.single r 1) fun z => ?_
    filter_upwards [(countable_singleton (z s - z r)).ae_notMem volume] with t ht
    simp only [Pi.single_eq_same, Pi.single_eq_of_ne hrs.symm, mul_one, mul_zero, add_zero]
    exact fun h => ht (by rw [mem_singleton_iff]; linarith)
  exact hne.mono fun z hz => standardError_pos_of_ne hz

theorem ae_abs_studentRatio_ne (hI : 2 ≤ Fintype.card I) (c : ℝ) :
    ∀ᵐ z ∂normalReplicates I, |studentRatio z| ≠ c := by
  have : Nonempty I := Fintype.card_pos_iff.1 (by omega)
  have hne : ∀ᵐ z ∂normalReplicates I,
      z ∈ {z : I → ℝ | |mean z| ≠ c * standardError z} := by
    refine ae_normalReplicates_of_shift (measurableSet_eq_fun (by fun_prop) (by fun_prop)).compl
      1 fun z => ?_
    filter_upwards [(toFinite {c * standardError z - mean z,
      -(c * standardError z) - mean z}).countable.ae_notMem volume] with t ht
    have h1 : (fun r => z r + t * (1 : I → ℝ) r) = fun r => t + 1 * z r := by
      ext r; simp [add_comm]
    rw [h1, mean_affine, standardError_affine, abs_one, one_mul, one_mul]
    refine fun h => ht ?_
    rcases eq_or_eq_neg_of_abs_eq h with h | h
    · left; linarith
    · right; rw [mem_singleton_iff]; linarith
  filter_upwards [hne, ae_standardError_pos hI] with z hz hpos h
  rw [studentRatio, abs_div, abs_of_pos hpos, div_eq_iff hpos.ne'] at h
  exact hz h

theorem nullSingletonClass_absStudentLaw {R : ℕ} (hR : 2 ≤ R) :
    NullSingletonClass (absStudentLaw R) := ⟨fun c => by
  rw [absStudentLaw, Measure.map_apply (by fun_prop) (measurableSet_singleton c)]
  simpa [ae_iff, preimage] using ae_abs_studentRatio_ne (I := Fin R) (by simpa using hR) c⟩

/-- **The coverage for normal replicates with any multiplier.** Let `R ≥ 2` replicates be
independent and normal with the mean `θ` and the variance `v > 0`. Then the interval of the mean
plus and minus `c` standard errors contains `θ` with the probability `P(|T| ≤ c)`, where `T` has
Student's t distribution with `R - 1` degrees of freedom (see `absStudentLaw`). The number `c` is
fixed before the run. -/
theorem measureReal_abs_sub_le_of_normal {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} {R : ℕ}
    (hR : 2 ≤ R) {a : Fin R → Ω → ℝ} (hind : iIndepFun a μ) {θ : ℝ} {v : ℝ≥0} (hv : v ≠ 0)
    (ha : ∀ r, HasLaw (a r) (gaussianReal θ v) μ) (c : ℝ) :
    μ.real {ω | |mean (fun r => a r ω) - θ| ≤ c * standardError fun r => a r ω} =
      (absStudentLaw R).real (Iic c) := by
  have := hind.isProbabilityMeasure
  have : Nonempty (Fin R) := ⟨⟨0, by omega⟩⟩
  have hs : (0 : ℝ) < √v := Real.sqrt_pos.2 (by positivity)
  -- The standardized values.
  have hz : ∀ r, HasLaw (fun ω => (a r ω - θ) / √v) (gaussianReal 0 1) μ := fun r => by
    convert gaussianReal_div_const (gaussianReal_sub_const (ha r) θ) √v
    · simp
    · ext
      simp [hv]
  have hlaw : HasLaw (fun ω r => (a r ω - θ) / √v) (normalReplicates (Fin R)) μ := by
    refine ⟨AEMeasurable.of_eval fun r => (hz r).aemeasurable, ?_⟩
    rw [(hind.comp (fun _ x => (x - θ) / √v) fun _ => by fun_prop).map_fun_eq_pi_map
      fun r => (hz r).aemeasurable, normalReplicates]
    exact congrArg Measure.pi (funext fun r => (hz r).map_eq)
  have hset : MeasurableSet {z : Fin R → ℝ | |mean z| ≤ c * standardError z} :=
    measurableSet_le (by fun_prop) (by fun_prop)
  have hpre : {ω | |mean (fun r => a r ω) - θ| ≤ c * standardError fun r => a r ω} =
      (fun ω r => (a r ω - θ) / √v) ⁻¹' {z | |mean z| ≤ c * standardError z} := by
    ext ω
    have h : (fun r => a r ω) = fun r => θ + √v * ((a r ω - θ) / √v) := by
      ext r
      field_simp
      ring
    rw [mem_ofPred_eq, h, mean_affine, standardError_affine, add_sub_cancel_left, abs_mul,
      abs_of_pos hs, mul_left_comm, mul_le_mul_iff_right₀ hs]
    rfl
  rw [hpre, ← map_measureReal_apply_of_aemeasurable hlaw.aemeasurable hset, hlaw.map_eq,
    absStudentLaw, map_measureReal_apply (by fun_prop) measurableSet_Iic]
  refine measureReal_congr ?_
  filter_upwards [ae_standardError_pos (I := Fin R) (by simpa using hR)] with z hz
  change |mean z| ≤ c * standardError z ↔ |studentRatio z| ≤ c
  rw [studentRatio, abs_div, abs_of_pos hz, div_le_iff₀ hz]

/-- **Exact intervals for normal replicates.** Let `R ≥ 2` replicates be independent and normal
with the mean `θ` and the variance `v > 0`. Then the interval of the code at the confidence level
`ℓ`, with `0 < ℓ < 1`, contains `θ` with the probability `ℓ`. -/
theorem measureReal_interval_of_normal {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} {R : ℕ}
    (hR : 2 ≤ R) {a : Fin R → Ω → ℝ} (hind : iIndepFun a μ) {θ : ℝ} {v : ℝ≥0} (hv : v ≠ 0)
    (ha : ∀ r, HasLaw (a r) (gaussianReal θ v) μ) {ℓ : ℝ} (h0 : 0 < ℓ) (h1 : ℓ < 1) :
    μ.real {ω | |mean (fun r => a r ω) - θ| ≤
      studentMultiplier ℓ R * standardError fun r => a r ω} = ℓ := by
  have := nullSingletonClass_absStudentLaw hR
  rw [measureReal_abs_sub_le_of_normal hR hind hv ha, studentMultiplier, real_Iic_lawQuantile h0 h1]

theorem map_abs_real_Iic (c : ℝ) :
    ((gaussianReal 0 1).map fun z => |z|).real (Iic c) = (gaussianReal 0 1).real {z | |z| ≤ c} :=
  map_measureReal_apply (by fun_prop) measurableSet_Iic

instance : NullSingletonClass ((gaussianReal 0 1).map fun z => |z|) := ⟨fun c => by
  rw [Measure.map_apply (by fun_prop) (measurableSet_singleton c)]
  exact measure_abs_eq_zero one_ne_zero 0 c⟩

/-- For `0 < ℓ < 1`, a standard normal variable `Z` satisfies `|Z| ≤ normalMultiplier ℓ` with the
probability `ℓ`. -/
theorem measureReal_abs_le_normalMultiplier {ℓ : ℝ} (h0 : 0 < ℓ) (h1 : ℓ < 1) :
    (gaussianReal 0 1).real {z | |z| ≤ normalMultiplier ℓ} = ℓ := by
  rw [← map_abs_real_Iic, normalMultiplier, real_Iic_lawQuantile h0 h1]

theorem lt_measureReal_abs_le {ℓ : ℝ} (h0 : 0 < ℓ) (h1 : ℓ < 1) {c : ℝ}
    (hc : normalMultiplier ℓ < c) : ℓ < (gaussianReal 0 1).real {z | |z| ≤ c} := by
  set q := normalMultiplier ℓ
  have hq : (gaussianReal 0 1).real {z | |z| ≤ q} = ℓ := measureReal_abs_le_normalMultiplier h0 h1
  have hq0 : 0 ≤ q := by
    by_contra! h
    have he : {z : ℝ | |z| ≤ q} = ∅ :=
      eq_empty_of_forall_notMem fun z hz => (h.trans_le (abs_nonneg z)).not_ge hz
    rw [he, measureReal_empty] at hq
    exact h0.ne hq
  have hpos : 0 < (gaussianReal 0 1).real (Ioo q c) := by
    have := (gaussianReal_absolutelyContinuous' 0 one_ne_zero).isOpenPosMeasure
    exact ENNReal.toReal_pos ((Measure.measure_Ioo_pos _).2 hc).ne' (measure_ne_top _ _)
  rw [← hq]
  refine (lt_add_of_pos_right _ hpos).trans_le ?_
  have hdisj : Disjoint {z : ℝ | |z| ≤ q} (Ioo q c) := disjoint_left.2 fun z hz hz' =>
    (le_abs_self z).not_gt (lt_of_le_of_lt hz hz'.1)
  rw [← measureReal_union hdisj measurableSet_Ioo]
  refine measureReal_mono (union_subset (fun z hz => hz.trans hc.le) fun z hz => ?_)
  rw [mem_ofPred_eq, abs_of_nonneg (hq0.trans hz.1.le)]
  exact hz.2.le

/-- **The multiplier as a quantile of `T`.** Let `R ≥ 2` and `0 < ℓ < 1`, and let `T` be the ratio
of the mean to the standard error of `R` independent standard normal values. Then `T` is at most
the multiplier with the probability `(1 + ℓ) / 2`, the level at which the code takes the quantile
of Student's t. -/
theorem measureReal_studentRatio_le {ℓ : ℝ} (h0 : 0 < ℓ) (h1 : ℓ < 1) {R : ℕ} (hR : 2 ≤ R) :
    (normalReplicates (Fin R)).real {z | studentRatio z ≤ studentMultiplier ℓ R} =
      (1 + ℓ) / 2 := by
  have : Nonempty (Fin R) := ⟨⟨0, by omega⟩⟩
  have := nullSingletonClass_absStudentLaw hR
  set t := studentMultiplier ℓ R
  set ν := normalReplicates (Fin R)
  have hm : Measurable (studentRatio : (Fin R → ℝ) → ℝ) := measurable_studentRatio
  have habs : ν.real {z | |studentRatio z| ≤ t} = ℓ := by
    have h := real_Iic_lawQuantile (ν := absStudentLaw R) h0 h1
    rwa [absStudentLaw, map_measureReal_apply (by fun_prop) measurableSet_Iic] at h
  have hodd : ∀ z : Fin R → ℝ, studentRatio (-z) = -studentRatio z := fun z => by
    have h : -z = fun r => 0 + -1 * z r := by ext r; simp
    rw [studentRatio, h, mean_affine, standardError_affine, studentRatio]
    simp [neg_div]
  have hneg : ν.map (fun z => -z) = ν := by
    change (Measure.pi _).map _ = Measure.pi _
    refine (Measure.pi_map_pi (f := fun _ x => -x) fun _ => by fun_prop).trans ?_
    simp [gaussianReal_map_neg]
  have hsymm : ν.real {z | -t ≤ studentRatio z} = ν.real {z | studentRatio z ≤ t} := by
    conv_rhs => rw [← hneg, map_measureReal_apply (by fun_prop)
      (measurableSet_le hm measurable_const)]
    simp only [preimage, mem_ofPred_eq, hodd, neg_le]
  have ht : 0 ≤ t := by
    obtain ⟨z, hz⟩ := nonempty_of_measureReal_ne_zero (μ := ν) (by rw [habs]; exact h0.ne')
    exact (abs_nonneg _).trans hz
  -- `T ≤ t` or `-t ≤ T` always holds, and both hold when `|T| ≤ t`
  have h := measureReal_union_add_inter (μ := ν) (s := {z | studentRatio z ≤ t})
    (measurableSet_le measurable_const hm : MeasurableSet {z | -t ≤ studentRatio z})
  have hunion : {z : Fin R → ℝ | studentRatio z ≤ t} ∪ {z | -t ≤ studentRatio z} = univ :=
    eq_univ_of_forall fun z => (le_total (studentRatio z) t).imp id fun h => by
      change -t ≤ studentRatio z; linarith
  have hinter : {z : Fin R → ℝ | studentRatio z ≤ t} ∩ {z | -t ≤ studentRatio z} =
      {z | |studentRatio z| ≤ t} := by
    ext z; simp [abs_le, and_comm]
  rw [hunion, hinter, habs, probReal_univ, hsymm] at h
  linarith

/-- **An example that meets the conditions.** For every mean `θ` and every variance `v > 0` there
is a sequence of independent replicates with this normal law. They are identically distributed,
with the mean `θ` and a finite and positive variance, as the results on the coverage ask. -/
theorem exists_normal_replicates (θ : ℝ) {v : ℝ≥0} (hv : v ≠ 0) :
    ∃ P : Measure (ℕ → ℝ), iIndepFun (fun r ω => ω r) P ∧
      (∀ r, HasLaw (fun ω : ℕ → ℝ => ω r) (gaussianReal θ v) P) ∧
      (∀ r, IdentDistrib (fun ω : ℕ → ℝ => ω r) (fun ω => ω 0) P P) ∧
      ∫ ω, ω 0 ∂P = θ ∧ Var[fun ω => ω 0; P] ≠ 0 := by
  have hlaw : ∀ r, HasLaw (fun ω : ℕ → ℝ => ω r) (gaussianReal θ v)
      (Measure.infinitePi fun _ => gaussianReal θ v) := fun r =>
    ⟨(measurable_pi_apply r).aemeasurable, Measure.infinitePi_map_eval _ r⟩
  refine ⟨_, iIndepFun_infinitePi (X := fun _ x => x) fun _ => measurable_id, hlaw,
    fun r => (hlaw r).identDistrib (hlaw 0), ?_, ?_⟩
  · rw [(hlaw 0).integral_eq, integral_id_gaussianReal]
  · rw [(hlaw 0).variance_eq, variance_id_gaussianReal]
    exact_mod_cast hv

/-- **The multiplier of the code in the limit.** As the number of replicates grows, the multiplier
at the confidence level `ℓ`, with `0 < ℓ < 1`, converges to the multiplier of the normal
distribution. The proof applies `tendsto_coverage_sampleMean` to normal replicates. -/
theorem tendsto_studentMultiplier {ℓ : ℝ} (h0 : 0 < ℓ) (h1 : ℓ < 1) :
    Tendsto (studentMultiplier ℓ) atTop (𝓝 (normalMultiplier ℓ)) := by
  refine tendsto_lawQuantile (.of_forall fun R => inferInstance) (fun c => ?_) h0 h1 fun c hc => ?_
  swap
  · rw [map_abs_real_Iic]
    exact lt_measureReal_abs_le h0 h1 hc
  obtain ⟨P, hind, hlaw, hident, hmean, hvar⟩ := exists_normal_replicates 0 one_ne_zero
  have := hind.isProbabilityMeasure
  have h := tendsto_coverage_sampleMean hind hident hvar hmean (tendsto_const_nhds (x := c))
  rw [map_abs_real_Iic]
  refine h.congr' ?_
  filter_upwards [eventually_ge_atTop 2] with R hR
  exact measureReal_abs_sub_le_of_normal hR (hind.precomp Fin.val_injective) one_ne_zero
    (fun r => hlaw r) c

/-- **The interval of the code reaches its confidence level.** Let the replicates be independent
and identically distributed with the mean `θ` and a finite and positive variance. Then the
probability that the interval of the first `R` replicates at the confidence level `ℓ`, with
`0 < ℓ < 1`, contains `θ` converges to `ℓ` as `R` grows. In Mathlib the variance of a variable
without a finite second moment is 0, so the condition `Var[a 0; μ] ≠ 0` says that the variance is
finite and positive. -/
theorem tendsto_coverage_studentMultiplier {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω}
    {a : ℕ → Ω → ℝ} (hind : iIndepFun a μ) (hident : ∀ r, IdentDistrib (a r) (a 0) μ μ)
    (hv : Var[a 0; μ] ≠ 0) {θ : ℝ} (hθ : ∫ ω, a 0 ω ∂μ = θ) {ℓ : ℝ} (h0 : 0 < ℓ) (h1 : ℓ < 1) :
    Tendsto (fun R => μ.real {ω | |mean (firstReplicates a R ω) - θ| ≤
      studentMultiplier ℓ R * standardError (firstReplicates a R ω)}) atTop (𝓝 ℓ) := by
  have := hind.isProbabilityMeasure
  have h := tendsto_coverage_sampleMean hind hident hv hθ (tendsto_studentMultiplier h0 h1)
  rwa [measureReal_abs_le_normalMultiplier h0 h1] at h

end Telescopic
