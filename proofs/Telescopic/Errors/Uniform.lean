import Telescopic.Errors.LawQuantile
import Telescopic.Errors.Mean

/-!
# A Glivenko-Cantelli theorem for signed measures

Each replicate stores finitely many atoms with weights of both signs, a signed measure on the line.
This file proves that the average of the distribution functions of independent replicates converges
uniformly to its mean, with probability 1. The mean total of the absolute weights has to be finite.
The number of atoms can differ between replicates and has no bound.

The first theorem treats random finite measures without signs. The second applies it to the positive
and to the negative weights of the atoms.

The file gives no rate of convergence.

Code: `src/telescopic/measure.py`; the cumulative weights in `weighted_quantile` of
`src/telescopic/estimators.py`.
-/

namespace Telescopic

open MeasureTheory ProbabilityTheory Filter Set
open scoped ENNReal NNReal Topology

section Deterministic

-- For every `c > 0`, a finite measure on the line has a level point `t`: at most `c` lies below `t`
-- and at least `c` at or below `t`. If there is none, the total is at most `c`.
private theorem exists_level (ν : Measure ℝ) [IsFiniteMeasure ν] {c : ℝ} (hc : 0 < c) :
    ν.real univ ≤ c ∨ ∃ t, ν.real (Iio t) ≤ c ∧ c ≤ ν.real (Iic t) := by
  refine (le_or_gt (ν.real univ) c).imp id fun h => ?_
  have hM := hc.trans h
  have : NeZero ν := ⟨fun h0 => by simp [h0] at hM⟩
  have hr : ∀ s, ((ν univ)⁻¹ • ν).real s = ν.real s / ν.real univ := fun s => by
    rw [measureReal_ennreal_smul_apply, ENNReal.toReal_inv, div_eq_inv_mul]
    rfl
  have h1 := real_Iio_lawQuantile_le (ν := (ν univ)⁻¹ • ν) (div_pos hc hM)
  have h2 := le_real_Iic_lawQuantile (ν := (ν univ)⁻¹ • ν) ((div_lt_one hM).2 h)
  rw [hr, div_le_div_iff_of_pos_right hM] at h1 h2
  exact ⟨_, h1, h2⟩

theorem exists_finset_uniform (ν : Measure ℝ) [IsFiniteMeasure ν] {ε : ℝ} (hε : 0 < ε) :
    ∃ A : Finset (Set ℝ), (∀ s ∈ A, MeasurableSet s) ∧ ∀ ν' : Measure ℝ, IsFiniteMeasure ν' →
      (∀ s ∈ A, |ν'.real s - ν.real s| ≤ ε) → ∀ x, |ν'.real (Iic x) - ν.real (Iic x)| ≤ 2 * ε := by
  classical
  have hlevel : ∀ j : ℕ, ∃ t, ν.real univ ≤ (j + 1) * ε ∨
      (ν.real (Iio t) ≤ (j + 1) * ε ∧ (j + 1) * ε ≤ ν.real (Iic t)) := fun j => by
    rcases exists_level ν (show 0 < (j + 1) * ε by positivity) with h | ⟨t, h⟩
    exacts [⟨0, .inl h⟩, ⟨t, .inr h⟩]
  choose t ht using hlevel
  obtain ⟨N, hN⟩ := exists_nat_gt (ν.real univ / ε)
  rw [div_lt_iff₀ hε] at hN
  refine ⟨insert univ ((Finset.range (N + 1)).image (fun j => Iic (t j)) ∪
    (Finset.range (N + 1)).image fun j => Iio (t j)), ?_, fun ν' _ hA x => ?_⟩
  · simp only [Finset.mem_insert, Finset.mem_union, Finset.mem_image]
    rintro s (rfl | ⟨j, -, rfl⟩ | ⟨j, -, rfl⟩)
    exacts [.univ, measurableSet_Iic, measurableSet_Iio]
  have huniv := abs_le.1 (hA univ (by simp))
  have hIic : ∀ j ≤ N, |ν'.real (Iic (t j)) - ν.real (Iic (t j))| ≤ ε := fun j hj =>
    hA _ (Finset.mem_insert_of_mem (Finset.mem_union_left _
      (Finset.mem_image_of_mem _ (Finset.mem_range.2 (by omega)))))
  have hIio : ∀ j ≤ N, |ν'.real (Iio (t j)) - ν.real (Iio (t j))| ≤ ε := fun j hj =>
    hA _ (Finset.mem_insert_of_mem (Finset.mem_union_right _
      (Finset.mem_image_of_mem _ (Finset.mem_range.2 (by omega)))))
  have hxle : ν.real (Iic x) ≤ ν.real univ := measureReal_mono (subset_univ _)
  have hx0 := measureReal_nonneg (μ := ν) (s := Iic x)
  have hx0' := measureReal_nonneg (μ := ν') (s := Iic x)
  have hjN : ∀ j : ℕ, j * ε ≤ ν.real (Iic x) → j ≤ N := fun j hj => by
    have : (j : ℝ) * ε < N * ε := by linarith
    exact_mod_cast (lt_of_mul_lt_mul_right this hε.le).le
  rw [abs_le]
  constructor
  · -- the level just below `ν (Iic x)` lies at or below `x`
    obtain ⟨j, hj⟩ : ∃ j : ℕ, j = ⌈ν.real (Iic x) / ε⌉₊ := ⟨_, rfl⟩
    have hj1 : ν.real (Iic x) ≤ j * ε := (div_le_iff₀ hε).1 (hj ▸ Nat.le_ceil _)
    match j with
    | 0 => norm_num at hj1; linarith
    | 1 => norm_num at hj1; linarith
    | i + 2 =>
      have hj2 : (i + 1) * ε < ν.real (Iic x) := by
        rw [← lt_div_iff₀ hε]
        exact_mod_cast Nat.lt_ceil.1 (show i + 1 < ⌈ν.real (Iic x) / ε⌉₊ by omega)
      have hi : i ≤ N := hjN i (by nlinarith)
      push_cast at hj1
      have h2 := abs_le.1 (hIic i hi)
      rcases ht i with h | ⟨h, h'⟩
      · linarith
      · have hle : t i ≤ x := by
          by_contra! hlt
          have := measureReal_mono (μ := ν) (Iic_subset_Iio.2 hlt)
          linarith
        have := measureReal_mono (μ := ν') (Iic_subset_Iic.2 hle)
        linarith
  · -- the level just above `ν (Iic x)` lies above `x`
    obtain ⟨j, hj⟩ : ∃ j : ℕ, j = ⌊ν.real (Iic x) / ε⌋₊ := ⟨_, rfl⟩
    have hj1 : j * ε ≤ ν.real (Iic x) :=
      (le_div_iff₀ hε).1 (hj ▸ Nat.floor_le (by positivity))
    have hj2 : ν.real (Iic x) < (j + 1) * ε :=
      (div_lt_iff₀ hε).1 (hj ▸ Nat.lt_floor_add_one _)
    have h2 := abs_le.1 (hIio j (hjN j hj1))
    rcases ht j with h | ⟨h, h'⟩
    · have := measureReal_mono (μ := ν') (subset_univ (Iic x))
      linarith
    · have hlt : x < t j := by
        by_contra! hle
        have := measureReal_mono (μ := ν) (Iic_subset_Iic.2 hle)
        linarith
      have := measureReal_mono (μ := ν') (Iic_subset_Iio.2 hlt)
      linarith

end Deterministic

variable {Ω S : Type*} [MeasurableSpace Ω] [MeasurableSpace S] {μ : Measure Ω}

private theorem measureReal_sum {κ : Type*} (I : Finset κ) (m : κ → Measure ℝ)
    [∀ i, IsFiniteMeasure (m i)] (A : Set ℝ) :
    (∑ i ∈ I, m i).real A = ∑ i ∈ I, (m i).real A := by
  simp only [measureReal_def, sum_apply]
  exact ENNReal.toReal_sum fun i _ => measure_ne_top _ _

/-- **Uniform convergence for random measures on the line.** Let `ξ 0, ξ 1, ...` be pairwise
independent with the same law, and let `ν` turn each of them into a finite measure on the line, in a
measurable way. Let the total mass of `ν (ξ 0)` have a finite mean. Then, with probability 1, the
average over `r < R` of the distribution functions of `ν (ξ r)` converges as `R → ∞` to its mean,
uniformly over the line. No distribution function has to be continuous.

Proof: the strong law of large numbers holds at the same time for countably many sets. For each
`ε > 0` finitely many half-lines and the whole line control the distribution function at all points
up to `2 ε`, since every distribution function is non-decreasing. -/
theorem ae_tendstoUniformly_measure {ν : S → Measure ℝ} (hν : Measurable ν)
    [∀ a, IsFiniteMeasure (ν a)] {ξ : ℕ → Ω → S}
    (hindep : Pairwise fun i j => IndepFun (ξ i) (ξ j) μ)
    (hident : ∀ r, IdentDistrib (ξ r) (ξ 0) μ μ)
    (hint : Integrable (fun ω => (ν (ξ 0 ω)).real univ) μ) :
    ∀ᵐ ω ∂μ, TendstoUniformly
      (fun (R : ℕ) t => (∑ r ∈ Finset.range R, (ν (ξ r ω)).real (Iic t)) / R)
      (fun t => ∫ ω, (ν (ξ 0 ω)).real (Iic t) ∂μ) atTop := by
  have hν0 : AEMeasurable (fun ω => ν (ξ 0 ω)) μ := hν.comp_aemeasurable (hident 0).aemeasurable_fst
  have hcoe : ∀ {s : Set ℝ}, MeasurableSet s → Measurable fun a => (ν a).real s := fun hs =>
    ((Measure.measurable_coe hs).comp hν).ennreal_toReal
  have hints : ∀ {s : Set ℝ}, MeasurableSet s → Integrable (fun ω => (ν (ξ 0 ω)).real s) μ :=
    fun hs => hint.mono' ((hcoe hs).comp_aemeasurable
      (hident 0).aemeasurable_fst).aestronglyMeasurable
        (ae_of_all _ fun ω => by
          rw [Real.norm_of_nonneg measureReal_nonneg]; exact measureReal_mono (subset_univ _))
  -- the mean measure
  set m : Measure ℝ := μ.bind fun ω => ν (ξ 0 ω) with hm
  have hm_apply : ∀ {s : Set ℝ}, MeasurableSet s →
      m s = ENNReal.ofReal (∫ ω, (ν (ξ 0 ω)).real s ∂μ) := fun hs => by
    rw [hm, Measure.bind_apply hs hν0,
      ofReal_integral_eq_lintegral_ofReal (hints hs) (ae_of_all _ fun _ => measureReal_nonneg)]
    exact lintegral_congr fun ω => (ofReal_measureReal (measure_ne_top _ _)).symm
  have hm_real : ∀ {s : Set ℝ}, MeasurableSet s → m.real s = ∫ ω, (ν (ξ 0 ω)).real s ∂μ :=
    fun hs => by
      rw [measureReal_def, hm_apply hs,
        ENNReal.toReal_ofReal (integral_nonneg fun _ => measureReal_nonneg)]
  have : IsFiniteMeasure m := ⟨by rw [hm_apply .univ]; exact ENNReal.ofReal_lt_top⟩
  choose A hA hAunif using fun k : ℕ =>
    exists_finset_uniform m (show (0 : ℝ) < 1 / (k + 1) by positivity)
  have hlln : ∀ᵐ ω ∂μ, ∀ k, ∀ s ∈ A k, Tendsto
      (fun R : ℕ => (∑ r ∈ Finset.range R, (ν (ξ r ω)).real s) / R) atTop (𝓝 (m.real s)) := by
    refine ae_all_iff.2 fun k => (ae_ball_iff (A k).countable_toSet).2 fun s hs => ?_
    have hs' := hA k s hs
    rw [hm_real hs']
    exact ae_tendsto_average hindep hident (g := fun a => (ν a).real s) (hcoe hs') (hints hs')
  filter_upwards [hlln] with ω hω
  rw [Metric.tendstoUniformly_iff]
  intro ε hε
  obtain ⟨k, hk⟩ := exists_nat_one_div_lt (half_pos hε)
  have hev : ∀ᶠ R : ℕ in atTop, ∀ s ∈ A k,
      |(∑ r ∈ Finset.range R, (ν (ξ r ω)).real s) / R - m.real s| ≤ 1 / (k + 1) :=
    (Finset.eventually_all (A k)).2 fun s hs =>
      ((Metric.tendsto_nhds.1 (hω k s hs)) _ (by positivity)).mono fun R hR =>
        (Real.dist_eq _ _ ▸ hR).le
  filter_upwards [hev] with R hR t
  have hreal : ∀ s, ((R : ℝ≥0)⁻¹ • ∑ r ∈ Finset.range R, ν (ξ r ω)).real s =
      (∑ r ∈ Finset.range R, (ν (ξ r ω)).real s) / R := fun s => by
    rw [measureReal_nnreal_smul_apply, measureReal_sum, div_eq_inv_mul]
    simp
  have := hAunif k ((R : ℝ≥0)⁻¹ • ∑ r ∈ Finset.range R, ν (ξ r ω)) inferInstance
    (fun s hs => by rw [hreal]; exact hR s hs) t
  rw [hreal, hm_real measurableSet_Iic] at this
  rw [dist_comm, Real.dist_eq]
  linarith

section Atoms

variable {ι : Type*}

/-- The distribution function of a signed measure with finitely many atoms: the sum of the weights
`w i` of the atoms `i` in `s` whose value `x i` is at most `t`. It can decrease in `t`. -/
noncomputable def signedCdf (s : Finset ι) (x w : ι → ℝ) (t : ℝ) : ℝ :=
  ∑ i ∈ s with x i ≤ t, w i

private noncomputable def atomMeasure (s : Finset ι) (x w : ι → ℝ) : Measure ℝ :=
  ∑ i ∈ s, ENNReal.ofReal (w i) • Measure.dirac (x i)

private instance (s : Finset ι) (x w : ι → ℝ) : IsFiniteMeasure (atomMeasure s x w) := by
  have : ∀ i, IsFiniteMeasure (ENNReal.ofReal (w i) • Measure.dirac (x i)) := fun i =>
    Measure.smul_finite _ ENNReal.ofReal_ne_top
  unfold atomMeasure
  infer_instance

open Classical in
private theorem atomMeasure_real (s : Finset ι) (x w : ι → ℝ) {A : Set ℝ} (hA : MeasurableSet A) :
    (atomMeasure s x w).real A = ∑ i ∈ s with x i ∈ A, max (w i) 0 := by
  have : ∀ i, IsFiniteMeasure (ENNReal.ofReal (w i) • Measure.dirac (x i)) := fun i =>
    Measure.smul_finite _ ENNReal.ofReal_ne_top
  rw [atomMeasure, measureReal_sum, Finset.sum_filter]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [measureReal_ennreal_smul_apply, measureReal_def, Measure.dirac_apply' _ hA,
    ENNReal.toReal_ofReal']
  split_ifs with h <;> simp [h]

private theorem measurable_atomMeasure [Countable ι] {s : S → Finset ι} {x w : S → ι → ℝ}
    (hs : ∀ i, MeasurableSet {a | i ∈ s a}) (hx : ∀ i, Measurable fun a => x a i)
    (hw : ∀ i, Measurable fun a => w a i) :
    Measurable fun a => atomMeasure (s a) (x a) (w a) := by
  classical
  refine Measure.measurable_of_measurable_coe _ fun A hA => ?_
  have : (fun a => atomMeasure (s a) (x a) (w a) A) = fun a => ∑' i, {a | i ∈ s a}.indicator
      (fun a => ENNReal.ofReal (w a i) * A.indicator 1 (x a i)) a := by
    ext a
    rw [atomMeasure, sum_apply, _root_.sum_eq_tsum_indicator]
    refine tsum_congr fun i => ?_
    simp [Set.indicator_apply, Measure.dirac_apply' _ hA]
  rw [this]
  exact Measurable.tsum fun i => Measurable.indicator
    (((hw i).ennreal_ofReal).mul ((measurable_one.indicator hA).comp (hx i))) (hs i)

/-- **The pooled distribution function converges uniformly.** Replicate `r` is a function of a
random element `ξ r`, such as its two paths. It gives a finite set `s` of atoms from a countable
index set, with the values `x i` on the line and the signed weights `w i`. The atoms, and their
number, are random. The theorem assumes:

* the `ξ r` are pairwise independent and have the same law,
* the events `i ∈ s`, the values and the weights are measurable functions of `ξ r`,
* the total absolute weight `∑ i ∈ s, |w i|` has a finite mean,
* the distribution function of one replicate at `t` has the mean `F t`, for every `t`.

Then, with probability 1, the average of the distribution functions of the first `R` replicates
converges to `F` uniformly over the line as `R → ∞`. `F` need not be continuous.

Proof: the distribution function of the positive weights and that of the negative weights each
converge uniformly to their means, and `F` is the difference of these means. -/
theorem ae_tendstoUniformly_signedCdf [Countable ι] {s : S → Finset ι} {x w : S → ι → ℝ}
    (hs : ∀ i, MeasurableSet {a | i ∈ s a}) (hx : ∀ i, Measurable fun a => x a i)
    (hw : ∀ i, Measurable fun a => w a i) {ξ : ℕ → Ω → S}
    (hindep : Pairwise fun i j => IndepFun (ξ i) (ξ j) μ)
    (hident : ∀ r, IdentDistrib (ξ r) (ξ 0) μ μ)
    (hV : Integrable (fun ω => ∑ i ∈ s (ξ 0 ω), |w (ξ 0 ω) i|) μ) {F : ℝ → ℝ}
    (hF : ∀ t, ∫ ω, signedCdf (s (ξ 0 ω)) (x (ξ 0 ω)) (w (ξ 0 ω)) t ∂μ = F t) :
    ∀ᵐ ω ∂μ, TendstoUniformly (fun (R : ℕ) t =>
      (∑ r ∈ Finset.range R, signedCdf (s (ξ r ω)) (x (ξ r ω)) (w (ξ r ω)) t) / R) F atTop := by
  let G : (S → ι → ℝ) → S → ℝ → ℝ := fun v a t => (atomMeasure (s a) (x a) (v a)).real (Iic t)
  have key : ∀ v : S → ι → ℝ, (∀ i, Measurable fun a => v a i) → (∀ a i, |v a i| = |w a i|) →
      (∀ t, Integrable (fun ω => G v (ξ 0 ω) t) μ) ∧ ∀ᵐ ω ∂μ, TendstoUniformly
        (fun (R : ℕ) t => (∑ r ∈ Finset.range R, G v (ξ r ω) t) / R)
        (fun t => ∫ ω, G v (ξ 0 ω) t ∂μ) atTop := fun v hv hvw => by
    have hmeas := measurable_atomMeasure hs hx hv
    have hint : ∀ A, MeasurableSet A → Integrable
        (fun ω => (atomMeasure (s (ξ 0 ω)) (x (ξ 0 ω)) (v (ξ 0 ω))).real A) μ := fun A hA => by
      refine hV.mono' (((Measure.measurable_coe hA).comp hmeas).ennreal_toReal.comp_aemeasurable
        (hident 0).aemeasurable_fst).aestronglyMeasurable (ae_of_all _ fun ω => ?_)
      classical
      rw [Real.norm_of_nonneg measureReal_nonneg, atomMeasure_real _ _ _ hA]
      refine (Finset.sum_le_sum_of_subset_of_nonneg (Finset.filter_subset _ _)
        fun i _ _ => le_max_right _ _).trans (Finset.sum_le_sum fun i _ => ?_)
      exact max_le ((le_abs_self _).trans (hvw _ i).le) (abs_nonneg _)
    exact ⟨fun t => hint _ measurableSet_Iic,
      ae_tendstoUniformly_measure hmeas hindep hident (hint _ .univ)⟩
  obtain ⟨hp, hp'⟩ := key w hw fun _ _ => rfl
  obtain ⟨hn, hn'⟩ := key (fun a i => -w a i) (fun i => (hw i).neg) fun _ _ => abs_neg _
  have hsplit : ∀ a t, signedCdf (s a) (x a) (w a) t = G w a t - G (fun a i => -w a i) a t :=
      fun a t => by
    simp only [G]
    rw [atomMeasure_real _ _ _ measurableSet_Iic, atomMeasure_real _ _ _ measurableSet_Iic,
      ← Finset.sum_sub_distrib, signedCdf]
    refine Finset.sum_congr (by simp) fun i _ => ?_
    rcases le_total (w a i) 0 with h | h
    · rw [max_eq_right h, max_eq_left (by linarith)]; ring
    · rw [max_eq_left h, max_eq_right (by linarith)]; ring
  have hF' : F = (fun t => ∫ ω, G w (ξ 0 ω) t ∂μ) -
      fun t => ∫ ω, G (fun a i => -w a i) (ξ 0 ω) t ∂μ := by
    ext t
    rw [Pi.sub_apply, ← integral_sub (hp t) (hn t), ← hF t]
    simp_rw [hsplit]
  filter_upwards [hp', hn'] with ω h1 h2
  rw [hF']
  convert h1.sub h2 using 1
  ext R t
  simp only [Pi.sub_apply, hsplit, Finset.sum_sub_distrib, sub_div]

end Atoms

end Telescopic
