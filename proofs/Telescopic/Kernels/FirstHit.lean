import Mathlib.Probability.ProductMeasure

/-!
# Rejection sampling

Independent draws are made from a law until one lies in a given set. This file gives the law of the
draw that is kept, and the mean and the second moment of the number of draws. The rejection coupling
runs such a loop.

Code: the loop of `_maximal_row` in `src/telescopic/couplings.py`.
-/

namespace Telescopic

open MeasureTheory Set
open scoped ENNReal NNReal

variable {M : Type*}

/-- The index of the first draw that lies in `G`. It is 0 when no draw does. -/
noncomputable def firstHit (G : Set M) (ω : ℕ → M) : ℕ := sInf {n | ω n ∈ G}

theorem hit_mem {G : Set M} {ω : ℕ → M} (h : ∃ n, ω n ∈ G) : ω (firstHit G ω) ∈ G :=
  Nat.sInf_mem (s := {n | ω n ∈ G}) h

theorem le_firstHit_iff {G : Set M} {ω : ℕ → M} (h : ∃ n, ω n ∈ G) (n : ℕ) :
    n ≤ firstHit G ω ↔ ∀ i < n, ω i ∉ G :=
  ⟨fun hn _ hi => Nat.notMem_of_lt_sInf (hi.trans_le hn),
    fun hn => not_lt.1 fun hlt => hn _ hlt (hit_mem h)⟩

theorem firstHit_eq_iff {G : Set M} {ω : ℕ → M} (h : ∃ n, ω n ∈ G) (n : ℕ) :
    firstHit G ω = n ↔ (∀ i < n, ω i ∉ G) ∧ ω n ∈ G := by
  rw [← le_firstHit_iff h]
  exact ⟨by rintro rfl; exact ⟨le_rfl, hit_mem h⟩, fun hn => (Nat.sInf_le hn.2).antisymm hn.1⟩

variable [MeasurableSpace M]

/-- The law of a sequence of independent draws from `ν`. -/
noncomputable abbrev iid (ν : Measure M) : Measure (ℕ → M) := Measure.infinitePi fun _ => ν

@[fun_prop]
theorem measurable_firstHit {G : Set M} (hG : MeasurableSet G) : Measurable (firstHit G) := by
  classical
  have hp (ω : ℕ → M) : ∃ n, ω n ∈ G ∨ ∀ i, ω i ∉ G := by
    by_cases h : ∃ n, ω n ∈ G
    exacts [h.imp fun _ => .inl, ⟨0, .inr (by simpa using h)⟩]
  have : firstHit G = fun ω => Nat.find (hp ω) := by
    ext ω
    rw [eq_comm, Nat.find_eq_iff]
    by_cases h : ∃ n, ω n ∈ G
    · exact ⟨.inl (hit_mem h), fun m hm => by
        simpa [(le_firstHit_iff h _).1 le_rfl m hm] using h⟩
    · have h' : ∀ i, ω i ∉ G := by simpa using h
      simp [firstHit, h']
  rw [this]
  exact measurable_find hp fun n => by measurability

theorem measurable_hit {G : Set M} (hG : MeasurableSet G) :
    Measurable fun ω : ℕ → M => ω (firstHit G ω) :=
  measurable_from_prod_countable_right (f := fun z : ℕ × (ℕ → M) => z.2 z.1)
    (fun n => by dsimp only; fun_prop) |>.comp ((measurable_firstHit hG).prodMk measurable_id)

variable {ν : Measure M} [IsProbabilityMeasure ν] {G : Set M}

theorem iid_misses (hG : MeasurableSet G) {A : Set M} (hA : MeasurableSet A) (n : ℕ) :
    iid ν {ω | (∀ i < n, ω i ∉ G) ∧ ω n ∈ A} = (1 - ν G) ^ n * ν A := by
  have : {ω : ℕ → M | (∀ i < n, ω i ∉ G) ∧ ω n ∈ A} =
      (Finset.range (n + 1) : Set ℕ).pi fun i => if i < n then Gᶜ else A := by
    ext ω
    simp only [mem_ofPred_eq, mem_pi, Finset.coe_range, mem_Iio, Nat.forall_lt_succ_right,
      lt_irrefl, ite_false]
    exact and_congr_left' (forall₂_congr fun i hi => by simp [hi])
  rw [this, Measure.infinitePi_pi _ (by intro i _; split_ifs; exacts [hG.compl, hA]),
    Finset.prod_range_succ, Finset.prod_congr rfl (g := fun _ => 1 - ν G)]
  · simp
  · intro i hi
    rw [ite_eq_left (by simpa using hi), prob_compl_eq_one_sub hG]

theorem iid_forall_notMem (hG : MeasurableSet G) (n : ℕ) :
    iid ν {ω | ∀ i < n, ω i ∉ G} = (1 - ν G) ^ n := by
  simpa using iid_misses (ν := ν) hG MeasurableSet.univ n

/-- When `ν` gives `G` positive probability, almost surely some draw lies in `G`. -/
theorem ae_exists_mem (hG : MeasurableSet G) (h : ν G ≠ 0) : ∀ᵐ ω ∂iid ν, ∃ n, ω n ∈ G := by
  have hlt : 1 - ν G < 1 := ENNReal.sub_lt_self (by simp) (by simp) h
  refine le_antisymm (ge_of_tendsto' (ENNReal.tendsto_pow_atTop_nhds_zero_of_lt_one hlt)
    fun n => ?_) zero_le
  rw [← iid_forall_notMem hG]
  exact measure_mono fun ω hω i _ hi => hω ⟨i, hi⟩

/-- When `ν` gives `G` positive probability, at least `n` draws miss `G` before the first hit with
probability `(1 - ν G) ^ n`. -/
theorem iid_le_firstHit (hG : MeasurableSet G) (h : ν G ≠ 0) (n : ℕ) :
    iid ν {ω | n ≤ firstHit G ω} = (1 - ν G) ^ n := by
  rw [← iid_forall_notMem hG]
  refine measure_congr ?_
  filter_upwards [ae_exists_mem hG h] with ω hω
  exact le_firstHit_iff hω n

/-- **Rejection sampling:** when `ν` gives `G` positive probability, the first draw in `G` has the
law of `ν` conditioned on `G`. -/
theorem map_hit (hG : MeasurableSet G) (h : ν G ≠ 0) :
    (iid ν).map (fun ω => ω (firstHit G ω)) = (ν G)⁻¹ • ν.restrict G := by
  ext A hA
  rw [Measure.map_apply (measurable_hit hG) hA, smul_apply, Measure.restrict_apply hA,
    smul_eq_mul]
  calc iid ν ((fun ω => ω (firstHit G ω)) ⁻¹' A)
      = iid ν (⋃ n, {ω | (∀ i < n, ω i ∉ G) ∧ ω n ∈ A ∩ G}) := by
        refine measure_congr ?_
        filter_upwards [ae_exists_mem hG h] with ω hω
        have h₀ := (firstHit_eq_iff hω _).1 rfl
        change ω (firstHit G ω) ∈ A ↔ ω ∈ ⋃ n, _
        simp only [mem_iUnion, mem_ofPred_eq]
        refine ⟨fun hA => ⟨_, h₀.1, hA, h₀.2⟩, ?_⟩
        rintro ⟨n, h₁, h₂, h₃⟩
        rwa [(firstHit_eq_iff hω n).2 ⟨h₁, h₃⟩]
    _ = ∑' n, (1 - ν G) ^ n * ν (A ∩ G) := by
        rw [measure_iUnion ?_ fun n => by measurability]
        · exact tsum_congr fun n => iid_misses hG (hA.inter hG) n
        · exact (pairwise_disjoint_on _).2 fun m n hmn =>
            disjoint_left.2 fun ω hm hn => hn.1 m hmn hm.2.2
    _ = (ν G)⁻¹ * ν (A ∩ G) := by
        rw [ENNReal.tsum_mul_right, ENNReal.tsum_geometric,
          ENNReal.sub_sub_cancel ENNReal.one_ne_top prob_le_one]

theorem lintegral_sum_range {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) {N : Ω → ℕ}
    (hN : Measurable N) (a : ℕ → ℝ≥0∞) :
    ∫⁻ ω, ∑ i ∈ Finset.range (N ω), a i ∂μ = ∑' i, a i * μ {ω | i + 1 ≤ N ω} := by
  have hm (i : ℕ) : MeasurableSet {ω | i + 1 ≤ N ω} := measurableSet_le (by fun_prop) hN
  simp_rw [← lintegral_indicator_const (hm _)]
  rw [← lintegral_tsum fun i => (measurable_const.indicator (hm i)).aemeasurable]
  refine lintegral_congr fun ω => ?_
  rw [sum_eq_tsum_indicator]
  simp [indicator]

/-- When `ν` gives `G` positive probability, the number of draws up to and including the first hit
has mean `1 / ν G`. -/
theorem lintegral_firstHit_add_one (hG : MeasurableSet G) (h : ν G ≠ 0) :
    ∫⁻ ω, ((firstHit G ω + 1 : ℕ) : ℝ≥0∞) ∂iid ν = (ν G)⁻¹ := by
  have := lintegral_sum_range (iid ν) ((measurable_firstHit hG).add_const 1) fun _ => 1
  simp only [Finset.sum_const, Finset.card_range, nsmul_eq_mul, mul_one, one_mul,
    Nat.add_le_add_iff_right, iid_le_firstHit hG h, ENNReal.tsum_geometric] at this
  rw [this, ENNReal.sub_sub_cancel ENNReal.one_ne_top prob_le_one]

theorem tsum_odd_mul_pow {b : ℝ≥0∞} (hb : b < 1) :
    ∑' i : ℕ, ((2 * i + 1 : ℕ) : ℝ≥0∞) * b ^ (i + 1) = b * (1 + b) * (1 - b)⁻¹ ^ 2 := by
  lift b to ℝ≥0 using hb.ne_top
  have hb : b < 1 := by exact_mod_cast hb
  have hs : HasSum (fun i : ℕ => ((2 * i + 1 : ℕ) : ℝ≥0) * b ^ (i + 1))
      (b * (1 + b) * (1 - b)⁻¹ ^ 2) := by
    have hn : ‖(b : ℝ)‖ < 1 := by simpa using hb
    have hne : (1 : ℝ) - b ≠ 0 := (sub_pos.2 (by exact_mod_cast hb)).ne'
    rw [← NNReal.hasSum_coe]
    convert! ((hasSum_coe_mul_geometric_of_norm_lt_one hn).mul_left (2 * (b : ℝ))).add
      ((hasSum_geometric_of_norm_lt_one hn).mul_left (b : ℝ)) using 1
    · ext i; push_cast; ring
    · push_cast [NNReal.coe_sub hb.le]; field_simp; ring
  rw [← ENNReal.coe_one, ← ENNReal.coe_sub, ← ENNReal.coe_inv (tsub_pos_of_lt hb).ne']
  exact_mod_cast ENNReal.tsum_coe_eq hs

theorem lintegral_firstHit_sq (hG : MeasurableSet G) (h : ν G ≠ 0) :
    ∫⁻ ω, (firstHit G ω : ℝ≥0∞) ^ 2 ∂iid ν =
      (1 - ν G) * (1 + (1 - ν G)) * (ν G)⁻¹ ^ 2 := by
  have hsq (n : ℕ) : (n : ℝ≥0∞) ^ 2 = ∑ i ∈ Finset.range n, ((2 * i + 1 : ℕ) : ℝ≥0∞) := by
    induction n with
    | zero => simp
    | succ n ih => rw [Finset.sum_range_succ, ← ih]; push_cast; ring
  simp_rw [hsq, lintegral_sum_range _ (measurable_firstHit hG), iid_le_firstHit hG h]
  rw [tsum_odd_mul_pow (ENNReal.sub_lt_self (by simp) (by simp) h),
    ENNReal.sub_sub_cancel ENNReal.one_ne_top prob_le_one]

end Telescopic
