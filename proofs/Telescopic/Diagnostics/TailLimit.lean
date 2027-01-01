import Mathlib.Algebra.Order.Floor.Semifield
import Telescopic.Diagnostics.Tail
import Telescopic.Errors.Mean

/-!
# The limit of Hill's estimate at a fixed share

The `tail` warning reads the largest tenth of the meeting times, whatever their number. This file
defines Hill's estimate as the code computes it, from a sorted sample, and shows that it converges
with probability 1 as the number of independent values grows. The limit is the index of `Tail.lean`
times `s / P(T > u)`, where `s` is the share of values read and `u` the threshold of the law.
Without atoms this factor is 1.

The values may have ties, as meeting times do. The law must have one point that the share `s`
exceeds. The file gives no rate and no error for a finite number of values.

Code: `hill` in `src/telescopic/diagnostics.py`, `tail_index` in `Result._diagnostics`,
`src/telescopic/results.py`.
-/

namespace Telescopic

open MeasureTheory ProbabilityTheory Set Filter
open scoped Topology

/-! ### The estimate of the code -/

/-- The first `n` values of `x`, sorted from the largest to the smallest. -/
noncomputable def descending (x : ℕ → ℝ) (n : ℕ) : List ℝ :=
  ((List.range n).map x).mergeSort (fun a b => decide (b ≤ a))

/-- The `k + 1`-th largest of the first `n` values, which the code takes as the threshold. -/
noncomputable def hillThreshold (x : ℕ → ℝ) (n k : ℕ) : ℝ := (descending x n).getD k 0

/-- Hill's estimate from the `k` largest of the first `n` values, as the code computes it: one over
the average of the logarithms of these values divided by the threshold. Where the average is 0, the
code returns `inf` and this definition 0. The code returns `nan` where ties make the smallest value
the threshold, which this definition leaves out. -/
noncomputable def hillEstimate (x : ℕ → ℝ) (n k : ℕ) : ℝ :=
  ((((descending x n).take k).map fun y => Real.log (y / hillThreshold x n k)).sum / k)⁻¹

theorem descending_perm (x : ℕ → ℝ) (n : ℕ) : (descending x n).Perm ((List.range n).map x) :=
  List.mergeSort_perm _ _

theorem length_descending (x : ℕ → ℝ) (n : ℕ) : (descending x n).length = n := by
  simp [descending]

theorem pairwise_descending (x : ℕ → ℝ) (n : ℕ) : (descending x n).Pairwise (· ≥ ·) := by
  have := List.pairwise_mergeSort (le := fun a b : ℝ => decide (b ≤ a))
    (fun a b c hab hbc => by simp only [decide_eq_true_eq] at *; linarith)
    (fun a b => by simpa using le_total b a) ((List.range n).map x)
  exact this.imp fun h => by simpa using h

theorem sum_take_eq {x : ℕ → ℝ} {n k : ℕ} (hk : k < n) (hx : ∀ i < n, 0 < x i) :
    (((descending x n).take k).map fun y => Real.log (y / hillThreshold x n k)).sum =
      ∑ i ∈ Finset.range n, max 0 (Real.log (x i / hillThreshold x n k)) := by
  set q := hillThreshold x n k with hq
  set l := descending x n with hl
  have hlen : l.length = n := length_descending x n
  have hsort := pairwise_descending x n
  rw [← hl] at hsort
  have hkl : k < l.length := by omega
  have hqk : q = l[k] := by simp [hq, hillThreshold, ← hl, hkl]
  have hpos : ∀ y ∈ l, 0 < y := fun y hy => by
    obtain ⟨i, hi, rfl⟩ := List.mem_map.1 ((descending_perm x n).mem_iff.1 hy)
    exact hx i (List.mem_range.1 hi)
  have hq0 : 0 < q := hqk ▸ hpos _ (List.getElem_mem hkl)
  have hsum : ∑ i ∈ Finset.range n, max 0 (Real.log (x i / q)) =
      (l.map fun y => max 0 (Real.log (y / q))).sum := by
    rw [((descending_perm x n).map _).sum_eq, List.map_map]
    exact Multiset.sum_coe ((List.range n).map _)
  have hget := List.pairwise_iff_getElem.1 hsort
  rw [hsum]
  conv_rhs => rw [← List.take_append_drop k l, List.map_append, List.sum_append]
  have h1 : (l.take k).map (fun y => max 0 (Real.log (y / q))) =
      (l.take k).map fun y => Real.log (y / q) := List.map_congr_left fun y hy => by
    obtain ⟨i, hi, rfl⟩ := List.mem_take_iff_getElem.1 hy
    have : q ≤ l[i] := hqk ▸ hget i k (by omega) hkl (by omega)
    exact max_eq_right (Real.log_nonneg ((one_le_div hq0).2 this))
  have h2 : ((l.drop k).map fun y => max 0 (Real.log (y / q))).sum = 0 :=
    List.sum_eq_zero fun z hz => by
      obtain ⟨y, hy, rfl⟩ := List.mem_map.1 hz
      obtain ⟨i, hi, rfl⟩ := List.mem_drop_iff_getElem.1 hy
      have : l[k + i] ≤ q := by
        obtain rfl | h := Nat.eq_zero_or_pos i
        · simp [hqk]
        · exact hqk ▸ hget k (k + i) hkl (by omega) (by omega)
      have hy0 := hpos _ (List.mem_of_mem_drop hy)
      exact max_eq_left (Real.log_nonpos (div_pos hy0 hq0).le ((div_le_one hq0).2 this))
  rw [h1, h2, add_zero]

theorem lt_hillThreshold_iff {x : ℕ → ℝ} {n k : ℕ} (hk : k < n) (v : ℝ) :
    v < hillThreshold x n k ↔ k < ((Finset.range n).filter fun i => v < x i).card := by
  set l := descending x n with hl
  have hkl : k < l.length := by rwa [hl, length_descending]
  have hqk : hillThreshold x n k = l[k] := by simp [hillThreshold, ← hl, hkl]
  have hcount : ((Finset.range n).filter fun i => v < x i).card =
      (l.take (k + 1)).countP (fun y => decide (v < y)) +
        (l.drop (k + 1)).countP fun y => decide (v < y) := by
    rw [← List.countP_append, List.take_append_drop, hl, (descending_perm x n).countP_eq,
      List.countP_map]
    exact ((Multiset.countP_eq_card_filter _ _).symm.trans (Multiset.coe_countP _ _))
  have hget := List.pairwise_iff_getElem.1 (hl ▸ pairwise_descending x n : l.Pairwise (· ≥ ·))
  have hlen : (l.take (k + 1)).length = k + 1 := by rw [List.length_take]; omega
  rw [hqk]
  constructor
  · intro h
    have : (l.take (k + 1)).countP (fun y => decide (v < y)) = (l.take (k + 1)).length := by
      refine List.countP_eq_length.2 fun y hy => ?_
      obtain ⟨i, hi, rfl⟩ := List.mem_take_iff_getElem.1 hy
      obtain rfl | hik := eq_or_lt_of_le (show i ≤ k by omega)
      · simpa using h
      · simpa using h.trans_le (hget i k (by omega) hkl hik)
    omega
  · intro h
    by_contra hv
    rw [not_lt] at hv
    have h1 : (l.drop (k + 1)).countP (fun y => decide (v < y)) = 0 := by
      refine List.countP_eq_zero.2 fun y hy => ?_
      obtain ⟨i, hi, rfl⟩ := List.mem_drop_iff_getElem.1 hy
      simpa using (hget k (k + 1 + i) hkl (by omega) (by omega)).trans hv
    have h2 : (l.take (k + 1)).countP (fun y => decide (v < y)) ≤ k := by
      rw [List.take_succ_eq_append_getElem hkl, List.countP_append]
      have := List.countP_le_length (p := fun y => decide (v < y)) (l := l.take k)
      have h3 : [l[k]].countP (fun y => decide (v < y)) = 0 := by simpa using hv
      rw [List.length_take] at this
      omega
    omega

/-! ### The limit for many replicates -/

variable {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]

omit [IsProbabilityMeasure μ] in
theorem integral_max_log {T : Ω → ℝ} (hT : Measurable T) (h0 : ∀ᵐ ω ∂μ, 0 < T ω) {u : ℝ}
    (hu : 0 < u) [IsFiniteMeasure μ] : ∫ ω, max 0 (Real.log (T ω / u)) ∂μ =
      μ.real {ω | u < T ω} * logExcess μ T u := by
  have hm : MeasurableSet {ω | u < T ω} := measurableSet_lt measurable_const hT
  have h1 : ∫ ω, max 0 (Real.log (T ω / u)) ∂μ =
      ∫ ω in {ω | u < T ω}, Real.log (T ω / u) ∂μ := by
    rw [← integral_indicator hm]
    refine integral_congr_ae (h0.mono fun ω hω => ?_)
    by_cases h : u < T ω
    · rw [indicator_of_mem h]
      exact max_eq_right (Real.log_nonneg ((one_le_div hu).2 h.le))
    · rw [indicator_of_notMem h]
      exact max_eq_left (Real.log_nonpos (div_pos hω hu).le ((div_le_one hu).2 (not_lt.1 h)))
  rw [h1, logExcess, ProbabilityTheory.cond, integral_smul_measure, smul_eq_mul, ← mul_assoc,
    ENNReal.toReal_inv, ← measureReal_def]
  obtain h | h := eq_or_ne (μ.real {ω | u < T ω}) 0
  · rw [h, zero_mul, zero_mul, Measure.restrict_eq_zero.2 ((measureReal_eq_zero_iff).1 h),
      integral_zero_measure]
  · rw [mul_inv_cancel₀ h, one_mul]

theorem abs_max_log_sub_le {t q u : ℝ} (ht : 0 < t) (hq : 0 < q) (hu : 0 < u) :
    |max 0 (Real.log (t / q)) - max 0 (Real.log (t / u))| ≤ |Real.log q - Real.log u| := by
  rw [max_comm 0, max_comm 0]
  refine (abs_max_sub_max_le_abs _ _ _).trans_eq ?_
  rw [Real.log_div ht.ne' hq.ne', Real.log_div ht.ne' hu.ne', abs_sub_comm]
  ring_nf

theorem tendsto_hill_of_averages {x : ℕ → ℝ} (hx : ∀ i, 0 < x i) {k : ℕ → ℕ} {s u E : ℝ}
    (hs : s ∈ Ioo 0 1) (hu : 0 < u) (hk : Tendsto (fun n => (k n : ℝ) / n) atTop (𝓝 s))
    {P : ℝ → ℝ} (hbelow : ∀ v < u, s < P v) (habove : ∀ v, u < v → P v < s)
    (hcount : ∀ m : ℕ, ∀ v ∈ ({u - 1 / (m + 1), u + 1 / (m + 1)} : Set ℝ),
      Tendsto (fun n : ℕ => (∑ i ∈ Finset.range n, (Ioi v).indicator 1 (x i)) / (n : ℝ)) atTop
        (𝓝 (P v)))
    (hlog : Tendsto (fun n : ℕ => (∑ i ∈ Finset.range n, max 0 (Real.log (x i / u))) / (n : ℝ))
      atTop (𝓝 E)) (hE : E ≠ 0) :
    Tendsto (fun n => hillEstimate x n (k n)) atTop (𝓝 (s / E)) := by
  have hkn : ∀ᶠ n in atTop, k n < n := by
    filter_upwards [hk.eventually_lt_const hs.2, eventually_gt_atTop 0] with n h1 h2
    have : (0 : ℝ) < n := by exact_mod_cast h2
    exact_mod_cast (div_lt_one this).1 h1
  have hcard : ∀ (v : ℝ) (n : ℕ), ∑ i ∈ Finset.range n, (Ioi v).indicator (1 : ℝ → ℝ) (x i) =
      ((Finset.range n).filter fun i => v < x i).card := fun v n => by
    simp [indicator_apply, Finset.sum_boole]
  have hq : Tendsto (fun n => hillThreshold x n (k n)) atTop (𝓝 u) := by
    refine tendsto_order.2 ⟨fun a ha => ?_, fun b hb => ?_⟩
    · obtain ⟨m, hm⟩ := exists_nat_one_div_lt (sub_pos.2 ha)
      have hv : u - 1 / ((m : ℝ) + 1) < u := sub_lt_self _ (by positivity)
      filter_upwards [hk.eventually_lt (hcount m _ (Or.inl rfl)) (hbelow _ hv), hkn,
        eventually_gt_atTop 0] with n h1 h2 h3
      have hn : (0 : ℝ) < n := by exact_mod_cast h3
      rw [hcard, div_lt_div_iff_of_pos_right hn, Nat.cast_lt] at h1
      exact lt_trans (by linarith) ((lt_hillThreshold_iff h2 _).2 h1)
    · obtain ⟨m, hm⟩ := exists_nat_one_div_lt (sub_pos.2 hb)
      have hv : u < u + 1 / ((m : ℝ) + 1) := lt_add_of_pos_right _ (by positivity)
      filter_upwards [(hcount m _ (Or.inr rfl)).eventually_lt hk (habove _ hv), hkn,
        eventually_gt_atTop 0] with n h1 h2 h3
      have hn : (0 : ℝ) < n := by exact_mod_cast h3
      rw [hcard, div_lt_div_iff_of_pos_right hn, Nat.cast_lt] at h1
      exact lt_of_le_of_lt (not_lt.1 ((lt_hillThreshold_iff h2 _).not.2 h1.not_gt)) (by linarith)
  have havg : Tendsto (fun n : ℕ =>
      (∑ i ∈ Finset.range n, max 0 (Real.log (x i / hillThreshold x n (k n)))) / (n : ℝ)) atTop
        (𝓝 E) := by
    have hdiff : Tendsto (fun n => |Real.log (hillThreshold x n (k n)) - Real.log u|) atTop
        (𝓝 0) := by
      have := ((Real.continuousAt_log hu.ne').tendsto.comp hq).sub_const (Real.log u)
      simpa using this.abs
    refine hlog.congr_dist (squeeze_zero' (.of_forall fun _ => dist_nonneg) ?_ hdiff)
    filter_upwards [hq.eventually_const_lt hu, eventually_gt_atTop 0] with n hqn hn
    have hn' : (0 : ℝ) < n := by exact_mod_cast hn
    rw [dist_comm, Real.dist_eq, ← sub_div, ← Finset.sum_sub_distrib, abs_div, abs_of_pos hn',
      div_le_iff₀ hn']
    refine (Finset.abs_sum_le_sum_abs _ _).trans
      ((Finset.sum_le_sum fun i _ => abs_max_log_sub_le (hx i) hqn hu).trans_eq ?_)
    simp [mul_comm]
  have hlim := (havg.div hk hs.1.ne').inv₀ (div_ne_zero hE hs.1.ne')
  rw [inv_div] at hlim
  refine hlim.congr' ?_
  filter_upwards [hkn] with n hn
  have hn' : (n : ℝ) ≠ 0 := by exact_mod_cast (Nat.zero_le _).trans_lt hn |>.ne'
  rw [hillEstimate, sum_take_eq hn fun i _ => hx i]
  simp only [Pi.div_apply]
  rw [div_div_div_cancel_right₀ hn']

theorem logExcess_ne_zero {T : Ω → ℝ} (hT : Measurable T) (h0 : ∀ᵐ ω ∂μ, 0 < T ω) {u : ℝ}
    (hu : 0 < u) (hint : Integrable (fun ω => max 0 (Real.log (T ω / u))) μ)
    (hpos : μ.real {ω | u < T ω} ≠ 0) : logExcess μ T u ≠ 0 := by
  intro h
  have h1 := integral_max_log hT h0 hu
  rw [h, mul_zero] at h1
  have h2 := (integral_eq_zero_iff_of_nonneg (fun _ => le_max_left _ _) hint).1 h1
  refine hpos ((measureReal_eq_zero_iff (measure_ne_top _ _)).2
    (measure_eq_zero_iff_ae_notMem.2 (h2.mono ?_)))
  intro ω hω h3
  have h4 : max 0 (Real.log (T ω / u)) = 0 := hω
  exact absurd (le_max_right 0 _) (not_le.2 (h4 ▸ Real.log_pos ((one_lt_div hu).2 h3)))

/-- **The limit of Hill's estimate for a fixed share.** Let `T i` be independent positive values of
one law, with `log T` integrable above `u`. Let the code use the `k n` largest of `n` values, where
`k n / n` tends to a share `s` in `(0, 1)`, and let `u` be the point that a share `s` of the law
exceeds. This means that `P(T > v)` is above `s` for `v < u` and below `s` for `v > u`. Let `T`
exceed `u` with positive probability. Then with probability 1 the estimate tends to the tail index
at `u` times `s / P(T > u)`. For a law without atoms the last factor is 1. Where a share of more
than `1 - s` of the law lies at its smallest value, the code returns `nan`, and this limit does not
describe it. -/
theorem tendsto_hill {T : ℕ → Ω → ℝ} (hT : ∀ i, Measurable (T i)) (h0 : ∀ i, ∀ᵐ ω ∂μ, 0 < T i ω)
    (hind : Pairwise fun i j => IndepFun (T i) (T j) μ)
    (hid : ∀ i, IdentDistrib (T i) (T 0) μ μ) {k : ℕ → ℕ} {s u : ℝ} (hs : s ∈ Ioo 0 1) (hu : 0 < u)
    (hk : Tendsto (fun n => (k n : ℝ) / n) atTop (𝓝 s))
    (hbelow : ∀ v < u, s < μ.real {ω | v < T 0 ω})
    (habove : ∀ v, u < v → μ.real {ω | v < T 0 ω} < s)
    (hint : Integrable (fun ω => max 0 (Real.log (T 0 ω / u))) μ)
    (hpos : μ.real {ω | u < T 0 ω} ≠ 0) :
    ∀ᵐ ω ∂μ, Tendsto (fun n => hillEstimate (fun i => T i ω) n (k n)) atTop
      (𝓝 (s / μ.real {ω | u < T 0 ω} * tailIndex μ (T 0) u)) := by
  have hg : Measurable fun t : ℝ => max 0 (Real.log (t / u)) :=
    measurable_const.max (Real.measurable_log.comp (measurable_id.div_const u))
  have hne := logExcess_ne_zero (hT 0) (h0 0) hu hint hpos
  have hlog := ae_tendsto_average hind hid hg hint
  have hcount : ∀ v, ∀ᵐ ω ∂μ, Tendsto (fun n : ℕ => (∑ i ∈ Finset.range n,
      (Ioi v).indicator (1 : ℝ → ℝ) (T i ω)) / (n : ℝ)) atTop (𝓝 (μ.real {ω | v < T 0 ω})) := by
    intro v
    have hi : Measurable ((Ioi v).indicator (1 : ℝ → ℝ)) :=
      measurable_one.indicator measurableSet_Ioi
    have h := ae_tendsto_average hind hid hi
      ((integrable_const (1 : ℝ)).indicator ((hT 0) measurableSet_Ioi))
    have hE : ∫ ω, (Ioi v).indicator (1 : ℝ → ℝ) (T 0 ω) ∂μ = μ.real {ω | v < T 0 ω} :=
      integral_indicator_one ((hT 0) measurableSet_Ioi)
    rwa [hE] at h
  have hc1 := ae_all_iff.2 fun m : ℕ => hcount (u - 1 / (m + 1))
  have hc2 := ae_all_iff.2 fun m : ℕ => hcount (u + 1 / (m + 1))
  filter_upwards [hlog, hc1, hc2, ae_all_iff.2 h0] with ω h1 h2 h3 h4
  rw [integral_max_log (hT 0) (h0 0) hu] at h1
  have := tendsto_hill_of_averages h4 hs hu hk (P := fun v => μ.real {ω | v < T 0 ω}) hbelow habove
    (fun m v hv => by
      rcases hv with rfl | hv
      · exact h2 m
      · rw [mem_singleton_iff.1 hv]; exact h3 m) h1 (mul_ne_zero hpos hne)
  rwa [tailIndex, ← div_eq_mul_inv, div_div]

/-- The count of values that the `tail` warning reads, a tenth of `n` rounded down, is a share that
tends to `1 / 10`. -/
theorem tendsto_tenth : Tendsto (fun n : ℕ => ((n / 10 : ℕ) : ℝ) / n) atTop (𝓝 (1 / 10)) := by
  have h := (tendsto_nat_floor_mul_div_atTop (R := ℝ) (a := 1 / 10) (by norm_num)).comp
    tendsto_natCast_atTop_atTop
  refine h.congr fun n => ?_
  have := Nat.floor_div_eq_div (K := ℝ) n 10
  simp only [Function.comp_apply, ← this]
  congr 3
  push_cast
  ring

/-- **For an exponential tail the limit is above the threshold.** Let `T i` be independent values of
one law with `P(T > t) = exp(-λ t)`. Then Hill's estimate from the largest tenth of `n` values tends
with probability 1 to a limit above 2, whatever the rate `λ`. -/
theorem tendsto_hill_exponential {T : ℕ → Ω → ℝ} (hT : ∀ i, Measurable (T i))
    (hind : Pairwise fun i j => IndepFun (T i) (T j) μ)
    (hid : ∀ i, IdentDistrib (T i) (T 0) μ μ) {lam : ℝ} (hlam : 0 < lam)
    (h : ∀ t, 0 ≤ t → μ.real {ω | t < T 0 ω} = Real.exp (-lam * t)) :
    ∃ a, 2 < a ∧ ∀ᵐ ω ∂μ,
      Tendsto (fun n => hillEstimate (fun i => T i ω) n (n / 10)) atTop (𝓝 a) := by
  obtain ⟨h0, hint⟩ := pos_and_integrable_exponential (hT 0) hlam h
  have hlog : 0 < Real.log 10 := Real.log_pos (by norm_num)
  set u := Real.log 10 / lam with hudef
  have hu : 0 < u := div_pos hlog hlam
  have hs : μ.real {ω | u < T 0 ω} = 1 / 10 := by
    rw [h u hu.le, hudef, neg_mul, mul_div_cancel₀ _ hlam.ne', Real.exp_neg,
      Real.exp_log (by norm_num), one_div]
  have hsne : μ.real {ω | u < T 0 ω} ≠ 0 := by rw [hs]; norm_num
  have hpos0 : ∀ i, ∀ᵐ ω ∂μ, 0 < T i ω := fun i => (hid i).symm.ae_snd measurableSet_Ioi h0
  have hlim := tendsto_hill hT hpos0 hind hid (s := 1 / 10) (by constructor <;> norm_num) hu
    tendsto_tenth (fun v hv => ?_) (fun v hv => ?_) (integrable_max_log (hT 0) hint u)
    hsne
  · refine ⟨_, ?_, hlim⟩
    rw [hs, div_self (by norm_num), one_mul]
    have := log_le_tailIndex_exponential (hT 0) hlam h hu
    rw [hs] at this
    exact two_lt_log_ten.trans_le this
  · have hmax : max v 0 < u := max_lt hv hu
    refine lt_of_lt_of_le ?_ (measureReal_mono (s₁ := {ω | max v 0 < T 0 ω}) fun ω hω =>
      (le_max_left v 0).trans_lt hω)
    rw [← hs, h u hu.le, h _ (le_max_right v 0), Real.exp_lt_exp]
    nlinarith
  · rw [← hs, h u hu.le, h v (hu.trans hv).le, Real.exp_lt_exp]
    nlinarith

end Telescopic
