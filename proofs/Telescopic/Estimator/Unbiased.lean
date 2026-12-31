import Telescopic.Estimator.Average
import Telescopic.Estimator.Run
import Mathlib.MeasureTheory.Function.LpSeminorm.CompareExp
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.MeasureTheory.Function.LpSpace.Complete

/-!
# The estimate of a replicate is unbiased

The main theorem is `IsReplicate.memLp_and_integral`, whose docstring gives the conditions. The
steps before it are a limit theorem for series of random variables, a bound on each term of the
bias correction, and the telescoping of the means.

Code: `src/telescopic/engine.py` (the run and the record), `docs/theory.md` (Guarantees).
-/

namespace Telescopic

open MeasureTheory ProbabilityTheory Filter Finset
open scoped ENNReal Topology

variable {E : Type*} {Ω : Type*}

/-- The meeting time `τ`: the first `t ≥ L` with `X t = Y (t - L)`, and `∞` if there is none. -/
noncomputable def meetingTime (L : ℕ) (W : ℕ → Ω → E × E) (ω : Ω) : ℕ∞ :=
  sInf ((fun t : ℕ => (t : ℕ∞)) '' {t | L ≤ t ∧ (W t ω).1 = (W t ω).2})

/-- The path `t ↦ X t` of the first chain. -/
def pathX (W : ℕ → Ω → E × E) (ω : Ω) (t : ℕ) : E := (W t ω).1

/-- The path `t ↦ Y t` of the second chain, which the pair holds `L` steps later. -/
def pathY (L : ℕ) (W : ℕ → Ω → E × E) (ω : Ω) (t : ℕ) : E := (W (t + L) ω).2

/-- The estimate `H_S` of one replicate, `estimate` applied to its two paths and its meeting time.
On a pair that never meets, which the theorems below give probability 0, it is the average over `S`
alone. -/
noncomputable def replicateEstimate {F : Type*} [AddCommGroup F] [Module ℝ F] (S : Finset ℕ)
    (L : ℕ) (W : ℕ → Ω → E × E) (h : E → F) (ω : Ω) : F :=
  estimate S L (meetingTime L W ω).toNat (pathX W ω) (pathY L W ω) h

section Paths

variable {L : ℕ} {W : ℕ → Ω → E × E} {ω : Ω}

theorem ne_of_lt_meetingTime {t : ℕ} (ht : L ≤ t) (h : (t : ℕ∞) < meetingTime L W ω) :
    (W t ω).1 ≠ (W t ω).2 := fun heq =>
  absurd (show meetingTime L W ω ≤ t from sInf_le ⟨t, ⟨ht, heq⟩, rfl⟩) (not_le.2 h)

/-- A finite meeting time is a time, from the lag on, at which the two states are equal. -/
theorem eq_of_meetingTime_eq {t : ℕ} (h : meetingTime L W ω = t) :
    L ≤ t ∧ (W t ω).1 = (W t ω).2 := by
  have hne : ((fun t : ℕ => (t : ℕ∞)) '' {t | L ≤ t ∧ (W t ω).1 = (W t ω).2}).Nonempty := by
    by_contra hc
    rw [Set.not_nonempty_iff_eq_empty] at hc
    rw [meetingTime, hc, sInf_empty] at h
    exact ENat.top_ne_natCast t h
  obtain ⟨s, hs, hst⟩ := csInf_mem hne
  obtain rfl : s = t := Nat.cast_injective (hst.trans h)
  exact hs

theorem eq_of_meetingTime_le
    (hf : ∀ s t, L ≤ s → s ≤ t → (W s ω).1 = (W s ω).2 → (W t ω).1 = (W t ω).2) {t : ℕ}
    (h : meetingTime L W ω ≤ t) : (W t ω).1 = (W t ω).2 := by
  by_contra hne
  have hsucc : ((t + 1 : ℕ) : ℕ∞) ≤ meetingTime L W ω := by
    refine le_sInf ?_
    rintro _ ⟨s, ⟨hs, heq⟩, rfl⟩
    by_contra hlt
    have : s ≤ t := by
      have := Nat.cast_lt (α := ℕ∞).1 (not_le.1 hlt)
      omega
    exact hne (hf s t hs this heq)
  exact absurd (hsucc.trans h) (by simpa using Nat.cast_lt (α := ℕ∞).2 (Nat.lt_succ_self t))

variable {F : Type*} [AddCommGroup F]

theorem lagDiff_eq {t : ℕ} (ht : L ≤ t) (h : E → F) :
    lagDiff L (pathX W ω) (pathY L W ω) h t = h (W t ω).1 - h (W t ω).2 := by
  simp only [lagDiff, pathX, pathY, Nat.sub_add_cancel ht]

theorem singleTime_eq_sum_range (hL : 1 ≤ L) (h : E → F) {l T n : ℕ}
    (hn : ∀ j, l + j * L < T → j ≤ n)
    (heq : ∀ j ≤ n, L ≤ l + j * L → T ≤ l + j * L → (W (l + j * L) ω).1 = (W (l + j * L) ω).2) :
    singleTime L T (pathX W ω) (pathY L W ω) h l = h (W l ω).1 +
      ∑ j ∈ range n, (h (W (l + (j + 1) * L) ω).1 - h (W (l + (j + 1) * L) ω).2) := by
  have hle : ∀ j, 1 ≤ j → L ≤ l + j * L := fun j hj =>
    (Nat.le_mul_of_pos_left L hj).trans (Nat.le_add_left _ l)
  rw [singleTime]
  congr 1
  calc ∑ j ∈ (Icc 1 T).filter (fun j => l + j * L < T),
          lagDiff L (pathX W ω) (pathY L W ω) h (l + j * L)
      = ∑ j ∈ (Icc 1 T).filter (fun j => l + j * L < T),
          (h (W (l + j * L) ω).1 - h (W (l + j * L) ω).2) :=
        sum_congr rfl fun j hj => lagDiff_eq (hle j (mem_Icc.1 (mem_filter.1 hj).1).1) h
    _ = ∑ j ∈ Icc 1 n, (h (W (l + j * L) ω).1 - h (W (l + j * L) ω).2) := by
        refine sum_subset (fun j hj => ?_) fun j hj hj' => ?_
        · simp only [mem_filter, mem_Icc] at hj ⊢
          exact ⟨hj.1.1, hn j hj.2⟩
        · simp only [mem_filter, mem_Icc] at hj hj'
          have := Nat.le_mul_of_pos_right j hL
          rw [heq j hj.2 (hle j hj.1) (by omega), sub_self]
    _ = _ := by
        rw [range_eq_Ico, sum_Ico_add' (fun j => h (W (l + j * L) ω).1 - h (W (l + j * L) ω).2)]
        rfl

/-- On a path that meets and stays together, the partial sums of the telescoping series are equal
to `H_l` from the meeting time on. -/
theorem singleTime_eq_partialSum (hL : 1 ≤ L)
    (hf : ∀ s t, L ≤ s → s ≤ t → (W s ω).1 = (W s ω).2 → (W t ω).1 = (W t ω).2)
    (hτ : meetingTime L W ω ≠ ⊤) (h : E → F) (l : ℕ) {n : ℕ} (hn : (meetingTime L W ω).toNat ≤ n) :
    singleTime L (meetingTime L W ω).toNat (pathX W ω) (pathY L W ω) h l =
      h (W l ω).1 +
        ∑ j ∈ range n, (h (W (l + (j + 1) * L) ω).1 - h (W (l + (j + 1) * L) ω).2) := by
  refine singleTime_eq_sum_range hL h (fun j hj => ?_) fun j _ _ hj =>
    eq_of_meetingTime_le hf (ENat.natCast_toNat hτ ▸ Nat.cast_le.2 hj)
  have := Nat.le_mul_of_pos_right j hL
  omega

end Paths

section Series

theorem tendsto_add_mul {L : ℕ} (hL : 1 ≤ L) (t : ℕ) :
    Tendsto (fun n => t + n * L) atTop atTop :=
  tendsto_atTop_mono (fun n => (Nat.le_mul_of_pos_right n hL).trans (Nat.le_add_left _ t))
    tendsto_id

theorem exponent_pos {p q : ℝ≥0∞} (hq : 1 ≤ q) (hqp : q < p) :
    0 < 1 / q.toReal - 1 / p.toReal := by
  have hq0 : 0 < q.toReal :=
    ENNReal.toReal_pos (zero_lt_one.trans_le hq).ne' (hqp.trans_le le_top).ne
  rcases eq_or_ne p ∞ with rfl | hp
  · simpa using hq0
  · exact sub_pos.2 (one_div_lt_one_div_of_lt hq0
      ((ENNReal.toReal_lt_toReal hqp.ne_top hp).2 hqp))

variable [MeasurableSpace Ω] {F : Type*} [NormedAddCommGroup F] [NormedSpace ℝ F]
  {μ : Measure Ω}

theorem integral_comp_measurePreserving [MeasurableSpace E] {f : Ω → E} {ν : Measure E}
    (hf : MeasurePreserving f μ ν) {h : E → F} (hh : AEStronglyMeasurable h ν) :
    ∫ ω, h (f ω) ∂μ = ∫ x, h x ∂ν := by
  rw [← hf.map_eq] at hh ⊢
  exact (integral_map hf.measurable.aemeasurable hh).symm

/-- **The limit of a series with finite `q`-th moments.** If `X` has a finite `q`-th moment, the
`q`-norms of the `D j` have a finite sum, and with probability 1 the partial sums
`X + ∑ j < n, D j` are equal to `G` from some `n` on, then `G` has a finite `q`-th moment and its
mean is the limit of the means of the partial sums. -/
theorem memLp_and_tendsto_integral_of_series [IsProbabilityMeasure μ] {X G : Ω → F}
    {D : ℕ → Ω → F} {q : ℝ≥0∞} (hq : 1 ≤ q) (hX : MemLp X q μ)
    (hD : ∑' j, eLpNorm (D j) q μ ≠ ∞)
    (hG : ∀ᵐ ω ∂μ, ∀ᶠ n in atTop, X ω + ∑ j ∈ range n, D j ω = G ω) :
    MemLp G q μ ∧
      Tendsto (fun n => ∫ ω, X ω + ∑ j ∈ range n, D j ω ∂μ) atTop (𝓝 (∫ ω, G ω ∂μ)) := by
  have hq0 : q ≠ 0 := (zero_lt_one.trans_le hq).ne'
  have memD : ∀ j, MemLp (D j) q μ := fun j =>
    (memLp_iff_eLpNorm_of_ne_zero hq0).2 ((_root_.le_tsum _ j).trans_lt hD.lt_top)
  set A : ℕ → Ω → F := fun n ω => X ω + ∑ j ∈ range n, D j ω
  have memA : ∀ n, MemLp (A n) q μ := fun n => hX.add (memLp_finsetSum _ fun j _ => memD j)
  have hlim : ∀ᵐ ω ∂μ, Tendsto (fun n => A n ω) atTop (𝓝 (G ω)) := by
    filter_upwards [hG] with ω hω using tendsto_const_nhds.congr' (hω.mono fun n hn => hn.symm)
  have measG : AEStronglyMeasurable G μ :=
    aestronglyMeasurable_of_tendsto_ae atTop (fun n => (memA n).aestronglyMeasurable) hlim
  -- Fatou's lemma bounds the error of a partial sum by the rest of the series
  have herr : ∀ n, eLpNorm (G - A n) q μ ≤ ∑' j, eLpNorm (D (j + n)) q μ := fun n => by
    refine (Lp.eLpNorm_lim_le_liminf_eLpNorm (f := fun m => ∑ j ∈ range m, D (j + n))
      (fun m => (memLp_finsetSum' _ fun j _ => memD _).aestronglyMeasurable) _
      (measG.sub (memA n).aestronglyMeasurable) ?_).trans ?_
    · filter_upwards [hlim] with ω hω
      refine (((tendsto_add_atTop_iff_nat n).2 hω).sub_const (A n ω)).congr fun m => ?_
      rw [Finset.sum_apply, add_comm m n]
      simp only [A, sum_range_add, add_sub_add_left_eq_sub, add_sub_cancel_left]
      exact sum_congr rfl fun j _ => by rw [add_comm]
    · exact liminf_le_of_frequently_le' (Frequently.of_forall fun m =>
        (eLpNorm_sum_le hq).trans (_root_.sum_le_tsum _))
  refine ⟨?_, ?_⟩
  · have hsub : MemLp (G - A 0) q μ := (memLp_iff_eLpNorm_of_ne_zero hq0).2
      ((herr 0).trans_lt hD.lt_top)
    simpa using hsub.add (memA 0)
  · refine tendsto_integral_of_L1' G (Eventually.of_forall fun n => (memA n).integrable hq) ?_
    refine tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds
      (ENNReal.tendsto_sum_nat_add _ hD) (fun _ => zero_le) fun n => ?_
    rw [eLpNorm_sub_comm]
    exact (eLpNorm_le_eLpNorm_of_exponent_le hq).trans (herr n)

end Series

variable [MeasurableSpace E] [MeasurableEq E] [MeasurableSpace Ω]
  {F : Type*} [NormedAddCommGroup F]
  {P : Kernel E E} {Q : Kernel (E × E) (E × E)} {π₀ : Measure E} {L : ℕ}
  {μ : Measure Ω} {W : ℕ → Ω → E × E} [IsMarkovKernel P] [IsMarkovKernel Q]
  [IsProbabilityMeasure π₀]

namespace IsReplicate

omit [IsMarkovKernel P] [IsMarkovKernel Q] in
/-- For `t ≥ L`, the probability that the pair has not met by time `t` is the probability that its
states differ at time `t`. -/
theorem measure_lt_meetingTime (hW : IsReplicate P Q π₀ L μ W) {t : ℕ} (ht : L ≤ t) :
    μ {ω | (t : ℕ∞) < meetingTime L W ω} = μ {ω | (W t ω).1 ≠ (W t ω).2} := by
  refine measure_congr ?_
  filter_upwards [hW.ae_faithful] with ω hω
  refine ⟨ne_of_lt_meetingTime ht, fun hne => ?_⟩
  by_contra hle
  exact hne (eq_of_meetingTime_le hω (not_lt.1 hle))

theorem measurePreserving_fst (hQ : IsCoupling P Q) (hW : IsReplicate P Q π₀ L μ W) (t : ℕ) :
    MeasurePreserving (fun ω => (W t ω).1) μ (chainLaw π₀ P t) :=
  ⟨(hW.measurable t).fst, hW.map_fst hQ t⟩

theorem measurePreserving_snd (hQ : IsCoupling P Q) (hW : IsReplicate P Q π₀ L μ W) (t : ℕ) :
    MeasurePreserving (fun ω => (W (t + L) ω).2) μ (chainLaw π₀ P t) :=
  ⟨(hW.measurable _).snd, hW.map_snd hQ t⟩

/-- The `p`-norm of `h (X t)` is the `p`-norm of `h` under the law of the chain at time `t`. -/
theorem eLpNorm_fst (hQ : IsCoupling P Q) (hW : IsReplicate P Q π₀ L μ W) {h : E → F} {p : ℝ≥0∞}
    {t : ℕ} (hm : AEStronglyMeasurable h (chainLaw π₀ P t)) :
    eLpNorm (fun ω => h (W t ω).1) p μ = eLpNorm h p (chainLaw π₀ P t) :=
  eLpNorm_comp_measurePreserving hm (hW.measurePreserving_fst hQ t)

/-- The `p`-norm of `h (Y t)` is the `p`-norm of `h` under the law of the chain at time `t`. -/
theorem eLpNorm_snd (hQ : IsCoupling P Q) (hW : IsReplicate P Q π₀ L μ W) {h : E → F} {p : ℝ≥0∞}
    {t : ℕ} (hm : AEStronglyMeasurable h (chainLaw π₀ P t)) :
    eLpNorm (fun ω => h (W (t + L) ω).2) p μ = eLpNorm h p (chainLaw π₀ P t) :=
  eLpNorm_comp_measurePreserving hm (hW.measurePreserving_snd hQ t)

/-- **One term of the bias correction.** If `1 ≤ q ≤ p` and the `p`-norm of `h` under the chain is
at most `M` at every time, the `q`-norm of `Δ_t` for `t ≥ L` is at most
`2 M ℙ(τ > t) ^ (1 / q - 1 / p)`. -/
theorem eLpNorm_lagDiff_le (hQ : IsCoupling P Q) (hW : IsReplicate P Q π₀ L μ W) {h : E → F}
    {p q : ℝ≥0∞} (hq : 1 ≤ q) (hqp : q ≤ p) {M : ℝ≥0∞} (hM : M ≠ ∞)
    (hmom : ∀ t, eLpNorm h p (chainLaw π₀ P t) ≤ M) {t : ℕ} (ht : L ≤ t) :
    eLpNorm (fun ω => h (W t ω).1 - h (W t ω).2) q μ ≤
      2 * M * μ {ω | (t : ℕ∞) < meetingTime L W ω} ^ (1 / q.toReal - 1 / p.toReal) := by
  have hp : 1 ≤ p := hq.trans hqp
  have memh : ∀ t, MemLp h p (chainLaw π₀ P t) := fun t =>
    (memLp_iff_eLpNorm_of_ne_zero (zero_lt_one.trans_le hp).ne').2 ((hmom t).trans_lt hM.lt_top)
  obtain ⟨s, rfl⟩ := Nat.exists_eq_add_of_le' ht
  set D : Ω → F := fun ω => h (W (s + L) ω).1 - h (W (s + L) ω).2 with hD
  set B : Set Ω := {ω | (W (s + L) ω).1 ≠ (W (s + L) ω).2} with hB
  have hBm : MeasurableSet B :=
    (measurableSet_eq_fun (hW.measurable _).fst (hW.measurable _).snd).compl
  have hX : MemLp (fun ω => h (W (s + L) ω).1) p μ :=
    (memh _).comp_measurePreserving (hW.measurePreserving_fst hQ _)
  have hY : MemLp (fun ω => h (W (s + L) ω).2) p μ :=
    (memh _).comp_measurePreserving (hW.measurePreserving_snd hQ _)
  have hDm : AEStronglyMeasurable D μ := (hX.sub hY).aestronglyMeasurable
  have hind : B.indicator D = D := by
    refine Set.indicator_eq_self.2 fun ω hω => ?_
    rw [Function.mem_support] at hω
    intro heq
    exact hω (by simp only [hD, heq, sub_self])
  rw [hW.measure_lt_meetingTime ht]
  calc eLpNorm D q μ = eLpNorm D q (μ.restrict B) := by
        conv_lhs => rw [← hind]
        exact eLpNorm_indicator_eq_eLpNorm_restrict hBm.nullMeasurableSet
    _ ≤ eLpNorm D p (μ.restrict B) *
          (μ.restrict B) Set.univ ^ (1 / q.toReal - 1 / p.toReal) :=
        eLpNorm_le_eLpNorm_mul_rpow_measure_univ hqp hDm.restrict
    _ ≤ (2 * M) * μ B ^ (1 / q.toReal - 1 / p.toReal) := by
        rw [Measure.restrict_apply_univ]
        gcongr
        calc eLpNorm D p (μ.restrict B) ≤ eLpNorm D p μ :=
              eLpNorm_mono_measure _ Measure.restrict_le_self
          _ ≤ eLpNorm (fun ω => h (W (s + L) ω).1) p μ +
                eLpNorm (fun ω => h (W (s + L) ω).2) p μ := eLpNorm_sub_le hp
          _ ≤ M + M := by
              rw [hW.eLpNorm_fst hQ (memh _).aestronglyMeasurable,
                hW.eLpNorm_snd hQ (memh _).aestronglyMeasurable]
              exact add_le_add (hmom _) (hmom _)
          _ = 2 * M := (two_mul M).symm

omit [MeasurableSpace E] [MeasurableEq E] in
/-- If the sum over `t` of `ℙ(τ > t) ^ r` is finite for some `r > 0`, the pair meets with
probability 1. -/
theorem ae_meetingTime_ne_top {r : ℝ} (hr : 0 < r)
    (htail : ∑' t : ℕ, μ {ω | (t : ℕ∞) < meetingTime L W ω} ^ r ≠ ∞) :
    ∀ᵐ ω ∂μ, meetingTime L W ω ≠ ⊤ := by
  have hle : ∀ t : ℕ, μ {ω | meetingTime L W ω = ⊤} ^ r ≤
      μ {ω | (t : ℕ∞) < meetingTime L W ω} ^ r := fun t =>
    ENNReal.rpow_le_rpow (measure_mono fun ω hω => by
      simp only [Set.mem_ofPred_eq] at hω ⊢; rw [hω]; exact ENat.natCast_lt_top t) hr.le
  have hzero : μ {ω | meetingTime L W ω = ⊤} ^ r = 0 :=
    le_antisymm (ge_of_tendsto' (ENNReal.tendsto_atTop_zero_of_tsum_ne_top htail) hle) zero_le
  rw [ae_iff]
  simpa using (ENNReal.rpow_eq_zero_iff_of_pos hr).1 hzero

/-- Under the conditions of `IsReplicate.memLp_and_integral` on `h` and the meeting time, the
`q`-norms of the terms `Δ_{l + j L}` of `H_l` have a finite sum. -/
theorem tsum_eLpNorm_lagDiff_ne_top (hQ : IsCoupling P Q) (hW : IsReplicate P Q π₀ L μ W)
    (hL : 1 ≤ L) {h : E → F} {p q : ℝ≥0∞} (hq : 1 ≤ q) (hqp : q ≤ p) {M : ℝ≥0∞} (hM : M ≠ ∞)
    (hmom : ∀ t, eLpNorm h p (chainLaw π₀ P t) ≤ M)
    (htail : ∑' t : ℕ, μ {ω | (t : ℕ∞) < meetingTime L W ω} ^ (1 / q.toReal - 1 / p.toReal) ≠ ∞)
    (l : ℕ) :
    ∑' j, eLpNorm (fun ω => h (W (l + (j + 1) * L) ω).1 - h (W (l + (j + 1) * L) ω).2) q μ ≠ ∞ := by
  have htime : ∀ j, L ≤ l + (j + 1) * L := fun j => by
    have : 1 * L ≤ (j + 1) * L := Nat.mul_le_mul_right L (by omega)
    omega
  have hinj : Function.Injective fun j => l + (j + 1) * L :=
    (injective_add_mul l hL).comp (add_left_injective 1)
  set a : ℕ → ℝ≥0∞ := fun t =>
    μ {ω | (t : ℕ∞) < meetingTime L W ω} ^ (1 / q.toReal - 1 / p.toReal)
  refine ne_of_lt ?_
  calc ∑' j, eLpNorm (fun ω => h (W (l + (j + 1) * L) ω).1 - h (W (l + (j + 1) * L) ω).2) q μ
      ≤ ∑' j, 2 * M * a (l + (j + 1) * L) :=
        _root_.tsum_le_tsum fun j => hW.eLpNorm_lagDiff_le hQ hq hqp hM hmom (htime j)
    _ = 2 * M * ∑' j, a (l + (j + 1) * L) := ENNReal.tsum_mul_left
    _ ≤ 2 * M * ∑' t, a t :=
        mul_le_mul_right (_root_.tsum_comp_le_tsum_of_injective hinj a) _
    _ < ∞ := (ENNReal.mul_ne_top (ENNReal.mul_ne_top (by simp) hM) htail).lt_top

variable [NormedSpace ℝ F]

/-- The mean of `h (X t)` is the mean of `h` under the law of the chain at time `t`. -/
theorem integral_fst (hQ : IsCoupling P Q) (hW : IsReplicate P Q π₀ L μ W) {h : E → F} {t : ℕ}
    (hm : AEStronglyMeasurable h (chainLaw π₀ P t)) :
    ∫ ω, h (W t ω).1 ∂μ = ∫ x, h x ∂chainLaw π₀ P t :=
  integral_comp_measurePreserving (hW.measurePreserving_fst hQ t) hm

/-- The mean of `h (Y t)` is the mean of `h` under the law of the chain at time `t`. -/
theorem integral_snd (hQ : IsCoupling P Q) (hW : IsReplicate P Q π₀ L μ W) {h : E → F} {t : ℕ}
    (hm : AEStronglyMeasurable h (chainLaw π₀ P t)) :
    ∫ ω, h (W (t + L) ω).2 ∂μ = ∫ x, h x ∂chainLaw π₀ P t :=
  integral_comp_measurePreserving (hW.measurePreserving_snd hQ t) hm

/-- **The sum telescopes in expectation.** If `h` is integrable under the law of the chain at
every time, the mean of `h (X l)` plus the first `n` terms of `H_l` is the mean of `h` under the
chain at time `l + n L`. -/
theorem integral_partialSum (hQ : IsCoupling P Q) (hW : IsReplicate P Q π₀ L μ W) {h : E → F}
    (hint : ∀ t, Integrable h (chainLaw π₀ P t)) (l n : ℕ) :
    ∫ ω, h (W l ω).1 +
        ∑ j ∈ range n, (h (W (l + (j + 1) * L) ω).1 - h (W (l + (j + 1) * L) ω).2) ∂μ =
      ∫ x, h x ∂chainLaw π₀ P (l + n * L) := by
  have intX : ∀ t, Integrable (fun ω => h (W t ω).1) μ := fun t =>
    (hW.measurePreserving_fst hQ t).integrable_comp_of_integrable (hint t)
  have intY : ∀ j, Integrable (fun ω => h (W (l + (j + 1) * L) ω).2) μ := fun j => by
    rw [show l + (j + 1) * L = l + j * L + L by ring]
    exact (hW.measurePreserving_snd hQ _).integrable_comp_of_integrable (hint _)
  have intD : ∀ j, Integrable
      (fun ω => h (W (l + (j + 1) * L) ω).1 - h (W (l + (j + 1) * L) ω).2) μ := fun j =>
    (intX _).sub (intY j)
  have intS : ∀ n, Integrable (fun ω => h (W l ω).1 +
      ∑ j ∈ range n, (h (W (l + (j + 1) * L) ω).1 - h (W (l + (j + 1) * L) ω).2)) μ := fun n =>
    (intX l).add (integrable_finsetSum _ fun j _ => intD j)
  induction n with
  | zero => simpa using hW.integral_fst hQ (hint l).aestronglyMeasurable
  | succ n ih =>
    simp_rw [sum_range_succ, ← add_assoc]
    rw [integral_add (intS n) (intD n), ih, integral_sub (intX _) (intY n),
      hW.integral_fst hQ (hint _).aestronglyMeasurable,
      show l + (n + 1) * L = l + n * L + L by ring,
      hW.integral_snd hQ (hint _).aestronglyMeasurable, add_sub_cancel]

/-- The estimator at a single time: `H_l` has a finite `q`-th moment and the mean `c`, the limit of
the mean of `h` under the chain. The conditions are those of `IsReplicate.memLp_and_integral`. -/
theorem singleTime_memLp_and_integral (hQ : IsCoupling P Q) (hW : IsReplicate P Q π₀ L μ W)
    (hL : 1 ≤ L) {h : E → F} {p q : ℝ≥0∞} (hq : 1 ≤ q) (hqp : q < p) {M : ℝ≥0∞} (hM : M ≠ ∞)
    (hmom : ∀ t, eLpNorm h p (chainLaw π₀ P t) ≤ M)
    (htail : ∑' t : ℕ, μ {ω | (t : ℕ∞) < meetingTime L W ω} ^ (1 / q.toReal - 1 / p.toReal) ≠ ∞)
    {c : F} (hlim : Tendsto (fun t => ∫ x, h x ∂chainLaw π₀ P t) atTop (𝓝 c)) (l : ℕ) :
    MemLp (fun ω => singleTime L (meetingTime L W ω).toNat (pathX W ω) (pathY L W ω) h l) q μ ∧
      ∫ ω, singleTime L (meetingTime L W ω).toNat (pathX W ω) (pathY L W ω) h l ∂μ = c := by
  have := hW.isProbabilityMeasure
  have hp : 1 ≤ p := hq.trans hqp.le
  have memh : ∀ t, MemLp h p (chainLaw π₀ P t) := fun t =>
    (memLp_iff_eLpNorm_of_ne_zero (zero_lt_one.trans_le hp).ne').2 ((hmom t).trans_lt hM.lt_top)
  have heventually : ∀ᵐ ω ∂μ, ∀ᶠ n in atTop, h (W l ω).1 +
      ∑ j ∈ range n, (h (W (l + (j + 1) * L) ω).1 - h (W (l + (j + 1) * L) ω).2) =
        singleTime L (meetingTime L W ω).toNat (pathX W ω) (pathY L W ω) h l := by
    filter_upwards [hW.ae_faithful, ae_meetingTime_ne_top (exponent_pos hq hqp) htail]
      with ω hfaithful hmeet
    filter_upwards [eventually_ge_atTop (meetingTime L W ω).toNat] with n hn
    exact (singleTime_eq_partialSum hL hfaithful hmeet h l hn).symm
  obtain ⟨hmem, hmean⟩ := memLp_and_tendsto_integral_of_series hq
    (((memh l).mono_exponent hqp.le).comp_measurePreserving (hW.measurePreserving_fst hQ l))
    (hW.tsum_eLpNorm_lagDiff_ne_top hQ hL hq hqp.le hM hmom htail l) heventually
  refine ⟨hmem, tendsto_nhds_unique hmean (Tendsto.congr
    (fun n => (hW.integral_partialSum hQ (fun t => (memh t).integrable hp) l n).symm) ?_)⟩
  exact hlim.comp (tendsto_add_mul hL l)

/-- **The estimate of a replicate is unbiased, with finite moments.** Let the coupling preserve the
law of each chain, let `1 ≤ q < p`, where `p` can be `∞`, and suppose that

* `h` is measurable and its `p`-norm under the law of `X t` is bounded in `t`,
* the sum over `t` of `ℙ(τ > t) ^ (1 / q - 1 / p)` is finite, and
* the mean of `h (X t)` converges to `c`.

Then the estimate `H_S` of one replicate, as the engine records it with `max_iter=None`, has a
finite `q`-th moment and the mean `c`, for every lag `L ≥ 1` and every nonempty averaging set `S`.
When the mean of `h (X t)` converges to the expectation of `h` under the target, that expectation is
`c`.

The case `q = 1` is unbiasedness, and `q = 2` gives a finite variance. The theorem asks nothing of
`coupled_step` on equal states. It does not use that `P` leaves the target invariant, so if the
chain converges to another distribution, the estimate is unbiased for the mean of `h` under that
distribution. The norm `eLpNorm` is `∞` for a function that is not measurable, so the bound on it
includes measurability. The values of `h` lie in a complete space such as `ℝ` or `ℝ ^ d`; in an
incomplete one Lean's integral is 0 by convention.

Proof: `H_S` is the average of the single-time estimators `H_l`. In `H_l` the terms
`h (X (l + j L)) - h (Y (l + (j - 1) L))` telescope in expectation, since `X` and `Y` have the same
law, and Hölder's inequality bounds the `q`-norm of each by the `p`-norm of `h` and the probability
that the pair has not met. -/
theorem memLp_and_integral (hQ : IsCoupling P Q) (hW : IsReplicate P Q π₀ L μ W)
    (hL : 1 ≤ L) {S : Finset ℕ} (hS : S.Nonempty) {h : E → F} {p q : ℝ≥0∞} (hq : 1 ≤ q)
    (hqp : q < p) {M : ℝ≥0∞} (hM : M ≠ ∞) (hmom : ∀ t, eLpNorm h p (chainLaw π₀ P t) ≤ M)
    (htail : ∑' t : ℕ, μ {ω | (t : ℕ∞) < meetingTime L W ω} ^ (1 / q.toReal - 1 / p.toReal) ≠ ∞)
    {c : F} (hlim : Tendsto (fun t => ∫ x, h x ∂chainLaw π₀ P t) atTop (𝓝 c)) :
    MemLp (replicateEstimate S L W h) q μ ∧ ∫ ω, replicateEstimate S L W h ω ∂μ = c := by
  have := hW.isProbabilityMeasure
  have key := fun l => hW.singleTime_memLp_and_integral hQ hL hq hqp hM hmom htail hlim l
  have heq : replicateEstimate S L W h = fun ω => (S.card : ℝ)⁻¹ • ∑ l ∈ S,
      singleTime L (meetingTime L W ω).toNat (pathX W ω) (pathY L W ω) h l := by
    ext ω
    exact estimate_eq_average S hL _ _ _ h
  have hcard : (S.card : ℝ) ≠ 0 := by simpa using hS.ne_empty
  rw [heq]
  constructor
  · exact (memLp_finsetSum _ fun l _ => (key l).1).const_smul _
  · rw [integral_smul, integral_finsetSum _ fun l _ => (key l).1.integrable hq]
    simp_rw [(key _).2]
    rw [sum_const, ← Nat.cast_smul_eq_nsmul ℝ, smul_smul, inv_mul_cancel₀ hcard, one_smul]

end IsReplicate

end Telescopic
