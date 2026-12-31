import Telescopic.Estimator.Stationary
import Telescopic.Kernels.Shared

/-!
# Limits on how fast chains can meet

Two properties of a kernel keep the chains of a pair apart under every coupling. A chain that
rejects its proposals stays at a point, which the other chain has probability 0 of reaching when the
proposals have a density. A chain that seldom crosses from one region to another stays in its
region, and the other chain can be in a different one. This file turns each into a lower bound on
the probability that the pair has not met. The bounds hold for every choice of `coupled_step`.

Code: `src/telescopic/kernels/`, `src/telescopic/couplings.py`; `docs/guide/kernels.md` and
`docs/design/spec.md`, section 5.6, on unbounded weights.
-/

namespace Telescopic

open MeasureTheory ProbabilityTheory Set Filter
open scoped ENNReal Topology

section Kernels

variable {E : Type*} [MeasurableSpace E] {P : Kernel E E}

theorem measurable_stay [MeasurableEq E] [IsSFiniteKernel P] : Measurable fun y => P y {y} :=
  Kernel.measurable_kernel_prodMk_left (t := {p : E × E | p.2 = p.1})
    (measurableSet_eq_fun measurable_snd measurable_fst)

-- The first chain can stay only if the pair remains unmet, since the second chain moves to the
-- state of the first with probability 0.
theorem stay_pow_succ_le [MeasurableEq E] {Q : Kernel (E × E) (E × E)}
    (hQ : IsCoupling P Q) (hP : ∀ x y, x ≠ y → P x {y} = 0) {x y : E} (hxy : x ≠ y) (n : ℕ) :
    P x {x} ^ (n + 1) ≤ ∫⁻ z in {z | z.1 ≠ z.2}, P z.1 {z.1} ^ n ∂Q (x, y) := by
  have hx := measurableSet_singleton x
  have hne : ∀ᵐ z ∂Q (x, y), z.2 ≠ x := measure_eq_zero_iff_ae_notMem.1 <| by
    simpa [← hQ.snd x y hxy, Measure.map_apply measurable_snd hx] using hP y x hxy.symm
  have hstay : P x {x} = Q (x, y) (Prod.fst ⁻¹' {x}) := by
    rw [← hQ.fst x y hxy, Measure.map_apply measurable_fst hx]
  calc P x {x} ^ (n + 1) = ∫⁻ z in Prod.fst ⁻¹' {x}, P x {x} ^ n ∂Q (x, y) := by
        rw [setLIntegral_const, ← hstay, pow_succ]
    _ = ∫⁻ z in Prod.fst ⁻¹' {x}, P z.1 {z.1} ^ n ∂Q (x, y) :=
        setLIntegral_congr_fun (measurable_fst hx) fun z (hz : z.1 = x) => by simp only [hz]
    _ ≤ _ := lintegral_mono_set' (hne.mono fun z hz (h : z.1 = x) => h.trans_ne hz.symm)

theorem setLIntegral_compl_eq_of_invariant [IsMarkovKernel P] {π : Measure E}
    [IsFiniteMeasure π] (hπ : P.Invariant π) {A : Set E} (hA : MeasurableSet A) :
    ∫⁻ x in Aᶜ, P x A ∂π = ∫⁻ x in A, P x Aᶜ ∂π := by
  have h1 : ∫⁻ x in A, P x A ∂π + ∫⁻ x in Aᶜ, P x A ∂π = π A := by
    rw [lintegral_add_compl _ hA, ← Measure.bind_apply hA (Kernel.aemeasurable _), hπ.def]
  have h2 : ∫⁻ x in A, P x A ∂π + ∫⁻ x in A, P x Aᶜ ∂π = π A := by
    rw [← lintegral_add_left (Kernel.measurable_coe P hA)]
    simp [measure_add_measure_compl hA]
  exact (ENNReal.add_right_inj (ne_top_of_le_ne_top (measure_ne_top π A)
    (h1 ▸ le_self_add))).1 (h1.trans h2.symm)

theorem measure_not_mem_iff_mem (ρ : Measure (E × E)) {A : Set E} (hA : MeasurableSet A) :
    ρ {z | ¬(z.1 ∈ A ↔ z.2 ∈ A)} = ρ (A ×ˢ Aᶜ) + ρ (Aᶜ ×ˢ A) := by
  rw [← measure_union (disjoint_compl_right.set_prod_left _ _) (hA.compl.prod hA)]
  congr 1
  ext z
  simp only [mem_ofPred_eq, mem_union, mem_prod, mem_compl_iff]
  tauto

theorem div_le_tsum_one_sub_pow (a m : ℝ≥0∞) : a / m ≤ ∑' n : ℕ, (1 - m / a) ^ n := by
  rw [ENNReal.tsum_geometric]
  refine le_trans ?_ (ENNReal.inv_le_inv.2 tsub_tsub_le)
  rcases eq_or_ne a 0 with rfl | h0
  · simp
  by_cases htop : a = ∞ ∧ m = ∞
  · simp [htop.1, htop.2]
  · rw [ENNReal.inv_div (not_and_or.1 htop) (Or.inl h0)]

end Kernels

variable {E Ω : Type*} [MeasurableSpace E] [MeasurableEq E] [MeasurableSpace Ω]
  {P : Kernel E E} {Q : Kernel (E × E) (E × E)} {π₀ π : Measure E} {L : ℕ} {μ : Measure Ω}
  {W : ℕ → Ω → E × E} [IsMarkovKernel P] [IsMarkovKernel Q] [IsProbabilityMeasure π₀]

namespace IsReplicate

/-- **Chains that stay put meet slowly.** Let `P` move to any given point other than the current one
with probability 0, as a Metropolis kernel does whose proposals have a density, and let the two
chains start independently from `π₀`, which gives no mass to single points. Under every coupling, a
pair has not met `n` steps after the lag with probability at least the mean of `P(x, {x}) ^ n`, the
probability that a chain at `x` stays there for `n` steps, over the law of the first chain at the
lag. -/
theorem lintegral_stay_pow_le [NullSingletonClass π₀] (hQ : IsCoupling P Q)
    (hW : IsReplicate P Q π₀ L μ W) (hind : μ.map (W 0) = π₀.prod π₀)
    (hP : ∀ x y, x ≠ y → P x {y} = 0) (n : ℕ) :
    ∫⁻ x, P x {x} ^ n ∂chainLaw π₀ P L ≤ μ {ω | ((n + L : ℕ) : ℕ∞) < meetingTime L W ω} := by
  have hf : ∀ n, Measurable fun z : E × E => P z.1 {z.1} ^ n := fun n =>
    (measurable_stay.comp measurable_fst).pow_const n
  have hD : MeasurableSet {z : E × E | z.1 ≠ z.2} := measurableSet_diagonal.compl
  -- the unmet pairs whose first chain stays for `n` steps lose only those that move
  have hstep : ∀ n t, L ≤ t → ∫⁻ z in {z | z.1 ≠ z.2}, P z.1 {z.1} ^ (n + 1) ∂μ.map (W t) ≤
      ∫⁻ z in {z | z.1 ≠ z.2}, P z.1 {z.1} ^ n ∂μ.map (W (t + 1)) := by
    intro n t ht
    rw [hW.map_succ, ← lintegral_indicator hD, ← lintegral_indicator hD,
      Measure.lintegral_bind (Kernel.aemeasurable _) ((hf n).indicator hD).aemeasurable]
    refine lintegral_mono fun ⟨x, y⟩ => ?_
    by_cases hxy : x = y
    · simp [hxy]
    rw [indicator_of_mem (by exact hxy), laneStep_apply_ne ht hxy, lintegral_indicator hD]
    exact stay_pow_succ_le hQ hP hxy n
  have hiter : ∀ m t, L ≤ t → ∫⁻ z in {z | z.1 ≠ z.2}, P z.1 {z.1} ^ m ∂μ.map (W t) ≤
      μ.map (W (m + t)) {z | z.1 ≠ z.2} := by
    intro m
    induction m with
    | zero => intro t _; simp
    | succ m ih =>
      intro t ht
      rw [add_right_comm, add_assoc]
      exact (hstep m t ht).trans (ih (t + 1) (by omega))
  have hne : ∀ᵐ z ∂(chainLaw π₀ P L).prod π₀, z ∈ {z : E × E | z.1 ≠ z.2} := by
    refine (Measure.ae_prod_iff_ae_ae hD).2 (ae_of_all _ fun x => ?_)
    exact (measure_eq_zero_iff_ae_notMem.1 (measure_singleton x)).mono fun y hy h => hy h.symm
  calc ∫⁻ x, P x {x} ^ n ∂chainLaw π₀ P L =
         ∫⁻ z in {z | z.1 ≠ z.2}, P z.1 {z.1} ^ n ∂μ.map (W L) := by
        rw [hW.map_eq_prod hind le_rfl, Measure.restrict_eq_self_of_ae_mem hne,
          ← lintegral_map (f := fun x => P x {x} ^ n) (measurable_stay.pow_const n)
            measurable_fst, Measure.map_fst_prod, measure_univ, one_smul]
    _ ≤ μ.map (W (n + L)) {z | z.1 ≠ z.2} := hiter n L le_rfl
    _ = μ {ω | ((n + L : ℕ) : ℕ∞) < meetingTime L W ω} := by
        rw [hW.measure_lt_meetingTime (Nat.le_add_left L n), Measure.map_apply (hW.measurable _) hD]
        rfl

/-- **Chains in different regions meet slowly.** Let `P` leave `π` invariant, let the two chains
start independently from `π₀`, which is at most `B` times `π`, and let `φ` be the probability that a
chain in its stationary law `π` is in the region `A` and steps outside it. Under every coupling and
for every `n`,

`2 π₀(A) π₀(Aᶜ) ≤ ℙ(τ > n + L) + 2 B φ (2 n + L)`.

The bound says something when `B φ (2 n + L)` is less than `π₀(A) π₀(Aᶜ)`, so when chains seldom
cross and the start gives mass to both regions. -/
theorem two_mul_le_of_crossing (hQ : IsCoupling P Q) (hW : IsReplicate P Q π₀ L μ W)
    (hind : μ.map (W 0) = π₀.prod π₀) [IsFiniteMeasure π] (hπ : P.Invariant π) {B : ℝ≥0∞}
    (hB : π₀ ≤ B • π) {A : Set E} (hA : MeasurableSet A) (n : ℕ) :
    2 * π₀ A * π₀ Aᶜ ≤ μ {ω | ((n + L : ℕ) : ℕ∞) < meetingTime L W ω} +
      2 * B * (∫⁻ x in A, P x Aᶜ ∂π) * (2 * n + L) := by
  set φ := ∫⁻ x in A, P x Aᶜ ∂π
  -- two states of which one is in `A`, either the two chains or one chain at two times
  let D : Set (E × E) := {z | ¬(z.1 ∈ A ↔ z.2 ∈ A)}
  have hD : MeasurableSet D := ((measurable_fst hA).iff (measurable_snd hA)).compl
  have hcross : ∀ t, (chainLaw π₀ P t ⊗ₘ P) D ≤ 2 * B * φ := fun t => by
    have h := comp_le_smul (chainLaw_le_smul hπ.def hB t) (Kernel.id ×ₖ P)
    rw [← Measure.compProd_eq_comp_prod, ← Measure.compProd_eq_comp_prod] at h
    refine (h D).trans_eq ?_
    rw [smul_apply, measure_not_mem_iff_mem _ hA, Measure.compProd_apply_prod hA hA.compl,
      Measure.compProd_apply_prod hA.compl hA, setLIntegral_compl_eq_of_invariant hπ hA,
      smul_eq_mul]
    ring
  have hX : ∀ t, μ {ω | ((W t ω).1, (W (t + 1) ω).1) ∈ D} ≤ 2 * B * φ := fun t => by
    rw [hW.measure_comp_succ measurable_fst (laneStep_map_fst hQ L t) hD, hW.map_fst hQ]
    exact hcross t
  have hY : ∀ t, L ≤ t → μ {ω | ((W t ω).2, (W (t + 1) ω).2) ∈ D} ≤ 2 * B * φ := fun t ht => by
    obtain ⟨s, rfl⟩ := Nat.exists_eq_add_of_le' ht
    rw [hW.measure_comp_succ measurable_snd (laneStep_map_snd hQ ht) hD, hW.map_snd hQ]
    exact hcross s
  have hY0 : ∀ t < L, μ {ω | ((W t ω).2, (W (t + 1) ω).2) ∈ D} = 0 := fun t ht => by
    have := hW.isProbabilityMeasure
    rw [hW.measure_comp_succ measurable_snd (laneStep_map_snd_of_lt ht) hD, Measure.compProd_id,
      Measure.map_apply (by fun_prop) hD]
    simp [D]
  -- a pair on different sides stays so unless one of its chains crosses
  have hstep : ∀ t, μ {ω | W t ω ∈ D} ≤ μ {ω | W (t + 1) ω ∈ D} +
      (μ {ω | ((W t ω).1, (W (t + 1) ω).1) ∈ D} + μ {ω | ((W t ω).2, (W (t + 1) ω).2) ∈ D}) :=
    fun t => by
      grw [← measure_union_le, ← measure_union_le]
      refine measure_mono fun ω hω => ?_
      simp only [D, mem_union, mem_ofPred_eq] at hω ⊢
      tauto
  have hall : ∀ t, 2 * π₀ A * π₀ Aᶜ ≤ μ {ω | W t ω ∈ D} + 2 * B * φ * (t + (t - L) : ℕ) := by
    intro t
    induction t with
    | zero =>
      rw [show {ω | W 0 ω ∈ D} = W 0 ⁻¹' D from rfl, ← Measure.map_apply (hW.measurable 0) hD,
        hind, measure_not_mem_iff_mem _ hA, Measure.prod_prod, Measure.prod_prod]
      exact le_of_eq (by simp; ring)
    | succ t ih =>
      grw [ih, hstep t, hX t]
      rcases lt_or_ge t L with ht | ht
      · rw [hY0 t ht, show t + 1 + (t + 1 - L) = t + (t - L) + 1 by omega]
        push_cast
        exact le_of_eq (by ring)
      · grw [hY t ht]
        rw [show t + 1 + (t + 1 - L) = t + (t - L) + 2 by omega]
        push_cast
        exact le_of_eq (by ring)
  grw [hall (n + L), hW.measure_lt_meetingTime (Nat.le_add_left L n)]
  gcongr
  · exact fun hω h => hω (by rw [h])
  · rw [show n + L + (n + L - L) = 2 * n + L by omega]
    push_cast
    rfl

end IsReplicate

section Independence

variable {ν : Measure E} [IsProbabilityMeasure ν] {w : E → ℝ≥0∞}

/-- **Rejection at a large weight.** An independence kernel that proposes from `ν` and accepts with
the ratio of the weights `w` stays at the state `x` with probability at least `max(0, 1 - m / w x)`,
where `m` is the mean of `w` under `ν`. -/
theorem one_sub_le_independence (hw : Measurable w) (x : E) :
    1 - (∫⁻ v, w v ∂ν) / w x ≤ independence ν (fun e => w e.2 / w e.1) x {x} := by
  have hr : Measurable fun e : E × E => w e.2 / w e.1 := by fun_prop
  have := isMarkovKernel_independence (ν := ν) hr
  rw [tsub_le_iff_tsub_le, ← prob_compl_eq_one_sub (measurableSet_singleton x),
    independence_apply hr x (measurableSet_singleton x).compl (by simp), div_eq_mul_inv,
    ← lintegral_mul_const _ hw]
  exact (setLIntegral_le_lintegral _ _).trans (lintegral_mono fun v => min_le_right _ _)

/-- The mean number of steps until a chain at `x` first moves is at least `w x / m`. The sum adds
over `n ≥ 0` the probability that the chain has not moved in the first `n` steps. -/
theorem div_le_tsum_stay (hw : Measurable w) (x : E) : w x / ∫⁻ v, w v ∂ν ≤
    ∑' n : ℕ, independence ν (fun e => w e.2 / w e.1) x {x} ^ n :=
  (div_le_tsum_one_sub_pow _ _).trans (_root_.tsum_le_tsum fun n =>
    pow_le_pow_left₀ zero_le (one_sub_le_independence hw x) n)

theorem independence_singleton [NullSingletonClass ν] (hw : Measurable w) {x y : E} (hxy : x ≠ y) :
    independence ν (fun e => w e.2 / w e.1) x {y} = 0 := by
  rw [independence_apply (by fun_prop) x (measurableSet_singleton y) (by simpa using hxy)]
  exact setLIntegral_measure_zero _ _ (measure_singleton y)

/-- **A lower bound on the tail for an independence kernel.** Let the proposal law `ν` and the
initial law `π₀` give no mass to single points, and let the two chains start independently. Under
every coupling, a pair has not met `n` steps after the lag with probability at least the mean of
`max(0, 1 - m / w) ^ n` over the law of the first chain at the lag, where `m` is the mean of the
weights `w` under the proposal. -/
theorem independence_tail_ge [NullSingletonClass π₀] [NullSingletonClass ν] (hw : Measurable w)
    (hQ : IsCoupling (independence ν fun e => w e.2 / w e.1) Q)
    (hW : IsReplicate (independence ν fun e => w e.2 / w e.1) Q π₀ L μ W)
    (hind : μ.map (W 0) = π₀.prod π₀) (n : ℕ) :
    ∫⁻ x, (1 - (∫⁻ v, w v ∂ν) / w x) ^ n
        ∂chainLaw π₀ (independence ν fun e => w e.2 / w e.1) L ≤
      μ {ω | ((n + L : ℕ) : ℕ∞) < meetingTime L W ω} := by
  have hr : Measurable fun e : E × E => w e.2 / w e.1 := by fun_prop
  have := isMarkovKernel_independence (ν := ν) hr
  exact (lintegral_mono fun x => pow_le_pow_left₀ zero_le (one_sub_le_independence hw x) n).trans
    (hW.lintegral_stay_pow_le hQ hind (fun x y hxy => independence_singleton hw hxy) n)

/-- **The mean time to meet after the lag is at least a mean weight.** Under the conditions of
`independence_tail_ge`, the mean of `τ - L` is at least the mean of `w / m` over the law of the
first chain at the lag, where `m` is the mean of `w` under the proposal. -/
theorem lintegral_weight_le_meetingTime [NullSingletonClass π₀] [NullSingletonClass ν]
    (hw : Measurable w) (hQ : IsCoupling (independence ν fun e => w e.2 / w e.1) Q)
    (hW : IsReplicate (independence ν fun e => w e.2 / w e.1) Q π₀ L μ W)
    (hind : μ.map (W 0) = π₀.prod π₀) :
    ∫⁻ x, w x / (∫⁻ v, w v ∂ν) ∂chainLaw π₀ (independence ν fun e => w e.2 / w e.1) L ≤
      ∫⁻ ω, ((meetingTime L W ω - L : ℕ∞) : ℝ≥0∞) ∂μ := by
  have hsum : ∀ ω, ((meetingTime L W ω - L : ℕ∞) : ℝ≥0∞) =
      ∑' n : ℕ, {ω | ((n + L : ℕ) : ℕ∞) < meetingTime L W ω}.indicator 1 ω := fun ω => by
    simp only [indicator_apply, mem_ofPred_eq, Pi.one_apply]
    induction meetingTime L W ω with
    | top => simp
    | coe T =>
      simp_rw [Nat.cast_lt, ← Nat.lt_sub_iff_add_lt, ← Finset.mem_range]
      rw [tsum_eq_sum (s := Finset.range (T - L)) fun n hn => ite_eq_right hn,
        Finset.sum_congr rfl fun n hn => ite_eq_left hn]
      simp [← ENat.natCast_sub]
  have hm : ∀ n : ℕ, MeasurableSet {ω | ((n + L : ℕ) : ℕ∞) < meetingTime L W ω} :=
    fun n => hW.measurable_meetingTime (.of_discrete (s := Ioi _))
  calc _ ≤ ∫⁻ x, ∑' n : ℕ, (1 - (∫⁻ v, w v ∂ν) / w x) ^ n
          ∂chainLaw π₀ (independence ν fun e => w e.2 / w e.1) L :=
        lintegral_mono fun x => div_le_tsum_one_sub_pow _ _
    _ = ∑' n : ℕ, ∫⁻ x, (1 - (∫⁻ v, w v ∂ν) / w x) ^ n
          ∂chainLaw π₀ (independence ν fun e => w e.2 / w e.1) L :=
        lintegral_tsum fun n => by fun_prop
    _ ≤ ∑' n : ℕ, μ {ω | ((n + L : ℕ) : ℕ∞) < meetingTime L W ω} :=
        _root_.tsum_le_tsum fun n => independence_tail_ge hw hQ hW hind n
    _ = _ := by
        simp_rw [hsum]
        rw [lintegral_tsum fun n => (measurable_one.indicator (hm n)).aemeasurable]
        simp_rw [lintegral_indicator_one (hm _)]

theorem independence_large_ne_zero (hw : Measurable w)
    (hlarge : ∀ M : ℝ≥0∞, M ≠ ∞ → ν {x | M < w x} ≠ 0) {M : ℝ≥0∞} (hM : M ≠ ∞) (x : E) :
    independence ν (fun e => w e.2 / w e.1) x {x | M < w x} ≠ 0 := by
  have hr : Measurable fun e : E × E => w e.2 / w e.1 := by fun_prop
  rcases eq_or_ne (w x) ∞ with htop | htop
  · have h1 := one_sub_le_independence (ν := ν) hw x
    rw [htop, ENNReal.div_top, tsub_zero] at h1
    refine (zero_lt_one.trans_le (h1.trans (measure_mono ?_))).ne'
    exact singleton_subset_iff.2 (show M < w x from htop ▸ hM.lt_top)
  set A := {v | max M (w x) < w v}
  have hA : MeasurableSet A := measurableSet_lt measurable_const hw
  have hsub : A ⊆ {v | M < w v} := fun v hv => by
    simp only [A, mem_ofPred_eq, max_lt_iff] at hv ⊢
    exact hv.1
  refine ((pos_iff_ne_zero.2 (hlarge _ (max_lt hM.lt_top htop.lt_top).ne)).trans_le
    (le_trans ?_ (measure_mono hsub))).ne'
  rw [independence_apply hr x hA fun h : max M (w x) < w x => (le_max_right _ _).not_gt h,
    ← setLIntegral_one]
  refine setLIntegral_mono' hA fun v (hv : max M (w x) < w v) => le_min le_rfl ?_
  have hlt : w x < w v := (le_max_right _ _).trans_lt hv
  rw [ENNReal.le_div_iff_mul_le (Or.inr (zero_le.trans_lt hlt).ne') (Or.inl htop), one_mul]
  exact hlt.le

/-- **Unbounded weights rule out a geometric tail under every coupling.** Let the weights have a
finite mean under the proposal and exceed every finite `M` with a positive probability, let the
proposal and the start give no mass to single points, let the two chains start independently, and
let the lag be at least 1. Then for every `ρ < 1` and every finite `C` some `n` has `ℙ(τ > n + L) >
C ρ ^ n`. -/
theorem exists_lt_independence_tail [NullSingletonClass π₀] [NullSingletonClass ν]
    (hw : Measurable w) (hm : ∫⁻ v, w v ∂ν ≠ ∞)
    (hlarge : ∀ M : ℝ≥0∞, M ≠ ∞ → ν {x | M < w x} ≠ 0) (hL : 1 ≤ L)
    (hQ : IsCoupling (independence ν fun e => w e.2 / w e.1) Q)
    (hW : IsReplicate (independence ν fun e => w e.2 / w e.1) Q π₀ L μ W)
    (hind : μ.map (W 0) = π₀.prod π₀) {C ρ : ℝ≥0∞} (hC : C ≠ ∞) (hρ : ρ < 1) :
    ∃ n : ℕ, C * ρ ^ n < μ {ω | ((n + L : ℕ) : ℕ∞) < meetingTime L W ω} := by
  set m := ∫⁻ v, w v ∂ν
  set πL := chainLaw π₀ (independence ν fun e => w e.2 / w e.1) L with hπL
  have hpos : ∀ M : ℝ≥0∞, M ≠ ∞ → πL {x | M < w x} ≠ 0 := fun M hM => by
    obtain ⟨s, rfl⟩ := Nat.exists_eq_add_of_le' hL
    have := isMarkovKernel_independence (ν := ν) (show Measurable fun e : E × E => w e.2 / w e.1 by
      fun_prop)
    have hA : MeasurableSet {x | M < w x} := measurableSet_lt measurable_const hw
    rw [hπL, chainLaw, Measure.bind_apply hA (Kernel.aemeasurable _), Ne,
      lintegral_eq_zero_iff (Kernel.measurable_coe _ hA)]
    intro h0
    obtain ⟨x, hx⟩ := h0.exists
    exact independence_large_ne_zero hw hlarge hM x hx
  obtain ⟨σ, hρσ, hσ⟩ := exists_between hρ
  have hσ0 : σ ≠ 0 := (zero_le.trans_lt hρσ).ne'
  have hσt : σ ≠ ∞ := hσ.ne_top
  have h1σ : 1 - σ ≠ 0 := (tsub_pos_of_lt hσ).ne'
  -- where the weight exceeds `m / (1 - σ)`, the chain stays with probability at least `σ`
  set A : Set E := {x | m / (1 - σ) < w x}
  have hstay : ∀ y ∈ A, σ ≤ 1 - m / w y := fun y hy => by
    refine ENNReal.le_sub_of_add_le_left (ENNReal.div_ne_top hm (zero_le.trans_lt hy).ne') ?_
    grw [ENNReal.div_le_of_le_mul' ((ENNReal.div_le_iff h1σ (by simp)).1 (le_of_lt hy)),
      tsub_add_cancel_of_le hσ.le]
  have hlow : ∀ n : ℕ, σ ^ n * πL A ≤ μ {ω | ((n + L : ℕ) : ℕ∞) < meetingTime L W ω} := fun n => by
    grw [← independence_tail_ge hw hQ hW hind n, ← mul_meas_ge_le_lintegral (by fun_prop) (σ ^ n)]
    gcongr
    exact fun y hy => pow_le_pow_left₀ zero_le (hstay _ hy) n
  have hlim := ENNReal.Tendsto.const_mul (a := C) (ENNReal.tendsto_pow_atTop_nhds_zero_of_lt_one
    (ENNReal.div_lt_of_lt_mul (by simpa using hρσ) : ρ / σ < 1)) (Or.inr hC)
  rw [mul_zero] at hlim
  obtain ⟨n, hn⟩ := (hlim.eventually_lt_const
    (pos_iff_ne_zero.2 (hpos _ (ENNReal.div_ne_top hm h1σ)))).exists
  refine ⟨n, lt_of_lt_of_le ?_ (hlow n)⟩
  calc C * ρ ^ n = σ ^ n * (C * (ρ / σ) ^ n) := by
        rw [mul_left_comm, ← mul_pow, ENNReal.mul_div_cancel hσ0 hσt]
    _ < σ ^ n * πL A := ENNReal.mul_lt_mul_right (pow_ne_zero n hσ0) (ENNReal.pow_ne_top hσt) hn

end Independence

end Telescopic
