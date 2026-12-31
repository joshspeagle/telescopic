import Telescopic.Convergence.Summary

/-!
# The Gibbs kernel converges and its pairs meet

A sweep of the Gibbs kernel draws the blocks of a state in turn, each from its full conditional
given the current other coordinates. This file takes the conditional of each block to have a density
with respect to one reference measure of the block, positive almost everywhere whatever the other
coordinates are. Then the law of the chain converges to the target from every start, and with the
coupling `"maximal"` of the package the pairs meet with probability 1. The number of blocks is any
finite number, and a sweep may draw a block more than once.

The two chains of a pair are equal after a sweep when each block gives both the same draw. The state
from which a block is drawn holds new values of some blocks and old values of others, and the new
values are then the same in both chains. For a threshold `b > 0`, `shareAbove` is the share of the
paths of a sweep, under one fixed law for each block, on which every conditional density is at least
`b`. For each state it tends to 1 as `b` falls to 0, so it exceeds 3/4 on a set that holds almost
all of the target. From two states in this set, both chains have densities of at least `b` on more
than half of the paths.

The result on the pairs leaves out common random numbers (`"crn"`), under which continuous draws do
not become equal, and `"two-scale"`, which uses them for pairs that are far apart. The convergence
of the law of the chain does not depend on the coupling. No statement gives a rate.

Code: `src/telescopic/kernels/gibbs.py`.
-/

namespace Telescopic

open MeasureTheory ProbabilityTheory Filter Set
open scoped ENNReal NNReal Topology

section Blocks

variable {X ι : Type*} {R Y : ι → Type*} [MeasurableSpace X] [∀ i, MeasurableSpace (R i)]
  [∀ i, MeasurableSpace (Y i)]

/-- A sweep of the Gibbs kernel over the blocks of the list `l`, in this order. The map `e i` splits
a state into the coordinates outside the block `i` and the block, and `c i` gives the law of the
block from the other coordinates. -/
noncomputable def gibbs (e : ∀ i, X ≃ᵐ R i × Y i) (c : ∀ i, Kernel (R i) (Y i)) (l : List ι) :
    Kernel X X :=
  sweep (l.map fun i => redraw (e i) (c i))

/-- The coupled sweep over the blocks of the list `l`. For each block `i`, the two draws come from
the coupling `Γ i` of the laws given the current other coordinates of the two chains. -/
noncomputable def coupledGibbs (e : ∀ i, X ≃ᵐ R i × Y i)
    (Γ : ∀ i, Kernel (R i × R i) (Y i × Y i)) (l : List ι) : Kernel (X × X) (X × X) :=
  sweep (l.map fun i => coupledRedraw (e i) (Γ i))

/-- The blocks of the list `l` divide a state: two states with the same value of each block in `l`
are equal, and a change of one block leaves every other block as it is. -/
structure DividesState (e : ∀ i, X ≃ᵐ R i × Y i) (l : List ι) : Prop where
  /-- The blocks in `l` determine the state. -/
  ext : ∀ x y, (∀ i ∈ l, (e i x).2 = (e i y).2) → x = y
  /-- A new value `z` of the block `i` leaves the block `j` as it is. -/
  keep : ∀ i j, i ≠ j → ∀ x z, (e j ((e i).symm ((e i x).1, z))).2 = (e j x).2

variable {e : ∀ i, X ≃ᵐ R i × Y i} {c : ∀ i, Kernel (R i) (Y i)} {m : ∀ i, Measure (Y i)}
  {p : ∀ i, R i → Y i → ℝ≥0} {Γ : ∀ i, Kernel (R i × R i) (Y i × Y i)} {l : List ι}

theorem isMarkovKernel_gibbs [∀ i, IsMarkovKernel (c i)] : IsMarkovKernel (gibbs e c l) :=
  isMarkovKernel_sweep fun K hK => by
    obtain ⟨i, -, rfl⟩ := List.mem_map.1 hK
    exact isMarkovKernel_redraw _ _

theorem couples_gibbs [∀ i, IsMarkovKernel (c i)] (h : ∀ i, Couples (c i) (Γ i)) :
    Couples (gibbs e c l) (coupledGibbs e Γ l) := by
  have := fun i => (h i).isMarkovKernel
  have hl := couples_sweep (l := l.map fun i => (redraw (e i) (c i), coupledRedraw (e i) (Γ i)))
    fun K hK => by
      obtain ⟨i, -, rfl⟩ := List.mem_map.1 hK
      exact couples_redraw (e i) (h i)
  rw [List.map_map, List.map_map] at hl
  exact hl

/-- A sweep leaves the target invariant when the law of each block in the sweep is its full
conditional: under `π`, the block given the other coordinates has the law `c i`. -/
theorem invariant_gibbs {π : Measure X} [SFinite π] [∀ i, IsMarkovKernel (c i)]
    (h : ∀ i ∈ l, π.map (e i) = (π.map fun x => (e i x).1) ⊗ₘ c i) :
    (gibbs e c l).Invariant π :=
  invariant_sweep fun K hK => by
    obtain ⟨i, hi, rfl⟩ := List.mem_map.1 hK
    exact invariant_redraw (e i) (h i hi)

/-! ### Both chains take the same draws -/

/-- Run one chain through the blocks of a list with draws from the laws `ν i` in place of the
conditionals. This is the probability that the density `g i` of each draw, at the state from which
it is made, is at least `b`. -/
noncomputable def shareAbove (e : ∀ i, X ≃ᵐ R i × Y i) (ν : ∀ i, Measure (Y i))
    (g : ∀ i, R i → Y i → ℝ≥0∞) (b : ℝ≥0∞) : List ι → X → ℝ≥0∞
  | [], _ => 1
  | i :: l, x => ∫⁻ z, {z | b ≤ g i (e i x).1 z}.indicator
      (fun z => shareAbove e ν g b l ((e i).symm ((e i x).1, z))) z ∂ν i

section Share

variable {ν : ∀ i, Measure (Y i)} [∀ i, IsProbabilityMeasure (ν i)] {g : ∀ i, R i → Y i → ℝ≥0∞}

theorem measurable_shareAbove (hg : ∀ i, Measurable (Function.uncurry (g i))) (b : ℝ≥0∞)
    (l : List ι) : Measurable (shareAbove e ν g b l) := by
  induction l with
  | nil => exact measurable_const
  | cons i l ih =>
    have hs : MeasurableSet {q : X × Y i | b ≤ g i (e i q.1).1 q.2} :=
      measurableSet_le measurable_const ((hg i).comp (by fun_prop :
        Measurable fun q : X × Y i => ((e i q.1).1, q.2)))
    have hF : Measurable fun q : X × Y i => shareAbove e ν g b l ((e i).symm ((e i q.1).1, q.2)) :=
      ih.comp ((e i).symm.measurable.comp (by fun_prop))
    exact Measurable.lintegral_prod_right' (hF.indicator hs)

theorem shareAbove_le_one (b : ℝ≥0∞) (l : List ι) (x : X) : shareAbove e ν g b l x ≤ 1 := by
  induction l generalizing x with
  | nil => exact le_rfl
  | cons i l ih =>
    refine (lintegral_mono fun z => ?_).trans_eq (by simp : ∫⁻ _, 1 ∂ν i = 1)
    exact indicator_le' (fun z _ => ih _) (fun _ _ => zero_le) z

-- With a positive density, all draws exceed a small enough threshold.
theorem tendsto_shareAbove (hg : ∀ i, Measurable (Function.uncurry (g i)))
    (hpos : ∀ i r, ∀ᵐ z ∂ν i, g i r z ≠ 0) {b : ℕ → ℝ≥0∞} (hb : Tendsto b atTop (𝓝 0))
    (l : List ι) (x : X) : Tendsto (fun n => shareAbove e ν g (b n) l x) atTop (𝓝 1) := by
  induction l generalizing x with
  | nil => exact tendsto_const_nhds
  | cons i l ih =>
    have hgx : Measurable (g i (e i x).1) := (hg i).comp measurable_prodMk_left
    have h := tendsto_lintegral_of_dominated_convergence (μ := ν i) (f := fun _ => 1) (fun _ => 1)
      (F := fun n => {z | b n ≤ g i (e i x).1 z}.indicator
        fun z => shareAbove e ν g (b n) l ((e i).symm ((e i x).1, z)))
      (fun n => ((measurable_shareAbove hg _ l).comp ((e i).symm.measurable.comp
        (by fun_prop))).indicator (measurableSet_le measurable_const hgx))
      (fun n => ae_of_all _ (indicator_le' (fun z _ => shareAbove_le_one _ _ _)
        fun _ _ => zero_le)) (by simp) ?_
    · simpa [shareAbove] using h
    filter_upwards [hpos i (e i x).1] with z hz
    refine (ih ((e i).symm ((e i x).1, z))).congr' ?_
    filter_upwards [hb.eventually (ge_mem_nhds (pos_iff_ne_zero.2 hz))] with n hn
    rw [indicator_of_mem (by exact hn)]

theorem indicator_add_indicator_sub_le {Z : Type*} {s t : Set Z} {u v : Z → ℝ≥0∞} (hu : u ≤ 1)
    (hv : v ≤ 1) (z : Z) :
    s.indicator u z + t.indicator v z - 1 ≤ (s ∩ t).indicator (fun z => u z + v z - 1) z := by
  have hu := tsub_eq_zero_of_le (hu z)
  have hv := tsub_eq_zero_of_le (hv z)
  rw [Pi.one_apply] at hu hv
  by_cases hs : z ∈ s <;> by_cases ht : z ∈ t <;> simp [hs, ht, hu, hv]

-- From two states that agree on the blocks of `l` outside `l'`, the coupled sweep over `l'` gives
-- equal states with probability at least `(a b) ^ k (u(x) + u(y) - 1)`. Here `k` is the length of
-- `l'`, and `u` is `shareAbove` with the threshold `b`.
theorem le_coupledGibbs [MeasurableEq X] [∀ i, MeasurableEq (Y i)] [∀ i, IsSFiniteKernel (Γ i)]
    (he : DividesState e l) (hg : ∀ i, Measurable (Function.uncurry (g i))) {a b : ℝ≥0∞}
    (hΓ : ∀ i r r' t, MeasurableSet t → a * ∫⁻ z in t, min (g i r z) (g i r' z) ∂ν i ≤
      Γ i (r, r') {z | z.1 = z.2 ∧ z.1 ∈ t}) (l' : List ι) (x y : X)
    (hxy : ∀ j ∈ l, j ∉ l' → (e j x).2 = (e j y).2) :
    (a * b) ^ l'.length * (shareAbove e ν g b l' x + shareAbove e ν g b l' y - 1) ≤
      coupledGibbs e Γ l' (x, y) {z | z.1 = z.2} := by
  induction l' generalizing x y with
  | nil =>
    obtain rfl := he.ext x y fun j hj => hxy j hj (by simp)
    simp [shareAbove, coupledGibbs, sweep, Kernel.id_apply]
  | cons i l' ih =>
    have hD : MeasurableSet {z : X × X | z.1 = z.2} := measurableSet_diagonal
    set r := (e i x).1
    set r' := (e i y).1
    have hgr : ∀ r, Measurable (g i r) := fun r => (hg i).comp measurable_prodMk_left
    -- the chance to end in equal states after both chains take the draw `z`
    set φ : Y i → ℝ≥0∞ := fun z =>
      coupledGibbs e Γ l' ((e i).symm (r, z), (e i).symm (r', z)) {w | w.1 = w.2} with hφ
    have hφm : Measurable φ := (Kernel.measurable_coe _ hD).comp
      (((e i).symm.measurable.comp (by fun_prop)).prodMk ((e i).symm.measurable.comp (by fun_prop)))
    set u : Y i → ℝ≥0∞ := fun z => shareAbove e ν g b l' ((e i).symm (r, z))
    set v : Y i → ℝ≥0∞ := fun z => shareAbove e ν g b l' ((e i).symm (r', z))
    have hum : Measurable u := (measurable_shareAbove hg b l').comp
      ((e i).symm.measurable.comp (by fun_prop))
    have hvm : Measurable v := (measurable_shareAbove hg b l').comp
      ((e i).symm.measurable.comp (by fun_prop))
    have hih : ∀ z, (a * b) ^ l'.length * (u z + v z - 1) ≤ φ z := fun z => by
      refine ih _ _ fun j hj hjl => ?_
      by_cases hji : j = i
      · subst hji; simp
      · rw [he.keep i j (Ne.symm hji), he.keep i j (Ne.symm hji)]
        exact hxy j hj (by simp [hji, hjl])
    set s := {z | b ≤ g i r z}
    set t := {z | b ≤ g i r' z}
    have hs : MeasurableSet s := measurableSet_le measurable_const (hgr r)
    have ht : MeasurableSet t := measurableSet_le measurable_const (hgr r')
    set D : Set (Y i × Y i) := {z | z.1 = z.2}
    have hDm : MeasurableSet D := measurableSet_diagonal
    have hle : a • (ν i).withDensity (fun z => min (g i r z) (g i r' z)) ≤
        ((Γ i (r, r')).restrict D).map Prod.fst := by
      refine Measure.le_iff.2 fun t ht => ?_
      rw [Measure.map_apply measurable_fst ht, Measure.restrict_apply (measurable_fst ht),
        smul_apply, withDensity_apply _ ht, smul_eq_mul]
      exact (hΓ i r r' t ht).trans (measure_mono fun z hz => ⟨hz.2, hz.1⟩)
    have hmin : Measurable fun z => min (g i r z) (g i r' z) := (hgr r).min (hgr r')
    have hstep : ∫⁻ z in D, φ z.1 ∂Γ i (r, r') ≤
        coupledGibbs e Γ (i :: l') (x, y) {z | z.1 = z.2} := by
      have hF : Measurable (both fun q : X × Y i => (e i).symm ((e i q.1).1, q.2)) :=
        measurable_both ((e i).symm.measurable.comp (by fun_prop))
      change _ ≤ (sweep _ ∘ₖ coupledRedraw (e i) (Γ i)) (x, y) _
      rw [Kernel.comp_apply' _ _ _ hD, coupledRedraw, moved_apply _ hF,
        lintegral_map (Kernel.measurable_coe _ hD) (by fun_prop)]
      refine le_trans (le_of_eq ?_) (setLIntegral_le_lintegral D _)
      refine setLIntegral_congr_fun hDm fun ⟨z, w⟩ hz => ?_
      obtain rfl : z = w := hz
      rfl
    refine le_trans ?_ hstep
    calc (a * b) ^ (l'.length + 1) *
          (∫⁻ z, s.indicator u z ∂ν i + ∫⁻ z, t.indicator v z ∂ν i - 1)
        ≤ (a * b) ^ (l'.length + 1) *
            ∫⁻ z, s.indicator u z + t.indicator v z - 1 ∂ν i := by
          gcongr
          rw [← lintegral_add_left (hum.indicator hs)]
          refine le_trans (le_of_eq ?_) (lintegral_sub_le (fun _ => 1) _ measurable_const)
          simp
      _ ≤ (a * b) ^ (l'.length + 1) * ∫⁻ z, (s ∩ t).indicator (fun z => u z + v z - 1) z ∂ν i := by
          gcongr with z
          exact indicator_add_indicator_sub_le (fun z => shareAbove_le_one _ _ _)
            (fun z => shareAbove_le_one _ _ _) z
      _ = a * ∫⁻ z, (s ∩ t).indicator
            (fun z => b * ((a * b) ^ l'.length * (u z + v z - 1))) z ∂ν i := by
          have hm : Measurable fun z => u z + v z - 1 := by fun_prop
          rw [lintegral_indicator (hs.inter ht), lintegral_indicator (hs.inter ht),
            lintegral_const_mul _ (by fun_prop), lintegral_const_mul _ hm]
          ring
      _ ≤ a * ∫⁻ z, min (g i r z) (g i r' z) * φ z ∂ν i := by
          refine mul_le_mul_right (lintegral_mono fun z => ?_) a
          by_cases hz : z ∈ s ∩ t
          · rw [indicator_of_mem hz]
            exact mul_le_mul' (le_min hz.1 hz.2) (hih z)
          · simp [indicator_of_notMem hz]
      _ = ∫⁻ z, φ z ∂(a • (ν i).withDensity fun z => min (g i r z) (g i r' z)) := by
          rw [lintegral_smul_measure, smul_eq_mul,
            lintegral_withDensity_eq_lintegral_mul _ hmin hφm]
          rfl
      _ ≤ ∫⁻ z, φ z ∂((Γ i (r, r')).restrict D).map Prod.fst := lintegral_mono' hle le_rfl
      _ = ∫⁻ z in D, φ z.1 ∂Γ i (r, r') := lintegral_map hφm measurable_fst

end Share

/-- **A sweep can make two chains meet from most states.** The blocks in `l` divide the state. The
law `c i r` of the block `i` from the other coordinates `r` has the density `p i r` with respect to
the measure `m i`. The density is measurable in both arguments together and, for every `r`, positive
at `m i`-almost every point. For some `a > 0` and every measurable set `t`, the two draws of a block
are equal and fall in `t` with probability at least `a` times the integral over `t` of the smaller
of the two densities. Then the coupled sweep has the property `MeetsLocally` for every finite
measure `π`, the target or another one. -/
theorem meetsLocally_coupledGibbs [MeasurableEq X] [∀ i, MeasurableEq (Y i)]
    [∀ i, IsMarkovKernel (c i)] [∀ i, IsSFiniteKernel (Γ i)] (he : DividesState e l)
    (hp : ∀ i, Measurable (Function.uncurry (p i)))
    (hc : ∀ i r, c i r = (m i).withDensity fun z => (p i r z : ℝ≥0∞))
    (hpos : ∀ i r, ∀ᵐ z ∂m i, p i r z ≠ 0) {a : ℝ≥0∞} (ha : a ≠ 0)
    (hΓ : ∀ i r r' t, MeasurableSet t → a * ∫⁻ z in t, min (p i r z) (p i r' z) ∂m i ≤
      Γ i (r, r') {z | z.1 = z.2 ∧ z.1 ∈ t}) (π : Measure X) [IsFiniteMeasure π] :
    MeetsLocally (coupledGibbs e Γ l) π := by
  intro δ hδ
  rcases isEmpty_or_nonempty X with hX | ⟨⟨x₀⟩⟩
  · exact ⟨univ, .univ, by simp, 1, one_ne_zero, fun x => hX.elim x⟩
  have hp' : ∀ i r, Measurable fun z => (p i r z : ℝ≥0∞) := fun i r =>
    ((hp i).comp measurable_prodMk_left).coe_nnreal_ennreal
  -- each block has a probability with the same sets of measure 0 as its reference measure
  set ν : ∀ i, Measure (Y i) := fun i => c i (e i x₀).1
  set w : ∀ i, Y i → ℝ≥0∞ := fun i z => (p i (e i x₀).1 z : ℝ≥0∞)⁻¹
  have hw : ∀ i, Measurable (w i) := fun i => (hp' i _).inv
  have hac : ∀ i, ν i ≪ m i := fun i => by
    simp only [ν, hc]
    exact withDensity_absolutelyContinuous _ _
  have hνm : ∀ i, (ν i).withDensity (w i) = m i := fun i => by
    simp only [ν, hc]
    exact withDensity_inv_same (hp' i _)
      ((hpos i _).mono fun z hz => ENNReal.coe_ne_zero.2 hz) (ae_of_all _ fun _ => by simp)
  set g : ∀ i, R i → Y i → ℝ≥0∞ := fun i r z => w i z * p i r z
  have hg : ∀ i, Measurable (Function.uncurry (g i)) := fun i =>
    ((hw i).comp measurable_snd).mul (hp i).coe_nnreal_ennreal
  have hg0 : ∀ i r, ∀ᵐ z ∂ν i, g i r z ≠ 0 := fun i r => by
    filter_upwards [(hac i).ae_le (hpos i r)] with z hz
    exact mul_ne_zero (ENNReal.inv_ne_zero.2 ENNReal.coe_ne_top) (ENNReal.coe_ne_zero.2 hz)
  have hΓ' : ∀ i r r' t, MeasurableSet t → a * ∫⁻ z in t, min (g i r z) (g i r' z) ∂ν i ≤
      Γ i (r, r') {z | z.1 = z.2 ∧ z.1 ∈ t} := fun i r r' t ht => by
    have hmin := (hp' i r).min (hp' i r')
    refine le_trans (le_of_eq ?_) (hΓ i r r' t ht)
    congr 1
    rw [← hνm i, setLIntegral_withDensity_eq_setLIntegral_mul _ (hw i) hmin ht]
    exact lintegral_congr fun z => (mul_min (w i z) _ _).symm
  -- outside a set of probability at most `δ`, a share above 3/4 of the draws is above `b n`
  set b : ℕ → ℝ≥0∞ := fun n => (n : ℝ≥0∞)⁻¹
  have hb0 : ∀ n, b n ≠ 0 := fun n => by simp [b]
  set u : ℕ → X → ℝ≥0∞ := fun n => shareAbove e ν g (b n) l
  have hum : ∀ n, Measurable (u n) := fun n => measurable_shareAbove hg _ _
  have hlim : Tendsto (fun n => ∫⁻ x, 1 - u n x ∂π) atTop (𝓝 0) := by
    have h := tendsto_lintegral_of_dominated_convergence (μ := π) (f := fun _ => 0) (fun _ => 1)
      (F := fun n x => 1 - u n x) (fun n => measurable_const.sub (hum n))
      (fun n => ae_of_all _ fun x => tsub_le_self) (by simp) (ae_of_all _ fun x => ?_)
    · simpa using h
    · simpa using ENNReal.Tendsto.sub (tendsto_const_nhds (x := (1 : ℝ≥0∞)))
        (tendsto_shareAbove hg hg0 ENNReal.tendsto_inv_nat_nhds_zero l x)
        (Or.inl ENNReal.one_ne_top)
  obtain ⟨n, hn⟩ := (hlim.eventually (ge_mem_nhds (pos_iff_ne_zero.2
    (mul_ne_zero (by simp : (4 : ℝ≥0∞)⁻¹ ≠ 0) hδ)))).exists
  refine ⟨{x | 1 - u n x < 4⁻¹}, measurableSet_lt (measurable_const.sub (hum n)) measurable_const,
    ?_, (a * b n) ^ l.length * 2⁻¹,
    mul_ne_zero (pow_ne_zero _ (mul_ne_zero ha (hb0 n))) (by simp), fun x hx y hy _ => ?_⟩
  · have h := (mul_meas_ge_le_lintegral (μ := π) (measurable_const.sub (hum n)) 4⁻¹).trans hn
    simp only [Set.compl_ofPred, not_lt]
    exact (ENNReal.mul_le_mul_iff_right (by simp) (by simp)).1 h
  · refine le_trans ?_ (le_coupledGibbs (b := b n) he hg hΓ' l x y fun j hj hjl => absurd hj hjl)
    gcongr
    have h1 : 1 ≤ 4⁻¹ + u n x := tsub_le_iff_right.1 (le_of_lt hx)
    have h2 : 1 ≤ 4⁻¹ + u n y := tsub_le_iff_right.1 (le_of_lt hy)
    have h4 : (4 : ℝ≥0∞)⁻¹ + 4⁻¹ = 2⁻¹ := by
      rw [← two_mul, show (4 : ℝ≥0∞) = 2 * 2 by norm_num, ENNReal.mul_inv (by simp) (by simp),
        ← mul_assoc, ENNReal.mul_inv_cancel (by simp) (by simp), one_mul]
    refine ENNReal.le_sub_of_add_le_right ENNReal.one_ne_top ?_
    refine (ENNReal.add_le_add_iff_left (show (2 : ℝ≥0∞)⁻¹ ≠ ∞ by simp)).1 ?_
    calc 2⁻¹ + (2⁻¹ + 1) = (1 : ℝ≥0∞) + 1 := by rw [← add_assoc, ENNReal.inv_two_add_inv_two]
      _ ≤ (4⁻¹ + u n x) + (4⁻¹ + u n y) := add_le_add h1 h2
      _ = 2⁻¹ + (u n x + u n y) := by rw [← h4]; ring

/-- **The same with maximal couplings.** The conditions on the blocks and their densities are those
of `meetsLocally_coupledGibbs`. From every two values of the other coordinates, `Γ i` is a maximal
coupling of the two laws of the block `i`. -/
theorem meetsLocally_coupledGibbs_of_isMaximal [MeasurableEq X] [∀ i, MeasurableEq (Y i)]
    [∀ i, IsMarkovKernel (c i)] (he : DividesState e l)
    (hp : ∀ i, Measurable (Function.uncurry (p i)))
    (hc : ∀ i r, c i r = (m i).withDensity fun z => (p i r z : ℝ≥0∞))
    (hpos : ∀ i r, ∀ᵐ z ∂m i, p i r z ≠ 0) (hΓ : ∀ i, Couples (c i) (Γ i))
    (hmax : ∀ i q, IsMaximal (Γ i q)) (π : Measure X) [IsFiniteMeasure π] :
    MeetsLocally (coupledGibbs e Γ l) π := by
  have := fun i => (hΓ i).isMarkovKernel
  have hp' : ∀ i r, Measurable fun z => (p i r z : ℝ≥0∞) := fun i r =>
    ((hp i).comp measurable_prodMk_left).coe_nnreal_ennreal
  refine meetsLocally_coupledGibbs he hp hc hpos one_ne_zero (fun i r r' t ht => ?_) π
  rw [one_mul]
  exact setLIntegral_min_le_of_isMaximal (hp' i r) (hp' i r') (((hΓ i).fst r r').trans (hc i r))
    (((hΓ i).snd r r').trans (hc i r')) (hmax i _) ht

/-- **One sweep from any state has a density with respect to the target.** The conditions on the
blocks and their densities are those of `meetsLocally_coupledGibbs`, and the sweep leaves the
nonzero measure `π` invariant. Then a set of measure 0 under `π` has probability 0 after one sweep
from every state `x`.

Proof: with positive densities, the laws after a sweep from any two states have the same sets of
probability 0. By invariance, a set of measure 0 under `π` has probability 0 from `π`-almost every
state, so from some state, and therefore from every state. -/
theorem gibbs_absolutelyContinuous [∀ i, IsMarkovKernel (c i)] (he : DividesState e l)
    (hc : ∀ i r, c i r = (m i).withDensity fun z => (p i r z : ℝ≥0∞))
    (hp : ∀ i, Measurable (Function.uncurry (p i)))
    (hpos : ∀ i r, ∀ᵐ z ∂m i, p i r z ≠ 0) {π : Measure X} [NeZero π]
    (hπ : (gibbs e c l).Invariant π) (x : X) : gibbs e c l x ≪ π := by
  have := isMarkovKernel_gibbs (e := e) (c := c) (l := l)
  have hstep : ∀ i l' x s, MeasurableSet s → gibbs e c (i :: l') x s =
      ∫⁻ z, p i (e i x).1 z * gibbs e c l' ((e i).symm ((e i x).1, z)) s ∂m i := by
    intro i l' x s hs
    have hF : Measurable fun q : X × Y i => (e i).symm ((e i q.1).1, q.2) :=
      (e i).symm.measurable.comp (by fun_prop)
    have hm := (Kernel.measurable_coe (gibbs e c l') hs).comp
      (hF.comp (measurable_prodMk_left (x := x)))
    change (gibbs e c l' ∘ₖ redraw (e i) (c i)) x s = _
    rw [Kernel.comp_apply' _ _ _ hs, redraw, moved_apply _ hF,
      lintegral_map (Kernel.measurable_coe _ hs) (by fun_prop), Kernel.comap_apply, hc]
    exact lintegral_withDensity_eq_lintegral_mul _
      ((hp i).comp measurable_prodMk_left).coe_nnreal_ennreal hm
  -- the laws after a sweep from two states have the same sets of probability 0
  have key : ∀ l' x y, (∀ j ∈ l, j ∉ l' → (e j x).2 = (e j y).2) → ∀ s, MeasurableSet s →
      gibbs e c l' y s = 0 → gibbs e c l' x s = 0 := by
    intro l'
    induction l' with
    | nil =>
      intro x y hxy s _ h
      rwa [he.ext x y fun j hj => hxy j hj (by simp)]
    | cons i l' ih =>
      intro x y hxy s hs h
      have hF : Measurable fun z => (e i).symm ((e i y).1, z) :=
        (e i).symm.measurable.comp (by fun_prop)
      rw [hstep i l' _ s hs] at h ⊢
      have hm : Measurable fun z =>
          (p i (e i y).1 z : ℝ≥0∞) * gibbs e c l' ((e i).symm ((e i y).1, z)) s :=
        ((hp i).comp measurable_prodMk_left).coe_nnreal_ennreal.mul
          ((Kernel.measurable_coe _ hs).comp hF)
      rw [lintegral_eq_zero_iff hm] at h
      refine (lintegral_congr_ae ?_).trans lintegral_zero
      filter_upwards [h, hpos i (e i y).1] with z hz hpz
      rw [ih _ ((e i).symm ((e i y).1, z)) (fun j hj hjl => ?_) s hs
        ((mul_eq_zero.1 hz).resolve_left (ENNReal.coe_ne_zero.2 hpz)), mul_zero]
      by_cases hji : j = i
      · subst hji; simp
      · rw [he.keep i j (Ne.symm hji), he.keep i j (Ne.symm hji)]
        exact hxy j hj (by simp [hji, hjl])
  refine Measure.AbsolutelyContinuous.mk fun s hs h0 => ?_
  have h : ∫⁻ y, gibbs e c l y s ∂π = 0 := by
    rw [← Measure.bind_apply hs (Kernel.aemeasurable _), hπ.def, h0]
  obtain ⟨y, hy⟩ := ((lintegral_eq_zero_iff (Kernel.measurable_coe _ hs)).1 h).exists
  exact key l x y (fun j hj hjl => absurd hj hjl) s hs hy

/-! ### Convergence -/

section Coupling

variable {R Y : Type*} [MeasurableSpace R] [MeasurableSpace Y] [MeasurableEq Y] {m : Measure Y}
  [SFinite m] {c : Kernel R Y} [IsMarkovKernel c] {p : R → Y → ℝ≥0}

-- The two draws of the rejection coupling are equal and fall in `t` with probability at least `η`
-- times the integral over `t` of the smaller density.
theorem mul_setLIntegral_min_le_rejectionKernel (hp : Measurable (Function.uncurry p))
    (hc : ∀ r, c r = m.withDensity fun z => (p r z : ℝ≥0∞)) {η : ℝ≥0} (hη : η ≤ 1) (r r' : R)
    {t : Set Y} (ht : MeasurableSet t) : η * ∫⁻ z in t, min (p r z) (p r' z) ∂m ≤
      rejectionKernel hp hc hη (r, r') {z | z.1 = z.2 ∧ z.1 ∈ t} := by
  have hd : MeasurableSet {z : Y × Y | z.1 = z.2 ∧ z.1 ∈ t} :=
    measurableSet_diagonal.inter (measurable_fst ht)
  have hq (r : R) : Measurable (p r) := hp.comp measurable_prodMk_left
  have := isProbabilityMeasure_density hc
  change _ ≤ rejectionCoupling m η _ _ _
  rw [← lintegral_indicator_one hd, lintegral_rejectionCoupling (hq r) (hq r') hη
    (measurable_one.indicator hd), ← lintegral_const_mul _
      ((hq r).coe_nnreal_ennreal.min (hq r').coe_nnreal_ennreal), ← lintegral_indicator ht]
  refine le_add_right (lintegral_mono fun z => ?_)
  by_cases hz : z ∈ t
  · simp only [indicator, hz, mem_ofPred_eq, and_self, ite_true, Pi.one_apply, mul_one]
    norm_cast
    rw [mul_min]
    exact min_le_min le_rfl (mul_le_of_le_one_left' hη)
  · simp [hz]

/-- The coupling of two draws of a block in the package, with the cap `η` of the rejection coupling.
The two chains get one draw when their other coordinates agree, and the rejection coupling of their
two laws otherwise. The law from `r` has the density `p r` with respect to `m`. -/
noncomputable def blockCoupling [MeasurableEq R] (hp : Measurable (Function.uncurry p))
    (hc : ∀ r, c r = m.withDensity fun z => (p r z : ℝ≥0∞)) {η : ℝ≥0} (hη : η ≤ 1) :
    Kernel (R × R) (Y × Y) :=
  oneDrawIfEqual c (rejectionKernel hp hc hη)

variable [MeasurableEq R]

omit [MeasurableEq Y] in
theorem couples_blockCoupling (hp : Measurable (Function.uncurry p))
    (hc : ∀ r, c r = m.withDensity fun z => (p r z : ℝ≥0∞)) {η : ℝ≥0} (hη : η ≤ 1) :
    Couples c (blockCoupling hp hc hη) :=
  couples_oneDrawIfEqual (fun r r' _ => (couples_rejectionKernel hp hc hη).fst r r')
    fun r r' _ => (couples_rejectionKernel hp hc hη).snd r r'

theorem mul_setLIntegral_min_le_blockCoupling (hp : Measurable (Function.uncurry p))
    (hc : ∀ r, c r = m.withDensity fun z => (p r z : ℝ≥0∞)) {η : ℝ≥0} (hη : η ≤ 1) (r r' : R)
    {t : Set Y} (ht : MeasurableSet t) : η * ∫⁻ z in t, min (p r z) (p r' z) ∂m ≤
      blockCoupling hp hc hη (r, r') {z | z.1 = z.2 ∧ z.1 ∈ t} := by
  by_cases h : r = r'
  · subst h
    have hd : MeasurableSet {z : Y × Y | z.1 = z.2 ∧ z.1 ∈ t} :=
      measurableSet_diagonal.inter (measurable_fst ht)
    rw [blockCoupling, oneDrawIfEqual_self, Measure.map_apply (by fun_prop) hd]
    simp only [min_self]
    rw [← withDensity_apply _ ht, ← hc]
    refine (mul_le_of_le_one_left' (ENNReal.coe_le_one_iff.2 hη)).trans
      (measure_mono fun z hz => ⟨rfl, hz⟩)
  · rw [blockCoupling, oneDrawIfEqual_of_ne _ _ h]
    exact mul_setLIntegral_min_le_rejectionKernel hp hc hη r r' ht

end Coupling

/-- **The Gibbs chain converges from every start.** The conditions on the blocks and their densities
are those of `meetsLocally_coupledGibbs`, with s-finite reference measures. The law `c i` of each
block in the sweep is its full conditional under the probability `π`. From every initial
distribution, a single point included, the law of the chain converges to `π` in total variation. -/
theorem tendsto_variation_gibbs [MeasurableEq X] [∀ i, MeasurableEq (Y i)] [∀ i, SFinite (m i)]
    [∀ i, IsMarkovKernel (c i)] (he : DividesState e l)
    (hp : ∀ i, Measurable (Function.uncurry (p i)))
    (hc : ∀ i r, c i r = (m i).withDensity fun z => (p i r z : ℝ≥0∞))
    (hpos : ∀ i r, ∀ᵐ z ∂m i, p i r z ≠ 0) {π₀ π : Measure X} [IsProbabilityMeasure π₀]
    [IsProbabilityMeasure π] (hπ : ∀ i ∈ l, π.map (e i) = (π.map fun x => (e i x).1) ⊗ₘ c i) :
    Tendsto (fun t => variation (chainLaw π₀ (gibbs e c l) t) π) atTop (𝓝 0) := by
  have hinv := invariant_gibbs hπ
  have := isMarkovKernel_gibbs (e := e) (c := c) (l := l)
  have hQ := couples_gibbs (e := e) (l := l) fun i =>
    couples_rejectionKernel (hp i) (hc i) le_rfl
  have := hQ.isMarkovKernel
  have : ∀ i, IsMarkovKernel (rejectionKernel (hp i) (hc i) le_rfl) := fun i =>
    (couples_rejectionKernel (hp i) (hc i) le_rfl).isMarkovKernel
  have hac : ∀ t, chainLaw π₀ (gibbs e c l) (t + 1) ≪ π := fun t => by
    refine Measure.AbsolutelyContinuous.mk fun s hs h0 => ?_
    rw [chainLaw, Measure.bind_apply hs (Kernel.aemeasurable _)]
    simp [gibbs_absolutelyContinuous he hc hp hpos hinv _ h0]
  refine tendsto_variation_chainLaw hQ.isCoupling hinv.def
    (meetsLocally_coupledGibbs he hp hc hpos one_ne_zero (fun i r r' t ht => ?_) π)
    ((tendsto_add_atTop_iff_nat 1).1 (by simp [Measure.singularPart_eq_zero_of_ac (hac _)]))
  exact mul_setLIntegral_min_le_rejectionKernel (hp i) (hc i) le_rfl r r' ht

variable {Ω : Type*} [MeasurableSpace Ω] {L : ℕ} {μ : Measure Ω} {W : ℕ → Ω → X × X}

/-- **What a run of the Gibbs kernel may rely on.** The conditions are those of
`tendsto_variation_gibbs`. The coupled sweep draws each block by the package's coupling
`"maximal"` with a cap `0 < η ≤ 1`, and the lag is at least 1. From every initial distribution, a
single point included, the law of the chain converges to `π`, the pair meets with probability 1, and
the estimates have the properties in `RunConverges`. -/
theorem runConverges_gibbs [MeasurableEq X] [∀ i, MeasurableEq (Y i)] [∀ i, MeasurableEq (R i)]
    [∀ i, SFinite (m i)] [∀ i, IsMarkovKernel (c i)] (he : DividesState e l)
    (hp : ∀ i, Measurable (Function.uncurry (p i)))
    (hc : ∀ i r, c i r = (m i).withDensity fun z => (p i r z : ℝ≥0∞))
    (hpos : ∀ i r, ∀ᵐ z ∂m i, p i r z ≠ 0) {π₀ π : Measure X} [IsProbabilityMeasure π₀]
    [IsProbabilityMeasure π] (hπ : ∀ i ∈ l, π.map (e i) = (π.map fun x => (e i x).1) ⊗ₘ c i)
    {η : ℝ≥0} (hη0 : η ≠ 0) (hη : η ≤ 1)
    (hW : IsReplicate (gibbs e c l) (coupledGibbs e (fun i => blockCoupling (hp i) (hc i) hη) l)
      π₀ L μ W) (hL : 1 ≤ L) :
    RunConverges (gibbs e c l) π₀ π L μ W := by
  have := isMarkovKernel_gibbs (e := e) (c := c) (l := l)
  have hΓ := fun i => couples_blockCoupling (hp i) (hc i) hη
  have := fun i => (hΓ i).isMarkovKernel
  have hQ := couples_gibbs (e := e) (l := l) hΓ
  have := hQ.isMarkovKernel
  exact runConverges_of_variation hQ.isCoupling hW hL
    (meetsLocally_coupledGibbs he hp hc hpos (ENNReal.coe_ne_zero.2 hη0)
      (fun i r r' _ ht => mul_setLIntegral_min_le_blockCoupling (hp i) (hc i) hη r r' ht) π)
    (tendsto_variation_gibbs he hp hc hpos hπ)

end Blocks

end Telescopic
