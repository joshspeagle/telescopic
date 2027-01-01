import Telescopic.Convergence.Meeting
import Telescopic.Kernels.Combine
import Telescopic.Kernels.Hmc
import Telescopic.Kernels.Rejection
import Telescopic.Kernels.Shared
import Telescopic.Meeting.Floor

/-!
# The kernels of the package can meet from most states

This file proves `MeetsLocally` for the coupled steps of the package. The target has a measurable
density `f` that is finite, has a finite and positive integral, and need not be normalized. It can
be unbounded, it can vanish on part of the space, and it need not be continuous.

On a set where the positions, the drift, `f` and the proposal density are bounded, both proposals
are equal and land in the set with a probability that is bounded below, because the package's
couplings of the proposals are maximal. There both chains accept with a probability of at least a
constant times `f` at the proposal. The mean of this over the set is positive.

Code: `src/telescopic/kernels/`, `src/telescopic/couplings.py`.
-/

namespace Telescopic

open MeasureTheory ProbabilityTheory Set
open scoped ENNReal NNReal unitInterval

/-! ### Metropolis steps whose proposals are often equal -/

section General

variable {X B : Type*} [MeasurableSpace X] [MeasurableEq X] [MeasurableSpace B] [MeasurableEq B]

/-- **Where the equal draws of a maximal coupling fall.** Let `γ` be a maximal coupling of two laws
with densities `p` and `q` with respect to `m`. The two draws are equal and fall in `t` with
probability at least the integral of `min(p, q)` over `t`. -/
theorem setLIntegral_min_le_of_isMaximal {γ : Measure (B × B)} [IsFiniteMeasure γ] {m : Measure B}
    {p q : B → ℝ≥0∞} (hp : Measurable p) (hq : Measurable q)
    (h1 : γ.map Prod.fst = m.withDensity p) (h2 : γ.map Prod.snd = m.withDensity q)
    (hγ : IsMaximal γ) {t : Set B} (ht : MeasurableSet t) :
    ∫⁻ z in t, min (p z) (q z) ∂m ≤ γ {z | z.1 = z.2 ∧ z.1 ∈ t} := by
  have hD : MeasurableSet {z : B × B | z.1 = z.2} := measurableSet_diagonal
  have htot : γ {z | z.1 = z.2} = ∫⁻ z, min (p z) (q z) ∂m := by
    rw [hγ, h1, h2, overlap_withDensity m hp hq]
  -- the equal draws outside `t` have probability at most the integral outside `t`
  have hout : γ {z | z.1 = z.2 ∧ z.1 ∈ tᶜ} ≤ ∫⁻ z in tᶜ, min (p z) (q z) ∂m := by
    set s := {z | p z ≤ q z}
    have hs : MeasurableSet s := measurableSet_le hp hq
    calc γ {z | z.1 = z.2 ∧ z.1 ∈ tᶜ}
        ≤ γ (Prod.fst ⁻¹' (tᶜ ∩ s) ∪ Prod.snd ⁻¹' (tᶜ ∩ sᶜ)) := by
          refine measure_mono fun ⟨a, b⟩ ⟨hab, hz⟩ => ?_
          obtain rfl : a = b := hab
          by_cases h : a ∈ s
          · exact Or.inl ⟨hz, h⟩
          · exact Or.inr ⟨hz, h⟩
      _ ≤ m.withDensity p (tᶜ ∩ s) + m.withDensity q (tᶜ ∩ sᶜ) := by
          refine (measure_union_le _ _).trans_eq ?_
          rw [← Measure.map_apply measurable_fst (ht.compl.inter hs),
            ← Measure.map_apply measurable_snd (ht.compl.inter hs.compl), h1, h2]
      _ = ∫⁻ z in tᶜ, min (p z) (q z) ∂m := by
          rw [withDensity_apply _ (ht.compl.inter hs),
            withDensity_apply _ (ht.compl.inter hs.compl),
            ← lintegral_inter_add_sdiff (μ := m) _ tᶜ hs, sdiff_eq]
          congr 1
          · exact setLIntegral_congr_fun (ht.compl.inter hs) fun z hz => (min_eq_left hz.2).symm
          · exact setLIntegral_congr_fun (ht.compl.inter hs.compl) fun z hz =>
              (min_eq_right (not_le.1 hz.2).le).symm
  have hsplit : γ {z | z.1 = z.2} ≤
      γ {z | z.1 = z.2 ∧ z.1 ∈ t} + γ {z | z.1 = z.2 ∧ z.1 ∈ tᶜ} := by
    refine (measure_mono fun z hz => ?_).trans (measure_union_le _ _)
    exact (em (z.1 ∈ t)).imp (⟨hz, ·⟩) (⟨hz, ·⟩)
  have hfin : ∫⁻ z in tᶜ, min (p z) (q z) ∂m ≠ ∞ :=
    ne_top_of_le_ne_top (htot ▸ measure_ne_top γ _) (setLIntegral_le_lintegral _ _)
  rw [htot, ← lintegral_add_compl _ ht] at hsplit
  exact (ENNReal.add_le_add_iff_right hfin).1 (hsplit.trans (by gcongr))

-- Both chains accept when the shared uniform is below both ratios. If the proposals are equal, the
-- chains are then equal.
theorem le_coupledMetropolis_snd (Γ : Kernel (X × X) (X × X)) [IsSFiniteKernel Γ]
    {r : X × X → ℝ≥0∞} (hr : Measurable r) (x y : X) :
    ∫⁻ z in {z | z.1 = z.2}, min 1 (min (r (x, z.1)) (r (y, z.1))) ∂Γ (x, y) ≤
      coupledMetropolis Γ Prod.snd r (x, y) {z | z.1 = z.2} := by
  have hD : MeasurableSet {z : X × X | z.1 = z.2} := measurableSet_diagonal
  have hm := measurable_settle (next := Prod.snd) measurable_snd hr
  have hb := measurable_both hm
  rw [coupledMetropolis, moved_apply _ hb, sharedUniform_apply,
    Measure.map_map (by fun_prop) (by fun_prop), Measure.map_apply (by fun_prop) hD,
    Measure.prod_apply (hD.preimage (by fun_prop)), ← lintegral_indicator hD]
  refine lintegral_mono fun ⟨v, w⟩ => ?_
  by_cases hvw : v = w
  · subst hvw
    rw [indicator_of_mem (by exact rfl), ← volume_lt]
    refine measure_mono fun u hu => ?_
    obtain ⟨h1, h2⟩ := lt_min_iff.1 (show ENNReal.ofReal u < min (r (x, v)) (r (y, v)) from hu)
    simp [both, settle, h1, h2]
  · rw [indicator_of_notMem (by exact hvw)]
    exact zero_le

/-- **Metropolis steps can meet from most states.** The target has the density `f` with respect to
`m` and a finite, positive mass. Both chains propose the next state itself, from the coupling `Γ`,
and accept by the ratio `r` with one uniform. Suppose that for every `δ > 0` there are a set `C`,
which misses at most `δ` of the target, and an `a > 0` such that for all `x` and `y` in `C`

* the two proposals from `x` and `y` are equal and fall in `t` with probability at least `a m(t)`,
  for every measurable part `t` of `C`, and
* the ratio at a proposal `z` in `C` is at least `a f(z) / f(x)`.

Then chains can meet from most states of the target. -/
theorem meetsLocally_coupledMetropolis {m : Measure X} {f : X → ℝ≥0∞} (hf : Measurable f)
    (hf0 : ∫⁻ x, f x ∂m ≠ 0) (hf1 : ∫⁻ x, f x ∂m ≠ ∞) {Γ : Kernel (X × X) (X × X)}
    [IsSFiniteKernel Γ] {r : X × X → ℝ≥0∞} (hr : Measurable r)
    (h : ∀ δ : ℝ≥0∞, δ ≠ 0 → ∃ C, MeasurableSet C ∧ m.withDensity f Cᶜ ≤ δ ∧ ∃ a : ℝ≥0∞, a ≠ 0 ∧
      ∀ x ∈ C, ∀ y ∈ C,
        (∀ t ⊆ C, MeasurableSet t → a * m t ≤ Γ (x, y) {z | z.1 = z.2 ∧ z.1 ∈ t}) ∧
          ∀ z ∈ C, a * (f z / f x) ≤ r (x, z)) :
    MeetsLocally (coupledMetropolis Γ Prod.snd r) (m.withDensity f) := by
  intro δ hδ
  set π := m.withDensity f
  have : IsFiniteMeasure π := isFiniteMeasure_withDensity hf1
  have hf' : ∀ᵐ x ∂π, f x ≠ ∞ := (withDensity_absolutelyContinuous _ _).ae_le
    ((ae_lt_top hf hf1).mono fun x hx => hx.ne)
  have hπ0 : π univ ≠ 0 := by rwa [withDensity_apply _ .univ, setLIntegral_univ]
  -- a part of `δ` for each of the two bounds, small enough that the set keeps some mass
  obtain ⟨d, hd0, hd1, hd2⟩ : ∃ d : ℝ≥0∞, d ≠ 0 ∧ d + d ≤ δ ∧ d + d < π univ := by
    have hq : π univ / 2 ≠ 0 := ENNReal.div_ne_zero.2 ⟨hπ0, by simp⟩
    refine ⟨min (δ / 2) (π univ / 2 / 2), (lt_min (pos_iff_ne_zero.2 (ENNReal.div_ne_zero.2
      ⟨hδ, by simp⟩)) (pos_iff_ne_zero.2 (ENNReal.div_ne_zero.2 ⟨hq, by simp⟩))).ne', ?_, ?_⟩
    · exact (add_le_add (min_le_left _ _) (min_le_left _ _)).trans (ENNReal.add_halves δ).le
    · refine (add_le_add (min_le_right _ _) (min_le_right _ _)).trans_lt ?_
      rw [ENNReal.add_halves]
      exact ENNReal.half_lt_self hπ0 (measure_ne_top _ _)
  obtain ⟨C, hC, hπC, a, ha, hCa⟩ := h d hd0
  obtain ⟨K, hK⟩ := exists_measure_lt_le (ν := π) hf hf' hd0
  set T : Set X := C ∩ {x | f x ≠ 0 ∧ f x ≤ K} with hT
  have hTm : MeasurableSet T := hC.inter
    ((hf (measurableSet_singleton 0).compl).inter (measurableSet_le hf measurable_const))
  have hTc : π Tᶜ ≤ d + d := by
    have hsub : Tᶜ ⊆ Cᶜ ∪ ({x | f x = 0} ∪ {x | (K : ℝ≥0∞) < f x}) := by
      intro x hx
      by_contra hc
      simp only [mem_union, mem_compl_iff, mem_ofPred_eq, not_or, not_not, not_lt] at hc
      exact hx ⟨hc.1, hc.2.1, hc.2.2⟩
    have h0 : π {x | f x = 0} = 0 := by
      have hz : MeasurableSet {x | f x = 0} := hf (measurableSet_singleton 0)
      rw [withDensity_apply _ hz, setLIntegral_congr_fun hz fun x hx => hx]
      simp
    calc π Tᶜ ≤ π Cᶜ + (π {x | f x = 0} + π {x | (K : ℝ≥0∞) < f x}) :=
          (measure_mono hsub).trans ((measure_union_le _ _).trans
            (add_le_add le_rfl (measure_union_le _ _)))
      _ ≤ d + d := by rw [h0, zero_add]; exact add_le_add hπC hK
  have hπT : π T ≠ 0 := fun h0 => by
    have := measure_add_measure_compl (μ := π) hTm
    rw [h0, zero_add] at this
    exact absurd (this ▸ hTc) (not_le.2 hd2)
  have hmT : m T ≠ 0 := fun h0 => hπT (withDensity_absolutelyContinuous _ _ h0)
  -- the least probability of accepting the proposal `z` from a state in `T`
  set b : X → ℝ≥0∞ := fun z => min 1 (a * (f z / K))
  have hb : Measurable b := by fun_prop
  refine ⟨T, hTm, hTc.trans hd1, a * ∫⁻ z in T, b z ∂m, ?_, fun x hx y hy _ => ?_⟩
  · refine mul_ne_zero ha fun h0 => hmT ?_
    rw [lintegral_eq_zero_iff hb, Filter.EventuallyEq, ae_restrict_iff' hTm] at h0
    refine measure_mono_null (fun z hz => ?_) (ae_iff.1 h0)
    have hpos : b z ≠ 0 := (lt_min one_pos (pos_iff_ne_zero.2 (mul_ne_zero ha
      (ENNReal.div_ne_zero.2 ⟨hz.2.1, ENNReal.natCast_ne_top K⟩)))).ne'
    exact fun hc => hpos (hc hz)
  · have hbr : ∀ w ∈ T, ∀ z ∈ T, b z ≤ min 1 (r (w, z)) := fun w hw z hz =>
      le_min (min_le_left _ _) ((min_le_right _ _).trans ((mul_le_mul_right
        (ENNReal.div_le_div_left hw.2.2 _) a).trans ((hCa w hw.1 w hw.1).2 z hz.1)))
    set D : Set (X × X) := {z | z.1 = z.2 ∧ z.1 ∈ T}
    have hDm : MeasurableSet D := measurableSet_diagonal.inter (measurable_fst hTm)
    have hle : a • m.restrict T ≤ ((Γ (x, y)).restrict D).map Prod.fst := by
      refine Measure.le_iff.2 fun t ht => ?_
      rw [Measure.map_apply measurable_fst ht, Measure.restrict_apply (measurable_fst ht),
        smul_apply, Measure.restrict_apply ht, smul_eq_mul]
      refine ((hCa x hx.1 y hy.1).1 _ (inter_subset_right.trans inter_subset_left)
        (ht.inter hTm)).trans (measure_mono fun z hz => ⟨hz.2.1, hz.1, hz.2.2⟩)
    calc a * ∫⁻ z in T, b z ∂m = ∫⁻ z, b z ∂(a • m.restrict T) := by
          rw [lintegral_smul_measure, smul_eq_mul]
      _ ≤ ∫⁻ z, b z ∂((Γ (x, y)).restrict D).map Prod.fst := lintegral_mono' hle le_rfl
      _ = ∫⁻ z in D, b z.1 ∂Γ (x, y) := lintegral_map hb measurable_fst
      _ ≤ ∫⁻ z in D, min 1 (min (r (x, z.1)) (r (y, z.1))) ∂Γ (x, y) := by
          refine setLIntegral_mono' hDm fun z hz => ?_
          rw [← min_self (1 : ℝ≥0∞), min_min_min_comm]
          exact le_min (hbr x hx _ hz.2) (hbr y hy _ hz.2)
      _ ≤ ∫⁻ z in {z | z.1 = z.2}, min 1 (min (r (x, z.1)) (r (y, z.1))) ∂Γ (x, y) :=
          lintegral_mono_set fun z hz => hz.1
      _ ≤ _ := le_coupledMetropolis_snd Γ hr x y

/-- **One component of a mixture is enough.** Let a mixture of finitely or countably many kernels
give both chains the same component `i`, chosen by the weights `γ`. If chains can meet from most
states of `π` under the coupled step of one component with positive weight, they can do so
under the mixture, whatever the other components do. -/
theorem MeetsLocally.family {ι : Type*} [Countable ι] [MeasurableSpace ι]
    [MeasurableSingletonClass ι] {γ : Measure ι} [SFinite γ] {Q : ι → Kernel (X × X) (X × X)}
    {π : Measure X} {i : ι} (hi : γ {i} ≠ 0) (h : MeetsLocally (Q i) π) :
    MeetsLocally (mixture γ (family Q)) π := by
  intro δ hδ
  obtain ⟨C, hC, hπC, ε, hε0, hε⟩ := h δ hδ
  refine ⟨C, hC, hπC, γ {i} * ε, mul_ne_zero hi hε0, fun x hx y hy hxy =>
    mul_le_mixture _ (fun j hj => ?_) (measurableSet_singleton i)⟩
  obtain rfl : j = i := hj
  exact hε x hx y hy hxy

end General

/-! ### Proposing the next state itself -/

section Moved

variable {X V : Type*} [MeasurableSpace X] [MeasurableSpace V]

-- When the ratio is a function of the state and the proposal, the random numbers behind the
-- proposal do not matter.
theorem metropolis_eq_moved (κ : Kernel X V) [IsSFiniteKernel κ] {next : X × V → X}
    {r : X × X → ℝ≥0∞} (hnext : Measurable next) (hr : Measurable r) :
    metropolis κ next (fun e => r (e.1, next e)) = metropolis (moved κ next) Prod.snd r := by
  ext x : 1
  have h1 := measurable_settle (r := fun e : X × V => r (e.1, next e)) hnext (by fun_prop)
  have h2 := measurable_settle (next := Prod.snd) measurable_snd hr
  rw [metropolis, metropolis, moved_apply _ h1, moved_apply _ h2, Kernel.prod_apply,
    Kernel.prod_apply, Kernel.const_apply, moved_apply _ hnext,
    map_prod_uniform (by fun_prop), Measure.map_map (by fun_prop) (by fun_prop)]
  rfl

theorem coupledMetropolis_eq_moved (Γ : Kernel (X × X) (V × V)) [IsSFiniteKernel Γ]
    {next : X × V → X} {r : X × X → ℝ≥0∞} (hnext : Measurable next) (hr : Measurable r) :
    coupledMetropolis Γ next (fun e => r (e.1, next e)) =
      coupledMetropolis (moved Γ (both next)) Prod.snd r := by
  ext p : 1
  have h1 := measurable_both
    (measurable_settle (r := fun e : X × V => r (e.1, next e)) hnext (by fun_prop))
  have h2 := measurable_both (measurable_settle (next := Prod.snd) measurable_snd hr)
  have h3 := measurable_both hnext
  rw [coupledMetropolis, coupledMetropolis, moved_apply _ h1, moved_apply _ h2,
    sharedUniform_apply, sharedUniform_apply, moved_apply _ h3, map_prod_uniform (by fun_prop),
    Measure.map_map (by fun_prop) (by fun_prop), Measure.map_map (by fun_prop) (by fun_prop),
    Measure.map_map (by fun_prop) (by fun_prop)]
  rfl

end Moved

/-! ### The Langevin kernels and the random walk -/

section Langevin

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]
  [MeasurableSpace E] [BorelSpace E] (B : E ≃L[ℝ] E) (h : E → E)

/-- The residual `z` with which the Langevin proposal from the state `x` is `y`, from the pair
`e = (x, y)`: `B⁻¹ (y - x) - h(x) / 2`. -/
noncomputable def langevinResidual (e : E × E) : E := B.symm (e.2 - e.1) - (1 / 2 : ℝ) • h e.1

omit [FiniteDimensional ℝ E] [MeasurableSpace E] [BorelSpace E] in
theorem langevinResidual_proposal (e : E × E) :
    langevinResidual B h (e.1, langevinProposal B h e) = e.2 := by
  simp [langevinResidual, langevinProposal]

omit [FiniteDimensional ℝ E] [MeasurableSpace E] [BorelSpace E] in
theorem langevinProposal_residual (e : E × E) :
    langevinProposal B h (e.1, langevinResidual B h e) = e.2 := by
  simp [langevinResidual, langevinProposal]

/-- The density at `y` of the Langevin proposal from `x`, for the pair `e = (x, y)`. It is the
standard Gaussian density at the residual, divided by the absolute value of the determinant of
`B`. -/
noncomputable def langevinDensity (e : E × E) : ℝ≥0 :=
  Real.toNNReal |(LinearMap.det (B : E →ₗ[ℝ] E))⁻¹| * gaussianWeight (langevinResidual B h e)

/-- The acceptance ratio of the Langevin step as a function of the state `x` and the proposal `y`,
for the pair `e = (x, y)`. -/
noncomputable def langevinMoveRatio (f : E → ℝ≥0∞) (e : E × E) : ℝ≥0∞ :=
  langevinRatio B h f (e.1, langevinResidual B h e)

variable {h}

@[fun_prop]
theorem measurable_langevinResidual (hh : Measurable h) : Measurable (langevinResidual B h) := by
  unfold langevinResidual; fun_prop

@[fun_prop]
theorem measurable_langevinDensity (hh : Measurable h) : Measurable (langevinDensity B h) := by
  unfold langevinDensity; fun_prop

@[fun_prop]
theorem measurable_langevinMoveRatio {f : E → ℝ≥0∞} (hf : Measurable f) (hh : Measurable h) :
    Measurable (langevinMoveRatio B h f) := by
  unfold langevinMoveRatio; fun_prop

omit [FiniteDimensional ℝ E] [MeasurableSpace E] [BorelSpace E] in
theorem det_pos : 0 < Real.toNNReal |(LinearMap.det (B : E →ₗ[ℝ] E))⁻¹| := by
  have : LinearMap.det (B : E →ₗ[ℝ] E) ≠ 0 := (LinearEquiv.isUnit_det' B.toLinearEquiv).ne_zero
  positivity

/-- The Langevin proposal from `x` has the density `langevinDensity` with respect to Lebesgue
measure. -/
theorem langevinProposal_eq_withDensity (hh : Measurable h) (x : E) :
    moved (Kernel.const E (stdGaussian E)) (langevinProposal B h) x =
      volume.withDensity fun y => (langevinDensity B h (x, y) : ℝ≥0∞) := by
  rw [moved_apply _ (by fun_prop), Kernel.const_apply]
  refine Measure.ext_of_lintegral _ fun φ hφ => ?_
  have hdet : LinearMap.det (B : E →ₗ[ℝ] E) ≠ 0 :=
    (LinearEquiv.isUnit_det' B.toLinearEquiv).ne_zero
  have hB : (volume : Measure E).map B =
      ENNReal.ofReal |(LinearMap.det (B : E →ₗ[ℝ] E))⁻¹| • volume :=
    Measure.map_linearMap_addHaar_eq_smul_addHaar _ hdet
  set G : E → ℝ≥0∞ := fun y => gaussianWeight (langevinResidual B h (x, y)) * φ y
  have hG : Measurable G := by fun_prop
  rw [lintegral_map hφ (by fun_prop), lintegral_stdGaussian (by fun_prop),
    lintegral_withDensity_eq_lintegral_mul _ (by fun_prop) hφ]
  calc ∫⁻ z, gaussianWeight z * φ (langevinProposal B h (x, z))
      = ∫⁻ z, G (langevinProposal B h (x, z)) := by
        refine lintegral_congr fun z => ?_
        simp only [G, langevinResidual_proposal B h (x, z)]
    _ = ∫⁻ z, G (x + B z) := by
        rw [← lintegral_add_left_eq_self (fun z => G (x + B z)) ((1 / 2 : ℝ) • h x)]
        rfl
    _ = ∫⁻ w, G (x + w) ∂(volume : Measure E).map B :=
        (lintegral_map (f := fun w => G (x + w)) (by fun_prop) (by fun_prop)).symm
    _ = ENNReal.ofReal |(LinearMap.det (B : E →ₗ[ℝ] E))⁻¹| * ∫⁻ y, G y := by
        rw [hB, lintegral_smul_measure, lintegral_add_left_eq_self G x, smul_eq_mul]
    _ = _ := by
        rw [← lintegral_const_mul _ hG]
        refine lintegral_congr fun y => ?_
        simp only [G, langevinDensity, Pi.mul_apply, ENNReal.coe_mul, ENNReal.ofReal, mul_assoc]

theorem langevin_eq_metropolis {f : E → ℝ≥0∞} (hf : Measurable f) (hh : Measurable h) :
    langevin B h f = metropolis (moved (Kernel.const E (stdGaussian E)) (langevinProposal B h))
      Prod.snd (langevinMoveRatio B h f) := by
  rw [← metropolis_eq_moved _ (by fun_prop) (by fun_prop), langevin]
  congr 1
  ext e
  rw [langevinMoveRatio, langevinResidual_proposal]

theorem coupledLangevin_eq_coupledMetropolis {f : E → ℝ≥0∞} (hf : Measurable f)
    (hh : Measurable h) : coupledLangevin h B f =
      coupledMetropolis (moved (reflectionNoise (whitened h B)) (both (langevinProposal B h)))
        Prod.snd (langevinMoveRatio B h f) := by
  rw [← coupledMetropolis_eq_moved _ (by fun_prop) (by fun_prop), coupledLangevin]
  congr 1
  ext e
  rw [langevinMoveRatio, langevinResidual_proposal]

theorem isMarkovKernel_langevinProposal (hh : Measurable h) : IsMarkovKernel
    (moved (Kernel.const E (stdGaussian E)) (langevinProposal (B : E →L[ℝ] E) h)) :=
  isMarkovKernel_moved _ (by fun_prop)

/-- The coupled Langevin step with the rejection coupling of the two proposals, for a cap `η ≤ 1`.
`RandomWalk(coupling="maximal")` runs it with `h = 0` and `η = 1`. Both chains use one uniform to
accept. -/
noncomputable def rejectionLangevin (hh : Measurable h) {η : ℝ≥0} (hη : η ≤ 1) (f : E → ℝ≥0∞) :
    Kernel (E × E) (E × E) :=
  have := isMarkovKernel_langevinProposal B hh
  coupledMetropolis (rejectionKernel (p := fun x y => langevinDensity B h (x, y))
    (measurable_langevinDensity B hh) (langevinProposal_eq_withDensity B hh) hη) Prod.snd
      (langevinMoveRatio B h f)

variable {f : E → ℝ≥0∞}

theorem isSFiniteKernel_rejection (hh : Measurable h) {η : ℝ≥0} (hη : η ≤ 1) :
    have := isMarkovKernel_langevinProposal B hh
    IsSFiniteKernel (rejectionKernel (p := fun x y => langevinDensity B h (x, y))
      (measurable_langevinDensity B hh) (langevinProposal_eq_withDensity B hh) hη) := by
  have := isMarkovKernel_langevinProposal B hh
  have := (couples_rejectionKernel (p := fun x y => langevinDensity B h (x, y))
    (measurable_langevinDensity B hh) (langevinProposal_eq_withDensity B hh) hη).isMarkovKernel
  infer_instance

/-- Each chain of the coupled Langevin step with the rejection coupling moves by the single step,
for every `η ≤ 1`. At `h = 0` this is the random walk with the maximal coupling of the code. -/
theorem couples_rejectionLangevin (hf : Measurable f) (hh : Measurable h) {η : ℝ≥0} (hη : η ≤ 1) :
    Couples (langevin B h f) (rejectionLangevin B hh hη f) := by
  have := isMarkovKernel_langevinProposal B hh
  have := isSFiniteKernel_rejection B hh hη
  rw [langevin_eq_metropolis B hf hh]
  exact couples_metropolis (couples_rejectionKernel _ _ hη) measurable_snd (by fun_prop)

theorem langevinDensity_le_and_le [IsFiniteMeasure (volume.withDensity f)]
    (hh : Measurable h) {δ : ℝ≥0∞} (hδ : δ ≠ 0) :
    ∃ C, MeasurableSet C ∧ volume.withDensity f Cᶜ ≤ δ ∧ ∃ a : ℝ≥0∞, a ≠ 0 ∧ ∀ x ∈ C, ∀ y ∈ C,
      a ≤ langevinDensity B h (x, y) ∧ a * (f y / f x) ≤ langevinMoveRatio B h f (x, y) := by
  have hg : Measurable fun x => ‖x‖ₑ + ‖h x‖ₑ := by fun_prop
  obtain ⟨K, hK⟩ := exists_measure_lt_le (ν := volume.withDensity f) hg
    (ae_of_all _ fun x => by simp) hδ
  refine ⟨{x | ‖x‖ₑ + ‖h x‖ₑ ≤ K}, measurableSet_le hg measurable_const, ?_, ?_⟩
  · refine (measure_mono fun x hx => ?_).trans hK
    simpa using hx
  have hbound : ∀ x ∈ {x | ‖x‖ₑ + ‖h x‖ₑ ≤ K}, ‖x‖ ≤ K ∧ ‖h x‖ ≤ K := fun x hx => by
    have h1 := le_self_add.trans (show ‖x‖ₑ + ‖h x‖ₑ ≤ K from hx)
    have h2 := le_add_self.trans (show ‖x‖ₑ + ‖h x‖ₑ ≤ K from hx)
    rw [← ofReal_norm, ← ENNReal.ofReal_natCast, ENNReal.ofReal_le_ofReal_iff (by positivity)]
      at h1 h2
    exact ⟨h1, h2⟩
  set R : ℝ := ‖(B.symm : E →L[ℝ] E)‖ * (2 * K) + K
  have hres : ∀ x ∈ {x | ‖x‖ₑ + ‖h x‖ₑ ≤ K}, ∀ y ∈ {x | ‖x‖ₑ + ‖h x‖ₑ ≤ K},
      ‖langevinResidual B h (x, y)‖ ≤ R := fun x hx y hy => by
    obtain ⟨hx1, hx2⟩ := hbound x hx
    obtain ⟨hy1, -⟩ := hbound y hy
    calc ‖langevinResidual B h (x, y)‖ ≤ ‖B.symm (y - x)‖ + ‖(1 / 2 : ℝ) • h x‖ := norm_sub_le _ _
      _ ≤ ‖(B.symm : E →L[ℝ] E)‖ * ‖y - x‖ + 1 / 2 * ‖h x‖ := by
          gcongr
          · exact (B.symm : E →L[ℝ] E).le_opNorm _
          · rw [norm_smul]; norm_num
      _ ≤ ‖(B.symm : E →L[ℝ] E)‖ * (2 * K) + K := by
          gcongr
          · linarith [norm_sub_le y x]
          · linarith [norm_nonneg (h x)]
  set g : ℝ≥0 := Real.toNNReal
    ((2 * Real.pi) ^ (-(Module.finrank ℝ E : ℝ) / 2) * Real.exp (-R ^ 2 / 2))
  have hg0 : 0 < g := Real.toNNReal_pos.2 (by positivity)
  set k := Real.toNNReal |(LinearMap.det (B : E →ₗ[ℝ] E))⁻¹|
  have hk : 0 < k := det_pos B
  set c : ℝ≥0∞ := ENNReal.ofReal (Real.exp (-(R + K) ^ 2 / 2))
  refine ⟨min ((k * g : ℝ≥0) : ℝ≥0∞) c, (lt_min (ENNReal.coe_pos.2 (mul_pos hk hg0))
    (ENNReal.ofReal_pos.2 (Real.exp_pos _))).ne', fun x hx y hy => ⟨?_, ?_⟩⟩
  · refine (min_le_left _ _).trans (ENNReal.coe_le_coe.2 ?_)
    refine mul_le_mul_right (Real.toNNReal_le_toNNReal ?_) k
    gcongr
    exact hres x hx y hy
  · unfold langevinMoveRatio langevinRatio
    rw [mul_comm]
    simp only [langevinProposal_residual B h (x, y)]
    gcongr
    refine (min_le_right _ _).trans (ENNReal.ofReal_le_ofReal (Real.exp_le_exp.2 ?_))
    have h1 : ‖langevinResidual B h (x, y) + (1 / 2 : ℝ) • (h x + h y)‖ ≤ R + K := by
      refine (norm_add_le _ _).trans (add_le_add (hres x hx y hy) ?_)
      rw [norm_smul]
      have := (norm_add_le (h x) (h y)).trans (add_le_add (hbound x hx).2 (hbound y hy).2)
      norm_num
      linarith
    have h2 := sq_nonneg ‖langevinResidual B h (x, y)‖
    have h3 := pow_le_pow_left₀ (norm_nonneg _) h1 2
    linarith

/-- **MALA, tamed MALA and the random walk can meet from most states.** The target has a
measurable density `f` with a finite and positive integral, normalized or not. The drift `h` is any
measurable function and `B` is invertible. The coupled step uses the reflection coupling of the
proposals and one uniform. -/
theorem meetsLocally_langevin (hf : Measurable f) (h0 : ∫⁻ x, f x ≠ 0) (h1 : ∫⁻ x, f x ≠ ∞)
    (hh : Measurable h) : MeetsLocally (coupledLangevin h B f) (volume.withDensity f) := by
  have := isFiniteMeasure_withDensity h1
  rw [coupledLangevin_eq_coupledMetropolis B hf hh]
  refine meetsLocally_coupledMetropolis hf h0 h1 (by fun_prop) fun δ hδ => ?_
  obtain ⟨C, hC, hπC, a, ha, hCa⟩ := langevinDensity_le_and_le (f := f) B hh hδ
  refine ⟨C, hC, hπC, a, ha, fun x hx y hy => ⟨fun t htC ht => ?_, fun z hz => (hCa x hx z hz).2⟩⟩
  have hΓ := (couples_reflectionNoise (E := E) (δ := whitened h B) (by fun_prop)).moved
    (F := langevinProposal B h) (by fun_prop)
  have := isMarkovKernel_langevinProposal B hh
  have := hΓ.isMarkovKernel
  refine le_trans ?_ (setLIntegral_min_le_of_isMaximal (by fun_prop) (by fun_prop)
    ((hΓ.fst x y).trans (langevinProposal_eq_withDensity B hh x))
    ((hΓ.snd x y).trans (langevinProposal_eq_withDensity B hh y))
    (isMaximal_langevinProposal h B hh (x, y)).1 ht)
  rw [← setLIntegral_const]
  exact setLIntegral_mono' ht fun z hz => le_min (hCa x hx z (htC hz)).1 (hCa y hy z (htC hz)).1

/-- **The same with the rejection coupling,** for every cap `0 < η ≤ 1`. With `h = 0` and `η = 1`
this is `RandomWalk(coupling="maximal")`. -/
theorem meetsLocally_rejectionLangevin (hf : Measurable f) (h0 : ∫⁻ x, f x ≠ 0)
    (h1 : ∫⁻ x, f x ≠ ∞) (hh : Measurable h) {η : ℝ≥0} (hη0 : η ≠ 0)
    (hη : η ≤ 1) : MeetsLocally (rejectionLangevin B hh hη f) (volume.withDensity f) := by
  have := isFiniteMeasure_withDensity h1
  have := isMarkovKernel_langevinProposal B hh
  have := isSFiniteKernel_rejection B hh hη
  refine meetsLocally_coupledMetropolis hf h0 h1 (by fun_prop) fun δ hδ => ?_
  obtain ⟨C, hC, hπC, a, ha, hCa⟩ := langevinDensity_le_and_le (f := f) B hh hδ
  have hle : η * a ≤ a := mul_le_of_le_one_left' (ENNReal.coe_le_one_iff.2 hη)
  refine ⟨C, hC, hπC, η * a, mul_ne_zero (by simpa using hη0) ha, fun x hx y hy =>
    ⟨fun t htC ht => ?_, fun z hz => (mul_le_mul_left hle _).trans (hCa x hx z hz).2⟩⟩
  have hd : MeasurableSet {z : E × E | z.1 = z.2 ∧ z.1 ∈ t} :=
    measurableSet_diagonal.inter (measurable_fst ht)
  have hq (x : E) : Measurable fun y => langevinDensity B h (x, y) := by fun_prop
  have := isProbabilityMeasure_density (langevinProposal_eq_withDensity B hh)
  change _ ≤ rejectionCoupling volume η _ _ _
  rw [← lintegral_indicator_one hd, lintegral_rejectionCoupling (hq x) (hq y) hη
    (measurable_one.indicator hd), ← setLIntegral_const]
  refine le_add_right ?_
  rw [← lintegral_indicator ht]
  refine lintegral_mono fun z => ?_
  by_cases hz : z ∈ t
  · simp only [indicator, hz, mem_ofPred_eq, and_self, ite_true, Pi.one_apply, mul_one]
    push_cast
    exact le_min (by gcongr; exact (hCa x hx z (htC hz)).1) (hle.trans (hCa y hy z (htC hz)).1)
  · simp [hz]

/-- **HMC can meet from most states,** through its random-walk step, which it takes with positive
probability. Nothing is asked of the trajectories beyond measurability of the drift `g`. The target
has a measurable density `f` with a finite and positive integral. -/
theorem meetsLocally_hmc (C : E →L[ℝ] E) (g : E → E) (n : ℕ) (hf : Measurable f)
    (h0 : ∫⁻ x, f x ≠ 0) (h1 : ∫⁻ x, f x ≠ ∞) (ν : Measure ℝ)
    {γ : Measure Bool} [SFinite γ] (hγ : γ {false} ≠ 0) :
    MeetsLocally (coupledHmc C g f n B ν γ) (volume.withDensity f) :=
  .family hγ (meetsLocally_langevin B hf h0 h1 measurable_const)

end Langevin

/-! ### The independence kernel -/

/-- **The independence kernel can meet from most states.** It proposes from the law `ν` and accepts
with the ratio of the weights `w`, which are measurable and have a finite and positive mean under
`ν`. They can be unbounded. The target is `ν` weighted by `w`. The two chains share the
proposal and the uniform. -/
theorem meetsLocally_independence {X : Type*} [MeasurableSpace X] [MeasurableEq X] {ν : Measure X}
    [IsProbabilityMeasure ν] {w : X → ℝ≥0∞} (hw : Measurable w) (h0 : ∫⁻ x, w x ∂ν ≠ 0)
    (h1 : ∫⁻ x, w x ∂ν ≠ ∞) :
    MeetsLocally (sharedIndependence ν fun e => w e.2 / w e.1) (ν.withDensity w) := by
  refine meetsLocally_coupledMetropolis hw h0 h1 (by fun_prop) fun δ _ =>
    ⟨univ, .univ, by simp, 1, one_ne_zero, fun x _ y _ => ⟨fun t _ ht => ?_, fun z _ => by simp⟩⟩
  have hd : MeasurableSet {z : X × X | z.1 = z.2 ∧ z.1 ∈ t} :=
    measurableSet_diagonal.inter (measurable_fst ht)
  rw [common, Kernel.const_apply, Measure.map_apply (by fun_prop) hd, one_mul]
  exact measure_mono fun z hz => ⟨rfl, hz⟩

end Telescopic
