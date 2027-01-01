import Telescopic.Convergence.Gibbs

/-!
# The Gibbs kernel of a positive density

The package takes a partition of the coordinates into blocks and a full conditional for each. This
file starts from a joint density `f` that is positive at every point of the product of the ranges
of the coordinates. The full conditional of a block then has the density that `f` gives as a
function of the block, divided by its integral over the block. When these integrals are finite at
every point, the results of `Gibbs.lean` hold from every start. The integral over a block can be
infinite at some values of the other coordinates although `f` has a finite integral. There no full
conditional exists, and the results here do not cover such a target.

Code: `src/telescopic/kernels/gibbs.py`.
-/

namespace Telescopic

open MeasureTheory ProbabilityTheory Set
open scoped ENNReal NNReal

variable {κ ι : Type*} [Fintype κ] {α : κ → Type*} [∀ j, MeasurableSpace (α j)] [DecidableEq ι]

/-- Split a state with the coordinates `j` into those outside the block `i` and those in it, where
`b j` is the block of the coordinate `j`. -/
def blockEquiv (α : κ → Type*) [∀ j, MeasurableSpace (α j)] (b : κ → ι) (i : ι) :
    (∀ j, α j) ≃ᵐ (∀ j : {j // ¬ b j = i}, α j) × (∀ j : {j // b j = i}, α j) :=
  (MeasurableEquiv.piEquivPiSubtypeProd α fun j => b j = i).trans .prodComm

/-- The integral of `f` over the block `i`, with the other coordinates `r` fixed. -/
noncomputable def blockMass (ν : ∀ j, Measure (α j)) (f : (∀ j, α j) → ℝ≥0) (b : κ → ι) (i : ι)
    (r : ∀ j : {j // ¬ b j = i}, α j) : ℝ≥0∞ :=
  ∫⁻ z, f ((blockEquiv α b i).symm (r, z)) ∂Measure.pi fun j : {j // b j = i} => ν j

/-- The density of the full conditional of the block `i` for the target density `f`: `f` as a
function of the block, divided by its integral over the block. -/
noncomputable def blockDensity (ν : ∀ j, Measure (α j)) (f : (∀ j, α j) → ℝ≥0) (b : κ → ι) (i : ι)
    (r : ∀ j : {j // ¬ b j = i}, α j) (z : ∀ j : {j // b j = i}, α j) : ℝ≥0 :=
  f ((blockEquiv α b i).symm (r, z)) / (blockMass ν f b i r).toNNReal

omit [Fintype κ] in
instance measurableEq_pi [Countable κ] [∀ j, MeasurableEq (α j)] : MeasurableEq (∀ j, α j) := ⟨by
  have : diagonal (∀ j, α j) = ⋂ j, {q | q.1 j = q.2 j} := by
    ext q; simp [funext_iff]
  rw [this]
  exact .iInter fun j => measurableSet_eq_fun (by fun_prop) (by fun_prop)⟩

omit [Fintype κ] in
/-- Blocks of coordinates divide a state, when every coordinate is in a block of the list. -/
theorem dividesState_blockEquiv {b : κ → ι} {l : List ι} (hl : ∀ j, b j ∈ l) :
    DividesState (blockEquiv α b) l where
  ext x y h := funext fun j => congrFun (h (b j) (hl j)) ⟨j, rfl⟩
  keep i i' hi x z := funext fun ⟨j, hj⟩ => by
    have : ¬ b j = i := fun h => hi (h.symm.trans hj)
    change (if h : b j = i then z ⟨j, h⟩ else x j) = x j
    exact dite_eq_right this

/-- **The full conditionals of a density.** The map `e` splits a state into two parts and takes the
measure `M` to the product of `N` and `m`. Let `f` be a measurable density with respect to `M`, and
let the law `c r`, multiplied by the integral of `z ↦ f (e⁻¹ (r, z))` under `m`, have the density
`z ↦ f (e⁻¹ (r, z))` with respect to `m`. Then `c` is the full conditional of the second part under
the measure with the density `f`. -/
theorem map_withDensity_eq_compProd {X R Y : Type*} [MeasurableSpace X] [MeasurableSpace R]
    [MeasurableSpace Y] (e : X ≃ᵐ R × Y) {M : Measure X} [SFinite M] {N : Measure R} [SFinite N]
    {m : Measure Y} [SFinite m] (hM : M.map e = N.prod m) {f : X → ℝ≥0∞} (hf : Measurable f)
    {c : Kernel R Y} [IsMarkovKernel c] (hc : ∀ r, (∫⁻ z, f (e.symm (r, z)) ∂m) • c r =
      m.withDensity fun z => f (e.symm (r, z))) :
    (M.withDensity f).map e = ((M.withDensity f).map fun x => (e x).1) ⊗ₘ c := by
  have hint : ∀ φ : R × Y → ℝ≥0∞, Measurable φ → ∫⁻ x, φ (e x) ∂M.withDensity f =
      ∫⁻ r, ∫⁻ z, f (e.symm (r, z)) * φ (r, z) ∂m ∂N := fun φ hφ => by
    have hfe : Measurable fun q => f (e.symm q) * φ q := (hf.comp e.symm.measurable).mul hφ
    rw [lintegral_withDensity_eq_lintegral_mul (g := fun x => φ (e x)) _ hf
        (hφ.comp e.measurable), ← lintegral_prod _ hfe.aemeasurable, ← hM,
      lintegral_map hfe e.measurable]
    simp
  refine Measure.ext_of_lintegral _ fun φ hφ => ?_
  have hG : Measurable fun r => ∫⁻ z, φ (r, z) ∂c r := hφ.lintegral_kernel_prod_right'
  rw [lintegral_map hφ e.measurable, Measure.lintegral_compProd hφ, lintegral_map hG (by fun_prop),
    hint φ hφ, hint (fun q => ∫⁻ z, φ (q.1, z) ∂c q.1) (hG.comp measurable_fst)]
  refine lintegral_congr fun r => ?_
  have hfr : Measurable fun z => f (e.symm (r, z)) :=
    hf.comp (e.symm.measurable.comp (by fun_prop))
  dsimp only
  rw [lintegral_mul_const _ hfr, ← smul_eq_mul, ← lintegral_smul_measure, hc,
    lintegral_withDensity_eq_lintegral_mul _ hfr (by fun_prop)]
  rfl

variable {ν : ∀ j, Measure (α j)} [∀ j, SigmaFinite (ν j)] {f : (∀ j, α j) → ℝ≥0} {b : κ → ι}

theorem measurable_blockDensity (hf : Measurable f) (i : ι) :
    Measurable (Function.uncurry (blockDensity ν f b i)) := by
  have h : Measurable fun q => f ((blockEquiv α b i).symm q) :=
    hf.comp (blockEquiv α b i).symm.measurable
  exact h.div ((h.coe_nnreal_ennreal.lintegral_prod_right').ennreal_toNNReal.comp measurable_fst)

omit [∀ j, SigmaFinite (ν j)] in
theorem blockMass_toNNReal_ne_zero {i : ι}
    {c : Kernel (∀ j : {j // ¬ b j = i}, α j) (∀ j : {j // b j = i}, α j)} [IsMarkovKernel c]
    (hc : ∀ r, c r = (Measure.pi fun j : {j // b j = i} => ν j).withDensity
      fun z => (blockDensity ν f b i r z : ℝ≥0∞)) (r : ∀ j : {j // ¬ b j = i}, α j) :
    (blockMass ν f b i r).toNNReal ≠ 0 := fun h0 => by
  have h1 := measure_univ (μ := c r)
  simp [hc, blockDensity, h0] at h1

/-- **The full conditionals exist.** If the density `f` is measurable and its integral over the
block `i` is positive and finite at every value of the other coordinates, there is a kernel whose
laws are probabilities with the densities `blockDensity`. -/
theorem exists_blockConditional (hf : Measurable f) {i : ι}
    (h : ∀ r, blockMass ν f b i r ≠ 0 ∧ blockMass ν f b i r ≠ ∞) :
    ∃ c : Kernel (∀ j : {j // ¬ b j = i}, α j) (∀ j : {j // b j = i}, α j), IsMarkovKernel c ∧
      ∀ r, c r = (Measure.pi fun j : {j // b j = i} => ν j).withDensity
        fun z => (blockDensity ν f b i r z : ℝ≥0∞) := by
  set m := Measure.pi fun j : {j // b j = i} => ν j
  have hd : Measurable (Function.uncurry fun r z => (blockDensity ν f b i r z : ℝ≥0∞)) :=
    (measurable_blockDensity hf i).coe_nnreal_ennreal
  have hc : ∀ r, ((Kernel.const _ m).withDensity fun r z => (blockDensity ν f b i r z : ℝ≥0∞)) r =
      m.withDensity fun z => (blockDensity ν f b i r z : ℝ≥0∞) := fun r => by
    rw [Kernel.withDensity_apply _ hd, Kernel.const_apply]
  refine ⟨_, ⟨fun r => ⟨?_⟩⟩, hc⟩
  have h0 : (blockMass ν f b i r).toNNReal ≠ 0 := (ENNReal.toNNReal_ne_zero).2 (h r)
  have hfr : Measurable fun z => (f ((blockEquiv α b i).symm (r, z)) : ℝ≥0∞) :=
    (hf.comp ((blockEquiv α b i).symm.measurable.comp (by fun_prop))).coe_nnreal_ennreal
  rw [hc, withDensity_apply _ .univ, setLIntegral_univ]
  have hz : ∀ z, (blockDensity ν f b i r z : ℝ≥0∞) =
      f ((blockEquiv α b i).symm (r, z)) * (blockMass ν f b i r)⁻¹ := fun z => by
    rw [blockDensity, ENNReal.coe_div h0, ENNReal.coe_toNNReal (h r).2, div_eq_mul_inv]
  simp_rw [hz]
  rw [lintegral_mul_const _ hfr]
  exact ENNReal.mul_inv_cancel (h r).1 (h r).2

/-- **The Gibbs kernel of a positive density, from every start.** The state has finitely many
coordinates `x j`, each with a σ-finite reference measure `ν j`, and `b j` is the block of the
coordinate `j`. The target density `f` with respect to the product measure is measurable, finite and
positive at every point, and has a finite and positive integral. It need not be normalized. The law
`c i` of each block from the other coordinates is a probability with the density `blockDensity`,
which is `f` divided by its integral over the block. The sweep draws the blocks in the list `l`,
which holds the block of every coordinate, with the package's coupling `"maximal"` and a cap
`0 < η ≤ 1`. The lag is at least 1. From every initial distribution, a single point included,
`RunConverges` holds with the normalized target. -/
theorem runConverges_gibbs_of_density [∀ j, MeasurableEq (α j)] (hf : Measurable f)
    (hf0 : ∀ x, f x ≠ 0) (h0 : ∫⁻ x, f x ∂Measure.pi ν ≠ 0) (h1 : ∫⁻ x, f x ∂Measure.pi ν ≠ ∞)
    {c : ∀ i, Kernel (∀ j : {j // ¬ b j = i}, α j) (∀ j : {j // b j = i}, α j)}
    [∀ i, IsMarkovKernel (c i)]
    (hc : ∀ i r, c i r = (Measure.pi fun j : {j // b j = i} => ν j).withDensity
      fun z => (blockDensity ν f b i r z : ℝ≥0∞)) {l : List ι} (hl : ∀ j, b j ∈ l)
    {η : ℝ≥0} (hη0 : η ≠ 0) (hη : η ≤ 1) {π₀ : Measure (∀ j, α j)} [IsProbabilityMeasure π₀]
    {Ω : Type*} [MeasurableSpace Ω] {L : ℕ} {μ : Measure Ω}
    {W : ℕ → Ω → (∀ j, α j) × (∀ j, α j)}
    (hW : IsReplicate (gibbs (blockEquiv α b) c l) (coupledGibbs (blockEquiv α b)
      (fun i => blockCoupling (measurable_blockDensity hf i) (hc i) hη) l) π₀ L μ W) (hL : 1 ≤ L) :
    RunConverges (gibbs (blockEquiv α b) c l) π₀ (normalized (Measure.pi ν) fun x => f x)
      L μ W := by
  have := isProbabilityMeasure_normalized h0 h1
  refine runConverges_gibbs (dividesState_blockEquiv hl) _ hc (fun i r => ae_of_all _ fun z =>
    div_ne_zero (hf0 _) (blockMass_toNNReal_ne_zero (hc i) r)) (fun i _ => ?_) hη0 hη hW hL
  have hM : (Measure.pi ν).map (blockEquiv α b i) =
      (Measure.pi fun j : {j // ¬ b j = i} => ν j).prod
        (Measure.pi fun j : {j // b j = i} => ν j) :=
    (Measure.measurePreserving_swap.comp
      (measurePreserving_piEquivPiSubtypeProd ν fun j => b j = i)).map_eq
  have h := map_withDensity_eq_compProd (blockEquiv α b i) hM hf.coe_nnreal_ennreal (c := c i)
    fun r => ?_
  · rw [normalized, Measure.map_smul, Measure.map_smul, Measure.compProd_smul_left, ← h] <;>
      fun_prop
  · have hr := blockMass_toNNReal_ne_zero (hc i) r
    have htop : blockMass ν f b i r ≠ ∞ := fun h => hr (by simp [h])
    change blockMass ν f b i r • c i r = _
    have hd : Measurable fun z => (blockDensity ν f b i r z : ℝ≥0∞) :=
      ((measurable_blockDensity hf i).comp measurable_prodMk_left).coe_nnreal_ennreal
    rw [hc, ← withDensity_smul _ hd]
    congr 1
    ext z
    rw [Pi.smul_apply, smul_eq_mul, blockDensity, ENNReal.coe_div hr, ENNReal.coe_toNNReal htop]
    exact ENNReal.mul_div_cancel (fun h => hr (by simp [h])) htop

end Telescopic
