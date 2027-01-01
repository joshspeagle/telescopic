import Telescopic.Convergence.GibbsDensity
import Telescopic.Estimator.Existence

/-!
# An example for the Gibbs kernel

The target on the cube `[0, 1]^κ` has a density proportional to `1 + ∏ x j`, under which the
coordinates are dependent. Every condition of `runConverges_gibbs_of_density` holds for every
partition of the coordinates into blocks and every start.
-/

namespace Telescopic.Example

open MeasureTheory ProbabilityTheory
open scoped ENNReal NNReal unitInterval

variable {κ ι : Type*} [Fintype κ] [DecidableEq ι]

/-- The density `1 + ∏ x j` on the cube, which is not normalized. -/
noncomputable def cubeDensity (x : κ → I) : ℝ≥0 := 1 + ∏ j, Real.toNNReal (x j)

theorem measurable_cubeDensity : Measurable (cubeDensity : (κ → I) → ℝ≥0) := by
  unfold cubeDensity; fun_prop

theorem one_le_cubeDensity (x : κ → I) : 1 ≤ cubeDensity x := le_self_add

theorem cubeDensity_le (x : κ → I) : cubeDensity x ≤ 2 := by
  have h : ∏ j, Real.toNNReal (x j) ≤ 1 := Finset.prod_le_one fun j _ =>
    Real.toNNReal_le_one.2 (unitInterval.le_one (x j))
  calc cubeDensity x ≤ 1 + 1 := add_le_add le_rfl h
    _ = 2 := by norm_num

theorem lintegral_cubeDensity_comp {Z : Type*} [MeasurableSpace Z] (m : Measure Z)
    [IsProbabilityMeasure m] (F : Z → κ → I) :
    ∫⁻ z, cubeDensity (F z) ∂m ≠ 0 ∧ ∫⁻ z, cubeDensity (F z) ∂m ≠ ∞ := by
  constructor
  · refine (zero_lt_one.trans_le ?_).ne'
    calc (1 : ℝ≥0∞) = ∫⁻ _, 1 ∂m := by simp
      _ ≤ _ := lintegral_mono fun z => ENNReal.one_le_coe_iff.2 (one_le_cubeDensity _)
  · refine ne_top_of_le_ne_top (ENNReal.ofNat_ne_top (n := 2)) ?_
    calc ∫⁻ z, cubeDensity (F z) ∂m ≤ ∫⁻ _, 2 ∂m :=
          lintegral_mono fun z => ENNReal.coe_le_coe.2 (cubeDensity_le (F z))
      _ = 2 := by simp

/-- **A Gibbs sampler on the cube.** The target has a density proportional to `1 + ∏ x j` on the
cube, `b` gives the block of each coordinate, and the sweep `l` holds every block. For every initial
distribution, a single point included, every cap `0 < η ≤ 1` and every lag `L ≥ 1`, the full
conditionals and a replicate exist, and `RunConverges` holds for it. -/
theorem exists_gibbs_cube (b : κ → ι) {l : List ι} (hl : ∀ j, b j ∈ l) {η : ℝ≥0} (hη0 : η ≠ 0)
    (hη : η ≤ 1) (π₀ : Measure (κ → I)) [IsProbabilityMeasure π₀] {L : ℕ} (hL : 1 ≤ L) :
    ∃ (c : ∀ i, Kernel ({j // ¬ b j = i} → I) ({j // b j = i} → I)) (_ : ∀ i, IsMarkovKernel (c i))
      (hc : ∀ i r, c i r = (Measure.pi fun _ : {j // b j = i} => volume).withDensity
        fun z => (blockDensity (fun _ => volume) cubeDensity b i r z : ℝ≥0∞))
      (μ : Measure (ℕ → (κ → I) × (κ → I))),
      IsReplicate (gibbs (blockEquiv (fun _ => I) b) c l) (coupledGibbs (blockEquiv (fun _ => I) b)
        (fun i => blockCoupling (measurable_blockDensity measurable_cubeDensity i) (hc i) hη) l)
        π₀ L μ (fun t ω => ω t) ∧
      RunConverges (gibbs (blockEquiv (fun _ => I) b) c l) π₀
        (normalized (Measure.pi fun _ => volume) fun x => cubeDensity x) L μ (fun t ω => ω t) := by
  choose c hcm hc using fun i => exists_blockConditional (ν := fun _ : κ => (volume : Measure I))
    (b := b) (i := i) measurable_cubeDensity fun r => lintegral_cubeDensity_comp _ _
  have hQ := couples_gibbs (e := blockEquiv (fun _ : κ => I) b) (l := l) fun i =>
    couples_blockCoupling (measurable_blockDensity measurable_cubeDensity i) (hc i) hη
  have : IsMarkovKernel (gibbs (blockEquiv (fun _ : κ => I) b) c l) := isMarkovKernel_gibbs
  have := hQ.isMarkovKernel
  obtain ⟨μ, hW, -⟩ := exists_isReplicate (gibbs (blockEquiv (fun _ : κ => I) b) c l)
    (coupledGibbs (blockEquiv (fun _ : κ => I) b) (fun i =>
      blockCoupling (measurable_blockDensity measurable_cubeDensity i) (hc i) hη) l) π₀ L
  have h := lintegral_cubeDensity_comp (Measure.pi fun _ : κ => (volume : Measure I)) id
  exact ⟨c, hcm, hc, μ, hW, runConverges_gibbs_of_density measurable_cubeDensity
    (fun x => (zero_lt_one.trans_le (one_le_cubeDensity x)).ne') h.1 h.2 hc hl hη0 hη hW hL⟩

end Telescopic.Example
