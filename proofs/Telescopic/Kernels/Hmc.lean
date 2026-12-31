import Telescopic.Kernels.Combine
import Telescopic.Kernels.Leapfrog

/-!
# Hamiltonian Monte Carlo as the package runs it

A step of `HMC` is a mixture. It runs a trajectory whose step size is drawn afresh, or it takes a
small random-walk step, which lets chains that have come close meet. The number of leapfrog steps
is fixed before the run and does not depend on the step size drawn. This file puts the results on
trajectories, random walks and mixtures together.

Code: `HMC` and `_Leapfrog` in `src/telescopic/kernels/hmc.py`.
-/

namespace Telescopic

open MeasureTheory ProbabilityTheory Set
open scoped ENNReal unitInterval

/-! ### Finite mixtures -/

section Family

variable {ι X Y : Type*} [MeasurableSpace X] [MeasurableSpace Y] [Countable ι] [MeasurableSpace ι]
  [MeasurableSingletonClass ι]

/-- A countable family of kernels as one kernel that also reads the index. -/
noncomputable def family (K : ι → Kernel X Y) : Kernel (ι × X) Y where
  toFun p := K p.1 p.2
  measurable' := measurable_from_prod_countable_right fun i => (K i).measurable

@[simp]
theorem family_sectR (K : ι → Kernel X Y) (i : ι) : (family K).sectR i = K i := by
  ext x : 1
  rw [Kernel.sectR_apply]
  rfl

theorem isMarkovKernel_family {K : ι → Kernel X Y} (h : ∀ i, IsMarkovKernel (K i)) :
    IsMarkovKernel (family K) :=
  ⟨fun p => (h p.1).isProbabilityMeasure p.2⟩

/-- A mixture with fixed weights of kernels that are reversible with respect to `π` is reversible
with respect to `π`. -/
theorem isReversible_family {ν : Measure ι} [SFinite ν] {π : Measure X} [SFinite π]
    {K : ι → Kernel X X} (h : ∀ i, (K i).IsReversible π) :
    (mixture ν (family K)).IsReversible π :=
  isReversible_mixture fun i => by simpa using h i

/-- A mixture whose chains take the same component couples the mixture, when each component's
coupled step couples that component. -/
theorem couples_family {ν : Measure ι} [SFinite ν] {K : ι → Kernel X Y}
    {Q : ι → Kernel (X × X) (Y × Y)} (h : ∀ i, Couples (K i) (Q i)) :
    Couples (mixture ν (family K)) (mixture ν (family Q)) :=
  couples_mixture fun i => by simpa using h i

theorem faithful_family [MeasurableEq Y] {ν : Measure ι} [SFinite ν]
    {Q : ι → Kernel (X × X) (Y × Y)} (h : ∀ i, Faithful (Q i)) :
    Faithful (mixture ν (family Q)) :=
  faithful_mixture fun i => by simpa using h i

end Family

/-! ### Trajectories with a random step size -/

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]
  [MeasurableSpace E] [BorelSpace E] (C : E →L[ℝ] E) (g : E → E) (f : E → ℝ≥0∞) (n : ℕ)

theorem measurable_iterate_leap_smul {A : Type*} [MeasurableSpace A] (hg : Measurable g) {ε : A → ℝ}
    {W : A → E × E} (hε : Measurable ε) (hW : Measurable W) (k : ℕ) :
    Measurable fun a => (leap (ε a • C) (ε a • g))^[k] (W a) := by
  induction k with
  | zero => exact hW
  | succ k ih =>
    simp only [Function.iterate_succ_apply', leap, smul_apply, Pi.smul_apply]
    fun_prop

/-- The random numbers of a trajectory, `n = (p, u)`, applied at the step size `ε` and the position
`x` of the pair `(ε, x)`. The factor is `ε C` and the scaled gradient `ε g`, with `g = C^T ∇ log f`
in the package. -/
noncomputable def trajectoryMap (q : (ℝ × E) × (E × I)) : E :=
  settle (fun e => ((leap (q.1.1 • C) (q.1.1 • g))^[n] e).1)
    (leapRatio (q.1.1 • C) (q.1.1 • g) f n) (q.1.2, q.2)

variable {f}

theorem measurable_trajectoryMap (hf : Measurable f) (hg : Measurable g) :
    Measurable (trajectoryMap C g f n) := by
  have h1 := measurable_iterate_leap_smul C g hg (ε := fun q : (ℝ × E) × (E × I) => q.1.1)
    (W := fun q => (q.1.2, q.2.1)) (by fun_prop) (by fun_prop)
  unfold trajectoryMap settle
  exact .ite (measurableSet_lt (by fun_prop) (measurable_leapRatio_comp hf h1 n)) (h1 n).fst
    (by fun_prop)

variable (f)

/-- The trajectory kernel as a kernel that also reads the step size. -/
noncomputable def trajectories : Kernel (ℝ × E) E :=
  moved (Kernel.const _ (stdGaussian E) ×ₖ Kernel.const _ volume) (trajectoryMap C g f n)

/-- The coupled trajectories as a kernel that also reads the step size, which both chains share. -/
noncomputable def coupledTrajectories : Kernel (ℝ × (E × E)) (E × E) :=
  moved (Kernel.const _ (stdGaussian E) ×ₖ Kernel.const _ volume) fun q =>
    (trajectoryMap C g f n ((q.1.1, q.1.2.1), q.2), trajectoryMap C g f n ((q.1.1, q.1.2.2), q.2))

variable {f} (hf : Measurable f) (hg : Measurable g)
include hf hg

theorem trajectories_sectR (ε : ℝ) :
    (trajectories C g f n).sectR ε = trajectory (ε • C) (ε • g) f n := by
  ext x : 1
  rw [Kernel.sectR_apply, trajectories, moved_apply _ (measurable_trajectoryMap C g n hf hg),
    trajectory, metropolis, moved_apply _ (measurable_settle (by fun_prop) (by fun_prop))]
  simp only [Kernel.prod_apply, Kernel.const_apply]
  rfl

theorem coupledTrajectories_sectR (ε : ℝ) :
    (coupledTrajectories C g f n).sectR ε = coupledTrajectory (ε • C) (ε • g) f n := by
  ext p : 1
  have ht := measurable_trajectoryMap C g n hf hg
  rw [Kernel.sectR_apply, coupledTrajectories, moved_apply _ (by fun_prop), coupledTrajectory,
    coupledMetropolis_common_apply _ (by fun_prop) (by fun_prop), Kernel.prod_apply,
    Kernel.const_apply, Kernel.const_apply]
  rfl

/-! ### The whole step -/

/-- One step of `HMC`. Draw the component from `γ`, the law of a coin that gives `false` with the
probability of the random-walk step. On `true`, draw a step size from `ν` and run a
trajectory of `n` steps, and on `false` take the random walk with the factor `B`. -/
noncomputable def hmc (C : E →L[ℝ] E) (g : E → E) (f : E → ℝ≥0∞) (n : ℕ) (B : E →L[ℝ] E)
    (ν : Measure ℝ) (γ : Measure Bool) : Kernel E E :=
  mixture γ (family fun b => bif b then mixture ν (trajectories C g f n) else randomWalk B f)

/-- The coupled step of `HMC`. The two chains take the same component. A trajectory shares the step
size, the momentum and the uniform of acceptance. The random walk uses the reflection coupling, and
one uniform. -/
noncomputable def coupledHmc (C : E →L[ℝ] E) (g : E → E) (f : E → ℝ≥0∞) (n : ℕ) (B : E ≃L[ℝ] E)
    (ν : Measure ℝ) (γ : Measure Bool) : Kernel (E × E) (E × E) :=
  mixture γ (family fun b =>
    bif b then mixture ν (coupledTrajectories C g f n) else coupledLangevin 0 B f)

/-- `HMC` is reversible with respect to the target of density `f`, for every law of the step size
that does not depend on the state, every number of leapfrog steps and every measurable `g`. -/
theorem isReversible_hmc (hf' : ∀ x, f x ≠ ∞) (B : E →L[ℝ] E) (ν : Measure ℝ) [SFinite ν]
    (γ : Measure Bool) [SFinite γ] :
    (hmc C g f n B ν γ).IsReversible (volume.withDensity f) := by
  refine isReversible_family fun b => ?_
  cases b
  · exact isReversible_randomWalk B hf hf'
  · refine isReversible_mixture fun ε => ?_
    rw [trajectories_sectR C g n hf hg]
    exact isReversible_trajectory _ _ hf hf' (by fun_prop) n

theorem isMarkovKernel_hmc (B : E →L[ℝ] E) (ν : Measure ℝ) [IsProbabilityMeasure ν]
    (γ : Measure Bool) [IsProbabilityMeasure γ] : IsMarkovKernel (hmc C g f n B ν γ) := by
  have : IsMarkovKernel (trajectories C g f n) :=
    isMarkovKernel_moved _ (measurable_trajectoryMap C g n hf hg)
  have := isMarkovKernel_family (K := fun b =>
    bif b then mixture ν (trajectories C g f n) else randomWalk B f) (Bool.rec
      (isMarkovKernel_metropolis _ (by fun_prop) (by fun_prop)) (isMarkovKernel_mixture _ _))
  exact isMarkovKernel_mixture _ _

/-- A step of `HMC` leaves the target of density `f` invariant. -/
theorem invariant_hmc (hf' : ∀ x, f x ≠ ∞) (B : E →L[ℝ] E) (ν : Measure ℝ)
    [IsProbabilityMeasure ν] (γ : Measure Bool) [IsProbabilityMeasure γ] :
    (hmc C g f n B ν γ).Invariant (volume.withDensity f) := by
  have := isMarkovKernel_hmc C g n hf hg B ν γ
  exact (isReversible_hmc C g n hf hg hf' B ν γ).invariant

/-- Each chain of the coupled step of `HMC` moves by the single step. The factor `B` of the random
walk is invertible. -/
theorem couples_hmc (B : E ≃L[ℝ] E) (ν : Measure ℝ) [SFinite ν]
    (γ : Measure Bool) [SFinite γ] :
    Couples (hmc C g f n B ν γ) (coupledHmc C g f n B ν γ) := by
  refine couples_family fun b => ?_
  cases b
  · simp only [Bool.cond_false, randomWalk_eq_langevin]
    exact couples_langevin 0 B hf measurable_const
  · refine couples_mixture fun ε => ?_
    rw [trajectories_sectR C g n hf hg, coupledTrajectories_sectR C g n hf hg]
    exact couples_trajectory _ _ hf (by fun_prop) n

/-- The coupled step of `HMC` keeps equal states equal. -/
theorem faithful_hmc (B : E ≃L[ℝ] E) (ν : Measure ℝ) [SFinite ν]
    (γ : Measure Bool) [SFinite γ] :
    Faithful (coupledHmc C g f n B ν γ) := by
  refine faithful_family fun b => ?_
  cases b
  · exact faithful_langevin 0 B hf measurable_const
  · refine faithful_mixture fun ε => ?_
    rw [coupledTrajectories_sectR C g n hf hg]
    exact faithful_trajectory _ _ hf (by fun_prop) n

end Telescopic
