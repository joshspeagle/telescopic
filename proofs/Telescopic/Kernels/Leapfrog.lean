import Telescopic.Kernels.Metropolis
import Telescopic.Kernels.Reflection

/-!
# The random walk, the Langevin kernels and the HMC trajectory

One leapfrog step takes a position `x` and a momentum `p` to
`x' = x + B (p + h(x) / 2)` and `p' = p + (h(x) + h(x')) / 2`, for a linear map `B` and a function
`h` of the position. The kernels of the package on `ℝ^d` are Metropolis-Hastings steps that draw a
standard Gaussian `p` and propose the end of such steps.

| Kernel | `B` | `h` | Steps |
|---|---|---|---|
| random walk | factor of the proposal covariance | 0 | 1 |
| MALA | `ε C` | `B^T ∇ log f` | 1 |
| tamed MALA | `ε C` | the same, tamed coordinate by coordinate | 1 |
| HMC trajectory | `ε C` | `B^T ∇ log f` | `n_steps` |

Each step leaves the target invariant for every measurable `h`. A gradient that is wrong, tamed or
set to zero therefore costs efficiency and leaves the target alone, as long as it is a function of
the position. The map `B` need not be invertible for this.

The file leaves out floating-point arithmetic, and with it proposals at positions that are not
finite, which the code rejects. The step with a jittered `ε` is an average of such steps, and
`Hmc.lean` treats it.

Code: `RandomWalkProposal`, `LangevinProposal` and `_log_alpha` in
`src/telescopic/kernels/metropolis.py`, `src/telescopic/kernels/tamed_mala.py`, and
`_Leapfrog._trajectory` in `src/telescopic/kernels/hmc.py`.
-/

namespace Telescopic

open MeasureTheory ProbabilityTheory Set
open scoped ENNReal unitInterval

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-! ### The leapfrog map -/

/-- One leapfrog step on a position and a momentum: half a kick by `h`, a move by `B`, and half a
kick at the new position. -/
noncomputable def leap (B : E →L[ℝ] E) (h : E → E) (e : E × E) : E × E :=
  let p := e.2 + (1 / 2 : ℝ) • h e.1
  (e.1 + B p, p + (1 / 2 : ℝ) • h (e.1 + B p))

/-- Change the sign of the momentum. -/
def flip (e : E × E) : E × E := (e.1, -e.2)

variable (B : E →L[ℝ] E) (h : E → E)

omit [InnerProductSpace ℝ E] in
@[simp]
theorem flip_flip (e : E × E) : flip (flip e) = e := by simp [flip]

omit [InnerProductSpace ℝ E] in
@[simp]
theorem flip_fst (e : E × E) : (flip e).1 = e.1 := rfl

omit [InnerProductSpace ℝ E] in
@[simp]
theorem norm_flip_snd (e : E × E) : ‖(flip e).2‖ = ‖e.2‖ := norm_neg _

/-- Leapfrog steps run backward when the momentum changes sign. -/
theorem leap_flip_leap (e : E × E) : leap B h (flip (leap B h e)) = flip e := by
  obtain ⟨x, p⟩ := e
  have h1 : -(p + (1 / 2 : ℝ) • h x + (1 / 2 : ℝ) • h (x + B (p + (1 / 2 : ℝ) • h x))) +
      (1 / 2 : ℝ) • h (x + B (p + (1 / 2 : ℝ) • h x)) = -(p + (1 / 2 : ℝ) • h x) := by abel
  simp only [leap, flip, h1, map_neg, add_neg_cancel_right]
  congr 1
  abel

theorem iterate_leap_flip (n k : ℕ) (hk : k ≤ n) (e : E × E) :
    (leap B h)^[k] (flip ((leap B h)^[n] e)) = flip ((leap B h)^[n - k] e) := by
  induction k with
  | zero => simp
  | succ k ih =>
    rw [Function.iterate_succ_apply', ih (by omega), show n - k = n - (k + 1) + 1 by omega,
      Function.iterate_succ_apply', leap_flip_leap]

/-- The end of `n` leapfrog steps with the sign of its momentum changed. -/
noncomputable def turn (n : ℕ) (e : E × E) : E × E := flip ((leap B h)^[n] e)

theorem turn_turn (n : ℕ) (e : E × E) : turn B h n (turn B h n e) = e := by
  rw [turn, turn, iterate_leap_flip B h n n le_rfl]
  simp

/-- The steps as the code runs them: half a kick, then moves and whole kicks in turn, with half a
kick at the end. The count of moves is `n + 1`. -/
noncomputable def codeTrajectory (n : ℕ) (e : E × E) : E × E :=
  let whole := fun a : E × E => (a.1 + B a.2, a.2 + h (a.1 + B a.2))
  let a := whole^[n] (e.1, e.2 + (1 / 2 : ℝ) • h e.1)
  (a.1 + B a.2, a.2 + (1 / 2 : ℝ) • h (a.1 + B a.2))

/-- The loop of the code gives the end of `n + 1` leapfrog steps. -/
theorem codeTrajectory_eq (n : ℕ) (e : E × E) :
    codeTrajectory B h n e = (leap B h)^[n + 1] e := by
  have key : ∀ k, (fun a : E × E => (a.1 + B a.2, a.2 + h (a.1 + B a.2)))^[k]
      (e.1, e.2 + (1 / 2 : ℝ) • h e.1) =
        (((leap B h)^[k] e).1, ((leap B h)^[k] e).2 + (1 / 2 : ℝ) • h ((leap B h)^[k] e).1) := by
    intro k
    induction k with
    | zero => rfl
    | succ k ih =>
      rw [Function.iterate_succ_apply', ih, Function.iterate_succ_apply']
      simp only [leap, add_assoc, ← add_smul]
      norm_num
  simp only [codeTrajectory, key]
  rw [Function.iterate_succ_apply']
  rfl

variable [MeasurableSpace E] [BorelSpace E]

section Measure

variable [SecondCountableTopology E]

@[fun_prop]
theorem measurable_leap (hh : Measurable h) : Measurable (leap B h) := by
  unfold leap; fun_prop

@[fun_prop]
theorem measurable_iterate_leap (hh : Measurable h) (n : ℕ) : Measurable (leap B h)^[n] :=
  (measurable_leap B h hh).iterate n

end Measure

variable [FiniteDimensional ℝ E]

theorem measurePreserving_leap (hh : Measurable h) :
    MeasurePreserving (leap B h) (volume : Measure (E × E)) volume := by
  have kick : MeasurePreserving (fun e : E × E => (e.1, e.2 + (1 / 2 : ℝ) • h e.1)) := by
    exact (MeasurePreserving.id volume).skew_product (g := fun x p => p + (1 / 2 : ℝ) • h x)
      (by fun_prop) (ae_of_all _ fun x => (measurePreserving_add_right volume _).map_eq)
  have move : MeasurePreserving (fun e : E × E => (e.1 + B e.2, e.2)) := by
    have : MeasurePreserving (fun e : E × E => (e.1, e.2 + B e.1)) := by
      exact (MeasurePreserving.id volume).skew_product (g := fun x p => p + B x)
        (by fun_prop) (ae_of_all _ fun x => (measurePreserving_add_right volume _).map_eq)
    exact Measure.measurePreserving_swap.comp (this.comp Measure.measurePreserving_swap)
  exact kick.comp (move.comp kick)

theorem measurePreserving_turn (hh : Measurable h) (n : ℕ) :
    MeasurePreserving (turn B h n) (volume : Measure (E × E)) volume :=
  ((MeasurePreserving.id volume).prod (Measure.measurePreserving_neg volume)).comp
    ((measurePreserving_leap B h hh).iterate n)

/-! ### The trajectory as a Metropolis-Hastings step -/

/-- The acceptance ratio of a trajectory of `n` steps from the position and momentum `e`. With
`(x', p')` its end, it is `f(x') / f(x) * exp((‖p‖² - ‖p'‖²) / 2)`. It is 0, a rejection, for a
trajectory that meets a point where the target has density 0 at one of its steps. -/
noncomputable def leapRatio (f : E → ℝ≥0∞) (n : ℕ) : E × E → ℝ≥0∞ :=
  {e | ∀ k ∈ Finset.Icc 1 n, f ((leap B h)^[k] e).1 ≠ 0}.indicator fun e =>
    f ((leap B h)^[n] e).1 / f e.1 *
      ENNReal.ofReal (Real.exp ((‖e.2‖ ^ 2 - ‖((leap B h)^[n] e).2‖ ^ 2) / 2))

/-- The trajectory kernel of HMC at a fixed step size. Draw a standard Gaussian momentum, run `n`
leapfrog steps, and accept the end with the ratio `leapRatio`. -/
noncomputable def trajectory (f : E → ℝ≥0∞) (n : ℕ) : Kernel E E :=
  metropolis (Kernel.const E (stdGaussian E)) (fun e => ((leap B h)^[n] e).1) (leapRatio B h f n)

variable {f : E → ℝ≥0∞}

section Parameter

variable {A : Type*} [MeasurableSpace A] {B : A → E →L[ℝ] E} {h : A → E → E} {W : A → E × E}
  (hf : Measurable f) (hW : ∀ k, Measurable fun a => (leap (B a) (h a))^[k] (W a)) (n : ℕ)
include hf hW

omit [FiniteDimensional ℝ E] [BorelSpace E] in
theorem measurableSet_alive :
    MeasurableSet {a | ∀ k ∈ Finset.Icc 1 n, f ((leap (B a) (h a))^[k] (W a)).1 ≠ 0} := by
  simp only [ofPred_forall]
  exact .iInter fun k => .iInter fun _ => hf.comp (hW k).fst (measurableSet_singleton 0).compl

omit [FiniteDimensional ℝ E] in
theorem measurable_leapRatio_comp : Measurable fun a => leapRatio (B a) (h a) f n (W a) := by
  have h0 : Measurable W := hW 0
  have hn := hW n
  exact Measurable.ite (measurableSet_alive hf hW n) (by fun_prop) measurable_const

end Parameter

@[fun_prop]
theorem measurable_leapRatio (hf : Measurable f) (hh : Measurable h) (n : ℕ) :
    Measurable (leapRatio B h f n) :=
  measurable_leapRatio_comp (B := fun _ => B) (h := fun _ => h) (W := fun e => e) hf (by fun_prop) n

/-- The trajectory of HMC is reversible with respect to the target of density `f`, for every
measurable `h`, every linear map `B` and every number of steps. The density is finite and need not
be normalized. A trajectory that leaves the support is rejected, which keeps the balance because the
trajectory run backward visits the same points. -/
theorem isReversible_trajectory (hf : Measurable f) (hf' : ∀ x, f x ≠ ∞) (hh : Measurable h)
    (n : ℕ) : (trajectory B h f n).IsReversible (volume.withDensity f) := by
  have hg : Measurable fun e : E × E => f e.1 * gaussianWeight e.2 := by fun_prop
  refine isReversible_metropolis (S := turn B h n) (measurePreserving_turn B h hh n)
    (turn_turn B h n) hg (fun e => ENNReal.mul_ne_top (hf' _) ENNReal.coe_ne_top) ?_
    (measurableSet_alive (W := fun e => e) hf (measurable_iterate_leap B h hh) n)
    ?_ (by fun_prop) ?_
  · rw [Measure.compProd_const, stdGaussian_eq_withDensity,
      prod_withDensity hf (by fun_prop)]
    rfl
  · intro e he _ hG k hk
    rw [Finset.mem_Icc] at hk
    rw [turn, iterate_leap_flip B h n k hk.2, flip_fst]
    obtain hk' | hk' := eq_or_lt_of_le hk.2
    · simpa [hk'] using left_ne_zero_of_mul he
    · exact hG _ (Finset.mem_Icc.2 ⟨by omega, by omega⟩)
  · refine ae_of_all _ fun e => ?_
    rw [leapRatio]
    congr 1
    ext a
    rw [turn, flip_fst, ← gaussianWeight_div, gaussianWeight_congr (norm_flip_snd _),
      ENNReal.div_eq_inv_mul, ENNReal.div_eq_inv_mul, ENNReal.div_eq_inv_mul,
      ENNReal.mul_inv (Or.inr ENNReal.coe_ne_top)
        (Or.inr (by simpa using (gaussianWeight_pos a.2).ne'))]
    ring

/-- The coupled trajectories of HMC, with one momentum and one uniform for both chains. -/
noncomputable def coupledTrajectory (f : E → ℝ≥0∞) (n : ℕ) : Kernel (E × E) (E × E) :=
  coupledMetropolis (common E (stdGaussian E)) (fun e => ((leap B h)^[n] e).1) (leapRatio B h f n)

/-- Each chain of the coupled trajectories moves by the single trajectory kernel. -/
theorem couples_trajectory (hf : Measurable f) (hh : Measurable h) (n : ℕ) :
    Couples (trajectory B h f n) (coupledTrajectory B h f n) :=
  couples_metropolis (couples_common _) (by fun_prop) (by fun_prop)

/-- The coupled trajectories keep equal states equal. -/
theorem faithful_trajectory (hf : Measurable f) (hh : Measurable h) (n : ℕ) :
    Faithful (coupledTrajectory B h f n) :=
  faithful_metropolis (faithful_common _) (by fun_prop) (by fun_prop)

/-! ### The random walk and the Langevin kernels -/

/-- The Langevin proposal `x' = x + B (h(x) / 2 + z)` from the state and residual `e = (x, z)`. -/
noncomputable def langevinProposal (e : E × E) : E := e.1 + B ((1 / 2 : ℝ) • h e.1 + e.2)

/-- The acceptance ratio of the code's `_log_alpha`, from the residual `z` of the proposal `x'` and
the values of `h` at both ends: `f(x') / f(x) * exp((‖z‖² - ‖z + (h(x) + h(x')) / 2‖²) / 2)`. -/
noncomputable def langevinRatio (f : E → ℝ≥0∞) (e : E × E) : ℝ≥0∞ :=
  let x' := langevinProposal B h e
  f x' / f e.1 *
    ENNReal.ofReal (Real.exp ((‖e.2‖ ^ 2 - ‖e.2 + (1 / 2 : ℝ) • (h e.1 + h x')‖ ^ 2) / 2))

/-- The Langevin kernel for a function `h` of the position. MALA takes `h = B^T ∇ log f`, tamed MALA
its tamed version, and the random walk `h = 0`. -/
noncomputable def langevin (f : E → ℝ≥0∞) : Kernel E E :=
  metropolis (Kernel.const E (stdGaussian E)) (langevinProposal B h) (langevinRatio B h f)

omit [FiniteDimensional ℝ E] in
@[fun_prop]
theorem measurable_langevinProposal [SecondCountableTopology E] (hh : Measurable h) :
    Measurable (langevinProposal B h) := by
  unfold langevinProposal; fun_prop

@[fun_prop]
theorem measurable_langevinRatio (hf : Measurable f) (hh : Measurable h) :
    Measurable (langevinRatio B h f) := by
  unfold langevinRatio; fun_prop

omit [MeasurableSpace E] [BorelSpace E] [FiniteDimensional ℝ E] in
theorem leap_eq_langevin (e : E × E) : leap B h e =
    (langevinProposal B h e, e.2 + (1 / 2 : ℝ) • (h e.1 + h (langevinProposal B h e))) := by
  simp only [leap, langevinProposal, smul_add, add_comm ((1 / 2 : ℝ) • h e.1), add_assoc]

omit [BorelSpace E] in
/-- A Langevin step is a trajectory of one leapfrog step. -/
theorem langevin_eq_trajectory (f : E → ℝ≥0∞) : langevin B h f = trajectory B h f 1 := by
  rw [langevin, trajectory]
  congr 1
  · ext e
    simp [leap_eq_langevin]
  · ext e
    by_cases h0 : f (langevinProposal B h e) = 0 <;>
      simp [leapRatio, langevinRatio, leap_eq_langevin, h0]

/-- The Langevin kernel is reversible with respect to the target of density `f`, for every
measurable `h` and every linear map `B`. The density is finite and need not be normalized. -/
theorem isReversible_langevin (hf : Measurable f) (hf' : ∀ x, f x ≠ ∞) (hh : Measurable h) :
    (langevin B h f).IsReversible (volume.withDensity f) := by
  rw [langevin_eq_trajectory]
  exact isReversible_trajectory B h hf hf' hh 1

/-- The random walk `x' = x + B z` accepts with the ratio `f(x') / f(x)`. -/
noncomputable def randomWalk (f : E → ℝ≥0∞) : Kernel E E :=
  metropolis (Kernel.const E (stdGaussian E)) (fun e => e.1 + B e.2)
    fun e => f (e.1 + B e.2) / f e.1

omit [BorelSpace E] in
theorem randomWalk_eq_langevin (f : E → ℝ≥0∞) : randomWalk B f = langevin B 0 f := by
  rw [randomWalk, langevin]
  congr 1 <;> ext e <;> simp [langevinProposal, langevinRatio]

/-- The random walk is reversible with respect to the target of density `f`, for every linear map
`B`. -/
theorem isReversible_randomWalk (hf : Measurable f) (hf' : ∀ x, f x ≠ ∞) :
    (randomWalk B f).IsReversible (volume.withDensity f) := by
  rw [randomWalk_eq_langevin]
  exact isReversible_langevin B 0 hf hf' measurable_const

/-! ### The reflection coupling of two Langevin steps -/

section Reflection

variable (B : E ≃L[ℝ] E)

/-- The whitened difference of the means of the two proposals, as the code computes it. -/
noncomputable def whitened (p : E × E) : E := B.symm (p.1 - p.2) + (1 / 2 : ℝ) • (h p.1 - h p.2)

/-- The coupled Langevin step. The residuals of the two chains come from the reflection coupling,
and both chains use one uniform to accept. -/
noncomputable def coupledLangevin (f : E → ℝ≥0∞) : Kernel (E × E) (E × E) :=
  coupledMetropolis (reflectionNoise (whitened h B)) (langevinProposal B h) (langevinRatio B h f)

@[fun_prop]
theorem measurable_whitened (hh : Measurable h) : Measurable (whitened h B) := by
  unfold whitened; fun_prop

/-- Each chain of the coupled Langevin step moves by the single step. -/
theorem couples_langevin (hf : Measurable f) (hh : Measurable h) :
    Couples (langevin B h f) (coupledLangevin h B f) :=
  couples_metropolis (couples_reflectionNoise (by fun_prop)) (by fun_prop) (by fun_prop)

/-- The coupled Langevin step keeps equal states equal. -/
theorem faithful_langevin (hf : Measurable f) (hh : Measurable h) :
    Faithful (coupledLangevin h B f) :=
  faithful_metropolis (faithful_reflectionNoise (by fun_prop) (by simp [whitened])) (by fun_prop)
    (by fun_prop)

/-- From states `x` and `y`, the two proposals are equal with a probability that no coupling of the
two proposal laws exceeds, `2 Φ(-‖δ‖ / 2)` for the whitened difference `δ` of their means. -/
theorem isMaximal_langevinProposal (hh : Measurable h) (p : E × E) :
    let γ := moved (reflectionNoise (whitened h B)) (both (langevinProposal B h)) p
    IsMaximal γ ∧ γ {q | q.1 = q.2} = 2 * gaussianReal 0 1 (Iic (-‖whitened h B p‖ / 2)) := by
  have hδ : whitened h B p = B.symm ((p.1 + B ((1 / 2 : ℝ) • h p.1)) -
      (p.2 + B ((1 / 2 : ℝ) • h p.2))) := by
    simp only [whitened, map_sub, map_add, B.symm_apply_apply, smul_sub]
    abel
  have hγ : moved (reflectionNoise (whitened h B)) (both (langevinProposal B h)) p =
      ((stdGaussian E).prod volume).map
        (proposals (p.1 + B ((1 / 2 : ℝ) • h p.1)) (p.2 + B ((1 / 2 : ℝ) • h p.2)) B) := by
    rw [moved_apply _ (by fun_prop), reflectionNoise_apply (by fun_prop),
      Measure.map_map (by fun_prop) (by fun_prop)]
    congr 1
    ext n : 1
    simp [both, proposals, langevinProposal, hδ, add_assoc]
  intro γ
  refine ⟨?_, ?_⟩
  · simp only [γ, hγ]; exact isMaximal_proposals _ _ B
  · simp only [γ, hγ, hδ]; exact prob_proposals _ _ B

end Reflection

end Telescopic
