import Telescopic.Control.CrossFit
import Telescopic.Control.PseudoInverse

/-!
# The rule of the code for the weights

`CrossFit.lean` covers every rule for the weights that is a measurable function of the training rows
and is bounded by a constant times the sum of the `|a_s|`. This file writes down the rule of the
code and proves both properties. The rule computes the least-squares coefficients of `a` on `(1, z)`
through a pseudo-inverse with a relative cutoff. It sets them to 0 after any of four tests on the
training rows.

The numbers are real, so rounding is left out. The largest value `t` of the first test is the
quantile of Student's t distribution in the code. It depends only on the number of rows and
columns, and the results hold for every `t`.

Code: `_cross_fit` and `_guarded_least_squares` in `src/telescopic/control_variates.py`,
`variance_share` in `src/telescopic/diagnostics.py`.
-/

namespace Telescopic

open MeasureTheory

variable {N K : Type*} [Fintype N] [Fintype K]

/-! ### Solving least squares -/

/-- The function `solve` takes a design `z` and values `y` to the least-squares coefficients of `y`
on `(1, z)` through a pseudo-inverse with the relative cutoff `ε`. For every design there is a
singular value decomposition from which `solve` computes them for all `y` by `flooredSolve`, with
the cutoff `ε` times the largest singular value. Nothing is said about which decomposition
`solve` takes. -/
def IsCutoffSolve (ε : ℝ) (solve : (N → K → ℝ) → (N → ℝ) → Option K → ℝ) : Prop :=
  ∀ z, ∃ (k : Type) (_ : Fintype k) (u : k → EuclideanSpace ℝ N) (s : k → ℝ)
    (v : k → EuclideanSpace ℝ (Option K)) (m : ℝ), IsSvd z u s v m ∧
      ∀ y j, solve z y j = flooredSolve u s v (ε * m) (WithLp.toLp 2 y) j

/-- Such a function exists for every nonempty set of training rows. -/
theorem exists_isCutoffSolve [Nonempty N] (ε : ℝ) :
    ∃ solve : (N → K → ℝ) → (N → ℝ) → Option K → ℝ, IsCutoffSolve ε solve := by
  choose k hk u s v m h using fun z : N → K → ℝ => exists_isSvd z
  exact ⟨fun z y j => flooredSolve (u z) (s z) (v z) (ε * m z) (WithLp.toLp 2 y) j, fun z =>
    ⟨k z, hk z, u z, s z, v z, m z, h z, fun _ _ => rfl⟩⟩

variable {ε : ℝ} {solve : (N → K → ℝ) → (N → ℝ) → Option K → ℝ}

theorem IsCutoffSolve.measurable (hs : IsCutoffSolve ε solve) (hε : 0 < ε) (j : Option K)
    {X : Type*} [MeasurableSpace X] {z : X → N → K → ℝ} (hz : Measurable z) {y : X → N → ℝ}
    (hy : Measurable y) : Measurable fun x => solve (z x) (y x) j := by
  choose k hk u s v m h hsol using hs
  simp only [hsol]
  exact (measurable_pi_apply j).comp ((WithLp.measurable_ofLp 2 _).comp
    (measurable_flooredSolve hz ((WithLp.measurable_toLp 2 _).comp hy) (fun x => h (z x)) hε))

theorem IsCutoffSolve.abs_le (hs : IsCutoffSolve ε solve) (hε : 0 < ε) (z : N → K → ℝ) (y : N → ℝ)
    (j : K) : |solve z y (some j)| ≤ ε⁻¹ * ∑ n, |y n| := by
  obtain ⟨k, _, u, s, v, m, h, hsol⟩ := hs z
  have : Nonempty N := by
    obtain ⟨i, -⟩ := h.max
    by_contra hN
    rw [not_nonempty_iff] at hN
    simpa [Subsingleton.elim (u i) 0] using h.left.1 i
  rw [hsol]
  exact abs_flooredSolve_le h.left h.right (fun i => (abs_of_nonneg (h.nonneg i)).trans_le (h.le i))
    hε h.entry _ j

/-! ### The four tests -/

/-- The mean of the values. -/
noncomputable def mean (a : N → ℝ) : ℝ := (∑ n, a n) / Fintype.card N

/-- The sum of the squared deviations from the mean. -/
noncomputable def spread (a : N → ℝ) : ℝ := ∑ n, (a n - mean a) ^ 2

/-- **Test 1.** The mean of the values differs from 0 by more than `t` times its standard error,
`√(spread / (n - 1)) / √n` for `n` values. -/
def FarFromZero (t : ℝ) (a : N → ℝ) : Prop :=
  t * (√(spread a / (Fintype.card N - 1)) / √(Fintype.card N)) < |mean a|

/-- **Test 2.** One value holds more than half of the spread, and the spread exceeds the allowance
`n (ρ |a_n|)²` for rounding at every value. The code takes `ρ` as 8 times the spacing of floating
point numbers at 1. -/
def HeavyTail (ρ : ℝ) (a : N → ℝ) : Prop :=
  (∀ n, Fintype.card N * (ρ * |a n|) ^ 2 < spread a) ∧ ∃ n, spread a / 2 < (a n - mean a) ^ 2

variable [DecidableEq N]

/-- The leverage of the row `n`: the diagonal entry of the design times its pseudo-inverse, whose
column `n` is the solution for the values that are 1 at `n` and 0 elsewhere. -/
noncomputable def leverage (solve : (N → K → ℝ) → (N → ℝ) → Option K → ℝ) (z : N → K → ℝ) (n : N) :
    ℝ :=
  ∑ j : Option K, (j.elim 1 (z n) : ℝ) * solve z (Pi.single n 1) j

/-- The leave-one-out residual of the row `n`: the residual divided by 1 minus the leverage. -/
noncomputable def looResidual (solve : (N → K → ℝ) → (N → ℝ) → Option K → ℝ) (z : N → K → ℝ)
    (y : N → ℝ) (n : N) : ℝ :=
  (y n - ∑ j : Option K, (j.elim 1 (z n) : ℝ) * solve z y j) / (1 - leverage solve z n)

open Classical in
/-- **The weights of the code** for the training rows `x n = (a_n, z_n)`. They are the coefficients
of `z` from `solve`, or 0 in each of these cases:

1. a column of `z` is far from 0 in the mean (`FarFromZero t`),
2. a column of `z` has a heavy tail (`HeavyTail ρ`),
3. a leverage exceeds `1 - η`, or
4. the mean square of the leave-one-out residuals is not below that of the mean alone, which is
   `spread a / n (n / (n - 1))²`. -/
noncomputable def codeWeights (solve : (N → K → ℝ) → (N → ℝ) → Option K → ℝ) (t ρ η : ℝ)
    (x : N → ℝ × (K → ℝ)) (k : K) : ℝ :=
  if (∃ j, FarFromZero t fun n => (x n).2 j) ∨ (∃ j, HeavyTail ρ fun n => (x n).2 j) ∨
      (∃ n, 1 - η < leverage solve (fun n => (x n).2) n) ∨
      spread (fun n => (x n).1) / Fintype.card N *
          ((Fintype.card N : ℝ) / (Fintype.card N - 1)) ^ 2 ≤
        mean fun n => looResidual solve (fun n => (x n).2) (fun n => (x n).1) n ^ 2
  then 0 else solve (fun n => (x n).2) (fun n => (x n).1) (some k)

/-- **The rule of the code meets the conditions of `crossFitEstimate_unbiased`.** Let `solve`
compute least squares through a pseudo-inverse with a relative cutoff `ε > 0`. Then for all values
of the constants `t`, `ρ` and `η` the weights are a measurable function of the training rows, and
each is at most `1 / ε` times the sum of the `|a_n|`. -/
theorem measurable_and_abs_codeWeights_le (hs : IsCutoffSolve ε solve) (hε : 0 < ε) (t ρ η : ℝ) :
    Measurable (codeWeights solve t ρ η) ∧
      ∀ x k, |codeWeights solve t ρ η x k| ≤ ε⁻¹ * ∑ n, |(x n).1| := by
  constructor
  · refine measurable_pi_iff.2 fun k => ?_
    have hz : Measurable fun (x : N → ℝ × (K → ℝ)) n => (x n).2 := by fun_prop
    have hy : Measurable fun (x : N → ℝ × (K → ℝ)) n => (x n).1 := by fun_prop
    have hsol := fun j => hs.measurable hε j hz hy
    have hentry : ∀ n (j : Option K), Measurable fun x : N → ℝ × (K → ℝ) =>
        (j.elim 1 (x n).2 : ℝ) := by
      rintro n (_ | j)
      · exact measurable_const
      · exact (measurable_pi_apply j).comp ((measurable_pi_apply n).snd)
    have hlev : ∀ n, Measurable fun x : N → ℝ × (K → ℝ) =>
        leverage solve (fun n => (x n).2) n := fun n =>
      Finset.measurable_sum _ fun j _ => (hentry n j).mul (hs.measurable hε j hz measurable_const)
    have hres : ∀ n, Measurable fun x : N → ℝ × (K → ℝ) =>
        looResidual solve (fun n => (x n).2) (fun n => (x n).1) n := fun n =>
      (((measurable_pi_apply n).fst).sub (Finset.measurable_sum _ fun j _ =>
        (hentry n j).mul (hsol j))).div (measurable_const.sub (hlev n))
    have hmean : ∀ {a : (N → ℝ × (K → ℝ)) → N → ℝ}, (∀ n, Measurable fun x => a x n) →
        Measurable fun x => mean (a x) := fun h => by unfold mean; fun_prop
    have hspread : ∀ {a : (N → ℝ × (K → ℝ)) → N → ℝ}, (∀ n, Measurable fun x => a x n) →
        Measurable fun x => spread (a x) := fun h => by
      have := hmean h
      unfold spread; fun_prop
    have hcol : ∀ j n, Measurable fun x : N → ℝ × (K → ℝ) => (x n).2 j := fun j n => by fun_prop
    have h1 := fun j => hmean (hcol j)
    have h2 := fun j => hspread (hcol j)
    have h3 := hspread (a := fun x n => (x n).1) fun n => by fun_prop
    have h4 := hmean (a := fun x n =>
      looResidual solve (fun n => (x n).2) (fun n => (x n).1) n ^ 2) fun n => (hres n).pow_const 2
    refine Measurable.ite ?_ measurable_const (hsol (some k))
    simp only [Set.ofPred_or, Set.ofPred_exists]
    refine .union (.iUnion fun j => ?_) (.union (.iUnion fun j => ?_)
      (.union (.iUnion fun n => measurableSet_lt measurable_const (hlev n))
        (measurableSet_le (by fun_prop) h4)))
    · exact measurableSet_lt (by fun_prop) (by fun_prop)
    · simp only [HeavyTail, Set.ofPred_and, Set.ofPred_forall, Set.ofPred_exists]
      exact .inter (.iInter fun n => measurableSet_lt (by fun_prop) (h2 j))
        (.iUnion fun n => measurableSet_lt (by fun_prop) (by fun_prop))
  · intro x k
    unfold codeWeights
    split_ifs
    · rw [abs_zero]
      positivity
    · exact hs.abs_le hε _ _ k

end Telescopic
