import Telescopic.Control.Rule

/-!
# Least squares when the cutoff removes nothing

The code solves least squares through a pseudo-inverse that treats small singular values as 0. When
every singular value is above the cutoff, its solution satisfies the normal equations, which say
that the residual is orthogonal to every column of the design. This file proves that, and derives
from the normal equations how far the solution can be from any other vector of coefficients, how
large a column of the pseudo-inverse can be, and how large a leverage can be.

The condition is stated through two constants `l` and `L` that bound the squared length of the
design times `w` from below and above by `l |w|²` and `L |w|²`. The singular values are then between
`√l` and `√L`, and none is removed by the relative cutoff `ε` if `ε² L < l`.

Code: `_guarded_least_squares` in `src/telescopic/control_variates.py`.
-/

namespace Telescopic

open Finset
open scoped RealInnerProductSpace

variable {N K : Type*} [Fintype N] [Fintype K]

/-- The row `(1, z)` of the design times the coefficients `w`. -/
def rowDot (z : K → ℝ) (w : Option K → ℝ) : ℝ := ∑ j : Option K, (j.elim 1 z : ℝ) * w j

/-- The squared length `1 + ∑ k, z_k²` of the row `(1, z)` of the design. -/
def rowSq (z : K → ℝ) : ℝ := ∑ j : Option K, (j.elim 1 z : ℝ) ^ 2

theorem rowSq_eq (z : K → ℝ) : rowSq z = 1 + ∑ k, z k ^ 2 := by simp [rowSq, Fintype.sum_option]

theorem rowDot_eq (z : K → ℝ) (w : Option K → ℝ) :
    rowDot z w = w none + ∑ k, z k * w (some k) := by simp [rowDot, Fintype.sum_option]

theorem rowDot_sub (z : K → ℝ) (w w' : Option K → ℝ) :
    rowDot z (w - w') = rowDot z w - rowDot z w' := by
  simp [rowDot, mul_sub, sum_sub_distrib]

omit [Fintype K] in
theorem measurable_entry (j : Option K) : Measurable fun z : K → ℝ => (j.elim 1 z : ℝ) := by
  rcases j with _ | k
  exacts [measurable_const, measurable_pi_apply k]

theorem measurable_rowDot {X : Type*} [MeasurableSpace X] {z : X → K → ℝ} {w : X → Option K → ℝ}
    (hz : Measurable z) (hw : Measurable w) : Measurable fun x => rowDot (z x) (w x) :=
  Finset.measurable_sum _ fun j _ =>
    ((measurable_entry j).comp hz).mul ((measurable_pi_apply j).comp hw)

theorem sq_rowDot_le (z : K → ℝ) (w : Option K → ℝ) : rowDot z w ^ 2 ≤ rowSq z * ∑ j, w j ^ 2 :=
  sum_mul_sq_le_sq_mul_sq _ _ _

variable {ε : ℝ} {solve : (N → K → ℝ) → (N → ℝ) → Option K → ℝ}

/-- **The normal equations.** Let `solve` compute least squares through a pseudo-inverse with the
relative cutoff `ε`. Suppose that the squared length of the design times `w` is between `l |w|²` and
`L |w|²` for every `w`, and that `ε² L < l`. Then the residual of the solution is orthogonal to
every column of the design, for all values `y`. -/
theorem IsCutoffSolve.normal (hs : IsCutoffSolve ε solve) {z : N → K → ℝ} {l L : ℝ}
    (hlow : ∀ w, l * ∑ j, w j ^ 2 ≤ ∑ n, rowDot (z n) w ^ 2)
    (hup : ∀ w, ∑ n, rowDot (z n) w ^ 2 ≤ L * ∑ j, w j ^ 2) (hεL : ε ^ 2 * L < l)
    (y : N → ℝ) (j : Option K) :
    ∑ n, (j.elim 1 (z n) : ℝ) * (y n - rowDot (z n) (solve z y)) = 0 := by
  classical
  obtain ⟨κ, _, u, s, v, m, h, hsol⟩ := hs z
  have hA : ∀ w : EuclideanSpace ℝ (Option K), ∀ n, designMap z w n = rowDot (z n) w :=
    fun w n => designMap_apply z w n
  have hv : ∀ i, ∑ j, v i j ^ 2 = 1 := fun i => by
    have h1 := EuclideanSpace.real_norm_sq_eq (v i)
    rw [h.right.1 i] at h1
    linarith
  have hsq : ∀ i, ∑ n, rowDot (z n) (v i) ^ 2 = s i ^ 2 := fun i => by
    have h1 := EuclideanSpace.real_norm_sq_eq (designMap z (v i))
    rw [h.designMap_right, norm_smul, h.left.1 i, mul_one, Real.norm_eq_abs, sq_abs,
      ← h.designMap_right] at h1
    simpa only [hA] using h1.symm
  have hcut : ∀ i, ε * m < s i := fun i => by
    obtain ⟨i₀, hi₀⟩ := h.max
    refine lt_of_pow_lt_pow_left₀ 2 (h.nonneg i) ?_
    have h1 := hlow (v i)
    have h2 := hup (v i₀)
    rw [hsq, hv, mul_one] at h1 h2
    rw [hi₀] at h2
    calc (ε * m) ^ 2 = ε ^ 2 * m ^ 2 := mul_pow _ _ _
      _ ≤ ε ^ 2 * L := by gcongr
      _ < s i ^ 2 := hεL.trans_le h1
  have hpos : ∀ i, s i ≠ 0 := fun i hi => by
    have h1 := hlow (v i)
    rw [hsq, hv, mul_one, hi] at h1
    obtain ⟨i₀, hi₀⟩ := h.max
    have h2 := hup (v i₀)
    rw [hsq, hv, mul_one] at h2
    nlinarith [mul_nonneg (sq_nonneg ε) ((sq_nonneg (s i₀)).trans h2)]
  obtain ⟨Y, hY⟩ : ∃ Y, Y = WithLp.toLp 2 y := ⟨_, rfl⟩
  obtain ⟨b, hb⟩ : ∃ b, b = flooredSolve u s v (ε * m) Y := ⟨_, rfl⟩
  have hb' : solve z y = b := funext fun j => by rw [hb, hY]; exact hsol y j
  have hin : ∀ i, ⟪v i, b⟫ = (s i)⁻¹ * ⟪u i, Y⟫ := fun i => by
    rw [hb, flooredSolve, h.right.inner_right_fintype, ite_eq_left (hcut i)]
  have hAb : designMap z b = ∑ i, ⟪u i, Y⟫ • u i := by
    rw [h.designMap_eq]
    refine sum_congr rfl fun i _ => ?_
    rw [hin, mul_inv_cancel_left₀ (hpos i)]
  have h0 : (designMap z).adjoint (Y - designMap z b) = 0 := by
    rw [h.adjoint_eq]
    refine sum_eq_zero fun i _ => ?_
    rw [inner_sub_right, hAb, h.left.inner_right_fintype, sub_self, mul_zero, zero_smul]
  have h1 : ⟪Y - designMap z b, designMap z (EuclideanSpace.single j 1)⟫ = 0 := by
    rw [← ContinuousLinearMap.adjoint_inner_left, h0, inner_zero_left]
  rw [← h1, PiLp.inner_apply]
  refine sum_congr rfl fun n _ => ?_
  rw [hA, hb']
  simp [hA, hY, rowDot]

section Bounds

variable {z : N → K → ℝ} {l : ℝ} (hl : 0 < l)
  (hlow : ∀ w, l * ∑ j, w j ^ 2 ≤ ∑ n, rowDot (z n) w ^ 2)

theorem sum_mul_rowDot {r : N → ℝ} (w : Option K → ℝ) :
    ∑ n, r n * rowDot (z n) w = ∑ j : Option K, w j * ∑ n, (j.elim 1 (z n) : ℝ) * r n := by
  simp only [rowDot, mul_sum]
  rw [sum_comm]
  exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring

include hl hlow

theorem sq_norm_le_of_normal {g : N → ℝ} {w : Option K → ℝ}
    (h : ∀ j : Option K, ∑ n, (j.elim 1 (z n) : ℝ) * (g n - rowDot (z n) w) = 0) :
    l ^ 2 * ∑ j, w j ^ 2 ≤ ∑ j : Option K, (∑ n, (j.elim 1 (z n) : ℝ) * g n) ^ 2 := by
  have h1 : ∑ n, rowDot (z n) w ^ 2 = ∑ j : Option K, w j * ∑ n, (j.elim 1 (z n) : ℝ) * g n := by
    have h2 := sum_mul_rowDot (z := z) (r := fun n => g n - rowDot (z n) w) w
    simp only [h, mul_zero, sum_const_zero, sub_mul, sum_sub_distrib] at h2
    rw [← sum_mul_rowDot, sub_eq_zero.1 h2]
    exact sum_congr rfl fun _ _ => sq _
  have h2 := (hlow w).trans_eq h1
  have h3 := sum_mul_sq_le_sq_mul_sq univ w
    fun j : Option K => ∑ n, (j.elim 1 (z n) : ℝ) * g n
  have hW : 0 ≤ ∑ j, w j ^ 2 := sum_nonneg fun _ _ => sq_nonneg _
  have h4 := (pow_le_pow_left₀ (by positivity) h2 2).trans h3
  rcases hW.eq_or_lt with h0 | h0
  · rw [← h0, mul_zero]
    exact sum_nonneg fun _ _ => sq_nonneg _
  · refine le_of_mul_le_mul_left ?_ h0
    linarith

omit hl hlow in
theorem sum_sq_residual_eq {y : N → ℝ} {w : Option K → ℝ}
    (h : ∀ j : Option K, ∑ n, (j.elim 1 (z n) : ℝ) * (y n - rowDot (z n) w) = 0)
    (w' : Option K → ℝ) :
    ∑ n, (y n - rowDot (z n) w') ^ 2 =
      ∑ n, (y n - rowDot (z n) w) ^ 2 + ∑ n, rowDot (z n) (w - w') ^ 2 := by
  have h1 := sum_mul_rowDot (z := z) (r := fun n => y n - rowDot (z n) w) (w - w')
  simp only [h, mul_zero, sum_const_zero] at h1
  have h2 : ∀ n, (y n - rowDot (z n) w') ^ 2 = (y n - rowDot (z n) w) ^ 2 +
      rowDot (z n) (w - w') ^ 2 + 2 * ((y n - rowDot (z n) w) * rowDot (z n) (w - w')) := by
    intro n
    rw [rowDot_sub]
    ring
  simp only [h2, sum_add_distrib, ← mul_sum, h1, mul_zero, add_zero]

theorem sq_norm_column_le [DecidableEq N]
    (h : ∀ y, ∀ j : Option K, ∑ n, (j.elim 1 (z n) : ℝ) * (y n - rowDot (z n) (solve z y)) = 0)
    (n : N) : l ^ 2 * ∑ j, solve z (Pi.single n 1) j ^ 2 ≤ rowSq (z n) := by
  simpa [rowSq, Pi.single_apply] using sq_norm_le_of_normal hl hlow (h (Pi.single n 1))

theorem abs_leverage_le [DecidableEq N]
    (h : ∀ y, ∀ j : Option K, ∑ n, (j.elim 1 (z n) : ℝ) * (y n - rowDot (z n) (solve z y)) = 0)
    (n : N) : l * |leverage solve z n| ≤ rowSq (z n) := by
  have h0 : 0 ≤ rowSq (z n) := sum_nonneg fun _ _ => sq_nonneg _
  refine le_of_sq_le_sq ?_ h0
  have h1 := sq_rowDot_le (z n) (solve z (Pi.single n 1))
  have h2 := mul_le_mul_of_nonneg_left (sq_norm_column_le hl hlow h n) h0
  have h3 : leverage solve z n = rowDot (z n) (solve z (Pi.single n 1)) := rfl
  rw [mul_pow, sq_abs, h3]
  nlinarith [mul_le_mul_of_nonneg_left h1 (sq_nonneg l)]

end Bounds

/-- **Leaving out a training row.** Let the solution of least squares satisfy the normal equations
for all values, and let the leverage of the row `i` differ from 1. Subtract from the solution the
column `i` of the pseudo-inverse times the leave-one-out residual of `i`. The result satisfies the
normal equations of the training rows without `i`. So it is the fit without this row, which the
jackknife of the code uses. -/
theorem normal_without_row [DecidableEq N] {z : N → K → ℝ}
    (h : ∀ y, ∀ j : Option K, ∑ n, (j.elim 1 (z n) : ℝ) * (y n - rowDot (z n) (solve z y)) = 0)
    (y : N → ℝ) {i : N} (hi : leverage solve z i ≠ 1) (j : Option K) :
    ∑ n with n ≠ i, (j.elim 1 (z n) : ℝ) * (y n - rowDot (z n) fun k =>
      solve z y k - looResidual solve z y i * solve z (Pi.single i 1) k) = 0 := by
  obtain ⟨e, he⟩ : ∃ e, e = looResidual solve z y i := ⟨_, rfl⟩
  have h1 : ∀ n, rowDot (z n) (fun k => solve z y k - e * solve z (Pi.single i 1) k) =
      rowDot (z n) (solve z y) - e * rowDot (z n) (solve z (Pi.single i 1)) := fun n => by
    simp only [rowDot, mul_sub, sum_sub_distrib, mul_sum]
    congr 1
    exact sum_congr rfl fun _ _ => by ring
  have h2 : e * (1 - leverage solve z i) = y i - rowDot (z i) (solve z y) := by
    rw [he, looResidual, div_mul_cancel₀ _ (sub_ne_zero.2 hi.symm)]
    rfl
  have h3 : leverage solve z i = rowDot (z i) (solve z (Pi.single i 1)) := rfl
  have h4 : ∑ n, (j.elim 1 (z n) : ℝ) * (y n - rowDot (z n) fun k =>
      solve z y k - e * solve z (Pi.single i 1) k) = e * j.elim 1 (z i) := by
    have h5 := h y j
    have h6 := congrArg (e * ·) (h (Pi.single i 1) j)
    simp only [mul_sub, sum_sub_distrib, Pi.single_apply, mul_ite, mul_one, mul_zero, sum_ite_eq',
      mem_univ, ite_true, mul_sum] at h5 h6
    simp only [h1, mul_sub, sum_sub_distrib]
    have h7 : ∑ n, (j.elim 1 (z n) : ℝ) * (e * rowDot (z n) (solve z (Pi.single i 1))) =
        ∑ n, e * ((j.elim 1 (z n) : ℝ) * rowDot (z n) (solve z (Pi.single i 1))) :=
      sum_congr rfl fun _ _ => by ring
    rw [h7]
    linarith
  rw [← he, filter_ne']
  rw [← sum_erase_add _ _ (mem_univ i), h1 i, ← h3] at h4
  linear_combination h4 + (j.elim 1 (z i) : ℝ) * h2

end Telescopic
