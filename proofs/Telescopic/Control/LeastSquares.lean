import Mathlib.Analysis.InnerProductSpace.PiL2

/-!
# The size of least-squares weights

The weights of a fold are the least-squares coefficients of `a` on `(1, z)`. The code computes them
with a pseudo-inverse that treats singular values below a floor as 0. This file proves that such
weights are at most a constant times the sum of the `|a_s|` over the training rows, so that they
are integrable when the rows are (`integrable_weights`).

The floor is a fixed share `ε > 0` of the largest singular value. In the code this share is the
default of `numpy.linalg.pinv`, and the file takes it as an assumption. The singular value
decomposition is also taken as given. `PseudoInverse.lean` proves that one exists and that the
weights are a measurable function of the training rows.

Code: `_guarded_least_squares` in `src/telescopic/control_variates.py`.
-/

namespace Telescopic

open Finset
open scoped RealInnerProductSpace

variable {K V U : Type*} [Fintype K] [NormedAddCommGroup V] [InnerProductSpace ℝ V]
  [NormedAddCommGroup U] [InnerProductSpace ℝ U]

/-- The coefficients that a pseudo-inverse with the cutoff `c` gives for the values `y`, when the
design is `∑ i, s_i u_i v_iᵀ`: the sum over the `i` with `s_i > c` of `(⟪u_i, y⟫ / s_i) v_i`. -/
noncomputable def flooredSolve (u : K → U) (s : K → ℝ) (v : K → V) (c : ℝ) (y : U) : V :=
  ∑ i, (if c < s i then (s i)⁻¹ * ⟪u i, y⟫ else 0) • v i

theorem norm_sum_smul_le {v : K → V} (hv : Orthonormal ℝ v) {u : K → U} (hu : Orthonormal ℝ u)
    {a : K → ℝ} {M : ℝ} (hM : 0 ≤ M) {y : U} (ha : ∀ i, |a i| ≤ M * |⟪u i, y⟫|) :
    ‖∑ i, a i • v i‖ ≤ M * ‖y‖ := by
  refine le_of_sq_le_sq ?_ (by positivity)
  rw [← real_inner_self_eq_norm_sq, hv.inner_sum, mul_pow]
  refine le_trans ?_ (mul_le_mul_of_nonneg_left (hu.sum_inner_products_le y (s := univ))
    (sq_nonneg M))
  rw [mul_sum]
  refine sum_le_sum fun i _ => ?_
  have := mul_self_le_mul_self (abs_nonneg _) (ha i)
  rw [abs_mul_abs_self] at this
  simpa [mul_pow, pow_two, mul_mul_mul_comm] using this

/-- For orthonormal `u_i` and orthonormal `v_i` and a cutoff `c > 0`, the coefficients have a norm
of at most `‖y‖ / c`. -/
theorem norm_flooredSolve_le {u : K → U} (hu : Orthonormal ℝ u) {v : K → V}
    (hv : Orthonormal ℝ v) (s : K → ℝ) {c : ℝ} (hc : 0 < c) (y : U) :
    ‖flooredSolve u s v c y‖ ≤ c⁻¹ * ‖y‖ := by
  refine norm_sum_smul_le hv hu (by positivity) fun i => ?_
  split_ifs with h
  · rw [abs_mul, abs_inv, abs_of_pos (hc.trans h)]
    gcongr
  · rw [abs_zero]
    positivity

/-- A matrix `∑ i, s_i u_i v_iᵀ` with orthonormal `u_i`, orthonormal `v_i` and `|s_i| ≤ m` for all
`i` increases a norm by at most the factor `m`. -/
theorem norm_le_of_singular {u : K → U} (hu : Orthonormal ℝ u) {v : K → V}
    (hv : Orthonormal ℝ v) {s : K → ℝ} {m : ℝ} (hm : 0 ≤ m) (hs : ∀ i, |s i| ≤ m) {w : V} :
    ‖∑ i, (s i * ⟪v i, w⟫) • u i‖ ≤ m * ‖w‖ := by
  refine norm_sum_smul_le hu hv hm fun i => ?_
  rw [abs_mul]
  gcongr
  exact hs i

/-- **The weights are bounded by the values.** The design has a row for each training replicate
`n`, with a 1 in the column `none` and `z n j` in the column `some j`. Let `∑ i, s_i u_i v_iᵀ` be a
singular value decomposition of it, with orthonormal `u_i` and `v_i` and `|s_i| ≤ m`, and let the
cutoff be `ε m` for some `ε > 0`. Then the coefficient of each column of `z` is at most `1 / ε`
times `∑ n, |y n|`. The bound does not depend on `z`. The column of ones makes the largest singular
value at least 1, so the cutoff is at least `ε`. -/
theorem abs_flooredSolve_le {N Q : Type*} [Fintype N] [Fintype Q] [Nonempty N]
    {z : N → Q → ℝ} {u : K → EuclideanSpace ℝ N} (hu : Orthonormal ℝ u)
    {v : K → EuclideanSpace ℝ (Option Q)} (hv : Orthonormal ℝ v) {s : K → ℝ} {m ε : ℝ}
    (hs : ∀ i, |s i| ≤ m) (hε : 0 < ε)
    (hsvd : ∀ n j, (j.elim 1 (z n) : ℝ) = ∑ i, s i * u i n * v i j)
    (y : EuclideanSpace ℝ N) (k : Q) :
    |flooredSolve u s v (ε * m) y (some k)| ≤ ε⁻¹ * ∑ n, |y n| := by
  classical
  have hone : (WithLp.toLp 2 fun _ => 1 : EuclideanSpace ℝ N) =
      ∑ i, (s i * ⟪v i, EuclideanSpace.single none (1 : ℝ)⟫) • u i := by
    ext n
    simpa [EuclideanSpace.inner_single_right, mul_right_comm] using hsvd n none
  obtain ⟨i₀⟩ : Nonempty K := by
    by_contra h
    rw [not_nonempty_iff] at h
    simpa using hsvd (Classical.arbitrary N) none
  have hm : 1 ≤ m := by
    have h := norm_le_of_singular hu hv ((abs_nonneg _).trans (hs i₀)) hs
      (w := EuclideanSpace.single none (1 : ℝ))
    rw [← hone] at h
    refine le_trans ?_ (h.trans_eq (by simp))
    simpa using PiLp.norm_apply_le (WithLp.toLp 2 fun _ => 1 : EuclideanSpace ℝ N)
      (Classical.arbitrary N)
  have hy : ‖y‖ ≤ ∑ n, |y n| := by
    calc ‖y‖ = ‖∑ n, y n • EuclideanSpace.single n (1 : ℝ)‖ := by
          congr 1
          ext n
          simp [Pi.single_apply]
      _ ≤ ∑ n, |y n| := (norm_sum_le _ _).trans_eq (by simp [norm_smul])
  have hc : 0 < ε * m := mul_pos hε (one_pos.trans_le hm)
  calc |flooredSolve u s v (ε * m) y (some k)| ≤ ‖flooredSolve u s v (ε * m) y‖ :=
        PiLp.norm_apply_le _ _
    _ ≤ (ε * m)⁻¹ * ‖y‖ := norm_flooredSolve_le hu hv s hc y
    _ ≤ ε⁻¹ * ∑ n, |y n| := by
        gcongr
        exact le_mul_of_one_le_right hε.le hm

end Telescopic
