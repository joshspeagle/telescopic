import Mathlib.Analysis.InnerProductSpace.PiL2

/-!
# Isotonic regression does not increase the largest error

The cumulative weights of a signed measure can decrease. Before telescopic reads a quantile from
them, it replaces them by the non-decreasing sequence at the least sum of squared distances, with
the same weight on every entry, and clips that sequence to `[0, 1]`.

This file proves that the non-decreasing sequence exists and is unique. It then proves that neither
step increases the largest distance to a non-decreasing sequence with values in `[0, 1]`, such as
the values of a distribution function. The index set is any finite ordered set. In the code it is
the sorted array of distinct values.

The file describes the solution of the least-squares problem. It does not cover the algorithm that
`scipy` uses to find it, or its rounding.

Code: `isotonic_regression(...).x` and `np.clip` in `weighted_quantile` of
`src/telescopic/estimators.py`.
-/

namespace Telescopic

variable {ι : Type*} [Fintype ι]

/-- `p` is an isotonic regression of `g` if it is non-decreasing and no non-decreasing `q` has a
smaller sum of squared distances `∑ i, (g i - q i) ^ 2`. Every entry has the same weight. -/
structure IsIsotonicRegression [Preorder ι] (g p : ι → ℝ) : Prop where
  /-- The fitted values do not decrease. -/
  monotone : Monotone p
  /-- The fitted values have the least sum of squares. -/
  sum_le : ∀ q : ι → ℝ, Monotone q → ∑ i, (g i - p i) ^ 2 ≤ ∑ i, (g i - q i) ^ 2

section Preorder

variable [Preorder ι]

/-- **The isotonic regression exists**, for every `g` on a finite ordered set. The non-decreasing
functions form a closed convex set, and a point has a nearest point in such a set. -/
theorem exists_isIsotonicRegression (g : ι → ℝ) : ∃ p, IsIsotonicRegression g p := by
  let K : Set (EuclideanSpace ℝ ι) := {p | Monotone p.ofLp}
  have hK : K = ⋂ (i : ι) (j : ι) (_ : i ≤ j), {p | p.ofLp i ≤ p.ofLp j} := by
    ext p; simp [K, Monotone]
  have hclosed : IsClosed K := by
    rw [hK]
    exact isClosed_iInter fun i => isClosed_iInter fun j => isClosed_iInter fun _ =>
      isClosed_le (by fun_prop) (by fun_prop)
  have hconvex : Convex ℝ K := fun p hp q hq a b ha hb _ =>
    (Monotone.const_mul hp ha).add (Monotone.const_mul hq hb)
  obtain ⟨p, hp, hmin⟩ := exists_norm_eq_iInf_of_complete_convex
    (K := K) ⟨0, monotone_const⟩ hclosed.isComplete hconvex (WithLp.toLp 2 g)
  refine ⟨p.ofLp, hp, fun q hq => ?_⟩
  have hle : ‖WithLp.toLp 2 g - p‖ ≤ ‖WithLp.toLp 2 g - WithLp.toLp 2 q‖ :=
    hmin ▸ ciInf_le ⟨0, by rintro _ ⟨x, rfl⟩; exact norm_nonneg _⟩
      (⟨WithLp.toLp 2 q, hq⟩ : K)
  have := pow_le_pow_left₀ (norm_nonneg _) hle 2
  simpa [EuclideanSpace.norm_sq_eq] using this

variable {g p : ι → ℝ}

/-- **The isotonic regression is unique.** -/
theorem IsIsotonicRegression.unique {q : ι → ℝ} (hp : IsIsotonicRegression g p)
    (hq : IsIsotonicRegression g q) : p = q := by
  have h1 := hp.sum_le (fun i => (1 / 2) * p i + (1 / 2) * q i)
    ((hp.monotone.const_mul (by norm_num)).add (hq.monotone.const_mul (by norm_num)))
  have h2 := hp.sum_le q hq.monotone
  have h3 := hq.sum_le p hp.monotone
  have h4 : ∑ i, (g i - ((1 / 2) * p i + (1 / 2) * q i)) ^ 2 = (1 / 2) * ∑ i, (g i - p i) ^ 2 +
      (1 / 2) * ∑ i, (g i - q i) ^ 2 - (1 / 4) * ∑ i, (p i - q i) ^ 2 := by
    simp only [Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun i _ => by ring
  have h5 : ∑ i, (p i - q i) ^ 2 = 0 :=
    le_antisymm (by linarith) (Finset.sum_nonneg fun i _ => sq_nonneg _)
  ext i
  have := (Finset.sum_eq_zero_iff_of_nonneg fun i _ => sq_nonneg (p i - q i)).1 h5 i
    (Finset.mem_univ i)
  exact sub_eq_zero.1 (pow_eq_zero_iff two_ne_zero |>.1 this)

/-- **Isotonic regression does not increase the largest error.** If `F` is non-decreasing and `g` is
within `δ` of `F` at every index, so is the isotonic regression `p` of `g`. With `δ` the largest
distance from `g` to `F`, this says that the largest distance from `p` to `F` is no larger.

Proof: clip `p` to the band from `F - δ` to `F + δ`. The result is non-decreasing, and it is closer
to `g` wherever it differs from `p`. So it does not differ from `p`. -/
theorem IsIsotonicRegression.abs_sub_le (hp : IsIsotonicRegression g p) {F : ι → ℝ}
    (hF : Monotone F) {δ : ℝ} (hg : ∀ i, |g i - F i| ≤ δ) (i : ι) : |p i - F i| ≤ δ := by
  have hm : Monotone fun i => max (F i - δ) (min (p i) (F i + δ)) :=
    Monotone.max (fun a b h => sub_le_sub_right (hF h) δ)
      (hp.monotone.min fun a b h => add_le_add_left (hF h) δ)
  have hpt : ∀ j, (g j - max (F j - δ) (min (p j) (F j + δ))) ^ 2 ≤ (g j - p j) ^ 2 := fun j => by
    have := abs_le.1 (hg j)
    rcases max_cases (F j - δ) (min (p j) (F j + δ)) with h | h <;>
      rcases min_cases (p j) (F j + δ) with h' | h' <;> nlinarith
  have heq := (Finset.sum_eq_sum_iff_of_le fun j _ => hpt j).1
    (le_antisymm (Finset.sum_le_sum fun j _ => hpt j) (hp.sum_le _ hm)) i (Finset.mem_univ i)
  have hi := abs_le.1 (hg i)
  rw [abs_le]
  by_contra hcon
  rw [not_and_or, not_le, not_le] at hcon
  rcases hcon with h | h
  · rw [min_eq_left (by linarith), max_eq_left (by linarith)] at heq
    nlinarith
  · rw [min_eq_right (by linarith), max_eq_right (by linarith)] at heq
    nlinarith

end Preorder

/-- At the largest index the isotonic regression is at least as large as the sequence itself. So the
last projected cumulative weight is at least the total weight. -/
theorem IsIsotonicRegression.le_last [PartialOrder ι] {g p : ι → ℝ}
    (hp : IsIsotonicRegression g p) {a : ι} (ha : ∀ i, i ≤ a) : g a ≤ p a := by
  classical
  by_contra! hlt
  have hm : Monotone (Function.update p a (g a)) := fun i j hij => by
    by_cases hj : j = a
    · subst hj
      by_cases hi : i = j
      · rw [hi]
      · rw [Function.update_self, Function.update_of_ne hi]
        exact (hp.monotone hij).trans hlt.le
    · rw [Function.update_of_ne hj,
        Function.update_of_ne fun hi : i = a => hj (le_antisymm (ha j) (hi ▸ hij))]
      exact hp.monotone hij
  refine (hp.sum_le _ hm).not_gt (Finset.sum_lt_sum (fun i _ => ?_) ⟨a, Finset.mem_univ a, ?_⟩)
  · by_cases hi : i = a
    · subst hi; simpa using sq_nonneg _
    · rw [Function.update_of_ne hi]
  · rw [Function.update_self]; nlinarith

variable [Preorder ι]

/-- The isotonic regression of `g`, the array that `isotonic_regression(g).x` stands for. -/
noncomputable def isotonicRegression (g : ι → ℝ) : ι → ℝ :=
  (exists_isIsotonicRegression g).choose

theorem isIsotonicRegression (g : ι → ℝ) : IsIsotonicRegression g (isotonicRegression g) :=
  (exists_isIsotonicRegression g).choose_spec

/-- The isotonic regression of `g`, clipped to `[0, 1]`. It is the array `cdf` in
`weighted_quantile` when `g` holds the cumulative weights. -/
noncomputable def clippedRegression (g : ι → ℝ) (i : ι) : ℝ :=
  max 0 (min 1 (isotonicRegression g i))

theorem monotone_clippedRegression (g : ι → ℝ) : Monotone (clippedRegression g) :=
  monotone_const.max (monotone_const.min (isIsotonicRegression g).monotone)

/-- **The projection and the clipping together.** If `F` is non-decreasing with values in `[0, 1]`
and `g` is within `δ` of `F` at every index, so is the clipped isotonic regression of `g`. -/
theorem abs_clippedRegression_sub_le {g F : ι → ℝ} (hF : Monotone F) (h0 : ∀ i, 0 ≤ F i)
    (h1 : ∀ i, F i ≤ 1) {δ : ℝ} (hg : ∀ i, |g i - F i| ≤ δ) (i : ι) :
    |clippedRegression g i - F i| ≤ δ := by
  have hi := (isIsotonicRegression g).abs_sub_le hF hg i
  have hclip : F i = max 0 (min 1 (F i)) := by rw [min_eq_right (h1 i), max_eq_right (h0 i)]
  rw [clippedRegression, hclip]
  refine le_trans ?_ hi
  exact (abs_max_sub_max_le_max _ _ _ _).trans (max_le (by simp)
    ((abs_min_sub_min_le_max _ _ _ _).trans (max_le (by simp) le_rfl)))

/-- An instance with data. For `g = (1, 0)`, which decreases, the isotonic regression is
`(1/2, 1/2)`. -/
example : IsIsotonicRegression ![(1 : ℝ), 0] ![1 / 2, 1 / 2] where
  monotone i j _ := by fin_cases i <;> fin_cases j <;> simp
  sum_le q hq := by
    have : q 0 ≤ q 1 := hq (by decide)
    simp only [Fin.sum_univ_two, Matrix.cons_val_zero, Matrix.cons_val_one]
    nlinarith [sq_nonneg (q 0 - 1 / 2), sq_nonneg (q 1 - 1 / 2)]

end Telescopic
