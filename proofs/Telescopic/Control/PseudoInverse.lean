import Telescopic.Control.LeastSquares
import Mathlib.Analysis.InnerProductSpace.Spectrum
import Mathlib.Analysis.Normed.Lp.MeasurableSpace
import Mathlib.MeasureTheory.Constructions.BorelSpace.ContinuousLinearMap
import Mathlib.MeasureTheory.Constructions.BorelSpace.Metrizable
import Mathlib.Topology.Algebra.Polynomial
import Mathlib.Topology.ContinuousMap.Weierstrass

/-!
# The pseudo-inverse is a measurable function of the training rows

The weights of a fold are random because the training rows are. The results on the adjusted estimate
ask that the weights are a measurable function of these rows. A singular value decomposition is not
unique, and no measurable choice of it is needed here. The solution that a pseudo-inverse with a
relative cutoff gives does not depend on the choice, and it is a limit of continuous functions of
the design and the values.

Code: `np.linalg.pinv` in `_guarded_least_squares`, `src/telescopic/control_variates.py`.
-/

namespace Telescopic

open MeasureTheory Filter Finset Polynomial
open scoped RealInnerProductSpace Topology

variable {N Q K : Type*} [Fintype N] [Fintype Q] [Fintype K]

/-- A singular value decomposition of the design with a row for each training replicate `n`, a 1 in
the column `none` and `z n j` in the column `some j`. The design is `∑ i, s_i u_i v_iᵀ` with
orthonormal `u_i`, orthonormal `v_i` and `s_i ≥ 0`, and `m` is the largest of the `s_i`. -/
structure IsSvd (z : N → Q → ℝ) (u : K → EuclideanSpace ℝ N) (s : K → ℝ)
    (v : K → EuclideanSpace ℝ (Option Q)) (m : ℝ) : Prop where
  /-- The left vectors are orthonormal. -/
  left : Orthonormal ℝ u
  /-- The right vectors are orthonormal. -/
  right : Orthonormal ℝ v
  /-- The singular values are nonnegative. -/
  nonneg : ∀ i, 0 ≤ s i
  /-- No singular value exceeds `m`. -/
  le : ∀ i, s i ≤ m
  /-- One of them is `m`. -/
  max : ∃ i, s i = m
  /-- The entries of the design. -/
  entry : ∀ n j, (j.elim 1 (z n) : ℝ) = ∑ i, s i * u i n * v i j

/-! ### The design as a linear map -/

/-- The matrix with a 1 at the row `n` and the column `j` and 0 elsewhere, as a linear map. -/
noncomputable def unitMap [DecidableEq N] (n : N) (j : Option Q) :
    EuclideanSpace ℝ (Option Q) →L[ℝ] EuclideanSpace ℝ N :=
  (EuclideanSpace.proj j : EuclideanSpace ℝ (Option Q) →L[ℝ] ℝ).smulRight
    (EuclideanSpace.single n (1 : ℝ))

/-- The design as a linear map of the coefficients. It has a row for each training replicate `n`,
with a 1 in the column `none` and `z n j` in the column `some j`. -/
noncomputable def designMap [DecidableEq N] (z : N → Q → ℝ) :
    EuclideanSpace ℝ (Option Q) →L[ℝ] EuclideanSpace ℝ N :=
  ∑ n, ∑ j : Option Q, (j.elim 1 (z n) : ℝ) • unitMap n j

theorem continuous_designMap [DecidableEq N] :
    Continuous (designMap : (N → Q → ℝ) →
    EuclideanSpace ℝ (Option Q) →L[ℝ] EuclideanSpace ℝ N) := by
  unfold designMap
  refine continuous_finsetSum _ fun n _ => continuous_finsetSum _ fun j _ =>
    Continuous.smul (f := fun z : N → Q → ℝ => (j.elim 1 (z n) : ℝ)) ?_ continuous_const
  rcases j with _ | j
  · exact continuous_const
  · exact continuous_apply_apply n j

theorem designMap_apply [DecidableEq N] (z : N → Q → ℝ) (w : EuclideanSpace ℝ (Option Q)) (n : N) :
    designMap z w n = ∑ j : Option Q, (j.elim 1 (z n) : ℝ) * w j := by
  simp only [designMap, sum_apply, WithLp.ofLp_sum, Finset.sum_apply]
  rw [sum_eq_single n (fun k _ hk => ?_) (by simp)]
  · refine sum_congr rfl fun j _ => ?_
    simp [unitMap]
  · refine sum_eq_zero fun j _ => ?_
    simp [unitMap, hk.symm]

namespace IsSvd

variable [DecidableEq N] {z : N → Q → ℝ} {u : K → EuclideanSpace ℝ N} {s : K → ℝ}
  {v : K → EuclideanSpace ℝ (Option Q)} {m : ℝ}

theorem designMap_eq (h : IsSvd z u s v m) (w : EuclideanSpace ℝ (Option Q)) :
    designMap z w = ∑ i, (s i * ⟪v i, w⟫) • u i := by
  ext n
  simp only [designMap_apply, h.entry, PiLp.inner_apply, Finset.sum_mul, Finset.mul_sum,
    WithLp.ofLp_sum, WithLp.ofLp_smul, Finset.sum_apply, Pi.smul_apply, smul_eq_mul]
  rw [Finset.sum_comm]
  refine sum_congr rfl fun i _ => sum_congr rfl fun j _ => ?_
  simp only [RCLike.inner_apply, conj_trivial]
  ring

theorem adjoint_eq (h : IsSvd z u s v m) (y : EuclideanSpace ℝ N) :
    (designMap z).adjoint y = ∑ i, (s i * ⟪u i, y⟫) • v i := by
  refine ext_inner_right ℝ fun w => ?_
  rw [ContinuousLinearMap.adjoint_inner_left, h.designMap_eq, inner_sum, sum_inner]
  refine sum_congr rfl fun i _ => ?_
  rw [real_inner_smul_left, real_inner_smul_right, real_inner_comm y]
  ring

theorem designMap_right (h : IsSvd z u s v m) (i : K) : designMap z (v i) = s i • u i := by
  classical
  rw [h.designMap_eq, sum_eq_single i]
  · rw [real_inner_self_eq_norm_sq, h.right.1 i]; simp
  · intro j _ hj
    rw [h.right.2 hj]; simp
  · simp

theorem adjoint_left (h : IsSvd z u s v m) (i : K) : (designMap z).adjoint (u i) = s i • v i := by
  classical
  rw [h.adjoint_eq, sum_eq_single i]
  · rw [real_inner_self_eq_norm_sq, h.left.1 i]; simp
  · intro j _ hj
    rw [h.left.2 hj]; simp
  · simp

theorem norm_designMap (h : IsSvd z u s v m) : ‖designMap z‖ = m := by
  obtain ⟨i, hi⟩ := h.max
  have hm : 0 ≤ m := hi ▸ h.nonneg i
  refine le_antisymm (ContinuousLinearMap.opNorm_le_bound _ hm fun w => ?_) ?_
  · rw [h.designMap_eq]
    exact norm_le_of_singular h.left h.right hm
      (fun j => (abs_of_nonneg (h.nonneg j)).trans_le (h.le j))
  · have h1 := (designMap z).le_opNorm (v i)
    rwa [h.designMap_right, norm_smul, h.left.1, h.right.1, mul_one, mul_one, hi,
      Real.norm_of_nonneg hm] at h1

end IsSvd

-- A polynomial in an operator acts on an eigenvector by its value at the eigenvalue.
theorem aeval_apply_of_eigen {V : Type*} [NormedAddCommGroup V] [NormedSpace ℝ V] {T : V →L[ℝ] V}
    {x : V} {c : ℝ} (h : T x = c • x) (p : ℝ[X]) : aeval T p x = p.eval c • x := by
  induction p using Polynomial.induction_on' with
  | add p q hp hq => simp [hp, hq, add_smul]
  | monomial n a =>
    have hn : (T ^ n) x = c ^ n • x := by
      induction n with
      | zero => simp
      | succ n ih =>
        rw [pow_succ, ContinuousLinearMap.mul_def, ContinuousLinearMap.comp_apply, h, map_smul, ih,
          smul_smul, pow_succ, mul_comm]
    rw [aeval_monomial, eval_monomial, ContinuousLinearMap.mul_def,
      ContinuousLinearMap.comp_apply, hn, map_smul]
    simp [smul_smul, mul_comm]

/-! ### The cutoff as a limit of polynomials -/

theorem exists_polynomial_tendsto {δ : ℝ} (hδ : 0 < δ) : ∃ p : ℕ → ℝ[X], ∀ t ∈ Set.Icc (0 : ℝ) 1,
    Tendsto (fun n => (p n).eval t) atTop (𝓝 (if δ < t then t⁻¹ else 0)) := by
  -- continuous functions that rise from 0 to `1 / t` just above `δ`
  set f : ℕ → ℝ → ℝ := fun n t => min 1 (n * max (t - δ) 0) * (max t δ)⁻¹
  have hf : ∀ n, ContinuousOn (f n) (Set.Icc 0 1) := fun n => by
    have h1 : Continuous fun t : ℝ => t - δ := by fun_prop
    exact ((continuous_const.min (continuous_const.mul (h1.max continuous_const))).mul
      ((continuous_id.max continuous_const).inv₀
        fun t => (hδ.trans_le (le_max_right _ _)).ne')).continuousOn
  choose p hp using fun n : ℕ => exists_polynomial_near_of_continuousOn 0 1 (f n) (hf n)
    (1 / ((n : ℝ) + 1)) (by positivity)
  refine ⟨p, fun t ht => ?_⟩
  have h1 : Tendsto (fun n => f n t) atTop (𝓝 (if δ < t then t⁻¹ else 0)) := by
    split_ifs with h
    · refine tendsto_const_nhds.congr' ?_
      obtain ⟨n₀, hn₀⟩ := exists_nat_gt (t - δ)⁻¹
      filter_upwards [eventually_ge_atTop n₀] with n hn
      have h2 : 0 < t - δ := sub_pos.2 h
      have h3 : 1 ≤ n * (t - δ) := by
        rw [← div_le_iff₀ h2, one_div]
        exact hn₀.le.trans (Nat.cast_le.2 hn)
      simp [f, max_eq_left h2.le, max_eq_left h.le, min_eq_left h3]
    · have h2 : t - δ ≤ 0 := sub_nonpos.2 (not_lt.1 h)
      simp [f, max_eq_right h2]
  refine h1.congr_dist ?_
  refine squeeze_zero (fun _ => dist_nonneg) (fun n => ?_) tendsto_one_div_add_atTop_nhds_zero_nat
  rw [dist_comm, Real.dist_eq]
  exact (hp n t ht).le

/-- An approximation to the least-squares coefficients, for a polynomial `p`. With the scale `c`,
the design `A` as a matrix and the values `y` it is `c p(c AᵀA) Aᵀ y`. -/
noncomputable def polySolve [DecidableEq N] (p : ℝ[X]) (a : ℝ × (N → Q → ℝ) × EuclideanSpace ℝ N) :
    EuclideanSpace ℝ (Option Q) :=
  a.1 • aeval (a.1 • ((designMap a.2.1).adjoint ∘L designMap a.2.1)) p
    ((designMap a.2.1).adjoint a.2.2)

theorem continuous_polySolve [DecidableEq N] (p : ℝ[X]) :
    Continuous (polySolve p : ℝ × (N → Q → ℝ) × EuclideanSpace ℝ N → _) := by
  have h1 : Continuous fun a : ℝ × (N → Q → ℝ) × EuclideanSpace ℝ N => designMap a.2.1 :=
    continuous_designMap.comp (by fun_prop)
  have h2 : Continuous fun a : ℝ × (N → Q → ℝ) × EuclideanSpace ℝ N =>
      (designMap a.2.1).adjoint :=
    (ContinuousLinearMap.adjoint (𝕜 := ℝ) (E := EuclideanSpace ℝ (Option Q))
      (F := EuclideanSpace ℝ N)).continuous.comp h1
  have h3 := (p.continuous_aeval (A := EuclideanSpace ℝ (Option Q) →L[ℝ] _)).comp
    (continuous_fst.smul (h2.clm_comp h1))
  exact continuous_fst.smul (h3.clm_apply (h2.clm_apply (by fun_prop)))

theorem IsSvd.tendsto_polySolve [DecidableEq N] {z : N → Q → ℝ} {u : K → EuclideanSpace ℝ N}
    {s : K → ℝ} {v : K → EuclideanSpace ℝ (Option Q)} {m : ℝ} (h : IsSvd z u s v m) {ε : ℝ}
    (hε : 0 < ε) {p : ℕ → ℝ[X]} (hp : ∀ t ∈ Set.Icc (0 : ℝ) 1,
      Tendsto (fun n => (p n).eval t) atTop (𝓝 (if ε ^ 2 < t then t⁻¹ else 0)))
    (y : EuclideanSpace ℝ N) :
    Tendsto (fun n => polySolve (p n) ((‖designMap z‖ ^ 2)⁻¹, z, y)) atTop
      (𝓝 (flooredSolve u s v (ε * m) y)) := by
  have hm : 0 ≤ m := by obtain ⟨i, hi⟩ := h.max; exact hi ▸ h.nonneg i
  obtain ⟨c, hc⟩ : ∃ c, c = (m ^ 2)⁻¹ := ⟨_, rfl⟩
  rw [h.norm_designMap, ← hc]
  have hterm : ∀ n, polySolve (p n) (c, z, y) =
      ∑ i, (c * (s i * ⟪u i, y⟫) * (p n).eval (c * s i ^ 2)) • v i := fun n => by
    simp only [polySolve]
    rw [h.adjoint_eq, map_sum, smul_sum]
    refine sum_congr rfl fun i _ => ?_
    have he : (c • ((designMap z).adjoint ∘L designMap z)) (v i) = (c * s i ^ 2) • v i := by
      rw [smul_apply, ContinuousLinearMap.comp_apply, h.designMap_right, map_smul,
        h.adjoint_left, smul_smul, smul_smul]
      ring_nf
    rw [map_smul, aeval_apply_of_eigen he, smul_smul, smul_smul]
  -- the terms of the sum over the singular values converge one by one
  simp only [hterm, flooredSolve]
  refine tendsto_finsetSum univ fun i _ => ?_
  have hs := h.nonneg i
  have ht : c * s i ^ 2 ∈ Set.Icc (0 : ℝ) 1 := by
    rw [hc, inv_mul_eq_div]
    exact ⟨by positivity, div_le_one_of_le₀ (pow_le_pow_left₀ hs (h.le i) 2) (by positivity)⟩
  convert ((hp _ ht).const_mul (c * (s i * ⟪u i, y⟫))).smul_const (v i) using 3
  rcases hm.eq_or_lt with hm0 | hm0
  · simp [le_antisymm (hm0 ▸ h.le i) hs]
  · have hiff : ε ^ 2 < c * s i ^ 2 ↔ ε * m < s i := by
      rw [hc, inv_mul_eq_div, lt_div_iff₀ (by positivity), ← mul_pow]
      exact pow_lt_pow_iff_left₀ (by positivity) hs two_ne_zero
    simp only [hiff]
    split_ifs with h1
    · have h2 : 0 < s i := (by positivity : 0 < ε * m).trans h1
      rw [hc]
      field_simp
    · rw [mul_zero]

/-- **The solution does not depend on the decomposition.** Two singular value decompositions of the
same design give the same coefficients for all values `y`, with the cutoff `ε > 0` times the largest
singular value. -/
theorem IsSvd.flooredSolve_eq {K' : Type*} [Fintype K'] {z : N → Q → ℝ}
    {u : K → EuclideanSpace ℝ N} {s : K → ℝ} {v : K → EuclideanSpace ℝ (Option Q)} {m : ℝ}
    {u' : K' → EuclideanSpace ℝ N} {s' : K' → ℝ} {v' : K' → EuclideanSpace ℝ (Option Q)} {m' : ℝ}
    (h : IsSvd z u s v m) (h' : IsSvd z u' s' v' m') {ε : ℝ} (hε : 0 < ε)
    (y : EuclideanSpace ℝ N) :
    flooredSolve u s v (ε * m) y = flooredSolve u' s' v' (ε * m') y := by
  classical
  obtain ⟨p, hp⟩ := exists_polynomial_tendsto (δ := ε ^ 2) (by positivity)
  exact tendsto_nhds_unique (h.tendsto_polySolve hε hp y) (h'.tendsto_polySolve hε hp y)

/-- **Least squares through a pseudo-inverse is measurable.** The design `z` and the values `y`
depend measurably on `x`. For every `x` take any singular value decomposition of the design, which
may be chosen without any regularity in `x`. Let `ε > 0`, and let the cutoff be `ε` times the
largest singular value. Then the coefficients `flooredSolve` are a measurable function of `x`.

Proof: with `A` the design as a matrix, the coefficients are the limit of `p_n(AᵀA / m²) Aᵀ y / m²`
for polynomials `p_n`, and each of these is continuous in `A`, `y` and `1 / m²`. -/
theorem measurable_flooredSolve {X : Type*} [MeasurableSpace X] {z : X → N → Q → ℝ}
    (hz : Measurable z) {y : X → EuclideanSpace ℝ N} (hy : Measurable y) {κ : X → Type*}
    [∀ x, Fintype (κ x)] {u : ∀ x, κ x → EuclideanSpace ℝ N} {s : ∀ x, κ x → ℝ}
    {v : ∀ x, κ x → EuclideanSpace ℝ (Option Q)} {m : X → ℝ}
    (h : ∀ x, IsSvd (z x) (u x) (s x) (v x) (m x)) {ε : ℝ} (hε : 0 < ε) :
    Measurable fun x => flooredSolve (u x) (s x) (v x) (ε * m x) (y x) := by
  classical
  obtain ⟨p, hp⟩ := exists_polynomial_tendsto (δ := ε ^ 2) (by positivity)
  have hc : Measurable fun x => (‖designMap (z x)‖ ^ 2)⁻¹ :=
    ((continuous_designMap.norm.measurable.comp hz).pow_const 2).inv
  exact measurable_of_tendsto_metrizable
    (fun n => (continuous_polySolve (p n)).measurable.comp (hc.prodMk (hz.prodMk hy)))
    (tendsto_pi_nhds.2 fun x => (h x).tendsto_polySolve hε hp (y x))

/-- **A singular value decomposition exists** for the design of every nonempty set of training
rows. The number of its terms is the rank of the design, which depends on the rows. -/
theorem exists_isSvd [Nonempty N] (z : N → Q → ℝ) : ∃ (k : Type) (_ : Fintype k)
    (u : k → EuclideanSpace ℝ N) (s : k → ℝ) (v : k → EuclideanSpace ℝ (Option Q)) (m : ℝ),
    IsSvd z u s v m := by
  classical
  set A := designMap z
  have hT : ((A.adjoint ∘L A : _ →L[ℝ] _) : EuclideanSpace ℝ (Option Q) →ₗ[ℝ] _).IsSymmetric := by
    intro a b
    simp [ContinuousLinearMap.adjoint_inner_left, ContinuousLinearMap.adjoint_inner_right]
  set e := hT.eigenvectorBasis rfl
  set l := hT.eigenvalues rfl
  have he : ∀ i, A.adjoint (A (e i)) = l i • e i := fun i => hT.apply_eigenvectorBasis rfl i
  have hinner : ∀ i j, ⟪A (e i), A (e j)⟫ = if i = j then l i else 0 := fun i j => by
    rw [← ContinuousLinearMap.adjoint_inner_left, he, real_inner_smul_left,
      orthonormal_iff_ite.1 e.orthonormal]
    simp
  have hl : ∀ i, l i = ‖A (e i)‖ ^ 2 := fun i => by
    rw [← real_inner_self_eq_norm_sq, hinner, ite_eq_left rfl]
  have hsum : ∀ w, A w = ∑ i : {i // 0 < l i}, ⟪e i, w⟫ • A (e i) := fun w => by
    have h0 : ∀ i, l i ≤ 0 → A (e i) = 0 := fun i hi => by
      have h2 : ‖A (e i)‖ ^ 2 = 0 := le_antisymm (hl i ▸ hi) (sq_nonneg _)
      simpa using h2
    conv_lhs => rw [← e.sum_repr w, map_sum]
    simp only [map_smul, e.repr_apply_apply]
    rw [← sum_subtype (univ.filter fun i => 0 < l i) (by simp) fun i => ⟪e i, w⟫ • A (e i)]
    refine (sum_filter_of_ne fun i _ hne => ?_).symm
    by_contra hc
    exact hne (by rw [h0 i (not_lt.1 hc), smul_zero])
  have hentry : ∀ n j, (j.elim 1 (z n) : ℝ) = ∑ i : {i // 0 < l i}, A (e i) n * e i j :=
    fun n j => by
      have h1 := congrArg (fun a : EuclideanSpace ℝ N => a n) (hsum (EuclideanSpace.single j 1))
      simp only [A, designMap_apply] at h1
      simpa [EuclideanSpace.inner_single_right, mul_comm] using h1
  have hne : Nonempty {i // 0 < l i} := by
    by_contra hc
    rw [not_nonempty_iff] at hc
    simpa using hentry (Classical.arbitrary N) none
  have hpos : ∀ i : {i // 0 < l i}, 0 < √(l i) := fun i => Real.sqrt_pos.2 i.property
  obtain ⟨i₀, hi₀⟩ := Finite.exists_max fun i : {i // 0 < l i} => √(l i)
  refine ⟨{i // 0 < l i}, inferInstance, fun i => (√(l i))⁻¹ • A (e i), fun i => √(l i),
    fun i => e i, √(l i₀), ?_, e.orthonormal.comp _ Subtype.val_injective,
    fun i => Real.sqrt_nonneg _, hi₀, ⟨i₀, rfl⟩, fun n j => ?_⟩
  · rw [orthonormal_iff_ite]
    intro i j
    rw [real_inner_smul_left, real_inner_smul_right, hinner]
    by_cases hij : i = j
    · subst hij
      have h1 := (hpos i).ne'
      rw [ite_eq_left rfl, ite_eq_left rfl]
      nth_rw 3 [← Real.mul_self_sqrt i.property.le]
      field_simp
    · rw [ite_eq_right fun h => hij (Subtype.ext h), ite_eq_right hij, mul_zero, mul_zero]
  · rw [hentry]
    refine sum_congr rfl fun i _ => ?_
    rw [PiLp.smul_apply, smul_eq_mul, mul_inv_cancel_left₀ (hpos i).ne']

end Telescopic
