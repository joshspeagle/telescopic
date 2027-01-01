import Telescopic.Errors.Weights

/-!
# The jackknife standard error of the adjusted estimate

Each replicate trains the weights that adjust the other folds. The reported standard error is the
jackknife's, which counts this dependence. It is the standard error of the mean of the
pseudo-values, and the pseudo-value of a replicate is its adjusted value minus a second part. That
part is the sum, over the folds that the replicate trains, of the change of the sum of their
adjusted values when the replicate leaves the training rows, with the decisions of the fit kept.

This file writes down the pseudo-values of the code. It bounds how far they are from the values
`a_r - z_r · b` at fixed weights `b`, in terms of the error of the weights and of the sums of `z`
over the folds. The closed form of the change is the one of `normal_without_row` in `Normal.lean`.

Code: `_cross_fit`, `_guarded_least_squares` and `_with_errors` in
`src/telescopic/control_variates.py`.
-/

namespace Telescopic

open MeasureTheory Filter Finset
open scoped Topology

variable {K : Type*} [Fintype K]

section Weights

variable {N : Type*} [Fintype N] [DecidableEq N]
  {solve : (N → K → ℝ) → (N → ℝ) → Option K → ℝ}

/-- The first test of the code: some column of `z` has a mean over the training rows that is far
from 0 (`FarFromZero t`). -/
def Rejects (t : ℝ) (x : N → ℝ × (K → ℝ)) : Prop := ∃ j, FarFromZero t fun n => (x n).2 j

open Classical in
/-- The least-squares weights where `keep` holds for the training rows, and 0 elsewhere. -/
noncomputable def keptWeights (solve : (N → K → ℝ) → (N → ℝ) → Option K → ℝ)
    (keep : (N → ℝ × (K → ℝ)) → Prop) (x : N → ℝ × (K → ℝ)) (k : K) : ℝ :=
  if keep x then solve (fun n => (x n).2) (fun n => (x n).1) (some k) else 0

/-- The weights of the code are the least-squares weights where neither the first test nor one of
the others rejects, and 0 elsewhere. -/
theorem codeWeights_eq (t ρ η : ℝ) : codeWeights solve t ρ η =
    keptWeights solve fun x => ¬ (Rejects t x ∨ Drops solve ρ η x) := by
  ext x k
  by_cases h : Rejects t x ∨ Drops solve ρ η x
  · exact (ite_eq_left h).trans (ite_eq_right (not_not.2 h)).symm
  · exact (ite_eq_right h).trans (ite_eq_left h).symm

end Weights

/-- **The weights converge.** Let the rows satisfy `SettledRows`. Let `l > 0` and
`l |w|² ≤ quad M w ≤ L |w|²` for every `w`. From some `R` on, let `solve` compute least squares
through a pseudo-inverse with the relative cutoff `ε`, where `ε² L < l`. Let `η < 1`. Then the
weights converge to the limits of the least-squares coefficients, whether or not the tests other
than the first keep them. Where such a limit is not 0, the tests keep the weights from some point
on. Where it is 0, both choices tend to 0. -/
theorem SettledRows.tendsto_keptWeights {N : ℕ → Type*} [∀ R, Fintype (N R)]
    [∀ R, DecidableEq (N R)] {x : ∀ R, N R → ℝ × (K → ℝ)} {M : Option K → Option K → ℝ}
    {β : Option K → ℝ} {V : ℝ} (h : SettledRows x M β V) {l L ε : ℝ} (hl : 0 < l)
    (hlow : ∀ w, l * ∑ j, w j ^ 2 ≤ quad M w) (hup : ∀ w, quad M w ≤ L * ∑ j, w j ^ 2)
    (hεL : ε ^ 2 * L < l) {solve : ∀ R, (N R → K → ℝ) → (N R → ℝ) → Option K → ℝ}
    (hs : ∀ᶠ R in atTop, IsCutoffSolve ε (solve R)) (ρ : ℝ) {η : ℝ} (hη : η < 1) (k : K) :
    Tendsto (fun R => keptWeights (solve R) (fun x => ¬ Drops (solve R) ρ η x) (x R) k) atTop
      (𝓝 (β (some k))) := by
  have h1 := h.tendsto_solve hl hlow hup hεL hs (some k)
  by_cases hk : β (some k) = 0
  · rw [hk] at h1 ⊢
    refine squeeze_zero_norm (fun R => ?_) (norm_zero (E := ℝ) ▸ h1.norm)
    unfold keptWeights
    split_ifs
    · exact le_rfl
    · rw [norm_zero]; exact norm_nonneg _
  · refine h1.congr' ?_
    filter_upwards [h.eventually_not_drops hl hlow hup hεL hs ρ hη hk] with R hR
    rw [keptWeights, ite_eq_left hR]

variable {I J : Type*} [Fintype I] [DecidableEq I] [Fintype J] [DecidableEq J] {fold : I → J}

/-- The sum of the column `k` of `z` over the replicates of the fold `c`. -/
def foldSum (fold : I → J) (x : I → ℝ × (K → ℝ)) (c : J) (k : K) : ℝ :=
  ∑ s with fold s = c, (x s).2 k

/-- For a replicate `n` that trains the fold `c`: the sums of `z` over `c` times the column `n` of
the pseudo-inverse, times the leave-one-out residual of `n`. This is the change of the sum of the
adjusted values of `c` when `n` leaves the training rows. -/
noncomputable def foldChange (fold : I → J)
    (solve : ∀ c, ({s // fold s ≠ c} → K → ℝ) → ({s // fold s ≠ c} → ℝ) → Option K → ℝ)
    (x : I → ℝ × (K → ℝ)) (c : J) (n : {s // fold s ≠ c}) : ℝ :=
  (∑ k, foldSum fold x c k * solve c (fun s => (x s).2) (Pi.single n 1) (some k)) *
    looResidual (solve c) (fun s => (x s).2) (fun s => (x s).1) n

open Classical in
/-- **The pseudo-values of the code.** The adjusted value of the replicate `r`, minus the sum of
`foldChange` over the folds that `r` trains and whose weights are kept. -/
noncomputable def pseudoValue (fold : I → J)
    (solve : ∀ c, ({s // fold s ≠ c} → K → ℝ) → ({s // fold s ≠ c} → ℝ) → Option K → ℝ)
    (keep : ∀ c, ({s // fold s ≠ c} → ℝ × (K → ℝ)) → Prop) (x : I → ℝ × (K → ℝ)) (r : I) : ℝ :=
  adjusted fold (fun c => keptWeights (solve c) (keep c)) x r - ∑ c, if h : fold r ≠ c then
    if keep c (fun s => x s) then foldChange fold solve x c ⟨r, h⟩ else 0 else 0

theorem pseudoValue_congr
    {solve : ∀ c, ({s // fold s ≠ c} → K → ℝ) → ({s // fold s ≠ c} → ℝ) → Option K → ℝ}
    {keep keep' : ∀ c, ({s // fold s ≠ c} → ℝ × (K → ℝ)) → Prop} {x : I → ℝ × (K → ℝ)}
    (h : ∀ c, keep c (fun s => x s) ↔ keep' c fun s => x s) :
    pseudoValue fold solve keep x = pseudoValue fold solve keep' x := by
  classical
  ext r
  exact congrArg₂ _ (congrArg₂ _ rfl (sum_congr rfl fun k _ => congrArg _
    (if_congr (h _) rfl rfl))) (sum_congr rfl fun c _ =>
      dite_congr rfl (fun _ => if_congr (h c) rfl rfl) fun _ => rfl)

/-- The value `a_r - z_r · b` of a replicate at the fixed weights `b`. -/
def fixedValue (b : K → ℝ) (x : ℝ × (K → ℝ)) : ℝ := x.1 - ∑ k, x.2 k * b k

variable {solve : ∀ c, ({s // fold s ≠ c} → K → ℝ) → ({s // fold s ≠ c} → ℝ) → Option K → ℝ}
  {keep : ∀ c, ({s // fold s ≠ c} → ℝ × (K → ℝ)) → Prop}

/-! ### The distance from the values at fixed weights -/

omit [Fintype I] [DecidableEq I] [Fintype J] [DecidableEq J] in
theorem adjusted_sub_fixedValue (w : (c : J) → ({s // fold s ≠ c} → ℝ × (K → ℝ)) → K → ℝ)
    (b : K → ℝ) (x : I → ℝ × (K → ℝ)) (r : I) : adjusted fold w x r - fixedValue b (x r) =
      -∑ k, (x r).2 k * (w (fold r) (fun s => x s) k - b k) := by
  simp only [adjusted, fixedValue, mul_sub, sum_sub_distrib]
  ring

omit [DecidableEq I] in
theorem sum_adjusted_sub (w : (c : J) → ({s // fold s ≠ c} → ℝ × (K → ℝ)) → K → ℝ) (b : K → ℝ)
    (x : I → ℝ × (K → ℝ)) : ∑ r, adjusted fold w x r - ∑ r, fixedValue b (x r) =
      -∑ c, ∑ k, foldSum fold x c k * (w c (fun s => x s) k - b k) := by
  rw [← sum_sub_distrib]
  simp only [adjusted_sub_fixedValue, sum_neg_distrib, foldSum, sum_mul]
  rw [← sum_fiberwise univ fold]
  congr 1
  refine sum_congr rfl fun c _ => ?_
  rw [sum_comm]
  refine sum_congr rfl fun k _ => sum_congr rfl fun r hr => ?_
  rw [(mem_filter.1 hr).2]

/-- **The distance of the pseudo-values from the values at fixed weights.** Let the squared error of
the weights of every fold be at most `δ₁`. For every fold let the squares of `foldChange` add up to
at most `δ₂` times the squared length of the sums of `z` over the fold. Then the squared distances
between the pseudo-values and the values at the weights `b` add up to at most
`2 δ₁ ∑ |z_r|² + 2 J δ₂ ∑ |S_c|²`, for `J` folds with the sums `S_c`. -/
theorem sum_sq_pseudoValue_sub_le {b : K → ℝ} {x : I → ℝ × (K → ℝ)} {δ₁ δ₂ : ℝ}
    (h₁ : ∀ c, ∑ k, (keptWeights (solve c) (keep c) (fun s => x s) k - b k) ^ 2 ≤ δ₁)
    (h₂ : ∀ c, ∑ n, foldChange fold solve x c n ^ 2 ≤ δ₂ * ∑ k, foldSum fold x c k ^ 2) :
    ∑ r, (pseudoValue fold solve keep x r - fixedValue b (x r)) ^ 2 ≤
      2 * (δ₁ * ∑ r, ∑ k, (x r).2 k ^ 2) +
        2 * (Fintype.card J * (δ₂ * ∑ c, ∑ k, foldSum fold x c k ^ 2)) := by
  classical
  obtain ⟨D, hD⟩ : ∃ D : I → J → ℝ, ∀ r c, D r c = if h : fold r ≠ c then
      if keep c (fun s => x s) then foldChange fold solve x c ⟨r, h⟩ else 0 else 0 :=
    ⟨_, fun _ _ => rfl⟩
  have h3 : ∀ r, (pseudoValue fold solve keep x r - fixedValue b (x r)) ^ 2 ≤
      2 * (δ₁ * ∑ k, (x r).2 k ^ 2) + 2 * (Fintype.card J * ∑ c, D r c ^ 2) := by
    intro r
    have h4 : pseudoValue fold solve keep x r - fixedValue b (x r) =
        -∑ k, (x r).2 k * (keptWeights (solve (fold r)) (keep (fold r)) (fun s => x s) k - b k) -
          ∑ c, D r c := by
      rw [pseudoValue, sub_right_comm, adjusted_sub_fixedValue]
      simp only [hD]
    have h5 := sum_mul_sq_le_sq_mul_sq univ (fun k => (x r).2 k)
      fun k => keptWeights (solve (fold r)) (keep (fold r)) (fun s => x s) k - b k
    have h6 := sum_mul_sq_le_sq_mul_sq univ (fun _ => 1) fun c => D r c
    have h7 : 0 ≤ ∑ k, (x r).2 k ^ 2 := sum_nonneg fun _ _ => sq_nonneg _
    have h8 := mul_le_mul_of_nonneg_left (h₁ (fold r)) h7
    rw [h4]
    simp only [one_mul, one_pow, sum_const, card_univ, nsmul_eq_mul, mul_one] at h6
    nlinarith [sq_nonneg (∑ k, (x r).2 k *
      (keptWeights (solve (fold r)) (keep (fold r)) (fun s => x s) k - b k) - ∑ c, D r c)]
  have h4 : ∀ c, ∑ r, D r c ^ 2 ≤ δ₂ * ∑ k, foldSum fold x c k ^ 2 := by
    intro c
    refine le_trans ?_ (h₂ c)
    have h5 : ∑ r, D r c ^ 2 = ∑ r with fold r ≠ c, D r c ^ 2 := by
      rw [sum_filter_of_ne]
      intro r _ hr hc
      exact hr (by rw [hD, dite_eq_right (by simpa using hc), sq, zero_mul])
    rw [h5, sum_subtype (p := fun r => fold r ≠ c) (univ.filter fun r => fold r ≠ c) (by simp)
      fun r => D r c ^ 2]
    refine sum_le_sum fun n _ => ?_
    rw [hD, dite_eq_left n.property]
    split_ifs
    · exact le_rfl
    · simpa using sq_nonneg _
  refine (sum_le_sum fun r _ => h3 r).trans ?_
  rw [sum_add_distrib, ← mul_sum, ← mul_sum, ← mul_sum, ← mul_sum,
    sum_comm (f := fun r c => D r c ^ 2)]
  gcongr
  rw [mul_sum]
  exact sum_le_sum fun c _ => h4 c

/-! ### Measurability -/

section Measurability

variable {ε : ℝ}

section Solve

variable {N : Type*} [Fintype N] [DecidableEq N]
  {solve : (N → K → ℝ) → (N → ℝ) → Option K → ℝ} (hs : Nonempty N → IsCutoffSolve ε solve)
  (hε : 0 < ε)

include hs hε

omit [DecidableEq N] in
theorem measurable_solve {X : Type*} [MeasurableSpace X] {z : X → N → K → ℝ} (hz : Measurable z)
    {y : X → N → ℝ} (hy : Measurable y) : Measurable fun x => solve (z x) (y x) := by
  cases isEmpty_or_nonempty N with
  | inl _ =>
    refine measurable_const' fun x x' => ?_
    rw [Subsingleton.elim (z x) (z x'), Subsingleton.elim (y x) (y x')]
  | inr h => exact .of_eval fun j => (hs h).measurable hε j hz hy

theorem measurable_leverage (n : N) :
    Measurable fun x : N → ℝ × (K → ℝ) => leverage solve (fun n => (x n).2) n :=
  measurable_rowDot (by fun_prop) (measurable_solve hs hε (by fun_prop) measurable_const)

theorem measurable_looResidual (n : N) : Measurable fun x : N → ℝ × (K → ℝ) =>
    looResidual solve (fun n => (x n).2) (fun n => (x n).1) n :=
  ((measurable_pi_apply n).fst.sub (measurable_rowDot (by fun_prop)
    (measurable_solve hs hε (by fun_prop) (by fun_prop)))).div
      (measurable_const.sub (measurable_leverage hs hε n))

theorem measurableSet_drops (ρ η : ℝ) : MeasurableSet {x | Drops solve ρ η x} := by
  have h := measurable_looResidual hs hε
  simp only [Drops, HeavyTail, Set.ofPred_or, Set.ofPred_exists, Set.ofPred_and, Set.ofPred_forall]
  refine .union (.iUnion fun j => .inter (.iInter fun n => measurableSet_lt ?_ ?_)
    (.iUnion fun n => measurableSet_lt ?_ ?_))
      (.union (.iUnion fun n => measurableSet_lt measurable_const (measurable_leverage hs hε n))
        (measurableSet_le ?_ ?_)) <;> fun_prop

omit [DecidableEq N] in
theorem measurable_keptWeights {keep : (N → ℝ × (K → ℝ)) → Prop}
    (hk : MeasurableSet {x | keep x}) : Measurable (keptWeights solve keep) := by
  classical
  exact measurable_pi_iff.2 fun k => Measurable.ite hk
    ((measurable_pi_apply _).comp (measurable_solve hs hε (by fun_prop) (by fun_prop)))
    measurable_const

end Solve

theorem measurable_pseudoValue (hs : ∀ c, Nonempty {s // fold s ≠ c} → IsCutoffSolve ε (solve c))
    (hε : 0 < ε) (hk : ∀ c, MeasurableSet {x | keep c x}) (r : I) :
    Measurable fun x => pseudoValue fold solve keep x r := by
  classical
  have hres : ∀ c, Measurable fun (x : I → ℝ × (K → ℝ)) (s : {s // fold s ≠ c}) => x s :=
    fun c => by fun_prop
  refine Measurable.sub ?_ (Finset.measurable_sum _ fun c _ => ?_)
  · refine (measurable_pi_apply r).fst.sub (Finset.measurable_sum _ fun k _ =>
      Measurable.mul (by fun_prop) ?_)
    exact (measurable_pi_apply k).comp ((measurable_keptWeights (hs _) hε (hk _)).comp (hres _))
  · by_cases h : fold r ≠ c
    · simp only [dite_eq_left h]
      refine Measurable.ite (hres c (hk c)) (Measurable.mul (Finset.measurable_sum _ fun k _ =>
        Measurable.mul ?_ ?_) ?_) measurable_const
      · exact Finset.measurable_sum _ fun _ _ => by fun_prop
      · exact (measurable_pi_apply _).comp
          (measurable_solve (hs c) hε (by fun_prop) measurable_const)
      · exact (measurable_looResidual (hs c) hε _).comp (hres c)
    · simp only [dite_eq_right h]
      exact measurable_const

end Measurability

end Telescopic
