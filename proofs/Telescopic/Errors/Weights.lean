import Telescopic.Errors.Largest
import Telescopic.Errors.Normal

/-!
# The weights of the code converge

The weights of a fold are computed from the training rows `(a, z)` of the other folds. This file
takes a sequence of sets of training rows whose averages converge (`SettledRows`) and proves that
the least-squares coefficients converge to the vector `β` that the limits select, and that the
leverages tend to 0. It proves that the heavy-tail test, the leverage test and the leave-one-out
test of the code keep the weights from some point on, unless the limit of the weights is 0. It also
bounds the part that the jackknife adds. `Jackknife.lean` concludes that the weights converge
whether or not these tests keep them (`SettledRows.tendsto_keptWeights`).

Everything here is about fixed sequences of numbers. `Folds.lean` shows that independent rows
with finite second moments give such sequences with probability 1. The test for a mean far from 0
is left out here, because a valid run raises it with a small probability that does not vanish.

Code: `_guarded_least_squares` and `_cross_fit` in `src/telescopic/control_variates.py`.
-/

namespace Telescopic

open Filter Finset
open scoped Topology

variable {K : Type*} [Fintype K]

/-- The averages over the training rows converge. `x R n` is the row `(a, z)` of the training
replicate `n` in the set number `R`. `M` holds the limits of the averages of the products of two
columns of the design `(1, z)`. The residual at `β` has an average product with every column that
tends to 0, and `V` bounds its average square from some `R` on. The number of training rows tends to
infinity, and the largest squared row divided by this number tends to 0. -/
structure SettledRows {N : ℕ → Type*} [∀ R, Fintype (N R)] (x : ∀ R, N R → ℝ × (K → ℝ))
    (M : Option K → Option K → ℝ) (β : Option K → ℝ) (V : ℝ) : Prop where
  /-- The number of training rows tends to infinity. -/
  card : Tendsto (fun R => (Fintype.card (N R) : ℝ)) atTop atTop
  /-- The average product of the columns `j` and `k` of the design tends to `M j k`. -/
  gram : ∀ j k, Tendsto (fun R => mean fun n => (j.elim 1 (x R n).2 : ℝ) * k.elim 1 (x R n).2)
    atTop (𝓝 (M j k))
  /-- The average product of each column with the residual at `β` tends to 0. -/
  cross : ∀ j : Option K, Tendsto (fun R => mean fun n => (j.elim 1 (x R n).2 : ℝ) *
    ((x R n).1 - rowDot (x R n).2 β)) atTop (𝓝 0)
  /-- The average squared residual at `β` is at most `V` from some point on. -/
  resid : ∀ᶠ R in atTop, (mean fun n => ((x R n).1 - rowDot (x R n).2 β) ^ 2) ≤ V
  /-- No single row of the design holds a share of the total that stays positive. -/
  small : ∀ δ > 0, ∀ᶠ R in atTop, ∀ n, rowSq (x R n).2 ≤ δ * Fintype.card (N R)

/-- The quadratic form of `M` at `w`. -/
def quad (M : Option K → Option K → ℝ) (w : Option K → ℝ) : ℝ := ∑ j, ∑ k, M j k * (w j * w k)

theorem sum_sq_rowDot {N : Type*} [Fintype N] (z : N → K → ℝ) (w : Option K → ℝ) :
    ∑ n, rowDot (z n) w ^ 2 =
      ∑ j : Option K, ∑ k : Option K,
        (∑ n, (j.elim 1 (z n) : ℝ) * k.elim 1 (z n)) * (w j * w k) := by
  simp only [rowDot, sq, sum_mul_sum]
  rw [sum_comm]
  refine sum_congr rfl fun j _ => ?_
  rw [sum_comm]
  refine sum_congr rfl fun k _ => ?_
  rw [sum_mul]
  exact sum_congr rfl fun _ _ => by ring

theorem abs_quad_sub_le (M M' : Option K → Option K → ℝ) (w : Option K → ℝ) :
    |quad M w - quad M' w| ≤ (∑ j, ∑ k, |M j k - M' j k|) * ∑ j, w j ^ 2 := by
  simp only [quad, ← sum_sub_distrib, ← sub_mul, sum_mul]
  refine (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun j _ => ?_)
  refine (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun k _ => ?_)
  rw [abs_mul]
  refine mul_le_mul_of_nonneg_left ?_ (abs_nonneg _)
  have h1 := single_le_sum (f := fun j => w j ^ 2) (fun _ _ => sq_nonneg _) (mem_univ j)
  have h2 := single_le_sum (f := fun j => w j ^ 2) (fun _ _ => sq_nonneg _) (mem_univ k)
  rw [abs_mul]
  nlinarith [sq_nonneg (|w j| - |w k|), sq_abs (w j), sq_abs (w k)]

/-- The tests of the code that depend on the tails and on the fit: a column of `z` has a heavy
tail, a leverage exceeds `1 - η`, or the leave-one-out error of the fit is not below that of the
mean alone. The weights are then 0. -/
def Drops {N : Type*} [Fintype N] [DecidableEq N]
    (solve : (N → K → ℝ) → (N → ℝ) → Option K → ℝ) (ρ η : ℝ) (x : N → ℝ × (K → ℝ)) : Prop :=
  (∃ j, HeavyTail ρ fun n => (x n).2 j) ∨
    (∃ n, 1 - η < leverage solve (fun n => (x n).2) n) ∨
    spread (fun n => (x n).1) / Fintype.card N *
        ((Fintype.card N : ℝ) / (Fintype.card N - 1)) ^ 2 ≤
      mean fun n => looResidual solve (fun n => (x n).2) (fun n => (x n).1) n ^ 2

namespace SettledRows

variable {N : ℕ → Type*} [∀ R, Fintype (N R)] {x : ∀ R, N R → ℝ × (K → ℝ)}
  {M : Option K → Option K → ℝ} {β : Option K → ℝ} {V : ℝ} (h : SettledRows x M β V)
  {l L ε : ℝ} (hl : 0 < l) (hlow : ∀ w, l * ∑ j, w j ^ 2 ≤ quad M w)
  (hup : ∀ w, quad M w ≤ L * ∑ j, w j ^ 2) (hεL : ε ^ 2 * L < l)
  {solve : ∀ R, (N R → K → ℝ) → (N R → ℝ) → Option K → ℝ}
  (hs : ∀ᶠ R in atTop, IsCutoffSolve ε (solve R))

include h

theorem card_pos : ∀ᶠ R in atTop, (0 : ℝ) < Fintype.card (N R) := h.card.eventually_gt_atTop 0

include hl hlow hup hεL hs in
theorem eventually_normal : ∀ᶠ R in atTop,
    (∀ w, l / 2 * Fintype.card (N R) * ∑ j, w j ^ 2 ≤ ∑ n, rowDot (x R n).2 w ^ 2) ∧
      ∀ y, ∀ j : Option K, ∑ n, (j.elim 1 (x R n).2 : ℝ) *
        (y n - rowDot (x R n).2 (solve R (fun n => (x R n).2) y)) = 0 := by
  obtain ⟨κ, hκ0, hκ1, hκ2⟩ : ∃ κ > 0, κ ≤ l / 2 ∧ ε ^ 2 * (L + κ) < l - κ := by
    refine ⟨min (l / 2) ((l - ε ^ 2 * L) / (2 * (1 + ε ^ 2))),
      lt_min (by positivity) (div_pos (sub_pos.2 hεL) (by positivity)), min_le_left _ _, ?_⟩
    have h1 := min_le_right (l / 2) ((l - ε ^ 2 * L) / (2 * (1 + ε ^ 2)))
    rw [le_div_iff₀ (by positivity)] at h1
    nlinarith [sub_pos.2 hεL]
  have h1 : Tendsto (fun R => ∑ j : Option K, ∑ k : Option K,
      |(mean fun n => (j.elim 1 (x R n).2 : ℝ) * k.elim 1 (x R n).2) - M j k|) atTop (𝓝 0) := by
    simpa using tendsto_finsetSum univ fun j _ => tendsto_finsetSum univ fun k _ =>
      ((h.gram j k).sub_const (M j k)).abs
  filter_upwards [h1.eventually_lt_const hκ0, h.card_pos, hs] with R hR hN hs
  have h2 : ∀ w, ∑ n, rowDot (x R n).2 w ^ 2 = Fintype.card (N R) *
      quad (fun j k => mean fun n => (j.elim 1 (x R n).2 : ℝ) * k.elim 1 (x R n).2) w := by
    intro w
    simp only [sum_sq_rowDot, quad, mul_sum (s := univ (α := Option K))]
    exact sum_congr rfl fun j _ => sum_congr rfl fun k _ => by rw [← card_mul_mean, mul_assoc]
  have h3 : ∀ w : Option K → ℝ, 0 ≤ ∑ j, w j ^ 2 := fun w => sum_nonneg fun _ _ => sq_nonneg _
  have h4 := fun w => (abs_quad_sub_le (fun j k => mean fun n =>
    (j.elim 1 (x R n).2 : ℝ) * k.elim 1 (x R n).2) M w).trans
      (mul_le_mul_of_nonneg_right hR.le (h3 w))
  have h5 : ∀ w, (l - κ) * Fintype.card (N R) * ∑ j, w j ^ 2 ≤ ∑ n, rowDot (x R n).2 w ^ 2 := by
    intro w
    rw [h2, mul_comm (l - κ), mul_assoc]
    refine mul_le_mul_of_nonneg_left ?_ hN.le
    linarith [hlow w, (abs_le.1 (h4 w)).1]
  have h6 : ∀ w, ∑ n, rowDot (x R n).2 w ^ 2 ≤ (L + κ) * Fintype.card (N R) * ∑ j, w j ^ 2 := by
    intro w
    rw [h2, mul_comm (L + κ), mul_assoc]
    refine mul_le_mul_of_nonneg_left ?_ hN.le
    linarith [hup w, (abs_le.1 (h4 w)).2]
  refine ⟨fun w => le_trans ?_ (h5 w), hs.normal h5 h6 ?_⟩
  · have := h3 w
    gcongr
    linarith
  · rw [← mul_assoc]
    gcongr

include hl hlow hup hεL hs in
/-- **The least-squares coefficients converge.** Let the rows satisfy `SettledRows`. Let `l > 0` and
`l |w|² ≤ quad M w ≤ L |w|²` for every `w`. From some `R` on, let `solve` compute least squares
through a pseudo-inverse with the relative cutoff `ε`, where `ε² L < l`. Then the coefficients of
the training rows converge to `β`. -/
theorem tendsto_solve (j : Option K) :
    Tendsto (fun R => solve R (fun n => (x R n).2) (fun n => (x R n).1) j) atTop (𝓝 (β j)) := by
  have h1 : Tendsto (fun R => (l / 2)⁻¹ ^ 2 * ∑ j : Option K, (mean fun n =>
      (j.elim 1 (x R n).2 : ℝ) * ((x R n).1 - rowDot (x R n).2 β)) ^ 2) atTop (𝓝 0) := by
    simpa using (tendsto_finsetSum univ fun j _ => (h.cross j).pow 2).const_mul ((l / 2)⁻¹ ^ 2)
  have h2 : Tendsto (fun R => (solve R (fun n => (x R n).2) (fun n => (x R n).1) j - β j) ^ 2)
      atTop (𝓝 0) := by
    refine squeeze_zero' (Eventually.of_forall fun _ => sq_nonneg _) ?_ h1
    filter_upwards [h.eventually_normal hl hlow hup hεL hs, h.card_pos] with R hR hN
    obtain ⟨b, hb⟩ : ∃ b, b = solve R (fun n => (x R n).2) (fun n => (x R n).1) := ⟨_, rfl⟩
    have h3 := sq_norm_le_of_normal (z := fun n => (x R n).2) (by positivity) hR.1
      (g := fun n => (x R n).1 - rowDot (x R n).2 β) (w := b - β) fun j => by
        have h4 := hR.2 (fun n => (x R n).1) j
        rw [← hb] at h4
        rw [← h4]
        refine sum_congr rfl fun n _ => ?_
        rw [rowDot_sub]
        ring
    have h5 := single_le_sum (f := fun j => (b - β) j ^ 2) (fun _ _ => sq_nonneg _) (mem_univ j)
    have h6 : ∑ j : Option K, (∑ n, (j.elim 1 (x R n).2 : ℝ) *
        ((x R n).1 - rowDot (x R n).2 β)) ^ 2 = (Fintype.card (N R) : ℝ) ^ 2 *
          ∑ j : Option K, (mean fun n =>
            (j.elim 1 (x R n).2 : ℝ) * ((x R n).1 - rowDot (x R n).2 β)) ^ 2 := by
      rw [mul_sum]
      exact sum_congr rfl fun j _ => by rw [← card_mul_mean, mul_pow]
    rw [h6] at h3
    rw [← hb]
    refine h5.trans ?_
    rw [inv_pow, inv_mul_eq_div, le_div_iff₀ (by positivity)]
    refine le_of_mul_le_mul_left ?_ (by positivity : (0 : ℝ) < (Fintype.card (N R) : ℝ) ^ 2)
    linarith
  have h3 := ((Real.continuous_sqrt.tendsto 0).comp h2)
  simp only [Function.comp_def, Real.sqrt_zero, Real.sqrt_sq_eq_abs] at h3
  simpa using ((tendsto_zero_iff_abs_tendsto_zero _).2 h3).add_const (β j)

include hl hlow hup hεL hs in
/-- **The leverages tend to 0.** Let the rows satisfy `SettledRows`. Let `l > 0` and
`l |w|² ≤ quad M w ≤ L |w|²` for every `w`. From some `R` on, let `solve` compute least squares
through a pseudo-inverse with the relative cutoff `ε`, where `ε² L < l`. Then, for every `δ > 0` and
from some `R` on, every leverage is at most `δ` in absolute value. -/
theorem eventually_leverage_le [∀ R, DecidableEq (N R)] {δ : ℝ} (hδ : 0 < δ) :
    ∀ᶠ R in atTop, ∀ n, |leverage (solve R) (fun n => (x R n).2) n| ≤ δ := by
  filter_upwards [h.eventually_normal hl hlow hup hεL hs, h.card_pos,
    h.small (l / 2 * δ) (by positivity)] with R hR hN hR' n
  have h1 := (abs_leverage_le (z := fun n => (x R n).2) (by positivity) hR.1 hR.2 n).trans (hR' n)
  refine le_of_mul_le_mul_left ?_ (by positivity : 0 < l / 2 * Fintype.card (N R))
  linarith

include hl hlow hup hεL hs in
theorem eventually_residual_le : ∀ᶠ R in atTop,
    ∑ n, ((x R n).1 - rowDot (x R n).2 (solve R (fun n => (x R n).2) fun n => (x R n).1)) ^ 2 ≤
      V * Fintype.card (N R) := by
  filter_upwards [h.eventually_normal hl hlow hup hεL hs, h.card_pos, h.resid] with R hR hN hV
  have h1 := sum_sq_residual_eq (z := fun n => (x R n).2) (hR.2 fun n => (x R n).1) β
  rw [mean, div_le_iff₀ hN] at hV
  have h2 : 0 ≤ ∑ n, rowDot (x R n).2
      (solve R (fun n => (x R n).2) (fun n => (x R n).1) - β) ^ 2 :=
    sum_nonneg fun _ _ => sq_nonneg _
  linarith

include hl hlow hup hεL hs in
theorem eventually_not_heavyTail (ρ : ℝ) (j : K) :
    ∀ᶠ R in atTop, ¬ HeavyTail ρ fun n => (x R n).2 j := by
  classical
  filter_upwards [h.eventually_normal hl hlow hup hεL hs, h.card_pos,
    h.small (l / 16) (by positivity), h.card.eventually_ge_atTop (8 / l)]
    with R hR hN hR' hR8
  rintro ⟨-, n, hn⟩
  obtain ⟨m, hm⟩ : ∃ m, m = mean fun n => (x R n).2 j := ⟨_, rfl⟩
  have h1 := hR.1 (Pi.single (some j) 1 - Pi.single none m)
  have h2 : ∀ n, rowDot (x R n).2 (Pi.single (some j) 1 - Pi.single none m) = (x R n).2 j - m := by
    intro n
    simp [rowDot, Pi.single_apply, mul_sub, sum_sub_distrib]
  have h3 : ∑ i : Option K, (Pi.single (some j) 1 - Pi.single none m : Option K → ℝ) i ^ 2 =
      m ^ 2 + 1 := by
    simp [Fintype.sum_option, Pi.single_apply]
  simp only [h2, h3] at h1
  rw [spread, ← hm] at hn
  have h4 : (x R n).2 j ^ 2 ≤ rowSq (x R n).2 := by
    rw [rowSq_eq]
    have := single_le_sum (f := fun k => (x R n).2 k ^ 2) (fun _ _ => sq_nonneg _) (mem_univ j)
    linarith
  rw [div_le_iff₀ hl] at hR8
  have h5 := hR' n
  nlinarith [sq_nonneg ((x R n).2 j + m), mul_le_mul_of_nonneg_right hR8 (sq_nonneg m)]

omit [Fintype K] h in
theorem loo_lt {e g δ : ℝ} {n : ℝ} (he : 0 ≤ e) (hg : 0 < g) (hδ : 0 < δ)
    (hδ' : 4 * δ * (e + g) ≤ g) (hn : 1 < n) :
    e / (1 - δ) ^ 2 < (e + g) * (n / (n - 1)) ^ 2 := by
  have h1 : δ < 1 := by nlinarith [mul_nonneg hδ.le he]
  have h2 : 1 ≤ (n / (n - 1)) ^ 2 := by
    refine one_le_pow₀ ?_
    rw [one_le_div (by linarith)]
    linarith
  refine lt_of_lt_of_le ?_ (le_mul_of_one_le_right (by positivity) h2)
  rw [div_lt_iff₀ (by nlinarith [sq_nonneg (1 - δ)])]
  nlinarith [mul_nonneg (sq_nonneg δ) (add_nonneg he hg.le)]

include hl hlow hup hεL hs in
/-- **The code keeps the weights from some point on.** Let the rows satisfy `SettledRows`. Let
`l > 0` and `l |w|² ≤ quad M w ≤ L |w|²` for every `w`. From some `R` on, let `solve` compute least
squares through a pseudo-inverse with the relative cutoff `ε`, where `ε² L < l`. Let `η < 1`, and
let some weight in `β` differ from 0. Then from some `R` on no column of `z` has a heavy tail, no
leverage exceeds `1 - η`, and the leave-one-out error of the fit is below that of the mean alone. -/
theorem eventually_not_drops [∀ R, DecidableEq (N R)] (ρ : ℝ) {η : ℝ} (hη : η < 1) {k : K}
    (hk : β (some k) ≠ 0) : ∀ᶠ R in atTop, ¬ Drops (solve R) ρ η (x R) := by
  classical
  obtain ⟨g, hg⟩ : ∃ g, g = l / 2 * (β (some k) ^ 2 / 2) := ⟨_, rfl⟩
  have hk2 : 0 < β (some k) ^ 2 := by positivity
  have hg0 : 0 < g := by rw [hg]; positivity
  obtain ⟨δ, hδ⟩ : ∃ δ, δ = g / (4 * (|V| + g)) := ⟨_, rfl⟩
  have hδ0 : 0 < δ := by rw [hδ]; positivity
  have hδ1 : 4 * δ * (|V| + g) = g := by rw [hδ]; field_simp
  have hδ2 : δ < 1 := by nlinarith [mul_nonneg hδ0.le (abs_nonneg V)]
  have hb := ((h.tendsto_solve hl hlow hup hεL hs (some k)).pow 2).eventually_const_lt
    (half_lt_self hk2)
  filter_upwards [h.eventually_normal hl hlow hup hεL hs, h.card_pos,
    eventually_all.2 fun j => h.eventually_not_heavyTail hl hlow hup hεL hs ρ j,
    h.eventually_leverage_le hl hlow hup hεL hs hδ0,
    h.eventually_leverage_le hl hlow hup hεL hs (half_pos (sub_pos.2 hη)),
    h.eventually_residual_le hl hlow hup hεL hs, hb, h.card.eventually_gt_atTop 1]
    with R hR hN h1 h2 h3 h4 h5 h6
  rintro (⟨j, hj⟩ | ⟨n, hn⟩ | hloo)
  · exact h1 j hj
  · linarith [(abs_le.1 (h3 n)).2]
  refine absurd hloo (not_le.2 ?_)
  obtain ⟨b, hb⟩ : ∃ b, b = solve R (fun n => (x R n).2) (fun n => (x R n).1) := ⟨_, rfl⟩
  obtain ⟨E, hE⟩ : ∃ E, E = ∑ n, ((x R n).1 - rowDot (x R n).2 b) ^ 2 := ⟨_, rfl⟩
  have hE0 : 0 ≤ E := hE ▸ sum_nonneg fun _ _ => sq_nonneg _
  rw [← hb] at h4 h5
  rw [← hE] at h4
  -- the mean alone leaves a larger sum of squares than the fit
  have h7 : E + g * Fintype.card (N R) ≤ spread fun n => (x R n).1 := by
    obtain ⟨m, hm⟩ : ∃ m, m = mean fun n => (x R n).1 := ⟨_, rfl⟩
    have h8 := sum_sq_residual_eq (z := fun n => (x R n).2) (hR.2 fun n => (x R n).1)
      (Pi.single none m)
    have h9 : ∀ n, rowDot (x R n).2 (Pi.single none m) = m := fun n => by
      simp [rowDot, Pi.single_apply]
    have h10 := hR.1 (b - Pi.single none m)
    have h11 := single_le_sum (f := fun j => (b - Pi.single none m : Option K → ℝ) j ^ 2)
      (fun _ _ => sq_nonneg _) (mem_univ (some k))
    rw [← hb] at h8
    simp only [h9, ← hE] at h8
    simp only [Pi.sub_apply, ne_eq, reduceCtorEq, not_false_eq_true, Pi.single_eq_of_ne,
      sub_zero] at h10 h11
    rw [spread, ← hm, h8, hg]
    have h12 := mul_le_mul_of_nonneg_left (h5.le.trans h11)
      (by positivity : 0 ≤ l / 2 * Fintype.card (N R))
    linarith
  have h8 : (mean fun n => looResidual (solve R) (fun n => (x R n).2) (fun n => (x R n).1) n ^ 2) ≤
      E / Fintype.card (N R) / (1 - δ) ^ 2 := by
    rw [mean, div_right_comm]
    refine div_le_div_of_nonneg_right ?_ hN.le
    rw [hE, sum_div]
    refine sum_le_sum fun n _ => ?_
    rw [looResidual, div_pow, ← hb]
    have h9 : (1 - δ) ^ 2 ≤ (1 - leverage (solve R) (fun n => (x R n).2) n) ^ 2 :=
      pow_le_pow_left₀ (by linarith) (by linarith [(abs_le.1 (h2 n)).2]) 2
    exact div_le_div_of_nonneg_left (sq_nonneg _) (pow_pos (by linarith) 2) h9
  have h9 : E / Fintype.card (N R) ≤ |V| := by
    rw [div_le_iff₀ hN]
    exact h4.trans (by gcongr; exact le_abs_self V)
  refine h8.trans_lt ((loo_lt (by positivity) hg0 hδ0 ?_ h6).trans_le ?_)
  · exact (mul_le_mul_of_nonneg_left (add_le_add_left h9 g) (by positivity)).trans_eq hδ1
  · gcongr
    rw [le_div_iff₀ hN, add_mul, div_mul_cancel₀ _ hN.ne']
    exact h7

include hl hlow hup hεL hs in
/-- **The part that the jackknife adds is small.** Let the rows satisfy `SettledRows`. Let `l > 0`
and `l |w|² ≤ quad M w ≤ L |w|²` for every `w`. From some `R` on, let `solve` compute least squares
through a pseudo-inverse with the relative cutoff `ε`, where `ε² L < l`. Without the training row
`n`, the coefficients of `z` change by minus the column `n` of the pseudo-inverse times the
leave-one-out residual. For a vector `S` take the product of `S` with these changes. For every
`δ > 0`, the sum of its square over the training rows is at most `δ |S|²` from some point on, for
all `S` at once. -/
theorem eventually_sum_sq_change_le [∀ R, DecidableEq (N R)] {δ : ℝ} (hδ : 0 < δ) :
    ∀ᶠ R in atTop, ∀ S : K → ℝ, ∑ n, ((∑ k, S k * solve R (fun n => (x R n).2) (Pi.single n 1)
      (some k)) * looResidual (solve R) (fun n => (x R n).2) (fun n => (x R n).1) n) ^ 2 ≤
        δ * ∑ k, S k ^ 2 := by
  obtain ⟨δ', hδ'⟩ : ∃ δ', δ' = δ * (l / 2) ^ 2 / (4 * (|V| + 1)) := ⟨_, rfl⟩
  have hδ0 : 0 < δ' := by rw [hδ']; positivity
  filter_upwards [h.eventually_normal hl hlow hup hεL hs, h.card_pos,
    h.eventually_leverage_le hl hlow hup hεL hs one_half_pos,
    h.eventually_residual_le hl hlow hup hεL hs, h.small δ' hδ0] with R hR hN h1 h2 h3 S
  obtain ⟨b, hb⟩ : ∃ b, b = solve R (fun n => (x R n).2) (fun n => (x R n).1) := ⟨_, rfl⟩
  obtain ⟨c, hc⟩ : ∃ c : ℝ, c = Fintype.card (N R) := ⟨_, rfl⟩
  have hS : 0 ≤ ∑ k, S k ^ 2 := sum_nonneg fun _ _ => sq_nonneg _
  rw [← hb] at h2
  rw [← hc] at h2 h3 hN
  have h4 : ∀ n, ((∑ k, S k * solve R (fun n => (x R n).2) (Pi.single n 1) (some k)) *
      looResidual (solve R) (fun n => (x R n).2) (fun n => (x R n).1) n) ^ 2 ≤
        (∑ k, S k ^ 2) * (δ' * c / (l / 2 * c) ^ 2) *
          (4 * ((x R n).1 - rowDot (x R n).2 b) ^ 2) := by
    intro n
    rw [mul_pow]
    refine mul_le_mul ?_ ?_ (sq_nonneg _) (by positivity)
    · refine (sum_mul_sq_le_sq_mul_sq _ _ _).trans (mul_le_mul_of_nonneg_left ?_ hS)
      have h5 := (sq_norm_column_le (z := fun n => (x R n).2) (by rw [← hc]; positivity)
        hR.1 hR.2 n).trans (h3 n)
      rw [Fintype.sum_option, ← hc] at h5
      rw [le_div_iff₀ (by positivity)]
      nlinarith [mul_nonneg (sq_nonneg (l / 2 * c))
        (sq_nonneg (solve R (fun n => (x R n).2) (Pi.single n 1) none))]
    · rw [looResidual, div_pow, ← hb, div_le_iff₀ (pow_pos (by linarith [(abs_le.1 (h1 n)).2]) 2)]
      have h5 : 1 / 4 ≤ (1 - leverage (solve R) (fun n => (x R n).2) n) ^ 2 := by
        nlinarith [(abs_le.1 (h1 n)).2]
      have h6 := mul_le_mul_of_nonneg_left h5 (sq_nonneg ((x R n).1 - rowDot (x R n).2 b))
      change ((x R n).1 - rowDot (x R n).2 b) ^ 2 ≤ _
      linarith
  refine (sum_le_sum fun n _ => h4 n).trans ?_
  rw [← mul_sum, ← mul_sum]
  calc _ ≤ (∑ k, S k ^ 2) * (δ' * c / (l / 2 * c) ^ 2) * (4 * ((|V| + 1) * c)) := by
        gcongr
        refine h2.trans (mul_le_mul_of_nonneg_right ?_ hN.le)
        linarith [le_abs_self V]
    _ = δ * ∑ k, S k ^ 2 := by
        rw [hδ']
        field_simp

end SettledRows

end Telescopic
