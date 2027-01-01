import Telescopic.Errors.Weights
import Mathlib.Data.Nat.Nth

/-!
# The averages over the training rows of every fold converge

The replicates give independent rows `(a_r, z_r)` with the same law and finite second moments. The
training rows of a fold are the rows of the other folds. This file proves that, with probability 1,
the averages over the training rows of every fold converge to the means of one row, and that no
training row holds a share of the total that stays positive. These are the conditions that
`Weights.lean` asks for.

The folds can be any partition for which infinitely many rows lie outside each fold. The code takes
the position of a replicate modulo 4.

Code: `_cross_fit` in `src/telescopic/control_variates.py`.
-/

namespace Telescopic

open MeasureTheory ProbabilityTheory Filter Finset
open scoped Topology Function

variable {K Ω : Type*} [Fintype K] [MeasurableSpace Ω]

/-- **The conditions on the rows.** The rows `X r = (a_r, z_r)` of the replicates are independent
and have the same law, with finite second moments. `θ` is the mean of `a`, and `z` has mean 0. The
vector `b` is the best weight, for which the error `a - θ - z · b` is uncorrelated with every column
of `z`, and `σ² > 0` is its variance. The constants `l > 0` and `L` bound the mean of the square of
`w₀ + z · w` by `l |(w₀, w)|²` from below and by `L |(w₀, w)|²` from above. The lower bound says
that the covariance matrix of `z` is invertible. -/
structure ControlRows (μ : Measure Ω) (X : ℕ → Ω → ℝ × (K → ℝ)) (θ : ℝ) (b : K → ℝ)
    (σ l L : ℝ) : Prop where
  /-- Every row is a random variable. -/
  measurable : ∀ r, Measurable (X r)
  /-- The rows are independent. -/
  indep : iIndepFun X μ
  /-- The rows have the same law. -/
  ident : ∀ r, IdentDistrib (X r) (X 0) μ μ
  /-- The rows have finite second moments. -/
  memLp : MemLp (X 0) 2 μ
  /-- The mean of `a`. -/
  mean_fst : ∫ ω, (X 0 ω).1 ∂μ = θ
  /-- The mean of `z` is 0. -/
  mean_snd : ∀ k, ∫ ω, (X 0 ω).2 k ∂μ = 0
  /-- The error at the best weight is uncorrelated with `z`. -/
  normal : ∀ k, ∫ ω, (X 0 ω).2 k * ((X 0 ω).1 - θ - ∑ i, (X 0 ω).2 i * b i) ∂μ = 0
  /-- The error at the best weight has the variance `σ²`. -/
  resid : ∫ ω, ((X 0 ω).1 - θ - ∑ i, (X 0 ω).2 i * b i) ^ 2 ∂μ = σ ^ 2
  /-- The error at the best weight is not 0. -/
  pos : 0 < σ
  /-- The lower bound is positive. -/
  low_pos : 0 < l
  /-- The lower bound on the second moments of `(1, z)`. -/
  low : ∀ w, l * ∑ j, w j ^ 2 ≤ ∫ ω, rowDot (X 0 ω).2 w ^ 2 ∂μ
  /-- The upper bound on the second moments of `(1, z)`. -/
  up : ∀ w, ∫ ω, rowDot (X 0 ω).2 w ^ 2 ∂μ ≤ L * ∑ j, w j ^ 2

/-- The coefficients of `(1, z)` with the intercept `θ` and the weights `b`. -/
def withIntercept (θ : ℝ) (b : K → ℝ) (j : Option K) : ℝ := j.elim θ b

theorem rowDot_withIntercept (z : K → ℝ) (θ : ℝ) (b : K → ℝ) :
    rowDot z (withIntercept θ b) = θ + ∑ k, z k * b k := by
  simp [rowDot_eq, withIntercept]

/-! ### The second moments of one row -/

section Moments

variable {μ : Measure Ω} {Y : Ω → ℝ × (K → ℝ)} (hY : MemLp Y 2 μ)

include hY

theorem memLp_entry (j : Option K) [IsFiniteMeasure μ] :
    MemLp (fun ω => (j.elim 1 (Y ω).2 : ℝ)) 2 μ := by
  rcases j with _ | k
  · exact memLp_const 1
  · exact hY.snd.eval k

theorem memLp_rowDot [IsFiniteMeasure μ] (w : Option K → ℝ) :
    MemLp (fun ω => rowDot (Y ω).2 w) 2 μ :=
  memLp_finsetSum _ fun j _ => (memLp_entry hY j).mul_const (w j)

theorem quad_eq_integral [IsProbabilityMeasure μ] (w : Option K → ℝ) :
    quad (fun j k => ∫ ω, (j.elim 1 (Y ω).2 : ℝ) * k.elim 1 (Y ω).2 ∂μ) w =
      ∫ ω, rowDot (Y ω).2 w ^ 2 ∂μ := by
  have h1 : ∀ j k : Option K, Integrable
      (fun ω => (j.elim 1 (Y ω).2 : ℝ) * k.elim 1 (Y ω).2 * (w j * w k)) μ := fun j k =>
    ((memLp_entry hY j).integrable_mul (memLp_entry hY k)).mul_const _
  have h2 : ∀ ω, rowDot (Y ω).2 w ^ 2 = ∑ j : Option K, ∑ k : Option K,
      (j.elim 1 (Y ω).2 : ℝ) * k.elim 1 (Y ω).2 * (w j * w k) := fun ω => by
    simpa using sum_sq_rowDot (N := Unit) (fun _ => (Y ω).2) w
  simp only [h2, quad]
  rw [integral_finsetSum _ fun j _ => integrable_finsetSum _ fun k _ => h1 j k]
  refine sum_congr rfl fun j _ => ?_
  rw [integral_finsetSum _ fun k _ => h1 j k]
  exact sum_congr rfl fun k _ => (integral_mul_const _ _).symm

end Moments

/-! ### Sums over the rows outside a fold -/

section Count

variable (p : ℕ → Prop) [DecidablePred p]

theorem sum_range_filter_eq_nth (f : ℕ → ℝ) (R : ℕ) :
    ∑ r ∈ range R with p r, f r = ∑ k ∈ range (Nat.count p R), f (Nat.nth p k) := by
  induction R with
  | zero => simp
  | succ R ih =>
    rw [range_add_one, filter_insert, Nat.count_succ]
    split_ifs with h
    · rw [sum_insert (by simp), sum_range_succ, ih, Nat.nth_count h, add_comm]
    · rw [ih, add_zero]

theorem tendsto_count (hp : {r | p r}.Infinite) : Tendsto (Nat.count p) atTop atTop :=
  tendsto_atTop_atTop_of_monotone (Nat.count_monotone p) fun n =>
    ⟨Nat.nth p n, (Nat.count_nth_of_infinite hp n).ge⟩

end Count

/-- The fold of the replicate `r` in the code: its position modulo the number `J` of folds. -/
def positionFold (J : ℕ) [NeZero J] (r : ℕ) : Fin J := Fin.ofNat J r

/-- With at least two folds by position, infinitely many replicates lie outside each fold. -/
theorem infinite_positionFold_ne {J : ℕ} [NeZero J] (hJ : 1 < J) (c : Fin J) :
    {r | positionFold J r ≠ c}.Infinite := by
  refine Set.infinite_of_injective_forall_mem (f := fun n => J * n + ((c : ℕ) + 1))
    (fun m n h => ?_) fun n hn => ?_
  · simpa [NeZero.ne J] using h
  · have h1 := congrArg Fin.val hn
    simp only [positionFold, Fin.ofNat, Nat.mul_add_mod] at h1
    have h2 := c.isLt
    rcases (show (c : ℕ) + 1 = J ∨ (c : ℕ) + 1 < J by omega) with h3 | h3
    · rw [h3, Nat.mod_self] at h1
      omega
    · rw [Nat.mod_eq_of_lt h3] at h1
      omega

section Training

variable {C : Type*} [DecidableEq C] {fold : ℕ → C}

theorem sum_training (c : C) (R : ℕ) (f : ℕ → ℝ) :
    ∑ s : {s : Fin R // fold s ≠ c}, f s =
      ∑ k ∈ range (Nat.count (fun r => fold r ≠ c) R), f (Nat.nth (fun r => fold r ≠ c) k) := by
  rw [← sum_subtype (univ.filter fun s : Fin R => fold s ≠ c) (by simp) fun s => f s,
    ← sum_range_filter_eq_nth, sum_filter, sum_filter,
    Fin.sum_univ_eq_sum_range fun r => if fold r ≠ c then f r else 0]

theorem card_training (c : C) (R : ℕ) :
    Fintype.card {s : Fin R // fold s ≠ c} = Nat.count (fun r => fold r ≠ c) R := by
  have h := sum_training (fold := fold) c R fun _ => 1
  simp only [sum_const, card_univ, card_range, nsmul_eq_mul, mul_one] at h
  exact_mod_cast h

theorem mean_training (c : C) (R : ℕ) (f : ℕ → ℝ) :
    mean (fun s : {s : Fin R // fold s ≠ c} => f s) =
      (∑ k ∈ range (Nat.count (fun r => fold r ≠ c) R), f (Nat.nth (fun r => fold r ≠ c) k)) /
        Nat.count (fun r => fold r ≠ c) R := by
  rw [mean, sum_training, card_training]

variable {μ : Measure Ω} {E : Type*} [MeasurableSpace E] {X : ℕ → Ω → E}
  (hind : iIndepFun X μ) (hid : ∀ r, IdentDistrib (X r) (X 0) μ μ)
  {c : C} (hc : {r | fold r ≠ c}.Infinite)

include hind hid hc

omit [DecidableEq C] in
theorem enumerated_training {g : E → ℝ} (hg : Measurable g) :
    iIndepFun (fun k ω => g (X (Nat.nth (fun r => fold r ≠ c) k) ω)) μ ∧
      ∀ k, IdentDistrib (fun ω => g (X (Nat.nth (fun r => fold r ≠ c) k) ω))
        (fun ω => g (X 0 ω)) μ μ :=
  ⟨(hind.precomp (Nat.nth_injective hc)).comp (fun _ => g) fun _ => hg,
    fun _ => (hid _).comp hg⟩

/-- **The averages over the training rows converge.** Let the rows be independent with the same law,
and let infinitely many of them lie outside the fold `c`. For every measurable function `g` of a row
with a finite mean, its average over the rows outside `c` among the first `R` converges to this mean
with probability 1. -/
theorem ae_tendsto_mean_training {g : E → ℝ} (hg : Measurable g)
    (hint : Integrable (fun ω => g (X 0 ω)) μ) :
    ∀ᵐ ω ∂μ, Tendsto (fun R : ℕ => mean fun s : {s : Fin R // fold s ≠ c} => g (X s ω)) atTop
      (𝓝 (∫ ω, g (X 0 ω) ∂μ)) := by
  obtain ⟨hind', hlaw⟩ := enumerated_training hind hid hc hg
  have h := ae_tendsto_sampleMean ((hlaw 0).integrable_iff.2 hint)
    (fun _ _ hij => hind'.indepFun hij) fun k => (hlaw k).trans (hlaw 0).symm
  filter_upwards [h] with ω hω
  rw [(hlaw 0).integral_eq] at hω
  refine (hω.comp (tendsto_count _ hc)).congr fun R => ?_
  rw [Function.comp_apply, mean_firstReplicates, mean_training c R fun r => g (X r ω)]

theorem ae_eventually_training_le {V : E → ℝ} (hV : Measurable V)
    (hint : Integrable (fun ω => V (X 0 ω)) μ) :
    ∀ᵐ ω ∂μ, ∀ δ > 0, ∀ᶠ R : ℕ in atTop, ∀ s : {s : Fin R // fold s ≠ c},
      V (X s ω) ≤ δ * Fintype.card {s : Fin R // fold s ≠ c} := by
  obtain ⟨hind', hlaw⟩ := enumerated_training hind hid hc hV
  have h := ae_eventually_forall_le ((hlaw 0).integrable_iff.2 hint)
    (fun _ _ hij => hind'.indepFun hij) fun k => (hlaw k).trans (hlaw 0).symm
  filter_upwards [h] with ω hω δ hδ
  filter_upwards [(tendsto_count _ hc).eventually (hω δ hδ)] with R hR s
  have h1 := hR _ (Nat.count_strict_mono (p := fun r => fold r ≠ c) s.property s.val.isLt)
  rwa [Nat.nth_count (p := fun r => fold r ≠ c) s.property, ← card_training] at h1

end Training

namespace ControlRows

variable {μ : Measure Ω} {X : ℕ → Ω → ℝ × (K → ℝ)} {θ : ℝ} {b : K → ℝ} {σ l L : ℝ}
  (h : ControlRows μ X θ b σ l L)

include h

theorem memLp_error [IsFiniteMeasure μ] :
    MemLp (fun ω => (X 0 ω).1 - rowDot (X 0 ω).2 (withIntercept θ b)) 2 μ :=
  h.memLp.fst.sub (memLp_rowDot h.memLp _)

theorem integral_error [IsProbabilityMeasure μ] :
    ∫ ω, ((X 0 ω).1 - rowDot (X 0 ω).2 (withIntercept θ b)) ∂μ = 0 := by
  have h1 : ∀ k, Integrable (fun ω => (X 0 ω).2 k * b k) μ := fun k =>
    ((h.memLp.snd.eval k).integrable one_le_two).mul_const _
  have h2 := integrable_finsetSum univ fun k _ => h1 k
  have h3 : Integrable (fun ω => (X 0 ω).1 - θ) μ :=
    (h.memLp.fst.integrable one_le_two).sub (integrable_const θ)
  simp only [rowDot_withIntercept, ← sub_sub]
  rw [integral_sub h3 h2, integral_sub (h.memLp.fst.integrable one_le_two) (integrable_const _),
    integral_finsetSum _ fun k _ => h1 k]
  simp [integral_mul_const, h.mean_snd, h.mean_fst]

/-- **The averages over the training rows of every fold converge.** Under the conditions on the
rows, and when infinitely many rows lie outside each fold, the training rows of every fold satisfy
`SettledRows` with probability 1. The limits of the coefficients are `θ` and `b`. -/
theorem ae_settledRows [IsProbabilityMeasure μ] {C : Type*} [Finite C] [DecidableEq C]
    {fold : ℕ → C} (hfold : ∀ c, {r | fold r ≠ c}.Infinite) :
    ∀ᵐ ω ∂μ, ∀ c, SettledRows (N := fun R => {s : Fin R // fold s ≠ c}) (fun _ s => X s ω)
      (fun j k => ∫ ω, (j.elim 1 (X 0 ω).2 : ℝ) * k.elim 1 (X 0 ω).2 ∂μ) (withIntercept θ b)
      (σ ^ 2 + 1) := by
  rw [ae_all_iff]
  intro c
  have hm : ∀ j : Option K, Measurable fun x : ℝ × (K → ℝ) => (j.elim 1 x.2 : ℝ) := fun j =>
    (measurable_entry j).comp measurable_snd
  have herr : Measurable fun x : ℝ × (K → ℝ) => x.1 - rowDot x.2 (withIntercept θ b) :=
    measurable_fst.sub (measurable_rowDot measurable_snd measurable_const)
  have h1 := fun j k => ae_tendsto_mean_training h.indep h.ident (hfold c) ((hm j).mul (hm k))
    ((memLp_entry h.memLp j).integrable_mul (memLp_entry h.memLp k))
  have h2 := fun j => ae_tendsto_mean_training h.indep h.ident (hfold c) ((hm j).mul herr)
    ((memLp_entry h.memLp j).integrable_mul h.memLp_error)
  have h3 := ae_tendsto_mean_training h.indep h.ident (hfold c) (herr.pow_const 2)
    h.memLp_error.integrable_sq
  have h4 := ae_eventually_training_le h.indep h.ident (hfold c)
    (V := fun x : ℝ × (K → ℝ) => rowSq x.2) (Finset.measurable_sum _ fun j _ => (hm j).pow_const 2)
    (integrable_finsetSum _ fun j _ => (memLp_entry h.memLp j).integrable_sq)
  have h5 : ∀ j : Option K, ∫ ω, (j.elim 1 (X 0 ω).2 : ℝ) *
      ((X 0 ω).1 - rowDot (X 0 ω).2 (withIntercept θ b)) ∂μ = 0 := by
    rintro (_ | k)
    · simpa using h.integral_error
    · simpa [rowDot_withIntercept, sub_sub] using h.normal k
  have h6 : ∫ ω, ((X 0 ω).1 - rowDot (X 0 ω).2 (withIntercept θ b)) ^ 2 ∂μ = σ ^ 2 := by
    simpa [rowDot_withIntercept, sub_sub] using h.resid
  filter_upwards [ae_all_iff.2 fun j => ae_all_iff.2 (h1 j), ae_all_iff.2 h2, h3, h4]
    with ω g1 g2 g3 g4
  refine ⟨?_, g1, fun j => h5 j ▸ g2 j, ?_, g4⟩
  · simp only [card_training]
    exact tendsto_natCast_atTop_atTop.comp (tendsto_count _ (hfold c))
  · exact (g3.eventually_lt_const (by rw [h6]; linarith)).mono fun _ hR => hR.le

end ControlRows

end Telescopic
