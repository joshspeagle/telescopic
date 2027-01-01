import Telescopic.Errors.Close
import Telescopic.Errors.Folds
import Telescopic.Errors.Jackknife

/-!
# The adjusted values are close to independent values

The adjusted values depend on each other through the weights. This file compares them with the
values `a_r - z_r · b` at the fixed best weights `b`, which are independent. Two facts make the
difference vanish. The weights of every fold converge to `b` (`Weights.lean`, `Folds.lean`), and
the sum of `z` over a fold is of the order `√R`, because `z` has mean 0 and a finite variance.

The comparison covers the decisions of the code to keep the weights of a fold or to set them to 0,
except the test for a mean of `z` far from 0. `Adjusted.lean` adds that test.

Code: `_cross_fit` and `_with_errors` in `src/telescopic/control_variates.py`.
-/

namespace Telescopic

open MeasureTheory ProbabilityTheory Filter Finset
open scoped Topology Function

variable {K Ω C : Type*} [Fintype K] [MeasurableSpace Ω] [DecidableEq C]
  {μ : Measure Ω} [IsProbabilityMeasure μ] {X : ℕ → Ω → ℝ × (K → ℝ)} {θ : ℝ} {b : K → ℝ}
  {σ l L : ℝ} {fold : ℕ → C}

/-- The rows of the first `R` replicates. -/
def firstRows (X : ℕ → Ω → ℝ × (K → ℝ)) (R : ℕ) (ω : Ω) (r : Fin R) : ℝ × (K → ℝ) := X r ω

/-- A solver for the training rows of every fold, for every number `R` of replicates. -/
abbrev FoldSolver (K : Type*) (fold : ℕ → C) : Type _ :=
  ∀ (R : ℕ) (c : C), ({s : Fin R // fold s ≠ c} → K → ℝ) → ({s : Fin R // fold s ≠ c} → ℝ) →
    Option K → ℝ

/-- The solver computes least squares through a pseudo-inverse with the relative cutoff `ε`, for
every fold that has at least one training row. -/
def SolvesFolds (ε : ℝ) (solve : FoldSolver K fold) : Prop :=
  ∀ R c, Nonempty {s : Fin R // fold s ≠ c} → IsCutoffSolve ε (solve R c)

/-- Such a solver exists. -/
theorem exists_solvesFolds (K : Type*) [Fintype K] (fold : ℕ → C) (ε : ℝ) :
    ∃ solve : FoldSolver K fold, SolvesFolds ε solve := by
  have h : ∀ R c, ∃ f : ({s : Fin R // fold s ≠ c} → K → ℝ) → ({s : Fin R // fold s ≠ c} → ℝ) →
      Option K → ℝ, Nonempty {s : Fin R // fold s ≠ c} → IsCutoffSolve ε f := by
    intro R c
    by_cases hN : Nonempty {s : Fin R // fold s ≠ c}
    · obtain ⟨f, hf⟩ := exists_isCutoffSolve (N := {s : Fin R // fold s ≠ c}) (K := K) ε
      exact ⟨f, fun _ => hf⟩
    · exact ⟨fun _ _ _ => 0, fun h => absurd h hN⟩
  choose solve hsolve using h
  exact ⟨solve, hsolve⟩

theorem SolvesFolds.eventually {ε : ℝ} {solve : FoldSolver K fold} (hs : SolvesFolds ε solve)
    {c : C} (hc : {r | fold r ≠ c}.Infinite) :
    ∀ᶠ R in atTop, IsCutoffSolve ε (solve R c) := by
  obtain ⟨r, hr⟩ := hc.nonempty
  filter_upwards [eventually_gt_atTop r] with R hR
  exact hs R c ⟨⟨⟨r, hR⟩, hr⟩⟩

/-- A rule for every fold and every number `R` of replicates that decides from the training rows
whether the weights are kept. -/
abbrev FoldRule (K : Type*) (fold : ℕ → C) : Type _ :=
  ∀ (R : ℕ) (c : C), ({s : Fin R // fold s ≠ c} → ℝ × (K → ℝ)) → Prop

/-- The adjusted estimate from the first `R` replicates, with the least-squares weights for the
folds whose training rows satisfy `keep` and the weights 0 for the others. -/
noncomputable def adjustedEstimate (solve : FoldSolver K fold) (keep : FoldRule K fold) (R : ℕ)
    (x : Fin R → ℝ × (K → ℝ)) : ℝ :=
  crossFitEstimate (fun s : Fin R => fold s) (fun c => keptWeights (solve R c) (keep R c)) x

/-- The jackknife standard error from the first `R` replicates: the standard error of the mean of
the pseudo-values. -/
noncomputable def adjustedError [Fintype C] (solve : FoldSolver K fold) (keep : FoldRule K fold)
    (R : ℕ) (x : Fin R → ℝ × (K → ℝ)) : ℝ :=
  standardError (pseudoValue (fun s : Fin R => fold s) (solve R) (keep R) x)

omit [DecidableEq C] in
theorem adjustedEstimate_congr {solve : FoldSolver K fold} {keep keep' : FoldRule K fold} {R : ℕ}
    {x : Fin R → ℝ × (K → ℝ)} (h : ∀ c, keep R c (fun s => x s) ↔ keep' R c fun s => x s) :
    adjustedEstimate solve keep R x = adjustedEstimate solve keep' R x := by
  classical
  exact congrArg (· / _) (sum_congr rfl fun r _ => congrArg _ (sum_congr rfl fun k _ =>
    congrArg _ (if_congr (h _) rfl rfl)))

/-! ### The sums over the folds -/

/-- One plus the squared lengths of the sums of `z` over the folds, divided by `R`. Its mean stays
bounded as `R` grows, and it bounds the errors that the weights cause. -/
noncomputable def foldSize [Fintype C] (fold : ℕ → C) (R : ℕ) (x : Fin R → ℝ × (K → ℝ)) : ℝ :=
  1 + (∑ c, ∑ k, foldSum (fun s : Fin R => fold s) x c k ^ 2) / R

theorem one_le_foldSize [Fintype C] (R : ℕ) (x : Fin R → ℝ × (K → ℝ)) : 1 ≤ foldSize fold R x :=
  le_add_of_nonneg_right (div_nonneg
    (sum_nonneg fun _ _ => sum_nonneg fun _ _ => sq_nonneg _) (Nat.cast_nonneg _))

theorem measurable_foldSize [Fintype C] (R : ℕ) :
    Measurable (foldSize fold R : (Fin R → ℝ × (K → ℝ)) → ℝ) := by
  have h : ∀ c k, Measurable fun x : Fin R → ℝ × (K → ℝ) =>
      foldSum (fun s : Fin R => fold s) x c k :=
    fun c k => Finset.measurable_sum _ fun _ _ => by fun_prop
  unfold foldSize
  fun_prop

namespace ControlRows

variable (h : ControlRows μ X θ b σ l L)

include h

theorem integrable_sq_foldSum (R : ℕ) (c : C) (k : K) :
    Integrable (fun ω => foldSum (fun s : Fin R => fold s) (firstRows X R ω) c k ^ 2) μ ∧
      ∫ ω, foldSum (fun s : Fin R => fold s) (firstRows X R ω) c k ^ 2 ∂μ ≤
        R * ∫ ω, (X 0 ω).2 k ^ 2 ∂μ := by
  have hk : Measurable fun x : ℝ × (K → ℝ) => x.2 k := by fun_prop
  have hid := fun r => (h.ident r).comp hk
  have hm0 : MemLp (fun ω => (X 0 ω).2 k) 2 μ := h.memLp.snd.eval k
  have hm : ∀ r, MemLp (fun ω => (X r ω).2 k) 2 μ := fun r => (hid r).memLp_iff.2 hm0
  have h0 : ∀ r, ∫ ω, (X r ω).2 k ∂μ = 0 := fun r => (hid r).integral_eq.trans (h.mean_snd k)
  have hsum : MemLp (fun ω => foldSum (fun s : Fin R => fold s) (firstRows X R ω) c k) 2 μ :=
    memLp_finsetSum _ fun s _ => hm s
  refine ⟨hsum.integrable_sq, ?_⟩
  have h1 : ∫ ω, foldSum (fun s : Fin R => fold s) (firstRows X R ω) c k ∂μ = 0 := by
    refine (integral_finsetSum _ fun (s : Fin R) _ => (hm s).integrable one_le_two).trans ?_
    simp [h0]
  have h2 := IndepFun.variance_sum (μ := μ) (X := fun (s : Fin R) ω => (X s ω).2 k)
    (s := univ.filter fun s : Fin R => fold s = c) (fun s _ => hm s) fun i _ j _ hij =>
      (h.indep.indepFun (Fin.val_injective.ne hij)).comp hk hk
  have h3 : ∀ r, Var[fun ω => (X r ω).2 k; μ] = ∫ ω, (X 0 ω).2 k ^ 2 ∂μ := fun r => by
    rw [← variance_of_integral_eq_zero hm0.aestronglyMeasurable.aemeasurable (h0 0)]
    exact (hid r).variance_eq
  rw [← variance_of_integral_eq_zero hsum.aestronglyMeasurable.aemeasurable h1]
  have h4 : (fun ω => foldSum (fun s : Fin R => fold s) (firstRows X R ω) c k) =
      ∑ s ∈ univ.filter fun s : Fin R => fold s = c, fun ω => (X s ω).2 k := by
    ext ω
    simp only [foldSum, firstRows, Finset.sum_apply]
  rw [h4, h2]
  simp only [h3, sum_const, nsmul_eq_mul]
  refine mul_le_mul_of_nonneg_right ?_ (integral_nonneg fun _ => sq_nonneg _)
  exact_mod_cast (card_filter_le _ _).trans_eq (by simp)

theorem integrable_foldSize [Fintype C] (R : ℕ) :
    Integrable (fun ω => foldSize fold R (firstRows X R ω)) μ ∧
    ∫ ω, foldSize fold R (firstRows X R ω) ∂μ ≤
      1 + Fintype.card C * ∑ k, ∫ ω, (X 0 ω).2 k ^ 2 ∂μ := by
  have h1 := h.integrable_sq_foldSum (fold := fold) R
  have h2 := integrable_finsetSum univ fun c _ => integrable_finsetSum univ fun k _ => (h1 c k).1
  refine ⟨(integrable_const _).add (h2.div_const _), ?_⟩
  simp only [foldSize]
  rw [integral_add (integrable_const _) (h2.div_const _), integral_div,
    integral_finsetSum _ fun c _ => integrable_finsetSum univ fun k _ => (h1 c k).1]
  simp only [integral_const, probReal_univ, one_smul, add_le_add_iff_left]
  have h3 : 0 ≤ ∑ k, ∫ ω, (X 0 ω).2 k ^ 2 ∂μ :=
    sum_nonneg fun _ _ => integral_nonneg fun _ => sq_nonneg _
  refine div_le_of_le_mul₀ (Nat.cast_nonneg _) (by positivity) ?_
  rw [mul_assoc, ← nsmul_eq_mul, ← card_univ, ← sum_const]
  refine sum_le_sum fun c _ => ?_
  rw [integral_finsetSum _ fun k _ => (h1 c k).1, sum_mul]
  exact sum_le_sum fun k _ => (h1 c k).2.trans_eq (mul_comm _ _)

/-! ### The two conditions on the estimate -/

omit h [IsProbabilityMeasure μ] [MeasurableSpace Ω] in
theorem sqrt_mul_abs_sub_le [Fintype C] {R : ℕ} (hR : 0 < R) {x : Fin R → ℝ × (K → ℝ)}
    (w : (c : C) → ({s : Fin R // fold s ≠ c} → ℝ × (K → ℝ)) → K → ℝ) {δ : ℝ}
    (hδ : 0 ≤ δ) (hw : ∀ c k, |w c (fun s => x s) k - b k| ≤ δ) :
    |√R * (crossFitEstimate (fun s : Fin R => fold s) w x -
      mean fun r => fixedValue b (x r))| ≤
        δ * (Fintype.card C * Fintype.card K + 1) * foldSize fold R x := by
  have hR0 : (0 : ℝ) < R := Nat.cast_pos.2 hR
  obtain ⟨S, hS⟩ : ∃ S : C → K → ℝ, S = foldSum (fun s : Fin R => fold s) x := ⟨_, rfl⟩
  have h1 : √R * (crossFitEstimate (fun s : Fin R => fold s) w x -
      mean fun r => fixedValue b (x r)) =
        -∑ c, ∑ k, √R * S c k / R * (w c (fun s => x s) k - b k) := by
    rw [crossFitEstimate, mean, ← sub_div, sum_adjusted_sub, Fintype.card_fin, ← hS,
      neg_div, mul_neg, sum_div, mul_sum]
    refine congrArg _ (sum_congr rfl fun c _ => ?_)
    rw [sum_div, mul_sum]
    exact sum_congr rfl fun k _ => by ring
  have h2 : ∀ c k, |√R * S c k / R * (w c (fun s => x s) k - b k)| ≤
      (1 + S c k ^ 2 / R) * δ := by
    intro c k
    rw [abs_mul]
    refine mul_le_mul ?_ (hw c k) (abs_nonneg _) (by positivity)
    rw [abs_div, abs_mul, abs_of_pos hR0, abs_of_nonneg (Real.sqrt_nonneg _), div_le_iff₀ hR0,
      add_mul, div_mul_cancel₀ _ hR0.ne', one_mul]
    nlinarith [sq_nonneg (√R - |S c k|), Real.sq_sqrt hR0.le, sq_abs (S c k), sq_nonneg (S c k)]
  have h3 : ∑ c, ∑ k, (1 + S c k ^ 2 / R) * δ =
      δ * (Fintype.card C * Fintype.card K + (∑ c, ∑ k, S c k ^ 2) / R) := by
    simp only [← sum_mul, sum_add_distrib, sum_const, card_univ, nsmul_eq_mul, mul_one, sum_div]
    ring
  rw [h1, abs_neg]
  refine (abs_sum_le_sum_abs _ _).trans ((sum_le_sum fun c _ =>
    (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun k _ => h2 c k)).trans (h3.trans_le ?_))
  rw [foldSize, mul_assoc, ← hS]
  refine mul_le_mul_of_nonneg_left ?_ hδ
  have h4 : 0 ≤ (∑ c, ∑ k, S c k ^ 2) / R :=
    div_nonneg (sum_nonneg fun _ _ => sum_nonneg fun _ _ => sq_nonneg _) hR0.le
  nlinarith [mul_nonneg (mul_nonneg (Nat.cast_nonneg (α := ℝ) (Fintype.card C))
    (Nat.cast_nonneg (α := ℝ) (Fintype.card K))) h4]

theorem quad_bounds : (∀ w, l * ∑ j, w j ^ 2 ≤
      quad (fun j k => ∫ ω, (j.elim 1 (X 0 ω).2 : ℝ) * k.elim 1 (X 0 ω).2 ∂μ) w) ∧
    ∀ w, quad (fun j k => ∫ ω, (j.elim 1 (X 0 ω).2 : ℝ) * k.elim 1 (X 0 ω).2 ∂μ) w ≤
      L * ∑ j, w j ^ 2 :=
  ⟨fun w => (h.low w).trans_eq (quad_eq_integral h.memLp w).symm,
    fun w => (quad_eq_integral h.memLp w).trans_le (h.up w)⟩

/-- **The estimate and the pseudo-values are close to independent values.** Let the rows satisfy
`ControlRows`, and let infinitely many replicates lie outside each fold. Let `solve` compute least
squares through a pseudo-inverse with a relative cutoff `ε` such that `ε² L < l`, and let `η < 1`.
Keep the weights of a fold unless a training row makes a column of `z` heavy-tailed, a leverage
exceeds `1 - η`, or the leave-one-out error of the fit is not below that of the mean alone. With
probability 1, for every `δ > 0` and from some `R` on, two quantities are at most `δ` times
`foldSize`. The first is `√R` times the distance between the adjusted estimate and the mean of
`a_r - z_r · b`. The second is the average squared distance between the pseudo-values and the values
`a_r - z_r · b`. -/
theorem ae_eventually_close [Fintype C] (hfold : ∀ c, {r | fold r ≠ c}.Infinite) {ε : ℝ}
    (hεL : ε ^ 2 * L < l) {solve : FoldSolver K fold} (hs : SolvesFolds ε solve)
    (ρ : ℝ) {η : ℝ} (hη : η < 1) {keep : FoldRule K fold}
    (hkeep : ∀ R c, keep R c = fun x => ¬ Drops (solve R c) ρ η x) :
    ∀ᵐ ω ∂μ, ∀ δ > 0, ∀ᶠ R : ℕ in atTop,
      |√R * (adjustedEstimate solve keep R (firstRows X R ω) -
        mean fun r => fixedValue b (firstRows X R ω r))| ≤
          δ * foldSize fold R (firstRows X R ω) ∧
      (∑ r, (pseudoValue (fun s : Fin R => fold s) (solve R) (keep R) (firstRows X R ω) r -
        fixedValue b (firstRows X R ω r)) ^ 2) / R ≤ δ * foldSize fold R (firstRows X R ω) := by
  have hg : Measurable fun x : ℝ × (K → ℝ) => ∑ k, x.2 k ^ 2 := by fun_prop
  have hi : Integrable (fun ω => ∑ k, (X 0 ω).2 k ^ 2) μ :=
    integrable_finsetSum _ fun k _ => (h.memLp.snd.eval k).integrable_sq
  have hlln := ae_tendsto_average (fun _ _ hij => h.indep.indepFun hij) h.ident hg hi
  filter_upwards [h.ae_settledRows hfold, hlln] with ω hset hlln δ hδ
  obtain ⟨G, hG⟩ : ∃ G, G = ∫ ω, ∑ k, (X 0 ω).2 k ^ 2 ∂μ + 1 := ⟨_, rfl⟩
  have hG0 : 0 < G := by
    have : 0 ≤ ∫ ω, ∑ k, (X 0 ω).2 k ^ 2 ∂μ :=
      integral_nonneg fun _ => sum_nonneg fun _ _ => sq_nonneg _
    linarith
  obtain ⟨hlow, hup⟩ := h.quad_bounds
  have hw : ∀ c k, Tendsto (fun R => keptWeights (solve R c) (keep R c) (fun s => X s ω) k) atTop
      (𝓝 (b k)) := fun c k => by
    simp only [hkeep]
    exact (hset c).tendsto_keptWeights h.low_pos hlow hup hεL (hs.eventually (hfold c)) ρ hη k
  have hδ1 : 0 < δ / (Fintype.card C * Fintype.card K + 1) := by positivity
  have h1 : ∀ᶠ R in atTop, ∀ c k, |keptWeights (solve R c) (keep R c) (fun s => X s ω) k - b k| ≤
      δ / (Fintype.card C * Fintype.card K + 1) := by
    refine eventually_all.2 fun c => eventually_all.2 fun k => ?_
    filter_upwards [(hw c k).eventually (Metric.ball_mem_nhds _ hδ1)] with R hR
    exact (Real.dist_eq _ _ ▸ Metric.mem_ball.1 hR).le
  have h2 : ∀ᶠ R in atTop, ∀ c,
      ∑ k, (keptWeights (solve R c) (keep R c) (fun s => X s ω) k - b k) ^ 2 ≤ δ / (2 * G) := by
    refine eventually_all.2 fun c => ?_
    have h3 : Tendsto (fun R => ∑ k, (keptWeights (solve R c) (keep R c) (fun s => X s ω) k -
        b k) ^ 2) atTop (𝓝 0) := by
      simpa using tendsto_finsetSum univ fun k _ => ((hw c k).sub_const (b k)).pow 2
    exact (h3.eventually_lt_const (by positivity)).mono fun _ hR => hR.le
  have h3 := eventually_all.2 fun c => (hset c).eventually_sum_sq_change_le h.low_pos hlow hup hεL
    (hs.eventually (hfold c)) (by positivity : 0 < δ / (2 * (Fintype.card C + 1)))
  have h4 : ∀ᶠ R : ℕ in atTop, (∑ r ∈ range R, ∑ k, (X r ω).2 k ^ 2) / R < G :=
    hlln.eventually_lt_const (by rw [hG]; linarith)
  filter_upwards [h1, h2, h3, h4, eventually_gt_atTop 0] with R h1 h2 h3 h4 hR
  have hR0 : (0 : ℝ) < R := Nat.cast_pos.2 hR
  constructor
  · refine (sqrt_mul_abs_sub_le hR _ hδ1.le h1).trans_eq ?_
    rw [div_mul_cancel₀ _ (by positivity)]
  · have h5 := sum_sq_pseudoValue_sub_le (fold := fun s : Fin R => fold s) (solve := solve R)
      (keep := keep R) (x := firstRows X R ω) h2 fun c => h3 c _
    obtain ⟨A, hA⟩ : ∃ A, A = ∑ c, ∑ k,
      foldSum (fun s : Fin R => fold s) (firstRows X R ω) c k ^ 2 := ⟨_, rfl⟩
    have hA0 : 0 ≤ A := hA ▸ sum_nonneg fun _ _ => sum_nonneg fun _ _ => sq_nonneg _
    have h6 : ∑ r, ∑ k, (firstRows X R ω r).2 k ^ 2 ≤ G * R := by
      rw [div_lt_iff₀ hR0, ← Fin.sum_univ_eq_sum_range fun r => ∑ k, (X r ω).2 k ^ 2] at h4
      exact h4.le
    rw [← hA] at h5
    rw [foldSize, ← hA, div_le_iff₀ hR0]
    refine h5.trans ?_
    have h7 : 2 * (δ / (2 * G) * ∑ r, ∑ k, (firstRows X R ω r).2 k ^ 2) ≤ δ * R := by
      calc _ ≤ 2 * (δ / (2 * G) * (G * R)) := by gcongr
        _ = δ * R := by field_simp
    have h8 : 2 * (Fintype.card C * (δ / (2 * (Fintype.card C + 1)) * A)) ≤ δ * A := by
      have h9 : 2 * (Fintype.card C * (δ / (2 * (Fintype.card C + 1)) * A)) =
          Fintype.card C / (Fintype.card C + 1) * (δ * A) := by field_simp
      rw [h9]
      exact mul_le_of_le_one_left (by positivity) ((div_le_one (by positivity)).2 (by linarith))
    calc _ ≤ δ * R + δ * A := add_le_add h7 h8
      _ = _ := by field_simp

end ControlRows

end Telescopic
