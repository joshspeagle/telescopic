import Telescopic.Control.Rule

/-!
# Small examples of choices and weights

Replicates whose rows are coin flips show which choices between the plain and the adjusted estimate
are harmless. A design with two rows shows the least-squares weights, and one with four rows shows
that the rule of the code gives weights that are not 0.
-/

namespace Telescopic.Example

open MeasureTheory ProbabilityTheory Set
open scoped ENNReal RealInnerProductSpace

/-- The law of a fair coin. -/
noncomputable def flipLaw : Measure Bool := (2⁻¹ : ℝ≥0∞) • Measure.count

instance : IsProbabilityMeasure flipLaw := ⟨by
  rw [flipLaw, smul_apply, Measure.count_univ]
  simpa using ENNReal.inv_mul_cancel two_ne_zero ENNReal.ofNat_ne_top⟩

/-- The row of the replicate `r` for two flips `ω`: the value `a_r = 0`, and the Stein term `z_r`
equal to 1 on heads and `-1` on tails. -/
def flipRow (r : Fin 2) (ω : Fin 2 → Bool) : ℝ × (Unit → ℝ) := (0, fun _ => if ω r then 1 else -1)

theorem iIndepFun_flipRow : iIndepFun flipRow (Measure.pi fun _ : Fin 2 => flipLaw) :=
  iIndepFun_pi (X := fun _ (x : Bool) => ((0 : ℝ), fun _ : Unit => if x then (1 : ℝ) else -1))
    fun _ => Measurable.of_discrete.aemeasurable

theorem integral_two_flips (T : (Fin 2 → Bool) → ℝ) :
    ∫ ω, T ω ∂(Measure.pi fun _ : Fin 2 => flipLaw) =
      (T ![true, true] + T ![true, false] + T ![false, true] + T ![false, false]) / 4 := by
  have h1 : ∀ ω, (Measure.pi fun _ : Fin 2 => flipLaw).real {ω} = 1 / 4 := fun ω => by
    have h : ∀ x, flipLaw {x} = 2⁻¹ := fun x => by simp [flipLaw]
    rw [measureReal_def, Measure.pi_singleton]
    simp only [h]
    norm_num
  have h2 := Fintype.sum_equiv (finTwoArrowEquiv Bool) T
    (fun p => T ![p.1, p.2]) fun ω => by congr 1; ext i; fin_cases i <;> rfl
  rw [integral_fintype .of_finite]
  simp only [h1, smul_eq_mul, ← Finset.mul_sum, h2, Fintype.sum_prod_type, Fintype.sum_bool]
  ring

theorem integral_flipRow (r : Fin 2) :
    ∫ ω, (flipRow r ω).2 ∂(Measure.pi fun _ : Fin 2 => flipLaw) = 0 := by
  ext k
  rw [eval_integral fun _ => .of_finite, integral_two_flips]
  fin_cases r <;> simp [flipRow]

/-- **A choice that reads the replicates it adjusts can bias the estimate.** Two independent
replicates have the rows `flipRow`, each is a fold of its own, and the weight is 1. The means of
`z_r`, of the plain estimate and of the adjusted estimate are 0. The estimate that is the adjusted
one if both flips are heads and the plain one otherwise has the mean `-1/4`. A program makes a
choice of this kind when it falls back to the plain estimate after an event anywhere in the run. -/
theorem integral_own_decision :
    let b : (c : Fin 2) → ({s // id s ≠ c} → ℝ × (Unit → ℝ)) → Unit → ℝ := fun _ _ _ => 1
    let μ := Measure.pi fun _ : Fin 2 => flipLaw
    iIndepFun flipRow μ ∧ (∀ r, ∫ ω, (flipRow r ω).2 ∂μ = 0) ∧
      ∫ ω, plainEstimate (fun r => flipRow r ω) ∂μ = 0 ∧
      ∫ ω, crossFitEstimate id b (fun r => flipRow r ω) ∂μ = 0 ∧
      ∫ ω, (if ∀ r, ω r = true then crossFitEstimate id b fun r => flipRow r ω
        else plainEstimate fun r => flipRow r ω) ∂μ = -(1 / 4) := by
  intro b μ
  have hX : iIndepFun flipRow μ := iIndepFun_flipRow
  have hz : ∀ r, ∫ ω, (flipRow r ω).2 ∂μ = 0 := integral_flipRow
  refine ⟨hX, hz, by simp [plainEstimate, flipRow], ?_, ?_⟩
  · exact (integral_crossFitEstimate hX (fun _ => .of_finite) (fun _ => measurable_const)
      (fun _ => integrable_const _) (α := 0) (fun r => by simp [flipRow]) hz).2
  · rw [integral_two_flips]
    simp [Fin.forall_fin_two, crossFitEstimate, adjusted, plainEstimate, flipRow, b]
    norm_num

/-- A choice made with a third flip `p.1`, which is independent of the two replicates, keeps the
mean at 0, as `integral_ite_crossFitEstimate` says. -/
theorem integral_independent_decision :
    let b : (c : Fin 2) → ({s // id s ≠ c} → ℝ × (Unit → ℝ)) → Unit → ℝ := fun _ _ _ => 1
    ∫ p : Bool × (Fin 2 → Bool), (if p.1 ∈ ({true} : Set Bool)
        then crossFitEstimate id b fun r => flipRow r p.2
        else plainEstimate fun r => flipRow r p.2)
          ∂flipLaw.prod (Measure.pi fun _ => flipLaw) = 0 := by
  intro b
  have hs := measurePreserving_snd (μ := flipLaw) (ν := Measure.pi fun _ : Fin 2 => flipLaw)
  have hf : ∀ r, Measurable (flipRow r) := fun _ => .of_discrete
  have hf' : Measurable fun ω r => flipRow r ω := .of_discrete
  have hX : iIndepFun (fun r (p : Bool × (Fin 2 → Bool)) => flipRow r p.2)
      (flipLaw.prod (Measure.pi fun _ => flipLaw)) := by
    have h := (iIndepFun_iff_map_fun_eq_pi_map
      fun r => (hf r).aemeasurable).1 iIndepFun_flipRow
    refine (iIndepFun_iff_map_fun_eq_pi_map fun r => ((hf r).comp measurable_snd).aemeasurable).2 ?_
    rw [← hs.map_eq] at h
    simp only [Measure.map_map (hf _) measurable_snd, Measure.map_map hf' measurable_snd] at h
    exact h
  have hz : ∀ r, ∫ p, (flipRow r p.2).2 ∂flipLaw.prod (Measure.pi fun _ : Fin 2 => flipLaw) = 0 :=
    fun r => (integral_fun_snd fun ω => (flipRow r ω).2).trans (by simp [integral_flipRow])
  exact integral_ite_crossFitEstimate hX (fun _ => .of_finite) (fun _ => measurable_const)
    (fun _ => integrable_const _) (fun r => by simp [flipRow]) hz measurable_fst
    (indepFun_prod (X := fun x => x) measurable_id hf') (measurableSet_singleton true)

/-- An example for `integral_of_pilot`. The pilot is one flip. After heads the run uses the
adjusted estimate, and after tails the plain one. The mean over pilot and run is 0. -/
theorem integral_pilot_decision :
    let b : (c : Fin 2) → ({s // id s ≠ c} → ℝ × (Unit → ℝ)) → Unit → ℝ := fun _ _ _ => 1
    ∫ p : Bool × (Fin 2 → Bool), (if p.1 then crossFitEstimate id b fun r => flipRow r p.2
      else plainEstimate fun r => flipRow r p.2)
        ∂flipLaw ⊗ₘ Kernel.const Bool (Measure.pi fun _ => flipLaw) = 0 := by
  intro b
  refine integral_of_pilot (T := fun (d : Bool) ω =>
    if d then crossFitEstimate id b fun r => flipRow r ω
    else plainEstimate fun r => flipRow r ω) .of_finite (ae_of_all _ fun d => ?_)
  obtain ⟨-, -, h1, h2, -⟩ := integral_own_decision
  cases d
  · simpa using h1
  · simpa [b] using h2

/-- An example for `abs_flooredSolve_le`. Two replicates have `z = 1` and `z = -1`. The design has
a singular value decomposition with both singular values equal to `√2`, and for every share `ε`
between 0 and 1 the coefficient of `z` is the slope `(y 0 - y 1) / 2` of the line through the two
points. -/
theorem exists_flooredSolve : ∃ (u : Option Unit → EuclideanSpace ℝ (Fin 2))
    (v : Option Unit → EuclideanSpace ℝ (Option Unit)) (s : Option Unit → ℝ),
    Orthonormal ℝ u ∧ Orthonormal ℝ v ∧ (∀ i, |s i| ≤ √2) ∧
      (∀ n j, (j.elim 1 fun _ => ![1, -1] n : ℝ) = ∑ i, s i * u i n * v i j) ∧
      ∀ ε : ℝ, 0 < ε → ε < 1 → ∀ y : EuclideanSpace ℝ (Fin 2),
        flooredSolve u s v (ε * √2) y (some ()) = (y 0 - y 1) / 2 := by
  have h2 : √2 * √2 = (2 : ℝ) := Real.mul_self_sqrt (by norm_num)
  have h0 : √2 ≠ (0 : ℝ) := by positivity
  refine ⟨fun i => WithLp.toLp 2 fun n => (√2)⁻¹ * i.elim 1 fun _ => ![1, -1] n,
    fun i => EuclideanSpace.single i 1, fun _ => √2, ?_, EuclideanSpace.orthonormal_single,
    fun _ => (abs_of_nonneg (Real.sqrt_nonneg 2)).le, fun n j => ?_, fun ε hε hε' y => ?_⟩
  · rw [orthonormal_iff_ite]
    intro i j
    rw [PiLp.inner_apply, Fin.sum_univ_two]
    rcases i with _ | _ <;> rcases j with _ | _ <;> simp [← mul_inv, h2] <;> norm_num
  · rcases j with _ | _ <;> simp [h0]
  · have hc : ε * √2 < √2 := mul_lt_of_lt_one_left (by positivity) hε'
    simp [flooredSolve, hc, PiLp.inner_apply, Fin.sum_univ_two]
    field_simp
    rw [Real.sq_sqrt (by norm_num)]
    ring

/-- **The rule of the code does not always give 0.** Four training replicates have
`z = 1, 1, -1, -1` and `a = z`. Let `solve` compute least squares through a pseudo-inverse with a
relative cutoff `0 < ε < 1`. For every `t ≥ 0`, every `ρ` and every `η ≤ 1 / 2` the training rows
pass the four tests, and the weight is the slope 1. -/
theorem codeWeights_eq_one {ε : ℝ} (hε : 0 < ε) (hε' : ε < 1)
    {solve : (Fin 4 → Unit → ℝ) → (Fin 4 → ℝ) → Option Unit → ℝ} (hs : IsCutoffSolve ε solve)
    {t : ℝ} (ht : 0 ≤ t) (ρ : ℝ) {η : ℝ} (hη : η ≤ 1 / 2) (k : Unit) :
    codeWeights solve t ρ η (fun n => (![1, 1, -1, -1] n, fun _ => ![1, 1, -1, -1] n)) k = 1 := by
  set z : Fin 4 → Unit → ℝ := fun n _ => ![1, 1, -1, -1] n
  have hsvd : IsSvd (K := Option Unit) z
      (fun i => WithLp.toLp 2 fun n => 2⁻¹ * i.elim 1 (z n)) (fun _ => 2)
      (fun i => EuclideanSpace.single i 1) 2 := by
    refine ⟨?_, EuclideanSpace.orthonormal_single, fun _ => by norm_num, fun _ => le_rfl,
      ⟨none, rfl⟩, fun n j => ?_⟩
    · rw [orthonormal_iff_ite]
      intro i j
      rw [PiLp.inner_apply, Fin.sum_univ_four]
      rcases i with _ | _ <;> rcases j with _ | _ <;> simp [z] <;> norm_num
    · rcases j with _ | _ <;> simp
  -- the coefficients for all values, whatever decomposition `solve` uses
  have hsolve : ∀ y, solve z y none = (y 0 + y 1 + y 2 + y 3) / 4 ∧
      solve z y (some ()) = (y 0 + y 1 - y 2 - y 3) / 4 := fun y => by
    obtain ⟨_, _, u, s, v, m, h, hsol⟩ := hs z
    have hc : ε * 2 < 2 := by linarith
    simp only [hsol, h.flooredSolve_eq hsvd hε]
    constructor <;> simp [flooredSolve, hc, PiLp.inner_apply, Fin.sum_univ_four, z] <;> ring
  have hmean : mean (fun n => ![(1 : ℝ), 1, -1, -1] n) = 0 := by
    simp [mean, Fin.sum_univ_four]
  have hspread : spread (fun n => ![(1 : ℝ), 1, -1, -1] n) = 4 := by
    rw [spread, hmean]
    simp [Fin.sum_univ_four]
    norm_num
  have hlev : ∀ n, leverage solve z n = 1 / 2 := fun n => by
    rw [leverage, Fintype.sum_option, Fintype.sum_unique, (hsolve _).1, (hsolve _).2]
    fin_cases n <;> simp [z] <;> norm_num
  have hres : ∀ n, looResidual solve z (fun n => ![1, 1, -1, -1] n) n = 0 := fun n => by
    rw [looResidual, Fintype.sum_option, Fintype.sum_unique, (hsolve _).1, (hsolve _).2]
    fin_cases n <;> simp [z] <;> norm_num
  unfold codeWeights
  rw [ite_eq_right]
  · rw [(hsolve _).2]
    simp
    norm_num
  · simp only [not_or, not_exists, not_lt, not_le]
    refine ⟨fun j => ?_, fun j h => ?_, fun n => ?_, ?_⟩
    · simp only [FarFromZero, hmean, abs_zero, not_lt]
      positivity
    · obtain ⟨-, n, hn⟩ := h
      simp only [hmean, hspread] at hn
      fin_cases n <;> norm_num at hn
    · rw [hlev]
      linarith
    · have h0 : mean (fun n => looResidual solve z (fun n => ![1, 1, -1, -1] n) n ^ 2) = 0 := by
        simp [mean, hres]
      refine h0.trans_lt ?_
      rw [hspread]
      norm_num

end Telescopic.Example
