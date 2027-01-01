import Telescopic.Control.Example
import Telescopic.Control.Rule
import Telescopic.Convergence.Example
import Telescopic.Convergence.Moments

/-!
# A run for the adjusted estimate

The target is the density `laplace` of `Example.lean`. The kernel proposes from the same density at
twice the scale and accepts by the ratio of the weights, which are bounded and not constant. So a
pair can take any number of steps to meet. The chains start from the proposal law, which is wider
than the target. The weights of the control variates come from the rule of the code.
-/

namespace Telescopic.Example

open MeasureTheory ProbabilityTheory Set
open scoped ENNReal NNReal

variable {ι : Type*} [Fintype ι]

/-- The product over the coordinates `j` of `exp(-|u_j| / 2) / 4`. It is the density of `2 u` when
`u` has the density `laplace`. -/
noncomputable def wideLaplace (u : EuclideanSpace ℝ ι) : ℝ := ∏ j, Real.exp (-(1 / 2) * |u j|) / 4

/-- The ratio of `laplace` to `wideLaplace`, the product over `j` of `2 exp(-|u_j| / 2)`. -/
noncomputable def laplaceWeight (u : EuclideanSpace ℝ ι) : ℝ≥0∞ :=
  ENNReal.ofReal (∏ j, 2 * Real.exp (-(1 / 2) * |u j|))

@[fun_prop]
theorem measurable_laplaceWeight : Measurable (laplaceWeight : EuclideanSpace ℝ ι → ℝ≥0∞) := by
  unfold laplaceWeight; fun_prop

theorem wideLaplace_pos (u : EuclideanSpace ℝ ι) : 0 < wideLaplace u :=
  Finset.prod_pos fun _ _ => by positivity

theorem laplaceWeight_ne_zero (u : EuclideanSpace ℝ ι) : laplaceWeight u ≠ 0 :=
  (ENNReal.ofReal_pos.2 (Finset.prod_pos fun _ _ => by positivity)).ne'

theorem integrable_wideLaplace : Integrable (wideLaplace : EuclideanSpace ℝ ι → ℝ) :=
  integrable_prod_eval (g := fun x => Real.exp (-(1 / 2) * |x|) / 4)
    ((integrable_exp_neg_mul_abs one_half_pos).div_const 4)

theorem integral_wideLaplace : ∫ u : EuclideanSpace ℝ ι, wideLaplace u = 1 := by
  have h1 : ∫ x : ℝ, Real.exp (-(1 / 2) * |x|) / 4 = 1 := by
    rw [integral_div, integral_comp_abs (f := fun x => Real.exp (-(1 / 2) * x)),
      integral_exp_mul_Ioi (by norm_num)]
    norm_num
  have h := (PiLp.volume_preserving_ofLp ι).integral_comp
    (MeasurableEquiv.toLp 2 (ι → ℝ)).symm.measurableEmbedding
    fun x => ∏ j, Real.exp (-(1 / 2) * |x j|) / 4
  refine h.trans ?_
  rw [integral_fintype_prod_volume_eq_prod (fun _ x => Real.exp (-(1 / 2) * |x|) / 4)]
  simp only [h1, Finset.prod_const_one]

instance : IsProbabilityMeasure (realDensity (wideLaplace : EuclideanSpace ℝ ι → ℝ)) := ⟨by
  rw [realDensity, withDensity_apply _ .univ, setLIntegral_univ,
    ← ofReal_integral_eq_lintegral_ofReal integrable_wideLaplace
      (ae_of_all _ fun u => (wideLaplace_pos u).le), integral_wideLaplace, ENNReal.ofReal_one]⟩

theorem laplaceWeight_le (u : EuclideanSpace ℝ ι) : laplaceWeight u ≤ 2 ^ Fintype.card ι := by
  have h : ∏ j, 2 * Real.exp (-(1 / 2) * |u j|) ≤ ∏ _j : ι, (2 : ℝ) := by
    refine Finset.prod_le_prod₀ (fun j _ => by positivity) fun j _ => ?_
    have := Real.exp_le_one_iff.2 (by linarith [abs_nonneg (u j)] : -(1 / 2) * |u j| ≤ 0)
    linarith
  refine (ENNReal.ofReal_le_ofReal h).trans_eq ?_
  rw [Finset.prod_const, Finset.card_univ, ENNReal.ofReal_pow (by norm_num), ENNReal.ofReal_ofNat]

theorem withDensity_laplaceWeight :
    (realDensity (wideLaplace : EuclideanSpace ℝ ι → ℝ)).withDensity laplaceWeight =
      realDensity laplace := by
  have hm : Measurable fun u : EuclideanSpace ℝ ι => ENNReal.ofReal (wideLaplace u) := by
    unfold wideLaplace; fun_prop
  rw [realDensity, realDensity, ← withDensity_mul _ hm measurable_laplaceWeight]
  congr 1
  ext u
  rw [Pi.mul_apply, laplaceWeight, ← ENNReal.ofReal_mul (wideLaplace_pos u).le, wideLaplace,
    ← Finset.prod_mul_distrib, laplace]
  congr 1
  refine Finset.prod_congr rfl fun j _ => ?_
  rw [show -|u j| = -(1 / 2) * |u j| + -(1 / 2) * |u j| by ring, Real.exp_add]
  ring

theorem lintegral_laplaceWeight :
    ∫⁻ u, laplaceWeight u ∂realDensity (wideLaplace : EuclideanSpace ℝ ι → ℝ) = 1 := by
  rw [← setLIntegral_univ, ← withDensity_apply _ .univ, withDensity_laplaceWeight, measure_univ]

theorem withDensity_inv_laplaceWeight :
    (realDensity (laplace : EuclideanSpace ℝ ι → ℝ)).withDensity (fun u => (laplaceWeight u)⁻¹) =
      realDensity wideLaplace := by
  rw [← withDensity_laplaceWeight]
  exact withDensity_inv_same measurable_laplaceWeight (ae_of_all _ laplaceWeight_ne_zero)
    (ae_of_all _ fun _ => ENNReal.ofReal_ne_top)

theorem lintegral_inv_laplaceWeight_rpow :
    ∫⁻ u, (laplaceWeight u)⁻¹ ^ (3 / 2 : ℝ) ∂realDensity (laplace : EuclideanSpace ℝ ι → ℝ) ≠
      ∞ := by
  have hint : Integrable fun u : EuclideanSpace ℝ ι => ∏ j, Real.exp (-(1 / 4) * |u j|) :=
    integrable_prod_eval (g := fun x => Real.exp (-(1 / 4) * |x|))
      (integrable_exp_neg_mul_abs (by norm_num))
  have hm : Measurable fun u : EuclideanSpace ℝ ι => ENNReal.ofReal (laplace u) := by
    unfold laplace; fun_prop
  have hm' : Measurable fun u : EuclideanSpace ℝ ι => (laplaceWeight u)⁻¹ ^ (3 / 2 : ℝ) := by
    fun_prop
  rw [realDensity, lintegral_withDensity_eq_lintegral_mul _ hm hm']
  refine ne_top_of_le_ne_top (b := ∫⁻ u : EuclideanSpace ℝ ι,
    ENNReal.ofReal (∏ j, Real.exp (-(1 / 4) * |u j|))) hint.lintegral_lt_top.ne
      (lintegral_mono fun u => ?_)
  have hpos : 0 < ∏ j, 2 * Real.exp (-(1 / 2) * |u j|) := Finset.prod_pos fun _ _ => by positivity
  rw [Pi.mul_apply, laplaceWeight, ← ENNReal.ofReal_inv_of_pos hpos,
    ENNReal.ofReal_rpow_of_nonneg (by positivity) (by norm_num),
    ← ENNReal.ofReal_mul (laplace_pos u).le]
  refine ENNReal.ofReal_le_ofReal ?_
  rw [← Finset.prod_inv_distrib, ← Real.finsetProd_rpow _ _ fun _ _ => by positivity, laplace,
    ← Finset.prod_mul_distrib]
  refine Finset.prod_le_prod₀ (fun _ _ => by positivity) fun j _ => ?_
  rw [mul_inv, ← Real.exp_neg, Real.mul_rpow (by norm_num) (Real.exp_pos _).le, ← Real.exp_mul]
  have h1 : (2 : ℝ)⁻¹ ^ (3 / 2 : ℝ) ≤ 1 :=
    Real.rpow_le_one (by norm_num) (by norm_num) (by norm_num)
  calc Real.exp (-|u j|) / 2 * ((2 : ℝ)⁻¹ ^ (3 / 2 : ℝ) * Real.exp (-(-(1 / 2) * |u j|) * (3 / 2)))
      ≤ Real.exp (-|u j|) * (1 * Real.exp (-(-(1 / 2) * |u j|) * (3 / 2))) := by
        gcongr
        exact half_le_self (Real.exp_pos _).le
    _ = Real.exp (-(1 / 4) * |u j|) := by
        rw [one_mul, ← Real.exp_add]
        ring_nf

theorem exists_lt_inv_laplaceWeight [Nonempty ι] (B : ℝ≥0) :
    ∃ u : EuclideanSpace ℝ ι, (B : ℝ≥0∞) < (laplaceWeight u)⁻¹ := by
  classical
  obtain ⟨i⟩ := ‹Nonempty ι›
  set c : ℝ := 2 ^ Fintype.card ι * (B + 1)
  have hc : 0 < c := by positivity
  refine ⟨EuclideanSpace.single i (2 * c), ?_⟩
  have hsum : ∑ j, -(1 / 2) * |(EuclideanSpace.single i (2 * c)) j| = -c := by
    rw [Finset.sum_eq_single i (fun j _ hj => by simp [hj]) (by simp)]
    simp [abs_of_pos hc]
  rw [laplaceWeight, Finset.prod_mul_distrib, ← Real.exp_sum, hsum, Finset.prod_const,
    Finset.card_univ, ← ENNReal.ofReal_inv_of_pos (by positivity), ← ENNReal.ofReal_coe_nnreal]
  refine (ENNReal.ofReal_lt_ofReal_iff (by positivity)).2 ?_
  rw [mul_inv, ← Real.exp_neg, neg_neg, inv_mul_eq_div, lt_div_iff₀ (by positivity)]
  calc (B : ℝ) * 2 ^ Fintype.card ι ≤ c := by
        rw [mul_comm]; exact mul_le_mul_of_nonneg_left (by linarith) (by positivity)
    _ < Real.exp c := (lt_add_one c).trans_le (Real.add_one_le_exp c)

theorem measure_ne_zero_of_isOpen {s : Set (EuclideanSpace ℝ ι)} (hs : IsOpen s)
    (h : s.Nonempty) : realDensity (laplace : EuclideanSpace ℝ ι → ℝ) s ≠ 0 := fun h0 => by
  have hm : Measurable fun u : EuclideanSpace ℝ ι => ENNReal.ofReal (laplace u) := by
    unfold laplace; fun_prop
  exact (hs.measure_pos volume h).ne' (withDensity_absolutelyContinuous' hm.aemeasurable
    (ae_of_all _ fun u => (ENNReal.ofReal_pos.2 (laplace_pos u)).ne') h0)

theorem continuous_laplaceWeight : Continuous (laplaceWeight : EuclideanSpace ℝ ι → ℝ≥0∞) :=
  ENNReal.continuous_ofReal.comp (by fun_prop)

/-- **A start wider than the target.** The law of density `wideLaplace` satisfies the bound of
Hölder's inequality with respect to the law of density `laplace`, with the exponent `s = 3` and a
finite constant. When there is at least one coordinate, no finite multiple of the target bounds
it. -/
theorem wideLaplace_start :
    (∃ B : ℝ≥0∞, B ≠ ∞ ∧ HolderBound 3 B (realDensity (wideLaplace : EuclideanSpace ℝ ι → ℝ))
      (realDensity laplace)) ∧
    (Nonempty ι → ∀ B : ℝ≥0∞, B ≠ ∞ →
      ¬ realDensity (wideLaplace : EuclideanSpace ℝ ι → ℝ) ≤ B • realDensity laplace) := by
  rw [← withDensity_inv_laplaceWeight]
  refine ⟨⟨_, ENNReal.rpow_ne_top_of_nonneg (by norm_num) lintegral_inv_laplaceWeight_rpow,
    holderBound_withDensity (r := 3 / 2) ⟨by norm_num, by norm_num, by norm_num⟩ (by fun_prop)⟩,
    fun _ B hB => ?_⟩
  lift B to ℝ≥0 using hB
  exact not_withDensity_le (by fun_prop) ENNReal.coe_ne_top (measure_ne_zero_of_isOpen
    (isOpen_lt continuous_const continuous_laplaceWeight.inv) (exists_lt_inv_laplaceWeight B))

-- With bounded weights and a start in the proposal law, some pairs have not met after any number of
-- steps, unless the weights are at most their mean.
theorem independence_tail_pos {X Ω : Type*} [MeasurableSpace X] [MeasurableEq X]
    [MeasurableSpace Ω] {ν : Measure X} [IsProbabilityMeasure ν] [NullSingletonClass ν]
    {w : X → ℝ≥0∞} (hw : Measurable w) {M : ℝ≥0} (hM : ∀ x, w x ≤ M)
    (h : ν.withDensity w {x | ∫⁻ v, w v ∂ν < w x} ≠ 0) {L : ℕ} {μ : Measure Ω}
    {W : ℕ → Ω → X × X} (hW : IsReplicate (independence ν fun e => w e.2 / w e.1)
      (sharedIndependence ν fun e => w e.2 / w e.1) ν L μ W)
    (hind : μ.map (W 0) = ν.prod ν) (n : ℕ) :
    0 < μ {ω | ((n + L : ℕ) : ℕ∞) < meetingTime L W ω} := by
  have hr : Measurable fun e : X × X => w e.2 / w e.1 := by fun_prop
  have := isMarkovKernel_independence (ν := ν) hr
  have := isMarkovKernel_sharedIndependence (ν := ν) hr
  have hfin : ∫⁻ v, w v ∂ν ≠ ∞ :=
    ne_top_of_le_ne_top (b := (M : ℝ≥0∞)) ENNReal.coe_ne_top
      ((lintegral_mono hM).trans_eq (by simp))
  have hle : ν.withDensity w ≤
      (M : ℝ≥0∞) • chainLaw ν (independence ν fun e => w e.2 / w e.1) L := by
    generalize L = s
    induction s with
    | zero =>
      rw [chainLaw, ← withDensity_const]
      exact withDensity_mono (ae_of_all _ hM)
    | succ s ih =>
      have h1 := comp_le_smul ih (independence ν fun e => w e.2 / w e.1)
      rwa [(invariant_independence hw hfin).def] at h1
  refine lt_of_lt_of_le (pos_iff_ne_zero.2 fun h0 => h ?_)
    (independence_tail_ge hw (couples_independence hr).isCoupling hW hind n)
  have h1 : ∀ᵐ x ∂ν.withDensity w, (1 - (∫⁻ v, w v ∂ν) / w x) ^ n = 0 :=
    (Measure.absolutelyContinuous_of_le_smul hle).ae_le
      ((lintegral_eq_zero_iff (by fun_prop)).1 h0)
  refine measure_eq_zero_iff_ae_notMem.2 (h1.mono fun x hx hlt => ?_)
  exact absurd (eq_zero_of_pow_eq_zero hx) (tsub_pos_of_lt (ENNReal.div_lt_of_lt_mul
    (by simpa using hlt))).ne'

/-- The independence kernel that proposes from `wideLaplace` and has the target `laplace`. -/
noncomputable def laplaceStep : Kernel (EuclideanSpace ℝ ι) (EuclideanSpace ℝ ι) :=
  independence (realDensity wideLaplace) fun e => laplaceWeight e.2 / laplaceWeight e.1

/-- The coupled step of `laplaceStep`, with a shared proposal and a shared uniform. -/
noncomputable def laplacePair : Kernel (EuclideanSpace ℝ ι × EuclideanSpace ℝ ι)
    (EuclideanSpace ℝ ι × EuclideanSpace ℝ ι) :=
  sharedIndependence (realDensity wideLaplace) fun e => laplaceWeight e.2 / laplaceWeight e.1

theorem couples_laplace : Couples (laplaceStep (ι := ι)) laplacePair :=
  couples_independence (by fun_prop)

instance : IsMarkovKernel (laplaceStep (ι := ι)) := isMarkovKernel_independence (by fun_prop)

instance : IsMarkovKernel (laplacePair (ι := ι)) := isMarkovKernel_sharedIndependence (by fun_prop)

theorem invariant_laplace : (laplaceStep (ι := ι)).Invariant (realDensity laplace) := by
  rw [← withDensity_laplaceWeight]
  exact invariant_independence measurable_laplaceWeight (by simp [lintegral_laplaceWeight])

-- Independent copies of one replicate.
theorem exists_independent_replicates {X : Type*} [MeasurableSpace X] [MeasurableEq X]
    (I : Type*) [Fintype I] (P : Kernel X X) [IsMarkovKernel P] (Q : Kernel (X × X) (X × X))
    [IsMarkovKernel Q] (π₀ : Measure X) [IsProbabilityMeasure π₀] (L : ℕ) :
    ∃ μ : Measure (ℕ → X × X), IsProbabilityMeasure μ ∧
      IsReplicate P Q π₀ L μ (fun t ω => ω t) ∧ μ.map (fun ω => ω 0) = π₀.prod π₀ ∧
      (∀ r : I, IsReplicate P Q π₀ L (Measure.pi fun _ : I => μ) fun t ω => ω r t) ∧
      ∀ r : I, (Measure.pi fun _ : I => μ).map (fun ω => ω r 0) = π₀.prod π₀ := by
  obtain ⟨μ, hW, hind, -⟩ := exists_isReplicate P Q π₀ L
  have := hW.isProbabilityMeasure
  have hpre := fun r : I => measurePreserving_eval (fun _ : I => μ) r
  refine ⟨μ, inferInstance, hW, hind, fun r => hW.comp_measurePreserving (hpre r), fun r => ?_⟩
  have h := Measure.map_map (μ := Measure.pi fun _ : I => μ) (g := fun ω : ℕ → X × X => ω 0)
    (f := fun ω : I → ℕ → X × X => ω r) (by fun_prop) (by fun_prop)
  rw [(hpre r).map_eq, hind] at h
  exact h.symm

omit [Fintype ι] in
theorem iIndepFun_rows {I : Type*} [Fintype I]
    {μ : Measure (ℕ → EuclideanSpace ℝ ι × EuclideanSpace ℝ ι)} [IsProbabilityMeasure μ]
    {S : Finset ℕ} {L : ℕ} {h : EuclideanSpace ℝ ι → ℝ}
    {G : EuclideanSpace ℝ ι → EuclideanSpace ℝ ι}
    (hrow : AEMeasurable (replicateRow S L (fun t ω => ω t) h G) μ) :
    iIndepFun (fun (r : I) => replicateRow S L (fun t ω => ω r t) h G)
      (Measure.pi fun _ : I => μ) := by
  have h1 := iIndepFun_pi (μ := fun _ : I => μ)
    (X := fun _ : I => replicateRow S L (fun t ω => ω t) h G) fun _ => hrow
  have h2 := fun r : I => replicateRow_comp S L
    (fun t (ω : ℕ → EuclideanSpace ℝ ι × EuclideanSpace ℝ ι) => ω t) h G
    fun ω : I → ℕ → EuclideanSpace ℝ ι × EuclideanSpace ℝ ι => ω r
  simp only [h2]
  exact h1

theorem laplace_tail_ne_top {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω}
    {W : ℕ → Ω → EuclideanSpace ℝ ι × EuclideanSpace ℝ ι} {π₀ : Measure (EuclideanSpace ℝ ι)}
    [IsProbabilityMeasure π₀] {L : ℕ} (hW : IsReplicate laplaceStep laplacePair π₀ L μ W) {c : ℝ}
    (hc : 0 < c) : ∑' t : ℕ, μ {ω | (t : ℕ∞) < meetingTime L W ω} ^ c ≠ ∞ := by
  have := hW.isProbabilityMeasure
  refine tsum_rpow_ne_top_of_geometric (fun t => prob_le_one) ENNReal.one_ne_top
    (ρ := 1 - 1 / 2 ^ Fintype.card ι) (ENNReal.sub_lt_self (by simp) (by simp) (by simp)) hc
    (N := L) fun n => ?_
  have h := independence_tail_le measurable_laplaceWeight laplaceWeight_le hW n
  rw [lintegral_laplaceWeight] at h
  simpa using h

/-- **The conditions of `crossFitEstimate_unbiased_of_start` hold together, with the weights of the
code.** The target has the density `laplace` on `ℝ ^ ι`, with a kink wherever a coordinate is 0. The
kernel proposes from `wideLaplace`, which is twice as wide, and the chains start from it too. The
weights of the proposal are bounded. Take any finite number of replicates, any folds, any `h` with a
finite sixth moment, any lag `L ≥ 1` and any nonempty set `S` of averaged times. For every fold let
`solve` compute least squares through a pseudo-inverse with a relative cutoff `ε`, and let the
weights be those of the code, for all values of its constants. Such functions exist when every fold
has a training row (`exists_isCutoffSolve`). Then replicates with independent rows exist, and the
mean of their adjusted estimate is the mean of `h` under the target. When there is at least one
coordinate, each pair is still apart any number `n` of steps after the lag with positive
probability. By `wideLaplace_start`, no finite multiple of the target then bounds the start. -/
theorem exists_crossFitEstimate_laplace {I J : Type*} [Fintype I] [Nonempty I] [DecidableEq I]
    [DecidableEq J] {h : EuclideanSpace ℝ ι → ℝ} (hh : MemLp h 6 (realDensity laplace)) {L : ℕ}
    (hL : 1 ≤ L) {S : Finset ℕ} (hS : S.Nonempty) {fold : I → J} {ε : ℝ} (hε : 0 < ε)
    {solve : (c : J) → ({s // fold s ≠ c} → ι ⊕ ι → ℝ) → ({s // fold s ≠ c} → ℝ) →
      Option (ι ⊕ ι) → ℝ} (hsolve : ∀ c, IsCutoffSolve ε (solve c)) (t : J → ℝ)
    (ρ η : ℝ) :
    ∃ μ : Measure (I → ℕ → EuclideanSpace ℝ ι × EuclideanSpace ℝ ι),
      (∀ r, IsReplicate laplaceStep laplacePair (realDensity wideLaplace) L μ fun t ω => ω r t) ∧
      iIndepFun (fun r => replicateRow S L (fun t ω => ω r t) h laplaceGrad) μ ∧
      ∫ ω, crossFitEstimate fold (fun c => codeWeights (solve c) (t c) ρ η)
        (fun r => replicateRow S L (fun t ω => ω r t) h laplaceGrad ω) ∂μ =
          ∫ u, h u ∂realDensity laplace ∧
      (Nonempty ι → ∀ r (n : ℕ),
        0 < μ {ω | ((n + L : ℕ) : ℕ∞) < meetingTime L (fun t ω => ω r t) ω}) := by
  classical
  obtain ⟨μ, _, hW, hind, hWr, hindr⟩ := exists_independent_replicates I (laplaceStep (ι := ι))
    laplacePair (realDensity wideLaplace) L
  obtain ⟨μ', hW', hind', -⟩ :=
    exists_isReplicate (laplaceStep (ι := ι)) laplacePair (realDensity laplace) 0
  obtain ⟨⟨B, hB, hstart⟩, -⟩ := wideLaplace_start (ι := ι)
  have h6 : (2 : ℝ≥0∞) * ENNReal.ofReal 3 = 6 := by
    rw [ENNReal.ofReal_ofNat]; norm_num
  have hz : MemLp (steinTerms laplaceGrad) 6 (realDensity (laplace : EuclideanSpace ℝ ι → ℝ)) := by
    exact_mod_cast memLp_steinTerms_laplace (ι := ι) (n := 6) (by norm_num)
  have hrow : AEMeasurable (replicateRow S L (fun t ω => ω t) h laplaceGrad) μ :=
    (integrable_and_integral_replicateRow_of_start invariant_laplace couples_laplace hW hind hW'
      hind' (s := 3) (by norm_num) hB hstart hL hS integrable_laplace
      (ae_of_all _ fun u => (laplace_pos u).le) isWeakDeriv_laplace ENNReal.one_lt_two
      (h6.symm ▸ hh) (h6.symm ▸ hz) (laplace_tail_ne_top hW' (by norm_num))).1.aemeasurable
  have hrows := iIndepFun_rows (I := I) hrow
  have hrule := fun c => measurable_and_abs_codeWeights_le (hsolve c) hε (t c) ρ η
  refine ⟨Measure.pi fun _ => μ, hWr, hrows, ?_, fun _ r n => ?_⟩
  swap
  · have : NullSingletonClass (realDensity (wideLaplace : EuclideanSpace ℝ ι → ℝ)) := by
      unfold realDensity; infer_instance
    refine independence_tail_pos measurable_laplaceWeight (M := 2 ^ Fintype.card ι)
      (by simpa using laplaceWeight_le) ?_ (hWr r) (hindr r) n
    rw [withDensity_laplaceWeight, lintegral_laplaceWeight]
    refine measure_ne_zero_of_isOpen (isOpen_lt continuous_const continuous_laplaceWeight) ⟨0, ?_⟩
    simp only [laplaceWeight, mem_ofPred_eq, ENNReal.one_lt_ofReal]
    simpa using one_lt_pow₀ (one_lt_two (α := ℝ)) Fintype.card_ne_zero
  exact (crossFitEstimate_unbiased_of_start (W := fun (r : I) t
      (ω : I → ℕ → EuclideanSpace ℝ ι × EuclideanSpace ℝ ι) => ω r t) (p := 2) (s := 3)
    invariant_laplace couples_laplace hWr hindr hW' hind' (by norm_num) hB hstart hL hS
    integrable_laplace (ae_of_all _ fun u => (laplace_pos u).le) isWeakDeriv_laplace
    ENNReal.one_lt_two (h6.symm ▸ hh) (h6.symm ▸ hz)
    (laplace_tail_ne_top hW' (by norm_num)) hrows (fold := fold) (fun c => (hrule c).1)
    fun c => (hrule c).2).2

/-- **The conditions of `crossFitEstimate_unbiased` hold together, from a point.** The target, the
kernel, the folds and the weights are those of `exists_crossFitEstimate_laplace`, and all chains
start at the same point `x₀`. Let `h` be measurable with a finite second moment under the proposal
law. Then replicates with independent rows exist, and the mean of their adjusted estimate is the
mean of `h` under the target. -/
theorem exists_crossFitEstimate_point {I J : Type*} [Fintype I] [Nonempty I] [DecidableEq I]
    [DecidableEq J] (x₀ : EuclideanSpace ℝ ι) {h : EuclideanSpace ℝ ι → ℝ} (hh : Measurable h)
    (hν : MemLp h 2 (realDensity wideLaplace)) {L : ℕ} (hL : 1 ≤ L) {S : Finset ℕ}
    (hS : S.Nonempty) {fold : I → J} {ε : ℝ} (hε : 0 < ε)
    {solve : (c : J) → ({s // fold s ≠ c} → ι ⊕ ι → ℝ) → ({s // fold s ≠ c} → ℝ) →
      Option (ι ⊕ ι) → ℝ} (hsolve : ∀ c, IsCutoffSolve ε (solve c)) (t : J → ℝ)
    (ρ η : ℝ) :
    ∃ μ : Measure (I → ℕ → EuclideanSpace ℝ ι × EuclideanSpace ℝ ι),
      (∀ r, IsReplicate laplaceStep laplacePair (Measure.dirac x₀) L μ fun t ω => ω r t) ∧
      iIndepFun (fun r => replicateRow S L (fun t ω => ω r t) h laplaceGrad) μ ∧
      ∫ ω, crossFitEstimate fold (fun c => codeWeights (solve c) (t c) ρ η)
        (fun r => replicateRow S L (fun t ω => ω r t) h laplaceGrad ω) ∂μ =
          ∫ u, h u ∂realDensity laplace := by
  classical
  obtain ⟨μ, _, hW, -, hWr, -⟩ := exists_independent_replicates I (laplaceStep (ι := ι))
    laplacePair (Measure.dirac x₀) L
  have hz : MemLp (steinTerms laplaceGrad) 2 (realDensity (laplace : EuclideanSpace ℝ ι → ℝ)) := by
    exact_mod_cast memLp_steinTerms_laplace (ι := ι) (n := 2) (by norm_num)
  have hz6 := memLp_steinTerms_laplace (ι := ι) (n := 6) (by norm_num)
  have hzm := (measurable_steinTerms_laplace (ι := ι)).stronglyMeasurable
  have hzν : MemLp (steinTerms laplaceGrad) 2
      (realDensity (wideLaplace : EuclideanSpace ℝ ι → ℝ)) := by
    obtain ⟨⟨B, hB, hstart⟩, -⟩ := wideLaplace_start (ι := ι)
    have h6 : (2 : ℝ≥0∞) * ENNReal.ofReal 3 = (6 : ℕ) := by
      rw [ENNReal.ofReal_ofNat]; norm_num
    refine (memLp_iff_eLpNorm_of_ne_zero two_ne_zero).2 ((hstart.eLpNorm_le (by norm_num)
      two_ne_zero hzm.aestronglyMeasurable).trans_lt (ENNReal.mul_lt_top
        (ENNReal.rpow_ne_top_of_nonneg (by positivity) hB).lt_top ?_))
    rw [h6]
    exact hz6.eLpNorm_lt_top
  have hle : realDensity (laplace : EuclideanSpace ℝ ι → ℝ) ≤
      (2 ^ Fintype.card ι : ℝ≥0∞) • realDensity wideLaplace := by
    rw [← withDensity_laplaceWeight, ← withDensity_const]
    exact withDensity_mono (ae_of_all _ laplaceWeight_le)
  have hM : (2 ^ Fintype.card ι : ℝ≥0∞) ≠ ∞ := by simp
  have hh' := hν.of_measure_le_smul hM hle
  have h0 : ∫⁻ u, laplaceWeight u ∂realDensity (wideLaplace : EuclideanSpace ℝ ι → ℝ) ≠ 0 := by
    simp [lintegral_laplaceWeight]
  obtain ⟨C₁, hC₁, hb₁⟩ := exists_eLpNorm_chainLaw_independence_le measurable_laplaceWeight
    laplaceWeight_le hM h0 hh.stronglyMeasurable two_ne_zero (by simp) hν
    (memLp_dirac (by simp))
  obtain ⟨C₂, hC₂, hb₂⟩ := exists_eLpNorm_chainLaw_independence_le measurable_laplaceWeight
    laplaceWeight_le hM h0 hzm two_ne_zero (by simp) hzν (memLp_dirac (by simp))
  have hlim := tendsto_variation_independence (π₀ := Measure.dirac x₀) measurable_laplaceWeight h0
    (by simp [lintegral_laplaceWeight]) (ae_of_all _ fun _ => ENNReal.ofReal_ne_top)
  rw [normalized_eq lintegral_laplaceWeight, withDensity_laplaceWeight] at hlim
  have hmax : max C₁ C₂ ≠ ∞ := (max_lt hC₁.lt_top hC₂.lt_top).ne
  have hc : (0 : ℝ) < 1 - 1 / (2 : ℝ≥0∞).toReal := by norm_num
  have hrow := (integrable_and_integral_replicateRow couples_laplace.isCoupling hW hlim hL hS
    integrable_laplace (ae_of_all _ fun u => (laplace_pos u).le) isWeakDeriv_laplace
    ENNReal.one_lt_two hh' hz hmax (fun t => (hb₁ t).trans (le_max_left _ _))
    (fun t => (hb₂ t).trans (le_max_right _ _)) (laplace_tail_ne_top hW hc)).1.aemeasurable
  have hrows := iIndepFun_rows (I := I) hrow
  have hrule := fun c => measurable_and_abs_codeWeights_le (hsolve c) hε (t c) ρ η
  refine ⟨Measure.pi fun _ => μ, hWr, hrows, ?_⟩
  exact (crossFitEstimate_unbiased (W := fun (r : I) t
      (ω : I → ℕ → EuclideanSpace ℝ ι × EuclideanSpace ℝ ι) => ω r t) couples_laplace.isCoupling
    hWr hlim hL hS integrable_laplace (ae_of_all _ fun u => (laplace_pos u).le) isWeakDeriv_laplace
    ENNReal.one_lt_two hh' hz hmax (fun t => (hb₁ t).trans (le_max_left _ _))
    (fun t => (hb₂ t).trans (le_max_right _ _)) (fun r => laplace_tail_ne_top (hWr r) hc) hrows
    (fold := fold) (fun c => (hrule c).1) fun c => (hrule c).2).2

end Telescopic.Example
