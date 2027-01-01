import Telescopic.Errors.Mean
import Telescopic.Kernels.Shared

/-!
# The effective share of importance weights

The detector of warps draws from a fitted proposal `ν` and computes the weights `w` of the target at
the draws. It reads the effective share of the draws, the square of the mean weight over the mean
square of the weights. This file relates the share to the independence kernel with this proposal.

The share `s` lies in `(0, 1]` and `1 / s - 1` is the chi-square distance of the target from the
proposal. A chain at stationarity accepts a proposal with probability at least `s / 2`, and at
least `1 - √((1 / s - 1) / 2)`, which is close to 1 when `s` is. The code also reports the mean
acceptance from one draw of the proposal to the next, which is at least the one at stationarity.

The results are about the whole law of the weights. The share from draws tends to `s` when their
number grows and the weights have a finite second moment. The file says nothing about the error for
the 256 or 1,024 draws that the code takes. A region where the target has mass and the draws do not
land is not seen there.

Code: `_weigh` in `src/telescopic/warps/_laplace_marginal.py`, `_laplace_detect.py`, and the limits
`GOOD_FIT` and `POOR_FIT` in `src/telescopic/_strategies.py`.
-/

namespace Telescopic

open MeasureTheory ProbabilityTheory Set Filter
open scoped ENNReal NNReal Topology

variable {X : Type*} [MeasurableSpace X] {ν : Measure X} {w : X → ℝ≥0}

/-- The effective share of the weights `w` under the proposal `ν`: `(E w)² / E w²`. The weights need
not be normalized. -/
noncomputable def effectiveShare (ν : Measure X) (w : X → ℝ≥0) : ℝ :=
  (∫ x, (w x : ℝ) ∂ν) ^ 2 / ∫ x, (w x : ℝ) ^ 2 ∂ν

/-- The probability that the independence kernel with the proposal `ν` and the weights `w` accepts a
proposal, for a state `x` drawn from its target. The target has the density `w / E w` with respect
to `ν`, and the step accepts `y` with probability `min 1 (w y / w x)`. -/
noncomputable def stationaryAcceptance (ν : Measure X) (w : X → ℝ≥0) : ℝ≥0∞ :=
  (∫⁻ x, ∫⁻ y, min 1 ((w y : ℝ≥0∞) / w x) ∂ν ∂(ν.withDensity fun x => w x)) / ∫⁻ x, w x ∂ν

/-- The same probability for a state `x` drawn from the proposal. The code averages it over pairs of
consecutive draws. -/
noncomputable def pairAcceptance (ν : Measure X) (w : X → ℝ≥0) : ℝ≥0∞ :=
  ∫⁻ x, ∫⁻ y, min 1 ((w y : ℝ≥0∞) / w x) ∂ν ∂ν

variable [IsProbabilityMeasure ν]

theorem sq_integral_le {Y : Type*} [MeasurableSpace Y] {ρ : Measure Y} [IsProbabilityMeasure ρ]
    {f : Y → ℝ} (h2 : MemLp f 2 ρ) : (∫ x, f x ∂ρ) ^ 2 ≤ ∫ x, f x ^ 2 ∂ρ :=
  sub_nonneg.1 ((variance_nonneg f ρ).trans_eq (variance_eq_sub h2))

/-- The effective share of weights with a positive mean and a finite second moment is in
`(0, 1]`. -/
theorem effectiveShare_mem (h2 : MemLp (fun x => (w x : ℝ)) 2 ν) (hm : 0 < ∫ x, (w x : ℝ) ∂ν) :
    effectiveShare ν w ∈ Ioc 0 1 := by
  have h := sq_integral_le h2
  have hpos := (pow_pos hm 2).trans_le h
  exact ⟨div_pos (pow_pos hm 2) hpos, (div_le_one hpos).2 h⟩

/-- Weights that are at most `B` have an effective share of at least `E w / B`, which is `1 / B` for
weights with the mean 1. -/
theorem div_le_effectiveShare (h2 : MemLp (fun x => (w x : ℝ)) 2 ν) (hm : 0 < ∫ x, (w x : ℝ) ∂ν)
    {B : ℝ} (hB : ∀ x, (w x : ℝ) ≤ B) : (∫ x, (w x : ℝ) ∂ν) / B ≤ effectiveShare ν w := by
  have hW := (pow_pos hm 2).trans_le (sq_integral_le h2)
  have hle : ∫ x, (w x : ℝ) ^ 2 ∂ν ≤ B * ∫ x, (w x : ℝ) ∂ν := by
    rw [← integral_const_mul]
    refine integral_mono h2.integrable_sq ((h2.integrable one_le_two).const_mul B) fun x => ?_
    rw [sq]
    exact mul_le_mul_of_nonneg_right (hB x) (w x).coe_nonneg
  have hB0 : 0 < B := pos_of_mul_pos_left (hW.trans_le hle) hm.le
  rw [effectiveShare, div_le_div_iff₀ hB0 hW, sq, mul_assoc]
  exact mul_le_mul_of_nonneg_left (hle.trans_eq (mul_comm _ _)) hm.le

/-- **The share and the chi-square distance.** For weights with a positive mean and a finite second
moment, the mean of `(w / E w - 1)²` under the proposal is `1 / s - 1`. -/
theorem integral_sq_eq_share (h2 : MemLp (fun x => (w x : ℝ)) 2 ν) (hm : 0 < ∫ x, (w x : ℝ) ∂ν) :
    ∫ x, ((w x : ℝ) / ∫ x, (w x : ℝ) ∂ν - 1) ^ 2 ∂ν = 1 / effectiveShare ν w - 1 := by
  set m := ∫ x, (w x : ℝ) ∂ν with hmdef
  have : ∀ x, ((w x : ℝ) / m - 1) ^ 2 = ((w x : ℝ) - m) ^ 2 / m ^ 2 := fun x => by field_simp
  simp_rw [this]
  rw [integral_div, ← variance_eq_integral h2.aemeasurable, variance_eq_sub h2, effectiveShare,
    one_div_div]
  simp only [Pi.pow_apply, ← hmdef]
  field_simp

/-! ### The acceptance at stationarity -/

theorem integrable_min (hw : Measurable w) (h1 : Integrable (fun x => (w x : ℝ)) ν) :
    Integrable (fun p : X × X => min (w p.1 : ℝ) (w p.2)) (ν.prod ν) :=
  (h1.comp_fst ν).mono' (by fun_prop) (ae_of_all _ fun p => by
    have h := min_le_left (w p.1 : ℝ) (w p.2)
    rwa [Real.norm_of_nonneg (le_min (w p.1).coe_nonneg (w p.2).coe_nonneg)])

theorem mul_min_div (a b : ℝ≥0) :
    (a : ℝ≥0∞) * min 1 ((b : ℝ≥0∞) / a) = min (a : ℝ≥0∞) b := by
  obtain rfl | ha := eq_or_ne a 0
  · simp
  · rw [mul_min, mul_one, ENNReal.mul_div_cancel (by exact_mod_cast ha) ENNReal.coe_ne_top]

theorem stationaryAcceptance_eq (hw : Measurable w) (h1 : Integrable (fun x => (w x : ℝ)) ν)
    (hm0 : 0 < ∫ x, (w x : ℝ) ∂ν) :
    stationaryAcceptance ν w = ENNReal.ofReal
      ((∫ p, min (w p.1 : ℝ) (w p.2) ∂ν.prod ν) / ∫ x, (w x : ℝ) ∂ν) := by
  have hm : Measurable fun x => (w x : ℝ≥0∞) := by fun_prop
  have hF : Measurable fun x => ∫⁻ y, min 1 ((w y : ℝ≥0∞) / w x) ∂ν :=
    Measurable.lintegral_prod_right' (f := fun p : X × X => min 1 ((w p.2 : ℝ≥0∞) / w p.1))
      (by fun_prop)
  have h0 := lintegral_coe_eq_integral w h1
  have hnum : ∫⁻ x, ∫⁻ y, min 1 ((w y : ℝ≥0∞) / w x) ∂ν ∂(ν.withDensity fun x => w x) =
      ENNReal.ofReal (∫ p, min (w p.1 : ℝ) (w p.2) ∂ν.prod ν) := by
    rw [lintegral_withDensity_eq_lintegral_mul _ hm hF, ofReal_integral_eq_lintegral_ofReal
      (integrable_min hw h1) (ae_of_all _ fun p => le_min (w p.1).coe_nonneg (w p.2).coe_nonneg),
      lintegral_prod _ (by fun_prop)]
    refine lintegral_congr fun x => ?_
    rw [Pi.mul_apply, ← lintegral_const_mul _ (by fun_prop)]
    refine lintegral_congr fun y => ?_
    rw [mul_min_div, ENNReal.ofReal_min]
    simp
  rw [stationaryAcceptance, hnum, h0, ENNReal.ofReal_div_of_pos hm0]

theorem half_share_le (hw : Measurable w) (h2 : MemLp (fun x => (w x : ℝ)) 2 ν)
    (hm : 0 < ∫ x, (w x : ℝ) ∂ν) : effectiveShare ν w / 2 * ∫ x, (w x : ℝ) ∂ν ≤
      ∫ p, min (w p.1 : ℝ) (w p.2) ∂ν.prod ν := by
  have h1 := h2.integrable one_le_two
  have hW := (pow_pos hm 2).trans_le (sq_integral_le h2)
  rw [effectiveShare]
  set m := ∫ x, (w x : ℝ) ∂ν with hmdef
  set W := ∫ x, (w x : ℝ) ^ 2 ∂ν with hWdef
  set c := m / (2 * W) with hc
  have hprod : Integrable (fun p : X × X => (w p.1 : ℝ) * w p.2) (ν.prod ν) := h1.mul_prod h1
  have hsq1 : Integrable (fun p : X × X => (w p.1 : ℝ) ^ 2 * w p.2) (ν.prod ν) :=
    h2.integrable_sq.mul_prod h1
  have hsq2 : Integrable (fun p : X × X => (w p.1 : ℝ) * (w p.2 : ℝ) ^ 2) (ν.prod ν) :=
    h1.mul_prod h2.integrable_sq
  have hle : ∀ p : X × X, 2 * c * ((w p.1 : ℝ) * w p.2) -
      c ^ 2 * ((w p.1 : ℝ) ^ 2 * w p.2 + (w p.1 : ℝ) * (w p.2 : ℝ) ^ 2) ≤
        min (w p.1 : ℝ) (w p.2) := by
    intro p
    obtain ⟨a, ha⟩ := w p.1
    obtain ⟨b, hb⟩ := w p.2
    change 2 * c * (a * b) - c ^ 2 * (a ^ 2 * b + a * b ^ 2) ≤ min a b
    obtain h | h := le_total a b
    · rw [min_eq_left h]
      nlinarith [mul_nonneg ha (sq_nonneg (1 - c * b)), mul_nonneg (sq_nonneg (c * a)) hb]
    · rw [min_eq_right h]
      nlinarith [mul_nonneg hb (sq_nonneg (1 - c * a)), mul_nonneg (sq_nonneg (c * b)) ha]
  have hsum : Integrable (fun p : X × X => (w p.1 : ℝ) ^ 2 * w p.2 + (w p.1 : ℝ) * (w p.2 : ℝ) ^ 2)
      (ν.prod ν) := hsq1.add hsq2
  have hdiff : Integrable (fun p : X × X => 2 * c * ((w p.1 : ℝ) * w p.2) -
      c ^ 2 * ((w p.1 : ℝ) ^ 2 * w p.2 + (w p.1 : ℝ) * (w p.2 : ℝ) ^ 2)) (ν.prod ν) :=
    (hprod.const_mul _).sub (hsum.const_mul _)
  have hint := integral_mono hdiff (integrable_min hw h1) hle
  refine le_trans (le_of_eq ?_) hint
  rw [integral_sub (hprod.const_mul _) (hsum.const_mul _), integral_const_mul,
    integral_const_mul, integral_add hsq1 hsq2, integral_prod_mul (fun x => (w x : ℝ)) fun x => w x,
    integral_prod_mul (fun x => (w x : ℝ) ^ 2) fun x => (w x : ℝ),
    integral_prod_mul (fun x => (w x : ℝ)) fun x => (w x : ℝ) ^ 2, ← hmdef, ← hWdef, hc]
  field_simp
  ring

theorem one_sub_sqrt_le (h2 : MemLp (fun x => (w x : ℝ)) 2 ν)
    (hm : 0 < ∫ x, (w x : ℝ) ∂ν) :
    (1 - √((1 / effectiveShare ν w - 1) / 2)) * ∫ x, (w x : ℝ) ∂ν ≤
      ∫ p, min (w p.1 : ℝ) (w p.2) ∂ν.prod ν := by
  have h1 := h2.integrable one_le_two
  have hvar := sq_integral_le h2
  rw [effectiveShare]
  set m := ∫ x, (w x : ℝ) ∂ν with hmdef
  set W := ∫ x, (w x : ℝ) ^ 2 ∂ν with hWdef
  have hf : MemLp (fun p : X × X => (w p.1 : ℝ) - w p.2) 2 (ν.prod ν) :=
    (h2.comp_fst ν).sub (h2.comp_snd ν)
  have ha : Integrable (fun p : X × X => (w p.1 : ℝ)) (ν.prod ν) := h1.comp_fst ν
  have hb : Integrable (fun p : X × X => (w p.2 : ℝ)) (ν.prod ν) := h1.comp_snd ν
  have hEa : ∫ p, (w p.1 : ℝ) ∂ν.prod ν = m := by
    simpa using integral_fun_fst (μ := ν) (ν := ν) fun x => (w x : ℝ)
  have hEb : ∫ p, (w p.2 : ℝ) ∂ν.prod ν = m := by
    simpa using integral_fun_snd (μ := ν) (ν := ν) fun x => (w x : ℝ)
  have hab : Integrable (fun p : X × X => (w p.1 : ℝ) + w p.2) (ν.prod ν) := ha.add hb
  have habs : Integrable (fun p : X × X => |(w p.1 : ℝ) - w p.2|) (ν.prod ν) := (ha.sub hb).abs
  have hmin : ∫ p, min (w p.1 : ℝ) (w p.2) ∂ν.prod ν =
      m - (∫ p, |(w p.1 : ℝ) - w p.2| ∂ν.prod ν) / 2 := by
    have : ∀ p : X × X, min (w p.1 : ℝ) (w p.2) =
        ((w p.1 : ℝ) + w p.2 - |(w p.1 : ℝ) - w p.2|) / 2 := fun p => by
      have h1 := min_add_max (w p.1 : ℝ) (w p.2)
      have h2 := max_sub_min_eq_abs' (w p.1 : ℝ) (w p.2)
      linarith
    simp_rw [this]
    rw [integral_div, integral_sub hab habs, integral_add ha hb, hEa, hEb]
    ring
  have hsqd : ∫ p, ((w p.1 : ℝ) - w p.2) ^ 2 ∂ν.prod ν = 2 * (W - m ^ 2) := by
    rw [← variance_of_integral_eq_zero hf.aemeasurable (by rw [integral_sub ha hb, hEa, hEb,
      sub_self])]
    have h4 := variance_add_prod h2 h2.neg
    simp only [Pi.neg_apply, ← sub_eq_add_neg, variance_neg] at h4
    rw [h4, variance_eq_sub h2]
    exact (two_mul _).symm
  have hE : ∫ p, |(w p.1 : ℝ) - w p.2| ∂ν.prod ν ≤ 2 * √((W - m ^ 2) / 2) := by
    have h3 : (∫ p, |(w p.1 : ℝ) - w p.2| ∂ν.prod ν) ^ 2 ≤
        ∫ p, ((w p.1 : ℝ) - w p.2) ^ 2 ∂ν.prod ν := by
      simpa only [sq_abs] using
        sq_integral_le (f := fun p : X × X => |(w p.1 : ℝ) - w p.2|) hf.abs
    have h4 := Real.sq_sqrt (show 0 ≤ (W - m ^ 2) / 2 by linarith)
    refine abs_le_of_sq_le_sq' (h3.trans ?_) (by positivity) |>.2
    rw [hsqd, mul_pow, h4]
    linarith
  have hroot : √((1 / (m ^ 2 / W) - 1) / 2) * m = √((W - m ^ 2) / 2) := by
    rw [← Real.sqrt_mul_self hm.le, ← Real.sqrt_mul' _ (mul_self_nonneg _),
      Real.sqrt_mul_self hm.le]
    congr 1
    field_simp
  rw [hmin, sub_mul, one_mul, hroot]
  linarith

/-- **The acceptance from the effective share.** Let the weights of an independence kernel have a
positive mean and a finite second moment, and let `s` be their effective share. At stationarity the
kernel accepts a proposal with probability at least `s / 2`, and with probability at least
`1 - √((1 / s - 1) / 2)`. So at `s = 0.9` the chain accepts more than 76% of the proposals. -/
theorem le_stationaryAcceptance (hw : Measurable w) (h2 : MemLp (fun x => (w x : ℝ)) 2 ν)
    (hm : 0 < ∫ x, (w x : ℝ) ∂ν) :
    ENNReal.ofReal (effectiveShare ν w / 2) ≤ stationaryAcceptance ν w ∧
      ENNReal.ofReal (1 - √((1 / effectiveShare ν w - 1) / 2)) ≤ stationaryAcceptance ν w := by
  rw [stationaryAcceptance_eq hw (h2.integrable one_le_two) hm]
  exact ⟨ENNReal.ofReal_le_ofReal ((le_div_iff₀ hm).2 (half_share_le hw h2 hm)),
    ENNReal.ofReal_le_ofReal ((le_div_iff₀ hm).2 (one_sub_sqrt_le h2 hm))⟩

/-- **The acceptance is that of the kernel.** When the proposal gives no mass to single points, the
stationary acceptance is the probability that one step of the library's `independence` with the
ratio `w y / w x` changes a state drawn from the target. -/
theorem stationaryAcceptance_eq_independence [MeasurableSingletonClass X] [NullSingletonClass ν]
    (hw : Measurable w) : stationaryAcceptance ν w =
      (∫⁻ x, independence ν (fun e => (w e.2 : ℝ≥0∞) / w e.1) x {x}ᶜ
        ∂(ν.withDensity fun x => w x)) / ∫⁻ x, w x ∂ν := by
  have h : ∀ x, independence ν (fun e => (w e.2 : ℝ≥0∞) / w e.1) x {x}ᶜ =
      ∫⁻ y, min 1 ((w y : ℝ≥0∞) / w x) ∂ν := fun x => by
    rw [independence_apply (by fun_prop) x (measurableSet_singleton x).compl (by simp),
      restrict_compl_singleton]
  simp_rw [h]
  rfl

/-! ### The numbers that the code computes -/

theorem mul_min_div_rearrange (a m : ℝ≥0∞) (c : ℝ≥0∞) :
    a * min 1 (c / a) + m * min 1 (c / m) ≤ m * min 1 (c / a) + a * min 1 (c / m) := by
  have key : ∀ {a b : ℝ≥0∞}, a ≤ b →
      a * min 1 (c / a) + b * min 1 (c / b) ≤ b * min 1 (c / a) + a * min 1 (c / b) := by
    intro a b hab
    obtain ⟨d, rfl⟩ := exists_add_of_le hab
    have hg : min 1 (c / (a + d)) ≤ min 1 (c / a) :=
      min_le_min_left _ (ENNReal.div_le_div_left hab _)
    obtain ⟨e, he⟩ := exists_add_of_le hg
    rw [he, show a * (min 1 (c / (a + d)) + e) + (a + d) * min 1 (c / (a + d)) =
      a * min 1 (c / (a + d)) + a * e + a * min 1 (c / (a + d)) + d * min 1 (c / (a + d)) by ring,
      show (a + d) * (min 1 (c / (a + d)) + e) + a * min 1 (c / (a + d)) =
      a * min 1 (c / (a + d)) + a * e + a * min 1 (c / (a + d)) + d * min 1 (c / (a + d)) + d * e
        by ring]
    exact le_self_add
  obtain h | h := le_total a m
  · exact key h
  · exact (add_comm _ _).trans_le ((key h).trans_eq (add_comm _ _))

/-- **The reported acceptance.** Let the weights have a positive and finite mean. The mean
acceptance from one draw of the proposal to another, which the code estimates from its draws, is at
least the acceptance of the kernel at stationarity. The two can differ because the target puts more
mass on states with a large weight, which accept less. -/
theorem stationaryAcceptance_le_pairAcceptance (hw : Measurable w)
    (h1 : Integrable (fun x => (w x : ℝ)) ν) (hm : 0 < ∫ x, (w x : ℝ) ∂ν) :
    stationaryAcceptance ν w ≤ pairAcceptance ν w := by
  have hwm : Measurable fun x => (w x : ℝ≥0∞) := by fun_prop
  have h0 := lintegral_coe_eq_integral w h1
  set m := ∫⁻ x, (w x : ℝ≥0∞) ∂ν with hmdef
  have hm0 : m ≠ 0 := by rw [h0]; simpa using hm
  have hmt : m ≠ ∞ := h0 ▸ ENNReal.ofReal_ne_top
  have hF : Measurable fun x => ∫⁻ y, min 1 ((w y : ℝ≥0∞) / w x) ∂ν :=
    Measurable.lintegral_prod_right' (f := fun p : X × X => min 1 ((w p.2 : ℝ≥0∞) / w p.1))
      (by fun_prop)
  have hy : ∀ y, ∫⁻ x, (w x : ℝ≥0∞) * min 1 ((w y : ℝ≥0∞) / w x) ∂ν ≤
      m * ∫⁻ x, min 1 ((w y : ℝ≥0∞) / w x) ∂ν := by
    intro y
    have hfin : m * min 1 ((w y : ℝ≥0∞) / m) ≠ ∞ :=
      ENNReal.mul_ne_top hmt (ne_top_of_le_ne_top ENNReal.one_ne_top (min_le_left _ _))
    refine (ENNReal.add_le_add_iff_right hfin).1 ?_
    have h := lintegral_mono (μ := ν) fun x => mul_min_div_rearrange (w x) m (w y)
    rw [lintegral_add_right _ measurable_const, lintegral_add_right _ (hwm.mul_const _),
      lintegral_const, measure_univ, mul_one, lintegral_const_mul _ (by fun_prop),
      lintegral_mul_const _ hwm] at h
    exact h
  rw [stationaryAcceptance, pairAcceptance, ENNReal.div_le_iff hm0 hmt,
    lintegral_withDensity_eq_lintegral_mul _ hwm hF, mul_comm _ m]
  simp_rw [Pi.mul_apply, ← fun x => lintegral_const_mul (μ := ν) (w x : ℝ≥0∞)
    (show Measurable fun y => min 1 ((w y : ℝ≥0∞) / w x) by fun_prop)]
  rw [lintegral_lintegral_swap (by fun_prop),
    lintegral_lintegral_swap (f := fun x y => min 1 ((w y : ℝ≥0∞) / w x)) (by fun_prop),
    ← lintegral_const_mul _ (Measurable.lintegral_prod_right'
      (f := fun p : X × X => min 1 ((w p.1 : ℝ≥0∞) / w p.2)) (by fun_prop))]
  exact lintegral_mono hy

/-- **The share from draws.** For independent draws `x i` of the proposal, the number
`(∑ w)² / (n ∑ w²)` that the code computes tends to the effective share with probability 1, when the
weights have a positive mean and a finite second moment. -/
theorem tendsto_sample_share (hw : Measurable w) (h2 : MemLp (fun x => (w x : ℝ)) 2 ν)
    (hm : 0 < ∫ x, (w x : ℝ) ∂ν) {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} {x : ℕ → Ω → X}
    (hx : ∀ i, Measurable (x i)) (hlaw : ∀ i, μ.map (x i) = ν)
    (hind : Pairwise fun i j => IndepFun (x i) (x j) μ) :
    ∀ᵐ ω ∂μ, Tendsto (fun n : ℕ => (∑ i ∈ Finset.range n, (w (x i ω) : ℝ)) ^ 2 /
      (n * ∑ i ∈ Finset.range n, (w (x i ω) : ℝ) ^ 2)) atTop (𝓝 (effectiveShare ν w)) := by
  have hpos := (pow_pos hm 2).trans_le (sq_integral_le h2)
  have key : ∀ g : X → ℝ, Measurable g → Integrable g ν → ∀ᵐ ω ∂μ, Tendsto (fun n : ℕ =>
      (∑ i ∈ Finset.range n, g (x i ω)) / (n : ℝ)) atTop (𝓝 (∫ y, g y ∂ν)) := by
    intro g hg hgi
    have h := ae_tendsto_average hind (fun i => ⟨(hx i).aemeasurable, (hx 0).aemeasurable,
      (hlaw i).trans (hlaw 0).symm⟩) hg ((hlaw 0 ▸ hgi).comp_measurable (hx 0))
    have hE : ∫ ω, g (x 0 ω) ∂μ = ∫ y, g y ∂ν := by
      rw [← hlaw 0, integral_map (hx 0).aemeasurable hg.aestronglyMeasurable]
    rwa [hE] at h
  filter_upwards [key _ (by fun_prop) (h2.integrable one_le_two),
    key _ (by fun_prop) h2.integrable_sq] with ω ha hb
  refine ((ha.pow 2).div hb hpos.ne').congr' ?_
  filter_upwards [eventually_gt_atTop 0] with n hn
  have hn' : (n : ℝ) ≠ 0 := by exact_mod_cast hn.ne'
  rw [Pi.div_apply]
  by_cases h0 : ∑ i ∈ Finset.range n, (w (x i ω) : ℝ) ^ 2 = 0
  · simp [h0]
  · field_simp

end Telescopic
