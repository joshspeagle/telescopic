import Telescopic.Kernels.Leapfrog

/-!
# The jitter of the step size of HMC

Take a direction in which the target is Gaussian with the density `exp(-w² x² / 2)`. In it, `n`
leapfrog steps of size `ε` with `ε w < 2` multiply the difference of two chains that share their
momentum by `cos (n θ)`, where `cos θ = 1 - (ε w)² / 2`. This is the same as
`θ = 2 arcsin (ε w / 2)`. For some step sizes the factor is 1 or -1, and the trajectories then bring
the chains no closer in this direction. The code draws the step size of each trajectory from
`ε (1 + j (2 u - 1))` with `u` uniform on `[0, 1]`. This file shows that for every jitter
`0 < j < 1` the mean square of the factor is below 1, for every number of steps and every `w` for
which all step sizes of the jitter are stable.

The results are about the end of a trajectory before it is accepted or rejected. They cover step
sizes for which the leapfrog is stable in this direction, `ε (1 + j) w < 2`, and give no bound on
how far below 1 the mean is.

Code: `_Leapfrog._step_sizes` and `_trajectory` in `src/telescopic/kernels/hmc.py`.
-/

namespace Telescopic

open MeasureTheory Set Real
open scoped unitInterval

/-- The angle `θ` of one leapfrog step of size `ε` in a Gaussian direction of frequency `w`, with
`cos θ = 1 - (ε w)² / 2`. -/
noncomputable def leapAngle (w ε : ℝ) : ℝ := arccos (1 - (ε * w) ^ 2 / 2)

/-- One leapfrog step of size `ε` for the density `exp(-w² x² / 2)` on the real line, whose gradient
of the logarithm is `-w² x`. -/
noncomputable def gaussianLeap (w ε : ℝ) : ℝ × ℝ → ℝ × ℝ :=
  leap (ε • ContinuousLinearMap.id ℝ ℝ) fun x => -(ε * w ^ 2 * x)

theorem gaussianLeap_apply (w ε x p : ℝ) : gaussianLeap w ε (x, p) =
    (x + ε * (p - ε * w ^ 2 * x / 2), p - ε * w ^ 2 * x / 2 -
      ε * w ^ 2 * (x + ε * (p - ε * w ^ 2 * x / 2)) / 2) := by
  have h : ∀ t : ℝ, (ε • ContinuousLinearMap.id ℝ ℝ) t = ε * t := fun _ => rfl
  simp only [gaussianLeap, leap, h, smul_eq_mul, Prod.mk.injEq]
  constructor <;> ring

/-- The angle is twice the arcsine of `ε w / 2`, for a stable step. -/
theorem leapAngle_eq {w ε : ℝ} (h0 : 0 ≤ ε * w) (h2 : ε * w ≤ 2) :
    leapAngle w ε = 2 * arcsin (ε * w / 2) := by
  have h1 := arcsin_nonneg.2 (by linarith : 0 ≤ ε * w / 2)
  have h3 := arcsin_le_pi_div_two (ε * w / 2)
  rw [leapAngle, ← arccos_cos (x := 2 * arcsin (ε * w / 2)) (by linarith) (by linarith),
    cos_two_mul', cos_sq', sin_arcsin (by linarith) (by linarith)]
  congr 1
  ring

/-- **The end of a trajectory.** Let `0 < ε w < 2`. After `n` leapfrog steps from the position `x`
and the momentum `p`, the position is `cos (n θ) x + ε sin (n θ) / sin θ p`. So the trajectory
multiplies the starting position by `cos (n θ)` and adds a term that depends on the momentum
alone. -/
theorem iterate_gaussianLeap {w ε : ℝ} (h0 : 0 < ε * w) (h2 : ε * w < 2) (n : ℕ) (x p : ℝ) :
    ((gaussianLeap w ε)^[n] (x, p)).1 =
      cos (n * leapAngle w ε) * x + ε * sin (n * leapAngle w ε) / sin (leapAngle w ε) * p := by
  have hcos : cos (leapAngle w ε) = 1 - (ε * w) ^ 2 / 2 :=
    cos_arccos (by nlinarith) (by nlinarith [sq_nonneg (ε * w)])
  have hsin : 0 < sin (leapAngle w ε) := by
    refine sin_pos_of_pos_of_lt_pi (arccos_pos.2 (by nlinarith [pow_pos h0 2])) ?_
    refine lt_of_le_of_ne (arccos_le_pi _) fun h => ?_
    have := arccos_eq_pi.1 h
    nlinarith
  have hsq := sin_sq_add_cos_sq (leapAngle w ε)
  have hε : ε ≠ 0 := left_ne_zero_of_mul h0.ne'
  set θ := leapAngle w ε with hθ
  have key : (gaussianLeap w ε)^[n] (x, p) =
      (cos (n * θ) * x + ε * sin (n * θ) / sin θ * p,
        -(sin θ * sin (n * θ) / ε * x) + cos (n * θ) * p) := by
    induction n with
    | zero => simp
    | succ n ih =>
      rw [Function.iterate_succ_apply', ih, gaussianLeap_apply]
      push_cast
      rw [add_mul, one_mul, cos_add, sin_add]
      have hs2 : sin θ ^ 2 = (ε * w) ^ 2 - (ε * w) ^ 4 / 4 := by
        rw [hcos] at hsq; linarith
      rw [hcos]
      generalize cos (n * θ) = c
      generalize sin (n * θ) = s
      generalize sin θ = S at hs2 hsin
      have hS := hsin.ne'
      ext
      · simp only
        field_simp
        ring
      · simp only
        linear_combination (norm := (field_simp; ring)) (c * x / ε + s * p / S) * hs2
  rw [key]

/-- Two chains that share their momentum start at `x` and `y`. The difference of their positions
after `n` leapfrog steps is `cos (n θ) (x - y)`. -/
theorem iterate_gaussianLeap_sub {w ε : ℝ} (h0 : 0 < ε * w) (h2 : ε * w < 2) (n : ℕ) (x y p : ℝ) :
    ((gaussianLeap w ε)^[n] (x, p)).1 - ((gaussianLeap w ε)^[n] (y, p)).1 =
      cos (n * leapAngle w ε) * (x - y) := by
  rw [iterate_gaussianLeap h0 h2, iterate_gaussianLeap h0 h2]
  ring

/-- **Without jitter a trajectory can leave the distance of the chains unchanged.** For every
frequency `w > 0` and every number of steps `n ≥ 2` there is a stable step size for which the
distance of two chains that share their momentum is the same after the `n` steps as before. -/
theorem exists_resonance {w : ℝ} (hw : 0 < w) {n : ℕ} (hn : 2 ≤ n) :
    ∃ ε, 0 < ε * w ∧ ε * w < 2 ∧ ∀ x y p : ℝ,
      |((gaussianLeap w ε)^[n] (x, p)).1 - ((gaussianLeap w ε)^[n] (y, p)).1| = |x - y| := by
  have hn' : (2 : ℝ) ≤ n := by exact_mod_cast hn
  have hπ := pi_pos
  have h1 : 0 < π / (2 * n) := by positivity
  have h2 : π / (2 * n) < π / 2 := by
    refine div_lt_div_of_pos_left hπ two_pos (by linarith)
  have hsin := sin_pos_of_pos_of_lt_pi h1 (by linarith)
  have hlt : sin (π / (2 * n)) < 1 := by
    rw [← sin_pi_div_two]
    exact sin_lt_sin_of_lt_of_le_pi_div_two (by linarith) le_rfl h2
  have hεw : 2 * sin (π / (2 * n)) / w * w = 2 * sin (π / (2 * n)) := div_mul_cancel₀ _ hw.ne'
  refine ⟨2 * sin (π / (2 * n)) / w, by rw [hεw]; linarith, by rw [hεw]; linarith, fun x y p => ?_⟩
  have hangle : leapAngle w (2 * sin (π / (2 * n)) / w) = π / n := by
    rw [leapAngle_eq (by rw [hεw]; linarith) (by rw [hεw]; linarith), hεw,
      mul_div_cancel_left₀ _ two_ne_zero, arcsin_sin (by linarith) h2.le]
    field_simp
  rw [iterate_gaussianLeap_sub (by rw [hεw]; linarith) (by rw [hεw]; linarith), hangle,
    mul_div_cancel₀ _ (by linarith : (n : ℝ) ≠ 0), cos_pi, neg_one_mul, abs_neg]

/-- The step size of a trajectory, `ε (1 + j (2 u - 1))`, from the uniform number `u`. -/
noncomputable def jitterStep (ε j : ℝ) (u : I) : ℝ := ε * (1 + j * (2 * u - 1))

theorem jitterStep_mem {ε j w : ℝ} (hε : 0 < ε) (hw : 0 < w) (hj : j ∈ Ioo 0 1)
    (hmax : ε * (1 + j) * w < 2) (u : I) :
    0 < jitterStep ε j u * w ∧ jitterStep ε j u * w < 2 := by
  have h0 := u.property.1
  have h1 := u.property.2
  have hlow : 0 < 1 + j * (2 * (u : ℝ) - 1) := by nlinarith [hj.1, hj.2]
  have hup : 1 + j * (2 * (u : ℝ) - 1) ≤ 1 + j := by nlinarith [hj.1]
  refine ⟨mul_pos (mul_pos hε hlow) hw, lt_of_le_of_lt ?_ hmax⟩
  unfold jitterStep
  gcongr

theorem injective_leapAngle_jitterStep {ε j w : ℝ} (hε : 0 < ε) (hw : 0 < w) (hj : j ∈ Ioo 0 1)
    (hmax : ε * (1 + j) * w < 2) : Function.Injective fun u => leapAngle w (jitterStep ε j u) := by
  intro u v huv
  have hu := jitterStep_mem hε hw hj hmax u
  have hv := jitterStep_mem hε hw hj hmax v
  have h1 := arccos_injOn (by constructor <;> nlinarith [hu.1, hu.2])
    (by constructor <;> nlinarith [hv.1, hv.2]) huv
  have h2 : (jitterStep ε j u * w) ^ 2 = (jitterStep ε j v * w) ^ 2 := by linarith
  have h3 := mul_right_cancel₀ hw.ne' ((pow_left_inj₀ hu.1.le hv.1.le two_ne_zero).1 h2)
  have h4 := mul_left_cancel₀ hε.ne' h3
  have h5 : (u : ℝ) = v := by
    have := mul_left_cancel₀ hj.1.ne' (add_left_cancel h4)
    linarith
  exact Subtype.ext h5

/-- **The jitter removes the resonance.** Let the jitter satisfy `0 < j < 1` and let every step size
that it can give be stable in the direction of frequency `w > 0`, that is `ε (1 + j) w < 2`. Then
for every number of steps `n ≥ 1` the mean of `cos² (n θ)` over the uniform number of the jitter is
below 1. -/
theorem integral_cos_sq_lt_one {ε j w : ℝ} (hε : 0 < ε) (hw : 0 < w) (hj : j ∈ Ioo 0 1)
    (hmax : ε * (1 + j) * w < 2) {n : ℕ} (hn : 1 ≤ n) :
    ∫ u : I, cos (n * leapAngle w (jitterStep ε j u)) ^ 2 < 1 := by
  have hn' : (n : ℝ) ≠ 0 := by exact_mod_cast (by omega : n ≠ 0)
  have hcont : Continuous fun u : I => n * leapAngle w (jitterStep ε j u) := by
    unfold leapAngle jitterStep
    fun_prop
  have hint : Integrable (fun u : I => sin (n * leapAngle w (jitterStep ε j u)) ^ 2) volume :=
    (continuous_sin.comp hcont).pow 2 |>.integrable_of_hasCompactSupport (.of_compactSpace _)
  have hcount : {u : I | sin (n * leapAngle w (jitterStep ε j u)) = 0}.Countable := by
    have hinj : Function.Injective fun u : I => n * leapAngle w (jitterStep ε j u) :=
      (mul_right_injective₀ hn').comp (injective_leapAngle_jitterStep hε hw hj hmax)
    refine ((countable_range fun k : ℤ => (k : ℝ) * π).preimage_of_injOn hinj.injOn).mono ?_
    exact fun u hu => mem_range.2 (sin_eq_zero_iff.1 hu)
  have hpos : 0 < ∫ u : I, sin (n * leapAngle w (jitterStep ε j u)) ^ 2 := by
    refine lt_of_le_of_ne (integral_nonneg fun _ => sq_nonneg _) fun h0 => ?_
    have hae := (integral_eq_zero_iff_of_nonneg (fun _ => sq_nonneg _) hint).1 h0.symm
    have hne : ∀ᵐ u : I, u ∉ {u : I | sin (n * leapAngle w (jitterStep ε j u)) = 0} :=
      measure_eq_zero_iff_ae_notMem.1 (hcount.measure_zero _)
    obtain ⟨u, h1, h2⟩ := (hae.and hne).exists
    exact h2 (pow_eq_zero_iff two_ne_zero |>.1 h1)
  simp_rw [cos_sq']
  rw [integral_sub (integrable_const _) hint]
  simpa using hpos

/-- **The mean square distance falls.** Under the same conditions, two chains at different positions
that share the momentum and the uniform number of the jitter have, after a trajectory, a mean square
distance below the square of their distance before it. The mean is over the uniform number and holds
for every momentum. By `iterate_gaussianLeap_sub` the factor is the mean of `cos² (n θ)`, which does
not depend on the positions. -/
theorem integral_sub_sq_lt {ε j w : ℝ} (hε : 0 < ε) (hw : 0 < w) (hj : j ∈ Ioo 0 1)
    (hmax : ε * (1 + j) * w < 2) {n : ℕ} (hn : 1 ≤ n) {x y : ℝ} (hxy : x ≠ y) (p : ℝ) :
    ∫ u : I, (((gaussianLeap w (jitterStep ε j u))^[n] (x, p)).1 -
      ((gaussianLeap w (jitterStep ε j u))^[n] (y, p)).1) ^ 2 < (x - y) ^ 2 := by
  have h : ∀ u : I, (((gaussianLeap w (jitterStep ε j u))^[n] (x, p)).1 -
      ((gaussianLeap w (jitterStep ε j u))^[n] (y, p)).1) ^ 2 =
        cos (n * leapAngle w (jitterStep ε j u)) ^ 2 * (x - y) ^ 2 := fun u => by
    have hu := jitterStep_mem hε hw hj hmax u
    rw [iterate_gaussianLeap_sub hu.1 hu.2, mul_pow]
  simp_rw [h]
  rw [integral_mul_const]
  have h1 := integral_cos_sq_lt_one hε hw hj hmax hn
  have h2 : 0 < (x - y) ^ 2 := by have := sub_ne_zero.2 hxy; positivity
  nlinarith

end Telescopic
