import Mathlib.MeasureTheory.Measure.WithDensity

/-!
# The heavy-tailed share of a fitted warp

The Laplace block warp fits the density of the scale parameters and mixes in a small share `s` of a
Student-t density `t`, so that the map stays invertible where the fit is close to zero. In the
coordinates `u` the target then has the density `p / g` relative to the reference, where `p` is the
target and `g` the fitted mixture. Where the share holds more than the target, that ratio is below
one whatever the fit, and the target loses its own tail in `u`.

This file bounds the part of a normalized target where that happens. Its mass is at most `s`, and
`N` states that each have the law of the target reach it with probability at most `N s`. The bound
says nothing at `s = 0.03` for a thousand states. At `s = 10^-6` a hundred thousand states reach the
region with probability at most 0.1.

Past a face of the grid the fit itself continues as a multiple of the Student-t density. The bounds
hold there with `c + s` in place of `s`, where `c` is the largest such multiple.

The file does not cover how fast the chains move there, or the error bars themselves.

Code: `_FLOOR` in `src/telescopic/warps/laplace.py`.
-/

namespace Telescopic

open MeasureTheory Set
open scoped ENNReal

variable {X U : Type*} [MeasurableSpace X] [MeasurableSpace U] {lam : Measure X}

/-- The target in the coordinates of a transport map. If `T` takes the reference law `ν` to the law
of density `g`, which is nowhere 0 or infinite, then it takes the law of density `p (T u) / g (T u)`
with respect to `ν` to the target of density `p`. -/
theorem map_withDensity_ratio {ν : Measure U} {T : U → X} (hT : Measurable T) {g p : X → ℝ≥0∞}
    (hg : Measurable g) (hp : Measurable p) (hg0 : ∀ x, g x ≠ 0) (hg' : ∀ x, g x ≠ ∞)
    (h : ν.map T = lam.withDensity g) :
    (ν.withDensity fun u => p (T u) / g (T u)).map T = lam.withDensity p := by
  ext s hs
  have hr : Measurable fun x => p x / g x := hp.div hg
  rw [Measure.map_apply hT hs, withDensity_apply _ (hT hs), ← setLIntegral_map hs hr hT, h,
    restrict_withDensity hs, lintegral_withDensity_eq_lintegral_mul _ hg hr, withDensity_apply _ hs]
  refine lintegral_congr fun x => ?_
  exact ENNReal.mul_div_cancel (hg0 x) (hg' x)

/-- The target has a mass of at most `s` where a share `s` of the density `t` exceeds the target's
own density `p`. -/
theorem measure_share_le {p t : X → ℝ≥0∞} (hp : Measurable p) (ht : Measurable t)
    (ht1 : ∫⁻ x, t x ∂lam ≤ 1) (s : ℝ≥0∞) : lam.withDensity p {x | p x ≤ s * t x} ≤ s := by
  have hm : MeasurableSet {x | p x ≤ s * t x} := measurableSet_le hp (ht.const_mul s)
  calc lam.withDensity p {x | p x ≤ s * t x}
      = ∫⁻ x in {x | p x ≤ s * t x}, p x ∂lam := withDensity_apply _ hm
    _ ≤ ∫⁻ x in {x | p x ≤ s * t x}, s * t x ∂lam := setLIntegral_mono (ht.const_mul s) fun _ h => h
    _ ≤ ∫⁻ x, s * t x ∂lam := setLIntegral_le_lintegral _ _
    _ = s * ∫⁻ x, t x ∂lam := lintegral_const_mul s ht
    _ ≤ s := mul_le_of_le_one_right' ht1

/-- A run of `N` states that each have the law of the target, dependent or not, reaches the region
where the share exceeds the target with probability at most `N s`. -/
theorem measure_reach_share_le {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} {p t : X → ℝ≥0∞}
    (hp : Measurable p) (ht : Measurable t) (ht1 : ∫⁻ x, t x ∂lam ≤ 1) (s : ℝ≥0∞) {N : ℕ}
    {Z : ℕ → Ω → X} (hZ : ∀ i < N, Measurable (Z i))
    (hlaw : ∀ i < N, μ.map (Z i) = lam.withDensity p) :
    μ {ω | ∃ i < N, p (Z i ω) ≤ s * t (Z i ω)} ≤ N * s := by
  have hm : MeasurableSet {x | p x ≤ s * t x} := measurableSet_le hp (ht.const_mul s)
  have hset : {ω | ∃ i < N, p (Z i ω) ≤ s * t (Z i ω)} =
      ⋃ i ∈ Finset.range N, Z i ⁻¹' {x | p x ≤ s * t x} := by ext; simp
  rw [hset]
  refine (measure_biUnion_finset_le _ _).trans ?_
  calc ∑ i ∈ Finset.range N, μ (Z i ⁻¹' {x | p x ≤ s * t x})
      ≤ ∑ _i ∈ Finset.range N, s := Finset.sum_le_sum fun i hi => by
        rw [← Measure.map_apply (hZ i (Finset.mem_range.1 hi)) hm, hlaw i (Finset.mem_range.1 hi)]
        exact measure_share_le hp ht ht1 s
    _ = N * s := by simp

end Telescopic
