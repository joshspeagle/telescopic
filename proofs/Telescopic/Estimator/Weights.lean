import Mathlib.Algebra.Order.Floor.Div
import Mathlib.Data.Int.ModEq
import Mathlib.Order.Interval.Finset.Nat
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
# The weights of the bias correction

The estimator of a pair of chains averages over a set `S` of times, and each difference
`h (X t) - h (Y (t - L))` enters it with a weight. Theory defines the weight as a count, and
`telescopic.estimators.correction_coefficients` computes it in constant time from a greatest common
divisor and a modular inverse. This file proves that the two agree for all settings in exact integer
arithmetic, and that the closed form printed in Theory for `thin = 1` is the same number. The code
works in `int64`, where its one product is exact while `(L / gcd s L) ^ 2 < 2 ^ 63`, which holds for
every lag up to `3 * 10 ^ 9`.

Code: `src/telescopic/estimators.py`, `averaging_times` and `correction_coefficients`.
-/

namespace Telescopic

open Finset

/-- The averaging set `S = {k, k + s, k + 2 s, ...} ∩ [k, m]` for `thin = s`. -/
def averagingTimes (k m s : ℕ) : Finset ℕ :=
  (Icc k m).filter fun l => s ∣ l - k

/-- The number of averaged times `l ∈ S` with `l ≤ t - L` and `L ∣ t - l`. The weight `c_t` of the
difference at time `t` is this count divided by the size of `S`. -/
def lagCount (S : Finset ℕ) (L t : ℕ) : ℕ :=
  (S.filter fun l => l + L ≤ t ∧ L ∣ t - l).card

/-- The count as `correction_coefficients` computes it, line by line, with `inv` in the place of
`pow(thin // g, -1, period)`. -/
def codeCount (k m L s inv t : ℕ) : ℕ :=
  let g := Nat.gcd s L
  let period := L / g
  let offset := t - k
  let first := offset / g % period * inv % period
  let last := min ((m - k) / s) ((t - L - k) / s)
  if (g ∣ offset ∧ k + L ≤ t) ∧ first ≤ last then (last - first) / period + 1 else 0

theorem injective_add_mul (a : ℕ) {s : ℕ} (hs : 1 ≤ s) :
    Function.Injective fun j => a + j * s :=
  (add_right_injective a).comp (mul_left_injective₀ (by omega))

theorem averagingTimes_eq_image {k m s : ℕ} (hkm : k ≤ m) (hs : 1 ≤ s) :
    averagingTimes k m s = (range ((m - k) / s + 1)).image fun j => k + j * s := by
  ext l
  simp only [averagingTimes, mem_filter, mem_Icc, mem_image, mem_range]
  constructor
  · rintro ⟨⟨h1, h2⟩, j, hj⟩
    refine ⟨j, ?_, by rw [mul_comm j s]; omega⟩
    rw [Nat.lt_succ_iff, Nat.le_div_iff_mul_le (by omega), mul_comm]
    omega
  · rintro ⟨j, hj, rfl⟩
    rw [Nat.lt_succ_iff, Nat.le_div_iff_mul_le (by omega)] at hj
    exact ⟨⟨by omega, by omega⟩, by simp⟩

/-- The averaging set has `(m - k) / s + 1` elements, the length of Python's
`range(k, m + 1, s)`. -/
theorem card_averagingTimes {k m s : ℕ} (hkm : k ≤ m) (hs : 1 ≤ s) :
    (averagingTimes k m s).card = (m - k) / s + 1 := by
  rw [averagingTimes_eq_image hkm hs, card_image_of_injective _ (injective_add_mul k hs),
    card_range]

theorem averagingTimes_nonempty {k m s : ℕ} (hkm : k ≤ m) : (averagingTimes k m s).Nonempty :=
  ⟨k, by simp [averagingTimes, hkm]⟩

theorem averagingTimes_one (k m : ℕ) : averagingTimes k m 1 = Icc k m := by
  simp [averagingTimes]

/-- If `gcd s L` divides `o`, the solutions `j` of `j s ≡ o (mod L)` form one residue class modulo
`L / gcd s L`, that of `(o / gcd s L) * inv` with `inv` an inverse of `s / gcd s L`. Otherwise there
are none. -/
theorem modEq_iff_residue {s L o j inv : ℕ} (hL : 1 ≤ L)
    (hinv : s / Nat.gcd s L * inv ≡ 1 [MOD L / Nat.gcd s L]) :
    j * s ≡ o [MOD L] ↔ Nat.gcd s L ∣ o ∧
      j ≡ o / Nat.gcd s L % (L / Nat.gcd s L) * inv [MOD L / Nat.gcd s L] := by
  have hg : 0 < Nat.gcd s L := Nat.gcd_pos_of_pos_right _ (by omega)
  obtain ⟨s', hs'⟩ := Nat.gcd_dvd_left s L
  obtain ⟨p, hp⟩ := Nat.gcd_dvd_right s L
  generalize Nat.gcd s L = g at *
  subst hs' hp
  rw [Nat.mul_div_cancel_left _ hg, Nat.mul_div_cancel_left _ hg] at *
  constructor
  · intro h
    have hgo : g ∣ o := by
      have h1 : j * (g * s') ≡ o [MOD g] := h.of_mul_right p
      have h2 : j * (g * s') ≡ 0 [MOD g] := by
        exact Nat.modEq_zero_iff_dvd.2 ⟨j * s', by ring⟩
      exact (Nat.modEq_zero_iff_dvd).1 (h1.symm.trans h2)
    refine ⟨hgo, ?_⟩
    obtain ⟨o', rfl⟩ := hgo
    rw [Nat.mul_div_cancel_left _ hg]
    have h3 : j * s' ≡ o' [MOD p] := by
      apply Nat.ModEq.mul_left_cancel' (c := g) (by omega)
      convert h using 1; ring
    calc j = j * 1 := (mul_one j).symm
      _ ≡ j * (s' * inv) [MOD p] := (hinv.symm).mul_left j
      _ = j * s' * inv := by ring
      _ ≡ o' * inv [MOD p] := h3.mul_right inv
      _ ≡ o' % p * inv [MOD p] := (Nat.mod_modEq o' p).symm.mul_right inv
  · rintro ⟨⟨o', rfl⟩, h⟩
    rw [Nat.mul_div_cancel_left _ hg] at h
    have h3 : j * s' ≡ o' [MOD p] := calc
      j * s' ≡ o' % p * inv * s' [MOD p] := h.mul_right s'
      _ ≡ o' * inv * s' [MOD p] := ((Nat.mod_modEq o' p).mul_right inv).mul_right s'
      _ = o' * (s' * inv) := by ring
      _ ≡ o' * 1 [MOD p] := hinv.mul_left o'
      _ = o' := mul_one o'
    have := h3.mul_left' g
    convert this using 1; ring

/-- The number of `j ≤ n` in a residue class modulo `p`, for a representative `a < p`. -/
theorem card_residue {p a n : ℕ} (hp : 0 < p) (ha : a < p) :
    ((range (n + 1)).filter fun j => j ≡ a [MOD p]).card =
      if a ≤ n then (n - a) / p + 1 else 0 := by
  split_ifs with h
  · have : (range (n + 1)).filter (fun j => j ≡ a [MOD p]) =
        (range ((n - a) / p + 1)).image fun i => a + i * p := by
      ext j
      simp only [mem_filter, mem_range, mem_image, Nat.lt_succ_iff,
        Nat.le_div_iff_mul_le hp]
      constructor
      · rintro ⟨h1, h2⟩
        have h3 : j % p = a := by rw [h2, Nat.mod_eq_of_lt ha]
        have h4 := Nat.mod_add_div j p
        refine ⟨j / p, ?_, ?_⟩ <;> rw [mul_comm] <;> omega
      · rintro ⟨i, h1, rfl⟩
        exact ⟨by omega, by simp [Nat.ModEq]⟩
    rw [this, card_image_of_injective _ (injective_add_mul a hp), card_range]
  · rw [card_eq_zero, filter_eq_empty_iff]
    intro j hj h2
    rw [mem_range] at hj
    have h3 : j % p = a := by rw [h2, Nat.mod_eq_of_lt ha]
    have := Nat.mod_le j p
    omega

/-- **The constant-time computation is correct.** For every `k ≤ m`, lag `L ≥ 1`, `thin = s ≥ 1`
and time `t`, the formula of `correction_coefficients` gives the count in the definition of the
weight, provided that `inv` is an inverse of `s / gcd s L` modulo `L / gcd s L`, which
`pow(·, -1, ·)` returns. -/
theorem codeCount_eq_lagCount {k m L s inv t : ℕ} (hkm : k ≤ m) (hL : 1 ≤ L) (hs : 1 ≤ s)
    (hinv : s / Nat.gcd s L * inv ≡ 1 [MOD L / Nat.gcd s L]) :
    codeCount k m L s inv t = lagCount (averagingTimes k m s) L t := by
  have hg : 0 < Nat.gcd s L := Nat.gcd_pos_of_pos_right _ (by omega)
  have hp : 0 < L / Nat.gcd s L :=
    Nat.div_pos (Nat.le_of_dvd (by omega) (Nat.gcd_dvd_right s L)) hg
  rw [lagCount, averagingTimes_eq_image hkm hs, filter_image,
    card_image_of_injective _ (injective_add_mul k hs)]
  unfold codeCount
  by_cases ht : k + L ≤ t
  · have key : (range ((m - k) / s + 1)).filter
          (fun j => k + j * s + L ≤ t ∧ L ∣ t - (k + j * s)) =
        (range (min ((m - k) / s) ((t - L - k) / s) + 1)).filter fun j =>
          Nat.gcd s L ∣ t - k ∧
            j ≡ (t - k) / Nat.gcd s L % (L / Nat.gcd s L) * inv [MOD L / Nat.gcd s L] := by
      ext j
      simp only [mem_filter, mem_range, Nat.lt_succ_iff, le_min_iff,
        Nat.le_div_iff_mul_le (show 0 < s by omega)]
      rw [← modEq_iff_residue hL hinv]
      constructor
      · rintro ⟨h1, h2, h3⟩
        refine ⟨⟨h1, by omega⟩, (Nat.modEq_iff_dvd' (by omega)).2 ?_⟩
        rwa [Nat.sub_sub]
      · rintro ⟨⟨h1, h2⟩, h3⟩
        refine ⟨h1, by omega, ?_⟩
        rw [← Nat.sub_sub]
        exact (Nat.modEq_iff_dvd' (by omega)).1 h3
    rw [key]
    by_cases hd : Nat.gcd s L ∣ t - k
    · simp only [hd, ht, true_and, and_true]
      rw [← card_residue hp (Nat.mod_lt _ hp)]
      congr 1
      refine filter_congr fun j _ => ?_
      rw [Nat.ModEq, Nat.ModEq, Nat.mod_mod]
    · simp [hd]
  · rw [ite_eq_right (by tauto), eq_comm, card_eq_zero, filter_eq_empty_iff]
    rintro j - ⟨h1, -⟩
    omega

/-- **The closed form in Theory is correct.** With `thin = 1` and `t ≥ k + L`, the count is
`v_t = ⌊(t - k) / L⌋ - ⌈max(L, t - m) / L⌉ + 1`. -/
theorem lagCount_eq_closedForm {k m L t : ℕ} (hkm : k ≤ m) (hL : 1 ≤ L) (ht : k + L ≤ t) :
    (lagCount (averagingTimes k m 1) L t : ℤ) =
      ((t - k) ⌊/⌋ L : ℕ) - (max L (t - m) ⌈/⌉ L : ℕ) + 1 := by
  have hL' : 0 < L := by omega
  have key : (averagingTimes k m 1).filter (fun l => l + L ≤ t ∧ L ∣ t - l) =
      (Icc (max L (t - m) ⌈/⌉ L) ((t - k) ⌊/⌋ L)).image fun j => t - j * L := by
    ext l
    simp only [averagingTimes_one, mem_filter, mem_Icc, mem_image, ceilDiv_le_iff_le_mul hL',
      le_floorDiv_iff_mul_le hL', max_le_iff, smul_eq_mul]
    constructor
    · rintro ⟨⟨h1, h2⟩, h3, j, hj⟩
      exact ⟨j, ⟨⟨by omega, by omega⟩, by omega⟩, by rw [mul_comm j L]; omega⟩
    · rintro ⟨j, ⟨⟨h1, h2⟩, h3⟩, rfl⟩
      rw [mul_comm j L]
      exact ⟨⟨by omega, by omega⟩, by omega, j, by omega⟩
  have hle : max L (t - m) ⌈/⌉ L ≤ (t - k) ⌊/⌋ L + 1 := by
    rw [ceilDiv_le_iff_le_mul hL']
    have h1 := Nat.lt_mul_div_succ (t - k) hL'
    have h2 : (t - k) ⌊/⌋ L = (t - k) / L := rfl
    rw [h2]
    refine max_le (by nlinarith [Nat.zero_le ((t - k) / L)]) (by omega)
  rw [lagCount, key, card_image_of_injOn, Nat.card_Icc]
  · omega
  · intro a ha b hb hab
    simp only [coe_Icc, Set.mem_Icc, le_floorDiv_iff_mul_le hL', smul_eq_mul] at ha hb
    have h1 := ha.2
    have h2 := hb.2
    rw [mul_comm] at h1 h2
    exact Nat.eq_of_mul_eq_mul_right hL' (by simp only at hab; omega)

/-- With lag 1 and `thin = 1`, the weight is `min(1, (t - k) / (m - k + 1))` (Jacob, O'Leary and
Atchadé 2020, equation 2.1), here multiplied by `m - k + 1`. -/
theorem lagCount_lag_one {k m t : ℕ} (hkm : k ≤ m) (ht : k + 1 ≤ t) :
    lagCount (averagingTimes k m 1) 1 t = min (m - k + 1) (t - k) := by
  have : (averagingTimes k m 1).filter (fun l => l + 1 ≤ t ∧ 1 ∣ t - l) =
      Icc k (min m (t - 1)) := by
    ext l
    simp only [averagingTimes_one, mem_filter, mem_Icc, le_min_iff, one_dvd, and_true]
    omega
  rw [lagCount, this, Nat.card_Icc]
  omega

end Telescopic
