import Telescopic.Estimator.Weights
import Mathlib.Algebra.Module.BigOperators
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.Abel

/-!
# The stored signed measure integrates `h` to the average of the single-time estimators

A replicate stores the points `X l` for `l ∈ S` with weight `1 / |S|`, and for each time `t` from
the lag to the meeting the points `X t` and `Y (t - L)` with weights `c_t` and `-c_t`. It drops the
points with `c_t = 0`, which changes no sum. This file proves, for every pair of paths, that the
sum of `h` over these points is the average over `l ∈ S` of the estimators `H_l` that the
telescoping sum defines. No probability enters.

Code: `src/telescopic/engine.py`, `_Batch._record` and `_Batch._add`; `src/telescopic/measure.py`.
-/

namespace Telescopic

open Finset

variable {E F : Type*} [AddCommGroup F]

/-- The difference `Δ_t = h (X t) - h (Y (t - L))`. -/
def lagDiff (L : ℕ) (x y : ℕ → E) (h : E → F) (t : ℕ) : F :=
  h (x t) - h (y (t - L))

/-- The single-time estimator `H_l = h (X l) + ∑_{j ≥ 1} Δ_{l + j L}`, where the sum takes the
times `l + j L` before the meeting time `τ`. -/
def singleTime (L τ : ℕ) (x y : ℕ → E) (h : E → F) (l : ℕ) : F :=
  h (x l) + ∑ j ∈ (Icc 1 τ).filter (fun j => l + j * L < τ), lagDiff L x y h (l + j * L)

variable [Module ℝ F]

/-- The estimate of one replicate as the engine records it: `h` at the averaged states with weight
`1 / |S|`, and `Δ_t` with weight `c_t` for each time `t` with `L ≤ t < τ`. -/
noncomputable def estimate (S : Finset ℕ) (L τ : ℕ) (x y : ℕ → E) (h : E → F) : F :=
  ∑ l ∈ S, (S.card : ℝ)⁻¹ • h (x l) +
    ∑ t ∈ Ico L τ, ((lagCount S L t : ℝ) / S.card) • lagDiff L x y h t

/-- **The recorded estimate is the average of the single-time estimators.** This holds for every
pair of paths, every averaging set `S`, every lag `L ≥ 1` and every meeting time. -/
theorem estimate_eq_average (S : Finset ℕ) {L : ℕ} (hL : 1 ≤ L) (τ : ℕ) (x y : ℕ → E)
    (h : E → F) :
    estimate S L τ x y h = (S.card : ℝ)⁻¹ • ∑ l ∈ S, singleTime L τ x y h l := by
  have key : ∑ t ∈ Ico L τ, (lagCount S L t : ℝ) • lagDiff L x y h t =
      ∑ l ∈ S, ∑ j ∈ (Icc 1 τ).filter (fun j => l + j * L < τ), lagDiff L x y h (l + j * L) := by
    calc ∑ t ∈ Ico L τ, (lagCount S L t : ℝ) • lagDiff L x y h t
        = ∑ t ∈ Ico L τ, ∑ l ∈ S, if l + L ≤ t ∧ L ∣ t - l then lagDiff L x y h t else 0 := by
          refine sum_congr rfl fun t _ => ?_
          rw [← sum_filter, sum_const, lagCount, Nat.cast_smul_eq_nsmul]
      _ = ∑ l ∈ S, ∑ t ∈ Ico L τ, if l + L ≤ t ∧ L ∣ t - l then lagDiff L x y h t else 0 :=
          sum_comm
      _ = _ := by
          refine sum_congr rfl fun l _ => ?_
          rw [← sum_filter]
          refine (sum_bij (fun j _ => l + j * L) ?_ ?_ ?_ ?_).symm
          · intro j hj
            simp only [mem_filter, mem_Icc, mem_Ico] at hj ⊢
            have : 1 * L ≤ j * L := Nat.mul_le_mul_right L hj.1.1
            exact ⟨⟨by omega, hj.2⟩, by omega, by simp⟩
          · intro a _ b _ hab
            exact injective_add_mul l hL hab
          · intro t ht
            simp only [mem_filter, mem_Ico] at ht
            obtain ⟨⟨h1, h2⟩, h3, j, hj⟩ := ht
            rw [mul_comm] at hj
            have hj1 : 1 ≤ j := by
              rcases Nat.eq_zero_or_pos j with rfl | h0
              · omega
              · exact h0
            have hj2 : j * 1 ≤ j * L := Nat.mul_le_mul_left j hL
            refine ⟨j, ?_, by omega⟩
            simp only [mem_filter, mem_Icc]
            omega
          · intro j _; rfl
  simp only [estimate, singleTime, sum_add_distrib, div_eq_inv_mul, mul_smul]
  rw [← smul_sum, ← smul_sum, key, smul_add]

/-- The weights of a replicate's signed measure sum to 1: the estimate of a constant is that
constant. -/
theorem estimate_const {S : Finset ℕ} (hS : S.Nonempty) (L τ : ℕ) (x y : ℕ → E) (c : F) :
    estimate S L τ x y (fun _ => c) = c := by
  have : (S.card : ℝ) ≠ 0 := by simpa using hS.ne_empty
  simp [estimate, lagDiff, ← Nat.cast_smul_eq_nsmul ℝ, smul_smul, this]

/-- The estimate is linear in the test function, so one stored signed measure serves every `h`. -/
theorem estimate_add_smul (S : Finset ℕ) (L τ : ℕ) (x y : ℕ → E) (a : ℝ) (g h : E → F) :
    estimate S L τ x y (fun z => a • g z + h z) =
      a • estimate S L τ x y g + estimate S L τ x y h := by
  have h1 : ∀ t, lagDiff L x y (fun z => a • g z + h z) t =
      a • lagDiff L x y g t + lagDiff L x y h t := fun t => by
    simp only [lagDiff, smul_sub]; abel
  simp only [estimate, h1, smul_add, sum_add_distrib, smul_sum, smul_comm _ a]
  abel

/-- The cost that `Replicates.cost` reports, `max(τ, m) + τ - L`, is the count in Theory:
`L` single steps, `τ - L` coupled steps that count twice, and `max(0, m - τ)` single steps. -/
theorem cost_eq {L τ m : ℕ} (h : L ≤ τ) : τ + max τ m - L = L + 2 * (τ - L) + (m - τ) := by
  omega

end Telescopic
