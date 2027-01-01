import Telescopic.Convergence.Summary
import Telescopic.Errors.Quantile

/-!
# The quantiles of a run are consistent

This file lists the atoms that the engine stores for one replicate, and shows that their signed
measure integrates every function to the estimate of that function. It then applies the results on
quantiles to independent replicates. The reported `β`-quantile converges to that of the target with
probability 1 if the target has one `β`-quantile with `0 < β < 1`, the law of the chain converges to
the target, the pair meets, and the meeting time has a finite mean. The function `h` only has to be
measurable, since the indicator of `h ≤ t` is bounded.

The state of the chain is the position, and the run has no cap `max_iter`. With `keep`, the
replicates here are the kept ones. The file gives no rate of convergence.

Code: `src/telescopic/engine.py`, `_Batch._record`; `Result.quantile` in
`src/telescopic/results.py`; `docs/theory.md` (Estimates from many replicates).
-/

namespace Telescopic

open MeasureTheory ProbabilityTheory Filter Set
open scoped ENNReal Topology

section Atoms

variable {E : Type*}

/-- The atoms of one replicate with meeting time `τ`. The first kind is one atom for each averaged
time `l ∈ S`. The second and the third kind are one atom each for every time `t` with `L ≤ t < τ`
whose weight `c_t` is positive. The engine stores no atoms for times with `c_t = 0`. -/
def atomIndex (S : Finset ℕ) (L τ : ℕ) : Finset (ℕ ⊕ ℕ ⊕ ℕ) :=
  S.disjSum (((Finset.Ico L τ).filter fun t => 0 < lagCount S L t).disjSum
    ((Finset.Ico L τ).filter fun t => 0 < lagCount S L t))

/-- The values of the atoms: `h (X l)`, `h (X t)` and `h (Y (t - L))`. With `h` a coordinate, these
are the values that `Result.quantile` sorts. -/
def atomValue (L : ℕ) (x y : ℕ → E) (h : E → ℝ) : ℕ ⊕ ℕ ⊕ ℕ → ℝ
  | .inl l => h (x l)
  | .inr (.inl t) => h (x t)
  | .inr (.inr t) => h (y (t - L))

/-- The weights of the atoms: `1 / |S|` for `X l`, `c_t` for `X t`, and `-c_t` for `Y (t - L)`. -/
noncomputable def atomWeight (S : Finset ℕ) (L : ℕ) : ℕ ⊕ ℕ ⊕ ℕ → ℝ
  | .inl _ => (S.card : ℝ)⁻¹
  | .inr (.inl t) => (lagCount S L t : ℝ) / S.card
  | .inr (.inr t) => -((lagCount S L t : ℝ) / S.card)

/-- **The atoms give the estimate.** For every function `g` on the line, the sum of `g` over the
values of the atoms, with their weights, is the estimate of `g ∘ h` from the replicate. -/
theorem sum_atoms (S : Finset ℕ) (L τ : ℕ) (x y : ℕ → E) (h : E → ℝ) (g : ℝ → ℝ) :
    ∑ i ∈ atomIndex S L τ, atomWeight S L i * g (atomValue L x y h i) =
      estimate S L τ x y fun z => g (h z) := by
  have hdrop : ∀ f : ℕ → ℝ, ∑ t ∈ Finset.Ico L τ with 0 < lagCount S L t,
      (lagCount S L t : ℝ) / S.card * f t =
        ∑ t ∈ Finset.Ico L τ, (lagCount S L t : ℝ) / S.card * f t := fun f => by
    refine Finset.sum_filter_of_ne fun t _ ht => Nat.pos_of_ne_zero fun h0 => ht ?_
    simp [h0]
  simp only [atomIndex, Finset.sum_disjSum, atomWeight, atomValue, estimate, smul_eq_mul, lagDiff,
    neg_mul, Finset.sum_neg_distrib, mul_sub, Finset.sum_sub_distrib]
  rw [hdrop, hdrop]
  ring

theorem signedCdf_atoms (S : Finset ℕ) (L τ : ℕ) (x y : ℕ → E) (h : E → ℝ) (t : ℝ) :
    signedCdf (atomIndex S L τ) (atomValue L x y h) (atomWeight S L) t =
      estimate S L τ x y fun z => (Iic t).indicator 1 (h z) := by
  rw [← sum_atoms, signedCdf, Finset.sum_filter]
  refine Finset.sum_congr rfl fun i _ => ?_
  by_cases hi : atomValue L x y h i ≤ t <;> simp [hi]

/-- The weights of the atoms of one replicate sum to 1. So do the pooled weights of `R ≥ 1`
replicates divided by `R`, and `isLeast_weightedQuantile` applies. -/
theorem sum_atomWeight {S : Finset ℕ} (hS : S.Nonempty) (L τ : ℕ) :
    ∑ i ∈ atomIndex S L τ, atomWeight S L i = 1 := by
  have h := sum_atoms S L τ (fun _ => ()) (fun _ => ()) (fun _ => 0) fun _ => 1
  rw [estimate_const hS] at h
  simpa using h

/-- The total absolute weight of one replicate is at most `1 + 2 τ`. -/
theorem sum_abs_atomWeight_le (S : Finset ℕ) (L τ : ℕ) :
    ∑ i ∈ atomIndex S L τ, |atomWeight S L i| ≤ 1 + 2 * τ := by
  have h1 : ∑ l ∈ S, |(S.card : ℝ)⁻¹| ≤ 1 := by
    rw [Finset.sum_const, nsmul_eq_mul, abs_of_nonneg (by positivity)]
    exact mul_inv_le_one
  have hc : ∀ t, |(lagCount S L t : ℝ) / S.card| ≤ 1 := fun t => by
    rw [abs_of_nonneg (by positivity)]
    exact div_le_one_of_le₀ (by exact_mod_cast Finset.card_filter_le _ _) (by positivity)
  have h2 : ∑ t ∈ Finset.Ico L τ with 0 < lagCount S L t, |(lagCount S L t : ℝ) / S.card| ≤ τ := by
    refine (Finset.sum_le_card_nsmul _ _ 1 fun t _ => hc t).trans ?_
    rw [nsmul_eq_mul, mul_one]
    exact_mod_cast (Finset.card_filter_le _ _).trans (by simp)
  simp only [atomIndex, Finset.sum_disjSum, atomWeight, abs_neg]
  linarith

end Atoms

section Run

variable {E : Type*}

/-- The meeting time of a pair of paths, as a natural number. It is 0 for a pair that never meets,
an event of probability 0 in the theorems below. -/
noncomputable def pathTime (L : ℕ) (p : ℕ → E × E) : ℕ :=
  (meetingTime L (fun t (p : ℕ → E × E) => p t) p).toNat

/-- The `β`-quantile of `h` that `Result.quantile` reports from the first `R` replicates, where
`W r t` is the pair of replicate `r` at time `t`. -/
noncomputable def runQuantile {Ω : Type*} (S : Finset ℕ) (L : ℕ) (h : E → ℝ) (β : ℝ)
    (W : ℕ → ℕ → Ω → E × E) (R : ℕ) (ω : Ω) : ℝ :=
  pooledQuantile (fun p : ℕ → E × E => atomIndex S L (pathTime L p))
    (fun p => atomValue L (fun t => (p t).1) (fun t => (p (t + L)).2) h)
    (fun _ => atomWeight S L) β (fun r t => W r t ω) R

variable [MeasurableSpace E] {L : ℕ}

theorem measurable_pathTime [MeasurableEq E] : Measurable (pathTime (E := E) L) := by
  -- measurability does not depend on the law, so the zero measure serves
  have h0 : IsReplicate (0 : Kernel E E) 0 0 L (0 : Measure (ℕ → E × E)) fun t p => p t :=
    ⟨fun t => measurable_pi_apply t, by simp, by simp, fun t => by simp⟩
  exact (Measurable.of_discrete (f := ENat.toNat)).comp h0.measurable_meetingTime

theorem integrable_pathTime [MeasurableEq E] {ν : Measure (ℕ → E × E)}
    (htail : ∑' t : ℕ, ν {p | (t : ℕ∞) < meetingTime L (fun t (p : ℕ → E × E) => p t) p} ≠ ∞) :
    Integrable (fun p => (pathTime L p : ℝ)) ν := by
  have hm : Measurable fun p : ℕ → E × E => (pathTime L p : ℝ) :=
    measurable_from_top.comp measurable_pathTime
  refine ⟨hm.aestronglyMeasurable, ?_⟩
  rw [hasFiniteIntegral_iff_ofReal (ae_of_all _ fun p => Nat.cast_nonneg _)]
  have h := lintegral_sum_range ν (measurable_pathTime (L := L)) fun _ => 1
  simp only [Finset.sum_const, Finset.card_range, nsmul_eq_mul, mul_one, one_mul] at h
  simp only [ENNReal.ofReal_natCast, h]
  exact (_root_.tsum_le_tsum fun t => measure_mono fun p hp =>
    (Nat.cast_lt.2 hp).trans_le (ENat.natCast_toNat_le_self _)).trans_lt htail.lt_top

variable [MeasurableEq E] {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} {P : Kernel E E}
  [IsMarkovKernel P] {π₀ π : Measure E} [IsProbabilityMeasure π₀] [IsProbabilityMeasure π]
  {ν : Measure (ℕ → E × E)} [IsProbabilityMeasure ν] {W : ℕ → ℕ → Ω → E × E}

/-- **The quantiles of a run approach those of the target.** The assumptions are:

* the pairs of paths of the replicates are pairwise independent, and each has the law `ν`,
* `RunConverges` holds for the law `ν`, so the law of the chain converges to the target `π` in total
  variation and the pair meets with probability 1 (`Convergence/Summary.lean` derives this for each
  kernel),
* the sum over `t` of `ℙ(τ > t)`, which is the mean of the meeting time, is finite,
* `S` is nonempty and `h` is measurable,
* the distribution function of `h` under `π` is below `β` to the left of `q₁` and above `β` to the
  right of `q₂`.

Then, with probability 1, for every `ε > 0` the reported `β`-quantile of `h` from the first `R`
replicates lies in `(q₁ - ε, q₂ + ε]` for all large `R`. -/
theorem ae_eventually_runQuantile_mem {S : Finset ℕ} (hS : S.Nonempty) {h : E → ℝ}
    (hh : Measurable h) (hindep : Pairwise fun i j =>
      IndepFun (fun ω t => W i t ω) (fun ω t => W j t ω) μ)
    (hlaw : ∀ r, MeasurePreserving (fun ω t => W r t ω) μ ν)
    (hrun : RunConverges P π₀ π L ν fun t p => p t)
    (htail : ∑' t : ℕ, ν {p | (t : ℕ∞) < meetingTime L (fun t (p : ℕ → E × E) => p t) p} ≠ ∞)
    {β q₁ q₂ : ℝ} (hlt : ∀ t < q₁, cdf (π.map h) t < β) (hgt : ∀ t > q₂, β < cdf (π.map h) t) :
    ∀ᵐ ω ∂μ, ∀ ε > 0, ∀ᶠ R in atTop,
      runQuantile S L h β W R ω ∈ Ioc (q₁ - ε) (q₂ + ε) := by
  have : IsProbabilityMeasure (π.map h) :=
    (Measure.isProbabilityMeasure_map_iff hh.aemeasurable).2 inferInstance
  refine ae_eventually_pooledQuantile_mem (π := π.map h) (ξ := fun r ω t => W r t ω)
    (s := fun p : ℕ → E × E => atomIndex S L (pathTime L p))
    (x := fun p => atomValue L (fun t => (p t).1) (fun t => (p (t + L)).2) h)
    (w := fun _ => atomWeight S L) (fun i => ?_) (fun i => ?_)
    (fun _ => measurable_const) hindep (fun r => ?_) ?_ (fun t => ?_) hlt hgt
  · exact measurable_pathTime (.of_discrete (s := {n | i ∈ atomIndex S L n}))
  · rcases i with l | t | t <;> simp only [atomValue] <;> fun_prop
  · exact ⟨(hlaw r).measurable.aemeasurable, (hlaw 0).measurable.aemeasurable,
      (hlaw r).map_eq.trans (hlaw 0).map_eq.symm⟩
  · have hm : Measurable fun p : ℕ → E × E =>
        ∑ i ∈ atomIndex S L (pathTime L p), |atomWeight S L i| :=
      (measurable_from_top (f := fun n => ∑ i ∈ atomIndex S L n, |atomWeight S L i|)).comp
        measurable_pathTime
    refine (hlaw 0).integrable_comp_of_integrable
      (g := fun p => ∑ i ∈ atomIndex S L (pathTime L p), |atomWeight S L i|) ?_
    refine Integrable.mono'
      ((integrable_const (1 : ℝ)).add ((integrable_pathTime htail).const_mul 2))
      hm.aestronglyMeasurable (ae_of_all _ fun p => ?_)
    rw [Real.norm_of_nonneg (Finset.sum_nonneg fun _ _ => abs_nonneg _)]
    exact sum_abs_atomWeight_le S L _
  · have hest := hrun.estimate_bounded hS (h := fun z => (Iic t).indicator 1 (h z))
      ((measurable_one.indicator measurableSet_Iic).comp hh) (C := 1)
      (fun z => by by_cases hz : h z ≤ t <;> simp [hz]) le_rfl ENNReal.one_ne_top
      (by simpa using htail)
    have hint := integral_comp_measurePreserving (hlaw 0) hest.1.aestronglyMeasurable
    simp_rw [signedCdf_atoms]
    refine hint.trans (hest.2.trans ?_)
    rw [cdf_eq_real, map_measureReal_apply hh measurableSet_Iic,
      ← integral_indicator_one (hh measurableSet_Iic)]
    rfl

/-- **The quantiles of a run are consistent.** Under the assumptions of
`ae_eventually_runQuantile_mem`, let the distribution function of `h` under the target be below `β`
to the left of `q` and above `β` to the right of `q`. Then, with probability 1, the reported
`β`-quantile of `h` from the first `R` replicates converges to `q` as `R → ∞`. At `q` itself the law
of `h` may have an atom. -/
theorem ae_tendsto_runQuantile {S : Finset ℕ} (hS : S.Nonempty) {h : E → ℝ}
    (hh : Measurable h) (hindep : Pairwise fun i j =>
      IndepFun (fun ω t => W i t ω) (fun ω t => W j t ω) μ)
    (hlaw : ∀ r, MeasurePreserving (fun ω t => W r t ω) μ ν)
    (hrun : RunConverges P π₀ π L ν fun t p => p t)
    (htail : ∑' t : ℕ, ν {p | (t : ℕ∞) < meetingTime L (fun t (p : ℕ → E × E) => p t) p} ≠ ∞)
    {β q : ℝ} (hlt : ∀ t < q, cdf (π.map h) t < β) (hgt : ∀ t > q, β < cdf (π.map h) t) :
    ∀ᵐ ω ∂μ, Tendsto (fun R => runQuantile S L h β W R ω) atTop (𝓝 q) := by
  filter_upwards [ae_eventually_runQuantile_mem hS hh hindep hlaw hrun htail hlt hgt] with ω hω
  exact tendsto_of_eventually_mem_Ioc hω

end Run

end Telescopic
