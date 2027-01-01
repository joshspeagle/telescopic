import Telescopic.Errors.Isotonic
import Telescopic.Errors.Uniform

/-!
# The reported quantiles are consistent

Telescopic pools the atoms of all `R` replicates with their weights divided by `R`. It merges equal
values, projects the cumulative weights onto non-decreasing sequences, and clips them to `[0, 1]`.
The `β`-quantile is the smallest value whose clipped weight is at least `β`.

This file defines that number and proves that it converges to the `β`-quantile of the target with
probability 1 as `R → ∞`. The distribution function of the target has to be below `β` to the left of
one point and above `β` to the right of it. It may jump at that point, and may have jumps elsewhere.
For `0 < β < 1`, a target without this condition has an interval of `β`-quantiles. The reported
number approaches that interval, and the file does not show that it converges. The condition cannot
hold at `β = 0` and `β = 1`, which the code also accepts.

The file proves nothing about bias or the rate of convergence. It works with real numbers, so it
leaves out the rounding of the sums. `QuantileRun.lean` applies the result to replicates of the
package.

Code: `weighted_quantile` in `src/telescopic/estimators.py`, `Result.quantile` in
`src/telescopic/results.py`.
-/

namespace Telescopic

open MeasureTheory ProbabilityTheory Filter Set
open scoped Topology

variable {ι : Type*}

/-- The weight of the distinct value `v` after the atoms with equal values are merged. It is the
entry for `v` of the array `mass` in `weighted_quantile`. The distinct values are the elements of
`s.image x`, in the order of the real numbers. -/
noncomputable def mergedWeight (s : Finset ι) (x w : ι → ℝ) (v : s.image x) : ℝ :=
  ∑ i ∈ s with x i = v, w i

/-- The cumulative weight at the distinct value `u`, the sum of the merged weights of all distinct
values up to `u`. It is the entry for `u` of the array `np.cumsum(mass)`. -/
noncomputable def cumulativeWeight (s : Finset ι) (x w : ι → ℝ) (u : s.image x) : ℝ :=
  ∑ v with v ≤ u, mergedWeight s x w v

/-- The `β`-quantile of the signed measure with the atoms `x i` and the weights `w i` for `i ∈ s`,
as `weighted_quantile` computes it. It is the smallest distinct value `u` at which the cumulative
weights, after isotonic regression and clipping to `[0, 1]`, are at least `β`. If there is no such
value, it is the largest distinct value. The code refuses an empty set of atoms, for which the
number here is 0. -/
noncomputable def weightedQuantile (s : Finset ι) (x w : ι → ℝ) (β : ℝ) : ℝ :=
  sInf {u | ∃ hu : u ∈ s.image x, β ≤ clippedRegression (cumulativeWeight s x w) ⟨u, hu⟩ ∨
    ∀ v ∈ s.image x, v ≤ u}

section Deterministic

variable {s : Finset ι} {x w : ι → ℝ} {β : ℝ}

theorem cumulativeWeight_eq (u : s.image x) : cumulativeWeight s x w u = signedCdf s x w u := by
  classical
  have hmaps : ∀ i ∈ s.filter (fun i => x i ≤ u), x i ∈ (s.image x).filter (· ≤ (u : ℝ)) :=
    fun i hi => by
      rw [Finset.mem_filter] at hi ⊢
      exact ⟨Finset.mem_image_of_mem _ hi.1, hi.2⟩
  rw [signedCdf, ← Finset.sum_fiberwise_of_maps_to hmaps, cumulativeWeight]
  refine Finset.sum_bij (fun v _ => (v : ℝ)) (fun v hv => ?_) (fun _ _ _ _ h => Subtype.ext h)
    (fun v hv => ?_) fun v hv => ?_
  · simpa [Finset.mem_filter, v.property] using hv
  · rw [Finset.mem_filter] at hv
    exact ⟨⟨v, hv.1⟩, Finset.mem_filter.2 ⟨Finset.mem_univ _, hv.2⟩, rfl⟩
  · rw [mergedWeight, Finset.filter_filter]
    have hv' : (v : ℝ) ≤ u := by simpa using hv
    refine Finset.sum_congr (Finset.filter_congr fun i _ => ?_) fun _ _ => rfl
    exact ⟨fun h => ⟨h ▸ hv', h⟩, fun h => h.2⟩

theorem weightedQuantile_mem (hs : s.Nonempty) : weightedQuantile s x w β ∈
    {u | ∃ hu : u ∈ s.image x, β ≤ clippedRegression (cumulativeWeight s x w) ⟨u, hu⟩ ∨
      ∀ v ∈ s.image x, v ≤ u} := by
  refine Set.Nonempty.csInf_mem ?_ ((s.image x).finite_toSet.subset fun u hu => hu.1)
  have hne := hs.image x
  exact ⟨_, (s.image x).max'_mem hne, .inr fun v hv => Finset.le_max' _ v hv⟩

theorem weightedQuantile_le {u : ℝ} (hu : u ∈ s.image x)
    (h : β ≤ clippedRegression (cumulativeWeight s x w) ⟨u, hu⟩) :
    weightedQuantile s x w β ≤ u := by
  refine csInf_le ((s.image x).finite_toSet.bddBelow.mono ?_) ⟨hu, .inl h⟩
  exact fun _ h => h.1

/-- **Some value always qualifies.** If the weights sum to 1 and `β ≤ 1`, the reported quantile is
the smallest distinct value whose clipped cumulative weight is at least `β`. The last clipped weight
is 1, so the code never has to fall back on the largest value in exact arithmetic. -/
theorem isLeast_weightedQuantile (hw : ∑ i ∈ s, w i = 1) (hβ : β ≤ 1) :
    IsLeast {u | ∃ hu : u ∈ s.image x, β ≤ clippedRegression (cumulativeWeight s x w) ⟨u, hu⟩}
      (weightedQuantile s x w β) := by
  have hs : s.Nonempty := Finset.nonempty_of_ne_empty fun h => by simp [h] at hw
  refine ⟨?_, fun u ⟨hu, h⟩ => weightedQuantile_le hu h⟩
  obtain ⟨hu, h | hlast⟩ := weightedQuantile_mem (x := x) (w := w) (β := β) hs
  · exact ⟨hu, h⟩
  refine ⟨hu, ?_⟩
  have h1 := (isIsotonicRegression (cumulativeWeight s x w)).le_last
    (a := ⟨_, hu⟩) fun v => hlast v v.property
  rw [cumulativeWeight_eq, signedCdf, Finset.filter_true_of_mem fun i hi =>
    hlast _ (Finset.mem_image_of_mem x hi), hw] at h1
  rw [clippedRegression, min_eq_left h1]
  exact hβ.trans (le_max_right _ _)

/-- **The error of a quantile.** Let `F` be non-decreasing with values in `[0, 1]`, and let the
distribution function of the atoms be within `δ` of `F` at every point. If `F a + δ < β` and
`β + 3 δ ≤ F b`, the reported `β`-quantile lies in `(a, b]`. The weights need not sum to 1.

Proof: the clipped weights are within `δ` of `F`. So no value up to `a` qualifies. The largest atom
up to `b` has the same cumulative weight as `b` itself, so it qualifies. -/
theorem weightedQuantile_mem_Ioc {F : ℝ → ℝ} (hF : Monotone F) (h0 : ∀ t, 0 ≤ F t)
    (h1 : ∀ t, F t ≤ 1) {δ a b : ℝ} (hδ : ∀ t, |signedCdf s x w t - F t| ≤ δ)
    (ha : F a + δ < β) (hb : β + 3 * δ ≤ F b) : weightedQuantile s x w β ∈ Ioc a b := by
  have hδ0 : 0 ≤ δ := (abs_nonneg _).trans (hδ a)
  have hclip : ∀ u : s.image x, |clippedRegression (cumulativeWeight s x w) u - F u| ≤ δ :=
    abs_clippedRegression_sub_le (F := fun u : s.image x => F u) (fun _ _ h => hF h)
      (fun _ => h0 _) (fun _ => h1 _) fun u => by rw [cumulativeWeight_eq]; exact hδ u
  -- there is an atom up to `b`, and the largest one qualifies
  have hne : ((s.image x).filter (· ≤ b)).Nonempty := by
    by_contra hcon
    rw [Finset.not_nonempty_iff_eq_empty, Finset.filter_eq_empty_iff] at hcon
    have hzero : signedCdf s x w b = 0 := by
      rw [signedCdf, Finset.filter_false_of_mem fun i hi =>
        hcon (Finset.mem_image_of_mem x hi), Finset.sum_empty]
    have := abs_le.1 (hδ b)
    linarith [h0 a]
  obtain ⟨hu, hub⟩ := Finset.mem_filter.1 (Finset.max'_mem _ hne)
  set u := ((s.image x).filter (· ≤ b)).max' hne
  have hsame : signedCdf s x w u = signedCdf s x w b := by
    refine Finset.sum_congr (Finset.filter_congr fun i hi => ?_) fun _ _ => rfl
    exact ⟨fun h => h.trans hub, fun h => Finset.le_max' _ _
      (Finset.mem_filter.2 ⟨Finset.mem_image_of_mem x hi, h⟩)⟩
  have hqual : β ≤ clippedRegression (cumulativeWeight s x w) ⟨u, hu⟩ := by
    have h2 := abs_le.1 (hδ b)
    have h3 := abs_le.1 (hδ u)
    have h4 := abs_le.1 (hclip ⟨u, hu⟩)
    linarith
  have hs : s.Nonempty := Finset.image_nonempty.1 ⟨u, hu⟩
  constructor
  · obtain ⟨hv, hv'⟩ := weightedQuantile_mem (x := x) (w := w) (β := β) hs
    have hv'' : β ≤ clippedRegression (cumulativeWeight s x w) ⟨_, hv⟩ :=
      hv'.elim id fun h => hqual.trans (monotone_clippedRegression _ (h u hu))
    by_contra! hle
    have h2 := abs_le.1 (hclip ⟨_, hv⟩)
    linarith [hF hle]
  · exact (weightedQuantile_le hu hqual).trans hub

end Deterministic

/-- **Uniform convergence gives convergence of the quantiles.** Let `F` be non-decreasing with
values in `[0, 1]`, below `β` to the left of `q₁` and above `β` to the right of `q₂`. Let the
distribution functions of a sequence of signed measures with finitely many atoms converge to `F`
uniformly. Then for every `ε > 0` the reported `β`-quantiles lie in `(q₁ - ε, q₂ + ε]` from some
index on. -/
theorem eventually_weightedQuantile_mem {s : ℕ → Finset ι} {x w : ℕ → ι → ℝ} {F : ℝ → ℝ}
    (hF : Monotone F) (h0 : ∀ t, 0 ≤ F t) (h1 : ∀ t, F t ≤ 1)
    (hlim : TendstoUniformly (fun n => signedCdf (s n) (x n) (w n)) F atTop) {β q₁ q₂ : ℝ}
    (hlt : ∀ t < q₁, F t < β) (hgt : ∀ t > q₂, β < F t) {ε : ℝ} (hε : 0 < ε) :
    ∀ᶠ n in atTop, weightedQuantile (s n) (x n) (w n) β ∈ Ioc (q₁ - ε) (q₂ + ε) := by
  have ha := hlt (q₁ - ε) (by linarith)
  have hb := hgt (q₂ + ε) (by linarith)
  have hδ : 0 < min ((β - F (q₁ - ε)) / 2) ((F (q₂ + ε) - β) / 3) :=
    lt_min (by linarith) (by linarith)
  filter_upwards [Metric.tendstoUniformly_iff.1 hlim _ hδ] with n hn
  refine weightedQuantile_mem_Ioc hF h0 h1
    (fun t => by rw [← Real.dist_eq, dist_comm]; exact (hn t).le) ?_ ?_
  · linarith [min_le_left ((β - F (q₁ - ε)) / 2) ((F (q₂ + ε) - β) / 3)]
  · linarith [min_le_right ((β - F (q₁ - ε)) / 2) ((F (q₂ + ε) - β) / 3)]

theorem tendsto_of_eventually_mem_Ioc {u : ℕ → ℝ} {q : ℝ}
    (h : ∀ ε > 0, ∀ᶠ n in atTop, u n ∈ Ioc (q - ε) (q + ε)) : Tendsto u atTop (𝓝 q) := by
  refine Metric.tendsto_nhds.2 fun ε hε => (h (ε / 2) (by linarith)).mono fun n hn => ?_
  rw [Real.dist_eq, abs_lt]
  constructor <;> linarith [hn.1, hn.2]

section Pooled

variable {S Ω : Type*}

/-- The `β`-quantile that `Result.quantile` reports for the first `R` of the replicates
`ξ 0, ξ 1, ...`. Replicate `r` has the atoms `i ∈ s (ξ r)` with values `x (ξ r) i` and weights
`w (ξ r) i`. All atoms are pooled, with their weights divided by `R`. -/
noncomputable def pooledQuantile (s : S → Finset ι) (x w : S → ι → ℝ) (β : ℝ) (ξ : ℕ → S)
    (R : ℕ) : ℝ :=
  weightedQuantile ((Finset.range R).sigma fun r => s (ξ r))
    (fun p : (_ : ℕ) × ι => x (ξ p.1) p.2) (fun p => w (ξ p.1) p.2 / R) β

theorem signedCdf_pooled (s : S → Finset ι) (x w : S → ι → ℝ) (ξ : ℕ → S) (R : ℕ) (t : ℝ) :
    signedCdf ((Finset.range R).sigma fun r => s (ξ r))
      (fun p : (_ : ℕ) × ι => x (ξ p.1) p.2) (fun p => w (ξ p.1) p.2 / R) t =
      (∑ r ∈ Finset.range R, signedCdf (s (ξ r)) (x (ξ r)) (w (ξ r)) t) / R := by
  simp only [signedCdf, Finset.sum_filter, Finset.sum_sigma, Finset.sum_div, ite_div, zero_div]

variable [MeasurableSpace Ω] [MeasurableSpace S] {μ : Measure Ω} [Countable ι]
  {s : S → Finset ι} {x w : S → ι → ℝ} {ξ : ℕ → Ω → S} {π : Measure ℝ}

/-- **The reported quantile approaches the quantiles of the target.** Let the replicates satisfy the
conditions of `ae_tendstoUniformly_signedCdf`, where the mean of the distribution function of one
replicate is that of `π`. Let the distribution function of `π` be below `β` to the left of `q₁`
and above `β` to the right of `q₂`. Then, with probability 1, for every `ε > 0` the reported
`β`-quantile of the first `R` replicates lies in `(q₁ - ε, q₂ + ε]` for all large `R`. -/
theorem ae_eventually_pooledQuantile_mem (hs : ∀ i, MeasurableSet {a | i ∈ s a})
    (hx : ∀ i, Measurable fun a => x a i) (hw : ∀ i, Measurable fun a => w a i)
    (hindep : Pairwise fun i j => IndepFun (ξ i) (ξ j) μ)
    (hident : ∀ r, IdentDistrib (ξ r) (ξ 0) μ μ)
    (hV : Integrable (fun ω => ∑ i ∈ s (ξ 0 ω), |w (ξ 0 ω) i|) μ)
    (hF : ∀ t, ∫ ω, signedCdf (s (ξ 0 ω)) (x (ξ 0 ω)) (w (ξ 0 ω)) t ∂μ = cdf π t) {β q₁ q₂ : ℝ}
    (hlt : ∀ t < q₁, cdf π t < β) (hgt : ∀ t > q₂, β < cdf π t) :
    ∀ᵐ ω ∂μ, ∀ ε > 0, ∀ᶠ R in atTop,
      pooledQuantile s x w β (fun r => ξ r ω) R ∈ Ioc (q₁ - ε) (q₂ + ε) := by
  filter_upwards [ae_tendstoUniformly_signedCdf hs hx hw hindep hident hV hF] with ω hω ε hε
  exact eventually_weightedQuantile_mem (monotone_cdf π) (cdf_nonneg π) (cdf_le_one π)
    (by simpa only [← signedCdf_pooled] using hω) hlt hgt hε

/-- **The reported quantile is consistent.** Let the replicates satisfy the conditions of
`ae_tendstoUniformly_signedCdf`, where the mean of the distribution function of one replicate is
that of `π`. Let the distribution function of `π` be below `β` to the left of `q` and above `β` to
the right of `q`. Nothing is asked at `q` itself, where `π` may have an atom. Then, with
probability 1, the reported `β`-quantile of the first `R` replicates converges to `q` as
`R → ∞`. -/
theorem ae_tendsto_pooledQuantile (hs : ∀ i, MeasurableSet {a | i ∈ s a})
    (hx : ∀ i, Measurable fun a => x a i) (hw : ∀ i, Measurable fun a => w a i)
    (hindep : Pairwise fun i j => IndepFun (ξ i) (ξ j) μ)
    (hident : ∀ r, IdentDistrib (ξ r) (ξ 0) μ μ)
    (hV : Integrable (fun ω => ∑ i ∈ s (ξ 0 ω), |w (ξ 0 ω) i|) μ)
    (hF : ∀ t, ∫ ω, signedCdf (s (ξ 0 ω)) (x (ξ 0 ω)) (w (ξ 0 ω)) t ∂μ = cdf π t) {β q : ℝ}
    (hlt : ∀ t < q, cdf π t < β) (hgt : ∀ t > q, β < cdf π t) :
    ∀ᵐ ω ∂μ, Tendsto (pooledQuantile s x w β fun r => ξ r ω) atTop (𝓝 q) := by
  filter_upwards [ae_eventually_pooledQuantile_mem hs hx hw hindep hident hV hF hlt hgt] with ω hω
  exact tendsto_of_eventually_mem_Ioc hω

end Pooled

end Telescopic
