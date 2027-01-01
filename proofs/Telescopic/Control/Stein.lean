import Telescopic.Control.Segment
import Telescopic.Convergence.Integral
import Mathlib.MeasureTheory.SpecificCodomains.Pi

/-!
# The Stein terms of the control variates

`u` is the position on the scale that the kernel runs on, `f` the density there and `G` the
reported gradient of `log f`. For a kernel that runs through a warp, `f` is the density that the
warp gives `u`. The package uses two Stein terms for each coordinate `j`: `G_j(u)` and
`u_j G_j(u) + 1`.

This file proves that they have mean 0 under `f`, first from a weak derivative and then from three
conditions on differences of `f` or `log f` that a program can compare with `G`. The last theorem
passes this on to `z_r`, the estimate that one replicate gives of the Stein terms.

`G` stands for the gradient that the user reports. Nothing here asks for `f` to be differentiable
at every point or for `G` to be a gradient other than through these conditions.

Code: `_stein_features` in `src/telescopic/warps/pullback.py`, `_stein_terms` in
`src/telescopic/control_variates.py`, `docs/theory.md` (Control variates).
-/

namespace Telescopic

open MeasureTheory ProbabilityTheory Filter
open scoped ENNReal RealInnerProductSpace Topology

variable {ι : Type*} [Fintype ι] {f : EuclideanSpace ℝ ι → ℝ}
  {G : EuclideanSpace ℝ ι → EuclideanSpace ℝ ι}

/-- The measure on `ℝ ^ ι` with the density `f`, where a negative value of `f` counts as 0. The
total mass need not be 1. -/
noncomputable def realDensity (f : EuclideanSpace ℝ ι → ℝ) : Measure (EuclideanSpace ℝ ι) :=
  volume.withDensity fun u => ENNReal.ofReal (f u)

/-- The Stein terms at `u` for the reported gradient `G`, in the order of the code: `G_j(u)` for
each coordinate `j`, then `u_j G_j(u) + 1` for each coordinate `j`. -/
def steinTerms (G : EuclideanSpace ℝ ι → EuclideanSpace ℝ ι) (u : EuclideanSpace ℝ ι) :
    ι ⊕ ι → ℝ :=
  Sum.elim (fun j => G u j) fun j => u j * G u j + 1

theorem integrable_realDensity_iff (hf : Integrable f) (hf0 : ∀ᵐ u, 0 ≤ f u)
    {h : EuclideanSpace ℝ ι → ℝ} :
    Integrable h (realDensity f) ↔ Integrable fun u => f u * h u := by
  rw [realDensity, integrable_withDensity_iff_integrable_smul₀' hf.1.aemeasurable.ennreal_ofReal
    (ae_of_all _ fun _ => ENNReal.ofReal_lt_top)]
  refine integrable_congr (hf0.mono fun u hu => ?_)
  simp [ENNReal.toReal_ofReal hu]

theorem integral_realDensity (hf : Integrable f) (hf0 : ∀ᵐ u, 0 ≤ f u)
    (h : EuclideanSpace ℝ ι → ℝ) : ∫ u, h u ∂realDensity f = ∫ u, f u * h u := by
  rw [realDensity, integral_withDensity_eq_integral_toReal_smul₀ hf.1.aemeasurable.ennreal_ofReal
    (ae_of_all _ fun _ => ENNReal.ofReal_lt_top)]
  refine integral_congr_ae (hf0.mono fun u hu => ?_)
  simp [ENNReal.toReal_ofReal hu]

theorem integrable_mul_of_steinTerms (hf : Integrable f) (hf0 : ∀ᵐ u, 0 ≤ f u)
    (hz : Integrable (steinTerms G) (realDensity f)) (j : ι) :
    (Integrable fun u => f u * G u j) ∧ Integrable fun u => u j * (f u * G u j) := by
  have h1 := (integrable_realDensity_iff hf hf0).1 (hz.eval (Sum.inl j))
  have h2 := (integrable_realDensity_iff hf hf0).1 (hz.eval (Sum.inr j))
  refine ⟨h1, (h2.sub hf).congr (ae_of_all _ fun u => ?_)⟩
  simp only [steinTerms, Pi.sub_apply, Sum.elim_inr]
  ring

variable [DecidableEq ι]

/-- **The Stein terms have mean 0.** Let `f` be integrable and nonnegative almost everywhere, let
the Stein terms be integrable under `f`, and let `f G_j` be the weak derivative of `f` along the
coordinate `j`, for every `j`. Then the integral of every Stein term against `f` is 0. The theorem
asks for no decay of `f` at infinity. It covers a density that is 0 outside a region if the
condition on the weak derivative holds across the edge of the region. -/
theorem integral_steinTerms (hf : Integrable f) (hf0 : ∀ᵐ u, 0 ≤ f u)
    (hD : ∀ j, IsWeakDeriv f (fun u => f u * G u j) (EuclideanSpace.single j 1))
    (hz : Integrable (steinTerms G) (realDensity f)) :
    ∫ u, steinTerms G u ∂realDensity f = 0 := by
  have hI := integrable_mul_of_steinTerms hf hf0 hz
  ext i
  rw [eval_integral hz.eval, integral_realDensity hf hf0]
  rcases i with j | j
  · simpa [steinTerms] using (hD j).integral_affine hf 0 1 (by simpa using (hI j).1)
  · rw [Pi.zero_apply, ← (hD j).integral_affine hf (EuclideanSpace.proj j) 0
      (by simpa using (hI j).2)]
    refine integral_congr_ae (ae_of_all _ fun u => ?_)
    simp [steinTerms]
    ring

theorem isWeakDeriv_of_axis {f' : EuclideanSpace ℝ ι → ℝ} {j : ι}
    (h : HasLineIntegral f f' (EuclideanSpace.single j 1)) (hf : Integrable f)
    (hf' : Integrable f') : IsWeakDeriv f f' (EuclideanSpace.single j 1) :=
  have hv : EuclideanSpace.single j (1 : ℝ) ≠ (0 : EuclideanSpace ℝ ι) := by simp
  h.isWeakDeriv hv hf hf'

/-- **From lines along the axes.** Let `f` be integrable and nonnegative almost everywhere, and let
the Stein terms be integrable under `f`. Suppose that for every coordinate `j` and almost every
point `u`, `f (u + b e_j) - f (u + a e_j) = ∫ s in a..b, f (u + s e_j) G_j(u + s e_j)` for all
`a < b`. This is absolute continuity along these lines with the derivative `f G_j`. It allows kinks
and excludes jumps. Then the integral of every Stein term against `f` is 0. -/
theorem integral_steinTerms_of_lines (hf : Integrable f) (hf0 : ∀ᵐ u, 0 ≤ f u)
    (h : ∀ j, ∀ᵐ u : EuclideanSpace ℝ ι, ∀ a b : ℝ, a < b →
      f (u + b • EuclideanSpace.single j 1) - f (u + a • EuclideanSpace.single j 1) =
        ∫ s in a..b, f (u + s • EuclideanSpace.single j 1) *
          G (u + s • EuclideanSpace.single j 1) j)
    (hz : Integrable (steinTerms G) (realDensity f)) :
    ∫ u, steinTerms G u ∂realDensity f = 0 :=
  integral_steinTerms hf hf0 (fun j => isWeakDeriv_of_axis (hasLineIntegral_of_forall
    (f' := fun u => f u * G u j) (h j)) hf (integrable_mul_of_steinTerms hf hf0 hz j).1) hz

/-- **From lines along the axes, for the log-density.** Let `f` be integrable and positive almost
everywhere, and let the Stein terms be integrable under `f`. Suppose that for every coordinate `j`,
almost every point `u` and almost every real `t`, the function `G_j(u + s e_j)` of `s` is
integrable from 0 to `t` with the integral `log f (u + t e_j) - log f u`. Then the integral of
every Stein term against `f` is 0. -/
theorem integral_steinTerms_of_log_lines (hf : Integrable f) (hpos : ∀ᵐ u, 0 < f u)
    (h : ∀ j, ∀ᵐ u : EuclideanSpace ℝ ι, ∀ᵐ t : ℝ,
      IntervalIntegrable (fun s : ℝ => G (u + s • EuclideanSpace.single j 1) j) volume 0 t ∧
      Real.log (f (u + t • EuclideanSpace.single j 1)) - Real.log (f u) =
        ∫ s in 0..t, G (u + s • EuclideanSpace.single j 1) j)
    (hz : Integrable (steinTerms G) (realDensity f)) :
    ∫ u, steinTerms G u ∂realDensity f = 0 :=
  have hf0 : ∀ᵐ u, 0 ≤ f u := hpos.mono fun _ => le_of_lt
  have hD : ∀ j, HasLineIntegral f (fun u => f u * G u j) (EuclideanSpace.single j 1) :=
    fun j => hasLineIntegral_of_log (g := fun u => G u j) hpos (h j)
  integral_steinTerms hf hf0 (fun j =>
    isWeakDeriv_of_axis (hD j) hf (integrable_mul_of_steinTerms hf hf0 hz j).1) hz

/-- `isWeakDeriv_of_segments` for the coordinates and for pairs of points drawn from a law `ν`. The
law must give a positive probability to every set of positive Lebesgue measure, as it does when the
two points are independent draws from densities that are positive everywhere. If a pair drawn from
`ν` passes the check of `SegmentIntegral` with probability 1, then `f G_j` is the weak derivative
of `f` along every coordinate `j`. The other conditions are that `f` is integrable and positive
almost everywhere and that the Stein terms are integrable under `f`. -/
theorem isWeakDeriv_of_segments_ae {ν : Measure (EuclideanSpace ℝ ι × EuclideanSpace ℝ ι)}
    (hν : volume ≪ ν) (hf : Integrable f) (hpos : ∀ᵐ u, 0 < f u)
    (h : ∀ᵐ p ∂ν, SegmentIntegral f G p.1 p.2)
    (hz : Integrable (steinTerms G) (realDensity f)) (j : ι) :
    IsWeakDeriv f (fun u => f u * G u j) (EuclideanSpace.single j 1) := by
  have hI := integrable_mul_of_steinTerms hf (hpos.mono fun _ => le_of_lt) hz
  have hG : Integrable fun u => f u • G u := by
    refine (integrable_finsetSum Finset.univ fun j _ =>
      (hI j).1.smul_const (EuclideanSpace.single j (1 : ℝ))).congr (ae_of_all _ fun u => ?_)
    ext i
    simp [Pi.single_apply]
  simpa [EuclideanSpace.inner_single_right] using
    isWeakDeriv_of_segments hpos (hν.ae_le h) hf hG (EuclideanSpace.single j 1)

omit [DecidableEq ι] in
/-- **From random segments.** Under the conditions of `isWeakDeriv_of_segments_ae` the integral of
every Stein term against `f` is 0. So if `f` and the Stein terms are integrable, `f` is positive
almost everywhere and the integral of one Stein term is not 0, a pair drawn from `ν` fails the
check of its segment with positive probability. -/
theorem integral_steinTerms_of_segments
    {ν : Measure (EuclideanSpace ℝ ι × EuclideanSpace ℝ ι)} (hν : volume ≪ ν)
    (hf : Integrable f) (hpos : ∀ᵐ u, 0 < f u) (h : ∀ᵐ p ∂ν, SegmentIntegral f G p.1 p.2)
    (hz : Integrable (steinTerms G) (realDensity f)) :
    ∫ u, steinTerms G u ∂realDensity f = 0 := by
  classical
  exact integral_steinTerms hf (hpos.mono fun _ => le_of_lt)
    (isWeakDeriv_of_segments_ae hν hf hpos h hz) hz

section Replicate

variable {Ω : Type*} [MeasurableSpace Ω] {π₀ : Measure (EuclideanSpace ℝ ι)}
  [IsProbabilityMeasure π₀] [IsProbabilityMeasure (realDensity f)] {L : ℕ} {μ : Measure Ω}
  {W : ℕ → Ω → EuclideanSpace ℝ ι × EuclideanSpace ℝ ι}

/-- **The Stein term `z_r` of a replicate has mean 0.** The conditions on the run are those of
`IsReplicate.memLp_and_integral_of_variation`: the coupling `Q` moves each chain by `P`, the law of
the chain converges to the normalized density `f` in total variation, the lag is `L ≥ 1`, and the
sum over `t` of `ℙ(τ > t) ^ (1 / q - 1 / p)` is finite. The condition on the test function falls on
the Stein terms: they have `p > q ≥ 1` moments under the target, and `p`-norms along the chain that
are at most a finite `M` at every time. It does not follow from the moments of the user's `h`. Last,
`f` is integrable and nonnegative almost everywhere, and `f G_j` is its weak derivative along every
coordinate `j`. Then the estimate that the replicate gives of the Stein terms has a finite `q`-th
moment and the mean 0. -/
theorem estimate_steinTerms
    {P : Kernel (EuclideanSpace ℝ ι) (EuclideanSpace ℝ ι)} [IsMarkovKernel P]
    {Q : Kernel (EuclideanSpace ℝ ι × EuclideanSpace ℝ ι)
      (EuclideanSpace ℝ ι × EuclideanSpace ℝ ι)} [IsMarkovKernel Q] (hQ : IsCoupling P Q)
    (hW : IsReplicate P Q π₀ L μ W)
    (hlim : Tendsto (fun t => variation (chainLaw π₀ P t) (realDensity f)) atTop (𝓝 0))
    (hL : 1 ≤ L) {S : Finset ℕ} (hS : S.Nonempty) (hf : Integrable f) (hf0 : ∀ᵐ u, 0 ≤ f u)
    (hD : ∀ j, IsWeakDeriv f (fun u => f u * G u j) (EuclideanSpace.single j 1))
    {p q : ℝ≥0∞} (hq : 1 ≤ q) (hqp : q < p) (hz : MemLp (steinTerms G) p (realDensity f))
    {M : ℝ≥0∞} (hM : M ≠ ∞) (hzM : ∀ t, eLpNorm (steinTerms G) p (chainLaw π₀ P t) ≤ M)
    (htail : ∑' t : ℕ, μ {ω | (t : ℕ∞) < meetingTime L W ω} ^ (1 / q.toReal - 1 / p.toReal) ≠ ∞) :
    MemLp (replicateEstimate S L W (steinTerms G)) q μ ∧
      ∫ ω, replicateEstimate S L W (steinTerms G) ω ∂μ = 0 := by
  have h := hW.memLp_and_integral_of_variation hQ hlim hL hS hq hqp hz hM hzM htail
  rwa [integral_steinTerms hf hf0 hD (hz.integrable (hq.trans hqp.le))] at h

end Replicate

end Telescopic
