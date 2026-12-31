import Mathlib.Probability.Moments.Variance
import Telescopic.Kernels.Coupling
import Telescopic.Kernels.FirstHit
import Telescopic.Kernels.Overlap
import Telescopic.Kernels.Uniform

/-!
# The rejection maximal coupling

A pair `(x, y)` with given laws `P` and `Q` is drawn in two stages. A draw `x` from `P` is used for
both when a test passes, and otherwise draws from `Q` are made until one is accepted.
`FirstHit.lean` proves the facts about rejection sampling that the loop needs. This file proves that
the two draws have the laws `P` and `Q`, that the pair is identical with probability
`∫ min (η p, q)`, which is the largest possible at `η = 1`, and the mean and variance of the number
of draws.

The laws have finite densities `p` and `q` with respect to one measure. The file leaves out draws
whose computed log-density is infinite, floating-point arithmetic, and the random number generator.
Uniforms are on the closed interval `[0, 1]`, where the code's exclude 1, which has probability 0.
The code asks for `0 < η ≤ 1`, and the proofs use only `η ≤ 1`.

Code: `maximal` and `_maximal_row` in `src/telescopic/couplings.py`.
-/

namespace Telescopic

open MeasureTheory ProbabilityTheory Set unitInterval
open scoped ENNReal NNReal

/-! ### The coupling -/

section Coupling

variable {B : Type*} [MeasurableSpace B] {m : Measure B} {p q : B → ℝ≥0} {η : ℝ≥0}

theorem setLIntegral_prod_uniform {f c : B → ℝ≥0} (hf : Measurable f) {S : Set (B × I)}
    (hS : MeasurableSet S) (h : ∀ x, (f x : ℝ≥0∞) * volume (Prod.mk x ⁻¹' S) = c x)
    {φ : B → ℝ≥0∞} (hφ : Measurable φ) :
    ∫⁻ z in S, φ z.1 ∂(m.withDensity fun x => (f x : ℝ≥0∞)).prod volume =
      ∫⁻ x, c x * φ x ∂m := by
  have hm : Measurable (S.indicator fun z => φ z.1) := .indicator (by fun_prop) hS
  rw [← lintegral_indicator hS, lintegral_prod _ hm.aemeasurable,
    lintegral_withDensity_eq_lintegral_mul _ hf.coe_nnreal_ennreal hm.lintegral_prod_right']
  refine lintegral_congr fun x => ?_
  have hx : (fun u => S.indicator (fun z => φ z.1) (x, u)) =
      (Prod.mk x ⁻¹' S).indicator fun _ => φ x := rfl
  rw [Pi.mul_apply, hx, lintegral_indicator_const (measurable_prodMk_left hS), ← h x, mul_assoc,
    mul_comm (φ x)]

theorem setLIntegral_prod_uniform_compl {f c : B → ℝ≥0} (hf : Measurable f) {S : Set (B × I)}
    (hS : MeasurableSet S) (h : ∀ x, (f x : ℝ≥0∞) * volume (Prod.mk x ⁻¹' S) = c x)
    {φ : B → ℝ≥0∞} (hφ : Measurable φ) :
    ∫⁻ z in Sᶜ, φ z.1 ∂(m.withDensity fun x => (f x : ℝ≥0∞)).prod volume =
      ∫⁻ x, (f x - c x : ℝ≥0) * φ x ∂m := by
  refine setLIntegral_prod_uniform hf hS.compl (fun x => ?_) hφ
  rw [preimage_compl, prob_compl_eq_one_sub (measurable_prodMk_left hS),
    ENNReal.mul_sub (by simp), mul_one, h, ENNReal.coe_sub]

/-- The first test of the coupling, on a draw `x` and a uniform `u`. Where `p x` is positive it
says `u < min(η, q x / p x)`. It fails where `p x` or `q x` is 0, as in the code, whose
log-ratio is infinite there. -/
def meetSet (η : ℝ≥0) (p q : B → ℝ≥0) : Set (B × I) :=
  {z | toNNReal z.2 * p z.1 < min (η * p z.1) (q z.1)}

/-- The test that ends the loop, on a draw `y` and a uniform `u`. Where `p y` and `q y` are
positive it says `u > η * p y / q y`. It passes where one of them is 0, as in the code, whose
log-ratio is infinite there. -/
def acceptSet (η : ℝ≥0) (p q : B → ℝ≥0) : Set (B × I) :=
  {z | p z.1 = 0 ∨ q z.1 = 0 ∨ η * p z.1 < toNNReal z.2 * q z.1}

/-- The random numbers of one row, for the laws `P` and `Q` with densities `p` and `q` with respect
to `m`: a draw from `P` with a uniform on `[0, 1]`, and an independent sequence of independent
draws from `Q`, each with its own uniform. The sequence is infinite, and the code draws the part of
it that it reads. -/
noncomputable def rowLaw (m : Measure B) (p q : B → ℝ≥0) :
    Measure ((B × I) × (ℕ → B × I)) :=
  ((m.withDensity fun x => (p x : ℝ≥0∞)).prod volume).prod
    (iid ((m.withDensity fun x => (q x : ℝ≥0∞)).prod volume))

open Classical in
/-- The pair of one row: `(x, x)` when the first test passes, and otherwise `x` with the first draw
of the loop that is accepted. -/
noncomputable def rowPair (η : ℝ≥0) (p q : B → ℝ≥0) (z : (B × I) × (ℕ → B × I)) : B × B :=
  (z.1.1, if z.1 ∈ meetSet η p q then z.1.1 else (z.2 (firstHit (acceptSet η p q) z.2)).1)

open Classical in
/-- The number of draws from `P` and `Q` that one row uses: 1 when the first test passes, and
otherwise 1 more than the number of draws in the loop. -/
noncomputable def rowDraws (η : ℝ≥0) (p q : B → ℝ≥0) (z : (B × I) × (ℕ → B × I)) : ℕ :=
  if z.1 ∈ meetSet η p q then 1 else 1 + (firstHit (acceptSet η p q) z.2 + 1)

/-- The law of the pair that the rejection coupling returns, for the laws with densities `p` and
`q` with respect to `m`, and the cap `η`. -/
noncomputable def rejectionCoupling (m : Measure B) (η : ℝ≥0) (p q : B → ℝ≥0) : Measure (B × B) :=
  (rowLaw m p q).map (rowPair η p q)

/-- The integral of `min (η p, q)` with respect to `m`. At `η = 1` it is the common mass of the two
laws. -/
noncomputable def cappedOverlap (m : Measure B) (η : ℝ≥0) (p q : B → ℝ≥0) : ℝ≥0∞ :=
  ∫⁻ x, ((min (η * p x) (q x) : ℝ≥0) : ℝ≥0∞) ∂m

theorem measurableSet_meetSet (hp : Measurable p) (hq : Measurable q) :
    MeasurableSet (meetSet η p q) :=
  measurableSet_lt (by fun_prop) (by fun_prop)

theorem measurableSet_acceptSet (hp : Measurable p) (hq : Measurable q) :
    MeasurableSet (acceptSet η p q) :=
  .union (measurableSet_eq_fun (by fun_prop) (by fun_prop))
    (.union (measurableSet_eq_fun (by fun_prop) (by fun_prop))
      (measurableSet_lt (by fun_prop) (by fun_prop)))

theorem measurable_rowPair (hp : Measurable p) (hq : Measurable q) :
    Measurable (rowPair η p q) := by
  have := measurable_hit (measurableSet_acceptSet (η := η) hp hq)
  exact (by fun_prop : Measurable fun z : (B × I) × (ℕ → B × I) => z.1.1).prodMk
    (.ite ((measurableSet_meetSet hp hq).preimage measurable_fst) (by fun_prop)
      (this.comp measurable_snd).fst)

theorem measurable_rowDraws (hp : Measurable p) (hq : Measurable q) :
    Measurable (rowDraws η p q) := by
  have := measurable_firstHit (measurableSet_acceptSet (η := η) hp hq)
  exact .ite ((measurableSet_meetSet hp hq).preimage measurable_fst) (by fun_prop) (by fun_prop)

omit [MeasurableSpace B] in
theorem rowDraws_eq_one_iff (z : (B × I) × (ℕ → B × I)) :
    rowDraws η p q z = 1 ↔ z.1 ∈ meetSet η p q := by
  unfold rowDraws
  split_ifs with h <;> simp [h]

omit [MeasurableSpace B] in
theorem mul_volume_meetSet (hη : η ≤ 1) (x : B) :
    (p x : ℝ≥0∞) * volume (Prod.mk x ⁻¹' meetSet η p q) = (min (η * p x) (q x) : ℝ≥0) :=
  (mul_volume_lt (p x) (min (η * p x) (q x))).trans <| congrArg _ <| min_eq_right <|
    (min_le_left _ _).trans (mul_le_of_le_one_left' hη)

theorem setLIntegral_meetSet (hp : Measurable p) (hq : Measurable q) (hη : η ≤ 1)
    {φ : B → ℝ≥0∞} (hφ : Measurable φ) :
    ∫⁻ z in meetSet η p q, φ z.1 ∂(m.withDensity fun x => (p x : ℝ≥0∞)).prod volume =
      ∫⁻ x, (min (η * p x) (q x) : ℝ≥0) * φ x ∂m :=
  setLIntegral_prod_uniform hp (measurableSet_meetSet hp hq) (mul_volume_meetSet hη) hφ

omit [MeasurableSpace B] in
theorem mul_volume_acceptSet_compl (x : B) :
    (q x : ℝ≥0∞) * volume (Prod.mk x ⁻¹' (acceptSet η p q)ᶜ) = (min (η * p x) (q x) : ℝ≥0) := by
  have : Prod.mk x ⁻¹' (acceptSet η p q)ᶜ =
      {u : I | p x ≠ 0 ∧ q x ≠ 0 ∧ toNNReal u * q x ≤ η * p x} := by ext; simp [acceptSet]
  rw [this]
  by_cases hp : p x = 0
  · simp [hp]
  by_cases hq : q x = 0
  · simp [hq]
  simp [hp, hq, mul_volume_le, min_comm]

theorem setLIntegral_acceptSet_compl (hp : Measurable p) (hq : Measurable q)
    {φ : B → ℝ≥0∞} (hφ : Measurable φ) :
    ∫⁻ z in (acceptSet η p q)ᶜ, φ z.1 ∂(m.withDensity fun x => (q x : ℝ≥0∞)).prod volume =
      ∫⁻ x, (min (η * p x) (q x) : ℝ≥0) * φ x ∂m :=
  setLIntegral_prod_uniform hq (measurableSet_acceptSet hp hq).compl mul_volume_acceptSet_compl hφ

theorem prod_meetSet (hp : Measurable p) (hq : Measurable q) (hη : η ≤ 1) :
    ((m.withDensity fun x => (p x : ℝ≥0∞)).prod volume) (meetSet η p q) =
      cappedOverlap m η p q := by
  simpa [cappedOverlap] using setLIntegral_meetSet hp hq hη (measurable_const (a := 1))

theorem prod_acceptSet_compl (hp : Measurable p) (hq : Measurable q) :
    ((m.withDensity fun x => (q x : ℝ≥0∞)).prod volume) (acceptSet η p q)ᶜ =
      cappedOverlap m η p q := by
  simpa [cappedOverlap] using setLIntegral_acceptSet_compl hp hq (measurable_const (a := 1))

theorem cappedOverlap_one (hp : Measurable p) (hq : Measurable q) :
    cappedOverlap m 1 p q =
      overlap (m.withDensity fun x => (p x : ℝ≥0∞)) (m.withDensity fun x => (q x : ℝ≥0∞)) := by
  rw [overlap_withDensity m hp.coe_nnreal_ennreal hq.coe_nnreal_ennreal]
  simp [cappedOverlap]

variable [hP : IsProbabilityMeasure (m.withDensity fun x => (p x : ℝ≥0∞))]
  [hQ : IsProbabilityMeasure (m.withDensity fun x => (q x : ℝ≥0∞))]

instance : IsProbabilityMeasure (rowLaw m p q) := by unfold rowLaw; infer_instance

omit hP in
theorem prod_acceptSet (hp : Measurable p) (hq : Measurable q) :
    ((m.withDensity fun x => (q x : ℝ≥0∞)).prod volume) (acceptSet η p q) =
      1 - cappedOverlap m η p q := by
  rw [← prod_acceptSet_compl hp hq, ← prob_compl_eq_one_sub (measurableSet_acceptSet hp hq).compl,
    compl_compl]

theorem lintegral_rowLaw (hp : Measurable p) (hq : Measurable q) (hη : η ≤ 1)
    {f : B × I → ℝ≥0∞} {g : (ℕ → B × I) → ℝ≥0∞}
    {F : (B × I) × (ℕ → B × I) → ℝ≥0∞} (hF : Measurable F)
    (h₁ : ∀ z, z.1 ∈ meetSet η p q → F z = f z.1) (h₂ : ∀ z, z.1 ∉ meetSet η p q → F z = g z.2) :
    ∫⁻ z, F z ∂rowLaw m p q =
      ∫⁻ z in meetSet η p q, f z ∂(m.withDensity fun x => (p x : ℝ≥0∞)).prod volume +
        (1 - cappedOverlap m η p q) *
          ∫⁻ ω, g ω ∂iid ((m.withDensity fun x => (q x : ℝ≥0∞)).prod volume) := by
  have hS := measurableSet_meetSet (η := η) hp hq
  rw [rowLaw, lintegral_prod _ hF.aemeasurable, ← lintegral_add_compl _ hS,
    ← prod_meetSet hp hq hη, ← prob_compl_eq_one_sub hS, mul_comm, ← setLIntegral_const]
  congr 1
  · exact setLIntegral_congr_fun hS fun x hx => by simp [h₁ (x, _) hx]
  · exact setLIntegral_congr_fun hS.compl fun x hx => by simp [h₂ (x, _) hx]

omit hQ in
theorem cappedOverlap_le : cappedOverlap m η p q ≤ η := by
  have h := hP.measure_univ
  rw [withDensity_apply _ .univ, setLIntegral_univ] at h
  calc cappedOverlap m η p q ≤ ∫⁻ x, (η : ℝ≥0∞) * p x ∂m := by
        refine lintegral_mono fun x => ?_
        rw [← ENNReal.coe_mul]
        exact ENNReal.coe_le_coe.2 (min_le_left _ _)
    _ = η := by rw [lintegral_const_mul' _ _ ENNReal.coe_ne_top, h, mul_one]

/-- **The probability of the identical pair:** the code reports a pair as identical when it used
one draw. This has probability `∫ min (η p, q)`. -/
theorem rowLaw_rowDraws_eq_one (hp : Measurable p) (hq : Measurable q) (hη : η ≤ 1) :
    rowLaw m p q {z | rowDraws η p q z = 1} = cappedOverlap m η p q := by
  have hm : MeasurableSet {z | rowDraws η p q z = 1} :=
    measurable_rowDraws hp hq (measurableSet_singleton 1)
  rw [← lintegral_indicator_one hm, lintegral_rowLaw hp hq hη (f := 1) (g := 0)
    (measurable_one.indicator hm) (fun z hz => by simp [indicator, rowDraws_eq_one_iff, hz])
    fun z hz => by simp [indicator, rowDraws_eq_one_iff, hz]]
  simp [prod_meetSet hp hq hη]

omit hP in
/-- The first draw has the law with density `p`. -/
theorem rejectionCoupling_map_fst (hp : Measurable p) (hq : Measurable q) :
    (rejectionCoupling m η p q).map Prod.fst = m.withDensity fun x => (p x : ℝ≥0∞) := by
  rw [rejectionCoupling, Measure.map_map measurable_fst (measurable_rowPair hp hq)]
  exact (measurePreserving_fst.comp measurePreserving_fst).map_eq

/-- The second draw has the law with density `q`. -/
theorem rejectionCoupling_map_snd (hp : Measurable p) (hq : Measurable q) (hη : η ≤ 1) :
    (rejectionCoupling m η p q).map Prod.snd = m.withDensity fun x => (q x : ℝ≥0∞) := by
  have hG := measurableSet_acceptSet (η := η) hp hq
  have hν := prod_acceptSet (m := m) (η := η) hp hq
  have hr := measurable_rowPair (η := η) hp hq
  have hh := measurable_hit hG
  refine Measure.ext_of_lintegral _ fun φ hφ => ?_
  rw [rejectionCoupling, lintegral_map hφ measurable_snd, lintegral_map (by fun_prop) hr,
    lintegral_rowLaw hp hq hη (f := fun z => φ z.1)
      (g := fun ω => φ (ω (firstHit (acceptSet η p q) ω)).1) (by fun_prop)
      (fun z hz => by simp [rowPair, hz]) (fun z hz => by simp [rowPair, hz]),
    setLIntegral_meetSet hp hq hη hφ, ← setLIntegral_acceptSet_compl hp hq hφ, add_comm,
    ← (measurePreserving_fst (ν := (volume : Measure I))).lintegral_comp hφ]
  refine .trans ?_ (lintegral_add_compl (fun z : B × I => φ z.1) hG)
  congr 1
  by_cases h : 1 - cappedOverlap m η p q = 0
  · rw [h, zero_mul, setLIntegral_measure_zero _ _ (hν.trans h)]
  · rw [← lintegral_map (f := fun z : B × I => φ z.1) (by fun_prop) hh, map_hit hG (hν ▸ h),
      lintegral_smul_measure, hν, smul_eq_mul, ← mul_assoc, ENNReal.mul_inv_cancel h (by simp),
      one_mul]

theorem lintegral_rowDraws_comp (hp : Measurable p) (hq : Measurable q) (hη : η ≤ 1)
    (f : ℕ → ℝ≥0∞) : ∫⁻ z, f (rowDraws η p q z) ∂rowLaw m p q =
      cappedOverlap m η p q * f 1 + (1 - cappedOverlap m η p q) *
        ∫⁻ ω, f (1 + (firstHit (acceptSet η p q) ω + 1))
          ∂iid ((m.withDensity fun x => (q x : ℝ≥0∞)).prod volume) := by
  have hF := (measurable_of_countable f).comp (measurable_rowDraws (η := η) hp hq)
  rw [← prod_meetSet hp hq hη, mul_comm _ (f 1), ← setLIntegral_const, prod_meetSet hp hq hη]
  exact lintegral_rowLaw hp hq hη hF (fun z hz => by simp [rowDraws, hz])
    fun z hz => by simp [rowDraws, hz]

/-- **The mean number of draws:** when `∫ min (η p, q) < 1`, the number of draws from `P` and `Q`
that a row uses has mean 2. -/
theorem lintegral_rowDraws (hp : Measurable p) (hq : Measurable q) (hη : η ≤ 1)
    (h : cappedOverlap m η p q < 1) :
    ∫⁻ z, (rowDraws η p q z : ℝ≥0∞) ∂rowLaw m p q = 2 := by
  have h0 : 1 - cappedOverlap m η p q ≠ 0 := (tsub_pos_of_lt h).ne'
  have hν := prod_acceptSet (m := m) (η := η) hp hq
  rw [lintegral_rowDraws_comp hp hq hη fun n => (n : ℝ≥0∞)]
  simp_rw [Nat.cast_add 1]
  rw [lintegral_add_left measurable_const,
    lintegral_firstHit_add_one (measurableSet_acceptSet hp hq) (hν ▸ h0), hν]
  simp only [Nat.cast_one, lintegral_const, measure_univ, mul_one, mul_add]
  rw [ENNReal.mul_inv_cancel h0 (by simp), ← add_assoc, add_tsub_cancel_of_le h.le,
    one_add_one_eq_two]

/-- When `∫ min (η p, q) = 1`, a row almost surely uses 1 draw, so the mean is then 1. -/
theorem ae_rowDraws_eq_one (hp : Measurable p) (hq : Measurable q) (hη : η ≤ 1)
    (h : cappedOverlap m η p q = 1) : ∀ᵐ z ∂rowLaw m p q, rowDraws η p q z = 1 := by
  have hm : MeasurableSet {z | rowDraws η p q z = 1} :=
    measurable_rowDraws hp hq (measurableSet_singleton 1)
  exact (prob_compl_eq_zero_iff hm).2 ((rowLaw_rowDraws_eq_one hp hq hη).trans h)

/-- **The variance of the number of draws:** with `β = ∫ min (η p, q) < 1`, it is
`2 β / (1 - β)`. -/
theorem evariance_rowDraws (hp : Measurable p) (hq : Measurable q) (hη : η ≤ 1)
    (h : cappedOverlap m η p q < 1) :
    eVar[fun z => (rowDraws η p q z : ℝ); rowLaw m p q] =
      2 * cappedOverlap m η p q / (1 - cappedOverlap m η p q) := by
  have hmean : ∫ z, (rowDraws η p q z : ℝ) ∂rowLaw m p q = 2 := by
    have hm := measurable_rowDraws (η := η) hp hq
    rw [integral_eq_lintegral_of_nonneg_ae (ae_of_all _ fun _ => Nat.cast_nonneg _)
      ((measurable_of_countable (Nat.cast : ℕ → ℝ)).comp hm).aestronglyMeasurable]
    simp [lintegral_rowDraws hp hq hη h]
  have h0 : 1 - cappedOverlap m η p q ≠ 0 := (tsub_pos_of_lt h).ne'
  have hν := prod_acceptSet (m := m) (η := η) hp hq
  rw [evariance, hmean, lintegral_rowDraws_comp hp hq hη fun n => ‖(n : ℝ) - 2‖ₑ ^ 2]
  have hk : ∀ k : ℕ, ‖((1 + (k + 1) : ℕ) : ℝ) - 2‖ₑ ^ 2 = (k : ℝ≥0∞) ^ 2 := by
    intro k
    rw [show ((1 + (k + 1) : ℕ) : ℝ) - 2 = (k : ℕ) by push_cast; ring]
    simp
  have h1 : ‖((1 : ℕ) : ℝ) - 2‖ₑ ^ 2 = 1 := by norm_num
  simp_rw [hk, h1]
  rw [lintegral_firstHit_sq (measurableSet_acceptSet hp hq) (hν ▸ h0), hν,
    ENNReal.sub_sub_cancel ENNReal.one_ne_top h.le]
  obtain ⟨c, hc⟩ : ∃ c, c = 1 - cappedOverlap m η p q := ⟨_, rfl⟩
  have hb : cappedOverlap m η p q + c = 1 := hc ▸ add_tsub_cancel_of_le h.le
  rw [← hc] at h0 ⊢
  have hcc : c * c⁻¹ = 1 := ENNReal.mul_inv_cancel h0 (by simp [hc])
  generalize cappedOverlap m η p q = b at hb
  calc b * 1 + c * (b * (1 + b) * c⁻¹ ^ 2)
      = b * 1 + c * c⁻¹ * (b * (1 + b) * c⁻¹) := by ring
    _ = b * (c * c⁻¹) + b * (1 + b) * c⁻¹ := by rw [hcc, one_mul]
    _ = b * c⁻¹ * (1 + (b + c)) := by ring
    _ = 2 * b / c := by rw [hb, one_add_one_eq_two, div_eq_mul_inv]; ring

/-- The variance of the number of draws is at most `2 η / (1 - η)`, which is infinite at
`η = 1`. -/
theorem evariance_rowDraws_le (hp : Measurable p) (hq : Measurable q) (hη : η ≤ 1) :
    eVar[fun z => (rowDraws η p q z : ℝ); rowLaw m p q] ≤ 2 * η / (1 - η) := by
  have hle : cappedOverlap m η p q ≤ 1 := prod_acceptSet_compl (m := m) hp hq ▸ prob_le_one
  rcases hle.lt_or_eq with h | h
  · rw [evariance_rowDraws hp hq hη h]
    have := cappedOverlap_le (m := m) (p := p) (q := q) (η := η)
    gcongr
  · rw [evariance_congr (Y := fun _ => (1 : ℝ))]
    · simp [evariance]
    · filter_upwards [ae_rowDraws_eq_one hp hq hη h] with z hz
      simp [hz]

/-- The two draws are equal with probability at least `∫ min (η p, q)`. For `η < 1` and laws with
atoms the probability can be larger, since two independent draws can also be equal. -/
theorem cappedOverlap_le_rejectionCoupling (hp : Measurable p) (hq : Measurable q) (hη : η ≤ 1) :
    cappedOverlap m η p q ≤ rejectionCoupling m η p q {z | z.1 = z.2} := by
  rw [← rowLaw_rowDraws_eq_one hp hq hη]
  refine (measure_mono fun z hz => ?_).trans
    (Measure.le_map_apply (measurable_rowPair hp hq).aemeasurable _)
  have hz' : z.1 ∈ meetSet η p q := (rowDraws_eq_one_iff z).1 hz
  simp [rowPair, hz']

/-- **The coupling with `η = 1` is maximal:** the two draws are equal with a probability that is the
overlap of the two laws, and no other coupling of these laws has a larger one, by
`IsMaximal.measure_eq_le`. -/
theorem isMaximal_rejectionCoupling (hp : Measurable p) (hq : Measurable q) :
    IsMaximal (rejectionCoupling m 1 p q) := by
  refine le_antisymm (measure_eq_le_overlap _) ?_
  rw [rejectionCoupling_map_fst hp hq, rejectionCoupling_map_snd hp hq le_rfl,
    ← cappedOverlap_one hp hq]
  exact cappedOverlap_le_rejectionCoupling hp hq le_rfl

/-- **The law of the pair.** The identical pairs have the density `min (η p, q)`. The others are
independent draws from the rest of `P` and from the rest of `Q`, the latter normalized. -/
theorem lintegral_rejectionCoupling (hp : Measurable p) (hq : Measurable q) (hη : η ≤ 1)
    {φ : B × B → ℝ≥0∞} (hφ : Measurable φ) :
    ∫⁻ z, φ z ∂rejectionCoupling m η p q =
      ∫⁻ x, (min (η * p x) (q x) : ℝ≥0) * φ (x, x) ∂m +
        ∫⁻ x, (p x - min (η * p x) (q x) : ℝ≥0) * ((1 - cappedOverlap m η p q)⁻¹ *
          ∫⁻ y, (q y - min (η * p y) (q y) : ℝ≥0) * φ (x, y) ∂m) ∂m := by
  have hS := measurableSet_meetSet (η := η) hp hq
  have hG := measurableSet_acceptSet (η := η) hp hq
  have hν := prod_acceptSet (m := m) (η := η) hp hq
  have hr := measurable_rowPair (η := η) hp hq
  have hrest (x : B) := setLIntegral_prod_uniform_compl (m := m) hq hG.compl
    mul_volume_acceptSet_compl (φ := fun y => φ (x, y)) (by fun_prop)
  simp_rw [compl_compl] at hrest
  simp_rw [← hrest]
  rw [rejectionCoupling, lintegral_map hφ hr, rowLaw, lintegral_prod _ (by fun_prop),
    ← lintegral_add_compl _ hS,
    ← setLIntegral_meetSet hp hq hη (φ := fun x => φ (x, x)) (by fun_prop),
    ← setLIntegral_prod_uniform_compl hp hS (mul_volume_meetSet hη) (by fun_prop)]
  congr 1
  · exact setLIntegral_congr_fun hS fun z hz => by simp [rowPair, hz]
  by_cases h : 1 - cappedOverlap m η p q = 0
  · rw [← prod_meetSet hp hq hη, ← prob_compl_eq_one_sub hS] at h
    simp_rw [setLIntegral_measure_zero _ _ h]
  · refine setLIntegral_congr_fun hS.compl fun z hz => ?_
    simp only [rowPair, ite_eq_right (show z ∉ meetSet η p q from hz)]
    rw [← lintegral_map (f := fun y : B × I => φ (z.1, y.1)) (by fun_prop) (measurable_hit hG),
      map_hit hG (hν ▸ h), lintegral_smul_measure, hν, smul_eq_mul]

end Coupling

/-! ### Kernels -/

section Kernel

variable {A B : Type*} [MeasurableSpace A] [MeasurableSpace B] {m : Measure B} [SFinite m]
  {η : ℝ≥0} {P : Kernel A B} [IsMarkovKernel P] {p : A → B → ℝ≥0}

omit [SFinite m] in
theorem isProbabilityMeasure_density (hP : ∀ x, P x = m.withDensity fun z => (p x z : ℝ≥0∞))
    (x : A) : IsProbabilityMeasure (m.withDensity fun z => (p x z : ℝ≥0∞)) :=
  hP x ▸ inferInstance

theorem measurable_rejectionCoupling (hp : Measurable (Function.uncurry p))
    (hP : ∀ x, P x = m.withDensity fun z => (p x z : ℝ≥0∞)) (hη : η ≤ 1) :
    Measurable fun a : A × A => rejectionCoupling m η (p a.1) (p a.2) := by
  have hp' (x : A) : Measurable (p x) := hp.comp measurable_prodMk_left
  have := isProbabilityMeasure_density hP
  refine Measure.measurable_of_measurable_coe _ fun s hs => ?_
  have hs1 : Measurable (s.indicator (1 : B × B → ℝ≥0∞)) := measurable_one.indicator hs
  simp_rw [← lintegral_indicator_one hs, lintegral_rejectionCoupling (hp' _) (hp' _) hη hs1,
    cappedOverlap]
  fun_prop

/-- Two coupled draws of the kernel `P` by the rejection coupling. The law `P x` has the finite
density `p x` with respect to one s-finite measure `m`, and `p x z` is measurable in both arguments
together. -/
noncomputable def rejectionKernel (hp : Measurable (Function.uncurry p))
    (hP : ∀ x, P x = m.withDensity fun z => (p x z : ℝ≥0∞)) (hη : η ≤ 1) :
    Kernel (A × A) (B × B) where
  toFun a := rejectionCoupling m η (p a.1) (p a.2)
  measurable' := measurable_rejectionCoupling hp hP hη

/-- From every pair of states, each draw of the rejection coupling has the law of `P`, for every
`η ≤ 1`. -/
theorem couples_rejectionKernel (hp : Measurable (Function.uncurry p))
    (hP : ∀ x, P x = m.withDensity fun z => (p x z : ℝ≥0∞)) (hη : η ≤ 1) :
    Couples P (rejectionKernel hp hP hη) := by
  have hp' (x : A) : Measurable (p x) := hp.comp measurable_prodMk_left
  have := isProbabilityMeasure_density hP
  exact ⟨fun x y => (rejectionCoupling_map_fst (hp' x) (hp' y)).trans (hP x).symm,
    fun x y => (rejectionCoupling_map_snd (hp' x) (hp' y) hη).trans (hP y).symm⟩

/-- With `η = 1`, the two draws from equal states are equal. For `η < 1` this can fail. `Gibbs`
uses one draw for both chains when their other coordinates agree, as in `oneDrawIfEqual`. -/
theorem faithful_rejectionKernel [MeasurableEq B] (hp : Measurable (Function.uncurry p))
    (hP : ∀ x, P x = m.withDensity fun z => (p x z : ℝ≥0∞)) :
    Faithful (rejectionKernel hp hP le_rfl) := by
  intro x
  have hx : Measurable (p x) := hp.comp measurable_prodMk_left
  have := isProbabilityMeasure_density hP
  change ∀ᵐ z ∂rejectionCoupling m 1 (p x) (p x), z.1 = z.2
  have : IsProbabilityMeasure (rejectionCoupling m 1 (p x) (p x)) := by
    unfold rejectionCoupling; infer_instance
  refine (prob_compl_eq_zero_iff measurableSet_diagonal).2
    ((isMaximal_rejectionCoupling hx hx).trans ?_)
  rw [rejectionCoupling_map_fst hx hx, rejectionCoupling_map_snd hx hx le_rfl, overlap_self,
    measure_univ]

end Kernel

end Telescopic
