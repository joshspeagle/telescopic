import Telescopic.Estimator.Existence
import Telescopic.Estimator.Ladder

/-!
# The thresholds cannot be lowered

For power tails the finite `q`-th moment needs `κ (1 / q - 1 / p) > 1`. This file gives, for all
`q < p` and every `κ` at or below that threshold, a chain that meets every other condition and whose
estimate has an infinite `q`-th moment. If one chain of the pair starts at 0 and the other climbs,
the differences add up until the climbing chain falls.
-/

namespace Telescopic.Ladder

open MeasureTheory ProbabilityTheory Filter
open scoped ENNReal NNReal Topology

variable {κ : ℝ} {L : ℕ}

/-- The paths on which the second chain starts at 0 and the first climbs up to time `n`. -/
def climbing (n : ℕ) : Set (ℕ → ℕ × ℕ) := {ω | ∀ t ≤ n, ω t = (t + 1, 0)}

theorem measurableSet_climbing (n : ℕ) : MeasurableSet (climbing n) := by
  have h : climbing n =
      ⋂ t ∈ Finset.range (n + 1), (fun ω : ℕ → ℕ × ℕ => ω t) ⁻¹' {(t + 1, 0)} := by
    ext ω; simp [climbing]
  rw [h]
  exact Finset.measurableSet_biInter _ fun t _ => measurable_pi_apply t (.of_discrete)

/-- A climbing path has probability `(n + 1) ^ (-κ) / 4`. -/
theorem measure_climbing (hκ : 0 < κ) {μ : Measure (ℕ → ℕ × ℕ)}
    (hind : μ.map (fun ω => ω 0) = start.prod start)
    (hpast : ∀ t, μ.map (fun ω => (Preorder.frestrictLe (π := fun _ => ℕ × ℕ) t ω, ω (t + 1))) =
      μ.map (Preorder.frestrictLe t) ⊗ₘ
        (laneStep (ladder κ) (ladder κ ∥ₖ ladder κ) L t).comap
          (fun x => x ⟨t, Finset.mem_Iic.2 le_rfl⟩) (by fun_prop))
    [IsProbabilityMeasure μ] (n : ℕ) :
    μ (climbing n) = ((1 / 4 * alive κ n : ℝ≥0) : ℝ≥0∞) := by
  have := isMarkovKernel_ladder hκ
  induction n with
  | zero =>
    have h : climbing 0 = (fun ω : ℕ → ℕ × ℕ => ω 0) ⁻¹' ({1} ×ˢ {0}) := by
      ext ω; simp [climbing, Prod.ext_iff]
    have hone : start {1} = ((1 / 2 : ℝ≥0) : ℝ≥0∞) := by
      rw [start, add_apply, smul_apply, smul_apply]; simp
    have hzero : start {0} = ((1 / 2 : ℝ≥0) : ℝ≥0∞) := by
      rw [start, add_apply, smul_apply, smul_apply]; simp
    have hquarter : (1 / 2 : ℝ≥0) * (1 / 2) = 1 / 4 * alive κ 0 := by simp [alive]; norm_num
    rw [h, ← Measure.map_apply (measurable_pi_apply 0) .of_discrete, hind, Measure.prod_prod,
      hone, hzero, ← ENNReal.coe_mul, hquarter]
  | succ n ih =>
    set A : Set ((i : Finset.Iic n) → ℕ × ℕ) := {x | ∀ i, x i = ((i : ℕ) + 1, 0)}
    have hA : MeasurableSet A := .of_discrete
    have h1 : climbing (n + 1) = (fun ω : ℕ → ℕ × ℕ =>
        (Preorder.frestrictLe (π := fun _ => ℕ × ℕ) n ω, ω (n + 1))) ⁻¹' (A ×ˢ {(n + 2, 0)}) := by
      ext ω
      simp [climbing, A, Nat.le_add_one_iff, or_imp, forall_and]
    have h2 : climbing n = (Preorder.frestrictLe (π := fun _ => ℕ × ℕ) n) ⁻¹' A := by
      ext ω
      simp [climbing, A]
    have hstep : laneStep (ladder κ) (ladder κ ∥ₖ ladder κ) L n (n + 1, 0) {(n + 2, 0)} =
        climb κ (n + 1) := by
      have hup : ladder κ (n + 1) {n + 2} = climb κ (n + 1) := by
        rw [ladder_apply, add_apply, smul_apply, smul_apply]; simp
      rw [← Set.singleton_prod_singleton]
      by_cases hn : n < L
      · rw [laneStep, ite_eq_left hn, Kernel.parallelComp_apply_prod, hup, Kernel.id_apply]
        simp
      · rw [laneStep_apply_ne (not_lt.1 hn) (by simp), Kernel.parallelComp_apply_prod, hup,
          ladder_zero hκ]
        simp
    rw [h1, ← Measure.map_apply (by fun_prop) (hA.prod .of_discrete), hpast,
      Measure.compProd_apply_prod hA .of_discrete, setLIntegral_congr_fun hA (g := fun _ =>
        (climb κ (n + 1) : ℝ≥0∞)) (fun x hx => ?_), setLIntegral_const,
      Measure.map_apply (by fun_prop) hA, ← h2, ih, alive_succ, ← ENNReal.coe_mul]
    · congr 1; ring
    · rw [Kernel.comap_apply, hx ⟨n, _⟩]
      exact hstep

/-- On a climbing path the estimate is at least `J ^ (1 + κ / p) / |S|` once the first chain has
climbed for `l + 2 J L` steps, for any averaged time `l`. -/
theorem le_replicateEstimate {p : ℝ≥0∞} (hκ : 0 < κ) (hL : 1 ≤ L) {S : Finset ℕ} {l : ℕ}
    (hl : l ∈ S) {J : ℕ} {ω : ℕ → ℕ × ℕ} (hω : ω ∈ climbing (l + 2 * J * L))
    (hzero : ∀ t, (ω t).2 = 0) (hmeet : meetingTime L (fun t (ω : ℕ → ℕ × ℕ) => ω t) ω ≠ ⊤) :
    (S.card : ℝ)⁻¹ * (J : ℝ) ^ (1 + κ / p.toReal) ≤
      replicateEstimate S L (fun t (ω : ℕ → ℕ × ℕ) => ω t) (height κ p) ω := by
  set W : ℕ → (ℕ → ℕ × ℕ) → ℕ × ℕ := fun t ω => ω t
  set n := l + 2 * J * L
  have hterm : ∀ k j, 1 ≤ j → lagDiff L (pathX W ω) (pathY L W ω) (height κ p) (k + j * L) =
      height κ p (ω (k + j * L)).1 := fun k j hj => by
    rw [lagDiff_eq ((Nat.le_mul_of_pos_left L hj).trans (Nat.le_add_left _ k))]
    simp only [W, hzero, height_zero, sub_zero]
  have hsingle : ∀ k ∈ S, 0 ≤ singleTime L (meetingTime L W ω).toNat (pathX W ω) (pathY L W ω)
      (height κ p) k := fun k _ => by
    refine add_nonneg (height_nonneg _) (Finset.sum_nonneg fun j hj => ?_)
    rw [hterm k j (Finset.mem_Icc.1 (Finset.mem_filter.1 hj).1).1]
    exact height_nonneg _
  have hτ : n < (meetingTime L W ω).toNat := by
    by_contra hc
    obtain ⟨T, hT⟩ := ENat.ne_top_iff_exists.1 hmeet
    have hTn : T ≤ n := by simpa [← hT] using hc
    simpa [W, hω T hTn] using (eq_of_meetingTime_eq hT.symm).2
  rw [replicateEstimate, estimate_eq_average S hL, smul_eq_mul]
  refine mul_le_mul_of_nonneg_left ?_ (by positivity)
  refine le_trans ?_ (Finset.single_le_sum hsingle hl)
  rcases Nat.eq_zero_or_pos J with rfl | hJ
  · rw [Nat.cast_zero, Real.zero_rpow (by positivity)]
    exact hsingle l hl
  have htime : ∀ j ∈ Finset.Ioc J (2 * J), j ≤ j * L ∧ l + j * L ≤ n := fun j hj =>
    ⟨Nat.le_mul_of_pos_right j hL,
      Nat.add_le_add_left (Nat.mul_le_mul_right L (Finset.mem_Ioc.1 hj).2) l⟩
  generalize (meetingTime L W ω).toNat = T at hτ ⊢
  calc (J : ℝ) ^ (1 + κ / p.toReal)
      = ∑ _j ∈ Finset.Ioc J (2 * J), (J : ℝ) ^ (κ / p.toReal) := by
        rw [Finset.sum_const, Nat.card_Ioc, show 2 * J - J = J by omega, nsmul_eq_mul,
          Real.rpow_add (by exact_mod_cast hJ), Real.rpow_one]
    _ ≤ ∑ j ∈ Finset.Ioc J (2 * J),
          lagDiff L (pathX W ω) (pathY L W ω) (height κ p) (l + j * L) := by
        refine Finset.sum_le_sum fun j hj => ?_
        obtain ⟨h1, h2⟩ := htime j hj
        rw [Finset.mem_Ioc] at hj
        rw [hterm l j (by omega), hω _ h2, height_succ]
        refine Real.rpow_le_rpow (by positivity) ?_ (by positivity)
        exact_mod_cast (by omega : J ≤ l + j * L + 1)
    _ ≤ ∑ j ∈ (Finset.Icc 1 T).filter (fun j => l + j * L < T),
          lagDiff L (pathX W ω) (pathY L W ω) (height κ p) (l + j * L) := by
        refine Finset.sum_le_sum_of_subset_of_nonneg (fun j hj => ?_) fun j hj _ => ?_
        · have := htime j hj
          simp only [Finset.mem_Ioc, Finset.mem_filter, Finset.mem_Icc] at hj ⊢
          omega
        · rw [hterm l j (Finset.mem_Icc.1 (Finset.mem_filter.1 hj).1).1]
          exact height_nonneg _
    _ ≤ _ := le_add_of_nonneg_left (height_nonneg _)

/-- For `r ≥ κ` and `J ≥ 1`, the factor `J ^ r` makes up for the probability of climbing for
`l + 2 J L` steps. The product is at least a constant that does not depend on `J`. -/
theorem le_rpow_mul_alive (hκ : 0 < κ) {r : ℝ} (hr : κ ≤ r) (l : ℕ) {J : ℕ} (hJ : 1 ≤ J) :
    ((l + 2 * L + 1 : ℕ) : ℝ≥0) ^ (-κ) ≤ (J : ℝ≥0) ^ r * alive κ (l + 2 * J * L) := by
  have hJ0 : (0 : ℝ≥0) < J := by exact_mod_cast hJ
  have hle : ((l + 2 * J * L : ℕ) : ℝ≥0) + 1 ≤ J * (l + 2 * L + 1 : ℕ) := by
    have : l + 2 * J * L + 1 ≤ J * (l + 2 * L + 1) := by nlinarith
    exact_mod_cast this
  calc ((l + 2 * L + 1 : ℕ) : ℝ≥0) ^ (-κ)
      = (J : ℝ≥0) ^ κ * (J * (l + 2 * L + 1 : ℕ)) ^ (-κ) := by
        rw [NNReal.mul_rpow, ← mul_assoc, ← NNReal.rpow_add hJ0.ne', add_neg_cancel,
          NNReal.rpow_zero, one_mul]
    _ ≤ (J : ℝ≥0) ^ r * alive κ (l + 2 * J * L) :=
        mul_le_mul' (NNReal.rpow_le_rpow_of_exponent_le (by exact_mod_cast hJ) hr)
          (NNReal.rpow_le_rpow_of_nonpos (by positivity) hle (neg_nonpos.2 hκ.le))

/-- **The threshold cannot be lowered.** For all `1 ≤ q < p` and every `κ > 0` with
`κ (1 / q - 1 / p) ≤ 1`, the chain `ladder κ`, with its two copies moved independently until they
meet, has a replicate for every lag `L ≥ 1` such that

* the coupling moves each chain by the kernel, and the target `δ_0` is invariant,
* the test function has a `p`-norm of at most 1 along the chain,
* `ℙ(τ > t) ≤ L ^ κ t ^ (-κ)`, and
* the mean of the test function converges to its mean under the target,

and still the estimate has an infinite `q`-th moment, for every nonempty averaging set. With `q = 1`
the estimate has no finite mean, and with `q = 2` it has an infinite second moment. So the
thresholds `p / (p - 1)` and `2 p / (p - 2)` for `κ` are the lowest that these conditions allow. -/
theorem exists_moment_eq_top (hκ : 0 < κ) {p q : ℝ≥0∞} (hq : 1 ≤ q) (hqp : q < p)
    (hle : κ * (1 / q.toReal - 1 / p.toReal) ≤ 1) (hL : 1 ≤ L) :
    ∃ μ : Measure (ℕ → ℕ × ℕ),
      IsReplicate (ladder κ) (ladder κ ∥ₖ ladder κ) start L μ (fun t ω => ω t) ∧
      IsCoupling (ladder κ) (ladder κ ∥ₖ ladder κ) ∧
      ladder κ ∘ₘ Measure.dirac 0 = Measure.dirac 0 ∧
      (∀ t, eLpNorm (height κ p) p (chainLaw start (ladder κ) t) ≤ 1) ∧
      (∀ t : ℕ, 1 ≤ t → μ {ω | (t : ℕ∞) < meetingTime L (fun t ω => ω t) ω} ≤
        (L : ℝ≥0∞) ^ κ * (t : ℝ≥0∞) ^ (-κ)) ∧
      Tendsto (fun t => ∫ a, height κ p a ∂chainLaw start (ladder κ) t) atTop
        (𝓝 (∫ a, height κ p a ∂Measure.dirac 0)) ∧
      ∀ S : Finset ℕ, S.Nonempty →
        ∫⁻ ω, ‖replicateEstimate S L (fun t (ω : ℕ → ℕ × ℕ) => ω t) (height κ p) ω‖ₑ ^ q.toReal ∂μ =
          ∞ := by
  have := isMarkovKernel_ladder hκ
  obtain ⟨μ, hW, hind, hpast⟩ :=
    exists_isReplicate (ladder κ) (ladder κ ∥ₖ ladder κ) start L
  have := hW.isProbabilityMeasure
  have htail := fun (t : ℕ) (ht : 1 ≤ t) => tail_le hκ hL hW ht
  refine ⟨μ, hW, isCoupling hκ, ?_, eLpNorm_height_le hκ (hq.trans hqp.le), htail, ?_, ?_⟩
  · rw [Measure.dirac_bind (Kernel.measurable _), ladder_zero hκ]
  · rw [integral_dirac, height_zero]
    exact tendsto_mean hκ (hq.trans_lt hqp)
  rintro S ⟨l, hl⟩
  by_contra hfin
  set H := replicateEstimate S L (fun t (ω : ℕ → ℕ × ℕ) => ω t) (height κ p)
  have hqtop : q ≠ ∞ := hqp.ne_top
  have hq0 : 0 < q.toReal := ENNReal.toReal_pos (zero_lt_one.trans_le hq).ne' hqtop
  have hgrow : κ ≤ (1 + κ / p.toReal) * q.toReal := by
    have h1 : κ / q.toReal ≤ 1 + κ / p.toReal := by
      have : κ * (1 / q.toReal - 1 / p.toReal) = κ / q.toReal - κ / p.toReal := by ring
      linarith
    rwa [div_le_iff₀ hq0] at h1
  -- the paths that climb for `l + 2 J L` steps
  set s : ℕ → Set (ℕ → ℕ × ℕ) := fun J => climbing (l + 2 * J * L)
  have hs : ∀ J, μ (s J) = ((1 / 4 * alive κ (l + 2 * J * L) : ℝ≥0) : ℝ≥0∞) := fun J =>
    measure_climbing hκ hind hpast _
  have hsmall : Tendsto (fun J => μ (s J)) atTop (𝓝 0) := by
    have htime : Tendsto (fun J => l + 2 * J * L) atTop atTop :=
      tendsto_atTop_mono (fun J => by simp only [id]; nlinarith) tendsto_id
    have hlim := ((tendsto_alive hκ).comp htime).const_mul (1 / 4)
    rw [mul_zero] at hlim
    simp_rw [hs]
    exact ENNReal.tendsto_coe.2 hlim
  have hzero := tendsto_setLIntegral_zero hfin hsmall
  -- each of them contributes at least a fixed amount to the `q`-th moment
  set c : ℝ≥0 := ((S.card : ℝ≥0)⁻¹) ^ q.toReal * (1 / 4) * ((l + 2 * L + 1 : ℕ) : ℝ≥0) ^ (-κ)
  have hc : 0 < c := by
    have : (0 : ℝ≥0) < S.card := by exact_mod_cast Finset.card_pos.2 ⟨l, hl⟩
    positivity
  have hmeet : ∀ᵐ ω ∂μ, meetingTime L (fun t (ω : ℕ → ℕ × ℕ) => ω t) ω ≠ ⊤ :=
    IsReplicate.ae_meetingTime_ne_top (r := 2 / κ) (by positivity)
      (tsum_rpow_ne_top_of_power (κ := κ) (fun t => prob_le_one)
        (ENNReal.rpow_ne_top_of_nonneg hκ.le (ENNReal.natCast_ne_top L)) (by positivity)
        (by rw [mul_div_cancel₀ _ hκ.ne']; norm_num) htail)
  have hlower : ∀ J : ℕ, 1 ≤ J → (c : ℝ≥0∞) ≤ ∫⁻ ω in s J, ‖H ω‖ₑ ^ q.toReal ∂μ := fun J hJ => by
    set b : ℝ≥0 := ((S.card : ℝ≥0)⁻¹ * (J : ℝ≥0) ^ (1 + κ / p.toReal)) ^ q.toReal
    have hb : ∀ᵐ ω ∂μ, ω ∈ s J → (b : ℝ≥0∞) ≤ ‖H ω‖ₑ ^ q.toReal := by
      filter_upwards [ae_snd_zero hκ hW, hmeet] with ω h1 h2 hω
      have h3 := le_replicateEstimate (p := p) hκ hL hl hω
        (fun t => h1 t (by rw [hω 0 (Nat.zero_le _)])) h2
      rw [ENNReal.coe_rpow_of_nonneg _ hq0.le]
      refine ENNReal.rpow_le_rpow ?_ hq0.le
      rw [← ENNReal.ofReal_coe_nnreal]
      refine (ENNReal.ofReal_le_ofReal ?_).trans (Real.ofReal_le_eNorm _)
      simpa using h3
    have hcb : c ≤ b * (1 / 4 * alive κ (l + 2 * J * L)) := by
      calc c ≤ ((S.card : ℝ≥0)⁻¹) ^ q.toReal * (1 / 4) *
              ((J : ℝ≥0) ^ ((1 + κ / p.toReal) * q.toReal) * alive κ (l + 2 * J * L)) :=
            mul_le_mul_right (le_rpow_mul_alive hκ hgrow l hJ) _
        _ = _ := by simp only [b, NNReal.mul_rpow, ← NNReal.rpow_mul]; ring
    calc (c : ℝ≥0∞) ≤ b * μ (s J) := by rw [hs, ← ENNReal.coe_mul]; exact_mod_cast hcb
      _ = ∫⁻ _ in s J, (b : ℝ≥0∞) ∂μ := (setLIntegral_const _ _).symm
      _ ≤ _ := setLIntegral_mono_ae' (measurableSet_climbing _) hb
  have hlim := ge_of_tendsto hzero (eventually_atTop.2 ⟨1, hlower⟩)
  exact hc.ne' (by exact_mod_cast le_antisymm hlim zero_le)

end Telescopic.Ladder
