import Telescopic.Estimator.Existence
import Telescopic.Kernels.Example
import Telescopic.Meeting.Dropped
import Telescopic.Meeting.Floor
import Telescopic.Meeting.Limits
import Mathlib.Analysis.SpecialFunctions.Integrals.Basic

/-!
# Examples for the results on meeting times

The results assume a replicate with some properties. This file constructs replicates that have them:
one with bounded weights, one with unbounded weights, one whose cap stops a pair with a probability
strictly between 0 and 1, and one with a chain that seldom crosses.
-/

namespace Telescopic.Example

open MeasureTheory ProbabilityTheory Set Filter
open scoped ENNReal Topology unitInterval

/-- The weight `1 / 2 + u` at the point `u` of `[0, 1]`. -/
noncomputable def tilt (u : I) : ℝ≥0∞ := ENNReal.ofReal (1 / 2 + u)

/-- The weight `u ^ (-1 / 2)` at the point `u` of `[0, 1]`, which has no upper bound. Lean gives it
the value 0 at `u = 0`. -/
noncomputable def spike (u : I) : ℝ≥0∞ := ENNReal.ofReal ((u : ℝ) ^ (-1 / 2 : ℝ))

theorem measurable_tilt : Measurable tilt := by unfold tilt; fun_prop

theorem measurable_spike : Measurable spike := by unfold spike; fun_prop

theorem tilt_le (u : I) : tilt u ≤ 3 / 2 := by
  refine ENNReal.ofReal_le_of_le_toReal ?_
  rw [ENNReal.toReal_div, ENNReal.toReal_ofNat, ENNReal.toReal_ofNat]
  linarith [unitInterval.le_one u]

theorem le_tilt (u : I) : 1 / 2 ≤ tilt u := by
  refine (ENNReal.le_ofReal_iff_toReal_le (by simp) (by linarith [unitInterval.nonneg u])).2 ?_
  simp [unitInterval.nonneg u]

theorem lintegral_tilt : ∫⁻ u, tilt u = 1 := by
  have hint : IntegrableOn (fun x : ℝ => 1 / 2 + x) (Icc 0 1) :=
    (by fun_prop : Continuous fun x : ℝ => 1 / 2 + x).integrableOn_Icc
  refine (unitInterval.measurePreserving_subtypeVal.lintegral_comp_emb
    unitInterval.measurableEmbedding_subtypeVal fun x => ENNReal.ofReal (1 / 2 + x)).trans ?_
  rw [← ofReal_integral_eq_lintegral_ofReal hint
      (ae_restrict_of_forall_mem measurableSet_Icc fun x hx => by
        have := hx.1; change (0 : ℝ) ≤ 1 / 2 + x; linarith),
    integral_Icc_eq_integral_Ioc, ← intervalIntegral.integral_of_le zero_le_one,
    intervalIntegral.integral_add (by simp) (by simp), integral_id]
  norm_num

/-- The independence kernel that proposes uniformly on `[0, 1]` and has the weights `tilt`. -/
noncomputable def tiltStep : Kernel I I := independence volume fun e => tilt e.2 / tilt e.1

/-- The coupled step of `tiltStep`, with a shared proposal and a shared uniform. -/
noncomputable def tiltPair : Kernel (I × I) (I × I) :=
  sharedIndependence volume fun e => tilt e.2 / tilt e.1

theorem measurable_tilt_ratio : Measurable fun e : I × I => tilt e.2 / tilt e.1 := by
  have := measurable_tilt
  fun_prop

instance : IsMarkovKernel tiltStep := isMarkovKernel_independence measurable_tilt_ratio

instance : IsMarkovKernel tiltPair := isMarkovKernel_sharedIndependence measurable_tilt_ratio

theorem isCoupling_tilt : IsCoupling tiltStep tiltPair :=
  (couples_independence measurable_tilt_ratio).isCoupling

theorem two_thirds_le_tiltPair (x y : I) : 2 / 3 ≤ tiltPair (x, y) {p | p.1 = p.2} := by
  refine le_trans (le_of_eq ?_) (div_le_sharedIndependence measurable_tilt tilt_le x y)
  rw [lintegral_tilt, one_div, ENNReal.inv_div (by simp) (by simp)]

theorem one_sub_two_thirds : (1 : ℝ≥0∞) - 2 / 3 = 1 / 3 := by
  refine ENNReal.sub_eq_of_eq_add (by simp) ?_
  rw [← ENNReal.add_div, show (1 : ℝ≥0∞) + 2 = 3 by norm_num, ENNReal.div_self (by simp) (by simp)]

/-- An example with bounded weights. The proposal is uniform on `[0, 1]` and the target has the
density `1 / 2 + u`, so the largest weight is `3 / 2`. For every lag and every start there is a
replicate whose chains share the proposal and the uniform, and its pair has not met `n` steps after
the lag with probability at most `(1 / 3) ^ n`. -/
theorem exists_bounded_weights (π₀ : Measure I) [IsProbabilityMeasure π₀] (L : ℕ) :
    ∃ μ : Measure (ℕ → I × I), IsReplicate tiltStep tiltPair π₀ L μ (fun t ω => ω t) ∧
      ∀ n : ℕ, μ {ω | ((n + L : ℕ) : ℕ∞) < meetingTime L (fun t (ω : ℕ → I × I) => ω t) ω} ≤
        (1 / 3) ^ n := by
  obtain ⟨μ, hW, -, -⟩ := exists_isReplicate tiltStep tiltPair π₀ L
  exact ⟨μ, hW, fun n => one_sub_two_thirds ▸
    hW.measure_lt_meetingTime_le_geometric (fun x y _ => two_thirds_le_tiltPair x y) n⟩

/-- An example with unbounded weights. The proposal is uniform on `[0, 1]`, and the target has a
density proportional to `u ^ (-1 / 2)`. For every start that gives no mass to single points, every
lag `L ≥ 1` and every coupling there is a replicate, and no geometric rate bounds the probability
that its pair has not met. -/
theorem exists_unbounded_weights (π₀ : Measure I) [IsProbabilityMeasure π₀] [NullSingletonClass π₀]
    {L : ℕ} (hL : 1 ≤ L) {Q : Kernel (I × I) (I × I)} [IsMarkovKernel Q]
    (hQ : IsCoupling (independence volume fun e => spike e.2 / spike e.1) Q) :
    ∃ μ : Measure (ℕ → I × I),
      IsReplicate (independence volume fun e => spike e.2 / spike e.1) Q π₀ L μ (fun t ω => ω t) ∧
      ∀ C ρ : ℝ≥0∞, C ≠ ∞ → ρ < 1 → ∃ n : ℕ, C * ρ ^ n <
        μ {ω | ((n + L : ℕ) : ℕ∞) < meetingTime L (fun t (ω : ℕ → I × I) => ω t) ω} := by
  have hw := measurable_spike
  have hm : ∫⁻ u, spike u ≠ ∞ := by
    have hint : IntegrableOn (fun x : ℝ => x ^ (-1 / 2 : ℝ)) (Icc 0 1) := by
      rw [integrableOn_Icc_iff_integrableOn_Ioc,
        ← intervalIntegrable_iff_integrableOn_Ioc_of_le zero_le_one]
      exact intervalIntegral.intervalIntegrable_rpow' (by norm_num)
    exact ((unitInterval.measurePreserving_subtypeVal.lintegral_comp_emb
      unitInterval.measurableEmbedding_subtypeVal fun x =>
        ENNReal.ofReal (x ^ (-1 / 2 : ℝ))).trans_lt hint.lintegral_lt_top).ne
  have hlarge : ∀ M : ℝ≥0∞, M ≠ ∞ → (volume : Measure I) {u | M < spike u} ≠ 0 := by
    intro M hM
    obtain ⟨ε, hε, hsub⟩ := mem_nhdsGT_iff_exists_Ioo_subset.1
      ((tendsto_rpow_neg_nhdsGT_zero (by norm_num : (-1 / 2 : ℝ) < 0)).eventually_gt_atTop M.toReal)
    have hb : 0 < min ε 1 := lt_min hε one_pos
    refine ((?_ : 0 < volume (Ioo (0 : I) ⟨min ε 1, hb.le, min_le_right _ _⟩)).trans_le
      (measure_mono fun u hu => (ENNReal.lt_ofReal_iff_toReal_lt hM).2
        (hsub ⟨hu.1, lt_of_lt_of_le hu.2 (min_le_left _ _)⟩))).ne'
    simpa using hb
  have := isMarkovKernel_independence (ν := (volume : Measure I))
    (show Measurable fun e : I × I => spike e.2 / spike e.1 by fun_prop)
  obtain ⟨μ, hW, hind, -⟩ :=
    exists_isReplicate (independence volume fun e => spike e.2 / spike e.1) Q π₀ L
  exact ⟨μ, hW, fun C ρ hC hρ => exists_lt_independence_tail hw hm hlarge hL hQ hW hind hC hρ⟩

/-- The law on `[0, 1]` with the density `1 / 2 + u`. -/
noncomputable def tiltLaw : Measure I := volume.withDensity tilt

instance : IsProbabilityMeasure tiltLaw :=
  ⟨by rw [tiltLaw, withDensity_apply _ .univ, Measure.restrict_univ, lintegral_tilt]⟩

theorem invariant_tilt : tiltStep.Invariant tiltLaw := by
  have hone : (volume : Measure I).withDensity (fun _ => 1) = volume := withDensity_one
  have : IsProbabilityMeasure ((volume : Measure I).withDensity fun _ => 1) := by
    rw [hone]; infer_instance
  have h := isReversible_independence (μ := (volume : Measure I)) (q := fun _ => 1)
    measurable_tilt (fun _ => ENNReal.ofReal_ne_top) measurable_const (fun _ => ENNReal.one_ne_top)
  simp only [hone, div_one] at h
  exact Kernel.IsReversible.invariant (κ := tiltStep) h

theorem volume_le_tiltLaw : (volume : Measure I) ≤ (2 : ℝ≥0∞) • tiltLaw := by
  rw [tiltLaw, ← withDensity_smul _ measurable_tilt]
  conv_lhs => rw [← withDensity_one (μ := (volume : Measure I))]
  refine withDensity_mono (ae_of_all _ fun u => ?_)
  calc (1 : ℝ≥0∞) = 2 * (1 / 2) := by rw [one_div, ENNReal.mul_inv_cancel] <;> simp
    _ ≤ 2 * tilt u := by gcongr; exact le_tilt u

theorem tiltLaw_le_volume : tiltLaw ≤ (3 / 2 : ℝ≥0∞) • (volume : Measure I) := by
  rw [tiltLaw, ← withDensity_const]
  exact withDensity_mono (ae_of_all _ tilt_le)

theorem tilt_tail_pos {L : ℕ} {μ : Measure (ℕ → I × I)} {W : ℕ → (ℕ → I × I) → I × I}
    (hW : IsReplicate tiltStep tiltPair volume L μ W)
    (hind : μ.map (W 0) = (volume : Measure I).prod volume) (n : ℕ) :
    0 < μ {ω | ((n + L : ℕ) : ℕ∞) < meetingTime L W ω} := by
  have hle : tiltLaw ≤ (3 / 2 : ℝ≥0∞) • chainLaw volume tiltStep L := by
    generalize L = s
    induction s with
    | zero => exact tiltLaw_le_volume
    | succ s ih =>
      have := comp_le_smul ih tiltStep
      rwa [invariant_tilt.def] at this
  have htail := independence_tail_ge measurable_tilt isCoupling_tilt hW hind n
  refine lt_of_lt_of_le (pos_iff_ne_zero.2 fun h0 => ?_) htail
  have hm : Measurable fun x => (1 - (∫⁻ v, tilt v) / tilt x) ^ n := by
    have := measurable_tilt
    fun_prop
  -- otherwise the weight would be at most 1 almost everywhere
  have h1 := (Measure.absolutelyContinuous_of_le_smul volume_le_tiltLaw).ae_le
    ((Measure.absolutelyContinuous_of_le_smul hle).ae_le ((lintegral_eq_zero_iff hm).1 h0))
  have h2 : ∀ᵐ u : I, u ∉ Ioi (⟨1 / 2, by norm_num, by norm_num⟩ : I) := by
    filter_upwards [h1] with u hu hmem
    have hlt : 1 < tilt u := by
      have : (1 / 2 : ℝ) < u := hmem
      exact ENNReal.one_lt_ofReal.2 (by linarith)
    refine absurd (eq_zero_of_pow_eq_zero hu) (tsub_pos_of_lt ?_).ne'
    rw [lintegral_tilt, one_div]
    exact ENNReal.inv_lt_one.2 hlt
  have h3 := measure_eq_zero_iff_ae_notMem.2 h2
  rw [unitInterval.volume_Ioi] at h3
  norm_num at h3

/-- An example for the distances and the cap. The chain is the one of `exists_bounded_weights`,
started from the uniform law. For every lag `L ≥ 1`, every nonempty set of averaged times and every
cap `c > L` that is at least each of them, there is a replicate whose pair is stopped at the cap
with a probability strictly between 0 and 1. It satisfies the total variation bound and, for the
function `u`, the Wasserstein bound at every time. It also satisfies both bounds on the bias that
the cap causes in the estimate of the mean of `u`. -/
theorem exists_distance_and_cap {L : ℕ} (hL : 1 ≤ L) {S : Finset ℕ} (hS : S.Nonempty) {c : ℕ}
    (hc : ∀ l ∈ S, l ≤ c) (hLc : L < c) :
    ∃ (μ : Measure (ℕ → I × I)) (W : ℕ → (ℕ → I × I) → I × I),
      IsReplicate tiltStep tiltPair volume L μ W ∧
      0 < μ {ω | (c : ℕ∞) < meetingTime L W ω} ∧ μ {ω | (c : ℕ∞) < meetingTime L W ω} < 1 ∧
      (∀ t, variation (chainLaw volume tiltStep t) tiltLaw ≤
        ∑' j : ℕ, μ {ω | ((t + (j + 1) * L : ℕ) : ℕ∞) < meetingTime L W ω}) ∧
      (∀ t, edist (∫ u, (u : ℝ) ∂chainLaw volume tiltStep t) (∫ u, (u : ℝ) ∂tiltLaw) ≤
        ∑' j : ℕ, ∫⁻ ω, edist (W (t + (j + 1) * L) ω).1 (W (t + (j + 1) * L) ω).2 ∂μ) ∧
      edist (∫ ω, cappedEstimate S L c W (fun u => (u : ℝ)) ω ∂μ) (∫ u, (u : ℝ) ∂tiltLaw) ≤
        2 * ∑' j : ℕ, μ {ω | ((c + j * L : ℕ) : ℕ∞) < meetingTime L W ω} ∧
      |∫ ω, replicateEstimate S L W (fun u => (u : ℝ)) ω ∂μ[|{ω | meetingTime L W ω ≤ c}] -
          ∫ u, (u : ℝ) ∂tiltLaw| ≤
        √Var[replicateEstimate S L W (fun u => (u : ℝ)); μ] *
          √(μ.real {ω | (c : ℕ∞) < meetingTime L W ω} /
            μ.real {ω | meetingTime L W ω ≤ c}) := by
  have hQ := isCoupling_tilt
  have hB := volume_le_tiltLaw
  have hinv : tiltStep ∘ₘ tiltLaw = tiltLaw := invariant_tilt
  have hfloor : ∀ x y : I, x ≠ y → 2 / 3 ≤ tiltPair (x, y) {p | p.1 = p.2} :=
    fun x y _ => two_thirds_le_tiltPair x y
  have hrate : (1 : ℝ≥0∞) - 2 / 3 < 1 := by
    rw [one_sub_two_thirds]; exact ENNReal.div_lt_of_lt_mul (by norm_num)
  obtain ⟨μ, hW, hind, -⟩ := exists_isReplicate tiltStep tiltPair volume L
  obtain ⟨μ', hW', hind', -⟩ := exists_isReplicate tiltStep tiltPair tiltLaw 0
  have := hW.isProbabilityMeasure
  have hmeet : Tendsto (fun t : ℕ => μ' {ω | (t : ℕ∞) <
      meetingTime 0 (fun t (ω : ℕ → I × I) => ω t) ω}) atTop (𝓝 0) :=
    tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds
      (ENNReal.tendsto_pow_atTop_nhds_zero_of_lt_one hrate) (fun _ => zero_le)
      (hW'.measure_lt_meetingTime_le_geometric hfloor)
  have hbound : ∀ u : I, ‖(u : ℝ)‖ ≤ 1 := fun u => by
    rw [Real.norm_of_nonneg (unitInterval.nonneg u)]; exact unitInterval.le_one u
  have hmem : ∀ (ρ : Measure I) [IsProbabilityMeasure ρ], MemLp (fun u : I => (u : ℝ)) ∞ ρ :=
    fun ρ _ => .of_bound (by fun_prop) 1 (ae_of_all _ hbound)
  have hlim := IsReplicate.tendsto_integral_chainLaw hQ hW' hind' hinv (by simp) hB (by simp)
    (hmem tiltLaw) hmeet
  have hint : ∀ t, Integrable (fun u : I => (u : ℝ)) (chainLaw volume tiltStep t) := fun t =>
    (hmem _).integrable le_top
  have hlt : μ {ω | (c : ℕ∞) < meetingTime L (fun t (ω : ℕ → I × I) => ω t) ω} < 1 := by
    have h := hW.measure_lt_meetingTime_le_geometric hfloor (c - L)
    rw [Nat.sub_add_cancel hLc.le] at h
    exact h.trans_lt (pow_lt_one₀ zero_le hrate (by omega))
  have hLip : LipschitzWith 1 fun u : I => (u : ℝ) := LipschitzWith.subtypeVal _
  have hcap := hW.edist_integral_cappedEstimate_le hQ hL hS hc hint hlim (C := 1) fun u => by
    simpa [← ofReal_norm] using hbound u
  rw [mul_one] at hcap
  have hnorm : ∀ t, eLpNorm (fun u : I => (u : ℝ)) ∞ (chainLaw volume tiltStep t) ≤ 1 := fun t => by
    rw [eLpNorm_exponent_top (by fun_prop)]
    simpa using eLpNormEssSup_le_of_ae_bound (ae_of_all (chainLaw volume tiltStep t) hbound)
  obtain ⟨hmemH, hmean⟩ := hW.memLp_and_integral_of_meeting_floor hQ hL hS one_le_two
    (by simp) ENNReal.one_ne_top (ENNReal.div_pos (by simp) (by simp)) hfloor hnorm hlim
  have hmet : μ {ω | meetingTime L (fun t (ω : ℕ → I × I) => ω t) ω ≤ c} ≠ 0 := fun h0 => by
    have hone := prob_compl_eq_one_sub (μ := μ)
      (hW.measurable_meetingTime (.of_discrete (s := Iic (c : ℕ∞))))
    rw [show meetingTime L _ ⁻¹' Iic (c : ℕ∞) = {ω | meetingTime L _ ω ≤ c} from rfl, h0, tsub_zero,
      Set.compl_ofPred] at hone
    simp only [not_le] at hone
    exact hlt.ne hone
  have hdrop := hW.abs_integral_dropped_sub_le hmemH c hmet
  rw [hmean] at hdrop
  have hTV := hW.variation_le_of_invariant hQ hL hW' hind' hinv (by simp) hB hmeet
  have hW1 := hW.edist_integral_le_of_lipschitz hQ hL hint hlim hLip
  refine ⟨μ, fun t ω => ω t, hW, ?_, hlt, ?_, ?_, ?_, ?_⟩
  · simpa only [Nat.sub_add_cancel hLc.le] using tilt_tail_pos hW hind (c - L)
  · exact hTV
  · intro t
    have := hW1 t
    simp only at this ⊢
    exact this
  · exact hcap
  · exact hdrop

/-- The chain on two states that changes its state with probability `δ`. -/
noncomputable def flipChain (δ : I) : Kernel Bool Bool :=
  Kernel.ofFunOfCountable fun b => (volume : Measure I).map fun u => if u < δ then !b else b

instance (δ : I) : IsMarkovKernel (flipChain δ) :=
  ⟨fun _ => inferInstanceAs (IsProbabilityMeasure ((volume : Measure I).map _))⟩

theorem flipChain_not (δ : I) (b : Bool) : flipChain δ b {!b} = ENNReal.ofReal δ := by
  refine (Measure.map_apply (.ite measurableSet_Iio measurable_const measurable_const)
    (measurableSet_singleton _)).trans ?_
  rw [← unitInterval.volume_Iio]
  congr 1
  ext u
  by_cases h : u < δ <;> simp [h]

theorem invariant_flipChain (δ : I) {π : Measure Bool} (hπ : ∀ b, π {b} = 1 / 2) :
    (flipChain δ).Invariant π := by
  refine Measure.ext_of_singleton fun b => ?_
  have hflip : flipChain δ (!b) {b} = flipChain δ b {b}ᶜ := by
    rw [show ({b} : Set Bool)ᶜ = {!b} by ext c; cases b <;> simp, flipChain_not]
    simpa using flipChain_not δ (!b)
  have h1 : flipChain δ b {b} + flipChain δ (!b) {b} = 1 := by
    rw [hflip, measure_add_measure_compl (measurableSet_singleton b), measure_univ]
  have h2 : flipChain δ true {b} + flipChain δ false {b} = 1 := by
    cases b <;> simpa [add_comm] using h1
  rw [Measure.bind_apply (measurableSet_singleton b) (Kernel.aemeasurable _), lintegral_fintype,
    Fintype.sum_bool, hπ, hπ, hπ, ← add_mul, h2, one_mul]

/-- The uniform law on two states. -/
noncomputable def coin : Measure Bool :=
  (1 / 2 : ℝ≥0∞) • Measure.dirac true + (1 / 2 : ℝ≥0∞) • Measure.dirac false

theorem coin_singleton (b : Bool) : coin {b} = 1 / 2 := by
  cases b <;> simp [coin]

instance : IsProbabilityMeasure coin := ⟨by simp [coin, ENNReal.inv_two_add_inv_two]⟩

/-- An example of a slow chain. Two chains on two states start independently and uniformly, and each
changes its state with probability `δ` at every step. For every coupling, one of which moves the
chains independently, there is a replicate. The probability that its pair has not met `n` steps
after the lag is at least `1 / 2 - δ (2 n + L)`. -/
theorem exists_slow_chain (δ : I) {Q : Kernel (Bool × Bool) (Bool × Bool)} [IsMarkovKernel Q]
    (hQ : IsCoupling (flipChain δ) Q) (L : ℕ) :
    ∃ μ : Measure (ℕ → Bool × Bool), IsReplicate (flipChain δ) Q coin L μ (fun t ω => ω t) ∧
      μ.map (fun ω => ω 0) = coin.prod coin ∧ ∀ n : ℕ, 1 / 2 ≤
        μ {ω | ((n + L : ℕ) : ℕ∞) < meetingTime L (fun t (ω : ℕ → Bool × Bool) => ω t) ω} +
          ENNReal.ofReal δ * (2 * n + L) := by
  obtain ⟨μ, hW, hind, -⟩ := exists_isReplicate (flipChain δ) Q coin L
  refine ⟨μ, hW, hind, fun n => ?_⟩
  have hmain := hW.two_mul_le_of_crossing hQ hind (invariant_flipChain δ coin_singleton) (B := 1)
    (by rw [one_smul]) (measurableSet_singleton true) n
  rw [show ({true} : Set Bool)ᶜ = {!true} by ext c; cases c <;> simp, lintegral_singleton,
    flipChain_not, coin_singleton, coin_singleton] at hmain
  have h2 : (2 : ℝ≥0∞) * (1 / 2) = 1 := by rw [one_div, ENNReal.mul_inv_cancel] <;> simp
  rwa [h2, one_mul, mul_one, mul_comm _ (1 / 2 : ℝ≥0∞), ← mul_assoc, h2, one_mul] at hmain

end Telescopic.Example
