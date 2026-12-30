# Statements

Written by `Statements.lean`. Edit the docstrings in the Lean files.

## Telescopic.Estimator.Weights

### `Telescopic.averagingTimes`
<!-- Telescopic.averagingTimes | 9618167354848000227 | 13975765523169233246 -->

The averaging set `S = {k, k + s, k + 2 s, ...} ∩ [k, m]` for `thin = s`.

```lean
Telescopic.averagingTimes (k m s : ℕ) : Finset ℕ :=
  {l ∈ Finset.Icc k m | s ∣ l - k}
```

### `Telescopic.lagCount`
<!-- Telescopic.lagCount | 4843050501026573174 | 15493239389761489296 -->

The number of averaged times `l ∈ S` with `l ≤ t - L` and `L ∣ t - l`. The weight `c_t` of the
difference at time `t` is this count divided by the size of `S`.

```lean
Telescopic.lagCount (S : Finset ℕ) (L t : ℕ) : ℕ :=
  {l ∈ S | l + L ≤ t ∧ L ∣ t - l}.card
```

### `Telescopic.codeCount`
<!-- Telescopic.codeCount | 18005594101567895019 | 13126699914203967100 -->

The count as `correction_coefficients` computes it, line by line, with `inv` in the place of
`pow(thin // g, -1, period)`.

```lean
Telescopic.codeCount (k m L s inv t : ℕ) : ℕ :=
  have g := s.gcd L;
have period := L / g;
have offset := t - k;
have first := offset / g % period * inv % period;
have last := min ((m - k) / s) ((t - L - k) / s);
if (g ∣ offset ∧ k + L ≤ t) ∧ first ≤ last then (last - first) / period + (1 : ℕ) else (0 : ℕ)
```

### `Telescopic.card_averagingTimes`
<!-- Telescopic.card_averagingTimes | 16943810458038356873 | 14917177650509594746 -->

The averaging set has `(m - k) / s + 1` elements, the length of Python's
`range(k, m + 1, s)`.

```lean
Telescopic.card_averagingTimes {k m s : ℕ} (hkm : k ≤ m) (hs : (1 : ℕ) ≤ s) :
  (Telescopic.averagingTimes k m s).card = (m - k) / s + (1 : ℕ)
```

Rests on: `Telescopic.averagingTimes`

### `Telescopic.modEq_iff_residue`
<!-- Telescopic.modEq_iff_residue | 618756703 | 18388943329500237084 -->

If `gcd s L` divides `o`, the solutions `j` of `j s ≡ o (mod L)` form one residue class modulo
`L / gcd s L`, that of `(o / gcd s L) * inv` with `inv` an inverse of `s / gcd s L`. Otherwise there
are none.

```lean
Telescopic.modEq_iff_residue {s L o j inv : ℕ} (hL : (1 : ℕ) ≤ L)
  (hinv : s / s.gcd L * inv ≡ (1 : ℕ) [MOD L / s.gcd L]) :
  j * s ≡ o [MOD L] ↔ s.gcd L ∣ o ∧ j ≡ o / s.gcd L % (L / s.gcd L) * inv [MOD L / s.gcd L]
```

### `Telescopic.card_residue`
<!-- Telescopic.card_residue | 1055094173 | 17090893874002215022 -->

The number of `j ≤ n` in a residue class modulo `p`, for a representative `a < p`.

```lean
Telescopic.card_residue {p a n : ℕ} (hp : (0 : ℕ) < p) (ha : a < p) :
  {j ∈ Finset.range (n + (1 : ℕ)) | j ≡ a [MOD p]}.card = if a ≤ n then (n - a) / p + (1 : ℕ) else (0 : ℕ)
```

### `Telescopic.codeCount_eq_lagCount`
<!-- Telescopic.codeCount_eq_lagCount | 748465388702224974 | 11596401501813125986 -->

**The constant-time computation is correct.** For every `k ≤ m`, lag `L ≥ 1`, `thin = s ≥ 1`
and time `t`, the formula of `correction_coefficients` gives the count in the definition of the
weight, provided that `inv` is an inverse of `s / gcd s L` modulo `L / gcd s L`, which
`pow(·, -1, ·)` returns.

```lean
Telescopic.codeCount_eq_lagCount {k m L s inv t : ℕ} (hkm : k ≤ m) (hL : (1 : ℕ) ≤ L) (hs : (1 : ℕ) ≤ s)
  (hinv : s / s.gcd L * inv ≡ (1 : ℕ) [MOD L / s.gcd L]) :
  Telescopic.codeCount k m L s inv t = Telescopic.lagCount (Telescopic.averagingTimes k m s) L t
```

Rests on: `Telescopic.codeCount`, `Telescopic.lagCount`, `Telescopic.averagingTimes`

### `Telescopic.lagCount_eq_closedForm`
<!-- Telescopic.lagCount_eq_closedForm | 9475782139765296971 | 12614946206507143337 -->

**The closed form in Theory is correct.** With `thin = 1` and `t ≥ k + L`, the count is
`v_t = ⌊(t - k) / L⌋ - ⌈max(L, t - m) / L⌉ + 1`.

```lean
Telescopic.lagCount_eq_closedForm {k m L t : ℕ} (hkm : k ≤ m) (hL : (1 : ℕ) ≤ L) (ht : k + L ≤ t) :
  ↑(Telescopic.lagCount (Telescopic.averagingTimes k m (1 : ℕ)) L t) =
    ↑((t - k) ⌊/⌋ L) - ↑(max L (t - m) ⌈/⌉ L) + (1 : ℤ)
```

Rests on: `Telescopic.lagCount`, `Telescopic.averagingTimes`

### `Telescopic.lagCount_lag_one`
<!-- Telescopic.lagCount_lag_one | 15992902526996498003 | 7017121518520576525 -->

With lag 1 and `thin = 1`, the weight is `min(1, (t - k) / (m - k + 1))` (Jacob, O'Leary and
Atchadé 2020, equation 2.1), here multiplied by `m - k + 1`.

```lean
Telescopic.lagCount_lag_one {k m t : ℕ} (hkm : k ≤ m) (ht : k + (1 : ℕ) ≤ t) :
  Telescopic.lagCount (Telescopic.averagingTimes k m (1 : ℕ)) (1 : ℕ) t = min (m - k + (1 : ℕ)) (t - k)
```

Rests on: `Telescopic.lagCount`, `Telescopic.averagingTimes`

## Telescopic.Estimator.Average

### `Telescopic.lagDiff`
<!-- Telescopic.lagDiff | 13079701880716184095 | 6359587744863637717 -->

The difference `Δ_t = h (X t) - h (Y (t - L))`.

```lean
Telescopic.lagDiff.{u_1, u_2} {E : Type u_1} {F : Type u_2} [AddCommGroup F] (L : ℕ) (x y : ℕ → E) (h : E → F) (t : ℕ) :
  F :=
  h (x t) - h (y (t - L))
```

### `Telescopic.singleTime`
<!-- Telescopic.singleTime | 4076266723299855928 | 8961851412295737560 -->

The single-time estimator `H_l = h (X l) + ∑_{j ≥ 1} Δ_{l + j L}`, where the sum takes the
times `l + j L` before the meeting time `τ`.

```lean
Telescopic.singleTime.{u_1, u_2} {E : Type u_1} {F : Type u_2} [AddCommGroup F] (L τ : ℕ) (x y : ℕ → E) (h : E → F)
  (l : ℕ) : F :=
  h (x l) + ∑ j ∈ Finset.Icc (1 : ℕ) τ with l + j * L < τ, Telescopic.lagDiff L x y h (l + j * L)
```

Rests on: `Telescopic.lagDiff`

### `Telescopic.estimate`
<!-- Telescopic.estimate | 3264436414847222938 | 5291522358420496945 -->

The estimate of one replicate as the engine records it: `h` at the averaged states with weight
`1 / |S|`, and `Δ_t` with weight `c_t` for each time `t` with `L ≤ t < τ`.

```lean
Telescopic.estimate.{u_1, u_2} {E : Type u_1} {F : Type u_2} [AddCommGroup F] [_root_.Module ℝ F] (S : Finset ℕ)
  (L τ : ℕ) (x y : ℕ → E) (h : E → F) : F :=
  ∑ l ∈ S, (↑S.card)⁻¹ • h (x l) +
  ∑ t ∈ Finset.Ico L τ, (↑(Telescopic.lagCount S L t) / ↑S.card) • Telescopic.lagDiff L x y h t
```

Rests on: `Telescopic.lagCount`, `Telescopic.lagDiff`

### `Telescopic.estimate_eq_average`
<!-- Telescopic.estimate_eq_average | 16948496536765044250 | 1776463648013060161 -->

**The recorded estimate is the average of the single-time estimators.** This holds for every
pair of paths, every averaging set `S`, every lag `L ≥ 1` and every meeting time.

```lean
Telescopic.estimate_eq_average.{u_1, u_2} {E : Type u_1} {F : Type u_2} [AddCommGroup F] [_root_.Module ℝ F]
  (S : Finset ℕ) {L : ℕ} (hL : (1 : ℕ) ≤ L) (τ : ℕ) (x y : ℕ → E) (h : E → F) :
  Telescopic.estimate S L τ x y h = (↑S.card)⁻¹ • ∑ l ∈ S, Telescopic.singleTime L τ x y h l
```

Rests on: `Telescopic.estimate`, `Telescopic.lagCount`, `Telescopic.lagDiff`, `Telescopic.singleTime`

### `Telescopic.estimate_const`
<!-- Telescopic.estimate_const | 9884786877994606749 | 13670369979337095070 -->

The weights of a replicate's signed measure sum to 1: the estimate of a constant is that
constant.

```lean
Telescopic.estimate_const.{u_1, u_2} {E : Type u_1} {F : Type u_2} [AddCommGroup F] [_root_.Module ℝ F] {S : Finset ℕ}
  (hS : S.Nonempty) (L τ : ℕ) (x y : ℕ → E) (c : F) : (Telescopic.estimate S L τ x y fun x => c) = c
```

Rests on: `Telescopic.estimate`, `Telescopic.lagCount`, `Telescopic.lagDiff`

### `Telescopic.estimate_add_smul`
<!-- Telescopic.estimate_add_smul | 14874021377110451216 | 14676517332226761443 -->

The estimate is linear in the test function, so one stored signed measure serves every `h`.

```lean
Telescopic.estimate_add_smul.{u_1, u_2} {E : Type u_1} {F : Type u_2} [AddCommGroup F] [_root_.Module ℝ F]
  (S : Finset ℕ) (L τ : ℕ) (x y : ℕ → E) (a : ℝ) (g h : E → F) :
  (Telescopic.estimate S L τ x y fun z => a • g z + h z) =
    a • Telescopic.estimate S L τ x y g + Telescopic.estimate S L τ x y h
```

Rests on: `Telescopic.estimate`, `Telescopic.lagCount`, `Telescopic.lagDiff`

### `Telescopic.cost_eq`
<!-- Telescopic.cost_eq | 540427812 | 5994699215135031009 -->

The cost that `Replicates.cost` reports, `max(τ, m) + τ - L`, is the count in Theory:
`L` single steps, `τ - L` coupled steps that count twice, and `max(0, m - τ)` single steps.

```lean
Telescopic.cost_eq {L τ m : ℕ} (h : L ≤ τ) : τ + max τ m - L = L + (2 : ℕ) * (τ - L) + (m - τ)
```

## Telescopic.Estimator.Run

### `Telescopic.IsCoupling`
<!-- Telescopic.IsCoupling | 13476202482149410900 | 12446629707972076010 -->

What the engine needs of `coupled_step`: from two different states, the first state alone moves
by `P` and so does the second. Nothing is asked of a pair of equal states, since the engine never
calls `coupled_step` on one.

```lean
Telescopic.IsCoupling.{u_1} {E : Type u_1} [MeasurableSpace E] (P : ProbabilityTheory.Kernel E E)
  (Q : ProbabilityTheory.Kernel (E × E) (E × E)) : Prop
Telescopic.IsCoupling.mk.{u_1} {E : Type u_1} [MeasurableSpace E] {P : ProbabilityTheory.Kernel E E}
  {Q : ProbabilityTheory.Kernel (E × E) (E × E)}
  (fst : ∀ (x y : E), x ≠ y → MeasureTheory.Measure.map Prod.fst (Q (x, y)) = P x)
  (snd : ∀ (x y : E), x ≠ y → MeasureTheory.Measure.map Prod.snd (Q (x, y)) = P y) : Telescopic.IsCoupling P Q
```

### `Telescopic.isCoupling_parallelComp`
<!-- Telescopic.isCoupling_parallelComp | 14000586662368473366 | 6740462574756356567 -->

Moving the two chains independently is a coupling.

```lean
Telescopic.isCoupling_parallelComp.{u_1} {E : Type u_1} [MeasurableSpace E] (P : ProbabilityTheory.Kernel E E)
  [ProbabilityTheory.IsMarkovKernel P] : Telescopic.IsCoupling P (P.parallelComp P)
```

Rests on: `Telescopic.IsCoupling`

### `Telescopic.chainLaw`
<!-- Telescopic.chainLaw | 6282981279485698757 | 3104400451907690551 -->

The law of `X t`, and of `Y t`: the initial distribution moved `t` times by `P`.

```lean
Telescopic.chainLaw.{u_1} {E : Type u_1} [MeasurableSpace E] (π₀ : MeasureTheory.Measure E)
  (P : ProbabilityTheory.Kernel E E) : ℕ → MeasureTheory.Measure E
∀ {E : Type u_1} [inst : MeasurableSpace E] (π₀ : MeasureTheory.Measure E) (P : ProbabilityTheory.Kernel E E),
  Telescopic.chainLaw π₀ P (0 : ℕ) = π₀
∀ {E : Type u_1} [inst : MeasurableSpace E] (π₀ : MeasureTheory.Measure E) (P : ProbabilityTheory.Kernel E E) (t : ℕ),
  Telescopic.chainLaw π₀ P t.succ = (Telescopic.chainLaw π₀ P t).bind ⇑P
```

### `Telescopic.map_comp_of_map_eq_comap`
<!-- Telescopic.map_comp_of_map_eq_comap | 641561568 | 3839899137136028771 -->

If one step by `K` moves the function `f` of the state by the kernel `R`, then it moves the law
of `f` by `R`.

```lean
Telescopic.map_comp_of_map_eq_comap.{u_1, u_2} {E : Type u_1} [MeasurableSpace E] {G : Type u_2} [MeasurableSpace G]
  {K : ProbabilityTheory.Kernel G G} {R : ProbabilityTheory.Kernel E E} {f : G → E} (hf : Measurable f)
  (h : K.map f = R.comap f hf) (ρ : MeasureTheory.Measure G) :
  MeasureTheory.Measure.map f (ρ.bind ⇑K) = (MeasureTheory.Measure.map f ρ).bind ⇑R
```

### `Telescopic.laneStep`
<!-- Telescopic.laneStep | 10348160788189224333 | 5531424254828813770 -->

One iteration of the engine on a lane, from time `t` to `t + 1`. Before the lag, the first
chain moves alone. After it, a pair of equal states moves together by one draw of `P`, and a pair
of different states moves by `coupled_step`.

```lean
Telescopic.laneStep.{u_1} {E : Type u_1} [MeasurableSpace E] [MeasurableEq E] (P : ProbabilityTheory.Kernel E E)
  (Q : ProbabilityTheory.Kernel (E × E) (E × E)) (L t : ℕ) : ProbabilityTheory.Kernel (E × E) (E × E) :=
  if t < L then P.parallelComp ProbabilityTheory.Kernel.id
else ProbabilityTheory.Kernel.piecewise ⋯ ((P.map fun x => (x, x)).comap Prod.fst ⋯) Q
```

### `Telescopic.IsReplicate`
<!-- Telescopic.IsReplicate | 8654250812352399242 | 6800636553207424989 -->

`W` is a replicate: the pair starts with both states drawn from `π₀`, and moves from each time
to the next by the engine's iteration. The two initial states may depend on each other. The engine
draws them independently, which is one such case. The structure fixes the joint law of consecutive
pairs. The results with conditions on the target also assume independent initial states.

```lean
Telescopic.IsReplicate.{u_1, u_2} {E : Type u_1} [MeasurableSpace E] [MeasurableEq E] {Ω : Type u_2} [MeasurableSpace Ω]
  (P : ProbabilityTheory.Kernel E E) (Q : ProbabilityTheory.Kernel (E × E) (E × E)) (π₀ : MeasureTheory.Measure E)
  (L : ℕ) (μ : MeasureTheory.Measure Ω) (W : ℕ → Ω → E × E) : Prop
Telescopic.IsReplicate.mk.{u_1, u_2} {E : Type u_1} [MeasurableSpace E] [MeasurableEq E] {Ω : Type u_2}
  [MeasurableSpace Ω] {P : ProbabilityTheory.Kernel E E} {Q : ProbabilityTheory.Kernel (E × E) (E × E)}
  {π₀ : MeasureTheory.Measure E} {L : ℕ} {μ : MeasureTheory.Measure Ω} {W : ℕ → Ω → E × E}
  (measurable : ∀ (t : ℕ), Measurable (W t)) (fst_zero : MeasureTheory.Measure.map (fun ω => (W (0 : ℕ) ω).1) μ = π₀)
  (snd_zero : MeasureTheory.Measure.map (fun ω => (W (0 : ℕ) ω).2) μ = π₀)
  (step :
    ∀ (t : ℕ),
      MeasureTheory.Measure.map (fun ω => (W t ω, W (t + (1 : ℕ)) ω)) μ =
        (MeasureTheory.Measure.map (W t) μ).compProd (Telescopic.laneStep P Q L t)) :
  Telescopic.IsReplicate P Q π₀ L μ W
```

Rests on: `Telescopic.laneStep`

### `Telescopic.IsReplicate.map_comp_succ`
<!-- Telescopic.IsReplicate.map_comp_succ | 5859697449924614846 | 6161957771143710950 -->

If a function `f` of the pair moves by the kernel `R` in one iteration, so does its law.

```lean
Telescopic.IsReplicate.map_comp_succ.{u_1, u_2} {E : Type u_1} [MeasurableSpace E] [MeasurableEq E] {Ω : Type u_2}
  [MeasurableSpace Ω] {P : ProbabilityTheory.Kernel E E} {Q : ProbabilityTheory.Kernel (E × E) (E × E)}
  {π₀ : MeasureTheory.Measure E} {L : ℕ} {μ : MeasureTheory.Measure Ω} {W : ℕ → Ω → E × E}
  [ProbabilityTheory.IsMarkovKernel P] [ProbabilityTheory.IsMarkovKernel Q] [MeasureTheory.IsProbabilityMeasure π₀]
  (hW : Telescopic.IsReplicate P Q π₀ L μ W) {t : ℕ} {f : E × E → E} (hf : Measurable f)
  {R : ProbabilityTheory.Kernel E E} (hstep : (Telescopic.laneStep P Q L t).map f = R.comap f hf) :
  MeasureTheory.Measure.map (fun ω => f (W (t + (1 : ℕ)) ω)) μ =
    (MeasureTheory.Measure.map (fun ω => f (W t ω)) μ).bind ⇑R
```

Rests on: `Telescopic.IsReplicate`, `Telescopic.laneStep`

### `Telescopic.IsReplicate.map_fst`
<!-- Telescopic.IsReplicate.map_fst | 8732565283034119351 | 4300866664846756505 -->

**The law of the first chain:** at every time `t`, `X t` has the law `π₀ Pᵗ`.

```lean
Telescopic.IsReplicate.map_fst.{u_1, u_2} {E : Type u_1} [MeasurableSpace E] [MeasurableEq E] {Ω : Type u_2}
  [MeasurableSpace Ω] {P : ProbabilityTheory.Kernel E E} {Q : ProbabilityTheory.Kernel (E × E) (E × E)}
  {π₀ : MeasureTheory.Measure E} {L : ℕ} {μ : MeasureTheory.Measure Ω} {W : ℕ → Ω → E × E}
  [ProbabilityTheory.IsMarkovKernel P] [ProbabilityTheory.IsMarkovKernel Q] [MeasureTheory.IsProbabilityMeasure π₀]
  (hQ : Telescopic.IsCoupling P Q) (hW : Telescopic.IsReplicate P Q π₀ L μ W) (t : ℕ) :
  MeasureTheory.Measure.map (fun ω => (W t ω).1) μ = Telescopic.chainLaw π₀ P t
```

Rests on: `Telescopic.IsCoupling`, `Telescopic.IsReplicate`, `Telescopic.laneStep`, `Telescopic.chainLaw`

### `Telescopic.IsReplicate.map_snd`
<!-- Telescopic.IsReplicate.map_snd | 2596895668000167115 | 12520882354838591401 -->

**The law of the second chain:** at every time `t`, `Y t` has the law `π₀ Pᵗ`, the same as
`X t`.

```lean
Telescopic.IsReplicate.map_snd.{u_1, u_2} {E : Type u_1} [MeasurableSpace E] [MeasurableEq E] {Ω : Type u_2}
  [MeasurableSpace Ω] {P : ProbabilityTheory.Kernel E E} {Q : ProbabilityTheory.Kernel (E × E) (E × E)}
  {π₀ : MeasureTheory.Measure E} {L : ℕ} {μ : MeasureTheory.Measure Ω} {W : ℕ → Ω → E × E}
  [ProbabilityTheory.IsMarkovKernel P] [ProbabilityTheory.IsMarkovKernel Q] [MeasureTheory.IsProbabilityMeasure π₀]
  (hQ : Telescopic.IsCoupling P Q) (hW : Telescopic.IsReplicate P Q π₀ L μ W) (t : ℕ) :
  MeasureTheory.Measure.map (fun ω => (W (t + L) ω).2) μ = Telescopic.chainLaw π₀ P t
```

Rests on: `Telescopic.IsCoupling`, `Telescopic.IsReplicate`, `Telescopic.laneStep`, `Telescopic.chainLaw`

### `Telescopic.IsReplicate.ae_step`
<!-- Telescopic.IsReplicate.ae_step | 17260571842928691035 | 6582518867892411779 -->

What holds with probability 1 for one iteration from every pair of states holds with
probability 1 for the pairs at times `t` and `t + 1`.

```lean
Telescopic.IsReplicate.ae_step.{u_1, u_2} {E : Type u_1} [MeasurableSpace E] [MeasurableEq E] {Ω : Type u_2}
  [MeasurableSpace Ω] {P : ProbabilityTheory.Kernel E E} {Q : ProbabilityTheory.Kernel (E × E) (E × E)}
  {π₀ : MeasureTheory.Measure E} {L : ℕ} {μ : MeasureTheory.Measure Ω} {W : ℕ → Ω → E × E}
  [MeasureTheory.IsProbabilityMeasure π₀] (hW : Telescopic.IsReplicate P Q π₀ L μ W) {t : ℕ}
  {p : (E × E) × E × E → Prop} (hp : MeasurableSet {w | p w})
  (h : ∀ (a : E × E), ∀ᵐ (b : E × E) ∂(Telescopic.laneStep P Q L t) a, p (a, b)) :
  ∀ᵐ (ω : Ω) ∂μ, p (W t ω, W (t + (1 : ℕ)) ω)
```

Rests on: `Telescopic.IsReplicate`, `Telescopic.laneStep`

### `Telescopic.IsReplicate.ae_faithful`
<!-- Telescopic.IsReplicate.ae_faithful | 9327530524393330643 | 16953443991474904450 -->

**The pair stays together:** with probability 1, a pair that is equal at some time `t ≥ L` is
equal at every later time. The engine enforces this itself, whatever `coupled_step` does with equal
states.

```lean
Telescopic.IsReplicate.ae_faithful.{u_1, u_2} {E : Type u_1} [MeasurableSpace E] [MeasurableEq E] {Ω : Type u_2}
  [MeasurableSpace Ω] {P : ProbabilityTheory.Kernel E E} {Q : ProbabilityTheory.Kernel (E × E) (E × E)}
  {π₀ : MeasureTheory.Measure E} {L : ℕ} {μ : MeasureTheory.Measure Ω} {W : ℕ → Ω → E × E}
  [MeasureTheory.IsProbabilityMeasure π₀] (hW : Telescopic.IsReplicate P Q π₀ L μ W) :
  ∀ᵐ (ω : Ω) ∂μ, ∀ (s t : ℕ), L ≤ s → s ≤ t → (W s ω).1 = (W s ω).2 → (W t ω).1 = (W t ω).2
```

Rests on: `Telescopic.IsReplicate`, `Telescopic.laneStep`

## Telescopic.Estimator.Unbiased

### `Telescopic.meetingTime`
<!-- Telescopic.meetingTime | 16724709226836629605 | 7992004641047679565 -->

The meeting time `τ`: the first `t ≥ L` with `X t = Y (t - L)`, and `∞` if there is none.

```lean
Telescopic.meetingTime.{u_1, u_2} {E : Type u_1} {Ω : Type u_2} (L : ℕ) (W : ℕ → Ω → E × E) (ω : Ω) : ℕ∞ :=
  sInf ((fun t => ↑t) '' {t | L ≤ t ∧ (W t ω).1 = (W t ω).2})
```

### `Telescopic.pathX`
<!-- Telescopic.pathX | 11199437952885093994 | 10995975328748711997 -->

The path `t ↦ X t` of the first chain.

```lean
Telescopic.pathX.{u_1, u_2} {E : Type u_1} {Ω : Type u_2} (W : ℕ → Ω → E × E) (ω : Ω) (t : ℕ) : E :=
  (W t ω).1
```

### `Telescopic.pathY`
<!-- Telescopic.pathY | 14326539589252486520 | 2307301377760206286 -->

The path `t ↦ Y t` of the second chain, which the pair holds `L` steps later.

```lean
Telescopic.pathY.{u_1, u_2} {E : Type u_1} {Ω : Type u_2} (L : ℕ) (W : ℕ → Ω → E × E) (ω : Ω) (t : ℕ) : E :=
  (W (t + L) ω).2
```

### `Telescopic.replicateEstimate`
<!-- Telescopic.replicateEstimate | 6809885346970288029 | 12061636403197799704 -->

The estimate `H_S` of one replicate, `estimate` applied to its two paths and its meeting time.
On a pair that never meets, which the theorems below give probability 0, it is the average over `S`
alone.

```lean
Telescopic.replicateEstimate.{u_1, u_2, u_3} {E : Type u_1} {Ω : Type u_2} {F : Type u_3} [AddCommGroup F]
  [_root_.Module ℝ F] (S : Finset ℕ) (L : ℕ) (W : ℕ → Ω → E × E) (h : E → F) (ω : Ω) : F :=
  Telescopic.estimate S L (Telescopic.meetingTime L W ω).toNat (Telescopic.pathX W ω) (Telescopic.pathY L W ω) h
```

Rests on: `Telescopic.estimate`, `Telescopic.lagCount`, `Telescopic.lagDiff`, `Telescopic.meetingTime`, `Telescopic.pathX`, `Telescopic.pathY`

### `Telescopic.eq_of_meetingTime_eq`
<!-- Telescopic.eq_of_meetingTime_eq | 6094195841192534860 | 1859654578191611048 -->

A finite meeting time is a time, from the lag on, at which the two states are equal.

```lean
Telescopic.eq_of_meetingTime_eq.{u_1, u_2} {E : Type u_1} {Ω : Type u_2} {L : ℕ} {W : ℕ → Ω → E × E} {ω : Ω} {t : ℕ}
  (h : Telescopic.meetingTime L W ω = ↑t) : L ≤ t ∧ (W t ω).1 = (W t ω).2
```

Rests on: `Telescopic.meetingTime`

### `Telescopic.singleTime_eq_partialSum`
<!-- Telescopic.singleTime_eq_partialSum | 14332761976066187855 | 12927585316873760710 -->

On a path that meets and stays together, the partial sums of the telescoping series are equal
to `H_l` from the meeting time on.

```lean
Telescopic.singleTime_eq_partialSum.{u_1, u_2, u_3} {E : Type u_1} {Ω : Type u_2} {L : ℕ} {W : ℕ → Ω → E × E} {ω : Ω}
  {F : Type u_3} [AddCommGroup F] (hL : (1 : ℕ) ≤ L)
  (hf : ∀ (s t : ℕ), L ≤ s → s ≤ t → (W s ω).1 = (W s ω).2 → (W t ω).1 = (W t ω).2)
  (hτ : Telescopic.meetingTime L W ω ≠ ⊤) (h : E → F) (l : ℕ) {n : ℕ} (hn : (Telescopic.meetingTime L W ω).toNat ≤ n) :
  Telescopic.singleTime L (Telescopic.meetingTime L W ω).toNat (Telescopic.pathX W ω) (Telescopic.pathY L W ω) h l =
    h (W l ω).1 + ∑ j ∈ Finset.range n, (h (W (l + (j + (1 : ℕ)) * L) ω).1 - h (W (l + (j + (1 : ℕ)) * L) ω).2)
```

Rests on: `Telescopic.meetingTime`, `Telescopic.singleTime`, `Telescopic.lagDiff`, `Telescopic.pathX`, `Telescopic.pathY`

### `Telescopic.memLp_and_tendsto_integral_of_series`
<!-- Telescopic.memLp_and_tendsto_integral_of_series | 2217037161 | 5754882544562416002 -->

**The limit of a series with finite `q`-th moments.** If `X` has a finite `q`-th moment, the
`q`-norms of the `D j` have a finite sum, and with probability 1 the partial sums
`X + ∑ j < n, D j` are equal to `G` from some `n` on, then `G` has a finite `q`-th moment and its
mean is the limit of the means of the partial sums.

```lean
Telescopic.memLp_and_tendsto_integral_of_series.{u_2, u_3} {Ω : Type u_2} [MeasurableSpace Ω] {F : Type u_3}
  [NormedAddCommGroup F] [NormedSpace ℝ F] {μ : MeasureTheory.Measure Ω} [MeasureTheory.IsProbabilityMeasure μ]
  {X G : Ω → F} {D : ℕ → Ω → F} {q : ENNReal} (hq : (1 : ENNReal) ≤ q) (hX : MeasureTheory.MemLp X q μ)
  (hD : ∑' (j : ℕ), MeasureTheory.eLpNorm (D j) q μ ≠ ⊤)
  (hG : ∀ᵐ (ω : Ω) ∂μ, ∀ᶠ (n : ℕ) in Filter.atTop, X ω + ∑ j ∈ Finset.range n, D j ω = G ω) :
  MeasureTheory.MemLp G q μ ∧
    Filter.Tendsto (fun n => ∫ (ω : Ω), X ω + ∑ j ∈ Finset.range n, D j ω ∂μ) Filter.atTop (nhds (∫ (ω : Ω), G ω ∂μ))
```

### `Telescopic.IsReplicate.measure_lt_meetingTime`
<!-- Telescopic.IsReplicate.measure_lt_meetingTime | 17992441422215499198 | 11951481927270592161 -->

For `t ≥ L`, the probability that the pair has not met by time `t` is the probability that its
states differ at time `t`.

```lean
Telescopic.IsReplicate.measure_lt_meetingTime.{u_1, u_2} {E : Type u_1} {Ω : Type u_2} [MeasurableSpace E]
  [MeasurableEq E] [MeasurableSpace Ω] {P : ProbabilityTheory.Kernel E E} {Q : ProbabilityTheory.Kernel (E × E) (E × E)}
  {π₀ : MeasureTheory.Measure E} {L : ℕ} {μ : MeasureTheory.Measure Ω} {W : ℕ → Ω → E × E}
  [MeasureTheory.IsProbabilityMeasure π₀] (hW : Telescopic.IsReplicate P Q π₀ L μ W) {t : ℕ} (ht : L ≤ t) :
  μ {ω | ↑t < Telescopic.meetingTime L W ω} = μ {ω | (W t ω).1 ≠ (W t ω).2}
```

Rests on: `Telescopic.IsReplicate`, `Telescopic.laneStep`, `Telescopic.meetingTime`

### `Telescopic.IsReplicate.eLpNorm_fst`
<!-- Telescopic.IsReplicate.eLpNorm_fst | 15032832060418941330 | 14082307077605376467 -->

The `p`-norm of `h (X t)` is the `p`-norm of `h` under the law of the chain at time `t`.

```lean
Telescopic.IsReplicate.eLpNorm_fst.{u_1, u_2, u_3} {E : Type u_1} {Ω : Type u_2} [MeasurableSpace E] [MeasurableEq E]
  [MeasurableSpace Ω] {F : Type u_3} [NormedAddCommGroup F] {P : ProbabilityTheory.Kernel E E}
  {Q : ProbabilityTheory.Kernel (E × E) (E × E)} {π₀ : MeasureTheory.Measure E} {L : ℕ} {μ : MeasureTheory.Measure Ω}
  {W : ℕ → Ω → E × E} [ProbabilityTheory.IsMarkovKernel P] [ProbabilityTheory.IsMarkovKernel Q]
  [MeasureTheory.IsProbabilityMeasure π₀] (hQ : Telescopic.IsCoupling P Q) (hW : Telescopic.IsReplicate P Q π₀ L μ W)
  {h : E → F} {p : ENNReal} {t : ℕ} (hm : MeasureTheory.AEStronglyMeasurable h (Telescopic.chainLaw π₀ P t)) :
  MeasureTheory.eLpNorm (fun ω => h (W t ω).1) p μ = MeasureTheory.eLpNorm h p (Telescopic.chainLaw π₀ P t)
```

Rests on: `Telescopic.IsCoupling`, `Telescopic.IsReplicate`, `Telescopic.laneStep`, `Telescopic.chainLaw`

### `Telescopic.IsReplicate.eLpNorm_snd`
<!-- Telescopic.IsReplicate.eLpNorm_snd | 5823112544691954327 | 9712513937311522908 -->

The `p`-norm of `h (Y t)` is the `p`-norm of `h` under the law of the chain at time `t`.

```lean
Telescopic.IsReplicate.eLpNorm_snd.{u_1, u_2, u_3} {E : Type u_1} {Ω : Type u_2} [MeasurableSpace E] [MeasurableEq E]
  [MeasurableSpace Ω] {F : Type u_3} [NormedAddCommGroup F] {P : ProbabilityTheory.Kernel E E}
  {Q : ProbabilityTheory.Kernel (E × E) (E × E)} {π₀ : MeasureTheory.Measure E} {L : ℕ} {μ : MeasureTheory.Measure Ω}
  {W : ℕ → Ω → E × E} [ProbabilityTheory.IsMarkovKernel P] [ProbabilityTheory.IsMarkovKernel Q]
  [MeasureTheory.IsProbabilityMeasure π₀] (hQ : Telescopic.IsCoupling P Q) (hW : Telescopic.IsReplicate P Q π₀ L μ W)
  {h : E → F} {p : ENNReal} {t : ℕ} (hm : MeasureTheory.AEStronglyMeasurable h (Telescopic.chainLaw π₀ P t)) :
  MeasureTheory.eLpNorm (fun ω => h (W (t + L) ω).2) p μ = MeasureTheory.eLpNorm h p (Telescopic.chainLaw π₀ P t)
```

Rests on: `Telescopic.IsCoupling`, `Telescopic.IsReplicate`, `Telescopic.laneStep`, `Telescopic.chainLaw`

### `Telescopic.IsReplicate.eLpNorm_lagDiff_le`
<!-- Telescopic.IsReplicate.eLpNorm_lagDiff_le | 7922251201718889189 | 503603277186562945 -->

**One term of the bias correction.** If `1 ≤ q ≤ p` and the `p`-norm of `h` under the chain is
at most `M` at every time, the `q`-norm of `Δ_t` for `t ≥ L` is at most
`2 M ℙ(τ > t) ^ (1 / q - 1 / p)`.

```lean
Telescopic.IsReplicate.eLpNorm_lagDiff_le.{u_1, u_2, u_3} {E : Type u_1} {Ω : Type u_2} [MeasurableSpace E]
  [MeasurableEq E] [MeasurableSpace Ω] {F : Type u_3} [NormedAddCommGroup F] {P : ProbabilityTheory.Kernel E E}
  {Q : ProbabilityTheory.Kernel (E × E) (E × E)} {π₀ : MeasureTheory.Measure E} {L : ℕ} {μ : MeasureTheory.Measure Ω}
  {W : ℕ → Ω → E × E} [ProbabilityTheory.IsMarkovKernel P] [ProbabilityTheory.IsMarkovKernel Q]
  [MeasureTheory.IsProbabilityMeasure π₀] (hQ : Telescopic.IsCoupling P Q) (hW : Telescopic.IsReplicate P Q π₀ L μ W)
  {h : E → F} {p q : ENNReal} (hq : (1 : ENNReal) ≤ q) (hqp : q ≤ p) {M : ENNReal} (hM : M ≠ ⊤)
  (hmom : ∀ (t : ℕ), MeasureTheory.eLpNorm h p (Telescopic.chainLaw π₀ P t) ≤ M) {t : ℕ} (ht : L ≤ t) :
  MeasureTheory.eLpNorm (fun ω => h (W t ω).1 - h (W t ω).2) q μ ≤
    (2 : ENNReal) * M * μ {ω | ↑t < Telescopic.meetingTime L W ω} ^ ((1 : ℝ) / q.toReal - (1 : ℝ) / p.toReal)
```

Rests on: `Telescopic.IsCoupling`, `Telescopic.IsReplicate`, `Telescopic.laneStep`, `Telescopic.chainLaw`, `Telescopic.meetingTime`

### `Telescopic.IsReplicate.ae_meetingTime_ne_top`
<!-- Telescopic.IsReplicate.ae_meetingTime_ne_top | 17317422941617870007 | 5900336464605475137 -->

If the sum over `t` of `ℙ(τ > t) ^ r` is finite for some `r > 0`, the pair meets with
probability 1.

```lean
Telescopic.IsReplicate.ae_meetingTime_ne_top.{u_1, u_2} {E : Type u_1} {Ω : Type u_2} [MeasurableSpace Ω] {L : ℕ}
  {μ : MeasureTheory.Measure Ω} {W : ℕ → Ω → E × E} {r : ℝ} (hr : (0 : ℝ) < r)
  (htail : ∑' (t : ℕ), μ {ω | ↑t < Telescopic.meetingTime L W ω} ^ r ≠ ⊤) :
  ∀ᵐ (ω : Ω) ∂μ, Telescopic.meetingTime L W ω ≠ ⊤
```

Rests on: `Telescopic.meetingTime`

### `Telescopic.IsReplicate.tsum_eLpNorm_lagDiff_ne_top`
<!-- Telescopic.IsReplicate.tsum_eLpNorm_lagDiff_ne_top | 14302087963448769144 | 2799635690762480551 -->

Under the conditions of `IsReplicate.memLp_and_integral` on `h` and the meeting time, the
`q`-norms of the terms `Δ_{l + j L}` of `H_l` have a finite sum.

```lean
Telescopic.IsReplicate.tsum_eLpNorm_lagDiff_ne_top.{u_1, u_2, u_3} {E : Type u_1} {Ω : Type u_2} [MeasurableSpace E]
  [MeasurableEq E] [MeasurableSpace Ω] {F : Type u_3} [NormedAddCommGroup F] {P : ProbabilityTheory.Kernel E E}
  {Q : ProbabilityTheory.Kernel (E × E) (E × E)} {π₀ : MeasureTheory.Measure E} {L : ℕ} {μ : MeasureTheory.Measure Ω}
  {W : ℕ → Ω → E × E} [ProbabilityTheory.IsMarkovKernel P] [ProbabilityTheory.IsMarkovKernel Q]
  [MeasureTheory.IsProbabilityMeasure π₀] (hQ : Telescopic.IsCoupling P Q) (hW : Telescopic.IsReplicate P Q π₀ L μ W)
  (hL : (1 : ℕ) ≤ L) {h : E → F} {p q : ENNReal} (hq : (1 : ENNReal) ≤ q) (hqp : q ≤ p) {M : ENNReal} (hM : M ≠ ⊤)
  (hmom : ∀ (t : ℕ), MeasureTheory.eLpNorm h p (Telescopic.chainLaw π₀ P t) ≤ M)
  (htail : ∑' (t : ℕ), μ {ω | ↑t < Telescopic.meetingTime L W ω} ^ ((1 : ℝ) / q.toReal - (1 : ℝ) / p.toReal) ≠ ⊤)
  (l : ℕ) :
  ∑' (j : ℕ),
      MeasureTheory.eLpNorm (fun ω => h (W (l + (j + (1 : ℕ)) * L) ω).1 - h (W (l + (j + (1 : ℕ)) * L) ω).2) q μ ≠
    ⊤
```

Rests on: `Telescopic.IsCoupling`, `Telescopic.IsReplicate`, `Telescopic.laneStep`, `Telescopic.chainLaw`, `Telescopic.meetingTime`

### `Telescopic.IsReplicate.integral_fst`
<!-- Telescopic.IsReplicate.integral_fst | 13078719129699330656 | 8856588698720659710 -->

The mean of `h (X t)` is the mean of `h` under the law of the chain at time `t`.

```lean
Telescopic.IsReplicate.integral_fst.{u_1, u_2, u_3} {E : Type u_1} {Ω : Type u_2} [MeasurableSpace E] [MeasurableEq E]
  [MeasurableSpace Ω] {F : Type u_3} [NormedAddCommGroup F] {P : ProbabilityTheory.Kernel E E}
  {Q : ProbabilityTheory.Kernel (E × E) (E × E)} {π₀ : MeasureTheory.Measure E} {L : ℕ} {μ : MeasureTheory.Measure Ω}
  {W : ℕ → Ω → E × E} [ProbabilityTheory.IsMarkovKernel P] [ProbabilityTheory.IsMarkovKernel Q]
  [MeasureTheory.IsProbabilityMeasure π₀] [NormedSpace ℝ F] (hQ : Telescopic.IsCoupling P Q)
  (hW : Telescopic.IsReplicate P Q π₀ L μ W) {h : E → F} {t : ℕ}
  (hm : MeasureTheory.AEStronglyMeasurable h (Telescopic.chainLaw π₀ P t)) :
  ∫ (ω : Ω), h (W t ω).1 ∂μ = ∫ (x : E), h x ∂Telescopic.chainLaw π₀ P t
```

Rests on: `Telescopic.IsCoupling`, `Telescopic.IsReplicate`, `Telescopic.laneStep`, `Telescopic.chainLaw`

### `Telescopic.IsReplicate.integral_snd`
<!-- Telescopic.IsReplicate.integral_snd | 15530169840857220825 | 10171935844882762369 -->

The mean of `h (Y t)` is the mean of `h` under the law of the chain at time `t`.

```lean
Telescopic.IsReplicate.integral_snd.{u_1, u_2, u_3} {E : Type u_1} {Ω : Type u_2} [MeasurableSpace E] [MeasurableEq E]
  [MeasurableSpace Ω] {F : Type u_3} [NormedAddCommGroup F] {P : ProbabilityTheory.Kernel E E}
  {Q : ProbabilityTheory.Kernel (E × E) (E × E)} {π₀ : MeasureTheory.Measure E} {L : ℕ} {μ : MeasureTheory.Measure Ω}
  {W : ℕ → Ω → E × E} [ProbabilityTheory.IsMarkovKernel P] [ProbabilityTheory.IsMarkovKernel Q]
  [MeasureTheory.IsProbabilityMeasure π₀] [NormedSpace ℝ F] (hQ : Telescopic.IsCoupling P Q)
  (hW : Telescopic.IsReplicate P Q π₀ L μ W) {h : E → F} {t : ℕ}
  (hm : MeasureTheory.AEStronglyMeasurable h (Telescopic.chainLaw π₀ P t)) :
  ∫ (ω : Ω), h (W (t + L) ω).2 ∂μ = ∫ (x : E), h x ∂Telescopic.chainLaw π₀ P t
```

Rests on: `Telescopic.IsCoupling`, `Telescopic.IsReplicate`, `Telescopic.laneStep`, `Telescopic.chainLaw`

### `Telescopic.IsReplicate.integral_partialSum`
<!-- Telescopic.IsReplicate.integral_partialSum | 5984628609752098359 | 2084106805605284903 -->

**The sum telescopes in expectation.** If `h` is integrable under the law of the chain at
every time, the mean of `h (X l)` plus the first `n` terms of `H_l` is the mean of `h` under the
chain at time `l + n L`.

```lean
Telescopic.IsReplicate.integral_partialSum.{u_1, u_2, u_3} {E : Type u_1} {Ω : Type u_2} [MeasurableSpace E]
  [MeasurableEq E] [MeasurableSpace Ω] {F : Type u_3} [NormedAddCommGroup F] {P : ProbabilityTheory.Kernel E E}
  {Q : ProbabilityTheory.Kernel (E × E) (E × E)} {π₀ : MeasureTheory.Measure E} {L : ℕ} {μ : MeasureTheory.Measure Ω}
  {W : ℕ → Ω → E × E} [ProbabilityTheory.IsMarkovKernel P] [ProbabilityTheory.IsMarkovKernel Q]
  [MeasureTheory.IsProbabilityMeasure π₀] [NormedSpace ℝ F] (hQ : Telescopic.IsCoupling P Q)
  (hW : Telescopic.IsReplicate P Q π₀ L μ W) {h : E → F}
  (hint : ∀ (t : ℕ), MeasureTheory.Integrable h (Telescopic.chainLaw π₀ P t)) (l n : ℕ) :
  ∫ (ω : Ω),
      h (W l ω).1 + ∑ j ∈ Finset.range n, (h (W (l + (j + (1 : ℕ)) * L) ω).1 - h (W (l + (j + (1 : ℕ)) * L) ω).2) ∂μ =
    ∫ (x : E), h x ∂Telescopic.chainLaw π₀ P (l + n * L)
```

Rests on: `Telescopic.IsCoupling`, `Telescopic.IsReplicate`, `Telescopic.laneStep`, `Telescopic.chainLaw`

### `Telescopic.IsReplicate.singleTime_memLp_and_integral`
<!-- Telescopic.IsReplicate.singleTime_memLp_and_integral | 13840882922789840264 | 9945147289125324451 -->

The estimator at a single time: `H_l` has a finite `q`-th moment and the mean `c`, the limit of
the mean of `h` under the chain. The conditions are those of `IsReplicate.memLp_and_integral`.

```lean
Telescopic.IsReplicate.singleTime_memLp_and_integral.{u_1, u_2, u_3} {E : Type u_1} {Ω : Type u_2} [MeasurableSpace E]
  [MeasurableEq E] [MeasurableSpace Ω] {F : Type u_3} [NormedAddCommGroup F] {P : ProbabilityTheory.Kernel E E}
  {Q : ProbabilityTheory.Kernel (E × E) (E × E)} {π₀ : MeasureTheory.Measure E} {L : ℕ} {μ : MeasureTheory.Measure Ω}
  {W : ℕ → Ω → E × E} [ProbabilityTheory.IsMarkovKernel P] [ProbabilityTheory.IsMarkovKernel Q]
  [MeasureTheory.IsProbabilityMeasure π₀] [NormedSpace ℝ F] (hQ : Telescopic.IsCoupling P Q)
  (hW : Telescopic.IsReplicate P Q π₀ L μ W) (hL : (1 : ℕ) ≤ L) {h : E → F} {p q : ENNReal} (hq : (1 : ENNReal) ≤ q)
  (hqp : q < p) {M : ENNReal} (hM : M ≠ ⊤)
  (hmom : ∀ (t : ℕ), MeasureTheory.eLpNorm h p (Telescopic.chainLaw π₀ P t) ≤ M)
  (htail : ∑' (t : ℕ), μ {ω | ↑t < Telescopic.meetingTime L W ω} ^ ((1 : ℝ) / q.toReal - (1 : ℝ) / p.toReal) ≠ ⊤)
  {c : F} (hlim : Filter.Tendsto (fun t => ∫ (x : E), h x ∂Telescopic.chainLaw π₀ P t) Filter.atTop (nhds c)) (l : ℕ) :
  MeasureTheory.MemLp
      (fun ω =>
        Telescopic.singleTime L (Telescopic.meetingTime L W ω).toNat (Telescopic.pathX W ω) (Telescopic.pathY L W ω) h
          l)
      q μ ∧
    ∫ (ω : Ω),
        Telescopic.singleTime L (Telescopic.meetingTime L W ω).toNat (Telescopic.pathX W ω) (Telescopic.pathY L W ω) h
          l ∂μ =
      c
```

Rests on: `Telescopic.IsCoupling`, `Telescopic.IsReplicate`, `Telescopic.laneStep`, `Telescopic.chainLaw`, `Telescopic.meetingTime`, `Telescopic.singleTime`, `Telescopic.lagDiff`, `Telescopic.pathX`, `Telescopic.pathY`

### `Telescopic.IsReplicate.memLp_and_integral`
<!-- Telescopic.IsReplicate.memLp_and_integral | 15224742696100943690 | 18365744183670778269 -->

**The estimate of a replicate is unbiased, with finite moments.** Let the coupling preserve the
law of each chain, let `1 ≤ q < p`, where `p` can be `∞`, and suppose that

* `h` is measurable and its `p`-norm under the law of `X t` is bounded in `t`,
* the sum over `t` of `ℙ(τ > t) ^ (1 / q - 1 / p)` is finite, and
* the mean of `h (X t)` converges to `c`.

Then the estimate `H_S` of one replicate, as the engine records it with `max_iter=None`, has a
finite `q`-th moment and the mean `c`, for every lag `L ≥ 1` and every nonempty averaging set `S`.
When the mean of `h (X t)` converges to the expectation of `h` under the target, that expectation is
`c`.

The case `q = 1` is unbiasedness, and `q = 2` gives a finite variance. The theorem asks nothing of
`coupled_step` on equal states. It does not use that `P` leaves the target invariant, so if the
chain converges to another distribution, the estimate is unbiased for the mean of `h` under that
distribution. The norm `eLpNorm` is `∞` for a function that is not measurable, so the bound on it
includes measurability. The values of `h` lie in a complete space such as `ℝ` or `ℝ ^ d`; in an
incomplete one Lean's integral is 0 by convention.

Proof: `H_S` is the average of the single-time estimators `H_l`. In `H_l` the terms
`h (X (l + j L)) - h (Y (l + (j - 1) L))` telescope in expectation, since `X` and `Y` have the same
law, and Hölder's inequality bounds the `q`-norm of each by the `p`-norm of `h` and the probability
that the pair has not met.

```lean
Telescopic.IsReplicate.memLp_and_integral.{u_1, u_2, u_3} {E : Type u_1} {Ω : Type u_2} [MeasurableSpace E]
  [MeasurableEq E] [MeasurableSpace Ω] {F : Type u_3} [NormedAddCommGroup F] {P : ProbabilityTheory.Kernel E E}
  {Q : ProbabilityTheory.Kernel (E × E) (E × E)} {π₀ : MeasureTheory.Measure E} {L : ℕ} {μ : MeasureTheory.Measure Ω}
  {W : ℕ → Ω → E × E} [ProbabilityTheory.IsMarkovKernel P] [ProbabilityTheory.IsMarkovKernel Q]
  [MeasureTheory.IsProbabilityMeasure π₀] [NormedSpace ℝ F] (hQ : Telescopic.IsCoupling P Q)
  (hW : Telescopic.IsReplicate P Q π₀ L μ W) (hL : (1 : ℕ) ≤ L) {S : Finset ℕ} (hS : S.Nonempty) {h : E → F}
  {p q : ENNReal} (hq : (1 : ENNReal) ≤ q) (hqp : q < p) {M : ENNReal} (hM : M ≠ ⊤)
  (hmom : ∀ (t : ℕ), MeasureTheory.eLpNorm h p (Telescopic.chainLaw π₀ P t) ≤ M)
  (htail : ∑' (t : ℕ), μ {ω | ↑t < Telescopic.meetingTime L W ω} ^ ((1 : ℝ) / q.toReal - (1 : ℝ) / p.toReal) ≠ ⊤)
  {c : F} (hlim : Filter.Tendsto (fun t => ∫ (x : E), h x ∂Telescopic.chainLaw π₀ P t) Filter.atTop (nhds c)) :
  MeasureTheory.MemLp (Telescopic.replicateEstimate S L W h) q μ ∧
    ∫ (ω : Ω), Telescopic.replicateEstimate S L W h ω ∂μ = c
```

Rests on: `Telescopic.IsCoupling`, `Telescopic.IsReplicate`, `Telescopic.laneStep`, `Telescopic.chainLaw`, `Telescopic.meetingTime`, `Telescopic.replicateEstimate`, `Telescopic.estimate`, `Telescopic.lagCount`, `Telescopic.lagDiff`, `Telescopic.pathX`, `Telescopic.pathY`

## Telescopic.Estimator.Tails

### `Telescopic.IsReplicate.memLp_and_integral_of_geometric_tail`
<!-- Telescopic.IsReplicate.memLp_and_integral_of_geometric_tail | 5624461151518618904 | 10500989793689521292 -->

**Geometric tails are enough.** If `ℙ(τ > t) ≤ C ρ ^ t` with `ρ < 1`, `h` has `p > q ≥ 1`
moments bounded along the chain, and the mean of `h (X t)` converges to `c`, then the estimate has a
finite `q`-th moment and the mean `c`. With `q = 2` and `p = 2 + η` these are the conditions of
Jacob, O'Leary and Atchadé (2020), Proposition 3.1.

```lean
Telescopic.IsReplicate.memLp_and_integral_of_geometric_tail.{u_1, u_2, u_3} {E : Type u_1} {Ω : Type u_2} {F : Type u_3}
  [MeasurableSpace E] [MeasurableEq E] [MeasurableSpace Ω] [NormedAddCommGroup F] [NormedSpace ℝ F]
  {P : ProbabilityTheory.Kernel E E} {Q : ProbabilityTheory.Kernel (E × E) (E × E)} {π₀ : MeasureTheory.Measure E}
  {L : ℕ} {μ : MeasureTheory.Measure Ω} {W : ℕ → Ω → E × E} [ProbabilityTheory.IsMarkovKernel P]
  [ProbabilityTheory.IsMarkovKernel Q] [MeasureTheory.IsProbabilityMeasure π₀] (hQ : Telescopic.IsCoupling P Q)
  (hW : Telescopic.IsReplicate P Q π₀ L μ W) (hL : (1 : ℕ) ≤ L) {S : Finset ℕ} (hS : S.Nonempty) {h : E → F}
  {p q : ENNReal} (hq : (1 : ENNReal) ≤ q) (hqp : q < p) {M C ρ : ENNReal} (hM : M ≠ ⊤) (hC : C ≠ ⊤)
  (hρ : ρ < (1 : ENNReal)) (hmom : ∀ (t : ℕ), MeasureTheory.eLpNorm h p (Telescopic.chainLaw π₀ P t) ≤ M)
  (htail : ∀ (t : ℕ), μ {ω | ↑t < Telescopic.meetingTime L W ω} ≤ C * ρ ^ t) {c : F}
  (hlim : Filter.Tendsto (fun t => ∫ (x : E), h x ∂Telescopic.chainLaw π₀ P t) Filter.atTop (nhds c)) :
  MeasureTheory.MemLp (Telescopic.replicateEstimate S L W h) q μ ∧
    ∫ (ω : Ω), Telescopic.replicateEstimate S L W h ω ∂μ = c
```

Rests on: `Telescopic.IsCoupling`, `Telescopic.IsReplicate`, `Telescopic.laneStep`, `Telescopic.chainLaw`, `Telescopic.meetingTime`, `Telescopic.replicateEstimate`, `Telescopic.estimate`, `Telescopic.lagCount`, `Telescopic.lagDiff`, `Telescopic.pathX`, `Telescopic.pathY`

### `Telescopic.IsReplicate.unbiased_of_power_tail`
<!-- Telescopic.IsReplicate.unbiased_of_power_tail | 11250475539990248499 | 17934837836051284511 -->

**Unbiased under power tails.** If `h` has `p > 1` moments bounded along the chain,
`ℙ(τ > t) ≤ C t ^ (-κ)` with `κ > p / (p - 1)`, and the mean of `h (X t)` converges to `c`, then the
estimate is integrable with mean `c`. For a bounded `h`, where `p` can be taken as large as one
likes, every `κ > 1` is enough.

```lean
Telescopic.IsReplicate.unbiased_of_power_tail.{u_1, u_2, u_3} {E : Type u_1} {Ω : Type u_2} {F : Type u_3}
  [MeasurableSpace E] [MeasurableEq E] [MeasurableSpace Ω] [NormedAddCommGroup F] [NormedSpace ℝ F]
  {P : ProbabilityTheory.Kernel E E} {Q : ProbabilityTheory.Kernel (E × E) (E × E)} {π₀ : MeasureTheory.Measure E}
  {L : ℕ} {μ : MeasureTheory.Measure Ω} {W : ℕ → Ω → E × E} [ProbabilityTheory.IsMarkovKernel P]
  [ProbabilityTheory.IsMarkovKernel Q] [MeasureTheory.IsProbabilityMeasure π₀] (hQ : Telescopic.IsCoupling P Q)
  (hW : Telescopic.IsReplicate P Q π₀ L μ W) (hL : (1 : ℕ) ≤ L) {S : Finset ℕ} (hS : S.Nonempty) {h : E → F} {p κ : ℝ}
  (hp : (1 : ℝ) < p) (hκ : p / (p - (1 : ℝ)) < κ) {M C : ENNReal} (hM : M ≠ ⊤) (hC : C ≠ ⊤)
  (hmom : ∀ (t : ℕ), MeasureTheory.eLpNorm h (ENNReal.ofReal p) (Telescopic.chainLaw π₀ P t) ≤ M)
  (htail : ∀ (t : ℕ), (1 : ℕ) ≤ t → μ {ω | ↑t < Telescopic.meetingTime L W ω} ≤ C * ↑t ^ (-κ)) {c : F}
  (hlim : Filter.Tendsto (fun t => ∫ (x : E), h x ∂Telescopic.chainLaw π₀ P t) Filter.atTop (nhds c)) :
  MeasureTheory.Integrable (Telescopic.replicateEstimate S L W h) μ ∧
    ∫ (ω : Ω), Telescopic.replicateEstimate S L W h ω ∂μ = c
```

Rests on: `Telescopic.IsCoupling`, `Telescopic.IsReplicate`, `Telescopic.laneStep`, `Telescopic.chainLaw`, `Telescopic.meetingTime`, `Telescopic.replicateEstimate`, `Telescopic.estimate`, `Telescopic.lagCount`, `Telescopic.lagDiff`, `Telescopic.pathX`, `Telescopic.pathY`

### `Telescopic.IsReplicate.finite_variance_of_power_tail`
<!-- Telescopic.IsReplicate.finite_variance_of_power_tail | 9428175775970845240 | 632689067277907328 -->

**Finite variance under power tails.** If `h` has `2 + η` moments bounded along the chain,
`ℙ(τ > t) ≤ C t ^ (-κ)` with `κ > 2 (2 / η + 1)`, and the mean of `h (X t)` converges to `c`, then
the estimate has a finite second moment and the mean `c`. These are the conditions of Middleton et
al. (2020), Theorem 1. For a bounded `h`, where `η` can be taken as large as one likes, every
`κ > 2` is enough. The `tail` warning of telescopic compares its estimate of `κ` with that 2.

```lean
Telescopic.IsReplicate.finite_variance_of_power_tail.{u_1, u_2, u_3} {E : Type u_1} {Ω : Type u_2} {F : Type u_3}
  [MeasurableSpace E] [MeasurableEq E] [MeasurableSpace Ω] [NormedAddCommGroup F] [NormedSpace ℝ F]
  {P : ProbabilityTheory.Kernel E E} {Q : ProbabilityTheory.Kernel (E × E) (E × E)} {π₀ : MeasureTheory.Measure E}
  {L : ℕ} {μ : MeasureTheory.Measure Ω} {W : ℕ → Ω → E × E} [ProbabilityTheory.IsMarkovKernel P]
  [ProbabilityTheory.IsMarkovKernel Q] [MeasureTheory.IsProbabilityMeasure π₀] (hQ : Telescopic.IsCoupling P Q)
  (hW : Telescopic.IsReplicate P Q π₀ L μ W) (hL : (1 : ℕ) ≤ L) {S : Finset ℕ} (hS : S.Nonempty) {h : E → F} {η κ : ℝ}
  (hη : (0 : ℝ) < η) (hκ : (2 : ℝ) * ((2 : ℝ) / η + (1 : ℝ)) < κ) {M C : ENNReal} (hM : M ≠ ⊤) (hC : C ≠ ⊤)
  (hmom : ∀ (t : ℕ), MeasureTheory.eLpNorm h (ENNReal.ofReal ((2 : ℝ) + η)) (Telescopic.chainLaw π₀ P t) ≤ M)
  (htail : ∀ (t : ℕ), (1 : ℕ) ≤ t → μ {ω | ↑t < Telescopic.meetingTime L W ω} ≤ C * ↑t ^ (-κ)) {c : F}
  (hlim : Filter.Tendsto (fun t => ∫ (x : E), h x ∂Telescopic.chainLaw π₀ P t) Filter.atTop (nhds c)) :
  MeasureTheory.MemLp (Telescopic.replicateEstimate S L W h) (2 : ENNReal) μ ∧
    ∫ (ω : Ω), Telescopic.replicateEstimate S L W h ω ∂μ = c
```

Rests on: `Telescopic.IsCoupling`, `Telescopic.IsReplicate`, `Telescopic.laneStep`, `Telescopic.chainLaw`, `Telescopic.meetingTime`, `Telescopic.replicateEstimate`, `Telescopic.estimate`, `Telescopic.lagCount`, `Telescopic.lagDiff`, `Telescopic.pathX`, `Telescopic.pathY`

### `Telescopic.IsReplicate.measure_lt_meetingTime_le_moment`
<!-- Telescopic.IsReplicate.measure_lt_meetingTime_le_moment | 1701526859057656851 | 7984052102062685288 -->

**A moment of the meeting time gives a power tail** with the same exponent:
`ℙ(τ > t) ≤ E[τ ^ κ] t ^ (-κ)`.

```lean
Telescopic.IsReplicate.measure_lt_meetingTime_le_moment.{u_1, u_2} {E : Type u_1} {Ω : Type u_2} [MeasurableSpace E]
  [MeasurableEq E] [MeasurableSpace Ω] {P : ProbabilityTheory.Kernel E E} {Q : ProbabilityTheory.Kernel (E × E) (E × E)}
  {π₀ : MeasureTheory.Measure E} {L : ℕ} {μ : MeasureTheory.Measure Ω} {W : ℕ → Ω → E × E}
  (hW : Telescopic.IsReplicate P Q π₀ L μ W) {κ : ℝ} (hκ : (0 : ℝ) < κ) {t : ℕ} (ht : (1 : ℕ) ≤ t) :
  μ {ω | ↑t < Telescopic.meetingTime L W ω} ≤ (∫⁻ (ω : Ω), ↑(Telescopic.meetingTime L W ω) ^ κ ∂μ) * ↑t ^ (-κ)
```

Rests on: `Telescopic.IsReplicate`, `Telescopic.laneStep`, `Telescopic.meetingTime`

### `Telescopic.IsReplicate.measure_lt_meetingTime_le_geometric`
<!-- Telescopic.IsReplicate.measure_lt_meetingTime_le_geometric | 4354008979467093597 | 10435785197755279958 -->

**A least meeting probability gives geometric tails.** If from every pair of different states a
coupled step makes them equal with probability at least `ε`, then the pair has not met `n` steps
after the lag with probability at most `(1 - ε) ^ n`.

```lean
Telescopic.IsReplicate.measure_lt_meetingTime_le_geometric.{u_1, u_2} {E : Type u_1} {Ω : Type u_2} [MeasurableSpace E]
  [MeasurableEq E] [MeasurableSpace Ω] {P : ProbabilityTheory.Kernel E E} {Q : ProbabilityTheory.Kernel (E × E) (E × E)}
  {π₀ : MeasureTheory.Measure E} {L : ℕ} {μ : MeasureTheory.Measure Ω} {W : ℕ → Ω → E × E}
  [ProbabilityTheory.IsMarkovKernel P] [ProbabilityTheory.IsMarkovKernel Q] [MeasureTheory.IsProbabilityMeasure π₀]
  (hW : Telescopic.IsReplicate P Q π₀ L μ W) {ε : ENNReal} (hε : ∀ (x y : E), x ≠ y → ε ≤ (Q (x, y)) {z | z.1 = z.2})
  (n : ℕ) : μ {ω | ↑(n + L) < Telescopic.meetingTime L W ω} ≤ ((1 : ENNReal) - ε) ^ n
```

Rests on: `Telescopic.IsReplicate`, `Telescopic.laneStep`, `Telescopic.meetingTime`

### `Telescopic.IsReplicate.memLp_and_integral_of_meeting_floor`
<!-- Telescopic.IsReplicate.memLp_and_integral_of_meeting_floor | 2756339198666404424 | 968000305301045106 -->

**A least meeting probability is enough.** If from every pair of different states a coupled step
makes them equal with probability at least `ε > 0`, `h` has `p > q ≥ 1` moments bounded along the
chain, and the mean of `h (X t)` converges to `c`, then the estimate has a finite `q`-th moment and
the mean `c`. The condition is strong. For a random walk with normal steps on `ℝ ^ d` the
probability of meeting falls to 0 as the chains move apart, so no such `ε` exists there.

```lean
Telescopic.IsReplicate.memLp_and_integral_of_meeting_floor.{u_1, u_2, u_3} {E : Type u_1} {Ω : Type u_2} {F : Type u_3}
  [MeasurableSpace E] [MeasurableEq E] [MeasurableSpace Ω] [NormedAddCommGroup F] [NormedSpace ℝ F]
  {P : ProbabilityTheory.Kernel E E} {Q : ProbabilityTheory.Kernel (E × E) (E × E)} {π₀ : MeasureTheory.Measure E}
  {L : ℕ} {μ : MeasureTheory.Measure Ω} {W : ℕ → Ω → E × E} [ProbabilityTheory.IsMarkovKernel P]
  [ProbabilityTheory.IsMarkovKernel Q] [MeasureTheory.IsProbabilityMeasure π₀] (hQ : Telescopic.IsCoupling P Q)
  (hW : Telescopic.IsReplicate P Q π₀ L μ W) (hL : (1 : ℕ) ≤ L) {S : Finset ℕ} (hS : S.Nonempty) {h : E → F}
  {p q : ENNReal} (hq : (1 : ENNReal) ≤ q) (hqp : q < p) {M ε : ENNReal} (hM : M ≠ ⊤) (hε0 : (0 : ENNReal) < ε)
  (hε : ∀ (x y : E), x ≠ y → ε ≤ (Q (x, y)) {z | z.1 = z.2})
  (hmom : ∀ (t : ℕ), MeasureTheory.eLpNorm h p (Telescopic.chainLaw π₀ P t) ≤ M) {c : F}
  (hlim : Filter.Tendsto (fun t => ∫ (x : E), h x ∂Telescopic.chainLaw π₀ P t) Filter.atTop (nhds c)) :
  MeasureTheory.MemLp (Telescopic.replicateEstimate S L W h) q μ ∧
    ∫ (ω : Ω), Telescopic.replicateEstimate S L W h ω ∂μ = c
```

Rests on: `Telescopic.IsCoupling`, `Telescopic.IsReplicate`, `Telescopic.laneStep`, `Telescopic.chainLaw`, `Telescopic.replicateEstimate`, `Telescopic.estimate`, `Telescopic.lagCount`, `Telescopic.lagDiff`, `Telescopic.meetingTime`, `Telescopic.pathX`, `Telescopic.pathY`

## Telescopic.Estimator.Ladder

### `Telescopic.Ladder.climb`
<!-- Telescopic.Ladder.climb | 8036237436749322514 | 7146663293414752078 -->

The probability of climbing from `a` to `a + 1`.

```lean
Telescopic.Ladder.climb (κ : ℝ) (a : ℕ) : NNReal :=
  (↑a / (↑a + (1 : NNReal))) ^ κ
```

### `Telescopic.Ladder.alive`
<!-- Telescopic.Ladder.alive | 10377580497212671132 | 15420636468494521159 -->

The probability that a chain started at 1 has not fallen by time `t`.

```lean
Telescopic.Ladder.alive (κ : ℝ) (t : ℕ) : NNReal :=
  (↑t + (1 : NNReal)) ^ (-κ)
```

### `Telescopic.Ladder.ladder`
<!-- Telescopic.Ladder.ladder | 7805209876057153039 | 11291778875772024447 -->

From `a`, climb to `a + 1` with probability `(a / (a + 1)) ^ κ`, and fall to 0 otherwise. The
state 0 is never left.

```lean
Telescopic.Ladder.ladder (κ : ℝ) : ProbabilityTheory.Kernel ℕ ℕ :=
  ProbabilityTheory.Kernel.ofFunOfCountable fun a =>
  Telescopic.Ladder.climb κ a • MeasureTheory.Measure.dirac (a + (1 : ℕ)) +
    ((1 : NNReal) - Telescopic.Ladder.climb κ a) • MeasureTheory.Measure.dirac (0 : ℕ)
```

Rests on: `Telescopic.Ladder.climb`

### `Telescopic.Ladder.start`
<!-- Telescopic.Ladder.start | 10778735707755052499 | 15692479252097774599 -->

The initial distribution, 0 or 1 with probability 1/2 each.

```lean
Telescopic.Ladder.start : MeasureTheory.Measure ℕ :=
  (1 / 2 : NNReal) • MeasureTheory.Measure.dirac (1 : ℕ) + (1 / 2 : NNReal) • MeasureTheory.Measure.dirac (0 : ℕ)
```

### `Telescopic.Ladder.height`
<!-- Telescopic.Ladder.height | 9913325113568797318 | 2769027422385834762 -->

The test function, `a ^ (κ / p)` for `a ≥ 1` and 0 at 0. For `p = ∞` it is 1 for `a ≥ 1`.

```lean
Telescopic.Ladder.height (κ : ℝ) (p : ENNReal) (a : ℕ) : ℝ :=
  if a = (0 : ℕ) then (0 : ℝ) else ↑a ^ (κ / p.toReal)
```

### `Telescopic.Ladder.chainLaw_eq`
<!-- Telescopic.Ladder.chainLaw_eq | 3525878270520792419 | 14971546484255380125 -->

The law of the chain at time `t`: at `t + 1` if it started at 1 and has not fallen, at 0
otherwise.

```lean
Telescopic.Ladder.chainLaw_eq {κ : ℝ} (hκ : (0 : ℝ) < κ) (t : ℕ) :
  Telescopic.chainLaw Telescopic.Ladder.start (Telescopic.Ladder.ladder κ) t =
    ((1 / 2 : NNReal) * Telescopic.Ladder.alive κ t) • MeasureTheory.Measure.dirac (t + (1 : ℕ)) +
      ((1 : NNReal) - (1 / 2 : NNReal) * Telescopic.Ladder.alive κ t) • MeasureTheory.Measure.dirac (0 : ℕ)
```

Rests on: `Telescopic.chainLaw`, `Telescopic.Ladder.start`, `Telescopic.Ladder.ladder`, `Telescopic.Ladder.climb`, `Telescopic.Ladder.alive`

### `Telescopic.Ladder.eLpNorm_height_le`
<!-- Telescopic.Ladder.eLpNorm_height_le | 3622382908271858499 | 437436003901830278 -->

The test function has `p` moments, bounded in time.

```lean
Telescopic.Ladder.eLpNorm_height_le {κ : ℝ} (hκ : (0 : ℝ) < κ) {p : ENNReal} (hp : (1 : ENNReal) ≤ p) (t : ℕ) :
  MeasureTheory.eLpNorm (Telescopic.Ladder.height κ p) p
      (Telescopic.chainLaw Telescopic.Ladder.start (Telescopic.Ladder.ladder κ) t) ≤
    (1 : ENNReal)
```

Rests on: `Telescopic.Ladder.height`, `Telescopic.chainLaw`, `Telescopic.Ladder.start`, `Telescopic.Ladder.ladder`, `Telescopic.Ladder.climb`

### `Telescopic.Ladder.tendsto_mean`
<!-- Telescopic.Ladder.tendsto_mean | 7975639437668334473 | 4225913744762471124 -->

The mean of the test function converges to 0, its value at the state that is never left.

```lean
Telescopic.Ladder.tendsto_mean {κ : ℝ} (hκ : (0 : ℝ) < κ) {p : ENNReal} (hp : (1 : ENNReal) < p) :
  Filter.Tendsto
    (fun t =>
      ∫ (a : ℕ),
        Telescopic.Ladder.height κ p a ∂Telescopic.chainLaw Telescopic.Ladder.start (Telescopic.Ladder.ladder κ) t)
    Filter.atTop (nhds (0 : ℝ))
```

Rests on: `Telescopic.chainLaw`, `Telescopic.Ladder.start`, `Telescopic.Ladder.ladder`, `Telescopic.Ladder.climb`, `Telescopic.Ladder.height`

### `Telescopic.Ladder.tail_le`
<!-- Telescopic.Ladder.tail_le | 6607034993988905149 | 9033582227499474290 -->

The meeting time has a power tail: for `t ≥ 1`, `ℙ(τ > t) ≤ L ^ κ t ^ (-κ)`.

```lean
Telescopic.Ladder.tail_le.{u_1} {κ : ℝ} {Ω : Type u_1} [MeasurableSpace Ω] {μ : MeasureTheory.Measure Ω}
  {W : ℕ → Ω → ℕ × ℕ} {L : ℕ} (hκ : (0 : ℝ) < κ) (hL : (1 : ℕ) ≤ L)
  (hW :
    Telescopic.IsReplicate (Telescopic.Ladder.ladder κ)
      ((Telescopic.Ladder.ladder κ).parallelComp (Telescopic.Ladder.ladder κ)) Telescopic.Ladder.start L μ W)
  {t : ℕ} (ht : (1 : ℕ) ≤ t) : μ {ω | ↑t < Telescopic.meetingTime L W ω} ≤ ↑L ^ κ * ↑t ^ (-κ)
```

Rests on: `Telescopic.IsReplicate`, `Telescopic.laneStep`, `Telescopic.Ladder.ladder`, `Telescopic.Ladder.climb`, `Telescopic.Ladder.start`, `Telescopic.meetingTime`

### `Telescopic.Ladder.ae_snd_zero`
<!-- Telescopic.Ladder.ae_snd_zero | 2336944138749374793 | 4157781918583064922 -->

With probability 1, if the second chain is at 0 it stays there.

```lean
Telescopic.Ladder.ae_snd_zero.{u_1} {κ : ℝ} {Ω : Type u_1} [MeasurableSpace Ω] {μ : MeasureTheory.Measure Ω}
  {W : ℕ → Ω → ℕ × ℕ} {L : ℕ} (hκ : (0 : ℝ) < κ)
  (hW :
    Telescopic.IsReplicate (Telescopic.Ladder.ladder κ)
      ((Telescopic.Ladder.ladder κ).parallelComp (Telescopic.Ladder.ladder κ)) Telescopic.Ladder.start L μ W) :
  ∀ᵐ (ω : Ω) ∂μ, ∀ (t : ℕ), (W (0 : ℕ) ω).2 = (0 : ℕ) → (W t ω).2 = (0 : ℕ)
```

Rests on: `Telescopic.IsReplicate`, `Telescopic.laneStep`, `Telescopic.Ladder.ladder`, `Telescopic.Ladder.climb`, `Telescopic.Ladder.start`

## Telescopic.Estimator.Existence

### `Telescopic.exists_isReplicate`
<!-- Telescopic.exists_isReplicate | 18072309556825926320 | 12776926973234765199 -->

**Replicates exist** for every initial distribution, every kernel and every coupling. One of
them is the infinite run of the engine: `X 0` and `Y 0` are independent draws from `π₀`, and given
all states up to time `t`, the next pair is drawn by one iteration from the pair at time `t`.

```lean
Telescopic.exists_isReplicate.{u_1} {E : Type u_1} [MeasurableSpace E] [MeasurableEq E]
  (P : ProbabilityTheory.Kernel E E) (Q : ProbabilityTheory.Kernel (E × E) (E × E)) (π₀ : MeasureTheory.Measure E)
  (L : ℕ) [ProbabilityTheory.IsMarkovKernel P] [ProbabilityTheory.IsMarkovKernel Q]
  [MeasureTheory.IsProbabilityMeasure π₀] :
  ∃ μ,
    (Telescopic.IsReplicate P Q π₀ L μ fun t ω => ω t) ∧
      MeasureTheory.Measure.map (fun ω => ω (0 : ℕ)) μ = π₀.prod π₀ ∧
        ∀ (t : ℕ),
          MeasureTheory.Measure.map (fun ω => (Preorder.frestrictLe t ω, ω (t + (1 : ℕ)))) μ =
            (MeasureTheory.Measure.map (Preorder.frestrictLe t) μ).compProd
              ((Telescopic.laneStep P Q L t).comap (fun x => x ⟨t, ⋯⟩) ⋯)
```

Rests on: `Telescopic.IsReplicate`, `Telescopic.laneStep`

## Telescopic.Estimator.Sharp

### `Telescopic.Ladder.climbing`
<!-- Telescopic.Ladder.climbing | 1237794601255295854 | 7681736317893218020 -->

The paths on which the second chain starts at 0 and the first climbs up to time `n`.

```lean
Telescopic.Ladder.climbing (n : ℕ) : Set (ℕ → ℕ × ℕ) :=
  {ω | ∀ t ≤ n, ω t = (t + (1 : ℕ), (0 : ℕ))}
```

### `Telescopic.Ladder.measure_climbing`
<!-- Telescopic.Ladder.measure_climbing | 2264140224148782218 | 8196975576334534429 -->

A climbing path has probability `(n + 1) ^ (-κ) / 4`.

```lean
Telescopic.Ladder.measure_climbing {κ : ℝ} {L : ℕ} (hκ : (0 : ℝ) < κ) {μ : MeasureTheory.Measure (ℕ → ℕ × ℕ)}
  (hind : MeasureTheory.Measure.map (fun ω => ω (0 : ℕ)) μ = Telescopic.Ladder.start.prod Telescopic.Ladder.start)
  (hpast :
    ∀ (t : ℕ),
      MeasureTheory.Measure.map (fun ω => (Preorder.frestrictLe t ω, ω (t + (1 : ℕ)))) μ =
        (MeasureTheory.Measure.map (Preorder.frestrictLe t) μ).compProd
          ((Telescopic.laneStep (Telescopic.Ladder.ladder κ)
                ((Telescopic.Ladder.ladder κ).parallelComp (Telescopic.Ladder.ladder κ)) L t).comap
            (fun x => x ⟨t, ⋯⟩) ⋯))
  [MeasureTheory.IsProbabilityMeasure μ] (n : ℕ) :
  μ (Telescopic.Ladder.climbing n) = ↑((1 / 4 : NNReal) * Telescopic.Ladder.alive κ n)
```

Rests on: `Telescopic.Ladder.start`, `Telescopic.laneStep`, `Telescopic.Ladder.ladder`, `Telescopic.Ladder.climb`, `Telescopic.Ladder.climbing`, `Telescopic.Ladder.alive`

### `Telescopic.Ladder.le_replicateEstimate`
<!-- Telescopic.Ladder.le_replicateEstimate | 8922637829427660929 | 16355259984732810035 -->

On a climbing path the estimate is at least `J ^ (1 + κ / p) / |S|` once the first chain has
climbed for `l + 2 J L` steps, for any averaged time `l`.

```lean
Telescopic.Ladder.le_replicateEstimate {κ : ℝ} {L : ℕ} {p : ENNReal} (hκ : (0 : ℝ) < κ) (hL : (1 : ℕ) ≤ L)
  {S : Finset ℕ} {l : ℕ} (hl : l ∈ S) {J : ℕ} {ω : ℕ → ℕ × ℕ}
  (hω : ω ∈ Telescopic.Ladder.climbing (l + (2 : ℕ) * J * L)) (hzero : ∀ (t : ℕ), (ω t).2 = (0 : ℕ))
  (hmeet : Telescopic.meetingTime L (fun t ω => ω t) ω ≠ ⊤) :
  (↑S.card)⁻¹ * ↑J ^ ((1 : ℝ) + κ / p.toReal) ≤
    Telescopic.replicateEstimate S L (fun t ω => ω t) (Telescopic.Ladder.height κ p) ω
```

Rests on: `Telescopic.Ladder.climbing`, `Telescopic.meetingTime`, `Telescopic.replicateEstimate`, `Telescopic.estimate`, `Telescopic.lagCount`, `Telescopic.lagDiff`, `Telescopic.pathX`, `Telescopic.pathY`, `Telescopic.Ladder.height`

### `Telescopic.Ladder.le_rpow_mul_alive`
<!-- Telescopic.Ladder.le_rpow_mul_alive | 17713272986383990499 | 14209946392145024193 -->

For `r ≥ κ` and `J ≥ 1`, the factor `J ^ r` makes up for the probability of climbing for
`l + 2 J L` steps. The product is at least a constant that does not depend on `J`.

```lean
Telescopic.Ladder.le_rpow_mul_alive {κ : ℝ} {L : ℕ} (hκ : (0 : ℝ) < κ) {r : ℝ} (hr : κ ≤ r) (l : ℕ) {J : ℕ}
  (hJ : (1 : ℕ) ≤ J) : ↑(l + (2 : ℕ) * L + (1 : ℕ)) ^ (-κ) ≤ ↑J ^ r * Telescopic.Ladder.alive κ (l + (2 : ℕ) * J * L)
```

Rests on: `Telescopic.Ladder.alive`

### `Telescopic.Ladder.exists_moment_eq_top`
<!-- Telescopic.Ladder.exists_moment_eq_top | 16515060455807941899 | 3652799739289142839 -->

**The threshold cannot be lowered.** For all `1 ≤ q < p` and every `κ > 0` with
`κ (1 / q - 1 / p) ≤ 1`, the chain `ladder κ`, with its two copies moved independently until they
meet, has a replicate for every lag `L ≥ 1` such that

* the coupling moves each chain by the kernel, and the target `δ_0` is invariant,
* the test function has a `p`-norm of at most 1 along the chain,
* `ℙ(τ > t) ≤ L ^ κ t ^ (-κ)`, and
* the mean of the test function converges to its mean under the target,

and still the estimate has an infinite `q`-th moment, for every nonempty averaging set. With `q = 1`
the estimate has no finite mean, and with `q = 2` it has an infinite second moment. So the
thresholds `p / (p - 1)` and `2 p / (p - 2)` for `κ` are the lowest that these conditions allow.

```lean
Telescopic.Ladder.exists_moment_eq_top {κ : ℝ} {L : ℕ} (hκ : (0 : ℝ) < κ) {p q : ENNReal} (hq : (1 : ENNReal) ≤ q)
  (hqp : q < p) (hle : κ * ((1 : ℝ) / q.toReal - (1 : ℝ) / p.toReal) ≤ (1 : ℝ)) (hL : (1 : ℕ) ≤ L) :
  ∃ μ,
    (Telescopic.IsReplicate (Telescopic.Ladder.ladder κ)
        ((Telescopic.Ladder.ladder κ).parallelComp (Telescopic.Ladder.ladder κ)) Telescopic.Ladder.start L μ fun t ω =>
        ω t) ∧
      Telescopic.IsCoupling (Telescopic.Ladder.ladder κ)
          ((Telescopic.Ladder.ladder κ).parallelComp (Telescopic.Ladder.ladder κ)) ∧
        (MeasureTheory.Measure.dirac (0 : ℕ)).bind ⇑(Telescopic.Ladder.ladder κ) = MeasureTheory.Measure.dirac (0 : ℕ) ∧
          (∀ (t : ℕ),
              MeasureTheory.eLpNorm (Telescopic.Ladder.height κ p) p
                  (Telescopic.chainLaw Telescopic.Ladder.start (Telescopic.Ladder.ladder κ) t) ≤
                (1 : ENNReal)) ∧
            (∀ (t : ℕ), (1 : ℕ) ≤ t → μ {ω | ↑t < Telescopic.meetingTime L (fun t ω => ω t) ω} ≤ ↑L ^ κ * ↑t ^ (-κ)) ∧
              Filter.Tendsto
                  (fun t =>
                    ∫ (a : ℕ),
                      Telescopic.Ladder.height κ p
                        a ∂Telescopic.chainLaw Telescopic.Ladder.start (Telescopic.Ladder.ladder κ) t)
                  Filter.atTop (nhds (∫ (a : ℕ), Telescopic.Ladder.height κ p a ∂MeasureTheory.Measure.dirac (0 : ℕ))) ∧
                ∀ (S : Finset ℕ),
                  S.Nonempty →
                    ∫⁻ (ω : ℕ → ℕ × ℕ),
                        ‖Telescopic.replicateEstimate S L (fun t ω => ω t) (Telescopic.Ladder.height κ p) ω‖ₑ ^
                          q.toReal ∂μ =
                      ⊤
```

Rests on: `Telescopic.IsReplicate`, `Telescopic.laneStep`, `Telescopic.Ladder.ladder`, `Telescopic.Ladder.climb`, `Telescopic.Ladder.start`, `Telescopic.IsCoupling`, `Telescopic.Ladder.height`, `Telescopic.chainLaw`, `Telescopic.meetingTime`, `Telescopic.replicateEstimate`, `Telescopic.estimate`, `Telescopic.lagCount`, `Telescopic.lagDiff`, `Telescopic.pathX`, `Telescopic.pathY`

## Telescopic.Estimator.Stationary

### `Telescopic.pairLaw`
<!-- Telescopic.pairLaw | 13248678706798452652 | 14518623804942996174 -->

The law of a pair after `t` iterations without a lag, from the initial law `ρ`.

```lean
Telescopic.pairLaw.{u_1} {E : Type u_1} [MeasurableSpace E] [MeasurableEq E] (P : ProbabilityTheory.Kernel E E)
  (Q : ProbabilityTheory.Kernel (E × E) (E × E)) (ρ : MeasureTheory.Measure (E × E)) : ℕ → MeasureTheory.Measure (E × E)
∀ {E : Type u_1} [inst : MeasurableSpace E] [inst_1 : MeasurableEq E] (P : ProbabilityTheory.Kernel E E)
  (Q : ProbabilityTheory.Kernel (E × E) (E × E)) (ρ : MeasureTheory.Measure (E × E)),
  Telescopic.pairLaw P Q ρ (0 : ℕ) = ρ
∀ {E : Type u_1} [inst : MeasurableSpace E] [inst_1 : MeasurableEq E] (P : ProbabilityTheory.Kernel E E)
  (Q : ProbabilityTheory.Kernel (E × E) (E × E)) (ρ : MeasureTheory.Measure (E × E)) (t : ℕ),
  Telescopic.pairLaw P Q ρ t.succ = (Telescopic.pairLaw P Q ρ t).bind ⇑(Telescopic.laneStep P Q (0 : ℕ) t)
```

Rests on: `Telescopic.laneStep`

### `Telescopic.IsReplicate.map_le_pairLaw`
<!-- Telescopic.IsReplicate.map_le_pairLaw | 728377218902227288 | 12800033485780574868 -->

After the lag, the law of a pair is at most `B ^ 2` times the law of a pair without a lag whose
chains start independently from the target.

```lean
Telescopic.IsReplicate.map_le_pairLaw.{u_1, u_2} {E : Type u_1} [MeasurableSpace E] [MeasurableEq E] {Ω : Type u_2}
  [MeasurableSpace Ω] {P : ProbabilityTheory.Kernel E E} {Q : ProbabilityTheory.Kernel (E × E) (E × E)}
  {π π₀ : MeasureTheory.Measure E} {L : ℕ} {μ : MeasureTheory.Measure Ω} {W : ℕ → Ω → E × E}
  [ProbabilityTheory.IsMarkovKernel P] [ProbabilityTheory.IsMarkovKernel Q] [MeasureTheory.IsProbabilityMeasure π]
  [MeasureTheory.IsProbabilityMeasure π₀] (hW : Telescopic.IsReplicate P Q π₀ L μ W)
  (hind : MeasureTheory.Measure.map (W (0 : ℕ)) μ = π₀.prod π₀) (hπ : π.bind ⇑P = π) {B : ENNReal} (hB : π₀ ≤ B • π)
  (n : ℕ) : MeasureTheory.Measure.map (W (n + L)) μ ≤ (B * B) • Telescopic.pairLaw P Q (π.prod π) n
```

Rests on: `Telescopic.IsReplicate`, `Telescopic.laneStep`, `Telescopic.pairLaw`

### `Telescopic.IsReplicate.pairLaw_ne`
<!-- Telescopic.IsReplicate.pairLaw_ne | 7608577762700038348 | 11589483383414865655 -->

The probability that a pair without a lag, started independently from the target, has not met
after `n` iterations.

```lean
Telescopic.IsReplicate.pairLaw_ne.{u_1, u_3} {E : Type u_1} [MeasurableSpace E] [MeasurableEq E] {Ω' : Type u_3}
  [MeasurableSpace Ω'] {P : ProbabilityTheory.Kernel E E} {Q : ProbabilityTheory.Kernel (E × E) (E × E)}
  {π : MeasureTheory.Measure E} {μ' : MeasureTheory.Measure Ω'} {W' : ℕ → Ω' → E × E}
  [ProbabilityTheory.IsMarkovKernel P] [ProbabilityTheory.IsMarkovKernel Q] [MeasureTheory.IsProbabilityMeasure π]
  (hW' : Telescopic.IsReplicate P Q π (0 : ℕ) μ' W') (hind' : MeasureTheory.Measure.map (W' (0 : ℕ)) μ' = π.prod π)
  (n : ℕ) : (Telescopic.pairLaw P Q (π.prod π) n) {z | z.1 ≠ z.2} = μ' {ω | ↑n < Telescopic.meetingTime (0 : ℕ) W' ω}
```

Rests on: `Telescopic.IsReplicate`, `Telescopic.laneStep`, `Telescopic.pairLaw`, `Telescopic.meetingTime`

### `Telescopic.IsReplicate.measure_lt_meetingTime_le_stationary`
<!-- Telescopic.IsReplicate.measure_lt_meetingTime_le_stationary | 6314623120427755916 | 8134404312421940435 -->

**The tail of the meeting time, from that under the target.** If the initial states are
independent, `P` leaves `π` invariant and `π₀` is at most `B` times `π`, then
`ℙ(τ > n + L) ≤ B ^ 2 ℙ(τ' > n)`, where `τ'` is the time at which two chains started independently
from `π` and coupled without a lag meet.

```lean
Telescopic.IsReplicate.measure_lt_meetingTime_le_stationary.{u_1, u_2, u_3} {E : Type u_1} [MeasurableSpace E]
  [MeasurableEq E] {Ω : Type u_2} {Ω' : Type u_3} [MeasurableSpace Ω] [MeasurableSpace Ω']
  {P : ProbabilityTheory.Kernel E E} {Q : ProbabilityTheory.Kernel (E × E) (E × E)} {π π₀ : MeasureTheory.Measure E}
  {L : ℕ} {μ : MeasureTheory.Measure Ω} {W : ℕ → Ω → E × E} {μ' : MeasureTheory.Measure Ω'} {W' : ℕ → Ω' → E × E}
  [ProbabilityTheory.IsMarkovKernel P] [ProbabilityTheory.IsMarkovKernel Q] [MeasureTheory.IsProbabilityMeasure π]
  [MeasureTheory.IsProbabilityMeasure π₀] (hW : Telescopic.IsReplicate P Q π₀ L μ W)
  (hind : MeasureTheory.Measure.map (W (0 : ℕ)) μ = π₀.prod π₀) (hW' : Telescopic.IsReplicate P Q π (0 : ℕ) μ' W')
  (hind' : MeasureTheory.Measure.map (W' (0 : ℕ)) μ' = π.prod π) (hπ : π.bind ⇑P = π) {B : ENNReal} (hB : π₀ ≤ B • π)
  (n : ℕ) : μ {ω | ↑(n + L) < Telescopic.meetingTime L W ω} ≤ B * B * μ' {ω | ↑n < Telescopic.meetingTime (0 : ℕ) W' ω}
```

Rests on: `Telescopic.IsReplicate`, `Telescopic.laneStep`, `Telescopic.meetingTime`

### `Telescopic.IsReplicate.tendsto_integral_chainLaw`
<!-- Telescopic.IsReplicate.tendsto_integral_chainLaw | 13672406610389137926 | 15944476951200324741 -->

**The mean converges.** If the coupling moves each chain by `P`, `P` leaves `π` invariant,
`π₀` is at most `B` times `π` for a finite `B`, two chains started independently from `π` meet with
probability 1 and `h` has `p > 1` moments under `π`, then the mean of `h` under the law of the chain
from `π₀` converges to its mean under `π`.

```lean
Telescopic.IsReplicate.tendsto_integral_chainLaw.{u_1, u_3, u_4} {E : Type u_1} [MeasurableSpace E] [MeasurableEq E]
  {Ω' : Type u_3} {F : Type u_4} [MeasurableSpace Ω'] [NormedAddCommGroup F] {P : ProbabilityTheory.Kernel E E}
  {Q : ProbabilityTheory.Kernel (E × E) (E × E)} {π π₀ : MeasureTheory.Measure E} {μ' : MeasureTheory.Measure Ω'}
  {W' : ℕ → Ω' → E × E} [ProbabilityTheory.IsMarkovKernel P] [ProbabilityTheory.IsMarkovKernel Q]
  [MeasureTheory.IsProbabilityMeasure π] [MeasureTheory.IsProbabilityMeasure π₀] [NormedSpace ℝ F]
  (hQ : Telescopic.IsCoupling P Q) (hW' : Telescopic.IsReplicate P Q π (0 : ℕ) μ' W')
  (hind' : MeasureTheory.Measure.map (W' (0 : ℕ)) μ' = π.prod π) (hπ : π.bind ⇑P = π) {B : ENNReal} (hBtop : B ≠ ⊤)
  (hB : π₀ ≤ B • π) {h : E → F} {p : ENNReal} (hp : (1 : ENNReal) < p) (hh : MeasureTheory.MemLp h p π)
  (hmeet :
    Filter.Tendsto (fun t => μ' {ω | ↑t < Telescopic.meetingTime (0 : ℕ) W' ω}) Filter.atTop (nhds (0 : ENNReal))) :
  Filter.Tendsto (fun t => ∫ (x : E), h x ∂Telescopic.chainLaw π₀ P t) Filter.atTop (nhds (∫ (x : E), h x ∂π))
```

Rests on: `Telescopic.IsCoupling`, `Telescopic.IsReplicate`, `Telescopic.laneStep`, `Telescopic.meetingTime`, `Telescopic.chainLaw`

### `Telescopic.IsReplicate.memLp_and_integral_of_stationary`
<!-- Telescopic.IsReplicate.memLp_and_integral_of_stationary | 13214124107805319548 | 11000859878690446622 -->

**Unbiased, with conditions on the target.** Suppose that

* the coupling moves each chain by `P`,
* `P` leaves `π` invariant, and the initial distribution is at most `B` times `π` for a finite `B`,
* the two initial states of the replicate are independent,
* `h` has `p > q ≥ 1` moments under `π`, and
* the sum over `t` of `ℙ(τ' > t) ^ (1 / q - 1 / p)` is finite, where `τ'` is the time at which two
  chains started independently from `π` and coupled without a lag meet.

Then the estimate has a finite `q`-th moment and its mean is the expectation of `h` under `π`, for
every lag `L ≥ 1` and every nonempty averaging set. The convergence of the chain is a consequence
and is not assumed.

```lean
Telescopic.IsReplicate.memLp_and_integral_of_stationary.{u_1, u_2, u_3, u_4} {E : Type u_1} [MeasurableSpace E]
  [MeasurableEq E] {Ω : Type u_2} {Ω' : Type u_3} {F : Type u_4} [MeasurableSpace Ω] [MeasurableSpace Ω']
  [NormedAddCommGroup F] {P : ProbabilityTheory.Kernel E E} {Q : ProbabilityTheory.Kernel (E × E) (E × E)}
  {π π₀ : MeasureTheory.Measure E} {L : ℕ} {μ : MeasureTheory.Measure Ω} {W : ℕ → Ω → E × E}
  {μ' : MeasureTheory.Measure Ω'} {W' : ℕ → Ω' → E × E} [ProbabilityTheory.IsMarkovKernel P]
  [ProbabilityTheory.IsMarkovKernel Q] [MeasureTheory.IsProbabilityMeasure π] [MeasureTheory.IsProbabilityMeasure π₀]
  [NormedSpace ℝ F] (hQ : Telescopic.IsCoupling P Q) (hW : Telescopic.IsReplicate P Q π₀ L μ W)
  (hind : MeasureTheory.Measure.map (W (0 : ℕ)) μ = π₀.prod π₀) (hW' : Telescopic.IsReplicate P Q π (0 : ℕ) μ' W')
  (hind' : MeasureTheory.Measure.map (W' (0 : ℕ)) μ' = π.prod π) (hπ : π.bind ⇑P = π) {B : ENNReal} (hBtop : B ≠ ⊤)
  (hB : π₀ ≤ B • π) (hL : (1 : ℕ) ≤ L) {S : Finset ℕ} (hS : S.Nonempty) {h : E → F} {p q : ENNReal}
  (hq : (1 : ENNReal) ≤ q) (hqp : q < p) (hh : MeasureTheory.MemLp h p π)
  (htail :
    ∑' (t : ℕ), μ' {ω | ↑t < Telescopic.meetingTime (0 : ℕ) W' ω} ^ ((1 : ℝ) / q.toReal - (1 : ℝ) / p.toReal) ≠ ⊤) :
  MeasureTheory.MemLp (Telescopic.replicateEstimate S L W h) q μ ∧
    ∫ (ω : Ω), Telescopic.replicateEstimate S L W h ω ∂μ = ∫ (x : E), h x ∂π
```

Rests on: `Telescopic.IsCoupling`, `Telescopic.IsReplicate`, `Telescopic.laneStep`, `Telescopic.meetingTime`, `Telescopic.replicateEstimate`, `Telescopic.estimate`, `Telescopic.lagCount`, `Telescopic.lagDiff`, `Telescopic.pathX`, `Telescopic.pathY`

### `Telescopic.IsReplicate.memLp_and_integral_of_stationary_moment`
<!-- Telescopic.IsReplicate.memLp_and_integral_of_stationary_moment | 15262105119494684155 | 5504618386573287509 -->

**The conditions of Douc, Jacob, Lee and Vats (2022), Theorem 17.** In place of the sum over
the tail, the meeting time `τ'` of two chains started independently from `π` has a finite moment
`E[τ' ^ κ]` with `κ (1 / q - 1 / p) > 1`. With `q = 1` this is `κ > 1` and
`p > κ / (κ - 1)`, and with `q = 2` it is `κ > 2` and `p > 2 κ / (κ - 2)`.
The proof does not use that `P` is irreducible.

```lean
Telescopic.IsReplicate.memLp_and_integral_of_stationary_moment.{u_1, u_2, u_3, u_4} {E : Type u_1} [MeasurableSpace E]
  [MeasurableEq E] {Ω : Type u_2} {Ω' : Type u_3} {F : Type u_4} [MeasurableSpace Ω] [MeasurableSpace Ω']
  [NormedAddCommGroup F] {P : ProbabilityTheory.Kernel E E} {Q : ProbabilityTheory.Kernel (E × E) (E × E)}
  {π π₀ : MeasureTheory.Measure E} {L : ℕ} {μ : MeasureTheory.Measure Ω} {W : ℕ → Ω → E × E}
  {μ' : MeasureTheory.Measure Ω'} {W' : ℕ → Ω' → E × E} [ProbabilityTheory.IsMarkovKernel P]
  [ProbabilityTheory.IsMarkovKernel Q] [MeasureTheory.IsProbabilityMeasure π] [MeasureTheory.IsProbabilityMeasure π₀]
  [NormedSpace ℝ F] (hQ : Telescopic.IsCoupling P Q) (hW : Telescopic.IsReplicate P Q π₀ L μ W)
  (hind : MeasureTheory.Measure.map (W (0 : ℕ)) μ = π₀.prod π₀) (hW' : Telescopic.IsReplicate P Q π (0 : ℕ) μ' W')
  (hind' : MeasureTheory.Measure.map (W' (0 : ℕ)) μ' = π.prod π) (hπ : π.bind ⇑P = π) {B : ENNReal} (hBtop : B ≠ ⊤)
  (hB : π₀ ≤ B • π) (hL : (1 : ℕ) ≤ L) {S : Finset ℕ} (hS : S.Nonempty) {h : E → F} {p q : ENNReal}
  (hq : (1 : ENNReal) ≤ q) (hqp : q < p) (hh : MeasureTheory.MemLp h p π) {κ : ℝ} (hκ0 : (0 : ℝ) < κ)
  (hκ : (1 : ℝ) < κ * ((1 : ℝ) / q.toReal - (1 : ℝ) / p.toReal))
  (hmoment : ∫⁻ (ω : Ω'), ↑(Telescopic.meetingTime (0 : ℕ) W' ω) ^ κ ∂μ' ≠ ⊤) :
  MeasureTheory.MemLp (Telescopic.replicateEstimate S L W h) q μ ∧
    ∫ (ω : Ω), Telescopic.replicateEstimate S L W h ω ∂μ = ∫ (x : E), h x ∂π
```

Rests on: `Telescopic.IsCoupling`, `Telescopic.IsReplicate`, `Telescopic.laneStep`, `Telescopic.meetingTime`, `Telescopic.replicateEstimate`, `Telescopic.estimate`, `Telescopic.lagCount`, `Telescopic.lagDiff`, `Telescopic.pathX`, `Telescopic.pathY`

## Telescopic.Estimator.Example

### `Telescopic.Example.switch`
<!-- Telescopic.Example.switch | 1838953338117612663 | 15014270995642608341 -->

From either state, stay with probability 3/4 and switch with probability 1/4.

```lean
Telescopic.Example.switch : ProbabilityTheory.Kernel Bool Bool :=
  ProbabilityTheory.Kernel.ofFunOfCountable fun x =>
  (3 / 4 : NNReal) • MeasureTheory.Measure.dirac x + (1 / 4 : NNReal) • MeasureTheory.Measure.dirac !x
```

### `Telescopic.Example.independent`
<!-- Telescopic.Example.independent | 203804761435366584 | 12789059212869829163 -->

The coupling that moves the two chains independently.

```lean
Telescopic.Example.independent : ProbabilityTheory.Kernel (Bool × Bool) (Bool × Bool) :=
  Telescopic.Example.switch.parallelComp Telescopic.Example.switch
```

Rests on: `Telescopic.Example.switch`

### `Telescopic.Example.isTrue`
<!-- Telescopic.Example.isTrue | 16612976223395556804 | 15594784562520067700 -->

The test function: 1 on `true` and 0 on `false`, whose mean under the target is 1/2.

```lean
Telescopic.Example.isTrue (x : Bool) : ℝ :=
  if x = true then (1 : ℝ) else (0 : ℝ)
```

### `Telescopic.Example.mean_chain`
<!-- Telescopic.Example.mean_chain | 17249180392918817179 | 11905491558866593085 -->

The mean of the chain is `1/2 + (1/2) ^ (t + 1)`, which is not 1/2 at any time `t`.

```lean
Telescopic.Example.mean_chain (t : ℕ) :
  ∫ (x : Bool),
      Telescopic.Example.isTrue x ∂Telescopic.chainLaw (MeasureTheory.Measure.dirac true) Telescopic.Example.switch t =
    (1 / 2 : ℝ) + (1 / 2 : ℝ) ^ (t + (1 : ℕ))
```

Rests on: `Telescopic.chainLaw`, `Telescopic.Example.switch`, `Telescopic.Example.isTrue`

### `Telescopic.Example.exists_unbiased`
<!-- Telescopic.Example.exists_unbiased | 16234135783707124022 | 13661391358115927184 -->

**The conditions hold together, and the estimate removes the bias of the start.** A replicate
of this chain exists, and with lag 3 and the averaged times 2, 4, 6, 8 and 10 its estimate has a
finite second moment and the mean 1/2, although the chain itself has a mean above 1/2 at every
time.

```lean
Telescopic.Example.exists_unbiased :
  ∃ μ,
    (Telescopic.IsReplicate Telescopic.Example.switch Telescopic.Example.independent (MeasureTheory.Measure.dirac true)
        (3 : ℕ) μ fun t ω => ω t) ∧
      MeasureTheory.MemLp
          (Telescopic.replicateEstimate (Telescopic.averagingTimes (2 : ℕ) (10 : ℕ) (2 : ℕ)) (3 : ℕ) (fun t ω => ω t)
            Telescopic.Example.isTrue)
          (2 : ENNReal) μ ∧
        ∫ (ω : ℕ → Bool × Bool),
              Telescopic.replicateEstimate (Telescopic.averagingTimes (2 : ℕ) (10 : ℕ) (2 : ℕ)) (3 : ℕ) (fun t ω => ω t)
                Telescopic.Example.isTrue ω ∂μ =
            (1 / 2 : ℝ) ∧
          ∀ (t : ℕ),
            (1 / 2 : ℝ) <
              ∫ (x : Bool),
                Telescopic.Example.isTrue
                  x ∂Telescopic.chainLaw (MeasureTheory.Measure.dirac true) Telescopic.Example.switch t
```

Rests on: `Telescopic.IsReplicate`, `Telescopic.laneStep`, `Telescopic.Example.switch`, `Telescopic.Example.independent`, `Telescopic.replicateEstimate`, `Telescopic.estimate`, `Telescopic.lagCount`, `Telescopic.lagDiff`, `Telescopic.meetingTime`, `Telescopic.pathX`, `Telescopic.pathY`, `Telescopic.averagingTimes`, `Telescopic.Example.isTrue`, `Telescopic.chainLaw`
