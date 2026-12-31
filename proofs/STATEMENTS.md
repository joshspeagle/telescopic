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

### `Telescopic.IsReplicate.map_eq_prod`
<!-- Telescopic.IsReplicate.map_eq_prod | 8916081303161951589 | 4151485775945419306 -->

At each time up to the lag, the two states of a pair with independent initial states are
independent, and the second has the law `π₀`.

```lean
Telescopic.IsReplicate.map_eq_prod.{u_1, u_2} {E : Type u_1} [MeasurableSpace E] [MeasurableEq E] {Ω : Type u_2}
  [MeasurableSpace Ω] {P : ProbabilityTheory.Kernel E E} {Q : ProbabilityTheory.Kernel (E × E) (E × E)}
  {π₀ : MeasureTheory.Measure E} {L : ℕ} {μ : MeasureTheory.Measure Ω} {W : ℕ → Ω → E × E}
  [ProbabilityTheory.IsMarkovKernel P] [ProbabilityTheory.IsMarkovKernel Q] [MeasureTheory.IsProbabilityMeasure π₀]
  (hW : Telescopic.IsReplicate P Q π₀ L μ W) (hind : MeasureTheory.Measure.map (W (0 : ℕ)) μ = π₀.prod π₀) {t : ℕ}
  (ht : t ≤ L) : MeasureTheory.Measure.map (W t) μ = (Telescopic.chainLaw π₀ P t).prod π₀
```

Rests on: `Telescopic.IsReplicate`, `Telescopic.laneStep`, `Telescopic.chainLaw`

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

## Telescopic.Kernels.Coupling

### `Telescopic.Couples`
<!-- Telescopic.Couples | 17909487158516410618 | 14042094571057073970 -->

`Q` couples two draws of the kernel `P`: from the pair `(x, y)`, the first draw alone has the
law `P x`, and the second has the law `P y`. This holds from equal states too, which `IsCoupling`
does not ask. The kernel can be a whole step, or only the random numbers behind one.

```lean
Telescopic.Couples.{u_1, u_2} {A : Type u_1} {B : Type u_2} [MeasurableSpace A] [MeasurableSpace B]
  (P : ProbabilityTheory.Kernel A B) (Q : ProbabilityTheory.Kernel (A × A) (B × B)) : Prop
Telescopic.Couples.mk.{u_1, u_2} {A : Type u_1} {B : Type u_2} [MeasurableSpace A] [MeasurableSpace B]
  {P : ProbabilityTheory.Kernel A B} {Q : ProbabilityTheory.Kernel (A × A) (B × B)}
  (fst : ∀ (x y : A), MeasureTheory.Measure.map Prod.fst (Q (x, y)) = P x)
  (snd : ∀ (x y : A), MeasureTheory.Measure.map Prod.snd (Q (x, y)) = P y) : Telescopic.Couples P Q
```

### `Telescopic.Faithful`
<!-- Telescopic.Faithful | 10415842577036406773 | 17324394825836258195 -->

`Q` keeps equal states equal: from `(x, x)`, both draws are the same with probability one.

```lean
Telescopic.Faithful.{u_1, u_2} {A : Type u_1} {B : Type u_2} [MeasurableSpace A] [MeasurableSpace B]
  (Q : ProbabilityTheory.Kernel (A × A) (B × B)) : Prop :=
  ∀ (x : A), ∀ᵐ (p : B × B) ∂Q (x, x), p.1 = p.2
```

### `Telescopic.Couples.isCoupling`
<!-- Telescopic.Couples.isCoupling | 4654542086663591571 | 5939459444755735300 -->

A coupling that holds from every pair is what the engine needs.

```lean
Telescopic.Couples.isCoupling.{u_1} {A : Type u_1} [MeasurableSpace A] {P : ProbabilityTheory.Kernel A A}
  {Q : ProbabilityTheory.Kernel (A × A) (A × A)} (h : Telescopic.Couples P Q) : Telescopic.IsCoupling P Q
```

Rests on: `Telescopic.Couples`, `Telescopic.IsCoupling`

### `Telescopic.Couples.comp`
<!-- Telescopic.Couples.comp | 12839622780548009407 | 9099826773131134274 -->

Two coupled steps in turn couple the two steps in turn, as in a sweep over blocks.

```lean
Telescopic.Couples.comp.{u_1, u_2, u_3} {A : Type u_1} {B : Type u_2} {C : Type u_3} [MeasurableSpace A]
  [MeasurableSpace B] [MeasurableSpace C] {P : ProbabilityTheory.Kernel A B} {R : ProbabilityTheory.Kernel B C}
  {K : ProbabilityTheory.Kernel (A × A) (B × B)} {Q : ProbabilityTheory.Kernel (B × B) (C × C)}
  (hR : Telescopic.Couples R Q) (hP : Telescopic.Couples P K) : Telescopic.Couples (R.comp P) (Q.comp K)
```

Rests on: `Telescopic.Couples`

### `Telescopic.Couples.piecewise`
<!-- Telescopic.Couples.piecewise | 2690051212361164593 | 256097408019371896 -->

A coupled step can choose between two couplings by a rule that reads both states, as the
two-scale coupling does with their distance.

```lean
Telescopic.Couples.piecewise.{u_1, u_2} {A : Type u_1} {B : Type u_2} [MeasurableSpace A] [MeasurableSpace B]
  {P : ProbabilityTheory.Kernel A B} {Q Q' : ProbabilityTheory.Kernel (A × A) (B × B)} {s : Set (A × A)}
  (hs : MeasurableSet s) (h : Telescopic.Couples P Q) (h' : Telescopic.Couples P Q') :
  Telescopic.Couples P (ProbabilityTheory.Kernel.piecewise hs Q Q')
```

Rests on: `Telescopic.Couples`

### `Telescopic.oneDrawIfEqual`
<!-- Telescopic.oneDrawIfEqual | 1153955439155459958 | 9872178314970086738 -->

Use one draw of `P` for both chains when the states are equal, and `Q` when they differ.

```lean
Telescopic.oneDrawIfEqual.{u_1, u_2} {A : Type u_1} {B : Type u_2} [MeasurableSpace A] [MeasurableSpace B]
  [MeasurableEq A] (P : ProbabilityTheory.Kernel A B) (Q : ProbabilityTheory.Kernel (A × A) (B × B)) :
  ProbabilityTheory.Kernel (A × A) (B × B) :=
  ProbabilityTheory.Kernel.piecewise ⋯ ((P.map fun x => (x, x)).comap Prod.fst ⋯) Q
```

### `Telescopic.couples_oneDrawIfEqual`
<!-- Telescopic.couples_oneDrawIfEqual | 12584024945462497 | 9783709724459898694 -->

A coupling that holds from different states becomes one from every pair, when equal states use
one draw for both chains.

```lean
Telescopic.couples_oneDrawIfEqual.{u_1, u_2} {A : Type u_1} {B : Type u_2} [MeasurableSpace A] [MeasurableSpace B]
  [MeasurableEq A] {P : ProbabilityTheory.Kernel A B} {Q : ProbabilityTheory.Kernel (A × A) (B × B)}
  (h₁ : ∀ (x y : A), x ≠ y → MeasureTheory.Measure.map Prod.fst (Q (x, y)) = P x)
  (h₂ : ∀ (x y : A), x ≠ y → MeasureTheory.Measure.map Prod.snd (Q (x, y)) = P y) :
  Telescopic.Couples P (Telescopic.oneDrawIfEqual P Q)
```

Rests on: `Telescopic.Couples`, `Telescopic.oneDrawIfEqual`

### `Telescopic.faithful_oneDrawIfEqual`
<!-- Telescopic.faithful_oneDrawIfEqual | 4982785751484952049 | 18215441714410841673 -->

With one draw for both chains from equal states, equal states stay equal.

```lean
Telescopic.faithful_oneDrawIfEqual.{u_1, u_2} {A : Type u_1} {B : Type u_2} [MeasurableSpace A] [MeasurableSpace B]
  [MeasurableEq A] [MeasurableEq B] (P : ProbabilityTheory.Kernel A B) (Q : ProbabilityTheory.Kernel (A × A) (B × B)) :
  Telescopic.Faithful (Telescopic.oneDrawIfEqual P Q)
```

Rests on: `Telescopic.Faithful`, `Telescopic.oneDrawIfEqual`

### `Telescopic.moved`
<!-- Telescopic.moved | 7049775698229522036 | 14410813779463060694 -->

Draw `n` from `κ x` and go to `F (x, n)`.

```lean
Telescopic.moved.{u_1, u_2, u_4} {A : Type u_1} {B : Type u_2} {N : Type u_4} [MeasurableSpace A] [MeasurableSpace B]
  [MeasurableSpace N] (κ : ProbabilityTheory.Kernel A N) (F : A × N → B) : ProbabilityTheory.Kernel A B :=
  (ProbabilityTheory.Kernel.id.prod κ).map F
```

### `Telescopic.both`
<!-- Telescopic.both | 11531232917221580076 | 5413996685578705667 -->

Run the two chains by the same map, each on its own random numbers of a coupled pair.

```lean
Telescopic.both.{u_1, u_2, u_4} {A : Type u_1} {B : Type u_2} {N : Type u_4} (F : A × N → B) (p : (A × A) × N × N) :
  B × B :=
  (F (p.1.1, p.2.1), F (p.1.2, p.2.2))
```

### `Telescopic.Couples.moved`
<!-- Telescopic.Couples.moved | 16715833433378008636 | 18347548192672248067 -->

When the random numbers of the two chains are coupled, so are their moves.

```lean
Telescopic.Couples.moved.{u_1, u_2, u_4} {A : Type u_1} {B : Type u_2} {N : Type u_4} [MeasurableSpace A]
  [MeasurableSpace B] [MeasurableSpace N] {κ : ProbabilityTheory.Kernel A N} [ProbabilityTheory.IsSFiniteKernel κ]
  {Γ : ProbabilityTheory.Kernel (A × A) (N × N)} [ProbabilityTheory.IsSFiniteKernel Γ] (h : Telescopic.Couples κ Γ)
  {F : A × N → B} (hF : Measurable F) :
  Telescopic.Couples (Telescopic.moved κ F) (Telescopic.moved Γ (Telescopic.both F))
```

Rests on: `Telescopic.Couples`, `Telescopic.moved`, `Telescopic.both`

### `Telescopic.common`
<!-- Telescopic.common | 14420036075528766881 | 7768610762285193299 -->

Common random numbers: both chains use the same draw of `ν`.

```lean
Telescopic.common.{u_4, u_6} {N : Type u_4} [MeasurableSpace N] (A : Type u_6) [MeasurableSpace A]
  (ν : MeasureTheory.Measure N) : ProbabilityTheory.Kernel (A × A) (N × N) :=
  ProbabilityTheory.Kernel.const (A × A) (MeasureTheory.Measure.map (fun n => (n, n)) ν)
```

### `Telescopic.couples_common`
<!-- Telescopic.couples_common | 8655303702741582235 | 15581880992074295593 -->

Common random numbers couple the random numbers of the two chains, and keep them equal.

```lean
Telescopic.couples_common.{u_1, u_4} {A : Type u_1} {N : Type u_4} [MeasurableSpace A] [MeasurableSpace N]
  (ν : MeasureTheory.Measure N) : Telescopic.Couples (ProbabilityTheory.Kernel.const A ν) (Telescopic.common A ν)
```

Rests on: `Telescopic.Couples`, `Telescopic.common`

## Telescopic.Kernels.Overlap

### `Telescopic.overlap`
<!-- Telescopic.overlap | 9786503103487556780 | 6368454419442041993 -->

The common mass of `P` and `Q`: the infimum of `P t + Q tᶜ` over the measurable sets `t`.

```lean
Telescopic.overlap.{u_1} {B : Type u_1} [MeasurableSpace B] (P Q : MeasureTheory.Measure B) : ENNReal :=
  ⨅ t, ⨅ (_ : MeasurableSet t), P t + Q tᶜ
```

### `Telescopic.measure_eq_le_overlap`
<!-- Telescopic.measure_eq_le_overlap | 7962370557404059406 | 12305233191905818697 -->

The coupling inequality: under any joint law `γ` of two draws, the probability that they are
equal is at most the overlap of the laws of the first and of the second draw.

```lean
Telescopic.measure_eq_le_overlap.{u_1} {B : Type u_1} [MeasurableSpace B] (γ : MeasureTheory.Measure (B × B)) :
  γ {p | p.1 = p.2} ≤ Telescopic.overlap (MeasureTheory.Measure.map Prod.fst γ) (MeasureTheory.Measure.map Prod.snd γ)
```

Rests on: `Telescopic.overlap`

### `Telescopic.IsMaximal`
<!-- Telescopic.IsMaximal | 11322877764463332551 | 399669022094557896 -->

The joint law `γ` of two draws is a maximal coupling: the draws are equal with a probability
that is the overlap of the laws that `γ` gives to the first and to the second draw.

```lean
Telescopic.IsMaximal.{u_1} {B : Type u_1} [MeasurableSpace B] (γ : MeasureTheory.Measure (B × B)) : Prop :=
  γ {p | p.1 = p.2} = Telescopic.overlap (MeasureTheory.Measure.map Prod.fst γ) (MeasureTheory.Measure.map Prod.snd γ)
```

Rests on: `Telescopic.overlap`

### `Telescopic.IsMaximal.measure_eq_le`
<!-- Telescopic.IsMaximal.measure_eq_le | 17103358139304444586 | 359538692015727179 -->

Under a maximal coupling `γ` the two draws are equal at least as often as under any other joint
law `γ'` with the same two laws of the draws.

```lean
Telescopic.IsMaximal.measure_eq_le.{u_1} {B : Type u_1} [MeasurableSpace B] {γ γ' : MeasureTheory.Measure (B × B)}
  (h : Telescopic.IsMaximal γ) (h₁ : MeasureTheory.Measure.map Prod.fst γ' = MeasureTheory.Measure.map Prod.fst γ)
  (h₂ : MeasureTheory.Measure.map Prod.snd γ' = MeasureTheory.Measure.map Prod.snd γ) :
  γ' {p | p.1 = p.2} ≤ γ {p | p.1 = p.2}
```

Rests on: `Telescopic.IsMaximal`, `Telescopic.overlap`

### `Telescopic.overlap_map`
<!-- Telescopic.overlap_map | 6311140909216900725 | 6819121430877831465 -->

The same change of coordinates in both laws keeps their overlap.

```lean
Telescopic.overlap_map.{u_1, u_2} {B : Type u_1} {C : Type u_2} [MeasurableSpace B] [MeasurableSpace C] (e : B ≃ᵐ C)
  (P Q : MeasureTheory.Measure B) :
  Telescopic.overlap (MeasureTheory.Measure.map (⇑e) P) (MeasureTheory.Measure.map (⇑e) Q) = Telescopic.overlap P Q
```

Rests on: `Telescopic.overlap`

### `Telescopic.overlap_withDensity`
<!-- Telescopic.overlap_withDensity | 5568863469485996079 | 11175970829227812440 -->

The overlap of two laws with densities `p` and `q` is the integral of the smaller of the two
densities.

```lean
Telescopic.overlap_withDensity.{u_1} {B : Type u_1} [MeasurableSpace B] (μ : MeasureTheory.Measure B)
  {p q : B → ENNReal} (hp : Measurable p) (hq : Measurable q) :
  Telescopic.overlap (μ.withDensity p) (μ.withDensity q) = ∫⁻ (x : B), min (p x) (q x) ∂μ
```

Rests on: `Telescopic.overlap`

### `Telescopic.variation`
<!-- Telescopic.variation | 18418743203666654650 | 12427413390960853199 -->

The total variation distance between two probability measures, in `[0, 1]`: the largest amount
by which the probability of a set under `P` exceeds that under `Q`.

```lean
Telescopic.variation.{u_1} {B : Type u_1} [MeasurableSpace B] (P Q : MeasureTheory.Measure B) : ENNReal :=
  ⨆ t, ⨆ (_ : MeasurableSet t), P t - Q t
```

### `Telescopic.one_sub_overlap`
<!-- Telescopic.one_sub_overlap | 8596542429242693077 | 10941322269109230006 -->

One minus the overlap of two laws is their total variation distance.

```lean
Telescopic.one_sub_overlap.{u_1} {B : Type u_1} [MeasurableSpace B] (P Q : MeasureTheory.Measure B)
  [MeasureTheory.IsProbabilityMeasure P] : (1 : ENNReal) - Telescopic.overlap P Q = Telescopic.variation P Q
```

Rests on: `Telescopic.overlap`, `Telescopic.variation`

## Telescopic.Kernels.Gaussian

### `Telescopic.gaussianWeight`
<!-- Telescopic.gaussianWeight | 126524993733828918 | 14264432689377173933 -->

The density of the standard Gaussian on `E` at `x`, `(2π)^(-d/2) exp(-‖x‖²/2)` with `d` the
dimension of `E`.

```lean
Telescopic.gaussianWeight.{u_1} {E : Type u_1} [NormedAddCommGroup E] [InnerProductSpace ℝ E] (x : E) : NNReal :=
  (((2 : ℝ) * Real.pi) ^ (-↑(Module.finrank ℝ E) / (2 : ℝ)) * Real.exp (-‖x‖ ^ (2 : ℕ) / (2 : ℝ))).toNNReal
```

### `Telescopic.gaussianWeight_div`
<!-- Telescopic.gaussianWeight_div | 8487559352336401148 | 890399963319150125 -->

The ratio of the standard Gaussian density at `y` to the one at `x` is
`exp((‖x‖² - ‖y‖²)/2)`.

```lean
Telescopic.gaussianWeight_div.{u_1} {E : Type u_1} [NormedAddCommGroup E] [InnerProductSpace ℝ E] (x y : E) :
  ↑(Telescopic.gaussianWeight y) / ↑(Telescopic.gaussianWeight x) =
    ENNReal.ofReal (Real.exp ((‖x‖ ^ (2 : ℕ) - ‖y‖ ^ (2 : ℕ)) / (2 : ℝ)))
```

Rests on: `Telescopic.gaussianWeight`

### `Telescopic.stdGaussian_eq_withDensity`
<!-- Telescopic.stdGaussian_eq_withDensity | 2995936039642266531 | 16967219782986390106 -->

The standard Gaussian law on `E` has the density `gaussianWeight` with respect to Lebesgue
measure.

```lean
Telescopic.stdGaussian_eq_withDensity.{u_1} {E : Type u_1} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
  [MeasurableSpace E] [BorelSpace E] [FiniteDimensional ℝ E] :
  ProbabilityTheory.stdGaussian E = MeasureTheory.volume.withDensity fun x => ↑(Telescopic.gaussianWeight x)
```

Rests on: `Telescopic.gaussianWeight`

## Telescopic.Kernels.Uniform

### `Telescopic.volume_lt`
<!-- Telescopic.volume_lt | 3180478153 | 16195560155637580382 -->

A uniform number is below `a` with probability `min(1, a)`.

```lean
Telescopic.volume_lt (a : ENNReal) : MeasureTheory.volume {u | ENNReal.ofReal ↑u < a} = min (1 : ENNReal) a
```

## Telescopic.Kernels.Reflection

### `Telescopic.reflect`
<!-- Telescopic.reflect | 2131202137055123197 | 15397751021143902801 -->

The reflection of `z` through the hyperplane orthogonal to `δ`. It is `z` when `δ = 0`.

```lean
Telescopic.reflect.{u_2} {E : Type u_2} [NormedAddCommGroup E] [InnerProductSpace ℝ E] (δ z : E) : E :=
  z - ((2 : ℝ) * inner ℝ z δ / ‖δ‖ ^ (2 : ℕ)) • δ
```

### `Telescopic.meets`
<!-- Telescopic.meets | 9074695917152473022 | 1815107513347943196 -->

The test of the code, `log u < -⟪z, δ⟫ - ‖δ‖² / 2`, written without the logarithm.

```lean
Telescopic.meets.{u_2} {E : Type u_2} [NormedAddCommGroup E] [InnerProductSpace ℝ E] (δ z : E) (u : ↑unitInterval) :
  Prop :=
  ↑u < Real.exp (-inner ℝ z δ - ‖δ‖ ^ (2 : ℕ) / (2 : ℝ))
```

### `Telescopic.residual`
<!-- Telescopic.residual | 3449841996352399847 | 13586271169242017958 -->

The residual of the second chain, from the residual `z` of the first and the uniform draw `u`
in the pair `n = (z, u)`: `z + δ` when the test passes and the reflection of `z` otherwise.

```lean
Telescopic.residual.{u_2} {E : Type u_2} [NormedAddCommGroup E] [InnerProductSpace ℝ E] (δ : E)
  (n : E × ↑unitInterval) : E :=
  if Telescopic.meets δ n.1 n.2 then n.1 + δ else Telescopic.reflect δ n.1
```

Rests on: `Telescopic.meets`, `Telescopic.reflect`

### `Telescopic.map_residual`
<!-- Telescopic.map_residual | 2200827652068398381 | 6055931558269066071 -->

For every `δ`, the residual of the second chain is standard Gaussian, when `z` is standard
Gaussian and `u` is uniform and independent of `z`.

```lean
Telescopic.map_residual.{u_2} {E : Type u_2} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [MeasurableSpace E]
  [BorelSpace E] [FiniteDimensional ℝ E] (δ : E) :
  MeasureTheory.Measure.map (Telescopic.residual δ) ((ProbabilityTheory.stdGaussian E).prod MeasureTheory.volume) =
    ProbabilityTheory.stdGaussian E
```

Rests on: `Telescopic.residual`, `Telescopic.meets`, `Telescopic.reflect`

### `Telescopic.reflectionNoise`
<!-- Telescopic.reflectionNoise | 62640235461099514 | 11274171028603662929 -->

The coupled residuals of a pair of states `p`, whose whitened difference of means is `δ p`: a
standard Gaussian `z` for the first chain and `residual (δ p) (z, u)` for the second, with `u`
uniform on `[0, 1]` and independent of `z`.

```lean
Telescopic.reflectionNoise.{u_1, u_2} {A : Type u_1} {E : Type u_2} [MeasurableSpace A] [NormedAddCommGroup E]
  [InnerProductSpace ℝ E] [MeasurableSpace E] [FiniteDimensional ℝ E] (δ : A × A → E) :
  ProbabilityTheory.Kernel (A × A) (E × E) :=
  Telescopic.moved (ProbabilityTheory.Kernel.const (A × A) ((ProbabilityTheory.stdGaussian E).prod MeasureTheory.volume))
  fun q => (q.2.1, Telescopic.residual (δ q.1) q.2)
```

Rests on: `Telescopic.moved`, `Telescopic.residual`, `Telescopic.meets`, `Telescopic.reflect`

### `Telescopic.couples_reflectionNoise`
<!-- Telescopic.couples_reflectionNoise | 6313637591327713710 | 1063348068846414209 -->

The reflection coupling couples the standard Gaussian residuals of the two chains, for every
measurable whitened difference of means.

```lean
Telescopic.couples_reflectionNoise.{u_1, u_2} {A : Type u_1} {E : Type u_2} [MeasurableSpace A] [NormedAddCommGroup E]
  [InnerProductSpace ℝ E] [MeasurableSpace E] [BorelSpace E] [FiniteDimensional ℝ E] {δ : A × A → E}
  (hδ : Measurable δ) :
  Telescopic.Couples (ProbabilityTheory.Kernel.const A (ProbabilityTheory.stdGaussian E)) (Telescopic.reflectionNoise δ)
```

Rests on: `Telescopic.Couples`, `Telescopic.reflectionNoise`, `Telescopic.moved`, `Telescopic.residual`, `Telescopic.meets`, `Telescopic.reflect`

### `Telescopic.faithful_reflectionNoise`
<!-- Telescopic.faithful_reflectionNoise | 14503852621535885489 | 8389051675581977413 -->

When the whitened difference of means is zero at equal states, the reflection coupling gives
two chains in equal states the same residual.

```lean
Telescopic.faithful_reflectionNoise.{u_1, u_2} {A : Type u_1} {E : Type u_2} [MeasurableSpace A] [NormedAddCommGroup E]
  [InnerProductSpace ℝ E] [MeasurableSpace E] [BorelSpace E] [FiniteDimensional ℝ E] {δ : A × A → E} (hδ : Measurable δ)
  (h0 : ∀ (x : A), δ (x, x) = (0 : E)) : Telescopic.Faithful (Telescopic.reflectionNoise δ)
```

Rests on: `Telescopic.Faithful`, `Telescopic.reflectionNoise`, `Telescopic.moved`, `Telescopic.residual`, `Telescopic.meets`, `Telescopic.reflect`

### `Telescopic.prob_meets_eq_overlap`
<!-- Telescopic.prob_meets_eq_overlap | 12377911661852000949 | 816772935438628563 -->

The test passes with a probability that is the overlap of the laws of `z + δ` and of `z`, for
`z` standard Gaussian.

```lean
Telescopic.prob_meets_eq_overlap.{u_2} {E : Type u_2} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [MeasurableSpace E]
  [BorelSpace E] [FiniteDimensional ℝ E] (δ : E) :
  ((ProbabilityTheory.stdGaussian E).prod MeasureTheory.volume) {n | Telescopic.meets δ n.1 n.2} =
    Telescopic.overlap (MeasureTheory.Measure.map (fun z => z + δ) (ProbabilityTheory.stdGaussian E))
      (ProbabilityTheory.stdGaussian E)
```

Rests on: `Telescopic.meets`, `Telescopic.overlap`

### `Telescopic.prob_meets`
<!-- Telescopic.prob_meets | 8988868934535601076 | 10763580452058010453 -->

The test passes with probability `2 Φ(-‖δ‖ / 2)`, where `Φ` is the distribution function of the
standard Gaussian on the line. This includes `δ = 0`, where the probability is 1.

```lean
Telescopic.prob_meets.{u_2} {E : Type u_2} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [MeasurableSpace E]
  [BorelSpace E] [FiniteDimensional ℝ E] (δ : E) :
  ((ProbabilityTheory.stdGaussian E).prod MeasureTheory.volume) {n | Telescopic.meets δ n.1 n.2} =
    (2 : ENNReal) * (ProbabilityTheory.gaussianReal (0 : ℝ) (1 : NNReal)) (Set.Iic (-‖δ‖ / (2 : ℝ)))
```

Rests on: `Telescopic.meets`

### `Telescopic.proposals`
<!-- Telescopic.proposals | 3281847042790217299 | 8497113363897250513 -->

The two proposals, with means `m₁` and `m₂` and factor `B`, from the pair `n = (z, u)`:
`m₁ + B z` and `m₂ + B r`, where `r` is the residual of the second chain for the whitened difference
of means `B⁻¹ (m₁ - m₂)`.

```lean
Telescopic.proposals.{u_2} {E : Type u_2} [NormedAddCommGroup E] [InnerProductSpace ℝ E] (m₁ m₂ : E) (B : E ≃L[ℝ] E)
  (n : E × ↑unitInterval) : E × E :=
  (m₁ + B n.1, m₂ + B (Telescopic.residual (B.symm (m₁ - m₂)) n))
```

Rests on: `Telescopic.residual`, `Telescopic.meets`, `Telescopic.reflect`

### `Telescopic.map_fst_proposals`
<!-- Telescopic.map_fst_proposals | 11435935506063288838 | 11036082311532280181 -->

The first proposal has the law of `m₁ + B z` for `z` standard Gaussian.

```lean
Telescopic.map_fst_proposals.{u_2} {E : Type u_2} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [MeasurableSpace E]
  [BorelSpace E] [FiniteDimensional ℝ E] (m₁ m₂ : E) (B : E ≃L[ℝ] E) :
  MeasureTheory.Measure.map Prod.fst
      (MeasureTheory.Measure.map (Telescopic.proposals m₁ m₂ B)
        ((ProbabilityTheory.stdGaussian E).prod MeasureTheory.volume)) =
    MeasureTheory.Measure.map (fun z => m₁ + B z) (ProbabilityTheory.stdGaussian E)
```

Rests on: `Telescopic.proposals`, `Telescopic.residual`, `Telescopic.meets`, `Telescopic.reflect`

### `Telescopic.map_snd_proposals`
<!-- Telescopic.map_snd_proposals | 12762237822803106571 | 15480878879114004323 -->

The second proposal has the law of `m₂ + B z` for `z` standard Gaussian.

```lean
Telescopic.map_snd_proposals.{u_2} {E : Type u_2} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [MeasurableSpace E]
  [BorelSpace E] [FiniteDimensional ℝ E] (m₁ m₂ : E) (B : E ≃L[ℝ] E) :
  MeasureTheory.Measure.map Prod.snd
      (MeasureTheory.Measure.map (Telescopic.proposals m₁ m₂ B)
        ((ProbabilityTheory.stdGaussian E).prod MeasureTheory.volume)) =
    MeasureTheory.Measure.map (fun z => m₂ + B z) (ProbabilityTheory.stdGaussian E)
```

Rests on: `Telescopic.proposals`, `Telescopic.residual`, `Telescopic.meets`, `Telescopic.reflect`

### `Telescopic.proposals_eq_of_meets`
<!-- Telescopic.proposals_eq_of_meets | 15087613658138052477 | 5042251544436048914 -->

When the test passes, the two proposals are equal.

```lean
Telescopic.proposals_eq_of_meets.{u_2} {E : Type u_2} [NormedAddCommGroup E] [InnerProductSpace ℝ E] {m₁ m₂ : E}
  {B : E ≃L[ℝ] E} {n : E × ↑unitInterval} (h : Telescopic.meets (B.symm (m₁ - m₂)) n.1 n.2) :
  (Telescopic.proposals m₁ m₂ B n).1 = (Telescopic.proposals m₁ m₂ B n).2
```

Rests on: `Telescopic.meets`, `Telescopic.proposals`, `Telescopic.residual`, `Telescopic.reflect`

### `Telescopic.ae_proposals_eq_iff`
<!-- Telescopic.ae_proposals_eq_iff | 6969562794158443336 | 5325975345426320462 -->

With probability one, the two proposals are equal exactly when the test passes. This includes
equal means, where the test passes with probability one.

```lean
Telescopic.ae_proposals_eq_iff.{u_2} {E : Type u_2} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [MeasurableSpace E]
  [FiniteDimensional ℝ E] (m₁ m₂ : E) (B : E ≃L[ℝ] E) :
  ∀ᵐ (n : E × ↑unitInterval) ∂(ProbabilityTheory.stdGaussian E).prod MeasureTheory.volume,
    (Telescopic.proposals m₁ m₂ B n).1 = (Telescopic.proposals m₁ m₂ B n).2 ↔
      Telescopic.meets (B.symm (m₁ - m₂)) n.1 n.2
```

Rests on: `Telescopic.proposals`, `Telescopic.residual`, `Telescopic.meets`, `Telescopic.reflect`

### `Telescopic.prob_proposals`
<!-- Telescopic.prob_proposals | 7718903870770221406 | 9298124593501535376 -->

The two proposals are equal with probability `2 Φ(-‖B⁻¹ (m₁ - m₂)‖ / 2)`.

```lean
Telescopic.prob_proposals.{u_2} {E : Type u_2} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [MeasurableSpace E]
  [BorelSpace E] [FiniteDimensional ℝ E] (m₁ m₂ : E) (B : E ≃L[ℝ] E) :
  (MeasureTheory.Measure.map (Telescopic.proposals m₁ m₂ B)
        ((ProbabilityTheory.stdGaussian E).prod MeasureTheory.volume))
      {p | p.1 = p.2} =
    (2 : ENNReal) * (ProbabilityTheory.gaussianReal (0 : ℝ) (1 : NNReal)) (Set.Iic (-‖B.symm (m₁ - m₂)‖ / (2 : ℝ)))
```

Rests on: `Telescopic.proposals`, `Telescopic.residual`, `Telescopic.meets`, `Telescopic.reflect`

### `Telescopic.isMaximal_proposals`
<!-- Telescopic.isMaximal_proposals | 7692007400087048872 | 803825441010822981 -->

The coupling of the two proposals is maximal: they are equal with a probability that is the
overlap of their laws, the largest that a coupling of the two laws allows.

```lean
Telescopic.isMaximal_proposals.{u_2} {E : Type u_2} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [MeasurableSpace E]
  [BorelSpace E] [FiniteDimensional ℝ E] (m₁ m₂ : E) (B : E ≃L[ℝ] E) :
  Telescopic.IsMaximal
    (MeasureTheory.Measure.map (Telescopic.proposals m₁ m₂ B)
      ((ProbabilityTheory.stdGaussian E).prod MeasureTheory.volume))
```

Rests on: `Telescopic.IsMaximal`, `Telescopic.overlap`, `Telescopic.proposals`, `Telescopic.residual`, `Telescopic.meets`, `Telescopic.reflect`

### `Telescopic.measure_eq_le_of_gaussian`
<!-- Telescopic.measure_eq_le_of_gaussian | 2801420816 | 11524980367816182927 -->

Any joint law `γ` of two draws with the laws of `m₁ + B z` and `m₂ + B z` makes them equal with
probability at most `2 Φ(-‖B⁻¹ (m₁ - m₂)‖ / 2)`.

```lean
Telescopic.measure_eq_le_of_gaussian.{u_2} {E : Type u_2} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
  [MeasurableSpace E] [BorelSpace E] [FiniteDimensional ℝ E] (m₁ m₂ : E) (B : E ≃L[ℝ] E)
  {γ : MeasureTheory.Measure (E × E)}
  (h₁ :
    MeasureTheory.Measure.map Prod.fst γ =
      MeasureTheory.Measure.map (fun z => m₁ + B z) (ProbabilityTheory.stdGaussian E))
  (h₂ :
    MeasureTheory.Measure.map Prod.snd γ =
      MeasureTheory.Measure.map (fun z => m₂ + B z) (ProbabilityTheory.stdGaussian E)) :
  γ {p | p.1 = p.2} ≤
    (2 : ENNReal) * (ProbabilityTheory.gaussianReal (0 : ℝ) (1 : NNReal)) (Set.Iic (-‖B.symm (m₁ - m₂)‖ / (2 : ℝ)))
```

### `Telescopic.gaussianProposal`
<!-- Telescopic.gaussianProposal | 7101774995438104797 | 9851035466277466202 -->

Propose `m x + B z` from the state `x`, with `z` standard Gaussian. The random walk has
`m x = x`, and the Langevin proposal has `m x = x + B Bᵀ ∇ log π(x) / 2`.

```lean
Telescopic.gaussianProposal.{u_1, u_2} {A : Type u_1} {E : Type u_2} [MeasurableSpace A] [NormedAddCommGroup E]
  [InnerProductSpace ℝ E] [MeasurableSpace E] [FiniteDimensional ℝ E] (m : A → E) (B : E ≃L[ℝ] E) :
  ProbabilityTheory.Kernel A E :=
  Telescopic.moved (ProbabilityTheory.Kernel.const A (ProbabilityTheory.stdGaussian E)) fun q => m q.1 + B q.2
```

Rests on: `Telescopic.moved`

### `Telescopic.reflectionProposal`
<!-- Telescopic.reflectionProposal | 11407092109966937054 | 2265269246504173743 -->

The two chains propose by `gaussianProposal m B`, on residuals from the reflection coupling.

```lean
Telescopic.reflectionProposal.{u_1, u_2} {A : Type u_1} {E : Type u_2} [MeasurableSpace A] [NormedAddCommGroup E]
  [InnerProductSpace ℝ E] [MeasurableSpace E] [FiniteDimensional ℝ E] (m : A → E) (B : E ≃L[ℝ] E) :
  ProbabilityTheory.Kernel (A × A) (E × E) :=
  Telescopic.moved (Telescopic.reflectionNoise fun p => B.symm (m p.1 - m p.2)) (Telescopic.both fun q => m q.1 + B q.2)
```

Rests on: `Telescopic.moved`, `Telescopic.reflectionNoise`, `Telescopic.residual`, `Telescopic.meets`, `Telescopic.reflect`, `Telescopic.both`

### `Telescopic.couples_reflectionProposal`
<!-- Telescopic.couples_reflectionProposal | 15173518123236644597 | 1526990885568593553 -->

The coupled proposals follow the proposal kernel in each chain, from every pair of states.

```lean
Telescopic.couples_reflectionProposal.{u_1, u_2} {A : Type u_1} {E : Type u_2} [MeasurableSpace A]
  [NormedAddCommGroup E] [InnerProductSpace ℝ E] [MeasurableSpace E] [BorelSpace E] [FiniteDimensional ℝ E] {m : A → E}
  (hm : Measurable m) (B : E ≃L[ℝ] E) :
  Telescopic.Couples (Telescopic.gaussianProposal m B) (Telescopic.reflectionProposal m B)
```

Rests on: `Telescopic.Couples`, `Telescopic.gaussianProposal`, `Telescopic.moved`, `Telescopic.reflectionProposal`, `Telescopic.reflectionNoise`, `Telescopic.residual`, `Telescopic.meets`, `Telescopic.reflect`, `Telescopic.both`

### `Telescopic.faithful_reflectionProposal`
<!-- Telescopic.faithful_reflectionProposal | 17965697735612392849 | 16099061552141143192 -->

Two chains in equal states receive equal proposals.

```lean
Telescopic.faithful_reflectionProposal.{u_1, u_2} {A : Type u_1} {E : Type u_2} [MeasurableSpace A]
  [NormedAddCommGroup E] [InnerProductSpace ℝ E] [MeasurableSpace E] [BorelSpace E] [FiniteDimensional ℝ E] {m : A → E}
  (hm : Measurable m) (B : E ≃L[ℝ] E) : Telescopic.Faithful (Telescopic.reflectionProposal m B)
```

Rests on: `Telescopic.Faithful`, `Telescopic.reflectionProposal`, `Telescopic.moved`, `Telescopic.reflectionNoise`, `Telescopic.residual`, `Telescopic.meets`, `Telescopic.reflect`, `Telescopic.both`

### `Telescopic.isMaximal_reflectionProposal`
<!-- Telescopic.isMaximal_reflectionProposal | 6627847384076107569 | 10906273033318085129 -->

From every pair of states, the coupling of the two proposals is maximal.

```lean
Telescopic.isMaximal_reflectionProposal.{u_1, u_2} {A : Type u_1} {E : Type u_2} [MeasurableSpace A]
  [NormedAddCommGroup E] [InnerProductSpace ℝ E] [MeasurableSpace E] [BorelSpace E] [FiniteDimensional ℝ E] {m : A → E}
  (hm : Measurable m) (B : E ≃L[ℝ] E) (p : A × A) : Telescopic.IsMaximal ((Telescopic.reflectionProposal m B) p)
```

Rests on: `Telescopic.IsMaximal`, `Telescopic.overlap`, `Telescopic.reflectionProposal`, `Telescopic.moved`, `Telescopic.reflectionNoise`, `Telescopic.residual`, `Telescopic.meets`, `Telescopic.reflect`, `Telescopic.both`

## Telescopic.Kernels.FirstHit

### `Telescopic.firstHit`
<!-- Telescopic.firstHit | 2722879643385236245 | 14274621197042863638 -->

The index of the first draw that lies in `G`. It is 0 when no draw does.

```lean
Telescopic.firstHit.{u_1} {M : Type u_1} (G : Set M) (ω : ℕ → M) : ℕ :=
  sInf {n | ω n ∈ G}
```

### `Telescopic.iid`
<!-- Telescopic.iid | 7974675081893633598 | 2412482167194660657 -->

The law of a sequence of independent draws from `ν`.

```lean
Telescopic.iid.{u_1} {M : Type u_1} [MeasurableSpace M] (ν : MeasureTheory.Measure M) : MeasureTheory.Measure (ℕ → M) :=
  MeasureTheory.Measure.infinitePi fun x => ν
```

### `Telescopic.ae_exists_mem`
<!-- Telescopic.ae_exists_mem | 18310080539740836949 | 5052388834493887673 -->

When `ν` gives `G` positive probability, almost surely some draw lies in `G`.

```lean
Telescopic.ae_exists_mem.{u_1} {M : Type u_1} [MeasurableSpace M] {ν : MeasureTheory.Measure M}
  [MeasureTheory.IsProbabilityMeasure ν] {G : Set M} (hG : MeasurableSet G) (h : ν G ≠ (0 : ENNReal)) :
  ∀ᵐ (ω : ℕ → M) ∂Telescopic.iid ν, ∃ n, ω n ∈ G
```

Rests on: `Telescopic.iid`

### `Telescopic.iid_le_firstHit`
<!-- Telescopic.iid_le_firstHit | 11535975999447085373 | 14962563930142983519 -->

When `ν` gives `G` positive probability, at least `n` draws miss `G` before the first hit with
probability `(1 - ν G) ^ n`.

```lean
Telescopic.iid_le_firstHit.{u_1} {M : Type u_1} [MeasurableSpace M] {ν : MeasureTheory.Measure M}
  [MeasureTheory.IsProbabilityMeasure ν] {G : Set M} (hG : MeasurableSet G) (h : ν G ≠ (0 : ENNReal)) (n : ℕ) :
  (Telescopic.iid ν) {ω | n ≤ Telescopic.firstHit G ω} = ((1 : ENNReal) - ν G) ^ n
```

Rests on: `Telescopic.iid`, `Telescopic.firstHit`

### `Telescopic.map_hit`
<!-- Telescopic.map_hit | 10705055284382798763 | 3664432516491094983 -->

**Rejection sampling:** when `ν` gives `G` positive probability, the first draw in `G` has the
law of `ν` conditioned on `G`.

```lean
Telescopic.map_hit.{u_1} {M : Type u_1} [MeasurableSpace M] {ν : MeasureTheory.Measure M}
  [MeasureTheory.IsProbabilityMeasure ν] {G : Set M} (hG : MeasurableSet G) (h : ν G ≠ (0 : ENNReal)) :
  MeasureTheory.Measure.map (fun ω => ω (Telescopic.firstHit G ω)) (Telescopic.iid ν) = (ν G)⁻¹ • ν.restrict G
```

Rests on: `Telescopic.firstHit`, `Telescopic.iid`

### `Telescopic.lintegral_firstHit_add_one`
<!-- Telescopic.lintegral_firstHit_add_one | 5369792236497314387 | 11678211712764889094 -->

When `ν` gives `G` positive probability, the number of draws up to and including the first hit
has mean `1 / ν G`.

```lean
Telescopic.lintegral_firstHit_add_one.{u_1} {M : Type u_1} [MeasurableSpace M] {ν : MeasureTheory.Measure M}
  [MeasureTheory.IsProbabilityMeasure ν] {G : Set M} (hG : MeasurableSet G) (h : ν G ≠ (0 : ENNReal)) :
  ∫⁻ (ω : ℕ → M), ↑(Telescopic.firstHit G ω + (1 : ℕ)) ∂Telescopic.iid ν = (ν G)⁻¹
```

Rests on: `Telescopic.iid`, `Telescopic.firstHit`

## Telescopic.Kernels.Rejection

### `Telescopic.meetSet`
<!-- Telescopic.meetSet | 2487038894208005923 | 10242882366925416783 -->

The first test of the coupling, on a draw `x` and a uniform `u`. Where `p x` is positive it
says `u < min(η, q x / p x)`. It fails where `p x` or `q x` is 0, as in the code, whose
log-ratio is infinite there.

```lean
Telescopic.meetSet.{u_1} {B : Type u_1} (η : NNReal) (p q : B → NNReal) : Set (B × ↑unitInterval) :=
  {z | unitInterval.toNNReal z.2 * p z.1 < min (η * p z.1) (q z.1)}
```

### `Telescopic.acceptSet`
<!-- Telescopic.acceptSet | 11266135360999771453 | 10463903068608312235 -->

The test that ends the loop, on a draw `y` and a uniform `u`. Where `p y` and `q y` are
positive it says `u > η * p y / q y`. It passes where one of them is 0, as in the code, whose
log-ratio is infinite there.

```lean
Telescopic.acceptSet.{u_1} {B : Type u_1} (η : NNReal) (p q : B → NNReal) : Set (B × ↑unitInterval) :=
  {z | p z.1 = (0 : NNReal) ∨ q z.1 = (0 : NNReal) ∨ η * p z.1 < unitInterval.toNNReal z.2 * q z.1}
```

### `Telescopic.rowLaw`
<!-- Telescopic.rowLaw | 6389071039095466306 | 4176600680125783791 -->

The random numbers of one row, for the laws `P` and `Q` with densities `p` and `q` with respect
to `m`: a draw from `P` with a uniform on `[0, 1]`, and an independent sequence of independent
draws from `Q`, each with its own uniform. The sequence is infinite, and the code draws the part of
it that it reads.

```lean
Telescopic.rowLaw.{u_1} {B : Type u_1} [MeasurableSpace B] (m : MeasureTheory.Measure B) (p q : B → NNReal) :
  MeasureTheory.Measure ((B × ↑unitInterval) × (ℕ → B × ↑unitInterval)) :=
  ((m.withDensity fun x => ↑(p x)).prod MeasureTheory.volume).prod
  (Telescopic.iid ((m.withDensity fun x => ↑(q x)).prod MeasureTheory.volume))
```

Rests on: `Telescopic.iid`

### `Telescopic.rowPair`
<!-- Telescopic.rowPair | 1544377829965005520 | 7073215067272061182 -->

The pair of one row: `(x, x)` when the first test passes, and otherwise `x` with the first draw
of the loop that is accepted.

```lean
Telescopic.rowPair.{u_1} {B : Type u_1} (η : NNReal) (p q : B → NNReal)
  (z : (B × ↑unitInterval) × (ℕ → B × ↑unitInterval)) : B × B :=
  (z.1.1,
  if z.1 ∈ Telescopic.meetSet η p q then z.1.1 else (z.2 (Telescopic.firstHit (Telescopic.acceptSet η p q) z.2)).1)
```

Rests on: `Telescopic.meetSet`, `Telescopic.firstHit`, `Telescopic.acceptSet`

### `Telescopic.rowDraws`
<!-- Telescopic.rowDraws | 7783309869066764471 | 15637112518435141316 -->

The number of draws from `P` and `Q` that one row uses: 1 when the first test passes, and
otherwise 1 more than the number of draws in the loop.

```lean
Telescopic.rowDraws.{u_1} {B : Type u_1} (η : NNReal) (p q : B → NNReal)
  (z : (B × ↑unitInterval) × (ℕ → B × ↑unitInterval)) : ℕ :=
  if z.1 ∈ Telescopic.meetSet η p q then (1 : ℕ)
else (1 : ℕ) + (Telescopic.firstHit (Telescopic.acceptSet η p q) z.2 + (1 : ℕ))
```

Rests on: `Telescopic.meetSet`, `Telescopic.firstHit`, `Telescopic.acceptSet`

### `Telescopic.rejectionCoupling`
<!-- Telescopic.rejectionCoupling | 4757837185369932077 | 12645493909433611030 -->

The law of the pair that the rejection coupling returns, for the laws with densities `p` and
`q` with respect to `m`, and the cap `η`.

```lean
Telescopic.rejectionCoupling.{u_1} {B : Type u_1} [MeasurableSpace B] (m : MeasureTheory.Measure B) (η : NNReal)
  (p q : B → NNReal) : MeasureTheory.Measure (B × B) :=
  MeasureTheory.Measure.map (Telescopic.rowPair η p q) (Telescopic.rowLaw m p q)
```

Rests on: `Telescopic.rowPair`, `Telescopic.meetSet`, `Telescopic.firstHit`, `Telescopic.acceptSet`, `Telescopic.rowLaw`, `Telescopic.iid`

### `Telescopic.cappedOverlap`
<!-- Telescopic.cappedOverlap | 16179528297903221834 | 12381462632911173897 -->

The integral of `min (η p, q)` with respect to `m`. At `η = 1` it is the common mass of the two
laws.

```lean
Telescopic.cappedOverlap.{u_1} {B : Type u_1} [MeasurableSpace B] (m : MeasureTheory.Measure B) (η : NNReal)
  (p q : B → NNReal) : ENNReal :=
  ∫⁻ (x : B), ↑(min (η * p x) (q x)) ∂m
```

### `Telescopic.rowLaw_rowDraws_eq_one`
<!-- Telescopic.rowLaw_rowDraws_eq_one | 10103655695426632306 | 14071829170292776013 -->

**The probability of the identical pair:** the code reports a pair as identical when it used
one draw. This has probability `∫ min (η p, q)`.

```lean
Telescopic.rowLaw_rowDraws_eq_one.{u_1} {B : Type u_1} [MeasurableSpace B] {m : MeasureTheory.Measure B}
  {p q : B → NNReal} {η : NNReal} [hP : MeasureTheory.IsProbabilityMeasure (m.withDensity fun x => ↑(p x))]
  [hQ : MeasureTheory.IsProbabilityMeasure (m.withDensity fun x => ↑(q x))] (hp : Measurable p) (hq : Measurable q)
  (hη : η ≤ (1 : NNReal)) :
  (Telescopic.rowLaw m p q) {z | Telescopic.rowDraws η p q z = (1 : ℕ)} = Telescopic.cappedOverlap m η p q
```

Rests on: `Telescopic.rowLaw`, `Telescopic.iid`, `Telescopic.rowDraws`, `Telescopic.meetSet`, `Telescopic.firstHit`, `Telescopic.acceptSet`, `Telescopic.cappedOverlap`

### `Telescopic.rejectionCoupling_map_fst`
<!-- Telescopic.rejectionCoupling_map_fst | 10840484529555696267 | 4624295128680821176 -->

The first draw has the law with density `p`.

```lean
Telescopic.rejectionCoupling_map_fst.{u_1} {B : Type u_1} [MeasurableSpace B] {m : MeasureTheory.Measure B}
  {p q : B → NNReal} {η : NNReal} [hQ : MeasureTheory.IsProbabilityMeasure (m.withDensity fun x => ↑(q x))]
  (hp : Measurable p) (hq : Measurable q) :
  MeasureTheory.Measure.map Prod.fst (Telescopic.rejectionCoupling m η p q) = m.withDensity fun x => ↑(p x)
```

Rests on: `Telescopic.rejectionCoupling`, `Telescopic.rowPair`, `Telescopic.meetSet`, `Telescopic.firstHit`, `Telescopic.acceptSet`, `Telescopic.rowLaw`, `Telescopic.iid`

### `Telescopic.rejectionCoupling_map_snd`
<!-- Telescopic.rejectionCoupling_map_snd | 11704464265747583114 | 9889976471105424772 -->

The second draw has the law with density `q`.

```lean
Telescopic.rejectionCoupling_map_snd.{u_1} {B : Type u_1} [MeasurableSpace B] {m : MeasureTheory.Measure B}
  {p q : B → NNReal} {η : NNReal} [hP : MeasureTheory.IsProbabilityMeasure (m.withDensity fun x => ↑(p x))]
  [hQ : MeasureTheory.IsProbabilityMeasure (m.withDensity fun x => ↑(q x))] (hp : Measurable p) (hq : Measurable q)
  (hη : η ≤ (1 : NNReal)) :
  MeasureTheory.Measure.map Prod.snd (Telescopic.rejectionCoupling m η p q) = m.withDensity fun x => ↑(q x)
```

Rests on: `Telescopic.rejectionCoupling`, `Telescopic.rowPair`, `Telescopic.meetSet`, `Telescopic.firstHit`, `Telescopic.acceptSet`, `Telescopic.rowLaw`, `Telescopic.iid`

### `Telescopic.lintegral_rowDraws`
<!-- Telescopic.lintegral_rowDraws | 17393138280362766565 | 9999515931197814391 -->

**The mean number of draws:** when `∫ min (η p, q) < 1`, the number of draws from `P` and `Q`
that a row uses has mean 2.

```lean
Telescopic.lintegral_rowDraws.{u_1} {B : Type u_1} [MeasurableSpace B] {m : MeasureTheory.Measure B} {p q : B → NNReal}
  {η : NNReal} [hP : MeasureTheory.IsProbabilityMeasure (m.withDensity fun x => ↑(p x))]
  [hQ : MeasureTheory.IsProbabilityMeasure (m.withDensity fun x => ↑(q x))] (hp : Measurable p) (hq : Measurable q)
  (hη : η ≤ (1 : NNReal)) (h : Telescopic.cappedOverlap m η p q < (1 : ENNReal)) :
  ∫⁻ (z : (B × ↑unitInterval) × (ℕ → B × ↑unitInterval)), ↑(Telescopic.rowDraws η p q z) ∂Telescopic.rowLaw m p q =
    (2 : ENNReal)
```

Rests on: `Telescopic.cappedOverlap`, `Telescopic.rowLaw`, `Telescopic.iid`, `Telescopic.rowDraws`, `Telescopic.meetSet`, `Telescopic.firstHit`, `Telescopic.acceptSet`

### `Telescopic.ae_rowDraws_eq_one`
<!-- Telescopic.ae_rowDraws_eq_one | 8536947513273403944 | 14524236557196949941 -->

When `∫ min (η p, q) = 1`, a row almost surely uses 1 draw, so the mean is then 1.

```lean
Telescopic.ae_rowDraws_eq_one.{u_1} {B : Type u_1} [MeasurableSpace B] {m : MeasureTheory.Measure B} {p q : B → NNReal}
  {η : NNReal} [hP : MeasureTheory.IsProbabilityMeasure (m.withDensity fun x => ↑(p x))]
  [hQ : MeasureTheory.IsProbabilityMeasure (m.withDensity fun x => ↑(q x))] (hp : Measurable p) (hq : Measurable q)
  (hη : η ≤ (1 : NNReal)) (h : Telescopic.cappedOverlap m η p q = (1 : ENNReal)) :
  ∀ᵐ (z : (B × ↑unitInterval) × (ℕ → B × ↑unitInterval)) ∂Telescopic.rowLaw m p q, Telescopic.rowDraws η p q z = (1 : ℕ)
```

Rests on: `Telescopic.cappedOverlap`, `Telescopic.rowDraws`, `Telescopic.meetSet`, `Telescopic.firstHit`, `Telescopic.acceptSet`, `Telescopic.rowLaw`, `Telescopic.iid`

### `Telescopic.evariance_rowDraws`
<!-- Telescopic.evariance_rowDraws | 7578295794526758656 | 13385738171804414924 -->

**The variance of the number of draws:** with `β = ∫ min (η p, q) < 1`, it is
`2 β / (1 - β)`.

```lean
Telescopic.evariance_rowDraws.{u_1} {B : Type u_1} [MeasurableSpace B] {m : MeasureTheory.Measure B} {p q : B → NNReal}
  {η : NNReal} [hP : MeasureTheory.IsProbabilityMeasure (m.withDensity fun x => ↑(p x))]
  [hQ : MeasureTheory.IsProbabilityMeasure (m.withDensity fun x => ↑(q x))] (hp : Measurable p) (hq : Measurable q)
  (hη : η ≤ (1 : NNReal)) (h : Telescopic.cappedOverlap m η p q < (1 : ENNReal)) :
  ProbabilityTheory.evariance (fun z => ↑(Telescopic.rowDraws η p q z)) (Telescopic.rowLaw m p q) =
    (2 : ENNReal) * Telescopic.cappedOverlap m η p q / ((1 : ENNReal) - Telescopic.cappedOverlap m η p q)
```

Rests on: `Telescopic.cappedOverlap`, `Telescopic.rowDraws`, `Telescopic.meetSet`, `Telescopic.firstHit`, `Telescopic.acceptSet`, `Telescopic.rowLaw`, `Telescopic.iid`

### `Telescopic.evariance_rowDraws_le`
<!-- Telescopic.evariance_rowDraws_le | 15974690842991313515 | 7175140906717905668 -->

The variance of the number of draws is at most `2 η / (1 - η)`, which is infinite at
`η = 1`.

```lean
Telescopic.evariance_rowDraws_le.{u_1} {B : Type u_1} [MeasurableSpace B] {m : MeasureTheory.Measure B}
  {p q : B → NNReal} {η : NNReal} [hP : MeasureTheory.IsProbabilityMeasure (m.withDensity fun x => ↑(p x))]
  [hQ : MeasureTheory.IsProbabilityMeasure (m.withDensity fun x => ↑(q x))] (hp : Measurable p) (hq : Measurable q)
  (hη : η ≤ (1 : NNReal)) :
  ProbabilityTheory.evariance (fun z => ↑(Telescopic.rowDraws η p q z)) (Telescopic.rowLaw m p q) ≤
    (2 : ENNReal) * ↑η / ((1 : ENNReal) - ↑η)
```

Rests on: `Telescopic.rowDraws`, `Telescopic.meetSet`, `Telescopic.firstHit`, `Telescopic.acceptSet`, `Telescopic.rowLaw`, `Telescopic.iid`

### `Telescopic.cappedOverlap_le_rejectionCoupling`
<!-- Telescopic.cappedOverlap_le_rejectionCoupling | 3508912374295588483 | 18138712198307342391 -->

The two draws are equal with probability at least `∫ min (η p, q)`. For `η < 1` and laws with
atoms the probability can be larger, since two independent draws can also be equal.

```lean
Telescopic.cappedOverlap_le_rejectionCoupling.{u_1} {B : Type u_1} [MeasurableSpace B] {m : MeasureTheory.Measure B}
  {p q : B → NNReal} {η : NNReal} [hP : MeasureTheory.IsProbabilityMeasure (m.withDensity fun x => ↑(p x))]
  [hQ : MeasureTheory.IsProbabilityMeasure (m.withDensity fun x => ↑(q x))] (hp : Measurable p) (hq : Measurable q)
  (hη : η ≤ (1 : NNReal)) : Telescopic.cappedOverlap m η p q ≤ (Telescopic.rejectionCoupling m η p q) {z | z.1 = z.2}
```

Rests on: `Telescopic.cappedOverlap`, `Telescopic.rejectionCoupling`, `Telescopic.rowPair`, `Telescopic.meetSet`, `Telescopic.firstHit`, `Telescopic.acceptSet`, `Telescopic.rowLaw`, `Telescopic.iid`

### `Telescopic.isMaximal_rejectionCoupling`
<!-- Telescopic.isMaximal_rejectionCoupling | 1092911473376457862 | 16600318593845539285 -->

**The coupling with `η = 1` is maximal:** the two draws are equal with a probability that is the
overlap of the two laws, and no other coupling of these laws has a larger one, by
`IsMaximal.measure_eq_le`.

```lean
Telescopic.isMaximal_rejectionCoupling.{u_1} {B : Type u_1} [MeasurableSpace B] {m : MeasureTheory.Measure B}
  {p q : B → NNReal} [hP : MeasureTheory.IsProbabilityMeasure (m.withDensity fun x => ↑(p x))]
  [hQ : MeasureTheory.IsProbabilityMeasure (m.withDensity fun x => ↑(q x))] (hp : Measurable p) (hq : Measurable q) :
  Telescopic.IsMaximal (Telescopic.rejectionCoupling m (1 : NNReal) p q)
```

Rests on: `Telescopic.IsMaximal`, `Telescopic.overlap`, `Telescopic.rejectionCoupling`, `Telescopic.rowPair`, `Telescopic.meetSet`, `Telescopic.firstHit`, `Telescopic.acceptSet`, `Telescopic.rowLaw`, `Telescopic.iid`

### `Telescopic.lintegral_rejectionCoupling`
<!-- Telescopic.lintegral_rejectionCoupling | 1938546097742609272 | 11069036563549736292 -->

**The law of the pair.** The identical pairs have the density `min (η p, q)`. The others are
independent draws from the rest of `P` and from the rest of `Q`, the latter normalized.

```lean
Telescopic.lintegral_rejectionCoupling.{u_1} {B : Type u_1} [MeasurableSpace B] {m : MeasureTheory.Measure B}
  {p q : B → NNReal} {η : NNReal} [hP : MeasureTheory.IsProbabilityMeasure (m.withDensity fun x => ↑(p x))]
  [hQ : MeasureTheory.IsProbabilityMeasure (m.withDensity fun x => ↑(q x))] (hp : Measurable p) (hq : Measurable q)
  (hη : η ≤ (1 : NNReal)) {φ : B × B → ENNReal} (hφ : Measurable φ) :
  ∫⁻ (z : B × B), φ z ∂Telescopic.rejectionCoupling m η p q =
    ∫⁻ (x : B), ↑(min (η * p x) (q x)) * φ (x, x) ∂m +
      ∫⁻ (x : B),
        ↑(p x - min (η * p x) (q x)) *
          (((1 : ENNReal) - Telescopic.cappedOverlap m η p q)⁻¹ *
            ∫⁻ (y : B), ↑(q y - min (η * p y) (q y)) * φ (x, y) ∂m) ∂m
```

Rests on: `Telescopic.rejectionCoupling`, `Telescopic.rowPair`, `Telescopic.meetSet`, `Telescopic.firstHit`, `Telescopic.acceptSet`, `Telescopic.rowLaw`, `Telescopic.iid`, `Telescopic.cappedOverlap`

### `Telescopic.rejectionKernel`
<!-- Telescopic.rejectionKernel | 17199989919953838067 | 13718046767505784702 -->

Two coupled draws of the kernel `P` by the rejection coupling. The law `P x` has the finite
density `p x` with respect to one s-finite measure `m`, and `p x z` is measurable in both arguments
together.

```lean
Telescopic.rejectionKernel.{u_1, u_2} {A : Type u_1} {B : Type u_2} [MeasurableSpace A] [MeasurableSpace B]
  {m : MeasureTheory.Measure B} [MeasureTheory.SFinite m] {η : NNReal} {P : ProbabilityTheory.Kernel A B}
  [ProbabilityTheory.IsMarkovKernel P] {p : A → B → NNReal} (hp : Measurable (Function.uncurry p))
  (hP : ∀ (x : A), P x = m.withDensity fun z => ↑(p x z)) (hη : η ≤ (1 : NNReal)) :
  ProbabilityTheory.Kernel (A × A) (B × B) :=
  { toFun := fun a => Telescopic.rejectionCoupling m η (p a.1) (p a.2), measurable' := ⋯ }
```

Rests on: `Telescopic.rejectionCoupling`, `Telescopic.rowPair`, `Telescopic.meetSet`, `Telescopic.firstHit`, `Telescopic.acceptSet`, `Telescopic.rowLaw`, `Telescopic.iid`

### `Telescopic.couples_rejectionKernel`
<!-- Telescopic.couples_rejectionKernel | 5568239034955815317 | 15657416229918293158 -->

From every pair of states, each draw of the rejection coupling has the law of `P`, for every
`η ≤ 1`.

```lean
Telescopic.couples_rejectionKernel.{u_1, u_2} {A : Type u_1} {B : Type u_2} [MeasurableSpace A] [MeasurableSpace B]
  {m : MeasureTheory.Measure B} [MeasureTheory.SFinite m] {η : NNReal} {P : ProbabilityTheory.Kernel A B}
  [ProbabilityTheory.IsMarkovKernel P] {p : A → B → NNReal} (hp : Measurable (Function.uncurry p))
  (hP : ∀ (x : A), P x = m.withDensity fun z => ↑(p x z)) (hη : η ≤ (1 : NNReal)) :
  Telescopic.Couples P (Telescopic.rejectionKernel hp hP hη)
```

Rests on: `Telescopic.Couples`, `Telescopic.rejectionKernel`, `Telescopic.rejectionCoupling`, `Telescopic.rowPair`, `Telescopic.meetSet`, `Telescopic.firstHit`, `Telescopic.acceptSet`, `Telescopic.rowLaw`, `Telescopic.iid`

### `Telescopic.faithful_rejectionKernel`
<!-- Telescopic.faithful_rejectionKernel | 10784637035411932550 | 11031080294313543239 -->

With `η = 1`, the two draws from equal states are equal. For `η < 1` this can fail. `Gibbs`
uses one draw for both chains when their other coordinates agree, as in `oneDrawIfEqual`.

```lean
Telescopic.faithful_rejectionKernel.{u_1, u_2} {A : Type u_1} {B : Type u_2} [MeasurableSpace A] [MeasurableSpace B]
  {m : MeasureTheory.Measure B} [MeasureTheory.SFinite m] {P : ProbabilityTheory.Kernel A B}
  [ProbabilityTheory.IsMarkovKernel P] {p : A → B → NNReal} [MeasurableEq B] (hp : Measurable (Function.uncurry p))
  (hP : ∀ (x : A), P x = m.withDensity fun z => ↑(p x z)) : Telescopic.Faithful (Telescopic.rejectionKernel hp hP ⋯)
```

Rests on: `Telescopic.Faithful`, `Telescopic.rejectionKernel`, `Telescopic.rejectionCoupling`, `Telescopic.rowPair`, `Telescopic.meetSet`, `Telescopic.firstHit`, `Telescopic.acceptSet`, `Telescopic.rowLaw`, `Telescopic.iid`

## Telescopic.Kernels.Discrete

### `Telescopic.categorical`
<!-- Telescopic.categorical | 14327229493160356745 | 7685095607010959013 -->

A draw by inversion from the weights `w`, which need not sum to 1: the number of indices whose
cumulative weight is at most `u` times the total, cut off at `K - 1`. For `u < 1` and a positive
total this is the first index whose cumulative weight exceeds `u` times the total.

```lean
Telescopic.categorical {K : ℕ} [NeZero K] (w : Fin K → NNReal) (u : ↑unitInterval) : Fin K :=
  ⟨min {k | ∑ i ≤ k, w i ≤ unitInterval.toNNReal u * ∑ i, w i}.card (K - (1 : ℕ)), ⋯⟩
```

### `Telescopic.categorical_eq_iff`
<!-- Telescopic.categorical_eq_iff | 14634644700233201597 | 9090364477530292350 -->

For `u` times the total below the total, inversion returns the first index whose cumulative
weight exceeds `u` times the total.

```lean
Telescopic.categorical_eq_iff {K : ℕ} [NeZero K] {w : Fin K → NNReal} {u : ↑unitInterval}
  (hu : unitInterval.toNNReal u * ∑ i, w i < ∑ i, w i) (k : Fin K) :
  Telescopic.categorical w u = k ↔
    ∑ i < k, w i ≤ unitInterval.toNNReal u * ∑ i, w i ∧ unitInterval.toNNReal u * ∑ i, w i < ∑ i ≤ k, w i
```

Rests on: `Telescopic.categorical`

### `Telescopic.mul_volume_categorical`
<!-- Telescopic.mul_volume_categorical | 1763803990330133677 | 2284463607955086179 -->

**Inversion has the intended law:** the total weight times the probability of the index `k` is
the weight of `k`. For a positive total the probability is `w k / ∑ w`.

```lean
Telescopic.mul_volume_categorical {K : ℕ} [NeZero K] (w : Fin K → NNReal) (k : Fin K) :
  ↑(∑ i, w i) * MeasureTheory.volume {u | Telescopic.categorical w u = k} = ↑(w k)
```

Rests on: `Telescopic.categorical`

### `Telescopic.discretePair`
<!-- Telescopic.discretePair | 11081891358339586975 | 10121045218433929435 -->

The two indices from the three uniforms `u`. When the first uniform is below
`α = ∑ min (p, q)`, both are the same draw from the weights `min (p, q)`. Otherwise the first is a
draw from the weights `p - min (p, q)` and the second a draw from `q - min (p, q)`, each by its own
uniform.

```lean
Telescopic.discretePair {K : ℕ} [NeZero K] (p q : Fin K → NNReal) (u : ↑unitInterval × ↑unitInterval × ↑unitInterval) :
  Fin K × Fin K :=
  if unitInterval.toNNReal u.1 < ∑ k, min (p k) (q k) then
  (Telescopic.categorical (fun k => min (p k) (q k)) u.2.1, Telescopic.categorical (fun k => min (p k) (q k)) u.2.1)
else
  (Telescopic.categorical (fun k => p k - min (p k) (q k)) u.2.1,
    Telescopic.categorical (fun k => q k - min (p k) (q k)) u.2.2)
```

Rests on: `Telescopic.categorical`

### `Telescopic.discreteCoupling`
<!-- Telescopic.discreteCoupling | 17461832811134304411 | 12777734551888594946 -->

The joint law of the two indices, for three independent uniforms on `[0, 1]`.

```lean
Telescopic.discreteCoupling {K : ℕ} [NeZero K] (p q : Fin K → NNReal) : MeasureTheory.Measure (Fin K × Fin K) :=
  MeasureTheory.Measure.map (Telescopic.discretePair p q) MeasureTheory.volume
```

Rests on: `Telescopic.discretePair`, `Telescopic.categorical`

### `Telescopic.discreteCoupling_fst`
<!-- Telescopic.discreteCoupling_fst | 13624370258291109496 | 14735804002931207452 -->

The first index is `k` with probability `p k`.

```lean
Telescopic.discreteCoupling_fst {K : ℕ} [NeZero K] {p q : Fin K → NNReal} (hp : ∑ k, p k = (1 : NNReal)) (k : Fin K) :
  (Telescopic.discreteCoupling p q) {z | z.1 = k} = ↑(p k)
```

Rests on: `Telescopic.discreteCoupling`, `Telescopic.discretePair`, `Telescopic.categorical`

### `Telescopic.discreteCoupling_snd`
<!-- Telescopic.discreteCoupling_snd | 7164709224361621646 | 1073922802447882115 -->

The second index is `k` with probability `q k`.

```lean
Telescopic.discreteCoupling_snd {K : ℕ} [NeZero K] {p q : Fin K → NNReal} (hq : ∑ k, q k = (1 : NNReal)) (k : Fin K) :
  (Telescopic.discreteCoupling p q) {z | z.2 = k} = ↑(q k)
```

Rests on: `Telescopic.discreteCoupling`, `Telescopic.discretePair`, `Telescopic.categorical`

### `Telescopic.discreteCoupling_eq`
<!-- Telescopic.discreteCoupling_eq | 10361960417616455835 | 382618112657419733 -->

**The meeting probability:** the two indices are equal with probability
`α = ∑ min (p, q)`.

```lean
Telescopic.discreteCoupling_eq {K : ℕ} [NeZero K] {p q : Fin K → NNReal} (hp : ∑ k, p k = (1 : NNReal))
  (hq : ∑ k, q k = (1 : NNReal)) : (Telescopic.discreteCoupling p q) {z | z.1 = z.2} = ↑(∑ k, min (p k) (q k))
```

Rests on: `Telescopic.discreteCoupling`, `Telescopic.discretePair`, `Telescopic.categorical`

### `Telescopic.isMaximal_discreteCoupling`
<!-- Telescopic.isMaximal_discreteCoupling | 11956154821875836386 | 11539701852899255305 -->

**The coupling is maximal:** the probability that the two indices are equal is the overlap of
their laws, so by `IsMaximal.measure_eq_le` no other coupling of these laws has a larger one.

```lean
Telescopic.isMaximal_discreteCoupling {K : ℕ} [NeZero K] {p q : Fin K → NNReal} (hp : ∑ k, p k = (1 : NNReal))
  (hq : ∑ k, q k = (1 : NNReal)) : Telescopic.IsMaximal (Telescopic.discreteCoupling p q)
```

Rests on: `Telescopic.IsMaximal`, `Telescopic.overlap`, `Telescopic.discreteCoupling`, `Telescopic.discretePair`, `Telescopic.categorical`

## Telescopic.Kernels.Metropolis

### `Telescopic.settle`
<!-- Telescopic.settle | 10184264481624586449 | 7006187229734668516 -->

The acceptance test: go to `next (x, v)` when the uniform number `u` is below the ratio
`r (x, v)`, and stay at `x` otherwise. The code writes the test as `log u < log_alpha`.

```lean
Telescopic.settle.{u_1, u_2} {X : Type u_1} {V : Type u_2} (next : X × V → X) (r : X × V → ENNReal)
  (p : X × V × ↑unitInterval) : X :=
  if ENNReal.ofReal ↑p.2.2 < r (p.1, p.2.1) then next (p.1, p.2.1) else p.1
```

### `Telescopic.metropolis`
<!-- Telescopic.metropolis | 6528328793279469649 | 14540058580889307032 -->

One Metropolis-Hastings step: draw `v` from `κ x` and a uniform `u`, propose `next (x, v)`, and
accept it when `u < r (x, v)`.

```lean
Telescopic.metropolis.{u_1, u_2} {X : Type u_1} {V : Type u_2} [MeasurableSpace X] [MeasurableSpace V]
  (κ : ProbabilityTheory.Kernel X V) (next : X × V → X) (r : X × V → ENNReal) : ProbabilityTheory.Kernel X X :=
  Telescopic.moved (κ.prod (ProbabilityTheory.Kernel.const X MeasureTheory.volume)) (Telescopic.settle next r)
```

Rests on: `Telescopic.moved`, `Telescopic.settle`

### `Telescopic.sharedUniform`
<!-- Telescopic.sharedUniform | 3271189924244637778 | 14422057748048247602 -->

The random numbers of a coupled step: a coupled pair of draws, and one uniform for both.

```lean
Telescopic.sharedUniform.{u_1, u_2} {X : Type u_1} {V : Type u_2} [MeasurableSpace X] [MeasurableSpace V]
  (Γ : ProbabilityTheory.Kernel (X × X) (V × V)) :
  ProbabilityTheory.Kernel (X × X) ((V × ↑unitInterval) × V × ↑unitInterval) :=
  (Γ.prod (ProbabilityTheory.Kernel.const (X × X) MeasureTheory.volume)).map fun q => ((q.1.1, q.2), q.1.2, q.2)
```

### `Telescopic.coupledMetropolis`
<!-- Telescopic.coupledMetropolis | 414795310591300070 | 3054530639852937442 -->

One coupled step: each chain proposes from its half of a coupled pair of draws, and both use the
same uniform for their acceptance tests.

```lean
Telescopic.coupledMetropolis.{u_1, u_2} {X : Type u_1} {V : Type u_2} [MeasurableSpace X] [MeasurableSpace V]
  (Γ : ProbabilityTheory.Kernel (X × X) (V × V)) (next : X × V → X) (r : X × V → ENNReal) :
  ProbabilityTheory.Kernel (X × X) (X × X) :=
  Telescopic.moved (Telescopic.sharedUniform Γ) (Telescopic.both (Telescopic.settle next r))
```

Rests on: `Telescopic.moved`, `Telescopic.sharedUniform`, `Telescopic.both`, `Telescopic.settle`

### `Telescopic.isReversible_of_flow`
<!-- Telescopic.isReversible_of_flow | 16290795496026468368 | 4283921463383772361 -->

The accepted moves decide the balance. Let `S` send a state and its random numbers to another
such pair and undo itself, and let the step propose the state of `S (x, v)`. If `S` keeps the law of
the accepted pairs, which is that of `(x, v)` weighted by the probability `min(1, r)` of acceptance,
then the step is reversible with respect to `π`.

```lean
Telescopic.isReversible_of_flow.{u_1, u_2} {X : Type u_1} {V : Type u_2} [MeasurableSpace X] [MeasurableSpace V]
  {π : MeasureTheory.Measure X} [MeasureTheory.SFinite π] {κ : ProbabilityTheory.Kernel X V}
  [ProbabilityTheory.IsMarkovKernel κ] {S : X × V → X × V} (hS : Measurable S) (hSS : ∀ (e : X × V), S (S e) = e)
  {r : X × V → ENNReal} (hr : Measurable r)
  (hflow :
    MeasureTheory.MeasurePreserving S ((π.compProd κ).withDensity fun e => min (1 : ENNReal) (r e))
      ((π.compProd κ).withDensity fun e => min (1 : ENNReal) (r e))) :
  (Telescopic.metropolis κ (fun e => (S e).1) r).IsReversible π
```

Rests on: `Telescopic.metropolis`, `Telescopic.moved`, `Telescopic.settle`

### `Telescopic.isReversible_metropolis`
<!-- Telescopic.isReversible_metropolis | 7527405864229646252 | 2113443274838785990 -->

The Metropolis-Hastings ratio of a map `S` that undoes itself. Let `ρ` be a measure on pairs of
a state and its random numbers that `S` keeps, such as volume, and let `g` be the density of the
pairs with respect to `ρ`, finite everywhere. The step that proposes the state of `S e` and accepts
it with the ratio `g (S e) / g e` is reversible with respect to `π`. The step may also reject every
pair outside a set `G`, if `S` keeps `G` wherever the density is positive at both ends. The ratio
can have other values on a set of pairs that the step draws with probability zero.

```lean
Telescopic.isReversible_metropolis.{u_1, u_2} {X : Type u_1} {V : Type u_2} [MeasurableSpace X] [MeasurableSpace V]
  {π : MeasureTheory.Measure X} [MeasureTheory.SFinite π] {κ : ProbabilityTheory.Kernel X V}
  [ProbabilityTheory.IsMarkovKernel κ] {S : X × V → X × V} {ρ : MeasureTheory.Measure (X × V)}
  (hS : MeasureTheory.MeasurePreserving S ρ ρ) (hSS : ∀ (e : X × V), S (S e) = e) {g : X × V → ENNReal}
  (hg : Measurable g) (hg' : ∀ (e : X × V), g e ≠ ⊤) (hπ : π.compProd κ = ρ.withDensity g) {G : Set (X × V)}
  (hG : MeasurableSet G) (hSG : ∀ (e : X × V), g e ≠ (0 : ENNReal) → g (S e) ≠ (0 : ENNReal) → e ∈ G → S e ∈ G)
  {r : X × V → ENNReal} (hr : Measurable r) (hrg : r =ᵐ[π.compProd κ] G.indicator fun e => g (S e) / g e) :
  (Telescopic.metropolis κ (fun e => (S e).1) r).IsReversible π
```

Rests on: `Telescopic.metropolis`, `Telescopic.moved`, `Telescopic.settle`

### `Telescopic.isReversible_density`
<!-- Telescopic.isReversible_density | 14347046557484983979 | 257185170970004839 -->

The Metropolis-Hastings step is reversible. The target has the density `f` and the proposal from
`x` the density `q (x, y)` at `y`, both with respect to the same measure `μ` and both finite. The
target need not be normalized. The step accepts `y` with the ratio
`f(y) q(y, x) / (f(x) q(x, y))`, which may differ on pairs that are drawn with probability zero.

```lean
Telescopic.isReversible_density.{u_1} {X : Type u_1} [MeasurableSpace X] {μ : MeasureTheory.Measure X}
  [MeasureTheory.SFinite μ] {f : X → ENNReal} {q : X × X → ENNReal} {κ : ProbabilityTheory.Kernel X X}
  [ProbabilityTheory.IsMarkovKernel κ] (hf : Measurable f) (hf' : ∀ (x : X), f x ≠ ⊤) (hq : Measurable q)
  (hq' : ∀ (e : X × X), q e ≠ ⊤) (hκ : ∀ (x : X), κ x = μ.withDensity fun y => q (x, y)) {r : X × X → ENNReal}
  (hr : Measurable r) (hrq : r =ᵐ[(μ.withDensity f).compProd κ] fun e => f e.2 * q (e.2, e.1) / (f e.1 * q e)) :
  (Telescopic.metropolis κ Prod.snd r).IsReversible (μ.withDensity f)
```

Rests on: `Telescopic.metropolis`, `Telescopic.moved`, `Telescopic.settle`

### `Telescopic.isReversible_symmetric`
<!-- Telescopic.isReversible_symmetric | 13009605983220135825 | 8610938385889924486 -->

A symmetric proposal, such as a random walk, needs only the ratio `f(y) / f(x)`.

```lean
Telescopic.isReversible_symmetric.{u_1} {X : Type u_1} [MeasurableSpace X] {μ : MeasureTheory.Measure X}
  [MeasureTheory.SFinite μ] {f : X → ENNReal} {q : X × X → ENNReal} {κ : ProbabilityTheory.Kernel X X}
  [ProbabilityTheory.IsMarkovKernel κ] (hf : Measurable f) (hf' : ∀ (x : X), f x ≠ ⊤) (hq : Measurable q)
  (hq' : ∀ (e : X × X), q e ≠ ⊤) (hκ : ∀ (x : X), κ x = μ.withDensity fun y => q (x, y))
  (hsymm : ∀ (x y : X), q (x, y) = q (y, x)) :
  (Telescopic.metropolis κ Prod.snd fun e => f e.2 / f e.1).IsReversible (μ.withDensity f)
```

Rests on: `Telescopic.metropolis`, `Telescopic.moved`, `Telescopic.settle`

### `Telescopic.isReversible_independence`
<!-- Telescopic.isReversible_independence | 882173480475340424 | 11528738783236670574 -->

The independence step is reversible. It proposes from the density `q` whatever the state, and
its ratio is that of the weights `f / q` at the proposal and at the state. The code also rejects a
proposal where `q` is zero, which is drawn with probability zero.
The density `q` may be zero where the target is not. A chain that starts there never moves.

```lean
Telescopic.isReversible_independence.{u_1} {X : Type u_1} [MeasurableSpace X] {μ : MeasureTheory.Measure X}
  [MeasureTheory.SFinite μ] {f q : X → ENNReal} [MeasureTheory.IsProbabilityMeasure (μ.withDensity q)]
  (hf : Measurable f) (hf' : ∀ (x : X), f x ≠ ⊤) (hq : Measurable q) (hq' : ∀ (x : X), q x ≠ ⊤) :
  (Telescopic.metropolis (ProbabilityTheory.Kernel.const X (μ.withDensity q)) Prod.snd fun e =>
        f e.2 / q e.2 / (f e.1 / q e.1)).IsReversible
    (μ.withDensity f)
```

Rests on: `Telescopic.metropolis`, `Telescopic.moved`, `Telescopic.settle`

### `Telescopic.couples_metropolis`
<!-- Telescopic.couples_metropolis | 9260205980357079386 | 15951237689052649445 -->

When the draws of the two chains are coupled, each chain of the coupled step moves by the
single step, although both use one uniform number.

```lean
Telescopic.couples_metropolis.{u_1, u_2} {X : Type u_1} {V : Type u_2} [MeasurableSpace X] [MeasurableSpace V]
  {κ : ProbabilityTheory.Kernel X V} [ProbabilityTheory.IsSFiniteKernel κ]
  {Γ : ProbabilityTheory.Kernel (X × X) (V × V)} [ProbabilityTheory.IsSFiniteKernel Γ] (h : Telescopic.Couples κ Γ)
  {next : X × V → X} {r : X × V → ENNReal} (hnext : Measurable next) (hr : Measurable r) :
  Telescopic.Couples (Telescopic.metropolis κ next r) (Telescopic.coupledMetropolis Γ next r)
```

Rests on: `Telescopic.Couples`, `Telescopic.metropolis`, `Telescopic.moved`, `Telescopic.settle`, `Telescopic.coupledMetropolis`, `Telescopic.sharedUniform`, `Telescopic.both`

### `Telescopic.faithful_metropolis`
<!-- Telescopic.faithful_metropolis | 9125437188421944718 | 5825261418590148634 -->

When the coupled draws are equal from equal states, the coupled step keeps equal states
equal.

```lean
Telescopic.faithful_metropolis.{u_1, u_2} {X : Type u_1} {V : Type u_2} [MeasurableSpace X] [MeasurableSpace V]
  [MeasurableEq X] [MeasurableEq V] {Γ : ProbabilityTheory.Kernel (X × X) (V × V)} [ProbabilityTheory.IsSFiniteKernel Γ]
  (h : Telescopic.Faithful Γ) {next : X × V → X} {r : X × V → ENNReal} (hnext : Measurable next) (hr : Measurable r) :
  Telescopic.Faithful (Telescopic.coupledMetropolis Γ next r)
```

Rests on: `Telescopic.Faithful`, `Telescopic.coupledMetropolis`, `Telescopic.moved`, `Telescopic.sharedUniform`, `Telescopic.both`, `Telescopic.settle`

## Telescopic.Kernels.Shared

### `Telescopic.independence`
<!-- Telescopic.independence | 18329809243826013302 | 3014072552692676051 -->

The independence kernel: propose `y` from `ν` whatever the state `x`, and accept it with the
ratio `r (x, y)`.

```lean
Telescopic.independence.{u_1} {X : Type u_1} [MeasurableSpace X] (ν : MeasureTheory.Measure X) (r : X × X → ENNReal) :
  ProbabilityTheory.Kernel X X :=
  Telescopic.metropolis (ProbabilityTheory.Kernel.const X ν) Prod.snd r
```

Rests on: `Telescopic.metropolis`, `Telescopic.moved`, `Telescopic.settle`

### `Telescopic.sharedIndependence`
<!-- Telescopic.sharedIndependence | 4586215441232278534 | 8997896410775746287 -->

The coupled independence step, with one proposal and one uniform for both chains.

```lean
Telescopic.sharedIndependence.{u_1} {X : Type u_1} [MeasurableSpace X] (ν : MeasureTheory.Measure X)
  (r : X × X → ENNReal) : ProbabilityTheory.Kernel (X × X) (X × X) :=
  Telescopic.coupledMetropolis (Telescopic.common X ν) Prod.snd r
```

Rests on: `Telescopic.coupledMetropolis`, `Telescopic.moved`, `Telescopic.sharedUniform`, `Telescopic.both`, `Telescopic.settle`, `Telescopic.common`

### `Telescopic.couples_independence`
<!-- Telescopic.couples_independence | 12187865883812803839 | 6736032420237587624 -->

Each chain of the coupled independence step moves by the single step.

```lean
Telescopic.couples_independence.{u_1} {X : Type u_1} [MeasurableSpace X] {ν : MeasureTheory.Measure X}
  {r : X × X → ENNReal} [MeasureTheory.SFinite ν] (hr : Measurable r) :
  Telescopic.Couples (Telescopic.independence ν r) (Telescopic.sharedIndependence ν r)
```

Rests on: `Telescopic.Couples`, `Telescopic.independence`, `Telescopic.metropolis`, `Telescopic.moved`, `Telescopic.settle`, `Telescopic.sharedIndependence`, `Telescopic.coupledMetropolis`, `Telescopic.sharedUniform`, `Telescopic.both`, `Telescopic.common`

### `Telescopic.faithful_independence`
<!-- Telescopic.faithful_independence | 3531575007346084256 | 4763458248563950613 -->

The coupled independence step keeps equal states equal.

```lean
Telescopic.faithful_independence.{u_1} {X : Type u_1} [MeasurableSpace X] {ν : MeasureTheory.Measure X}
  {r : X × X → ENNReal} [MeasurableEq X] [MeasureTheory.SFinite ν] (hr : Measurable r) :
  Telescopic.Faithful (Telescopic.sharedIndependence ν r)
```

Rests on: `Telescopic.Faithful`, `Telescopic.sharedIndependence`, `Telescopic.coupledMetropolis`, `Telescopic.moved`, `Telescopic.sharedUniform`, `Telescopic.both`, `Telescopic.settle`, `Telescopic.common`

### `Telescopic.le_sharedIndependence`
<!-- Telescopic.le_sharedIndependence | 13441453032829233683 | 13383214620925896674 -->

From the states `x` and `y`, both chains accept the shared proposal, and so are equal after the
step, with probability at least `∫ min(1, r (x, v), r (y, v)) dν(v)`.

```lean
Telescopic.le_sharedIndependence.{u_1} {X : Type u_1} [MeasurableSpace X] {ν : MeasureTheory.Measure X}
  {r : X × X → ENNReal} [MeasureTheory.IsProbabilityMeasure ν] [MeasurableEq X] (hr : Measurable r) (x y : X) :
  ∫⁻ (v : X), min (min (1 : ENNReal) (r (x, v))) (min (1 : ENNReal) (r (y, v))) ∂ν ≤
    ((Telescopic.sharedIndependence ν r) (x, y)) {p | p.1 = p.2}
```

Rests on: `Telescopic.sharedIndependence`, `Telescopic.coupledMetropolis`, `Telescopic.moved`, `Telescopic.sharedUniform`, `Telescopic.both`, `Telescopic.settle`, `Telescopic.common`

### `Telescopic.isMaximal_independence`
<!-- Telescopic.isMaximal_independence | 4799111933206343175 | 18209351489552291179 -->

The shared proposal and uniform give a maximal coupling of the two independence steps from any
two different states, when `ν` gives no mass to single points. The chains are then equal after the
step with probability `∫ min(1, r (x, v), r (y, v)) dν(v)`.

```lean
Telescopic.isMaximal_independence.{u_1} {X : Type u_1} [MeasurableSpace X] {ν : MeasureTheory.Measure X}
  {r : X × X → ENNReal} [MeasureTheory.IsProbabilityMeasure ν] [MeasurableEq X] [MeasureTheory.NullSingletonClass ν]
  (hr : Measurable r) {x y : X} (hxy : x ≠ y) :
  Telescopic.IsMaximal ((Telescopic.sharedIndependence ν r) (x, y)) ∧
    ((Telescopic.sharedIndependence ν r) (x, y)) {p | p.1 = p.2} =
      ∫⁻ (v : X), min (min (1 : ENNReal) (r (x, v))) (min (1 : ENNReal) (r (y, v))) ∂ν
```

Rests on: `Telescopic.IsMaximal`, `Telescopic.overlap`, `Telescopic.sharedIndependence`, `Telescopic.coupledMetropolis`, `Telescopic.moved`, `Telescopic.sharedUniform`, `Telescopic.both`, `Telescopic.settle`, `Telescopic.common`

## Telescopic.Kernels.Leapfrog

### `Telescopic.leap`
<!-- Telescopic.leap | 10142908636552159621 | 2344648106049392661 -->

One leapfrog step on a position and a momentum: half a kick by `h`, a move by `B`, and half a
kick at the new position.

```lean
Telescopic.leap.{u_1} {E : Type u_1} [NormedAddCommGroup E] [InnerProductSpace ℝ E] (B : E →L[ℝ] E) (h : E → E)
  (e : E × E) : E × E :=
  have p := e.2 + (1 / 2 : ℝ) • h e.1;
(e.1 + B p, p + (1 / 2 : ℝ) • h (e.1 + B p))
```

### `Telescopic.flip`
<!-- Telescopic.flip | 5383254689710412798 | 7345753545615922529 -->

Change the sign of the momentum.

```lean
Telescopic.flip.{u_1} {E : Type u_1} [NormedAddCommGroup E] (e : E × E) : E × E :=
  (e.1, -e.2)
```

### `Telescopic.leap_flip_leap`
<!-- Telescopic.leap_flip_leap | 16561508063987627673 | 16231658775311183399 -->

Leapfrog steps run backward when the momentum changes sign.

```lean
Telescopic.leap_flip_leap.{u_1} {E : Type u_1} [NormedAddCommGroup E] [InnerProductSpace ℝ E] (B : E →L[ℝ] E)
  (h : E → E) (e : E × E) : Telescopic.leap B h (Telescopic.flip (Telescopic.leap B h e)) = Telescopic.flip e
```

Rests on: `Telescopic.leap`, `Telescopic.flip`

### `Telescopic.turn`
<!-- Telescopic.turn | 12342604258434072708 | 17998533815521270287 -->

The end of `n` leapfrog steps with the sign of its momentum changed.

```lean
Telescopic.turn.{u_1} {E : Type u_1} [NormedAddCommGroup E] [InnerProductSpace ℝ E] (B : E →L[ℝ] E) (h : E → E) (n : ℕ)
  (e : E × E) : E × E :=
  Telescopic.flip ((Telescopic.leap B h)^[n] e)
```

Rests on: `Telescopic.flip`, `Telescopic.leap`

### `Telescopic.codeTrajectory`
<!-- Telescopic.codeTrajectory | 10651773777133829806 | 6339269348578372974 -->

The steps as the code runs them: half a kick, then moves and whole kicks in turn, with half a
kick at the end. The count of moves is `n + 1`.

```lean
Telescopic.codeTrajectory.{u_1} {E : Type u_1} [NormedAddCommGroup E] [InnerProductSpace ℝ E] (B : E →L[ℝ] E)
  (h : E → E) (n : ℕ) (e : E × E) : E × E :=
  have whole := fun a => (a.1 + B a.2, a.2 + h (a.1 + B a.2));
have a := whole^[n] (e.1, e.2 + (1 / 2 : ℝ) • h e.1);
(a.1 + B a.2, a.2 + (1 / 2 : ℝ) • h (a.1 + B a.2))
```

### `Telescopic.codeTrajectory_eq`
<!-- Telescopic.codeTrajectory_eq | 4641977997723242054 | 6135044370194602038 -->

The loop of the code gives the end of `n + 1` leapfrog steps.

```lean
Telescopic.codeTrajectory_eq.{u_1} {E : Type u_1} [NormedAddCommGroup E] [InnerProductSpace ℝ E] (B : E →L[ℝ] E)
  (h : E → E) (n : ℕ) (e : E × E) : Telescopic.codeTrajectory B h n e = (Telescopic.leap B h)^[n + (1 : ℕ)] e
```

Rests on: `Telescopic.codeTrajectory`, `Telescopic.leap`

### `Telescopic.leapRatio`
<!-- Telescopic.leapRatio | 10087195997477272485 | 10695517532095959651 -->

The acceptance ratio of a trajectory of `n` steps from the position and momentum `e`. With
`(x', p')` its end, it is `f(x') / f(x) * exp((‖p‖² - ‖p'‖²) / 2)`. It is 0, a rejection, for a
trajectory that meets a point where the target has density 0 at one of its steps.

```lean
Telescopic.leapRatio.{u_1} {E : Type u_1} [NormedAddCommGroup E] [InnerProductSpace ℝ E] (B : E →L[ℝ] E) (h : E → E)
  (f : E → ENNReal) (n : ℕ) : E × E → ENNReal :=
  {e | ∀ k ∈ Finset.Icc (1 : ℕ) n, f ((Telescopic.leap B h)^[k] e).1 ≠ (0 : ENNReal)}.indicator fun e =>
  f ((Telescopic.leap B h)^[n] e).1 / f e.1 *
    ENNReal.ofReal (Real.exp ((‖e.2‖ ^ (2 : ℕ) - ‖((Telescopic.leap B h)^[n] e).2‖ ^ (2 : ℕ)) / (2 : ℝ)))
```

Rests on: `Telescopic.leap`

### `Telescopic.trajectory`
<!-- Telescopic.trajectory | 13068853276622418442 | 7343303301093426780 -->

The trajectory kernel of HMC at a fixed step size. Draw a standard Gaussian momentum, run `n`
leapfrog steps, and accept the end with the ratio `leapRatio`.

```lean
Telescopic.trajectory.{u_1} {E : Type u_1} [NormedAddCommGroup E] [InnerProductSpace ℝ E] (B : E →L[ℝ] E) (h : E → E)
  [MeasurableSpace E] [FiniteDimensional ℝ E] (f : E → ENNReal) (n : ℕ) : ProbabilityTheory.Kernel E E :=
  Telescopic.metropolis (ProbabilityTheory.Kernel.const E (ProbabilityTheory.stdGaussian E))
  (fun e => ((Telescopic.leap B h)^[n] e).1) (Telescopic.leapRatio B h f n)
```

Rests on: `Telescopic.metropolis`, `Telescopic.moved`, `Telescopic.settle`, `Telescopic.leap`, `Telescopic.leapRatio`

### `Telescopic.isReversible_trajectory`
<!-- Telescopic.isReversible_trajectory | 2545131364375463724 | 5588743519461767123 -->

The trajectory of HMC is reversible with respect to the target of density `f`, for every
measurable `h`, every linear map `B` and every number of steps. The density is finite and need not
be normalized. A trajectory that leaves the support is rejected, which keeps the balance because the
trajectory run backward visits the same points.

```lean
Telescopic.isReversible_trajectory.{u_1} {E : Type u_1} [NormedAddCommGroup E] [InnerProductSpace ℝ E] (B : E →L[ℝ] E)
  (h : E → E) [MeasurableSpace E] [BorelSpace E] [FiniteDimensional ℝ E] {f : E → ENNReal} (hf : Measurable f)
  (hf' : ∀ (x : E), f x ≠ ⊤) (hh : Measurable h) (n : ℕ) :
  (Telescopic.trajectory B h f n).IsReversible (MeasureTheory.volume.withDensity f)
```

Rests on: `Telescopic.trajectory`, `Telescopic.metropolis`, `Telescopic.moved`, `Telescopic.settle`, `Telescopic.leap`, `Telescopic.leapRatio`

### `Telescopic.coupledTrajectory`
<!-- Telescopic.coupledTrajectory | 8924350175851049293 | 1376539226254349171 -->

The coupled trajectories of HMC, with one momentum and one uniform for both chains.

```lean
Telescopic.coupledTrajectory.{u_1} {E : Type u_1} [NormedAddCommGroup E] [InnerProductSpace ℝ E] (B : E →L[ℝ] E)
  (h : E → E) [MeasurableSpace E] [FiniteDimensional ℝ E] (f : E → ENNReal) (n : ℕ) :
  ProbabilityTheory.Kernel (E × E) (E × E) :=
  Telescopic.coupledMetropolis (Telescopic.common E (ProbabilityTheory.stdGaussian E))
  (fun e => ((Telescopic.leap B h)^[n] e).1) (Telescopic.leapRatio B h f n)
```

Rests on: `Telescopic.coupledMetropolis`, `Telescopic.moved`, `Telescopic.sharedUniform`, `Telescopic.both`, `Telescopic.settle`, `Telescopic.common`, `Telescopic.leap`, `Telescopic.leapRatio`

### `Telescopic.couples_trajectory`
<!-- Telescopic.couples_trajectory | 7541542024111072854 | 6634605770085068500 -->

Each chain of the coupled trajectories moves by the single trajectory kernel.

```lean
Telescopic.couples_trajectory.{u_1} {E : Type u_1} [NormedAddCommGroup E] [InnerProductSpace ℝ E] (B : E →L[ℝ] E)
  (h : E → E) [MeasurableSpace E] [BorelSpace E] [FiniteDimensional ℝ E] {f : E → ENNReal} (hf : Measurable f)
  (hh : Measurable h) (n : ℕ) :
  Telescopic.Couples (Telescopic.trajectory B h f n) (Telescopic.coupledTrajectory B h f n)
```

Rests on: `Telescopic.Couples`, `Telescopic.trajectory`, `Telescopic.metropolis`, `Telescopic.moved`, `Telescopic.settle`, `Telescopic.leap`, `Telescopic.leapRatio`, `Telescopic.coupledTrajectory`, `Telescopic.coupledMetropolis`, `Telescopic.sharedUniform`, `Telescopic.both`, `Telescopic.common`

### `Telescopic.faithful_trajectory`
<!-- Telescopic.faithful_trajectory | 1232092562933835500 | 7735091522485472542 -->

The coupled trajectories keep equal states equal.

```lean
Telescopic.faithful_trajectory.{u_1} {E : Type u_1} [NormedAddCommGroup E] [InnerProductSpace ℝ E] (B : E →L[ℝ] E)
  (h : E → E) [MeasurableSpace E] [BorelSpace E] [FiniteDimensional ℝ E] {f : E → ENNReal} (hf : Measurable f)
  (hh : Measurable h) (n : ℕ) : Telescopic.Faithful (Telescopic.coupledTrajectory B h f n)
```

Rests on: `Telescopic.Faithful`, `Telescopic.coupledTrajectory`, `Telescopic.coupledMetropolis`, `Telescopic.moved`, `Telescopic.sharedUniform`, `Telescopic.both`, `Telescopic.settle`, `Telescopic.common`, `Telescopic.leap`, `Telescopic.leapRatio`

### `Telescopic.langevinProposal`
<!-- Telescopic.langevinProposal | 12061474100586727218 | 8596213195115118813 -->

The Langevin proposal `x' = x + B (h(x) / 2 + z)` from the state and residual `e = (x, z)`.

```lean
Telescopic.langevinProposal.{u_1} {E : Type u_1} [NormedAddCommGroup E] [InnerProductSpace ℝ E] (B : E →L[ℝ] E)
  (h : E → E) (e : E × E) : E :=
  e.1 + B ((1 / 2 : ℝ) • h e.1 + e.2)
```

### `Telescopic.langevinRatio`
<!-- Telescopic.langevinRatio | 2995740508690696147 | 15563042865942035421 -->

The acceptance ratio of the code's `_log_alpha`, from the residual `z` of the proposal `x'` and
the values of `h` at both ends: `f(x') / f(x) * exp((‖z‖² - ‖z + (h(x) + h(x')) / 2‖²) / 2)`.

```lean
Telescopic.langevinRatio.{u_1} {E : Type u_1} [NormedAddCommGroup E] [InnerProductSpace ℝ E] (B : E →L[ℝ] E) (h : E → E)
  (f : E → ENNReal) (e : E × E) : ENNReal :=
  have x' := Telescopic.langevinProposal B h e;
f x' / f e.1 * ENNReal.ofReal (Real.exp ((‖e.2‖ ^ (2 : ℕ) - ‖e.2 + (1 / 2 : ℝ) • (h e.1 + h x')‖ ^ (2 : ℕ)) / (2 : ℝ)))
```

Rests on: `Telescopic.langevinProposal`

### `Telescopic.langevin`
<!-- Telescopic.langevin | 7314333593390644087 | 12388225290229062976 -->

The Langevin kernel for a function `h` of the position. MALA takes `h = B^T ∇ log f`, tamed MALA
its tamed version, and the random walk `h = 0`.

```lean
Telescopic.langevin.{u_1} {E : Type u_1} [NormedAddCommGroup E] [InnerProductSpace ℝ E] (B : E →L[ℝ] E) (h : E → E)
  [MeasurableSpace E] [FiniteDimensional ℝ E] (f : E → ENNReal) : ProbabilityTheory.Kernel E E :=
  Telescopic.metropolis (ProbabilityTheory.Kernel.const E (ProbabilityTheory.stdGaussian E))
  (Telescopic.langevinProposal B h) (Telescopic.langevinRatio B h f)
```

Rests on: `Telescopic.metropolis`, `Telescopic.moved`, `Telescopic.settle`, `Telescopic.langevinProposal`, `Telescopic.langevinRatio`

### `Telescopic.langevin_eq_trajectory`
<!-- Telescopic.langevin_eq_trajectory | 15035711765337055948 | 10621426256007857647 -->

A Langevin step is a trajectory of one leapfrog step.

```lean
Telescopic.langevin_eq_trajectory.{u_1} {E : Type u_1} [NormedAddCommGroup E] [InnerProductSpace ℝ E] (B : E →L[ℝ] E)
  (h : E → E) [MeasurableSpace E] [FiniteDimensional ℝ E] (f : E → ENNReal) :
  Telescopic.langevin B h f = Telescopic.trajectory B h f (1 : ℕ)
```

Rests on: `Telescopic.langevin`, `Telescopic.metropolis`, `Telescopic.moved`, `Telescopic.settle`, `Telescopic.langevinProposal`, `Telescopic.langevinRatio`, `Telescopic.trajectory`, `Telescopic.leap`, `Telescopic.leapRatio`

### `Telescopic.isReversible_langevin`
<!-- Telescopic.isReversible_langevin | 12764854597944471890 | 13477946301142756007 -->

The Langevin kernel is reversible with respect to the target of density `f`, for every
measurable `h` and every linear map `B`. The density is finite and need not be normalized.

```lean
Telescopic.isReversible_langevin.{u_1} {E : Type u_1} [NormedAddCommGroup E] [InnerProductSpace ℝ E] (B : E →L[ℝ] E)
  (h : E → E) [MeasurableSpace E] [BorelSpace E] [FiniteDimensional ℝ E] {f : E → ENNReal} (hf : Measurable f)
  (hf' : ∀ (x : E), f x ≠ ⊤) (hh : Measurable h) :
  (Telescopic.langevin B h f).IsReversible (MeasureTheory.volume.withDensity f)
```

Rests on: `Telescopic.langevin`, `Telescopic.metropolis`, `Telescopic.moved`, `Telescopic.settle`, `Telescopic.langevinProposal`, `Telescopic.langevinRatio`

### `Telescopic.randomWalk`
<!-- Telescopic.randomWalk | 3622311862084988334 | 13659845824722406048 -->

The random walk `x' = x + B z` accepts with the ratio `f(x') / f(x)`.

```lean
Telescopic.randomWalk.{u_1} {E : Type u_1} [NormedAddCommGroup E] [InnerProductSpace ℝ E] (B : E →L[ℝ] E)
  [MeasurableSpace E] [FiniteDimensional ℝ E] (f : E → ENNReal) : ProbabilityTheory.Kernel E E :=
  Telescopic.metropolis (ProbabilityTheory.Kernel.const E (ProbabilityTheory.stdGaussian E)) (fun e => e.1 + B e.2)
  fun e => f (e.1 + B e.2) / f e.1
```

Rests on: `Telescopic.metropolis`, `Telescopic.moved`, `Telescopic.settle`

### `Telescopic.isReversible_randomWalk`
<!-- Telescopic.isReversible_randomWalk | 3440156192431836841 | 7465800261878543777 -->

The random walk is reversible with respect to the target of density `f`, for every linear map
`B`.

```lean
Telescopic.isReversible_randomWalk.{u_1} {E : Type u_1} [NormedAddCommGroup E] [InnerProductSpace ℝ E] (B : E →L[ℝ] E)
  [MeasurableSpace E] [BorelSpace E] [FiniteDimensional ℝ E] {f : E → ENNReal} (hf : Measurable f)
  (hf' : ∀ (x : E), f x ≠ ⊤) : (Telescopic.randomWalk B f).IsReversible (MeasureTheory.volume.withDensity f)
```

Rests on: `Telescopic.randomWalk`, `Telescopic.metropolis`, `Telescopic.moved`, `Telescopic.settle`

### `Telescopic.whitened`
<!-- Telescopic.whitened | 10576266902962282392 | 17243976140193461115 -->

The whitened difference of the means of the two proposals, as the code computes it.

```lean
Telescopic.whitened.{u_1} {E : Type u_1} [NormedAddCommGroup E] [InnerProductSpace ℝ E] (h : E → E) (B : E ≃L[ℝ] E)
  (p : E × E) : E :=
  B.symm (p.1 - p.2) + (1 / 2 : ℝ) • (h p.1 - h p.2)
```

### `Telescopic.coupledLangevin`
<!-- Telescopic.coupledLangevin | 3612982742448988215 | 15222511711957763295 -->

The coupled Langevin step. The residuals of the two chains come from the reflection coupling,
and both chains use one uniform to accept.

```lean
Telescopic.coupledLangevin.{u_1} {E : Type u_1} [NormedAddCommGroup E] [InnerProductSpace ℝ E] (h : E → E)
  [MeasurableSpace E] [FiniteDimensional ℝ E] (B : E ≃L[ℝ] E) (f : E → ENNReal) :
  ProbabilityTheory.Kernel (E × E) (E × E) :=
  Telescopic.coupledMetropolis (Telescopic.reflectionNoise (Telescopic.whitened h B)) (Telescopic.langevinProposal (↑B) h)
  (Telescopic.langevinRatio (↑B) h f)
```

Rests on: `Telescopic.coupledMetropolis`, `Telescopic.moved`, `Telescopic.sharedUniform`, `Telescopic.both`, `Telescopic.settle`, `Telescopic.reflectionNoise`, `Telescopic.residual`, `Telescopic.meets`, `Telescopic.reflect`, `Telescopic.whitened`, `Telescopic.langevinProposal`, `Telescopic.langevinRatio`

### `Telescopic.couples_langevin`
<!-- Telescopic.couples_langevin | 18210250295253704865 | 6676338382290681761 -->

Each chain of the coupled Langevin step moves by the single step.

```lean
Telescopic.couples_langevin.{u_1} {E : Type u_1} [NormedAddCommGroup E] [InnerProductSpace ℝ E] (h : E → E)
  [MeasurableSpace E] [BorelSpace E] [FiniteDimensional ℝ E] {f : E → ENNReal} (B : E ≃L[ℝ] E) (hf : Measurable f)
  (hh : Measurable h) : Telescopic.Couples (Telescopic.langevin (↑B) h f) (Telescopic.coupledLangevin h B f)
```

Rests on: `Telescopic.Couples`, `Telescopic.langevin`, `Telescopic.metropolis`, `Telescopic.moved`, `Telescopic.settle`, `Telescopic.langevinProposal`, `Telescopic.langevinRatio`, `Telescopic.coupledLangevin`, `Telescopic.coupledMetropolis`, `Telescopic.sharedUniform`, `Telescopic.both`, `Telescopic.reflectionNoise`, `Telescopic.residual`, `Telescopic.meets`, `Telescopic.reflect`, `Telescopic.whitened`

### `Telescopic.faithful_langevin`
<!-- Telescopic.faithful_langevin | 17627412290154079122 | 1871953359763203455 -->

The coupled Langevin step keeps equal states equal.

```lean
Telescopic.faithful_langevin.{u_1} {E : Type u_1} [NormedAddCommGroup E] [InnerProductSpace ℝ E] (h : E → E)
  [MeasurableSpace E] [BorelSpace E] [FiniteDimensional ℝ E] {f : E → ENNReal} (B : E ≃L[ℝ] E) (hf : Measurable f)
  (hh : Measurable h) : Telescopic.Faithful (Telescopic.coupledLangevin h B f)
```

Rests on: `Telescopic.Faithful`, `Telescopic.coupledLangevin`, `Telescopic.coupledMetropolis`, `Telescopic.moved`, `Telescopic.sharedUniform`, `Telescopic.both`, `Telescopic.settle`, `Telescopic.reflectionNoise`, `Telescopic.residual`, `Telescopic.meets`, `Telescopic.reflect`, `Telescopic.whitened`, `Telescopic.langevinProposal`, `Telescopic.langevinRatio`

### `Telescopic.isMaximal_langevinProposal`
<!-- Telescopic.isMaximal_langevinProposal | 17049390993768482956 | 7323259017710577220 -->

From states `x` and `y`, the two proposals are equal with a probability that no coupling of the
two proposal laws exceeds, `2 Φ(-‖δ‖ / 2)` for the whitened difference `δ` of their means.

```lean
Telescopic.isMaximal_langevinProposal.{u_1} {E : Type u_1} [NormedAddCommGroup E] [InnerProductSpace ℝ E] (h : E → E)
  [MeasurableSpace E] [BorelSpace E] [FiniteDimensional ℝ E] (B : E ≃L[ℝ] E) (hh : Measurable h) (p : E × E) :
  have γ :=
    (Telescopic.moved (Telescopic.reflectionNoise (Telescopic.whitened h B))
        (Telescopic.both (Telescopic.langevinProposal (↑B) h)))
      p;
  Telescopic.IsMaximal γ ∧
    γ {q | q.1 = q.2} =
      (2 : ENNReal) *
        (ProbabilityTheory.gaussianReal (0 : ℝ) (1 : NNReal)) (Set.Iic (-‖Telescopic.whitened h B p‖ / (2 : ℝ)))
```

Rests on: `Telescopic.moved`, `Telescopic.reflectionNoise`, `Telescopic.residual`, `Telescopic.meets`, `Telescopic.reflect`, `Telescopic.whitened`, `Telescopic.both`, `Telescopic.langevinProposal`, `Telescopic.IsMaximal`, `Telescopic.overlap`

## Telescopic.Kernels.Combine

### `Telescopic.mixture`
<!-- Telescopic.mixture | 8002215214225051176 | 5805418252498429732 -->

The mixture of the kernels `K (θ, ·)`: draw `θ` from `ν`, whatever the state, and move by
`K (θ, ·)`. The index `θ` can be the component of a finite mixture or the jittered step size of a
trajectory.

```lean
Telescopic.mixture.{u_1, u_2, u_5} {X : Type u_1} {Y : Type u_2} {Θ : Type u_5} [MeasurableSpace X] [MeasurableSpace Y]
  [MeasurableSpace Θ] (ν : MeasureTheory.Measure Θ) (K : ProbabilityTheory.Kernel (Θ × X) Y) :
  ProbabilityTheory.Kernel X Y :=
  K.comp ((ProbabilityTheory.Kernel.const X ν).prod ProbabilityTheory.Kernel.id)
```

### `Telescopic.isReversible_mixture`
<!-- Telescopic.isReversible_mixture | 3943720883265688299 | 15191364971406151297 -->

A mixture of kernels that are reversible with respect to `π` is reversible with respect to
`π`.

```lean
Telescopic.isReversible_mixture.{u_1, u_5} {X : Type u_1} {Θ : Type u_5} [MeasurableSpace X] [MeasurableSpace Θ]
  {ν : MeasureTheory.Measure Θ} [MeasureTheory.SFinite ν] {π : MeasureTheory.Measure X} [MeasureTheory.SFinite π]
  {K : ProbabilityTheory.Kernel (Θ × X) X} (h : ∀ (θ : Θ), (K.sectR θ).IsReversible π) :
  (Telescopic.mixture ν K).IsReversible π
```

Rests on: `Telescopic.mixture`

### `Telescopic.invariant_mixture`
<!-- Telescopic.invariant_mixture | 804364940619672435 | 3135351740200231564 -->

A mixture of kernels that leave `π` invariant leaves `π` invariant.

```lean
Telescopic.invariant_mixture.{u_1, u_5} {X : Type u_1} {Θ : Type u_5} [MeasurableSpace X] [MeasurableSpace Θ]
  {ν : MeasureTheory.Measure Θ} [MeasureTheory.IsProbabilityMeasure ν] {π : MeasureTheory.Measure X}
  [MeasureTheory.SFinite π] {K : ProbabilityTheory.Kernel (Θ × X) X} (h : ∀ (θ : Θ), (K.sectR θ).Invariant π) :
  (Telescopic.mixture ν K).Invariant π
```

Rests on: `Telescopic.mixture`

### `Telescopic.couples_mixture`
<!-- Telescopic.couples_mixture | 7887883829141969514 | 4500177303809596884 -->

The coupled mixture gives both chains the same `θ`. When each `Q (θ, ·)` couples `K (θ, ·)`,
each chain moves by the mixture.

```lean
Telescopic.couples_mixture.{u_1, u_2, u_5} {X : Type u_1} {Y : Type u_2} {Θ : Type u_5} [MeasurableSpace X]
  [MeasurableSpace Y] [MeasurableSpace Θ] {ν : MeasureTheory.Measure Θ} [MeasureTheory.SFinite ν]
  {K : ProbabilityTheory.Kernel (Θ × X) Y} {Q : ProbabilityTheory.Kernel (Θ × X × X) (Y × Y)}
  (h : ∀ (θ : Θ), Telescopic.Couples (K.sectR θ) (Q.sectR θ)) :
  Telescopic.Couples (Telescopic.mixture ν K) (Telescopic.mixture ν Q)
```

Rests on: `Telescopic.Couples`, `Telescopic.mixture`

### `Telescopic.faithful_mixture`
<!-- Telescopic.faithful_mixture | 17591005688581863420 | 9306896870925648932 -->

When every component keeps equal states equal, so does the mixture.

```lean
Telescopic.faithful_mixture.{u_1, u_2, u_5} {X : Type u_1} {Y : Type u_2} {Θ : Type u_5} [MeasurableSpace X]
  [MeasurableSpace Y] [MeasurableSpace Θ] [MeasurableEq Y] {ν : MeasureTheory.Measure Θ} [MeasureTheory.SFinite ν]
  {Q : ProbabilityTheory.Kernel (Θ × X × X) (Y × Y)} (h : ∀ (θ : Θ), Telescopic.Faithful (Q.sectR θ)) :
  Telescopic.Faithful (Telescopic.mixture ν Q)
```

Rests on: `Telescopic.Faithful`, `Telescopic.mixture`

### `Telescopic.redraw`
<!-- Telescopic.redraw | 1426733357495830609 | 13248658224984237121 -->

Redraw one block. The map `e` splits a state into the coordinates outside the block and the
block, and `c` gives the law of the block from the others.

```lean
Telescopic.redraw.{u_1, u_2, u_3} {X : Type u_1} {Y : Type u_2} {R : Type u_3} [MeasurableSpace X] [MeasurableSpace Y]
  [MeasurableSpace R] (e : X ≃ᵐ R × Y) (c : ProbabilityTheory.Kernel R Y) : ProbabilityTheory.Kernel X X :=
  Telescopic.moved (c.comap (fun x => (e x).1) ⋯) fun q => e.symm ((e q.1).1, q.2)
```

Rests on: `Telescopic.moved`

### `Telescopic.invariant_redraw`
<!-- Telescopic.invariant_redraw | 17133516512491779777 | 1183945732769387394 -->

Redrawing a block from its full conditional leaves the target invariant. The assumption says
that `c` is the full conditional: under `π`, the block given the other coordinates has the law
`c`.

```lean
Telescopic.invariant_redraw.{u_1, u_2, u_3} {X : Type u_1} {Y : Type u_2} {R : Type u_3} [MeasurableSpace X]
  [MeasurableSpace Y] [MeasurableSpace R] {π : MeasureTheory.Measure X} [MeasureTheory.SFinite π] (e : X ≃ᵐ R × Y)
  {c : ProbabilityTheory.Kernel R Y} [ProbabilityTheory.IsMarkovKernel c]
  (h : MeasureTheory.Measure.map (⇑e) π = (MeasureTheory.Measure.map (fun x => (e x).1) π).compProd c) :
  (Telescopic.redraw e c).Invariant π
```

Rests on: `Telescopic.redraw`, `Telescopic.moved`

### `Telescopic.exists_conditional`
<!-- Telescopic.exists_conditional | 1892913582 | 8305258769746593760 -->

Full conditionals exist for every finite target whose block takes values in a standard Borel
space, such as `ℝ^k`, so the assumption of `invariant_redraw` can be met.

```lean
Telescopic.exists_conditional.{u_1, u_2, u_3} {X : Type u_1} {Y : Type u_2} {R : Type u_3} [MeasurableSpace X]
  [MeasurableSpace Y] [MeasurableSpace R] {π : MeasureTheory.Measure X} [MeasureTheory.IsFiniteMeasure π]
  [StandardBorelSpace Y] [Nonempty Y] (e : X ≃ᵐ R × Y) :
  ∃ c,
    ProbabilityTheory.IsMarkovKernel c ∧
      MeasureTheory.Measure.map (⇑e) π = (MeasureTheory.Measure.map (fun x => (e x).1) π).compProd c
```

### `Telescopic.coupledRedraw`
<!-- Telescopic.coupledRedraw | 3808092948576262314 | 15820532565123207545 -->

The coupled redraw of a block: the two draws come from a coupling `Γ` of the conditionals.

```lean
Telescopic.coupledRedraw.{u_1, u_2, u_3} {X : Type u_1} {Y : Type u_2} {R : Type u_3} [MeasurableSpace X]
  [MeasurableSpace Y] [MeasurableSpace R] (e : X ≃ᵐ R × Y) (Γ : ProbabilityTheory.Kernel (R × R) (Y × Y)) :
  ProbabilityTheory.Kernel (X × X) (X × X) :=
  Telescopic.moved (Γ.comap (Prod.map (fun x => (e x).1) fun x => (e x).1) ⋯)
  (Telescopic.both fun q => e.symm ((e q.1).1, q.2))
```

Rests on: `Telescopic.moved`, `Telescopic.both`

### `Telescopic.couples_redraw`
<!-- Telescopic.couples_redraw | 5193749874013684343 | 7412779384937357253 -->

Each chain of a coupled redraw moves by the single redraw.

```lean
Telescopic.couples_redraw.{u_1, u_2, u_3} {X : Type u_1} {Y : Type u_2} {R : Type u_3} [MeasurableSpace X]
  [MeasurableSpace Y] [MeasurableSpace R] (e : X ≃ᵐ R × Y) {c : ProbabilityTheory.Kernel R Y}
  [ProbabilityTheory.IsSFiniteKernel c] {Γ : ProbabilityTheory.Kernel (R × R) (Y × Y)}
  [ProbabilityTheory.IsSFiniteKernel Γ] (h : Telescopic.Couples c Γ) :
  Telescopic.Couples (Telescopic.redraw e c) (Telescopic.coupledRedraw e Γ)
```

Rests on: `Telescopic.Couples`, `Telescopic.redraw`, `Telescopic.moved`, `Telescopic.coupledRedraw`, `Telescopic.both`

### `Telescopic.faithful_redraw`
<!-- Telescopic.faithful_redraw | 3112135233447540491 | 8461173693887918425 -->

When the coupling of the conditionals gives equal draws from equal coordinates, the coupled
redraw keeps equal states equal.

```lean
Telescopic.faithful_redraw.{u_1, u_2, u_3} {X : Type u_1} {Y : Type u_2} {R : Type u_3} [MeasurableSpace X]
  [MeasurableSpace Y] [MeasurableSpace R] [MeasurableEq X] (e : X ≃ᵐ R × Y)
  {Γ : ProbabilityTheory.Kernel (R × R) (Y × Y)} [ProbabilityTheory.IsSFiniteKernel Γ] (h : Telescopic.Faithful Γ) :
  Telescopic.Faithful (Telescopic.coupledRedraw e Γ)
```

Rests on: `Telescopic.Faithful`, `Telescopic.coupledRedraw`, `Telescopic.moved`, `Telescopic.both`

### `Telescopic.sweep`
<!-- Telescopic.sweep | 2186836258742465934 | 10825744741280440123 -->

Apply the kernels of a list in turn, the first one first.

```lean
Telescopic.sweep.{u_1} {X : Type u_1} [MeasurableSpace X] :
  List (ProbabilityTheory.Kernel X X) → ProbabilityTheory.Kernel X X
∀ {X : Type u_1} [inst : MeasurableSpace X], Telescopic.sweep [] = ProbabilityTheory.Kernel.id
∀ {X : Type u_1} [inst : MeasurableSpace X] (K : ProbabilityTheory.Kernel X X)
  (l : List (ProbabilityTheory.Kernel X X)), Telescopic.sweep (K :: l) = (Telescopic.sweep l).comp K
```

### `Telescopic.invariant_sweep`
<!-- Telescopic.invariant_sweep | 13884746073823272828 | 13487244609376076869 -->

A sweep of kernels that leave `π` invariant leaves `π` invariant.

```lean
Telescopic.invariant_sweep.{u_1} {X : Type u_1} [MeasurableSpace X] {π : MeasureTheory.Measure X}
  {l : List (ProbabilityTheory.Kernel X X)} (h : ∀ K ∈ l, K.Invariant π) : (Telescopic.sweep l).Invariant π
```

Rests on: `Telescopic.sweep`

### `Telescopic.couples_sweep`
<!-- Telescopic.couples_sweep | 4952029047919353778 | 18112106994744386930 -->

A sweep of coupled steps moves each chain by the sweep of the single steps.

```lean
Telescopic.couples_sweep.{u_1} {X : Type u_1} [MeasurableSpace X]
  {l : List (ProbabilityTheory.Kernel X X × ProbabilityTheory.Kernel (X × X) (X × X))}
  (h : ∀ K ∈ l, Telescopic.Couples K.1 K.2) :
  Telescopic.Couples (Telescopic.sweep (List.map Prod.fst l)) (Telescopic.sweep (List.map Prod.snd l))
```

Rests on: `Telescopic.Couples`, `Telescopic.sweep`

### `Telescopic.faithful_sweep`
<!-- Telescopic.faithful_sweep | 12961177358256504400 | 10960125405883635479 -->

A sweep of coupled steps that keep equal states equal does the same.

```lean
Telescopic.faithful_sweep.{u_1} {X : Type u_1} [MeasurableSpace X] [MeasurableEq X]
  {l : List (ProbabilityTheory.Kernel (X × X) (X × X))} (h : ∀ K ∈ l, Telescopic.Faithful K) :
  Telescopic.Faithful (Telescopic.sweep l)
```

Rests on: `Telescopic.Faithful`, `Telescopic.sweep`

### `Telescopic.pullback`
<!-- Telescopic.pullback | 950413373287692759 | 15407658564590694047 -->

Run the kernel `K` of the coordinates `u` on `x = T u`: map `x` to `u = S x`, move `u` by `K`,
and map back by `T`.

```lean
Telescopic.pullback.{u_1, u_4} {X : Type u_1} {U : Type u_4} [MeasurableSpace X] [MeasurableSpace U] (T : U → X)
  {S : X → U} (hS : Measurable S) (K : ProbabilityTheory.Kernel U U) : ProbabilityTheory.Kernel X X :=
  (K.comap S hS).map T
```

### `Telescopic.invariant_pullback`
<!-- Telescopic.invariant_pullback | 383174229501431652 | 8532847401298325133 -->

If `K` leaves the law `π'` of `u` invariant, then the kernel through the warp leaves the law of
`T u` invariant. The map `S` need only invert `T` on the image of `T`.

```lean
Telescopic.invariant_pullback.{u_1, u_4} {X : Type u_1} {U : Type u_4} [MeasurableSpace X] [MeasurableSpace U]
  {T : U → X} (hT : Measurable T) {S : X → U} (hS : Measurable S) (hST : Function.LeftInverse S T)
  {K : ProbabilityTheory.Kernel U U} {π' : MeasureTheory.Measure U} (h : K.Invariant π') :
  (Telescopic.pullback T hS K).Invariant (MeasureTheory.Measure.map T π')
```

Rests on: `Telescopic.pullback`

### `Telescopic.couples_pullback`
<!-- Telescopic.couples_pullback | 4808244163681265307 | 13563036009190182483 -->

A coupling of `K` becomes a coupling of the kernel through the warp.

```lean
Telescopic.couples_pullback.{u_1, u_4} {X : Type u_1} {U : Type u_4} [MeasurableSpace X] [MeasurableSpace U] {T : U → X}
  (hT : Measurable T) {S : X → U} (hS : Measurable S) {K : ProbabilityTheory.Kernel U U}
  {Q : ProbabilityTheory.Kernel (U × U) (U × U)} (h : Telescopic.Couples K Q) :
  Telescopic.Couples (Telescopic.pullback T hS K) (Telescopic.pullback (Prod.map T T) ⋯ Q)
```

Rests on: `Telescopic.Couples`, `Telescopic.pullback`

### `Telescopic.faithful_pullback`
<!-- Telescopic.faithful_pullback | 1549709730162182318 | 2915883652331142992 -->

When `Q` keeps equal states equal, so does the coupled kernel through the warp.

```lean
Telescopic.faithful_pullback.{u_1, u_4} {X : Type u_1} {U : Type u_4} [MeasurableSpace X] [MeasurableSpace U]
  [MeasurableEq X] {T : U → X} (hT : Measurable T) {S : X → U} (hS : Measurable S)
  {Q : ProbabilityTheory.Kernel (U × U) (U × U)} (h : Telescopic.Faithful Q) :
  Telescopic.Faithful (Telescopic.pullback (Prod.map T T) ⋯ Q)
```

Rests on: `Telescopic.Faithful`, `Telescopic.pullback`

### `Telescopic.pullback_meet`
<!-- Telescopic.pullback_meet | 6270971306808167468 | 5658408514762423670 -->

Two chains meet in `x` exactly when they meet in `u`, so the warp keeps the probability of a
meeting.

```lean
Telescopic.pullback_meet.{u_1, u_4} {X : Type u_1} {U : Type u_4} [MeasurableSpace X] [MeasurableSpace U]
  [MeasurableEq X] {T : U → X} (hT : Measurable T) {S : X → U} (hS : Measurable S) (hST : Function.LeftInverse S T)
  (Q : ProbabilityTheory.Kernel (U × U) (U × U)) (p : X × X) :
  ((Telescopic.pullback (Prod.map T T) ⋯ Q) p) {q | q.1 = q.2} = (Q (Prod.map S S p)) {q | q.1 = q.2}
```

Rests on: `Telescopic.pullback`

### `Telescopic.map_pullback_density`
<!-- Telescopic.map_pullback_density | 899426441 | 904850279993041523 -->

The density that the package gives the coordinates `u` is right. Let `T` be measurable and
one-to-one, with the derivative `T'` on a measurable set `D` that holds almost every point, and let
the density `f` be zero at almost every point outside `T(D)`. If `u` has the density `f(T u) |det
T'(u)|`, then `x = T u` has the density `f`. The set `D` leaves out the points where a warp has a
kink.

```lean
Telescopic.map_pullback_density.{u_6} {E : Type u_6} [NormedAddCommGroup E] [NormedSpace ℝ E] [FiniteDimensional ℝ E]
  [MeasurableSpace E] [BorelSpace E] {T : E → E} {T' : E → E →L[ℝ] E} (hTm : Measurable T) (hT : Function.Injective T)
  (μ : MeasureTheory.Measure E) [μ.IsAddHaarMeasure] {D : Set E} (hD : MeasurableSet D) (hD0 : μ Dᶜ = (0 : ENNReal))
  (hT' : ∀ u ∈ D, HasFDerivWithinAt T (T' u) D u) {f : E → ENNReal}
  (hsupp : ∀ᵐ (x : E) ∂μ, x ∉ T '' D → f x = (0 : ENNReal)) :
  MeasureTheory.Measure.map T (μ.withDensity fun u => f (T u) * ENNReal.ofReal |(T' u).det|) = μ.withDensity f
```

## Telescopic.Kernels.Hmc

### `Telescopic.family`
<!-- Telescopic.family | 17036024686642936809 | 15746621734475820152 -->

A countable family of kernels as one kernel that also reads the index.

```lean
Telescopic.family.{u_1, u_2, u_3} {ι : Type u_1} {X : Type u_2} {Y : Type u_3} [MeasurableSpace X] [MeasurableSpace Y]
  [Countable ι] [MeasurableSpace ι] [MeasurableSingletonClass ι] (K : ι → ProbabilityTheory.Kernel X Y) :
  ProbabilityTheory.Kernel (ι × X) Y :=
  { toFun := fun p => (K p.1) p.2, measurable' := ⋯ }
```

### `Telescopic.isReversible_family`
<!-- Telescopic.isReversible_family | 1061431181952343383 | 12994121437130322518 -->

A mixture with fixed weights of kernels that are reversible with respect to `π` is reversible
with respect to `π`.

```lean
Telescopic.isReversible_family.{u_1, u_2} {ι : Type u_1} {X : Type u_2} [MeasurableSpace X] [Countable ι]
  [MeasurableSpace ι] [MeasurableSingletonClass ι] {ν : MeasureTheory.Measure ι} [MeasureTheory.SFinite ν]
  {π : MeasureTheory.Measure X} [MeasureTheory.SFinite π] {K : ι → ProbabilityTheory.Kernel X X}
  (h : ∀ (i : ι), (K i).IsReversible π) : (Telescopic.mixture ν (Telescopic.family K)).IsReversible π
```

Rests on: `Telescopic.mixture`, `Telescopic.family`

### `Telescopic.couples_family`
<!-- Telescopic.couples_family | 5243933282734851607 | 5399195792167850224 -->

A mixture whose chains take the same component couples the mixture, when each component's
coupled step couples that component.

```lean
Telescopic.couples_family.{u_1, u_2, u_3} {ι : Type u_1} {X : Type u_2} {Y : Type u_3} [MeasurableSpace X]
  [MeasurableSpace Y] [Countable ι] [MeasurableSpace ι] [MeasurableSingletonClass ι] {ν : MeasureTheory.Measure ι}
  [MeasureTheory.SFinite ν] {K : ι → ProbabilityTheory.Kernel X Y} {Q : ι → ProbabilityTheory.Kernel (X × X) (Y × Y)}
  (h : ∀ (i : ι), Telescopic.Couples (K i) (Q i)) :
  Telescopic.Couples (Telescopic.mixture ν (Telescopic.family K)) (Telescopic.mixture ν (Telescopic.family Q))
```

Rests on: `Telescopic.Couples`, `Telescopic.mixture`, `Telescopic.family`

### `Telescopic.trajectoryMap`
<!-- Telescopic.trajectoryMap | 16471410011904228980 | 6299414328302532044 -->

The random numbers of a trajectory, `n = (p, u)`, applied at the step size `ε` and the position
`x` of the pair `(ε, x)`. The factor is `ε C` and the scaled gradient `ε g`, with `g = C^T ∇ log f`
in the package.

```lean
Telescopic.trajectoryMap.{u_1} {E : Type u_1} [NormedAddCommGroup E] [InnerProductSpace ℝ E] (C : E →L[ℝ] E) (g : E → E)
  (f : E → ENNReal) (n : ℕ) (q : (ℝ × E) × E × ↑unitInterval) : E :=
  Telescopic.settle (fun e => ((Telescopic.leap (q.1.1 • C) (q.1.1 • g))^[n] e).1)
  (Telescopic.leapRatio (q.1.1 • C) (q.1.1 • g) f n) (q.1.2, q.2)
```

Rests on: `Telescopic.settle`, `Telescopic.leap`, `Telescopic.leapRatio`

### `Telescopic.trajectories`
<!-- Telescopic.trajectories | 17161533476547990765 | 11929230072131986483 -->

The trajectory kernel as a kernel that also reads the step size.

```lean
Telescopic.trajectories.{u_1} {E : Type u_1} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]
  [MeasurableSpace E] (C : E →L[ℝ] E) (g : E → E) (f : E → ENNReal) (n : ℕ) : ProbabilityTheory.Kernel (ℝ × E) E :=
  Telescopic.moved
  ((ProbabilityTheory.Kernel.const (ℝ × E) (ProbabilityTheory.stdGaussian E)).prod
    (ProbabilityTheory.Kernel.const (ℝ × E) MeasureTheory.volume))
  (Telescopic.trajectoryMap C g f n)
```

Rests on: `Telescopic.moved`, `Telescopic.trajectoryMap`, `Telescopic.settle`, `Telescopic.leap`, `Telescopic.leapRatio`

### `Telescopic.coupledTrajectories`
<!-- Telescopic.coupledTrajectories | 7833118056854644773 | 7901110010847899192 -->

The coupled trajectories as a kernel that also reads the step size, which both chains share.

```lean
Telescopic.coupledTrajectories.{u_1} {E : Type u_1} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
  [FiniteDimensional ℝ E] [MeasurableSpace E] (C : E →L[ℝ] E) (g : E → E) (f : E → ENNReal) (n : ℕ) :
  ProbabilityTheory.Kernel (ℝ × E × E) (E × E) :=
  Telescopic.moved
  ((ProbabilityTheory.Kernel.const (ℝ × E × E) (ProbabilityTheory.stdGaussian E)).prod
    (ProbabilityTheory.Kernel.const (ℝ × E × E) MeasureTheory.volume))
  fun q =>
  (Telescopic.trajectoryMap C g f n ((q.1.1, q.1.2.1), q.2), Telescopic.trajectoryMap C g f n ((q.1.1, q.1.2.2), q.2))
```

Rests on: `Telescopic.moved`, `Telescopic.trajectoryMap`, `Telescopic.settle`, `Telescopic.leap`, `Telescopic.leapRatio`

### `Telescopic.hmc`
<!-- Telescopic.hmc | 8013169151018451682 | 13762512991913066368 -->

One step of `HMC`. Draw the component from `γ`, the law of a coin that gives `false` with the
probability of the random-walk step. On `true`, draw a step size from `ν` and run a
trajectory of `n` steps, and on `false` take the random walk with the factor `B`.

```lean
Telescopic.hmc.{u_1} {E : Type u_1} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]
  [MeasurableSpace E] (C : E →L[ℝ] E) (g : E → E) (f : E → ENNReal) (n : ℕ) (B : E →L[ℝ] E)
  (ν : MeasureTheory.Measure ℝ) (γ : MeasureTheory.Measure Bool) : ProbabilityTheory.Kernel E E :=
  Telescopic.mixture γ
  (Telescopic.family fun b =>
    bif b then Telescopic.mixture ν (Telescopic.trajectories C g f n) else Telescopic.randomWalk B f)
```

Rests on: `Telescopic.mixture`, `Telescopic.family`, `Telescopic.trajectories`, `Telescopic.moved`, `Telescopic.trajectoryMap`, `Telescopic.settle`, `Telescopic.leap`, `Telescopic.leapRatio`, `Telescopic.randomWalk`, `Telescopic.metropolis`

### `Telescopic.coupledHmc`
<!-- Telescopic.coupledHmc | 14414279241582050071 | 10721856193044220789 -->

The coupled step of `HMC`. The two chains take the same component. A trajectory shares the step
size, the momentum and the uniform of acceptance. The random walk uses the reflection coupling, and
one uniform.

```lean
Telescopic.coupledHmc.{u_1} {E : Type u_1} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]
  [MeasurableSpace E] (C : E →L[ℝ] E) (g : E → E) (f : E → ENNReal) (n : ℕ) (B : E ≃L[ℝ] E)
  (ν : MeasureTheory.Measure ℝ) (γ : MeasureTheory.Measure Bool) : ProbabilityTheory.Kernel (E × E) (E × E) :=
  Telescopic.mixture γ
  (Telescopic.family fun b =>
    bif b then Telescopic.mixture ν (Telescopic.coupledTrajectories C g f n)
    else Telescopic.coupledLangevin (0 : E → E) B f)
```

Rests on: `Telescopic.mixture`, `Telescopic.family`, `Telescopic.coupledTrajectories`, `Telescopic.moved`, `Telescopic.trajectoryMap`, `Telescopic.settle`, `Telescopic.leap`, `Telescopic.leapRatio`, `Telescopic.coupledLangevin`, `Telescopic.coupledMetropolis`, `Telescopic.sharedUniform`, `Telescopic.both`, `Telescopic.reflectionNoise`, `Telescopic.residual`, `Telescopic.meets`, `Telescopic.reflect`, `Telescopic.whitened`, `Telescopic.langevinProposal`, `Telescopic.langevinRatio`

### `Telescopic.isReversible_hmc`
<!-- Telescopic.isReversible_hmc | 3377833378967292974 | 1370234233575178955 -->

`HMC` is reversible with respect to the target of density `f`, for every law of the step size
that does not depend on the state, every number of leapfrog steps and every measurable `g`.

```lean
Telescopic.isReversible_hmc.{u_1} {E : Type u_1} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]
  [MeasurableSpace E] [BorelSpace E] (C : E →L[ℝ] E) (g : E → E) {f : E → ENNReal} (n : ℕ) (hf : Measurable f)
  (hg : Measurable g) (hf' : ∀ (x : E), f x ≠ ⊤) (B : E →L[ℝ] E) (ν : MeasureTheory.Measure ℝ) [MeasureTheory.SFinite ν]
  (γ : MeasureTheory.Measure Bool) [MeasureTheory.SFinite γ] :
  (Telescopic.hmc C g f n B ν γ).IsReversible (MeasureTheory.volume.withDensity f)
```

Rests on: `Telescopic.hmc`, `Telescopic.mixture`, `Telescopic.family`, `Telescopic.trajectories`, `Telescopic.moved`, `Telescopic.trajectoryMap`, `Telescopic.settle`, `Telescopic.leap`, `Telescopic.leapRatio`, `Telescopic.randomWalk`, `Telescopic.metropolis`

### `Telescopic.invariant_hmc`
<!-- Telescopic.invariant_hmc | 8818503366484300825 | 12155690202920703540 -->

A step of `HMC` leaves the target of density `f` invariant.

```lean
Telescopic.invariant_hmc.{u_1} {E : Type u_1} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]
  [MeasurableSpace E] [BorelSpace E] (C : E →L[ℝ] E) (g : E → E) {f : E → ENNReal} (n : ℕ) (hf : Measurable f)
  (hg : Measurable g) (hf' : ∀ (x : E), f x ≠ ⊤) (B : E →L[ℝ] E) (ν : MeasureTheory.Measure ℝ)
  [MeasureTheory.IsProbabilityMeasure ν] (γ : MeasureTheory.Measure Bool) [MeasureTheory.IsProbabilityMeasure γ] :
  (Telescopic.hmc C g f n B ν γ).Invariant (MeasureTheory.volume.withDensity f)
```

Rests on: `Telescopic.hmc`, `Telescopic.mixture`, `Telescopic.family`, `Telescopic.trajectories`, `Telescopic.moved`, `Telescopic.trajectoryMap`, `Telescopic.settle`, `Telescopic.leap`, `Telescopic.leapRatio`, `Telescopic.randomWalk`, `Telescopic.metropolis`

### `Telescopic.couples_hmc`
<!-- Telescopic.couples_hmc | 3058880649153826102 | 13881270664506534170 -->

Each chain of the coupled step of `HMC` moves by the single step. The factor `B` of the random
walk is invertible.

```lean
Telescopic.couples_hmc.{u_1} {E : Type u_1} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]
  [MeasurableSpace E] [BorelSpace E] (C : E →L[ℝ] E) (g : E → E) {f : E → ENNReal} (n : ℕ) (hf : Measurable f)
  (hg : Measurable g) (B : E ≃L[ℝ] E) (ν : MeasureTheory.Measure ℝ) [MeasureTheory.SFinite ν]
  (γ : MeasureTheory.Measure Bool) [MeasureTheory.SFinite γ] :
  Telescopic.Couples (Telescopic.hmc C g f n (↑B) ν γ) (Telescopic.coupledHmc C g f n B ν γ)
```

Rests on: `Telescopic.Couples`, `Telescopic.hmc`, `Telescopic.mixture`, `Telescopic.family`, `Telescopic.trajectories`, `Telescopic.moved`, `Telescopic.trajectoryMap`, `Telescopic.settle`, `Telescopic.leap`, `Telescopic.leapRatio`, `Telescopic.randomWalk`, `Telescopic.metropolis`, `Telescopic.coupledHmc`, `Telescopic.coupledTrajectories`, `Telescopic.coupledLangevin`, `Telescopic.coupledMetropolis`, `Telescopic.sharedUniform`, `Telescopic.both`, `Telescopic.reflectionNoise`, `Telescopic.residual`, `Telescopic.meets`, `Telescopic.reflect`, `Telescopic.whitened`, `Telescopic.langevinProposal`, `Telescopic.langevinRatio`

### `Telescopic.faithful_hmc`
<!-- Telescopic.faithful_hmc | 9444775584782156415 | 378815017781692189 -->

The coupled step of `HMC` keeps equal states equal.

```lean
Telescopic.faithful_hmc.{u_1} {E : Type u_1} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]
  [MeasurableSpace E] [BorelSpace E] (C : E →L[ℝ] E) (g : E → E) {f : E → ENNReal} (n : ℕ) (hf : Measurable f)
  (hg : Measurable g) (B : E ≃L[ℝ] E) (ν : MeasureTheory.Measure ℝ) [MeasureTheory.SFinite ν]
  (γ : MeasureTheory.Measure Bool) [MeasureTheory.SFinite γ] : Telescopic.Faithful (Telescopic.coupledHmc C g f n B ν γ)
```

Rests on: `Telescopic.Faithful`, `Telescopic.coupledHmc`, `Telescopic.mixture`, `Telescopic.family`, `Telescopic.coupledTrajectories`, `Telescopic.moved`, `Telescopic.trajectoryMap`, `Telescopic.settle`, `Telescopic.leap`, `Telescopic.leapRatio`, `Telescopic.coupledLangevin`, `Telescopic.coupledMetropolis`, `Telescopic.sharedUniform`, `Telescopic.both`, `Telescopic.reflectionNoise`, `Telescopic.residual`, `Telescopic.meets`, `Telescopic.reflect`, `Telescopic.whitened`, `Telescopic.langevinProposal`, `Telescopic.langevinRatio`

## Telescopic.Kernels.Share

### `Telescopic.map_withDensity_ratio`
<!-- Telescopic.map_withDensity_ratio | 972972932 | 8021254179659759629 -->

The target in the coordinates of a transport map. If `T` takes the reference law `ν` to the law
of density `g`, which is nowhere 0 or infinite, then it takes the law of density `p (T u) / g (T u)`
with respect to `ν` to the target of density `p`.

```lean
Telescopic.map_withDensity_ratio.{u_1, u_2} {X : Type u_1} {U : Type u_2} [MeasurableSpace X] [MeasurableSpace U]
  {lam : MeasureTheory.Measure X} {ν : MeasureTheory.Measure U} {T : U → X} (hT : Measurable T) {g p : X → ENNReal}
  (hg : Measurable g) (hp : Measurable p) (hg0 : ∀ (x : X), g x ≠ (0 : ENNReal)) (hg' : ∀ (x : X), g x ≠ ⊤)
  (h : MeasureTheory.Measure.map T ν = lam.withDensity g) :
  MeasureTheory.Measure.map T (ν.withDensity fun u => p (T u) / g (T u)) = lam.withDensity p
```

### `Telescopic.measure_share_le`
<!-- Telescopic.measure_share_le | 3289409933 | 12073068227054149056 -->

The target has a mass of at most `s` where a share `s` of the density `t` exceeds the target's
own density `p`.

```lean
Telescopic.measure_share_le.{u_1} {X : Type u_1} [MeasurableSpace X] {lam : MeasureTheory.Measure X} {p t : X → ENNReal}
  (hp : Measurable p) (ht : Measurable t) (ht1 : ∫⁻ (x : X), t x ∂lam ≤ (1 : ENNReal)) (s : ENNReal) :
  (lam.withDensity p) {x | p x ≤ s * t x} ≤ s
```

### `Telescopic.measure_reach_share_le`
<!-- Telescopic.measure_reach_share_le | 1442265671 | 3484077613338120930 -->

A run of `N` states that each have the law of the target, dependent or not, reaches the region
where the share exceeds the target with probability at most `N s`.

```lean
Telescopic.measure_reach_share_le.{u_1, u_3} {X : Type u_1} [MeasurableSpace X] {lam : MeasureTheory.Measure X}
  {Ω : Type u_3} [MeasurableSpace Ω] {μ : MeasureTheory.Measure Ω} {p t : X → ENNReal} (hp : Measurable p)
  (ht : Measurable t) (ht1 : ∫⁻ (x : X), t x ∂lam ≤ (1 : ENNReal)) (s : ENNReal) {N : ℕ} {Z : ℕ → Ω → X}
  (hZ : ∀ i < N, Measurable (Z i)) (hlaw : ∀ i < N, MeasureTheory.Measure.map (Z i) μ = lam.withDensity p) :
  μ {ω | ∃ i < N, p (Z i ω) ≤ s * t (Z i ω)} ≤ ↑N * s
```

## Telescopic.Kernels.Estimate

### `Telescopic.estimate_of_invariant`
<!-- Telescopic.estimate_of_invariant | 3379059379800361075 | 10928406394793721346 -->

A kernel `P` that leaves the target `π` invariant, with a coupled step `Q` whose chains each
move by `P`, gives an estimate with a finite `q`-th moment and the mean of `h` under `π`, for every
lag `L ≥ 1` and every nonempty set `S` of averaged times. The conditions left are on the start, the
test function and the meeting time. The two chains start independently from `π₀`, which is at most a
finite `B` times `π`, `h` has `p > q ≥ 1` moments under `π`, and the meeting time of two chains
started independently from `π` and coupled without a lag has the moment of order `κ`, with `κ (1 / q
- 1 / p) > 1`.

```lean
Telescopic.estimate_of_invariant.{u_1, u_2, u_3, u_4} {X : Type u_1} {F : Type u_2} {Ω : Type u_3} {Ω' : Type u_4}
  [MeasurableSpace X] [NormedAddCommGroup F] [NormedSpace ℝ F] [MeasurableSpace Ω] [MeasurableSpace Ω']
  {π₀ π : MeasureTheory.Measure X} [MeasureTheory.IsProbabilityMeasure π₀] [MeasureTheory.IsProbabilityMeasure π]
  {L : ℕ} {μ : MeasureTheory.Measure Ω} {W : ℕ → Ω → X × X} {μ' : MeasureTheory.Measure Ω'} {W' : ℕ → Ω' → X × X}
  [MeasurableEq X] {P : ProbabilityTheory.Kernel X X} [ProbabilityTheory.IsMarkovKernel P]
  {Q : ProbabilityTheory.Kernel (X × X) (X × X)} (hP : P.Invariant π) (hQ : Telescopic.Couples P Q)
  (hW : Telescopic.IsReplicate P Q π₀ L μ W) (hind : MeasureTheory.Measure.map (W (0 : ℕ)) μ = π₀.prod π₀)
  (hW' : Telescopic.IsReplicate P Q π (0 : ℕ) μ' W') (hind' : MeasureTheory.Measure.map (W' (0 : ℕ)) μ' = π.prod π)
  {B : ENNReal} (hBtop : B ≠ ⊤) (hB : π₀ ≤ B • π) (hL : (1 : ℕ) ≤ L) {S : Finset ℕ} (hS : S.Nonempty) {h : X → F}
  {p q : ENNReal} (hq : (1 : ENNReal) ≤ q) (hqp : q < p) (hh : MeasureTheory.MemLp h p π) {κ : ℝ}
  (hκ : (1 : ℝ) < κ * ((1 : ℝ) / q.toReal - (1 : ℝ) / p.toReal))
  (hmoment : ∫⁻ (ω : Ω'), ↑(Telescopic.meetingTime (0 : ℕ) W' ω) ^ κ ∂μ' ≠ ⊤) :
  MeasureTheory.MemLp (Telescopic.replicateEstimate S L W h) q μ ∧
    ∫ (ω : Ω), Telescopic.replicateEstimate S L W h ω ∂μ = ∫ (x : X), h x ∂π
```

Rests on: `Telescopic.Couples`, `Telescopic.IsReplicate`, `Telescopic.laneStep`, `Telescopic.meetingTime`, `Telescopic.replicateEstimate`, `Telescopic.estimate`, `Telescopic.lagCount`, `Telescopic.lagDiff`, `Telescopic.pathX`, `Telescopic.pathY`

### `Telescopic.langevin_const_mul`
<!-- Telescopic.langevin_const_mul | 10775853816780356596 | 3891202471007324200 -->

The Langevin kernel does not depend on the constant that normalizes the target density, so the
next result covers a density that is known up to a constant.

```lean
Telescopic.langevin_const_mul.{u_5} {E : Type u_5} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
  [FiniteDimensional ℝ E] [MeasurableSpace E] (B : E →L[ℝ] E) (g : E → E) (f : E → ENNReal) {c : ENNReal}
  (hc : c ≠ (0 : ENNReal)) (hc' : c ≠ ⊤) : (Telescopic.langevin B g fun x => c * f x) = Telescopic.langevin B g f
```

Rests on: `Telescopic.langevin`, `Telescopic.metropolis`, `Telescopic.moved`, `Telescopic.settle`, `Telescopic.langevinProposal`, `Telescopic.langevinRatio`

### `Telescopic.estimate_langevin`
<!-- Telescopic.estimate_langevin | 12521232324508468211 | 15623633659845662660 -->

One replicate of the coupled Langevin step with a normalized target density `f` gives an
estimate with a finite `q`-th moment and the mean of `h` under the target. This covers MALA, tamed
MALA and the random walk, for every measurable `g` and every invertible `B`, under the same
conditions on the run.

```lean
Telescopic.estimate_langevin.{u_2, u_3, u_4, u_5} {F : Type u_2} {Ω : Type u_3} {Ω' : Type u_4} [NormedAddCommGroup F]
  [NormedSpace ℝ F] [MeasurableSpace Ω] [MeasurableSpace Ω'] {L : ℕ} {μ : MeasureTheory.Measure Ω}
  {μ' : MeasureTheory.Measure Ω'} {E : Type u_5} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]
  [MeasurableSpace E] [BorelSpace E] (B : E ≃L[ℝ] E) (g : E → E) {f : E → ENNReal} (hf : Measurable f)
  (hf' : ∀ (x : E), f x ≠ ⊤) (hg : Measurable g)
  [MeasureTheory.IsProbabilityMeasure (MeasureTheory.volume.withDensity f)] {π₀ : MeasureTheory.Measure E}
  [MeasureTheory.IsProbabilityMeasure π₀] {W : ℕ → Ω → E × E} {W' : ℕ → Ω' → E × E}
  (hW : Telescopic.IsReplicate (Telescopic.langevin (↑B) g f) (Telescopic.coupledLangevin g B f) π₀ L μ W)
  (hind : MeasureTheory.Measure.map (W (0 : ℕ)) μ = π₀.prod π₀)
  (hW' :
    Telescopic.IsReplicate (Telescopic.langevin (↑B) g f) (Telescopic.coupledLangevin g B f)
      (MeasureTheory.volume.withDensity f) (0 : ℕ) μ' W')
  (hind' :
    MeasureTheory.Measure.map (W' (0 : ℕ)) μ' =
      (MeasureTheory.volume.withDensity f).prod (MeasureTheory.volume.withDensity f))
  {c : ENNReal} (hc : c ≠ ⊤) (hπ₀ : π₀ ≤ c • MeasureTheory.volume.withDensity f) (hL : (1 : ℕ) ≤ L) {S : Finset ℕ}
  (hS : S.Nonempty) {h : E → F} {p q : ENNReal} (hq : (1 : ENNReal) ≤ q) (hqp : q < p)
  (hh : MeasureTheory.MemLp h p (MeasureTheory.volume.withDensity f)) {κ : ℝ}
  (hκ : (1 : ℝ) < κ * ((1 : ℝ) / q.toReal - (1 : ℝ) / p.toReal))
  (hmoment : ∫⁻ (ω : Ω'), ↑(Telescopic.meetingTime (0 : ℕ) W' ω) ^ κ ∂μ' ≠ ⊤) :
  MeasureTheory.MemLp (Telescopic.replicateEstimate S L W h) q μ ∧
    ∫ (ω : Ω), Telescopic.replicateEstimate S L W h ω ∂μ = ∫ (x : E), h x ∂MeasureTheory.volume.withDensity f
```

Rests on: `Telescopic.IsReplicate`, `Telescopic.laneStep`, `Telescopic.langevin`, `Telescopic.metropolis`, `Telescopic.moved`, `Telescopic.settle`, `Telescopic.langevinProposal`, `Telescopic.langevinRatio`, `Telescopic.coupledLangevin`, `Telescopic.coupledMetropolis`, `Telescopic.sharedUniform`, `Telescopic.both`, `Telescopic.reflectionNoise`, `Telescopic.residual`, `Telescopic.meets`, `Telescopic.reflect`, `Telescopic.whitened`, `Telescopic.meetingTime`, `Telescopic.replicateEstimate`, `Telescopic.estimate`, `Telescopic.lagCount`, `Telescopic.lagDiff`, `Telescopic.pathX`, `Telescopic.pathY`

## Telescopic.Kernels.Example

### `Telescopic.Example.isReversible_mala_gaussian`
<!-- Telescopic.Example.isReversible_mala_gaussian | 620423303697826386 | 18435651380535780715 -->

MALA on the standard Gaussian, whose gradient `∇ log f` is `-x`, with the step size `ε`. It is
reversible with respect to the Gaussian.

```lean
Telescopic.Example.isReversible_mala_gaussian.{u_1} {E : Type u_1} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
  [FiniteDimensional ℝ E] [MeasurableSpace E] [BorelSpace E] (ε : ℝ) :
  (Telescopic.langevin (ε • ContinuousLinearMap.id ℝ E) (fun x => -(ε • x)) fun x =>
        ↑(Telescopic.gaussianWeight x)).IsReversible
    (ProbabilityTheory.stdGaussian E)
```

Rests on: `Telescopic.langevin`, `Telescopic.metropolis`, `Telescopic.moved`, `Telescopic.settle`, `Telescopic.langevinProposal`, `Telescopic.langevinRatio`, `Telescopic.gaussianWeight`

### `Telescopic.Example.invariant_hmc_wrong_gradient`
<!-- Telescopic.Example.invariant_hmc_wrong_gradient | 2182049693350167205 | 13807198178308880348 -->

HMC with a gradient of the wrong sign leaves the standard Gaussian invariant too. The random
step size here is uniform on `[0, 1]`, a trajectory has three leapfrog steps, and every other step
on average is a random walk.

```lean
Telescopic.Example.invariant_hmc_wrong_gradient.{u_1} {E : Type u_1} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
  [FiniteDimensional ℝ E] [MeasurableSpace E] [BorelSpace E] :
  (Telescopic.hmc (ContinuousLinearMap.id ℝ E) (fun x => x) (fun x => ↑(Telescopic.gaussianWeight x)) (3 : ℕ)
        (ContinuousLinearMap.id ℝ E) (MeasureTheory.volume.restrict (Set.Icc (0 : ℝ) (1 : ℝ)))
        ((2 : ENNReal)⁻¹ • MeasureTheory.Measure.count)).Invariant
    (ProbabilityTheory.stdGaussian E)
```

Rests on: `Telescopic.hmc`, `Telescopic.mixture`, `Telescopic.family`, `Telescopic.trajectories`, `Telescopic.moved`, `Telescopic.trajectoryMap`, `Telescopic.settle`, `Telescopic.leap`, `Telescopic.leapRatio`, `Telescopic.randomWalk`, `Telescopic.metropolis`, `Telescopic.gaussianWeight`

### `Telescopic.Example.exists_estimate_independence`
<!-- Telescopic.Example.exists_estimate_independence | 3339457527380287184 | 3705973178101230497 -->

**The conditions of `estimate_of_invariant` hold together.** The kernel proposes from the target
`π` itself and accepts, and the two chains share the proposal. A replicate exists from every start
`π₀` that is at most a finite multiple of `π`, and its estimate has a finite second moment and the
mean of `h` under `π`. This holds for every bounded measurable `h`, every lag `L ≥ 1` and every
nonempty set `S` of averaged times.

```lean
Telescopic.Example.exists_estimate_independence.{u_2} {X : Type u_2} [MeasurableSpace X] [MeasurableEq X]
  {π₀ π : MeasureTheory.Measure X} [MeasureTheory.IsProbabilityMeasure π₀] [MeasureTheory.IsProbabilityMeasure π]
  {B : ENNReal} (hB : B ≠ ⊤) (hπ₀ : π₀ ≤ B • π) {h : X → ℝ} (hh : Measurable h) {C : ℝ} (hC : ∀ (x : X), ‖h x‖ ≤ C)
  {L : ℕ} (hL : (1 : ℕ) ≤ L) {S : Finset ℕ} (hS : S.Nonempty) :
  ∃ μ,
    (Telescopic.IsReplicate (Telescopic.independence π fun x => (1 : ENNReal))
        (Telescopic.sharedIndependence π fun x => (1 : ENNReal)) π₀ L μ fun t ω => ω t) ∧
      MeasureTheory.MemLp (Telescopic.replicateEstimate S L (fun t ω => ω t) h) (2 : ENNReal) μ ∧
        ∫ (ω : ℕ → X × X), Telescopic.replicateEstimate S L (fun t ω => ω t) h ω ∂μ = ∫ (x : X), h x ∂π
```

Rests on: `Telescopic.IsReplicate`, `Telescopic.laneStep`, `Telescopic.independence`, `Telescopic.metropolis`, `Telescopic.moved`, `Telescopic.settle`, `Telescopic.sharedIndependence`, `Telescopic.coupledMetropolis`, `Telescopic.sharedUniform`, `Telescopic.both`, `Telescopic.common`, `Telescopic.replicateEstimate`, `Telescopic.estimate`, `Telescopic.lagCount`, `Telescopic.lagDiff`, `Telescopic.meetingTime`, `Telescopic.pathX`, `Telescopic.pathY`

## Telescopic.Meeting.Floor

### `Telescopic.div_le_sharedIndependence`
<!-- Telescopic.div_le_sharedIndependence | 1378750601392603307 | 11194711054628799217 -->

**Bounded importance weights.** Let the independence kernel propose from `ν` and accept with the
ratio of the weights `w` at the proposal and at the state, and let `w ≤ M`. From any two states, one
coupled step with a shared proposal and a shared uniform makes the chains equal with probability at
least the mean of `w` under `ν` divided by `M`. For weights that are normalized to have mean 1, this
is `1 / M`.

```lean
Telescopic.div_le_sharedIndependence.{u_1} {X : Type u_1} [MeasurableSpace X] [MeasurableEq X]
  {ν : MeasureTheory.Measure X} [MeasureTheory.IsProbabilityMeasure ν] {w : X → ENNReal} (hw : Measurable w)
  {M : ENNReal} (hM : ∀ (x : X), w x ≤ M) (x y : X) :
  (∫⁻ (v : X), w v ∂ν) / M ≤ ((Telescopic.sharedIndependence ν fun e => w e.2 / w e.1) (x, y)) {p | p.1 = p.2}
```

Rests on: `Telescopic.sharedIndependence`, `Telescopic.coupledMetropolis`, `Telescopic.moved`, `Telescopic.sharedUniform`, `Telescopic.both`, `Telescopic.settle`, `Telescopic.common`

### `Telescopic.independence_tail_le`
<!-- Telescopic.independence_tail_le | 5812890958990965796 | 4831525897055060549 -->

**Bounded weights give a geometric tail.** For an independence kernel with weights at most `M`
and chains that share the proposal and the uniform, a pair has not met `n` steps after the lag with
probability at most `(1 - m / M) ^ n`, where `m` is the mean of the weights under the proposal.

```lean
Telescopic.independence_tail_le.{u_1, u_3} {X : Type u_1} {Ω : Type u_3} [MeasurableSpace X] [MeasurableEq X]
  [MeasurableSpace Ω] {ν : MeasureTheory.Measure X} [MeasureTheory.IsProbabilityMeasure ν] {w : X → ENNReal}
  (hw : Measurable w) {M : ENNReal} (hM : ∀ (x : X), w x ≤ M) {π₀ : MeasureTheory.Measure X}
  [MeasureTheory.IsProbabilityMeasure π₀] {L : ℕ} {μ : MeasureTheory.Measure Ω} {W : ℕ → Ω → X × X}
  (hW :
    Telescopic.IsReplicate (Telescopic.independence ν fun e => w e.2 / w e.1)
      (Telescopic.sharedIndependence ν fun e => w e.2 / w e.1) π₀ L μ W)
  (n : ℕ) : μ {ω | ↑(n + L) < Telescopic.meetingTime L W ω} ≤ ((1 : ENNReal) - (∫⁻ (v : X), w v ∂ν) / M) ^ n
```

Rests on: `Telescopic.IsReplicate`, `Telescopic.laneStep`, `Telescopic.independence`, `Telescopic.metropolis`, `Telescopic.moved`, `Telescopic.settle`, `Telescopic.sharedIndependence`, `Telescopic.coupledMetropolis`, `Telescopic.sharedUniform`, `Telescopic.both`, `Telescopic.common`, `Telescopic.meetingTime`

### `Telescopic.mul_le_mixture`
<!-- Telescopic.mul_le_mixture | 14616186058082000867 | 12850890111279357302 -->

**A mixture keeps the least probability of its parts.** Let a mixture draw the kernel `θ` from
`ρ`, the same for both chains. If the coupled steps of the kernels in `T` make two states `p` equal
with probability at least `ε`, the coupled step of the mixture does so with probability at least `ρ
T * ε`, whatever the other kernels do.

```lean
Telescopic.mul_le_mixture.{u_1, u_2} {X : Type u_1} {Θ : Type u_2} [MeasurableSpace X] [MeasurableEq X]
  [MeasurableSpace Θ] {ρ : MeasureTheory.Measure Θ} [MeasureTheory.SFinite ρ]
  (K : ProbabilityTheory.Kernel (Θ × X × X) (X × X)) {T : Set Θ} {ε : ENNReal} {p : X × X}
  (hε : ∀ θ ∈ T, ε ≤ (K (θ, p)) {z | z.1 = z.2}) (hT : MeasurableSet T) :
  ρ T * ε ≤ ((Telescopic.mixture ρ K) p) {z | z.1 = z.2}
```

Rests on: `Telescopic.mixture`

## Telescopic.Meeting.Limits

### `Telescopic.IsReplicate.lintegral_stay_pow_le`
<!-- Telescopic.IsReplicate.lintegral_stay_pow_le | 8910470201434489061 | 3521841140819472202 -->

**Chains that stay put meet slowly.** Let `P` move to any given point other than the current one
with probability 0, as a Metropolis kernel does whose proposals have a density, and let the two
chains start independently from `π₀`, which gives no mass to single points. Under every coupling, a
pair has not met `n` steps after the lag with probability at least the mean of `P(x, {x}) ^ n`, the
probability that a chain at `x` stays there for `n` steps, over the law of the first chain at the
lag.

```lean
Telescopic.IsReplicate.lintegral_stay_pow_le.{u_1, u_2} {E : Type u_1} {Ω : Type u_2} [MeasurableSpace E]
  [MeasurableEq E] [MeasurableSpace Ω] {P : ProbabilityTheory.Kernel E E} {Q : ProbabilityTheory.Kernel (E × E) (E × E)}
  {π₀ : MeasureTheory.Measure E} {L : ℕ} {μ : MeasureTheory.Measure Ω} {W : ℕ → Ω → E × E}
  [ProbabilityTheory.IsMarkovKernel P] [ProbabilityTheory.IsMarkovKernel Q] [MeasureTheory.IsProbabilityMeasure π₀]
  [MeasureTheory.NullSingletonClass π₀] (hQ : Telescopic.IsCoupling P Q) (hW : Telescopic.IsReplicate P Q π₀ L μ W)
  (hind : MeasureTheory.Measure.map (W (0 : ℕ)) μ = π₀.prod π₀) (hP : ∀ (x y : E), x ≠ y → (P x) {y} = (0 : ENNReal))
  (n : ℕ) : ∫⁻ (x : E), (P x) {x} ^ n ∂Telescopic.chainLaw π₀ P L ≤ μ {ω | ↑(n + L) < Telescopic.meetingTime L W ω}
```

Rests on: `Telescopic.IsCoupling`, `Telescopic.IsReplicate`, `Telescopic.laneStep`, `Telescopic.chainLaw`, `Telescopic.meetingTime`

### `Telescopic.IsReplicate.two_mul_le_of_crossing`
<!-- Telescopic.IsReplicate.two_mul_le_of_crossing | 4157688726587227600 | 11514003346157102910 -->

**Chains in different regions meet slowly.** Let `P` leave `π` invariant, let the two chains
start independently from `π₀`, which is at most `B` times `π`, and let `φ` be the probability that a
chain in its stationary law `π` is in the region `A` and steps outside it. Under every coupling and
for every `n`,

`2 π₀(A) π₀(Aᶜ) ≤ ℙ(τ > n + L) + 2 B φ (2 n + L)`.

The bound says something when `B φ (2 n + L)` is less than `π₀(A) π₀(Aᶜ)`, so when chains seldom
cross and the start gives mass to both regions.

```lean
Telescopic.IsReplicate.two_mul_le_of_crossing.{u_1, u_2} {E : Type u_1} {Ω : Type u_2} [MeasurableSpace E]
  [MeasurableEq E] [MeasurableSpace Ω] {P : ProbabilityTheory.Kernel E E} {Q : ProbabilityTheory.Kernel (E × E) (E × E)}
  {π₀ π : MeasureTheory.Measure E} {L : ℕ} {μ : MeasureTheory.Measure Ω} {W : ℕ → Ω → E × E}
  [ProbabilityTheory.IsMarkovKernel P] [ProbabilityTheory.IsMarkovKernel Q] [MeasureTheory.IsProbabilityMeasure π₀]
  (hQ : Telescopic.IsCoupling P Q) (hW : Telescopic.IsReplicate P Q π₀ L μ W)
  (hind : MeasureTheory.Measure.map (W (0 : ℕ)) μ = π₀.prod π₀) [MeasureTheory.IsFiniteMeasure π] (hπ : P.Invariant π)
  {B : ENNReal} (hB : π₀ ≤ B • π) {A : Set E} (hA : MeasurableSet A) (n : ℕ) :
  (2 : ENNReal) * π₀ A * π₀ Aᶜ ≤
    μ {ω | ↑(n + L) < Telescopic.meetingTime L W ω} +
      ((2 : ENNReal) * B * ∫⁻ (x : E) in A, (P x) Aᶜ ∂π) * ((2 : ENNReal) * ↑n + ↑L)
```

Rests on: `Telescopic.IsCoupling`, `Telescopic.IsReplicate`, `Telescopic.laneStep`, `Telescopic.meetingTime`

### `Telescopic.one_sub_le_independence`
<!-- Telescopic.one_sub_le_independence | 7508754455100040061 | 11899645928847386966 -->

**Rejection at a large weight.** An independence kernel that proposes from `ν` and accepts with
the ratio of the weights `w` stays at the state `x` with probability at least `max(0, 1 - m / w x)`,
where `m` is the mean of `w` under `ν`.

```lean
Telescopic.one_sub_le_independence.{u_1} {E : Type u_1} [MeasurableSpace E] [MeasurableEq E]
  {ν : MeasureTheory.Measure E} [MeasureTheory.IsProbabilityMeasure ν] {w : E → ENNReal} (hw : Measurable w) (x : E) :
  (1 : ENNReal) - (∫⁻ (v : E), w v ∂ν) / w x ≤ ((Telescopic.independence ν fun e => w e.2 / w e.1) x) {x}
```

Rests on: `Telescopic.independence`, `Telescopic.metropolis`, `Telescopic.moved`, `Telescopic.settle`

### `Telescopic.div_le_tsum_stay`
<!-- Telescopic.div_le_tsum_stay | 10027146835894986282 | 10172656960480926587 -->

The mean number of steps until a chain at `x` first moves is at least `w x / m`. The sum adds
over `n ≥ 0` the probability that the chain has not moved in the first `n` steps.

```lean
Telescopic.div_le_tsum_stay.{u_1} {E : Type u_1} [MeasurableSpace E] [MeasurableEq E] {ν : MeasureTheory.Measure E}
  [MeasureTheory.IsProbabilityMeasure ν] {w : E → ENNReal} (hw : Measurable w) (x : E) :
  w x / ∫⁻ (v : E), w v ∂ν ≤ ∑' (n : ℕ), ((Telescopic.independence ν fun e => w e.2 / w e.1) x) {x} ^ n
```

Rests on: `Telescopic.independence`, `Telescopic.metropolis`, `Telescopic.moved`, `Telescopic.settle`

### `Telescopic.independence_tail_ge`
<!-- Telescopic.independence_tail_ge | 320657610685976027 | 5483850315637460550 -->

**A lower bound on the tail for an independence kernel.** Let the proposal law `ν` and the
initial law `π₀` give no mass to single points, and let the two chains start independently. Under
every coupling, a pair has not met `n` steps after the lag with probability at least the mean of
`max(0, 1 - m / w) ^ n` over the law of the first chain at the lag, where `m` is the mean of the
weights `w` under the proposal.

```lean
Telescopic.independence_tail_ge.{u_1, u_2} {E : Type u_1} {Ω : Type u_2} [MeasurableSpace E] [MeasurableEq E]
  [MeasurableSpace Ω] {Q : ProbabilityTheory.Kernel (E × E) (E × E)} {π₀ : MeasureTheory.Measure E} {L : ℕ}
  {μ : MeasureTheory.Measure Ω} {W : ℕ → Ω → E × E} [ProbabilityTheory.IsMarkovKernel Q]
  [MeasureTheory.IsProbabilityMeasure π₀] {ν : MeasureTheory.Measure E} [MeasureTheory.IsProbabilityMeasure ν]
  {w : E → ENNReal} [MeasureTheory.NullSingletonClass π₀] [MeasureTheory.NullSingletonClass ν] (hw : Measurable w)
  (hQ : Telescopic.IsCoupling (Telescopic.independence ν fun e => w e.2 / w e.1) Q)
  (hW : Telescopic.IsReplicate (Telescopic.independence ν fun e => w e.2 / w e.1) Q π₀ L μ W)
  (hind : MeasureTheory.Measure.map (W (0 : ℕ)) μ = π₀.prod π₀) (n : ℕ) :
  ∫⁻ (x : E),
      ((1 : ENNReal) - (∫⁻ (v : E), w v ∂ν) / w x) ^
        n ∂Telescopic.chainLaw π₀ (Telescopic.independence ν fun e => w e.2 / w e.1) L ≤
    μ {ω | ↑(n + L) < Telescopic.meetingTime L W ω}
```

Rests on: `Telescopic.IsCoupling`, `Telescopic.independence`, `Telescopic.metropolis`, `Telescopic.moved`, `Telescopic.settle`, `Telescopic.IsReplicate`, `Telescopic.laneStep`, `Telescopic.chainLaw`, `Telescopic.meetingTime`

### `Telescopic.lintegral_weight_le_meetingTime`
<!-- Telescopic.lintegral_weight_le_meetingTime | 15174292490094893354 | 4892685751014396484 -->

**The mean time to meet after the lag is at least a mean weight.** Under the conditions of
`independence_tail_ge`, the mean of `τ - L` is at least the mean of `w / m` over the law of the
first chain at the lag, where `m` is the mean of `w` under the proposal.

```lean
Telescopic.lintegral_weight_le_meetingTime.{u_1, u_2} {E : Type u_1} {Ω : Type u_2} [MeasurableSpace E] [MeasurableEq E]
  [MeasurableSpace Ω] {Q : ProbabilityTheory.Kernel (E × E) (E × E)} {π₀ : MeasureTheory.Measure E} {L : ℕ}
  {μ : MeasureTheory.Measure Ω} {W : ℕ → Ω → E × E} [ProbabilityTheory.IsMarkovKernel Q]
  [MeasureTheory.IsProbabilityMeasure π₀] {ν : MeasureTheory.Measure E} [MeasureTheory.IsProbabilityMeasure ν]
  {w : E → ENNReal} [MeasureTheory.NullSingletonClass π₀] [MeasureTheory.NullSingletonClass ν] (hw : Measurable w)
  (hQ : Telescopic.IsCoupling (Telescopic.independence ν fun e => w e.2 / w e.1) Q)
  (hW : Telescopic.IsReplicate (Telescopic.independence ν fun e => w e.2 / w e.1) Q π₀ L μ W)
  (hind : MeasureTheory.Measure.map (W (0 : ℕ)) μ = π₀.prod π₀) :
  ∫⁻ (x : E), w x / ∫⁻ (v : E), w v ∂ν ∂Telescopic.chainLaw π₀ (Telescopic.independence ν fun e => w e.2 / w e.1) L ≤
    ∫⁻ (ω : Ω), ↑(Telescopic.meetingTime L W ω - ↑L) ∂μ
```

Rests on: `Telescopic.IsCoupling`, `Telescopic.independence`, `Telescopic.metropolis`, `Telescopic.moved`, `Telescopic.settle`, `Telescopic.IsReplicate`, `Telescopic.laneStep`, `Telescopic.chainLaw`, `Telescopic.meetingTime`

### `Telescopic.exists_lt_independence_tail`
<!-- Telescopic.exists_lt_independence_tail | 7186916229382597235 | 11260232147580695847 -->

**Unbounded weights rule out a geometric tail under every coupling.** Let the weights have a
finite mean under the proposal and exceed every finite `M` with a positive probability, let the
proposal and the start give no mass to single points, let the two chains start independently, and
let the lag be at least 1. Then for every `ρ < 1` and every finite `C` some `n` has `ℙ(τ > n + L) >
C ρ ^ n`.

```lean
Telescopic.exists_lt_independence_tail.{u_1, u_2} {E : Type u_1} {Ω : Type u_2} [MeasurableSpace E] [MeasurableEq E]
  [MeasurableSpace Ω] {Q : ProbabilityTheory.Kernel (E × E) (E × E)} {π₀ : MeasureTheory.Measure E} {L : ℕ}
  {μ : MeasureTheory.Measure Ω} {W : ℕ → Ω → E × E} [ProbabilityTheory.IsMarkovKernel Q]
  [MeasureTheory.IsProbabilityMeasure π₀] {ν : MeasureTheory.Measure E} [MeasureTheory.IsProbabilityMeasure ν]
  {w : E → ENNReal} [MeasureTheory.NullSingletonClass π₀] [MeasureTheory.NullSingletonClass ν] (hw : Measurable w)
  (hm : ∫⁻ (v : E), w v ∂ν ≠ ⊤) (hlarge : ∀ (M : ENNReal), M ≠ ⊤ → ν {x | M < w x} ≠ (0 : ENNReal)) (hL : (1 : ℕ) ≤ L)
  (hQ : Telescopic.IsCoupling (Telescopic.independence ν fun e => w e.2 / w e.1) Q)
  (hW : Telescopic.IsReplicate (Telescopic.independence ν fun e => w e.2 / w e.1) Q π₀ L μ W)
  (hind : MeasureTheory.Measure.map (W (0 : ℕ)) μ = π₀.prod π₀) {C ρ : ENNReal} (hC : C ≠ ⊤) (hρ : ρ < (1 : ENNReal)) :
  ∃ n, C * ρ ^ n < μ {ω | ↑(n + L) < Telescopic.meetingTime L W ω}
```

Rests on: `Telescopic.IsCoupling`, `Telescopic.independence`, `Telescopic.metropolis`, `Telescopic.moved`, `Telescopic.settle`, `Telescopic.IsReplicate`, `Telescopic.laneStep`, `Telescopic.meetingTime`

## Telescopic.Meeting.Distance

### `Telescopic.etvDist_eq_two_mul_variation`
<!-- Telescopic.etvDist_eq_two_mul_variation | 15126000868179241649 | 758801124478662457 -->

Mathlib's total variation distance `etvDist` is twice `variation`.

```lean
Telescopic.etvDist_eq_two_mul_variation.{u_1} {B : Type u_1} [MeasurableSpace B] (P Q : MeasureTheory.Measure B)
  [MeasureTheory.IsProbabilityMeasure P] [MeasureTheory.IsProbabilityMeasure Q] :
  MeasureTheory.etvDist P Q = (2 : ENNReal) * Telescopic.variation P Q
```

Rests on: `Telescopic.variation`

### `Telescopic.variation_triangle`
<!-- Telescopic.variation_triangle | 14133289425182132931 | 11359993383797528507 -->

The distance from `P` to `R` is at most the distance from `P` to `Q` plus that from `Q` to `R`.

```lean
Telescopic.variation_triangle.{u_1} {B : Type u_1} [MeasurableSpace B] (P Q R : MeasureTheory.Measure B) :
  Telescopic.variation P R ≤ Telescopic.variation P Q + Telescopic.variation Q R
```

Rests on: `Telescopic.variation`

### `Telescopic.variation_map_le`
<!-- Telescopic.variation_map_le | 11096315724239757728 | 14557953013710667632 -->

The coupling inequality for the distance: if `f` and `g` are defined on one probability space,
the distance between their laws is at most the probability that they differ.

```lean
Telescopic.variation_map_le.{u_1, u_2} {B : Type u_1} {Ω : Type u_2} [MeasurableSpace B] [MeasurableSpace Ω]
  {μ : MeasureTheory.Measure Ω} {f g : Ω → B} (hf : Measurable f) (hg : Measurable g) :
  Telescopic.variation (MeasureTheory.Measure.map f μ) (MeasureTheory.Measure.map g μ) ≤ μ {ω | f ω ≠ g ω}
```

Rests on: `Telescopic.variation`

### `Telescopic.lagSteps`
<!-- Telescopic.lagSteps | 11651911305929947954 | 685119372555226686 -->

The number of steps of length `L` that the package counts for the meeting time `τ` at time `t`,
`max(0, ⌈(τ - L - t) / L⌉)`. Subtraction of natural numbers stops at 0.

```lean
Telescopic.lagSteps (L t τ : ℕ) : ℕ :=
  (τ - L - t) ⌈/⌉ L
```

### `Telescopic.lagSteps_mono`
<!-- Telescopic.lagSteps_mono | 12971787470627647175 | 12872183921252245008 -->

A smaller meeting time gives a count that is no larger. So a pair stopped at a cap `c` before it
met, and counted as meeting at `c + 1`, makes the estimated bounds no larger than those without a
cap.

```lean
Telescopic.lagSteps_mono {L : ℕ} (hL : (1 : ℕ) ≤ L) (t : ℕ) : Monotone (Telescopic.lagSteps L t)
```

Rests on: `Telescopic.lagSteps`

### `Telescopic.IsReplicate.variation_lag_le`
<!-- Telescopic.IsReplicate.variation_lag_le | 12667106880967063635 | 10003980584995957526 -->

**One lag.** The distance between the laws of the chain at times `t` and `t + L` is at most the
probability that the pair has not met by time `t + L`. So no coupling makes the pairs meet faster
than these laws approach each other.

```lean
Telescopic.IsReplicate.variation_lag_le.{u_1, u_2} {E : Type u_1} {Ω : Type u_2} [MeasurableSpace E] [MeasurableEq E]
  [MeasurableSpace Ω] {P : ProbabilityTheory.Kernel E E} {Q : ProbabilityTheory.Kernel (E × E) (E × E)}
  {π₀ : MeasureTheory.Measure E} {L : ℕ} {μ : MeasureTheory.Measure Ω} {W : ℕ → Ω → E × E}
  [ProbabilityTheory.IsMarkovKernel P] [ProbabilityTheory.IsMarkovKernel Q] [MeasureTheory.IsProbabilityMeasure π₀]
  (hQ : Telescopic.IsCoupling P Q) (hW : Telescopic.IsReplicate P Q π₀ L μ W) (t : ℕ) :
  Telescopic.variation (Telescopic.chainLaw π₀ P t) (Telescopic.chainLaw π₀ P (t + L)) ≤
    μ {ω | ↑(t + L) < Telescopic.meetingTime L W ω}
```

Rests on: `Telescopic.IsCoupling`, `Telescopic.IsReplicate`, `Telescopic.laneStep`, `Telescopic.variation`, `Telescopic.chainLaw`, `Telescopic.meetingTime`

### `Telescopic.IsReplicate.variation_le`
<!-- Telescopic.IsReplicate.variation_le | 14665570895831655794 | 5766661836852557405 -->

**The total variation bound.** If the law of the chain converges to `π` on every measurable set,
its distance from `π` at time `t` is at most the sum over `j ≥ 1` of `ℙ(τ > t + j L)`.

```lean
Telescopic.IsReplicate.variation_le.{u_1, u_2} {E : Type u_1} {Ω : Type u_2} [MeasurableSpace E] [MeasurableEq E]
  [MeasurableSpace Ω] {P : ProbabilityTheory.Kernel E E} {Q : ProbabilityTheory.Kernel (E × E) (E × E)}
  {π₀ π : MeasureTheory.Measure E} {L : ℕ} {μ : MeasureTheory.Measure Ω} {W : ℕ → Ω → E × E}
  [ProbabilityTheory.IsMarkovKernel P] [ProbabilityTheory.IsMarkovKernel Q] [MeasureTheory.IsProbabilityMeasure π₀]
  (hQ : Telescopic.IsCoupling P Q) (hW : Telescopic.IsReplicate P Q π₀ L μ W) (hL : (1 : ℕ) ≤ L)
  (hlim :
    ∀ (s : Set E), MeasurableSet s → Filter.Tendsto (fun t => (Telescopic.chainLaw π₀ P t) s) Filter.atTop (nhds (π s)))
  (t : ℕ) :
  Telescopic.variation (Telescopic.chainLaw π₀ P t) π ≤
    ∑' (j : ℕ), μ {ω | ↑(t + (j + (1 : ℕ)) * L) < Telescopic.meetingTime L W ω}
```

Rests on: `Telescopic.IsCoupling`, `Telescopic.IsReplicate`, `Telescopic.laneStep`, `Telescopic.chainLaw`, `Telescopic.variation`, `Telescopic.meetingTime`

### `Telescopic.IsReplicate.tsum_measure_eq_lintegral`
<!-- Telescopic.IsReplicate.tsum_measure_eq_lintegral | 5447449897007371511 | 14343714208256618169 -->

**The bound is the mean that the package estimates.** For pairs that meet with probability 1,
the sum over `j ≥ 1` of `ℙ(τ > t + j L)` is the mean of `max(0, ⌈(τ - L - t) / L⌉)`. The package
reports 1 where its estimate of this mean is larger.

```lean
Telescopic.IsReplicate.tsum_measure_eq_lintegral.{u_1, u_2} {E : Type u_1} {Ω : Type u_2} [MeasurableSpace E]
  [MeasurableEq E] [MeasurableSpace Ω] {P : ProbabilityTheory.Kernel E E} {Q : ProbabilityTheory.Kernel (E × E) (E × E)}
  {π₀ : MeasureTheory.Measure E} {L : ℕ} {μ : MeasureTheory.Measure Ω} {W : ℕ → Ω → E × E}
  (hW : Telescopic.IsReplicate P Q π₀ L μ W) (hL : (1 : ℕ) ≤ L)
  (hmeet : ∀ᵐ (ω : Ω) ∂μ, Telescopic.meetingTime L W ω ≠ ⊤) (t : ℕ) :
  ∑' (j : ℕ), μ {ω | ↑(t + (j + (1 : ℕ)) * L) < Telescopic.meetingTime L W ω} =
    ∫⁻ (ω : Ω), ↑(Telescopic.lagSteps L t (Telescopic.meetingTime L W ω).toNat) ∂μ
```

Rests on: `Telescopic.IsReplicate`, `Telescopic.laneStep`, `Telescopic.meetingTime`, `Telescopic.lagSteps`

### `Telescopic.IsReplicate.tendsto_chainLaw`
<!-- Telescopic.IsReplicate.tendsto_chainLaw | 14496715882475307296 | 5363481576149809360 -->

**The law of the chain converges on every measurable set.** Suppose that `P` leaves `π`
invariant, that the initial distribution is at most `B` times `π` for a finite `B`, and that two
chains started independently from `π` and coupled without a lag meet with probability 1. Then the
probability of every measurable set at time `t` converges to that under `π`.

```lean
Telescopic.IsReplicate.tendsto_chainLaw.{u_1, u_3} {E : Type u_1} {Ω' : Type u_3} [MeasurableSpace E] [MeasurableEq E]
  [MeasurableSpace Ω'] {P : ProbabilityTheory.Kernel E E} {Q : ProbabilityTheory.Kernel (E × E) (E × E)}
  {π₀ π : MeasureTheory.Measure E} {μ' : MeasureTheory.Measure Ω'} {W' : ℕ → Ω' → E × E}
  [ProbabilityTheory.IsMarkovKernel P] [ProbabilityTheory.IsMarkovKernel Q] [MeasureTheory.IsProbabilityMeasure π₀]
  [MeasureTheory.IsProbabilityMeasure π] (hQ : Telescopic.IsCoupling P Q)
  (hW' : Telescopic.IsReplicate P Q π (0 : ℕ) μ' W') (hind' : MeasureTheory.Measure.map (W' (0 : ℕ)) μ' = π.prod π)
  (hπ : π.bind ⇑P = π) {B : ENNReal} (hBtop : B ≠ ⊤) (hB : π₀ ≤ B • π)
  (hmeet :
    Filter.Tendsto (fun t => μ' {ω | ↑t < Telescopic.meetingTime (0 : ℕ) W' ω}) Filter.atTop (nhds (0 : ENNReal)))
  {s : Set E} (hs : MeasurableSet s) :
  Filter.Tendsto (fun t => (Telescopic.chainLaw π₀ P t) s) Filter.atTop (nhds (π s))
```

Rests on: `Telescopic.IsCoupling`, `Telescopic.IsReplicate`, `Telescopic.laneStep`, `Telescopic.meetingTime`, `Telescopic.chainLaw`

### `Telescopic.IsReplicate.variation_le_of_invariant`
<!-- Telescopic.IsReplicate.variation_le_of_invariant | 4659494942948914370 | 11176907605316397873 -->

**The total variation bound, with conditions on the target.** Under the conditions of
`tendsto_chainLaw`, the total variation bound holds at every `t`.

```lean
Telescopic.IsReplicate.variation_le_of_invariant.{u_1, u_2, u_3} {E : Type u_1} {Ω : Type u_2} {Ω' : Type u_3}
  [MeasurableSpace E] [MeasurableEq E] [MeasurableSpace Ω] [MeasurableSpace Ω'] {P : ProbabilityTheory.Kernel E E}
  {Q : ProbabilityTheory.Kernel (E × E) (E × E)} {π₀ π : MeasureTheory.Measure E} {L : ℕ} {μ : MeasureTheory.Measure Ω}
  {W : ℕ → Ω → E × E} {μ' : MeasureTheory.Measure Ω'} {W' : ℕ → Ω' → E × E} [ProbabilityTheory.IsMarkovKernel P]
  [ProbabilityTheory.IsMarkovKernel Q] [MeasureTheory.IsProbabilityMeasure π₀] [MeasureTheory.IsProbabilityMeasure π]
  (hQ : Telescopic.IsCoupling P Q) (hW : Telescopic.IsReplicate P Q π₀ L μ W) (hL : (1 : ℕ) ≤ L)
  (hW' : Telescopic.IsReplicate P Q π (0 : ℕ) μ' W') (hind' : MeasureTheory.Measure.map (W' (0 : ℕ)) μ' = π.prod π)
  (hπ : π.bind ⇑P = π) {B : ENNReal} (hBtop : B ≠ ⊤) (hB : π₀ ≤ B • π)
  (hmeet :
    Filter.Tendsto (fun t => μ' {ω | ↑t < Telescopic.meetingTime (0 : ℕ) W' ω}) Filter.atTop (nhds (0 : ENNReal)))
  (t : ℕ) :
  Telescopic.variation (Telescopic.chainLaw π₀ P t) π ≤
    ∑' (j : ℕ), μ {ω | ↑(t + (j + (1 : ℕ)) * L) < Telescopic.meetingTime L W ω}
```

Rests on: `Telescopic.IsCoupling`, `Telescopic.IsReplicate`, `Telescopic.laneStep`, `Telescopic.meetingTime`, `Telescopic.variation`, `Telescopic.chainLaw`

### `Telescopic.IsReplicate.edist_integral_le`
<!-- Telescopic.IsReplicate.edist_integral_le | 2205253995698251727 | 12656257457067007653 -->

**The bound for one function.** If the mean of `h` under the law of the chain is finite at every
time and converges to `m`, it differs from `m` at time `t` by at most the sum over `j ≥ 1` of the
mean distance between `h (X (t + j L))` and `h (Y (t + (j - 1) L))`.

```lean
Telescopic.IsReplicate.edist_integral_le.{u_1, u_2, u_4} {E : Type u_1} {Ω : Type u_2} {F : Type u_4}
  [MeasurableSpace E] [MeasurableEq E] [MeasurableSpace Ω] [NormedAddCommGroup F] {P : ProbabilityTheory.Kernel E E}
  {Q : ProbabilityTheory.Kernel (E × E) (E × E)} {π₀ : MeasureTheory.Measure E} {L : ℕ} {μ : MeasureTheory.Measure Ω}
  {W : ℕ → Ω → E × E} [ProbabilityTheory.IsMarkovKernel P] [ProbabilityTheory.IsMarkovKernel Q]
  [MeasureTheory.IsProbabilityMeasure π₀] [NormedSpace ℝ F] {h : E → F} {m : F} (hQ : Telescopic.IsCoupling P Q)
  (hW : Telescopic.IsReplicate P Q π₀ L μ W) (hL : (1 : ℕ) ≤ L)
  (hint : ∀ (s : ℕ), MeasureTheory.Integrable h (Telescopic.chainLaw π₀ P s))
  (hlim : Filter.Tendsto (fun s => ∫ (x : E), h x ∂Telescopic.chainLaw π₀ P s) Filter.atTop (nhds m)) (t : ℕ) :
  edist (∫ (x : E), h x ∂Telescopic.chainLaw π₀ P t) m ≤
    ∑' (j : ℕ), ∫⁻ (ω : Ω), edist (h (W (t + (j + (1 : ℕ)) * L) ω).1) (h (W (t + (j + (1 : ℕ)) * L) ω).2) ∂μ
```

Rests on: `Telescopic.IsCoupling`, `Telescopic.IsReplicate`, `Telescopic.laneStep`, `Telescopic.chainLaw`

### `Telescopic.IsReplicate.edist_integral_le_of_bounded`
<!-- Telescopic.IsReplicate.edist_integral_le_of_bounded | 13875812938152002612 | 9666733899743179188 -->

**The bound for a bounded function.** If moreover `‖h‖ ≤ C`, the mean at time `t` differs from
`m` by at most `2 C` times the sum over `j ≥ 1` of `ℙ(τ > t + j L)`.

```lean
Telescopic.IsReplicate.edist_integral_le_of_bounded.{u_1, u_2, u_4} {E : Type u_1} {Ω : Type u_2} {F : Type u_4}
  [MeasurableSpace E] [MeasurableEq E] [MeasurableSpace Ω] [NormedAddCommGroup F] {P : ProbabilityTheory.Kernel E E}
  {Q : ProbabilityTheory.Kernel (E × E) (E × E)} {π₀ : MeasureTheory.Measure E} {L : ℕ} {μ : MeasureTheory.Measure Ω}
  {W : ℕ → Ω → E × E} [ProbabilityTheory.IsMarkovKernel P] [ProbabilityTheory.IsMarkovKernel Q]
  [MeasureTheory.IsProbabilityMeasure π₀] [NormedSpace ℝ F] {h : E → F} {m : F} (hQ : Telescopic.IsCoupling P Q)
  (hW : Telescopic.IsReplicate P Q π₀ L μ W) (hL : (1 : ℕ) ≤ L)
  (hint : ∀ (s : ℕ), MeasureTheory.Integrable h (Telescopic.chainLaw π₀ P s))
  (hlim : Filter.Tendsto (fun s => ∫ (x : E), h x ∂Telescopic.chainLaw π₀ P s) Filter.atTop (nhds m)) {C : ENNReal}
  (hC : ∀ (x : E), ‖h x‖ₑ ≤ C) (t : ℕ) :
  edist (∫ (x : E), h x ∂Telescopic.chainLaw π₀ P t) m ≤
    (2 : ENNReal) * C * ∑' (j : ℕ), μ {ω | ↑(t + (j + (1 : ℕ)) * L) < Telescopic.meetingTime L W ω}
```

Rests on: `Telescopic.IsCoupling`, `Telescopic.IsReplicate`, `Telescopic.laneStep`, `Telescopic.chainLaw`, `Telescopic.meetingTime`

### `Telescopic.IsReplicate.edist_integral_le_of_lipschitz`
<!-- Telescopic.IsReplicate.edist_integral_le_of_lipschitz | 639440606130209164 | 6402455345950356576 -->

**The Wasserstein bound.** If `h` is 1-Lipschitz and its mean under the law of the chain is
finite at every time and converges to `m`, it differs from `m` at time `t` by at most the sum over
`j ≥ 1` of the mean distance between `X (t + j L)` and `Y (t + (j - 1) L)`. This sum does not depend
on `h`.

```lean
Telescopic.IsReplicate.edist_integral_le_of_lipschitz.{u_1, u_2, u_4} {E : Type u_1} {Ω : Type u_2} {F : Type u_4}
  [MeasurableSpace E] [MeasurableEq E] [MeasurableSpace Ω] [NormedAddCommGroup F] {P : ProbabilityTheory.Kernel E E}
  {Q : ProbabilityTheory.Kernel (E × E) (E × E)} {π₀ : MeasureTheory.Measure E} {L : ℕ} {μ : MeasureTheory.Measure Ω}
  {W : ℕ → Ω → E × E} [ProbabilityTheory.IsMarkovKernel P] [ProbabilityTheory.IsMarkovKernel Q]
  [MeasureTheory.IsProbabilityMeasure π₀] [NormedSpace ℝ F] {h : E → F} {m : F} [PseudoEMetricSpace E]
  (hQ : Telescopic.IsCoupling P Q) (hW : Telescopic.IsReplicate P Q π₀ L μ W) (hL : (1 : ℕ) ≤ L)
  (hint : ∀ (s : ℕ), MeasureTheory.Integrable h (Telescopic.chainLaw π₀ P s))
  (hlim : Filter.Tendsto (fun s => ∫ (x : E), h x ∂Telescopic.chainLaw π₀ P s) Filter.atTop (nhds m))
  (hh : LipschitzWith (1 : NNReal) h) (t : ℕ) :
  edist (∫ (x : E), h x ∂Telescopic.chainLaw π₀ P t) m ≤
    ∑' (j : ℕ), ∫⁻ (ω : Ω), edist (W (t + (j + (1 : ℕ)) * L) ω).1 (W (t + (j + (1 : ℕ)) * L) ω).2 ∂μ
```

Rests on: `Telescopic.IsCoupling`, `Telescopic.IsReplicate`, `Telescopic.laneStep`, `Telescopic.chainLaw`

### `Telescopic.IsReplicate.tsum_edist_eq_lintegral`
<!-- Telescopic.IsReplicate.tsum_edist_eq_lintegral | 13621101750876930039 | 11060811670640550872 -->

**The Wasserstein bound is the mean that the package estimates.** For pairs that meet with
probability 1, the sum over `j ≥ 1` of the mean distances at the times `t + j L` is the mean of the
sum of the distances over the first `max(0, ⌈(τ - L - t) / L⌉)` of these times, all of which come
before the meeting.

```lean
Telescopic.IsReplicate.tsum_edist_eq_lintegral.{u_1, u_2} {E : Type u_1} {Ω : Type u_2} [MeasurableSpace E]
  [MeasurableEq E] [MeasurableSpace Ω] {P : ProbabilityTheory.Kernel E E} {Q : ProbabilityTheory.Kernel (E × E) (E × E)}
  {π₀ : MeasureTheory.Measure E} {L : ℕ} {μ : MeasureTheory.Measure Ω} {W : ℕ → Ω → E × E}
  [MeasureTheory.IsProbabilityMeasure π₀] [PseudoEMetricSpace E] [OpensMeasurableSpace E] [SecondCountableTopology E]
  (hW : Telescopic.IsReplicate P Q π₀ L μ W) (hL : (1 : ℕ) ≤ L)
  (hmeet : ∀ᵐ (ω : Ω) ∂μ, Telescopic.meetingTime L W ω ≠ ⊤) (t : ℕ) :
  ∑' (j : ℕ), ∫⁻ (ω : Ω), edist (W (t + (j + (1 : ℕ)) * L) ω).1 (W (t + (j + (1 : ℕ)) * L) ω).2 ∂μ =
    ∫⁻ (ω : Ω),
      ∑ j ∈ Finset.range (Telescopic.lagSteps L t (Telescopic.meetingTime L W ω).toNat),
        edist (W (t + (j + (1 : ℕ)) * L) ω).1 (W (t + (j + (1 : ℕ)) * L) ω).2 ∂μ
```

Rests on: `Telescopic.IsReplicate`, `Telescopic.laneStep`, `Telescopic.meetingTime`, `Telescopic.lagSteps`

## Telescopic.Meeting.Dropped

### `Telescopic.integral_cond_sub`
<!-- Telescopic.integral_cond_sub | 1617791030 | 13668435185570960095 -->

**The bias from dropping replicates.** Let `H` have a finite mean and keep only the replicates
in the event `A`, which has a positive probability. The mean of `H` over those kept differs from the
mean of `H` by the odds of being dropped, `ℙ(Aᶜ) / ℙ(A)`, times the difference between the mean of
`H` and its mean over those dropped.

```lean
Telescopic.integral_cond_sub.{u_1} {Ω : Type u_1} [MeasurableSpace Ω] {μ : MeasureTheory.Measure Ω}
  [MeasureTheory.IsProbabilityMeasure μ] {H : Ω → ℝ} {A : Set Ω} (hA : MeasurableSet A)
  (hH : MeasureTheory.Integrable H μ) (hpos : μ A ≠ (0 : ENNReal)) :
  ∫ (ω : Ω), H ω ∂μ[|A] - ∫ (ω : Ω), H ω ∂μ = μ.real Aᶜ / μ.real A * (∫ (ω : Ω), H ω ∂μ - ∫ (ω : Ω), H ω ∂μ[|Aᶜ])
```

### `Telescopic.covariance_sq_le`
<!-- Telescopic.covariance_sq_le | 3853653228 | 8185990755224306727 -->

The square of the covariance of two variables with finite variances is at most the product of
the variances.

```lean
Telescopic.covariance_sq_le.{u_1} {Ω : Type u_1} [MeasurableSpace Ω] {μ : MeasureTheory.Measure Ω}
  [MeasureTheory.IsProbabilityMeasure μ] {X Y : Ω → ℝ} (hX : MeasureTheory.MemLp X (2 : ENNReal) μ)
  (hY : MeasureTheory.MemLp Y (2 : ENNReal) μ) :
  ProbabilityTheory.covariance X Y μ ^ (2 : ℕ) ≤ ProbabilityTheory.variance X μ * ProbabilityTheory.variance Y μ
```

### `Telescopic.abs_integral_cond_sub_le`
<!-- Telescopic.abs_integral_cond_sub_le | 1520736155 | 14912424112390713833 -->

**A bound on the bias from dropping replicates.** Let `H` have a finite variance and keep only
the replicates in the event `A`, which has a positive probability. The mean of those kept differs
from the mean of `H` by at most the standard deviation of `H` times the square root of the odds of
being dropped, `ℙ(Aᶜ) / ℙ(A)`.

```lean
Telescopic.abs_integral_cond_sub_le.{u_1} {Ω : Type u_1} [MeasurableSpace Ω] {μ : MeasureTheory.Measure Ω}
  [MeasureTheory.IsProbabilityMeasure μ] {H : Ω → ℝ} {A : Set Ω} (hA : MeasurableSet A)
  (hH : MeasureTheory.MemLp H (2 : ENNReal) μ) (hpos : μ A ≠ (0 : ENNReal)) :
  |∫ (ω : Ω), H ω ∂μ[|A] - ∫ (ω : Ω), H ω ∂μ| ≤ √(ProbabilityTheory.variance H μ) * √(μ.real Aᶜ / μ.real A)
```

### `Telescopic.abs_integral_cond_sub_eq`
<!-- Telescopic.abs_integral_cond_sub_eq | 622934174 | 3694046202865361052 -->

**The bound is attained** by the indicator of the replicates that are dropped, so no smaller
bound holds for every `H`.

```lean
Telescopic.abs_integral_cond_sub_eq.{u_1} {Ω : Type u_1} [MeasurableSpace Ω] {μ : MeasureTheory.Measure Ω}
  [MeasureTheory.IsProbabilityMeasure μ] {A : Set Ω} (hA : MeasurableSet A) (hpos : μ A ≠ (0 : ENNReal)) :
  |∫ (ω : Ω), Aᶜ.indicator (1 : Ω → ℝ) ω ∂μ[|A] - ∫ (ω : Ω), Aᶜ.indicator (1 : Ω → ℝ) ω ∂μ| =
    √(ProbabilityTheory.variance (Aᶜ.indicator (1 : Ω → ℝ)) μ) * √(μ.real Aᶜ / μ.real A)
```

### `Telescopic.cappedEstimate`
<!-- Telescopic.cappedEstimate | 14298032128171550936 | 5474500264127522439 -->

The estimate that a pair has recorded when it met or was stopped at the cap `c`. The meeting
time in the estimate is replaced by `c + 1` where it is larger.

```lean
Telescopic.cappedEstimate.{u_1, u_2, u_3} {E : Type u_1} {Ω : Type u_2} {F : Type u_3} [NormedAddCommGroup F]
  [NormedSpace ℝ F] (S : Finset ℕ) (L c : ℕ) (W : ℕ → Ω → E × E) (h : E → F) (ω : Ω) : F :=
  Telescopic.estimate S L (min (Telescopic.meetingTime L W ω) ↑(c + (1 : ℕ))).toNat (Telescopic.pathX W ω)
  (Telescopic.pathY L W ω) h
```

Rests on: `Telescopic.estimate`, `Telescopic.lagCount`, `Telescopic.lagDiff`, `Telescopic.meetingTime`, `Telescopic.pathX`, `Telescopic.pathY`

### `Telescopic.cappedEstimate_eq`
<!-- Telescopic.cappedEstimate_eq | 6399258469421796652 | 8078971531072552126 -->

A pair that met by the cap has recorded its whole estimate.

```lean
Telescopic.cappedEstimate_eq.{u_1, u_2, u_3} {E : Type u_1} {Ω : Type u_2} {F : Type u_3} [NormedAddCommGroup F]
  [NormedSpace ℝ F] {L : ℕ} {W : ℕ → Ω → E × E} (S : Finset ℕ) {c : ℕ} (h : E → F) {ω : Ω}
  (hω : Telescopic.meetingTime L W ω ≤ ↑c) :
  Telescopic.cappedEstimate S L c W h ω = Telescopic.replicateEstimate S L W h ω
```

Rests on: `Telescopic.meetingTime`, `Telescopic.cappedEstimate`, `Telescopic.estimate`, `Telescopic.lagCount`, `Telescopic.lagDiff`, `Telescopic.pathX`, `Telescopic.pathY`, `Telescopic.replicateEstimate`

### `Telescopic.lastTime`
<!-- Telescopic.lastTime | 476651603637380105 | 10030772842884055103 -->

The last of the times `l`, `l + L`, `l + 2 L`, ... that is at most `c`, for `l ≤ c` and `L ≥ 1`.
It is `l` otherwise.

```lean
Telescopic.lastTime (L c l : ℕ) : ℕ :=
  l + (c - l) / L * L
```

### `Telescopic.IsReplicate.cappedEstimate_memLp_and_integral`
<!-- Telescopic.IsReplicate.cappedEstimate_memLp_and_integral | 7537736436386369215 | 7908022223618491734 -->

**Keeping the stopped pairs gives the mean of the chain near the cap.** Let `h` have a finite
`q`-th moment under the law of the chain at every time, for some `q ≥ 1`. The estimate with a cap
`c` that is at least every averaged time has a finite `q`-th moment. Its mean is the average, over
the averaged times `l`, of the mean of `h` under the chain at the last of the times `l`, `l + L`, `l
+ 2 L`, ... that is at most `c`. This asks nothing of the meeting time.

```lean
Telescopic.IsReplicate.cappedEstimate_memLp_and_integral.{u_1, u_2, u_3} {E : Type u_1} {Ω : Type u_2} {F : Type u_3}
  [NormedAddCommGroup F] [NormedSpace ℝ F] {L : ℕ} {W : ℕ → Ω → E × E} [MeasurableSpace E] [MeasurableEq E]
  [MeasurableSpace Ω] {P : ProbabilityTheory.Kernel E E} {Q : ProbabilityTheory.Kernel (E × E) (E × E)}
  {π₀ : MeasureTheory.Measure E} {μ : MeasureTheory.Measure Ω} [ProbabilityTheory.IsMarkovKernel P]
  [ProbabilityTheory.IsMarkovKernel Q] [MeasureTheory.IsProbabilityMeasure π₀] (hQ : Telescopic.IsCoupling P Q)
  (hW : Telescopic.IsReplicate P Q π₀ L μ W) (hL : (1 : ℕ) ≤ L) {S : Finset ℕ} {c : ℕ} (hc : ∀ l ∈ S, l ≤ c) {h : E → F}
  {q : ENNReal} (hq : (1 : ENNReal) ≤ q) (hh : ∀ (t : ℕ), MeasureTheory.MemLp h q (Telescopic.chainLaw π₀ P t)) :
  MeasureTheory.MemLp (Telescopic.cappedEstimate S L c W h) q μ ∧
    ∫ (ω : Ω), Telescopic.cappedEstimate S L c W h ω ∂μ =
      (↑S.card)⁻¹ • ∑ l ∈ S, ∫ (x : E), h x ∂Telescopic.chainLaw π₀ P (Telescopic.lastTime L c l)
```

Rests on: `Telescopic.IsCoupling`, `Telescopic.IsReplicate`, `Telescopic.laneStep`, `Telescopic.chainLaw`, `Telescopic.cappedEstimate`, `Telescopic.estimate`, `Telescopic.lagCount`, `Telescopic.lagDiff`, `Telescopic.meetingTime`, `Telescopic.pathX`, `Telescopic.pathY`, `Telescopic.lastTime`

### `Telescopic.IsReplicate.edist_integral_cappedEstimate_le`
<!-- Telescopic.IsReplicate.edist_integral_cappedEstimate_le | 7291841543134910863 | 13863707394489269654 -->

**The bias when the stopped pairs are kept.** Let moreover `‖h‖ ≤ C`, let the mean of `h` under
the chain converge to `m`, and let `S` be nonempty. Then the mean of the estimate with a cap `c`
differs from `m` by at most `2 C` times the sum over `j ≥ 0` of `ℙ(τ > c + j L)`. The first term is
the probability that the pair is stopped.

```lean
Telescopic.IsReplicate.edist_integral_cappedEstimate_le.{u_1, u_2, u_3} {E : Type u_1} {Ω : Type u_2} {F : Type u_3}
  [NormedAddCommGroup F] [NormedSpace ℝ F] {L : ℕ} {W : ℕ → Ω → E × E} [MeasurableSpace E] [MeasurableEq E]
  [MeasurableSpace Ω] {P : ProbabilityTheory.Kernel E E} {Q : ProbabilityTheory.Kernel (E × E) (E × E)}
  {π₀ : MeasureTheory.Measure E} {μ : MeasureTheory.Measure Ω} [ProbabilityTheory.IsMarkovKernel P]
  [ProbabilityTheory.IsMarkovKernel Q] [MeasureTheory.IsProbabilityMeasure π₀] {m : F} (hQ : Telescopic.IsCoupling P Q)
  (hW : Telescopic.IsReplicate P Q π₀ L μ W) (hL : (1 : ℕ) ≤ L) {S : Finset ℕ} (hS : S.Nonempty) {c : ℕ}
  (hc : ∀ l ∈ S, l ≤ c) {h : E → F} (hint : ∀ (t : ℕ), MeasureTheory.Integrable h (Telescopic.chainLaw π₀ P t))
  (hlim : Filter.Tendsto (fun t => ∫ (x : E), h x ∂Telescopic.chainLaw π₀ P t) Filter.atTop (nhds m)) {C : ENNReal}
  (hC : ∀ (x : E), ‖h x‖ₑ ≤ C) :
  edist (∫ (ω : Ω), Telescopic.cappedEstimate S L c W h ω ∂μ) m ≤
    (2 : ENNReal) * C * ∑' (j : ℕ), μ {ω | ↑(c + j * L) < Telescopic.meetingTime L W ω}
```

Rests on: `Telescopic.IsCoupling`, `Telescopic.IsReplicate`, `Telescopic.laneStep`, `Telescopic.chainLaw`, `Telescopic.cappedEstimate`, `Telescopic.estimate`, `Telescopic.lagCount`, `Telescopic.lagDiff`, `Telescopic.meetingTime`, `Telescopic.pathX`, `Telescopic.pathY`

### `Telescopic.IsReplicate.abs_integral_dropped_sub_le`
<!-- Telescopic.IsReplicate.abs_integral_dropped_sub_le | 5864023153163676339 | 17109474948837660814 -->

**The bias of the package's average with a cap.** Let the estimate have a finite variance, and
let some pairs meet by the cap `c`. The mean of the estimate over the pairs that met by then differs
from the mean over all pairs by at most the standard deviation of the estimate times the square root
of `ℙ(τ > c) / ℙ(τ ≤ c)`.

```lean
Telescopic.IsReplicate.abs_integral_dropped_sub_le.{u_1, u_2} {E : Type u_1} {Ω : Type u_2} {L : ℕ} {W : ℕ → Ω → E × E}
  [MeasurableSpace E] [MeasurableEq E] [MeasurableSpace Ω] {P : ProbabilityTheory.Kernel E E}
  {Q : ProbabilityTheory.Kernel (E × E) (E × E)} {π₀ : MeasureTheory.Measure E} {μ : MeasureTheory.Measure Ω}
  [MeasureTheory.IsProbabilityMeasure π₀] (hW : Telescopic.IsReplicate P Q π₀ L μ W) {S : Finset ℕ} {h : E → ℝ}
  (hH : MeasureTheory.MemLp (Telescopic.replicateEstimate S L W h) (2 : ENNReal) μ) (c : ℕ)
  (hpos : μ {ω | Telescopic.meetingTime L W ω ≤ ↑c} ≠ (0 : ENNReal)) :
  |∫ (ω : Ω), Telescopic.replicateEstimate S L W h ω ∂μ[|{ω | Telescopic.meetingTime L W ω ≤ ↑c}] -
        ∫ (ω : Ω), Telescopic.replicateEstimate S L W h ω ∂μ| ≤
    √(ProbabilityTheory.variance (Telescopic.replicateEstimate S L W h) μ) *
      √(μ.real {ω | ↑c < Telescopic.meetingTime L W ω} / μ.real {ω | Telescopic.meetingTime L W ω ≤ ↑c})
```

Rests on: `Telescopic.IsReplicate`, `Telescopic.laneStep`, `Telescopic.replicateEstimate`, `Telescopic.estimate`, `Telescopic.lagCount`, `Telescopic.lagDiff`, `Telescopic.meetingTime`, `Telescopic.pathX`, `Telescopic.pathY`

## Telescopic.Meeting.Example

### `Telescopic.Example.tilt`
<!-- Telescopic.Example.tilt | 16222303128058893803 | 10731089282443173361 -->

The weight `1 / 2 + u` at the point `u` of `[0, 1]`.

```lean
Telescopic.Example.tilt (u : ↑unitInterval) : ENNReal :=
  ENNReal.ofReal ((1 / 2 : ℝ) + ↑u)
```

### `Telescopic.Example.spike`
<!-- Telescopic.Example.spike | 9443602971710086639 | 16367421947159269437 -->

The weight `u ^ (-1 / 2)` at the point `u` of `[0, 1]`, which has no upper bound. Lean gives it
the value 0 at `u = 0`.

```lean
Telescopic.Example.spike (u : ↑unitInterval) : ENNReal :=
  ENNReal.ofReal (↑u ^ (-1 / 2 : ℝ))
```

### `Telescopic.Example.tiltStep`
<!-- Telescopic.Example.tiltStep | 7651493822836360639 | 17782934564256336745 -->

The independence kernel that proposes uniformly on `[0, 1]` and has the weights `tilt`.

```lean
Telescopic.Example.tiltStep : ProbabilityTheory.Kernel ↑unitInterval ↑unitInterval :=
  Telescopic.independence MeasureTheory.volume fun e => Telescopic.Example.tilt e.2 / Telescopic.Example.tilt e.1
```

Rests on: `Telescopic.independence`, `Telescopic.metropolis`, `Telescopic.moved`, `Telescopic.settle`, `Telescopic.Example.tilt`

### `Telescopic.Example.tiltPair`
<!-- Telescopic.Example.tiltPair | 13474288390233027012 | 7040718630293608484 -->

The coupled step of `tiltStep`, with a shared proposal and a shared uniform.

```lean
Telescopic.Example.tiltPair : ProbabilityTheory.Kernel (↑unitInterval × ↑unitInterval) (↑unitInterval × ↑unitInterval) :=
  Telescopic.sharedIndependence MeasureTheory.volume fun e => Telescopic.Example.tilt e.2 / Telescopic.Example.tilt e.1
```

Rests on: `Telescopic.sharedIndependence`, `Telescopic.coupledMetropolis`, `Telescopic.moved`, `Telescopic.sharedUniform`, `Telescopic.both`, `Telescopic.settle`, `Telescopic.common`, `Telescopic.Example.tilt`

### `Telescopic.Example.exists_bounded_weights`
<!-- Telescopic.Example.exists_bounded_weights | 1204006131181475677 | 4977858239642998644 -->

An example with bounded weights. The proposal is uniform on `[0, 1]` and the target has the
density `1 / 2 + u`, so the largest weight is `3 / 2`. For every lag and every start there is a
replicate whose chains share the proposal and the uniform, and its pair has not met `n` steps after
the lag with probability at most `(1 / 3) ^ n`.

```lean
Telescopic.Example.exists_bounded_weights (π₀ : MeasureTheory.Measure ↑unitInterval)
  [MeasureTheory.IsProbabilityMeasure π₀] (L : ℕ) :
  ∃ μ,
    (Telescopic.IsReplicate Telescopic.Example.tiltStep Telescopic.Example.tiltPair π₀ L μ fun t ω => ω t) ∧
      ∀ (n : ℕ), μ {ω | ↑(n + L) < Telescopic.meetingTime L (fun t ω => ω t) ω} ≤ (1 / 3 : ENNReal) ^ n
```

Rests on: `Telescopic.IsReplicate`, `Telescopic.laneStep`, `Telescopic.Example.tiltStep`, `Telescopic.independence`, `Telescopic.metropolis`, `Telescopic.moved`, `Telescopic.settle`, `Telescopic.Example.tilt`, `Telescopic.Example.tiltPair`, `Telescopic.sharedIndependence`, `Telescopic.coupledMetropolis`, `Telescopic.sharedUniform`, `Telescopic.both`, `Telescopic.common`, `Telescopic.meetingTime`

### `Telescopic.Example.exists_unbounded_weights`
<!-- Telescopic.Example.exists_unbounded_weights | 18342520907070095979 | 15836959341315583324 -->

An example with unbounded weights. The proposal is uniform on `[0, 1]`, and the target has a
density proportional to `u ^ (-1 / 2)`. For every start that gives no mass to single points, every
lag `L ≥ 1` and every coupling there is a replicate, and no geometric rate bounds the probability
that its pair has not met.

```lean
Telescopic.Example.exists_unbounded_weights (π₀ : MeasureTheory.Measure ↑unitInterval)
  [MeasureTheory.IsProbabilityMeasure π₀] [MeasureTheory.NullSingletonClass π₀] {L : ℕ} (hL : (1 : ℕ) ≤ L)
  {Q : ProbabilityTheory.Kernel (↑unitInterval × ↑unitInterval) (↑unitInterval × ↑unitInterval)}
  [ProbabilityTheory.IsMarkovKernel Q]
  (hQ :
    Telescopic.IsCoupling
      (Telescopic.independence MeasureTheory.volume fun e =>
        Telescopic.Example.spike e.2 / Telescopic.Example.spike e.1)
      Q) :
  ∃ μ,
    (Telescopic.IsReplicate
        (Telescopic.independence MeasureTheory.volume fun e =>
          Telescopic.Example.spike e.2 / Telescopic.Example.spike e.1)
        Q π₀ L μ fun t ω => ω t) ∧
      ∀ (C ρ : ENNReal),
        C ≠ ⊤ → ρ < (1 : ENNReal) → ∃ n, C * ρ ^ n < μ {ω | ↑(n + L) < Telescopic.meetingTime L (fun t ω => ω t) ω}
```

Rests on: `Telescopic.IsCoupling`, `Telescopic.independence`, `Telescopic.metropolis`, `Telescopic.moved`, `Telescopic.settle`, `Telescopic.Example.spike`, `Telescopic.IsReplicate`, `Telescopic.laneStep`, `Telescopic.meetingTime`

### `Telescopic.Example.tiltLaw`
<!-- Telescopic.Example.tiltLaw | 2828038264137232659 | 13713602157315321004 -->

The law on `[0, 1]` with the density `1 / 2 + u`.

```lean
Telescopic.Example.tiltLaw : MeasureTheory.Measure ↑unitInterval :=
  MeasureTheory.volume.withDensity Telescopic.Example.tilt
```

Rests on: `Telescopic.Example.tilt`

### `Telescopic.Example.exists_distance_and_cap`
<!-- Telescopic.Example.exists_distance_and_cap | 12565021446130371738 | 2517178809806156484 -->

An example for the distances and the cap. The chain is the one of `exists_bounded_weights`,
started from the uniform law. For every lag `L ≥ 1`, every nonempty set of averaged times and every
cap `c > L` that is at least each of them, there is a replicate whose pair is stopped at the cap
with a probability strictly between 0 and 1. It satisfies the total variation bound and, for the
function `u`, the Wasserstein bound at every time. It also satisfies both bounds on the bias that
the cap causes in the estimate of the mean of `u`.

```lean
Telescopic.Example.exists_distance_and_cap {L : ℕ} (hL : (1 : ℕ) ≤ L) {S : Finset ℕ} (hS : S.Nonempty) {c : ℕ}
  (hc : ∀ l ∈ S, l ≤ c) (hLc : L < c) :
  ∃ μ W,
    Telescopic.IsReplicate Telescopic.Example.tiltStep Telescopic.Example.tiltPair MeasureTheory.volume L μ W ∧
      (0 : ENNReal) < μ {ω | ↑c < Telescopic.meetingTime L W ω} ∧
        μ {ω | ↑c < Telescopic.meetingTime L W ω} < (1 : ENNReal) ∧
          (∀ (t : ℕ),
              Telescopic.variation (Telescopic.chainLaw MeasureTheory.volume Telescopic.Example.tiltStep t)
                  Telescopic.Example.tiltLaw ≤
                ∑' (j : ℕ), μ {ω | ↑(t + (j + (1 : ℕ)) * L) < Telescopic.meetingTime L W ω}) ∧
            (∀ (t : ℕ),
                edist
                    (∫ (u : ↑unitInterval), ↑u ∂Telescopic.chainLaw MeasureTheory.volume Telescopic.Example.tiltStep t)
                    (∫ (u : ↑unitInterval), ↑u ∂Telescopic.Example.tiltLaw) ≤
                  ∑' (j : ℕ),
                    ∫⁻ (ω : ℕ → ↑unitInterval × ↑unitInterval),
                      edist (W (t + (j + (1 : ℕ)) * L) ω).1 (W (t + (j + (1 : ℕ)) * L) ω).2 ∂μ) ∧
              edist (∫ (ω : ℕ → ↑unitInterval × ↑unitInterval), Telescopic.cappedEstimate S L c W (fun u => ↑u) ω ∂μ)
                    (∫ (u : ↑unitInterval), ↑u ∂Telescopic.Example.tiltLaw) ≤
                  (2 : ENNReal) * ∑' (j : ℕ), μ {ω | ↑(c + j * L) < Telescopic.meetingTime L W ω} ∧
                |∫ (ω : ℕ → ↑unitInterval × ↑unitInterval),
                        Telescopic.replicateEstimate S L W (fun u => ↑u)
                          ω ∂μ[|{ω | Telescopic.meetingTime L W ω ≤ ↑c}] -
                      ∫ (u : ↑unitInterval), ↑u ∂Telescopic.Example.tiltLaw| ≤
                  √(ProbabilityTheory.variance (Telescopic.replicateEstimate S L W fun u => ↑u) μ) *
                    √(μ.real {ω | ↑c < Telescopic.meetingTime L W ω} / μ.real {ω | Telescopic.meetingTime L W ω ≤ ↑c})
```

Rests on: `Telescopic.IsReplicate`, `Telescopic.laneStep`, `Telescopic.Example.tiltStep`, `Telescopic.independence`, `Telescopic.metropolis`, `Telescopic.moved`, `Telescopic.settle`, `Telescopic.Example.tilt`, `Telescopic.Example.tiltPair`, `Telescopic.sharedIndependence`, `Telescopic.coupledMetropolis`, `Telescopic.sharedUniform`, `Telescopic.both`, `Telescopic.common`, `Telescopic.meetingTime`, `Telescopic.variation`, `Telescopic.chainLaw`, `Telescopic.Example.tiltLaw`, `Telescopic.cappedEstimate`, `Telescopic.estimate`, `Telescopic.lagCount`, `Telescopic.lagDiff`, `Telescopic.pathX`, `Telescopic.pathY`, `Telescopic.replicateEstimate`

### `Telescopic.Example.flipChain`
<!-- Telescopic.Example.flipChain | 9366471292312761471 | 14940230034233624461 -->

The chain on two states that changes its state with probability `δ`.

```lean
Telescopic.Example.flipChain (δ : ↑unitInterval) : ProbabilityTheory.Kernel Bool Bool :=
  ProbabilityTheory.Kernel.ofFunOfCountable fun b =>
  MeasureTheory.Measure.map (fun u => if u < δ then !b else b) MeasureTheory.volume
```

### `Telescopic.Example.coin`
<!-- Telescopic.Example.coin | 4370064259718370123 | 18286585259385404604 -->

The uniform law on two states.

```lean
Telescopic.Example.coin : MeasureTheory.Measure Bool :=
  (1 / 2 : ENNReal) • MeasureTheory.Measure.dirac true + (1 / 2 : ENNReal) • MeasureTheory.Measure.dirac false
```

### `Telescopic.Example.exists_slow_chain`
<!-- Telescopic.Example.exists_slow_chain | 4759090840708002978 | 11917190417806968682 -->

An example of a slow chain. Two chains on two states start independently and uniformly, and each
changes its state with probability `δ` at every step. For every coupling, one of which moves the
chains independently, there is a replicate. The probability that its pair has not met `n` steps
after the lag is at least `1 / 2 - δ (2 n + L)`.

```lean
Telescopic.Example.exists_slow_chain (δ : ↑unitInterval) {Q : ProbabilityTheory.Kernel (Bool × Bool) (Bool × Bool)}
  [ProbabilityTheory.IsMarkovKernel Q] (hQ : Telescopic.IsCoupling (Telescopic.Example.flipChain δ) Q) (L : ℕ) :
  ∃ μ,
    (Telescopic.IsReplicate (Telescopic.Example.flipChain δ) Q Telescopic.Example.coin L μ fun t ω => ω t) ∧
      MeasureTheory.Measure.map (fun ω => ω (0 : ℕ)) μ = Telescopic.Example.coin.prod Telescopic.Example.coin ∧
        ∀ (n : ℕ),
          (1 / 2 : ENNReal) ≤
            μ {ω | ↑(n + L) < Telescopic.meetingTime L (fun t ω => ω t) ω} +
              ENNReal.ofReal ↑δ * ((2 : ENNReal) * ↑n + ↑L)
```

Rests on: `Telescopic.IsCoupling`, `Telescopic.Example.flipChain`, `Telescopic.IsReplicate`, `Telescopic.laneStep`, `Telescopic.Example.coin`, `Telescopic.meetingTime`
