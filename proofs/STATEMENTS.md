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
<!-- Telescopic.IsReplicate.abs_integral_dropped_sub_le | 5864023153163676339 | 1838030397990637286 -->

**The bias of the average over the pairs that met.** Let the estimate have a finite variance,
and let some pairs meet by the cap `c`. The mean of the estimate over the pairs that met by then
differs from the mean over all pairs by at most the standard deviation of the estimate times the
square root of `ℙ(τ > c) / ℙ(τ ≤ c)`.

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

## Telescopic.Convergence.Meeting

### `Telescopic.MeetsLocally`
<!-- Telescopic.MeetsLocally | 17484180354818245482 | 4594430978824780984 -->

**Chains can meet from most states.** For every `δ > 0` there are a measurable set `C` and an
`ε > 0` such that `C` misses at most `δ` of the mass of `π`, and from any two different states in
`C` one coupled step `Q` makes the chains equal with probability at least `ε`. Nothing is asked of
equal states, of states outside `C`, or of how `ε` depends on `δ`.

```lean
Telescopic.MeetsLocally.{u_1} {E : Type u_1} [MeasurableSpace E] (Q : ProbabilityTheory.Kernel (E × E) (E × E))
  (π : MeasureTheory.Measure E) : Prop :=
  ∀ (δ : ENNReal),
  δ ≠ (0 : ENNReal) →
    ∃ C, MeasurableSet C ∧ π Cᶜ ≤ δ ∧ ∃ ε, ε ≠ (0 : ENNReal) ∧ ∀ x ∈ C, ∀ y ∈ C, x ≠ y → ε ≤ (Q (x, y)) {z | z.1 = z.2}
```

### `Telescopic.IsReplicate.tendsto_measure_lt_meetingTime`
<!-- Telescopic.IsReplicate.tendsto_measure_lt_meetingTime | 3388357935046829389 | 11868116394925162272 -->

**Pairs meet when the chain converges.** Suppose that the coupling moves each chain by `P`, that
chains can meet from most states of `π` (`MeetsLocally`), and that the law of the chain from `π₀`
converges to `π` in total variation. Then the probability that a pair has not met by time `t`
converges to 0, for every lag, `L = 0` included. The two initial states may depend on each other.

Proof: a pair is outside `C × C` with probability at most `2 δ` plus terms that vanish, so the
probability `u` of not having met falls by at least `ε (u - 2 δ)` at each step in the limit. Its
limit is therefore at most `2 δ`, for every `δ`.

```lean
Telescopic.IsReplicate.tendsto_measure_lt_meetingTime.{u_1, u_2} {E : Type u_1} [MeasurableSpace E] [MeasurableEq E]
  {Ω : Type u_2} [MeasurableSpace Ω] {P : ProbabilityTheory.Kernel E E} {Q : ProbabilityTheory.Kernel (E × E) (E × E)}
  {π₀ π : MeasureTheory.Measure E} {L : ℕ} {μ : MeasureTheory.Measure Ω} {W : ℕ → Ω → E × E}
  [ProbabilityTheory.IsMarkovKernel P] [ProbabilityTheory.IsMarkovKernel Q] [MeasureTheory.IsProbabilityMeasure π₀]
  (hQ : Telescopic.IsCoupling P Q) (hW : Telescopic.IsReplicate P Q π₀ L μ W) (hloc : Telescopic.MeetsLocally Q π)
  (hlim :
    Filter.Tendsto (fun t => Telescopic.variation (Telescopic.chainLaw π₀ P t) π) Filter.atTop (nhds (0 : ENNReal))) :
  Filter.Tendsto (fun t => μ {ω | ↑t < Telescopic.meetingTime L W ω}) Filter.atTop (nhds (0 : ENNReal))
```

Rests on: `Telescopic.IsCoupling`, `Telescopic.IsReplicate`, `Telescopic.laneStep`, `Telescopic.MeetsLocally`, `Telescopic.variation`, `Telescopic.chainLaw`, `Telescopic.meetingTime`

### `Telescopic.IsReplicate.ae_meetingTime_ne_top_of_variation`
<!-- Telescopic.IsReplicate.ae_meetingTime_ne_top_of_variation | 2209799161751873656 | 11133593765839947898 -->

**Pairs meet with probability 1** under the conditions of
`IsReplicate.tendsto_measure_lt_meetingTime`.

```lean
Telescopic.IsReplicate.ae_meetingTime_ne_top_of_variation.{u_1, u_2} {E : Type u_1} [MeasurableSpace E] [MeasurableEq E]
  {Ω : Type u_2} [MeasurableSpace Ω] {P : ProbabilityTheory.Kernel E E} {Q : ProbabilityTheory.Kernel (E × E) (E × E)}
  {π₀ π : MeasureTheory.Measure E} {L : ℕ} {μ : MeasureTheory.Measure Ω} {W : ℕ → Ω → E × E}
  [ProbabilityTheory.IsMarkovKernel P] [ProbabilityTheory.IsMarkovKernel Q] [MeasureTheory.IsProbabilityMeasure π₀]
  (hQ : Telescopic.IsCoupling P Q) (hW : Telescopic.IsReplicate P Q π₀ L μ W) (hloc : Telescopic.MeetsLocally Q π)
  (hlim :
    Filter.Tendsto (fun t => Telescopic.variation (Telescopic.chainLaw π₀ P t) π) Filter.atTop (nhds (0 : ENNReal))) :
  ∀ᵐ (ω : Ω) ∂μ, Telescopic.meetingTime L W ω ≠ ⊤
```

Rests on: `Telescopic.IsCoupling`, `Telescopic.IsReplicate`, `Telescopic.laneStep`, `Telescopic.MeetsLocally`, `Telescopic.variation`, `Telescopic.chainLaw`, `Telescopic.meetingTime`

### `Telescopic.IsReplicate.tendsto_measure_lt_meetingTime_stationary`
<!-- Telescopic.IsReplicate.tendsto_measure_lt_meetingTime_stationary | 8215698848582931375 | 8624878560617255102 -->

**Two chains started from the target meet.** If `P` leaves the probability `π` invariant, the
coupling moves each chain by `P` and chains can meet from most states of `π`, then two chains
started from `π` and coupled without a lag meet with probability 1. The probability that they have
not met by time `t` converges to 0, which is the hypothesis of
`IsReplicate.tendsto_integral_chainLaw` and `IsReplicate.tendsto_chainLaw`.

```lean
Telescopic.IsReplicate.tendsto_measure_lt_meetingTime_stationary.{u_1, u_2} {E : Type u_1} [MeasurableSpace E]
  [MeasurableEq E] {Ω : Type u_2} [MeasurableSpace Ω] {P : ProbabilityTheory.Kernel E E}
  {Q : ProbabilityTheory.Kernel (E × E) (E × E)} {π : MeasureTheory.Measure E} {μ : MeasureTheory.Measure Ω}
  {W : ℕ → Ω → E × E} [ProbabilityTheory.IsMarkovKernel P] [ProbabilityTheory.IsMarkovKernel Q]
  [MeasureTheory.IsProbabilityMeasure π] (hQ : Telescopic.IsCoupling P Q)
  (hW : Telescopic.IsReplicate P Q π (0 : ℕ) μ W) (hπ : π.bind ⇑P = π) (hloc : Telescopic.MeetsLocally Q π) :
  Filter.Tendsto (fun t => μ {ω | ↑t < Telescopic.meetingTime (0 : ℕ) W ω}) Filter.atTop (nhds (0 : ENNReal))
```

Rests on: `Telescopic.IsCoupling`, `Telescopic.IsReplicate`, `Telescopic.laneStep`, `Telescopic.MeetsLocally`, `Telescopic.meetingTime`

### `Telescopic.tendsto_variation_chainLaw`
<!-- Telescopic.tendsto_variation_chainLaw | 348680228826980518 | 3719841190368275020 -->

**The law of the chain converges in total variation.** Suppose that `P` leaves the probability
`π` invariant, that a coupling that moves each chain by `P` can make chains meet from most states of
`π` (`MeetsLocally`), and that the mass of the part of the law of the chain that is singular with
respect to `π` converges to 0. Then the total variation distance from the law of the chain at time
`t` to `π` converges to 0. No bound on the density of `π₀` is needed, and no rate is claimed.

Proof: from some time on, the law of the chain is at most `K π` for a finite `K`, up to a part of
mass at most `2 δ`. Start a second chain from `π`. The unmet pairs then have mass at most `2 δ` plus
`K` times the probability that two chains started from `π` have not met, which vanishes.

```lean
Telescopic.tendsto_variation_chainLaw.{u_1} {E : Type u_1} [MeasurableSpace E] [MeasurableEq E]
  {P : ProbabilityTheory.Kernel E E} {Q : ProbabilityTheory.Kernel (E × E) (E × E)} {π₀ π : MeasureTheory.Measure E}
  [ProbabilityTheory.IsMarkovKernel P] [ProbabilityTheory.IsMarkovKernel Q] [MeasureTheory.IsProbabilityMeasure π₀]
  [MeasureTheory.IsProbabilityMeasure π] (hQ : Telescopic.IsCoupling P Q) (hπ : π.bind ⇑P = π)
  (hloc : Telescopic.MeetsLocally Q π)
  (hsing :
    Filter.Tendsto (fun t => ((Telescopic.chainLaw π₀ P t).singularPart π) Set.univ) Filter.atTop
      (nhds (0 : ENNReal))) :
  Filter.Tendsto (fun t => Telescopic.variation (Telescopic.chainLaw π₀ P t) π) Filter.atTop (nhds (0 : ENNReal))
```

Rests on: `Telescopic.IsCoupling`, `Telescopic.MeetsLocally`, `Telescopic.chainLaw`, `Telescopic.variation`

### `Telescopic.tendsto_variation_chainLaw_iff`
<!-- Telescopic.tendsto_variation_chainLaw_iff | 16830600658860416229 | 12969143760251383967 -->

**Which starts converge.** Under the conditions of `tendsto_variation_chainLaw` on the kernel
and the coupling, the law of the chain from `π₀` converges to `π` in total variation exactly when
the mass of its part that is singular with respect to `π` converges to 0.

```lean
Telescopic.tendsto_variation_chainLaw_iff.{u_1} {E : Type u_1} [MeasurableSpace E] [MeasurableEq E]
  {P : ProbabilityTheory.Kernel E E} {Q : ProbabilityTheory.Kernel (E × E) (E × E)} {π₀ π : MeasureTheory.Measure E}
  [ProbabilityTheory.IsMarkovKernel P] [ProbabilityTheory.IsMarkovKernel Q] [MeasureTheory.IsProbabilityMeasure π₀]
  [MeasureTheory.IsProbabilityMeasure π] (hQ : Telescopic.IsCoupling P Q) (hπ : π.bind ⇑P = π)
  (hloc : Telescopic.MeetsLocally Q π) :
  Filter.Tendsto (fun t => Telescopic.variation (Telescopic.chainLaw π₀ P t) π) Filter.atTop (nhds (0 : ENNReal)) ↔
    Filter.Tendsto (fun t => ((Telescopic.chainLaw π₀ P t).singularPart π) Set.univ) Filter.atTop (nhds (0 : ENNReal))
```

Rests on: `Telescopic.IsCoupling`, `Telescopic.MeetsLocally`, `Telescopic.variation`, `Telescopic.chainLaw`

### `Telescopic.tendsto_variation_chainLaw_of_ac`
<!-- Telescopic.tendsto_variation_chainLaw_of_ac | 6657034243058220743 | 1815387903938367154 -->

**Convergence from every start with a density.** Under the conditions of
`tendsto_variation_chainLaw` on the kernel and the coupling, the law of the chain converges to `π`
in total variation from every `π₀` that is absolutely continuous with respect to `π`. The density
of `π₀` need not be bounded.

```lean
Telescopic.tendsto_variation_chainLaw_of_ac.{u_1} {E : Type u_1} [MeasurableSpace E] [MeasurableEq E]
  {P : ProbabilityTheory.Kernel E E} {Q : ProbabilityTheory.Kernel (E × E) (E × E)} {π₀ π : MeasureTheory.Measure E}
  [ProbabilityTheory.IsMarkovKernel P] [ProbabilityTheory.IsMarkovKernel Q] [MeasureTheory.IsProbabilityMeasure π₀]
  [MeasureTheory.IsProbabilityMeasure π] (hQ : Telescopic.IsCoupling P Q) (hπ : π.bind ⇑P = π)
  (hloc : Telescopic.MeetsLocally Q π) (hπ₀ : π₀.AbsolutelyContinuous π) :
  Filter.Tendsto (fun t => Telescopic.variation (Telescopic.chainLaw π₀ P t) π) Filter.atTop (nhds (0 : ENNReal))
```

Rests on: `Telescopic.IsCoupling`, `Telescopic.MeetsLocally`, `Telescopic.variation`, `Telescopic.chainLaw`

## Telescopic.Convergence.Start

### `Telescopic.tendsto_singularPart_chainLaw`
<!-- Telescopic.tendsto_singularPart_chainLaw | 6938447178086639734 | 4758878729125131744 -->

**The part without a density vanishes.** Let `P` leave `π` invariant. Suppose that from `π₀`-
almost every state, a step reaches a set of probability 0 under `π` only by staying in place, and
that a state which has probability 0 under `π` is not absorbing. Then the mass of the part of the
law of the chain that is singular with respect to `π` converges to 0. The conditions are only on the
states where the chain starts.

Proof: the singular part at time `t` is at most the law of the chains that have not moved in `t`
steps, which has mass `∫ P(x, {x}) ^ t dπ₀(x)`.

```lean
Telescopic.tendsto_singularPart_chainLaw.{u_1} {E : Type u_1} [MeasurableSpace E] [MeasurableEq E]
  {P : ProbabilityTheory.Kernel E E} [ProbabilityTheory.IsMarkovKernel P] {π₀ π : MeasureTheory.Measure E}
  [MeasureTheory.IsFiniteMeasure π₀] (hπ : π.bind ⇑P = π)
  (hac : ∀ (s : Set E), MeasurableSet s → π s = (0 : ENNReal) → ∀ᵐ (x : E) ∂π₀, (P x) (s \ {x}) = (0 : ENNReal))
  (hmove : ∀ᵐ (x : E) ∂π₀, π {x} = (0 : ENNReal) → (P x) {x} ≠ (1 : ENNReal)) :
  Filter.Tendsto (fun t => ((Telescopic.chainLaw π₀ P t).singularPart π) Set.univ) Filter.atTop (nhds (0 : ENNReal))
```

Rests on: `Telescopic.chainLaw`

### `Telescopic.tendsto_singularPart_of_escape`
<!-- Telescopic.tendsto_singularPart_of_escape | 18277299231509099905 | 11369399841173828906 -->

**When every step can leave a set of probability 0.** Let `P` leave the probability `π`
invariant. Suppose that the chain starts in a set `A` that it never leaves, and that there is an
`a > 0` such that from every state in `A`, and for every set `s` of probability 0 under `π`, one
step ends outside `s` with probability at least `a`. Then the mass of the part of the law of the
chain that is singular with respect to `π` converges to 0.

Proof: a step from the part with a density keeps a density, so the singular part loses at least the
share `a` of its mass in each step.

```lean
Telescopic.tendsto_singularPart_of_escape.{u_1} {E : Type u_1} [MeasurableSpace E] {P : ProbabilityTheory.Kernel E E}
  [ProbabilityTheory.IsMarkovKernel P] {π₀ π : MeasureTheory.Measure E} [MeasureTheory.IsProbabilityMeasure π₀]
  [MeasureTheory.IsProbabilityMeasure π] (hπ : π.bind ⇑P = π) {A : Set E} (hstart : ∀ᵐ (x : E) ∂π₀, x ∈ A)
  (hA : MeasurableSet A) (hstay : ∀ x ∈ A, (P x) Aᶜ = (0 : ENNReal)) {a : ENNReal} (ha : a ≠ (0 : ENNReal))
  (hesc : ∀ x ∈ A, ∀ (s : Set E), MeasurableSet s → π s = (0 : ENNReal) → a ≤ (P x) sᶜ) :
  Filter.Tendsto (fun t => ((Telescopic.chainLaw π₀ P t).singularPart π) Set.univ) Filter.atTop (nhds (0 : ENNReal))
```

Rests on: `Telescopic.chainLaw`

### `Telescopic.metropolis_moves`
<!-- Telescopic.metropolis_moves | 17776546381924652897 | 15390187859422268095 -->

The two conditions of `tendsto_singularPart_chainLaw` for a Metropolis kernel that proposes the
next state itself. The proposal law `κ x` and the reference measure `m` have the same sets of
measure 0, and the ratio `r (x, y)` is positive exactly where the target density `f` is. Then a step
from `x` reaches a set of probability 0 under the target only by staying in place. If `x` itself has
probability 0 under the target, and the target is not zero, the step moves with positive
probability.

```lean
Telescopic.metropolis_moves.{u_1} {X : Type u_1} [MeasurableSpace X] [MeasurableEq X] {κ : ProbabilityTheory.Kernel X X}
  [ProbabilityTheory.IsMarkovKernel κ] {m : MeasureTheory.Measure X} [MeasureTheory.SFinite m] {f : X → ENNReal}
  (hf : Measurable f) (hf0 : ∫⁻ (y : X), f y ∂m ≠ (0 : ENNReal)) {r : X × X → ENNReal} (hr : Measurable r) {x : X}
  (h1 : (κ x).AbsolutelyContinuous m) (h2 : m.AbsolutelyContinuous (κ x))
  (hrf : ∀ (y : X), r (x, y) ≠ (0 : ENNReal) ↔ f y ≠ (0 : ENNReal)) :
  (∀ (s : Set X),
      MeasurableSet s →
        (m.withDensity f) s = (0 : ENNReal) → ((Telescopic.metropolis κ Prod.snd r) x) (s \ {x}) = (0 : ENNReal)) ∧
    ((m.withDensity f) {x} = (0 : ENNReal) → ((Telescopic.metropolis κ Prod.snd r) x) {x} ≠ (1 : ENNReal))
```

Rests on: `Telescopic.metropolis`, `Telescopic.moved`, `Telescopic.settle`

## Telescopic.Convergence.Local

### `Telescopic.setLIntegral_min_le_of_isMaximal`
<!-- Telescopic.setLIntegral_min_le_of_isMaximal | 5524206372611111185 | 17526862271435609885 -->

**Where the equal draws of a maximal coupling fall.** Let `γ` be a maximal coupling of two laws
with densities `p` and `q` with respect to `m`. The two draws are equal and fall in `t` with
probability at least the integral of `min(p, q)` over `t`.

```lean
Telescopic.setLIntegral_min_le_of_isMaximal.{u_2} {B : Type u_2} [MeasurableSpace B] [MeasurableEq B]
  {γ : MeasureTheory.Measure (B × B)} [MeasureTheory.IsFiniteMeasure γ] {m : MeasureTheory.Measure B}
  {p q : B → ENNReal} (hp : Measurable p) (hq : Measurable q)
  (h1 : MeasureTheory.Measure.map Prod.fst γ = m.withDensity p)
  (h2 : MeasureTheory.Measure.map Prod.snd γ = m.withDensity q) (hγ : Telescopic.IsMaximal γ) {t : Set B}
  (ht : MeasurableSet t) : ∫⁻ (z : B) in t, min (p z) (q z) ∂m ≤ γ {z | z.1 = z.2 ∧ z.1 ∈ t}
```

Rests on: `Telescopic.IsMaximal`, `Telescopic.overlap`

### `Telescopic.meetsLocally_coupledMetropolis`
<!-- Telescopic.meetsLocally_coupledMetropolis | 9297416864741687823 | 10873474990207782852 -->

**Metropolis steps can meet from most states.** The target has the density `f` with respect to
`m` and a finite, positive mass. Both chains propose the next state itself, from the coupling `Γ`,
and accept by the ratio `r` with one uniform. Suppose that for every `δ > 0` there are a set `C`,
which misses at most `δ` of the target, and an `a > 0` such that for all `x` and `y` in `C`

* the two proposals from `x` and `y` are equal and fall in `t` with probability at least `a m(t)`,
  for every measurable part `t` of `C`, and
* the ratio at a proposal `z` in `C` is at least `a f(z) / f(x)`.

Then chains can meet from most states of the target.

```lean
Telescopic.meetsLocally_coupledMetropolis.{u_1} {X : Type u_1} [MeasurableSpace X] [MeasurableEq X]
  {m : MeasureTheory.Measure X} {f : X → ENNReal} (hf : Measurable f) (hf0 : ∫⁻ (x : X), f x ∂m ≠ (0 : ENNReal))
  (hf1 : ∫⁻ (x : X), f x ∂m ≠ ⊤) {Γ : ProbabilityTheory.Kernel (X × X) (X × X)} [ProbabilityTheory.IsSFiniteKernel Γ]
  {r : X × X → ENNReal} (hr : Measurable r)
  (h :
    ∀ (δ : ENNReal),
      δ ≠ (0 : ENNReal) →
        ∃ C,
          MeasurableSet C ∧
            (m.withDensity f) Cᶜ ≤ δ ∧
              ∃ a,
                a ≠ (0 : ENNReal) ∧
                  ∀ x ∈ C,
                    ∀ y ∈ C,
                      (∀ t ⊆ C, MeasurableSet t → a * m t ≤ (Γ (x, y)) {z | z.1 = z.2 ∧ z.1 ∈ t}) ∧
                        ∀ z ∈ C, a * (f z / f x) ≤ r (x, z)) :
  Telescopic.MeetsLocally (Telescopic.coupledMetropolis Γ Prod.snd r) (m.withDensity f)
```

Rests on: `Telescopic.MeetsLocally`, `Telescopic.coupledMetropolis`, `Telescopic.moved`, `Telescopic.sharedUniform`, `Telescopic.both`, `Telescopic.settle`

### `Telescopic.MeetsLocally.family`
<!-- Telescopic.MeetsLocally.family | 7310849942284923678 | 9004352643299893714 -->

**One component of a mixture is enough.** Let a mixture of finitely or countably many kernels
give both chains the same component `i`, chosen by the weights `γ`. If chains can meet from most
states of `π` under the coupled step of one component with positive weight, they can do so
under the mixture, whatever the other components do.

```lean
Telescopic.MeetsLocally.family.{u_1, u_3} {X : Type u_1} [MeasurableSpace X] [MeasurableEq X] {ι : Type u_3}
  [Countable ι] [MeasurableSpace ι] [MeasurableSingletonClass ι] {γ : MeasureTheory.Measure ι} [MeasureTheory.SFinite γ]
  {Q : ι → ProbabilityTheory.Kernel (X × X) (X × X)} {π : MeasureTheory.Measure X} {i : ι} (hi : γ {i} ≠ (0 : ENNReal))
  (h : Telescopic.MeetsLocally (Q i) π) : Telescopic.MeetsLocally (Telescopic.mixture γ (Telescopic.family Q)) π
```

Rests on: `Telescopic.MeetsLocally`, `Telescopic.mixture`, `Telescopic.family`

### `Telescopic.langevinResidual`
<!-- Telescopic.langevinResidual | 6444046731756572001 | 17513090943469186447 -->

The residual `z` with which the Langevin proposal from the state `x` is `y`, from the pair
`e = (x, y)`: `B⁻¹ (y - x) - h(x) / 2`.

```lean
Telescopic.langevinResidual.{u_1} {E : Type u_1} [NormedAddCommGroup E] [InnerProductSpace ℝ E] (B : E ≃L[ℝ] E)
  (h : E → E) (e : E × E) : E :=
  B.symm (e.2 - e.1) - (1 / 2 : ℝ) • h e.1
```

### `Telescopic.langevinDensity`
<!-- Telescopic.langevinDensity | 11389704574702010526 | 7871983965040566540 -->

The density at `y` of the Langevin proposal from `x`, for the pair `e = (x, y)`. It is the
standard Gaussian density at the residual, divided by the absolute value of the determinant of
`B`.

```lean
Telescopic.langevinDensity.{u_1} {E : Type u_1} [NormedAddCommGroup E] [InnerProductSpace ℝ E] (B : E ≃L[ℝ] E)
  (h : E → E) (e : E × E) : NNReal :=
  |(LinearMap.det ↑↑B)⁻¹|.toNNReal * Telescopic.gaussianWeight (Telescopic.langevinResidual B h e)
```

Rests on: `Telescopic.gaussianWeight`, `Telescopic.langevinResidual`

### `Telescopic.langevinMoveRatio`
<!-- Telescopic.langevinMoveRatio | 11890694879159765108 | 7991560650456000219 -->

The acceptance ratio of the Langevin step as a function of the state `x` and the proposal `y`,
for the pair `e = (x, y)`.

```lean
Telescopic.langevinMoveRatio.{u_1} {E : Type u_1} [NormedAddCommGroup E] [InnerProductSpace ℝ E] (B : E ≃L[ℝ] E)
  (h : E → E) (f : E → ENNReal) (e : E × E) : ENNReal :=
  Telescopic.langevinRatio (↑B) h f (e.1, Telescopic.langevinResidual B h e)
```

Rests on: `Telescopic.langevinRatio`, `Telescopic.langevinProposal`, `Telescopic.langevinResidual`

### `Telescopic.langevinProposal_eq_withDensity`
<!-- Telescopic.langevinProposal_eq_withDensity | 8657286937151104573 | 2846725073863851013 -->

The Langevin proposal from `x` has the density `langevinDensity` with respect to Lebesgue
measure.

```lean
Telescopic.langevinProposal_eq_withDensity.{u_1} {E : Type u_1} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
  [FiniteDimensional ℝ E] [MeasurableSpace E] [BorelSpace E] (B : E ≃L[ℝ] E) {h : E → E} (hh : Measurable h) (x : E) :
  (Telescopic.moved (ProbabilityTheory.Kernel.const E (ProbabilityTheory.stdGaussian E))
        (Telescopic.langevinProposal (↑B) h))
      x =
    MeasureTheory.volume.withDensity fun y => ↑(Telescopic.langevinDensity B h (x, y))
```

Rests on: `Telescopic.moved`, `Telescopic.langevinProposal`, `Telescopic.langevinDensity`, `Telescopic.gaussianWeight`, `Telescopic.langevinResidual`

### `Telescopic.rejectionLangevin`
<!-- Telescopic.rejectionLangevin | 17457095948246790394 | 16932924981679579469 -->

The coupled Langevin step with the rejection coupling of the two proposals, for a cap `η ≤ 1`.
`RandomWalk(coupling="maximal")` runs it with `h = 0` and `η = 1`. Both chains use one uniform to
accept.

```lean
Telescopic.rejectionLangevin.{u_1} {E : Type u_1} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]
  [MeasurableSpace E] [BorelSpace E] (B : E ≃L[ℝ] E) {h : E → E} (hh : Measurable h) {η : NNReal}
  (hη : η ≤ (1 : NNReal)) (f : E → ENNReal) : ProbabilityTheory.Kernel (E × E) (E × E) :=
  have this := ⋯;
Telescopic.coupledMetropolis (Telescopic.rejectionKernel ⋯ ⋯ hη) Prod.snd (Telescopic.langevinMoveRatio B h f)
```

Rests on: `Telescopic.moved`, `Telescopic.langevinProposal`, `Telescopic.coupledMetropolis`, `Telescopic.sharedUniform`, `Telescopic.both`, `Telescopic.settle`, `Telescopic.rejectionKernel`, `Telescopic.rejectionCoupling`, `Telescopic.rowPair`, `Telescopic.meetSet`, `Telescopic.firstHit`, `Telescopic.acceptSet`, `Telescopic.rowLaw`, `Telescopic.iid`, `Telescopic.langevinDensity`, `Telescopic.gaussianWeight`, `Telescopic.langevinResidual`, `Telescopic.langevinMoveRatio`, `Telescopic.langevinRatio`

### `Telescopic.couples_rejectionLangevin`
<!-- Telescopic.couples_rejectionLangevin | 5250031465538946314 | 17346051227911055579 -->

Each chain of the coupled Langevin step with the rejection coupling moves by the single step,
for every `η ≤ 1`. At `h = 0` this is the random walk with the maximal coupling of the code.

```lean
Telescopic.couples_rejectionLangevin.{u_1} {E : Type u_1} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
  [FiniteDimensional ℝ E] [MeasurableSpace E] [BorelSpace E] (B : E ≃L[ℝ] E) {h : E → E} {f : E → ENNReal}
  (hf : Measurable f) (hh : Measurable h) {η : NNReal} (hη : η ≤ (1 : NNReal)) :
  Telescopic.Couples (Telescopic.langevin (↑B) h f) (Telescopic.rejectionLangevin B hh hη f)
```

Rests on: `Telescopic.Couples`, `Telescopic.langevin`, `Telescopic.metropolis`, `Telescopic.moved`, `Telescopic.settle`, `Telescopic.langevinProposal`, `Telescopic.langevinRatio`, `Telescopic.rejectionLangevin`, `Telescopic.coupledMetropolis`, `Telescopic.sharedUniform`, `Telescopic.both`, `Telescopic.rejectionKernel`, `Telescopic.rejectionCoupling`, `Telescopic.rowPair`, `Telescopic.meetSet`, `Telescopic.firstHit`, `Telescopic.acceptSet`, `Telescopic.rowLaw`, `Telescopic.iid`, `Telescopic.langevinDensity`, `Telescopic.gaussianWeight`, `Telescopic.langevinResidual`, `Telescopic.langevinMoveRatio`

### `Telescopic.meetsLocally_langevin`
<!-- Telescopic.meetsLocally_langevin | 7879746768423978897 | 17503033133819923944 -->

**MALA, tamed MALA and the random walk can meet from most states.** The target has a
measurable density `f` with a finite and positive integral, normalized or not. The drift `h` is any
measurable function and `B` is invertible. The coupled step uses the reflection coupling of the
proposals and one uniform.

```lean
Telescopic.meetsLocally_langevin.{u_1} {E : Type u_1} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
  [FiniteDimensional ℝ E] [MeasurableSpace E] [BorelSpace E] (B : E ≃L[ℝ] E) {h : E → E} {f : E → ENNReal}
  (hf : Measurable f) (h0 : ∫⁻ (x : E), f x ≠ (0 : ENNReal)) (h1 : ∫⁻ (x : E), f x ≠ ⊤) (hh : Measurable h) :
  Telescopic.MeetsLocally (Telescopic.coupledLangevin h B f) (MeasureTheory.volume.withDensity f)
```

Rests on: `Telescopic.MeetsLocally`, `Telescopic.coupledLangevin`, `Telescopic.coupledMetropolis`, `Telescopic.moved`, `Telescopic.sharedUniform`, `Telescopic.both`, `Telescopic.settle`, `Telescopic.reflectionNoise`, `Telescopic.residual`, `Telescopic.meets`, `Telescopic.reflect`, `Telescopic.whitened`, `Telescopic.langevinProposal`, `Telescopic.langevinRatio`

### `Telescopic.meetsLocally_rejectionLangevin`
<!-- Telescopic.meetsLocally_rejectionLangevin | 566438357605946084 | 7433508394782445395 -->

**The same with the rejection coupling,** for every cap `0 < η ≤ 1`. With `h = 0` and `η = 1`
this is `RandomWalk(coupling="maximal")`.

```lean
Telescopic.meetsLocally_rejectionLangevin.{u_1} {E : Type u_1} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
  [FiniteDimensional ℝ E] [MeasurableSpace E] [BorelSpace E] (B : E ≃L[ℝ] E) {h : E → E} {f : E → ENNReal}
  (hf : Measurable f) (h0 : ∫⁻ (x : E), f x ≠ (0 : ENNReal)) (h1 : ∫⁻ (x : E), f x ≠ ⊤) (hh : Measurable h) {η : NNReal}
  (hη0 : η ≠ (0 : NNReal)) (hη : η ≤ (1 : NNReal)) :
  Telescopic.MeetsLocally (Telescopic.rejectionLangevin B hh hη f) (MeasureTheory.volume.withDensity f)
```

Rests on: `Telescopic.MeetsLocally`, `Telescopic.rejectionLangevin`, `Telescopic.moved`, `Telescopic.langevinProposal`, `Telescopic.coupledMetropolis`, `Telescopic.sharedUniform`, `Telescopic.both`, `Telescopic.settle`, `Telescopic.rejectionKernel`, `Telescopic.rejectionCoupling`, `Telescopic.rowPair`, `Telescopic.meetSet`, `Telescopic.firstHit`, `Telescopic.acceptSet`, `Telescopic.rowLaw`, `Telescopic.iid`, `Telescopic.langevinDensity`, `Telescopic.gaussianWeight`, `Telescopic.langevinResidual`, `Telescopic.langevinMoveRatio`, `Telescopic.langevinRatio`

### `Telescopic.meetsLocally_hmc`
<!-- Telescopic.meetsLocally_hmc | 2567410964627618823 | 10407639101231696251 -->

**HMC can meet from most states,** through its random-walk step, which it takes with positive
probability. Nothing is asked of the trajectories beyond measurability of the drift `g`. The target
has a measurable density `f` with a finite and positive integral.

```lean
Telescopic.meetsLocally_hmc.{u_1} {E : Type u_1} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]
  [MeasurableSpace E] [BorelSpace E] (B : E ≃L[ℝ] E) {f : E → ENNReal} (C : E →L[ℝ] E) (g : E → E) (n : ℕ)
  (hf : Measurable f) (h0 : ∫⁻ (x : E), f x ≠ (0 : ENNReal)) (h1 : ∫⁻ (x : E), f x ≠ ⊤) (ν : MeasureTheory.Measure ℝ)
  {γ : MeasureTheory.Measure Bool} [MeasureTheory.SFinite γ] (hγ : γ {false} ≠ (0 : ENNReal)) :
  Telescopic.MeetsLocally (Telescopic.coupledHmc C g f n B ν γ) (MeasureTheory.volume.withDensity f)
```

Rests on: `Telescopic.MeetsLocally`, `Telescopic.coupledHmc`, `Telescopic.mixture`, `Telescopic.family`, `Telescopic.coupledTrajectories`, `Telescopic.moved`, `Telescopic.trajectoryMap`, `Telescopic.settle`, `Telescopic.leap`, `Telescopic.leapRatio`, `Telescopic.coupledLangevin`, `Telescopic.coupledMetropolis`, `Telescopic.sharedUniform`, `Telescopic.both`, `Telescopic.reflectionNoise`, `Telescopic.residual`, `Telescopic.meets`, `Telescopic.reflect`, `Telescopic.whitened`, `Telescopic.langevinProposal`, `Telescopic.langevinRatio`

### `Telescopic.meetsLocally_independence`
<!-- Telescopic.meetsLocally_independence | 12686102919386052683 | 5248095021507034255 -->

**The independence kernel can meet from most states.** It proposes from the law `ν` and accepts
with the ratio of the weights `w`, which are measurable and have a finite and positive mean under
`ν`. They can be unbounded. The target is `ν` weighted by `w`. The two chains share the
proposal and the uniform.

```lean
Telescopic.meetsLocally_independence.{u_1} {X : Type u_1} [MeasurableSpace X] [MeasurableEq X]
  {ν : MeasureTheory.Measure X} [MeasureTheory.IsProbabilityMeasure ν] {w : X → ENNReal} (hw : Measurable w)
  (h0 : ∫⁻ (x : X), w x ∂ν ≠ (0 : ENNReal)) (h1 : ∫⁻ (x : X), w x ∂ν ≠ ⊤) :
  Telescopic.MeetsLocally (Telescopic.sharedIndependence ν fun e => w e.2 / w e.1) (ν.withDensity w)
```

Rests on: `Telescopic.MeetsLocally`, `Telescopic.sharedIndependence`, `Telescopic.coupledMetropolis`, `Telescopic.moved`, `Telescopic.sharedUniform`, `Telescopic.both`, `Telescopic.settle`, `Telescopic.common`

## Telescopic.Convergence.Reach

### `Telescopic.normalized`
<!-- Telescopic.normalized | 152103944551768959 | 9381678008362797782 -->

The probability measure whose density with respect to `m` is `f` divided by its integral. It is
the target of a run on the density `f`. When the integral is 0 or infinite it is not a probability
measure.

```lean
Telescopic.normalized.{u_1} {X : Type u_1} [MeasurableSpace X] (m : MeasureTheory.Measure X) (f : X → ENNReal) :
  MeasureTheory.Measure X :=
  (∫⁻ (x : X), f x ∂m)⁻¹ • m.withDensity f
```

### `Telescopic.normalized_eq`
<!-- Telescopic.normalized_eq | 7815615640278248320 | 11679010919882137354 -->

When `f` already has the integral 1, the target is the measure with the density `f`.

```lean
Telescopic.normalized_eq.{u_1} {X : Type u_1} [MeasurableSpace X] {m : MeasureTheory.Measure X} {f : X → ENNReal}
  (h : ∫⁻ (x : X), f x ∂m = (1 : ENNReal)) : Telescopic.normalized m f = m.withDensity f
```

Rests on: `Telescopic.normalized`

### `Telescopic.normalized_const_mul`
<!-- Telescopic.normalized_const_mul | 13740152591298758436 | 16166693540059362798 -->

The target does not depend on the constant that normalizes the density.

```lean
Telescopic.normalized_const_mul.{u_1} {X : Type u_1} [MeasurableSpace X] {m : MeasureTheory.Measure X} {f : X → ENNReal}
  (hf : Measurable f) {c : ENNReal} (hc : c ≠ (0 : ENNReal)) (hc' : c ≠ ⊤) :
  (Telescopic.normalized m fun x => c * f x) = Telescopic.normalized m f
```

Rests on: `Telescopic.normalized`

### `Telescopic.tendsto_variation_langevin`
<!-- Telescopic.tendsto_variation_langevin | 5221865965269879142 | 2668760098617786298 -->

**MALA, tamed MALA and the random walk converge from every start.** The target has a measurable
density `f` that is finite at every point and has a finite and positive integral, normalized or not.
The drift `h` is any measurable function and `B` is invertible. From every initial distribution, a
single point included, the law of the chain converges to the normalized target in total
variation. The start can have density 0 under the target.

```lean
Telescopic.tendsto_variation_langevin.{u_1} {E : Type u_1} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
  [FiniteDimensional ℝ E] [MeasurableSpace E] [BorelSpace E] (B : E ≃L[ℝ] E) {h : E → E} {f : E → ENNReal}
  {π₀ : MeasureTheory.Measure E} [MeasureTheory.IsProbabilityMeasure π₀] (hf : Measurable f) (hf' : ∀ (x : E), f x ≠ ⊤)
  (h0 : ∫⁻ (x : E), f x ≠ (0 : ENNReal)) (h1 : ∫⁻ (x : E), f x ≠ ⊤) (hh : Measurable h) :
  Filter.Tendsto
    (fun t =>
      Telescopic.variation (Telescopic.chainLaw π₀ (Telescopic.langevin (↑B) h f) t)
        (Telescopic.normalized MeasureTheory.volume f))
    Filter.atTop (nhds (0 : ENNReal))
```

Rests on: `Telescopic.variation`, `Telescopic.chainLaw`, `Telescopic.langevin`, `Telescopic.metropolis`, `Telescopic.moved`, `Telescopic.settle`, `Telescopic.langevinProposal`, `Telescopic.langevinRatio`, `Telescopic.normalized`

### `Telescopic.tendsto_variation_hmc`
<!-- Telescopic.tendsto_variation_hmc | 3196905699622210904 | 8907495024852825757 -->

**HMC converges when the first trajectory ends in a law with a density.** The target is as in
`tendsto_variation_langevin`, the random-walk step is taken with positive probability, and `g` is
any measurable function. Suppose that for every set `s` of volume 0, from almost every state of the
start and for almost every step size, a trajectory ends in `s` with probability 0. Then the law of
the chain converges to the normalized target in total variation. The condition is only on the states
where the chain starts, a single point for example. The factor `B` of the random walk is invertible.

```lean
Telescopic.tendsto_variation_hmc.{u_1} {E : Type u_1} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
  [FiniteDimensional ℝ E] [MeasurableSpace E] [BorelSpace E] (B : E ≃L[ℝ] E) {g : E → E} {f : E → ENNReal}
  {π₀ : MeasureTheory.Measure E} [MeasureTheory.IsProbabilityMeasure π₀] (C : E →L[ℝ] E) (n : ℕ)
  (ν : MeasureTheory.Measure ℝ) [MeasureTheory.IsProbabilityMeasure ν] (γ : MeasureTheory.Measure Bool)
  [MeasureTheory.IsProbabilityMeasure γ] (hf : Measurable f) (hf' : ∀ (x : E), f x ≠ ⊤)
  (h0 : ∫⁻ (x : E), f x ≠ (0 : ENNReal)) (h1 : ∫⁻ (x : E), f x ≠ ⊤) (hg : Measurable g) (hγ : γ {false} ≠ (0 : ENNReal))
  (hend :
    ∀ (s : Set E),
      MeasurableSet s →
        MeasureTheory.volume s = (0 : ENNReal) →
          ∀ᵐ (x : E) ∂π₀,
            ∀ᵐ (ε : ℝ) ∂ν,
              (ProbabilityTheory.stdGaussian E) {p | ((Telescopic.leap (ε • C) (ε • g))^[n] (x, p)).1 ∈ s} =
                (0 : ENNReal)) :
  Filter.Tendsto
    (fun t =>
      Telescopic.variation (Telescopic.chainLaw π₀ (Telescopic.hmc C g f n (↑B) ν γ) t)
        (Telescopic.normalized MeasureTheory.volume f))
    Filter.atTop (nhds (0 : ENNReal))
```

Rests on: `Telescopic.leap`, `Telescopic.variation`, `Telescopic.chainLaw`, `Telescopic.hmc`, `Telescopic.mixture`, `Telescopic.family`, `Telescopic.trajectories`, `Telescopic.moved`, `Telescopic.trajectoryMap`, `Telescopic.settle`, `Telescopic.leapRatio`, `Telescopic.randomWalk`, `Telescopic.metropolis`, `Telescopic.normalized`

### `Telescopic.hmc_end_one`
<!-- Telescopic.hmc_end_one | 12874094056779387914 | 9982448692565077571 -->

**One leapfrog step always ends in a law with a density,** when the factor `C` is invertible and
the step size is 0 with probability 0. The condition of `tendsto_variation_hmc` on the first
trajectory then holds for `n = 1` from every start, a single point included.

```lean
Telescopic.hmc_end_one.{u_1} {E : Type u_1} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]
  [MeasurableSpace E] [BorelSpace E] {g : E → E} {π₀ : MeasureTheory.Measure E} (ν : MeasureTheory.Measure ℝ)
  (C : E ≃L[ℝ] E) (hg : Measurable g) (hν : ν {(0 : ℝ)} = (0 : ENNReal)) (s : Set E) (hs : MeasurableSet s)
  (hs0 : MeasureTheory.volume s = (0 : ENNReal)) :
  ∀ᵐ (x : E) ∂π₀,
    ∀ᵐ (ε : ℝ) ∂ν,
      (ProbabilityTheory.stdGaussian E) {p | ((Telescopic.leap (ε • ↑C) (ε • g))^[(1 : ℕ)] (x, p)).1 ∈ s} =
        (0 : ENNReal)
```

Rests on: `Telescopic.leap`

### `Telescopic.invariant_independence`
<!-- Telescopic.invariant_independence | 5184248583219348826 | 5507561523884689835 -->

The independence kernel that proposes from `ν` and accepts with the ratio of the weights `w`
leaves `ν` weighted by `w` invariant, when `w` is measurable and has a finite mean under `ν`. The
weights can be infinite on a set of probability 0.

```lean
Telescopic.invariant_independence.{u_1} {X : Type u_1} [MeasurableSpace X] {ν : MeasureTheory.Measure X}
  [MeasureTheory.IsProbabilityMeasure ν] {w : X → ENNReal} (hw : Measurable w) (h1 : ∫⁻ (x : X), w x ∂ν ≠ ⊤) :
  (Telescopic.independence ν fun e => w e.2 / w e.1).Invariant (ν.withDensity w)
```

Rests on: `Telescopic.independence`, `Telescopic.metropolis`, `Telescopic.moved`, `Telescopic.settle`

### `Telescopic.withDensity_weight`
<!-- Telescopic.withDensity_weight | 1976136076 | 2704178012231889772 -->

**The weights give the target.** Let the proposal have the density `q` and the target the
density `f` with respect to `m`, with `q` finite, and suppose that `q` is positive at almost every
point where `f` is. Then the proposal law weighted by `f / q` is the target, with the same
normalizing constant.

```lean
Telescopic.withDensity_weight.{u_1} {X : Type u_1} [MeasurableSpace X] {m : MeasureTheory.Measure X} {f q : X → ENNReal}
  (hf : Measurable f) (hq : Measurable q) (hq' : ∀ (x : X), q x ≠ ⊤)
  (hpos : ∀ᵐ (x : X) ∂m, f x ≠ (0 : ENNReal) → q x ≠ (0 : ENNReal)) :
  ((m.withDensity q).withDensity fun x => f x / q x) = m.withDensity f
```

### `Telescopic.tendsto_variation_independence`
<!-- Telescopic.tendsto_variation_independence | 10813643307041026845 | 12381506959936693241 -->

**The independence kernel converges.** It proposes from `ν` and accepts with the ratio of the
measurable weights `w`, which have a finite and positive mean under `ν`. The law of the chain
converges to the normalized target, which is `ν` weighted by `w`, in total variation from every
start that gives probability 0 to the states of infinite weight. A chain at such a state never
moves. The weights can be unbounded.

```lean
Telescopic.tendsto_variation_independence.{u_1} {X : Type u_1} [MeasurableSpace X] [MeasurableEq X]
  {ν π₀ : MeasureTheory.Measure X} [MeasureTheory.IsProbabilityMeasure ν] [MeasureTheory.IsProbabilityMeasure π₀]
  {w : X → ENNReal} (hw : Measurable w) (h0 : ∫⁻ (x : X), w x ∂ν ≠ (0 : ENNReal)) (h1 : ∫⁻ (x : X), w x ∂ν ≠ ⊤)
  (hstart : ∀ᵐ (x : X) ∂π₀, w x ≠ ⊤) :
  Filter.Tendsto
    (fun t =>
      Telescopic.variation (Telescopic.chainLaw π₀ (Telescopic.independence ν fun e => w e.2 / w e.1) t)
        (Telescopic.normalized ν w))
    Filter.atTop (nhds (0 : ENNReal))
```

Rests on: `Telescopic.variation`, `Telescopic.chainLaw`, `Telescopic.independence`, `Telescopic.metropolis`, `Telescopic.moved`, `Telescopic.settle`, `Telescopic.normalized`

## Telescopic.Convergence.Integral

### `Telescopic.exists_maximal_coupling`
<!-- Telescopic.exists_maximal_coupling | 16185347797370705774 | 9314702218567442585 -->

**A maximal coupling of any two laws exists.** For two probability measures `P` and `Q` there is
a joint law of two draws, the first with the law `P` and the second with the law `Q`, under which
the draws differ with probability equal to the total variation distance between `P` and `Q`.

```lean
Telescopic.exists_maximal_coupling.{u_1} {B : Type u_1} [MeasurableSpace B] [MeasurableEq B]
  (P Q : MeasureTheory.Measure B) [MeasureTheory.IsProbabilityMeasure P] [MeasureTheory.IsProbabilityMeasure Q] :
  ∃ γ,
    MeasureTheory.IsProbabilityMeasure γ ∧
      MeasureTheory.Measure.map Prod.fst γ = P ∧
        MeasureTheory.Measure.map Prod.snd γ = Q ∧ γ {z | z.1 ≠ z.2} = Telescopic.variation P Q
```

Rests on: `Telescopic.variation`

### `Telescopic.enorm_integral_sub_le_variation`
<!-- Telescopic.enorm_integral_sub_le_variation | 13155880137766392168 | 9123464947405507533 -->

**Close laws give close means.** If `h` has `p > 1` moments under the probability measures `ρ`
and `σ`, then its two means differ by at most the sum of its two `p`-norms times the total variation
distance between `ρ` and `σ` to the power `1 - 1 / p`.

```lean
Telescopic.enorm_integral_sub_le_variation.{u_1, u_2} {B : Type u_1} [MeasurableSpace B] [MeasurableEq B] {F : Type u_2}
  [NormedAddCommGroup F] [NormedSpace ℝ F] {ρ σ : MeasureTheory.Measure B} [MeasureTheory.IsProbabilityMeasure ρ]
  [MeasureTheory.IsProbabilityMeasure σ] {h : B → F} {p : ENNReal} (hp : (1 : ENNReal) < p)
  (hρ : MeasureTheory.MemLp h p ρ) (hσ : MeasureTheory.MemLp h p σ) :
  ‖∫ (x : B), h x ∂ρ - ∫ (x : B), h x ∂σ‖ₑ ≤
    (MeasureTheory.eLpNorm h p ρ + MeasureTheory.eLpNorm h p σ) *
      Telescopic.variation ρ σ ^ ((1 : ℝ) - (1 : ℝ) / p.toReal)
```

Rests on: `Telescopic.variation`

### `Telescopic.tendsto_integral_of_variation`
<!-- Telescopic.tendsto_integral_of_variation | 191541967465209675 | 17884845741577434943 -->

**The mean converges when the law does.** If the laws `ρ t` converge to `π` in total variation,
and `h` has `p > 1` moments under `π` and `p`-norms under `ρ t` that are bounded in `t`, then the
mean of `h` under `ρ t` converges to its mean under `π`.

```lean
Telescopic.tendsto_integral_of_variation.{u_1, u_2} {B : Type u_1} [MeasurableSpace B] [MeasurableEq B] {F : Type u_2}
  [NormedAddCommGroup F] [NormedSpace ℝ F] {ρ : ℕ → MeasureTheory.Measure B} {π : MeasureTheory.Measure B}
  [∀ (t : ℕ), MeasureTheory.IsProbabilityMeasure (ρ t)] [MeasureTheory.IsProbabilityMeasure π]
  (hlim : Filter.Tendsto (fun t => Telescopic.variation (ρ t) π) Filter.atTop (nhds (0 : ENNReal))) {h : B → F}
  {p : ENNReal} (hp : (1 : ENNReal) < p) (hh : MeasureTheory.MemLp h p π) {M : ENNReal} (hM : M ≠ ⊤)
  (hmom : ∀ (t : ℕ), MeasureTheory.eLpNorm h p (ρ t) ≤ M) :
  Filter.Tendsto (fun t => ∫ (x : B), h x ∂ρ t) Filter.atTop (nhds (∫ (x : B), h x ∂π))
```

Rests on: `Telescopic.variation`

### `Telescopic.IsReplicate.memLp_and_integral_of_variation`
<!-- Telescopic.IsReplicate.memLp_and_integral_of_variation | 14430356493098768761 | 3372457304100809721 -->

**Unbiased, with the convergence of the law.** Suppose that the coupling moves each chain by
`P`, that the law of the chain converges to `π` in total variation, that `h` has `p > q ≥ 1` moments
under `π` and `p`-norms along the chain that are bounded in time, and that the sum over `t` of
`ℙ(τ > t) ^ (1 / q - 1 / p)` is finite. Then the estimate has a finite `q`-th moment and its mean is
the expectation of `h` under `π`, for every lag `L ≥ 1` and every nonempty averaging set.

```lean
Telescopic.IsReplicate.memLp_and_integral_of_variation.{u_1, u_2, u_3} {E : Type u_1} {Ω : Type u_2} {F : Type u_3}
  [MeasurableSpace E] [MeasurableEq E] [MeasurableSpace Ω] [NormedAddCommGroup F] [NormedSpace ℝ F]
  {P : ProbabilityTheory.Kernel E E} {Q : ProbabilityTheory.Kernel (E × E) (E × E)} {π₀ π : MeasureTheory.Measure E}
  {L : ℕ} {μ : MeasureTheory.Measure Ω} {W : ℕ → Ω → E × E} [ProbabilityTheory.IsMarkovKernel P]
  [ProbabilityTheory.IsMarkovKernel Q] [MeasureTheory.IsProbabilityMeasure π₀] [MeasureTheory.IsProbabilityMeasure π]
  (hQ : Telescopic.IsCoupling P Q) (hW : Telescopic.IsReplicate P Q π₀ L μ W)
  (hlim :
    Filter.Tendsto (fun t => Telescopic.variation (Telescopic.chainLaw π₀ P t) π) Filter.atTop (nhds (0 : ENNReal)))
  (hL : (1 : ℕ) ≤ L) {S : Finset ℕ} (hS : S.Nonempty) {h : E → F} {p q : ENNReal} (hq : (1 : ENNReal) ≤ q) (hqp : q < p)
  (hh : MeasureTheory.MemLp h p π) {M : ENNReal} (hM : M ≠ ⊤)
  (hmom : ∀ (t : ℕ), MeasureTheory.eLpNorm h p (Telescopic.chainLaw π₀ P t) ≤ M)
  (htail : ∑' (t : ℕ), μ {ω | ↑t < Telescopic.meetingTime L W ω} ^ ((1 : ℝ) / q.toReal - (1 : ℝ) / p.toReal) ≠ ⊤) :
  MeasureTheory.MemLp (Telescopic.replicateEstimate S L W h) q μ ∧
    ∫ (ω : Ω), Telescopic.replicateEstimate S L W h ω ∂μ = ∫ (x : E), h x ∂π
```

Rests on: `Telescopic.IsCoupling`, `Telescopic.IsReplicate`, `Telescopic.laneStep`, `Telescopic.variation`, `Telescopic.chainLaw`, `Telescopic.meetingTime`, `Telescopic.replicateEstimate`, `Telescopic.estimate`, `Telescopic.lagCount`, `Telescopic.lagDiff`, `Telescopic.pathX`, `Telescopic.pathY`

### `Telescopic.IsReplicate.memLp_and_integral_of_bounded`
<!-- Telescopic.IsReplicate.memLp_and_integral_of_bounded | 12583962692210330772 | 17618331272304983260 -->

**Unbiased for a bounded function.** Suppose that the coupling moves each chain by `P` and that
the law of the chain converges to `π` in total variation. Let `h` be measurable and bounded, let
`1 ≤ q < ∞`, and suppose that the sum over `t` of `ℙ(τ > t) ^ (1 / q)` is finite. Then the estimate
has a finite `q`-th moment and its mean is the expectation of `h` under `π`. At `q = 1` the sum is
the mean of the meeting time, and `q = 2` gives a finite variance.

```lean
Telescopic.IsReplicate.memLp_and_integral_of_bounded.{u_1, u_2, u_3} {E : Type u_1} {Ω : Type u_2} {F : Type u_3}
  [MeasurableSpace E] [MeasurableEq E] [MeasurableSpace Ω] [NormedAddCommGroup F] [NormedSpace ℝ F]
  {P : ProbabilityTheory.Kernel E E} {Q : ProbabilityTheory.Kernel (E × E) (E × E)} {π₀ π : MeasureTheory.Measure E}
  {L : ℕ} {μ : MeasureTheory.Measure Ω} {W : ℕ → Ω → E × E} [ProbabilityTheory.IsMarkovKernel P]
  [ProbabilityTheory.IsMarkovKernel Q] [MeasureTheory.IsProbabilityMeasure π₀] [MeasureTheory.IsProbabilityMeasure π]
  (hQ : Telescopic.IsCoupling P Q) (hW : Telescopic.IsReplicate P Q π₀ L μ W)
  (hlim :
    Filter.Tendsto (fun t => Telescopic.variation (Telescopic.chainLaw π₀ P t) π) Filter.atTop (nhds (0 : ENNReal)))
  (hL : (1 : ℕ) ≤ L) {S : Finset ℕ} (hS : S.Nonempty) {h : E → F} (hh : MeasureTheory.StronglyMeasurable h) {C : ℝ}
  (hC : ∀ (x : E), ‖h x‖ ≤ C) {q : ENNReal} (hq : (1 : ENNReal) ≤ q) (hq' : q ≠ ⊤)
  (htail : ∑' (t : ℕ), μ {ω | ↑t < Telescopic.meetingTime L W ω} ^ ((1 : ℝ) / q.toReal) ≠ ⊤) :
  MeasureTheory.MemLp (Telescopic.replicateEstimate S L W h) q μ ∧
    ∫ (ω : Ω), Telescopic.replicateEstimate S L W h ω ∂μ = ∫ (x : E), h x ∂π
```

Rests on: `Telescopic.IsCoupling`, `Telescopic.IsReplicate`, `Telescopic.laneStep`, `Telescopic.variation`, `Telescopic.chainLaw`, `Telescopic.meetingTime`, `Telescopic.replicateEstimate`, `Telescopic.estimate`, `Telescopic.lagCount`, `Telescopic.lagDiff`, `Telescopic.pathX`, `Telescopic.pathY`

## Telescopic.Convergence.Density

### `Telescopic.HolderBound`
<!-- Telescopic.HolderBound | 2431211225458499129 | 17667519694077136112 -->

The mean of every nonnegative measurable function `φ` under `ρ` is at most `M` times the
`s`-norm of `φ` under `σ`, `(∫ φ ^ s dσ) ^ (1 / s)`. At `s = 1` this says that `ρ ≤ M σ`. For
`s > 1` it holds with the `r`-norm of the density of `ρ` with respect to `σ` as `M`, where
`1 / r + 1 / s = 1`.

```lean
Telescopic.HolderBound.{u_1} {A : Type u_1} [MeasurableSpace A] (s : ℝ) (M : ENNReal) (ρ σ : MeasureTheory.Measure A) :
  Prop :=
  ∀ (φ : A → ENNReal), Measurable φ → ∫⁻ (x : A), φ x ∂ρ ≤ M * (∫⁻ (x : A), φ x ^ s ∂σ) ^ ((1 : ℝ) / s)
```

### `Telescopic.holderBound_of_le_smul`
<!-- Telescopic.holderBound_of_le_smul | 5450790928723648263 | 3305525062012893616 -->

A start that is at most `M` times the target satisfies the bound with `s = 1`.

```lean
Telescopic.holderBound_of_le_smul.{u_1} {A : Type u_1} [MeasurableSpace A] {M : ENNReal} {ρ σ : MeasureTheory.Measure A}
  (h : ρ ≤ M • σ) : Telescopic.HolderBound (1 : ℝ) M ρ σ
```

Rests on: `Telescopic.HolderBound`

### `Telescopic.HolderBound.comp`
<!-- Telescopic.HolderBound.comp | 4128599254416806746 | 17546528187856444730 -->

One step by the same kernel from both laws keeps the bound.

```lean
Telescopic.HolderBound.comp.{u_1, u_2} {A : Type u_1} {B : Type u_2} [MeasurableSpace A] [MeasurableSpace B] {s : ℝ}
  {M : ENNReal} {ρ σ : MeasureTheory.Measure A} (h : Telescopic.HolderBound s M ρ σ) (hs : (1 : ℝ) ≤ s)
  (K : ProbabilityTheory.Kernel A B) [ProbabilityTheory.IsMarkovKernel K] :
  Telescopic.HolderBound s M (ρ.bind ⇑K) (σ.bind ⇑K)
```

Rests on: `Telescopic.HolderBound`

### `Telescopic.HolderBound.prod`
<!-- Telescopic.HolderBound.prod | 11816186819013043625 | 17048057419912721495 -->

Independent draws multiply the bounds.

```lean
Telescopic.HolderBound.prod.{u_1, u_2} {A : Type u_1} {B : Type u_2} [MeasurableSpace A] [MeasurableSpace B] {s : ℝ}
  {M : ENNReal} {ρ σ : MeasureTheory.Measure A} {M' : ENNReal} {ρ' σ' : MeasureTheory.Measure B}
  [MeasureTheory.SFinite ρ'] [MeasureTheory.SFinite σ'] (hs : (1 : ℝ) ≤ s) (h : Telescopic.HolderBound s M ρ σ)
  (h' : Telescopic.HolderBound s M' ρ' σ') : Telescopic.HolderBound s (M * M') (ρ.prod ρ') (σ.prod σ')
```

Rests on: `Telescopic.HolderBound`

### `Telescopic.HolderBound.eLpNorm_le`
<!-- Telescopic.HolderBound.eLpNorm_le | 14685971817490154757 | 10863465764904528035 -->

**Moments along the chain from those under the target.** The `p`-norm of `f` under `ρ` is at
most `M ^ (1 / p)` times its `p s`-norm under `σ`. At `p = ∞` both are the essential supremum.

```lean
Telescopic.HolderBound.eLpNorm_le.{u_1, u_3} {A : Type u_1} [MeasurableSpace A] {s : ℝ} {M : ENNReal}
  {ρ σ : MeasureTheory.Measure A} {F : Type u_3} [NormedAddCommGroup F] (h : Telescopic.HolderBound s M ρ σ)
  (hs : (1 : ℝ) ≤ s) {f : A → F} {p : ENNReal} (hp : p ≠ (0 : ENNReal)) (hf : MeasureTheory.AEStronglyMeasurable f σ) :
  MeasureTheory.eLpNorm f p ρ ≤ M ^ ((1 : ℝ) / p.toReal) * MeasureTheory.eLpNorm f (p * ENNReal.ofReal s) σ
```

Rests on: `Telescopic.HolderBound`

### `Telescopic.HolderBound.chainLaw`
<!-- Telescopic.HolderBound.chainLaw | 4325507213249579284 | 12889511248248123762 -->

The bound at the start holds at every time, when the kernel leaves `π` invariant.

```lean
Telescopic.HolderBound.chainLaw.{u_1} {E : Type u_1} [MeasurableSpace E] {P : ProbabilityTheory.Kernel E E}
  {π₀ π : MeasureTheory.Measure E} [ProbabilityTheory.IsMarkovKernel P] {s : ℝ} {M : ENNReal}
  (h : Telescopic.HolderBound s M π₀ π) (hs : (1 : ℝ) ≤ s) (hπ : π.bind ⇑P = π) (t : ℕ) :
  Telescopic.HolderBound s M (Telescopic.chainLaw π₀ P t) π
```

Rests on: `Telescopic.HolderBound`, `Telescopic.chainLaw`

### `Telescopic.HolderBound.eLpNorm_chainLaw_le`
<!-- Telescopic.HolderBound.eLpNorm_chainLaw_le | 15842133626994536783 | 7789229818702519819 -->

**Moments along the chain.** Let `P` leave `π` invariant and let the start satisfy the bound of
Hölder's inequality with exponent `s ≥ 1` and constant `M`. Then the `p`-norm of `h` under the law
of the chain at every time is at most `M ^ (1 / p)` times its `p s`-norm under `π`.

```lean
Telescopic.HolderBound.eLpNorm_chainLaw_le.{u_1, u_4} {E : Type u_1} {F : Type u_4} [MeasurableSpace E]
  [NormedAddCommGroup F] {P : ProbabilityTheory.Kernel E E} {π₀ π : MeasureTheory.Measure E}
  [ProbabilityTheory.IsMarkovKernel P] {s : ℝ} {M : ENNReal} (hb : Telescopic.HolderBound s M π₀ π) (hs : (1 : ℝ) ≤ s)
  (hπ : π.bind ⇑P = π) {h : E → F} {p : ENNReal} (hp : p ≠ (0 : ENNReal)) (hh : MeasureTheory.AEStronglyMeasurable h π)
  (t : ℕ) :
  MeasureTheory.eLpNorm h p (Telescopic.chainLaw π₀ P t) ≤
    M ^ ((1 : ℝ) / p.toReal) * MeasureTheory.eLpNorm h (p * ENNReal.ofReal s) π
```

Rests on: `Telescopic.HolderBound`, `Telescopic.chainLaw`

### `Telescopic.IsReplicate.variation_le_holder`
<!-- Telescopic.IsReplicate.variation_le_holder | 2498677122799633053 | 16083687078299053548 -->

**A rate from the meeting time under the target.** Let the coupling move each chain by `P`, let
`P` leave `π` invariant and let the start satisfy the bound of Hölder's inequality with exponent `s`
and constant `M`. Then the total variation distance from the law of the chain at time `t` to `π` is
at most `M ℙ(τ' > t) ^ (1 / s)`, where `τ'` is the time at which two chains started independently
from `π` and coupled without a lag meet.

```lean
Telescopic.IsReplicate.variation_le_holder.{u_1, u_3} {E : Type u_1} {Ω' : Type u_3} [MeasurableSpace E]
  [MeasurableEq E] [MeasurableSpace Ω'] {P : ProbabilityTheory.Kernel E E}
  {Q : ProbabilityTheory.Kernel (E × E) (E × E)} {π₀ π : MeasureTheory.Measure E} {μ' : MeasureTheory.Measure Ω'}
  {W' : ℕ → Ω' → E × E} [ProbabilityTheory.IsMarkovKernel P] [ProbabilityTheory.IsMarkovKernel Q]
  [MeasureTheory.IsProbabilityMeasure π] [MeasureTheory.IsProbabilityMeasure π₀] {s : ℝ} {M : ENNReal}
  (hQ : Telescopic.IsCoupling P Q) (hW' : Telescopic.IsReplicate P Q π (0 : ℕ) μ' W')
  (hind' : MeasureTheory.Measure.map (W' (0 : ℕ)) μ' = π.prod π) (hπ : π.bind ⇑P = π) (hs : (1 : ℝ) ≤ s)
  (h : Telescopic.HolderBound s M π₀ π) (t : ℕ) :
  Telescopic.variation (Telescopic.chainLaw π₀ P t) π ≤
    M * μ' {ω | ↑t < Telescopic.meetingTime (0 : ℕ) W' ω} ^ ((1 : ℝ) / s)
```

Rests on: `Telescopic.IsCoupling`, `Telescopic.IsReplicate`, `Telescopic.laneStep`, `Telescopic.HolderBound`, `Telescopic.variation`, `Telescopic.chainLaw`, `Telescopic.meetingTime`

### `Telescopic.IsReplicate.measure_lt_meetingTime_le_holder`
<!-- Telescopic.IsReplicate.measure_lt_meetingTime_le_holder | 17897125564215985772 | 3898020376258401649 -->

**The tail of the meeting time, from that under the target.** If the initial states are
independent, `P` leaves `π` invariant and the start satisfies the bound of Hölder's inequality with
exponent `s` and constant `M`, then `ℙ(τ > n + L) ≤ M ^ 2 ℙ(τ' > n) ^ (1 / s)`, where `τ'` is the
time at which two chains started independently from `π` and coupled without a lag meet.

```lean
Telescopic.IsReplicate.measure_lt_meetingTime_le_holder.{u_1, u_2, u_3} {E : Type u_1} {Ω : Type u_2} {Ω' : Type u_3}
  [MeasurableSpace E] [MeasurableEq E] [MeasurableSpace Ω] [MeasurableSpace Ω'] {P : ProbabilityTheory.Kernel E E}
  {Q : ProbabilityTheory.Kernel (E × E) (E × E)} {π₀ π : MeasureTheory.Measure E} {L : ℕ} {μ : MeasureTheory.Measure Ω}
  {W : ℕ → Ω → E × E} {μ' : MeasureTheory.Measure Ω'} {W' : ℕ → Ω' → E × E} [ProbabilityTheory.IsMarkovKernel P]
  [ProbabilityTheory.IsMarkovKernel Q] [MeasureTheory.IsProbabilityMeasure π] [MeasureTheory.IsProbabilityMeasure π₀]
  {s : ℝ} {M : ENNReal} (hW : Telescopic.IsReplicate P Q π₀ L μ W)
  (hind : MeasureTheory.Measure.map (W (0 : ℕ)) μ = π₀.prod π₀) (hW' : Telescopic.IsReplicate P Q π (0 : ℕ) μ' W')
  (hind' : MeasureTheory.Measure.map (W' (0 : ℕ)) μ' = π.prod π) (hπ : π.bind ⇑P = π) (hs : (1 : ℝ) ≤ s)
  (h : Telescopic.HolderBound s M π₀ π) (n : ℕ) :
  μ {ω | ↑(n + L) < Telescopic.meetingTime L W ω} ≤
    M * M * μ' {ω | ↑n < Telescopic.meetingTime (0 : ℕ) W' ω} ^ ((1 : ℝ) / s)
```

Rests on: `Telescopic.IsReplicate`, `Telescopic.laneStep`, `Telescopic.HolderBound`, `Telescopic.meetingTime`

### `Telescopic.IsReplicate.memLp_and_integral_of_start`
<!-- Telescopic.IsReplicate.memLp_and_integral_of_start | 12355307771235675071 | 17601686218136776951 -->

**Unbiased, from the meeting time under the target.** Suppose that

* the coupling moves each chain by `P`, and `P` leaves `π` invariant,
* the start satisfies the bound of Hölder's inequality with exponent `s ≥ 1` and a finite constant
  `M`,
* the two initial states of the replicate are independent,
* `1 ≤ q < p` and `h` has moments of order `p s` under `π`, and
* the sum over `t` of `ℙ(τ' > t) ^ ((1 / q - 1 / p) / s)` is finite, where `τ'` is the time at which
  two chains started independently from `π` and coupled without a lag meet.

Then the estimate has a finite `q`-th moment and its mean is the expectation of `h` under `π`, for
every lag `L ≥ 1` and every nonempty averaging set. The convergence of the chain is a consequence
and is not assumed. At `s = 1` the start is at most `M` times `π`, and this is
`IsReplicate.memLp_and_integral_of_stationary`.

Proof: Hölder's inequality bounds the moments of `h` along the chain and the tail of `τ`, and
Jensen's inequality carries the bound from one step to the next.

```lean
Telescopic.IsReplicate.memLp_and_integral_of_start.{u_1, u_2, u_3, u_4} {E : Type u_1} {Ω : Type u_2} {Ω' : Type u_3}
  {F : Type u_4} [MeasurableSpace E] [MeasurableEq E] [MeasurableSpace Ω] [MeasurableSpace Ω'] [NormedAddCommGroup F]
  {P : ProbabilityTheory.Kernel E E} {Q : ProbabilityTheory.Kernel (E × E) (E × E)} {π₀ π : MeasureTheory.Measure E}
  {L : ℕ} {μ : MeasureTheory.Measure Ω} {W : ℕ → Ω → E × E} {μ' : MeasureTheory.Measure Ω'} {W' : ℕ → Ω' → E × E}
  [ProbabilityTheory.IsMarkovKernel P] [ProbabilityTheory.IsMarkovKernel Q] [MeasureTheory.IsProbabilityMeasure π]
  [MeasureTheory.IsProbabilityMeasure π₀] {s : ℝ} {M : ENNReal} [NormedSpace ℝ F] (hQ : Telescopic.IsCoupling P Q)
  (hW : Telescopic.IsReplicate P Q π₀ L μ W) (hind : MeasureTheory.Measure.map (W (0 : ℕ)) μ = π₀.prod π₀)
  (hW' : Telescopic.IsReplicate P Q π (0 : ℕ) μ' W') (hind' : MeasureTheory.Measure.map (W' (0 : ℕ)) μ' = π.prod π)
  (hπ : π.bind ⇑P = π) (hs : (1 : ℝ) ≤ s) (hM : M ≠ ⊤) (hb : Telescopic.HolderBound s M π₀ π) (hL : (1 : ℕ) ≤ L)
  {S : Finset ℕ} (hS : S.Nonempty) {h : E → F} {p q : ENNReal} (hq : (1 : ENNReal) ≤ q) (hqp : q < p)
  (hh : MeasureTheory.MemLp h (p * ENNReal.ofReal s) π)
  (htail :
    ∑' (t : ℕ), μ' {ω | ↑t < Telescopic.meetingTime (0 : ℕ) W' ω} ^ (((1 : ℝ) / q.toReal - (1 : ℝ) / p.toReal) / s) ≠
      ⊤) :
  MeasureTheory.MemLp (Telescopic.replicateEstimate S L W h) q μ ∧
    ∫ (ω : Ω), Telescopic.replicateEstimate S L W h ω ∂μ = ∫ (x : E), h x ∂π
```

Rests on: `Telescopic.IsCoupling`, `Telescopic.IsReplicate`, `Telescopic.laneStep`, `Telescopic.HolderBound`, `Telescopic.meetingTime`, `Telescopic.replicateEstimate`, `Telescopic.estimate`, `Telescopic.lagCount`, `Telescopic.lagDiff`, `Telescopic.pathX`, `Telescopic.pathY`

### `Telescopic.IsReplicate.memLp_and_integral_of_stationary_density`
<!-- Telescopic.IsReplicate.memLp_and_integral_of_stationary_density | 33566664725214627 | 6511999348468612096 -->

**Unbiased from a start with an unbounded density.** This is
`IsReplicate.memLp_and_integral_of_start` for a start with the density `g` with respect to `π`,
where `g` has a finite moment of order `r > 1` under `π` and `1 / r + 1 / s = 1`. The other
conditions are the same: the coupling moves each chain by `P`, `P` leaves `π` invariant, the two
initial states are independent, `1 ≤ q < p`, `h` has moments of order `p s` under `π`, and the sum
over `t` of `ℙ(τ' > t) ^ ((1 / q - 1 / p) / s)` is finite, where `τ'` is the time at which two
chains started independently from `π` and coupled without a lag meet. Then the estimate has a finite
`q`-th moment and its mean is the expectation of `h` under `π`, for every lag `L ≥ 1` and every
nonempty averaging set.

```lean
Telescopic.IsReplicate.memLp_and_integral_of_stationary_density.{u_1, u_2, u_3, u_4} {E : Type u_1} {Ω : Type u_2}
  {Ω' : Type u_3} {F : Type u_4} [MeasurableSpace E] [MeasurableEq E] [MeasurableSpace Ω] [MeasurableSpace Ω']
  [NormedAddCommGroup F] {P : ProbabilityTheory.Kernel E E} {Q : ProbabilityTheory.Kernel (E × E) (E × E)}
  {π₀ π : MeasureTheory.Measure E} {L : ℕ} {μ : MeasureTheory.Measure Ω} {W : ℕ → Ω → E × E}
  {μ' : MeasureTheory.Measure Ω'} {W' : ℕ → Ω' → E × E} [ProbabilityTheory.IsMarkovKernel P]
  [ProbabilityTheory.IsMarkovKernel Q] [MeasureTheory.IsProbabilityMeasure π] [MeasureTheory.IsProbabilityMeasure π₀]
  {s : ℝ} [NormedSpace ℝ F] (hQ : Telescopic.IsCoupling P Q) (hW : Telescopic.IsReplicate P Q π₀ L μ W)
  (hind : MeasureTheory.Measure.map (W (0 : ℕ)) μ = π₀.prod π₀) (hW' : Telescopic.IsReplicate P Q π (0 : ℕ) μ' W')
  (hind' : MeasureTheory.Measure.map (W' (0 : ℕ)) μ' = π.prod π) (hπ : π.bind ⇑P = π) {r : ℝ}
  (hrs : r.HolderConjugate s) {g : E → ENNReal} (hg : Measurable g) (hπ₀ : π₀ = π.withDensity g)
  (hgr : ∫⁻ (x : E), g x ^ r ∂π ≠ ⊤) (hL : (1 : ℕ) ≤ L) {S : Finset ℕ} (hS : S.Nonempty) {h : E → F} {p q : ENNReal}
  (hq : (1 : ENNReal) ≤ q) (hqp : q < p) (hh : MeasureTheory.MemLp h (p * ENNReal.ofReal s) π)
  (htail :
    ∑' (t : ℕ), μ' {ω | ↑t < Telescopic.meetingTime (0 : ℕ) W' ω} ^ (((1 : ℝ) / q.toReal - (1 : ℝ) / p.toReal) / s) ≠
      ⊤) :
  MeasureTheory.MemLp (Telescopic.replicateEstimate S L W h) q μ ∧
    ∫ (ω : Ω), Telescopic.replicateEstimate S L W h ω ∂μ = ∫ (x : E), h x ∂π
```

Rests on: `Telescopic.IsCoupling`, `Telescopic.IsReplicate`, `Telescopic.laneStep`, `Telescopic.meetingTime`, `Telescopic.replicateEstimate`, `Telescopic.estimate`, `Telescopic.lagCount`, `Telescopic.lagDiff`, `Telescopic.pathX`, `Telescopic.pathY`

## Telescopic.Convergence.Mixture

### `Telescopic.tendsto_variation_family`
<!-- Telescopic.tendsto_variation_family | 17088461715120921138 | 11816103173972548438 -->

**A mixture whose components reach a set of probability 0 only by staying.** The mixture has
finitely or countably many components, and both chains of a pair take the same one. Suppose that
every component leaves the probability `π` invariant and its coupled step couples it, and that, for
every set `s` of probability 0 under `π`, a step of any component from almost every state of the
start reaches `s` only by staying in place. Let one component `j` with positive weight let chains
meet from most states, and let one component `i` with positive weight move with positive probability
from almost every state of the start that has probability 0 under `π`. Then the law of the chain
converges to `π` in total variation.

```lean
Telescopic.tendsto_variation_family.{u_1, u_2} {ι : Type u_1} {X : Type u_2} [Countable ι] [MeasurableSpace ι]
  [MeasurableSingletonClass ι] [MeasurableSpace X] {γ : MeasureTheory.Measure ι} {K : ι → ProbabilityTheory.Kernel X X}
  [MeasurableEq X] {Q : ι → ProbabilityTheory.Kernel (X × X) (X × X)} {π₀ π : MeasureTheory.Measure X}
  [MeasureTheory.IsProbabilityMeasure γ] [MeasureTheory.IsProbabilityMeasure π₀] [MeasureTheory.IsProbabilityMeasure π]
  (hK : ∀ (i : ι), ProbabilityTheory.IsMarkovKernel (K i)) (hπ : ∀ (i : ι), (K i).Invariant π)
  (hQ : ∀ (i : ι), Telescopic.Couples (K i) (Q i))
  (hac :
    ∀ (i : ι) (s : Set X), MeasurableSet s → π s = (0 : ENNReal) → ∀ᵐ (x : X) ∂π₀, ((K i) x) (s \ {x}) = (0 : ENNReal))
  {i : ι} (hi : γ {i} ≠ (0 : ENNReal)) (hmove : ∀ᵐ (x : X) ∂π₀, π {x} = (0 : ENNReal) → ((K i) x) {x} ≠ (1 : ENNReal))
  {j : ι} (hj : γ {j} ≠ (0 : ENNReal)) (hloc : Telescopic.MeetsLocally (Q j) π) :
  Filter.Tendsto
    (fun t => Telescopic.variation (Telescopic.chainLaw π₀ (Telescopic.mixture γ (Telescopic.family K)) t) π)
    Filter.atTop (nhds (0 : ENNReal))
```

Rests on: `Telescopic.Couples`, `Telescopic.MeetsLocally`, `Telescopic.variation`, `Telescopic.chainLaw`, `Telescopic.mixture`, `Telescopic.family`

### `Telescopic.tendsto_variation_family_of_escape`
<!-- Telescopic.tendsto_variation_family_of_escape | 4514696616074886809 | 10648111855153146229 -->

**A mixture with one component that can leave every set of probability 0.** The mixture has
finitely or countably many components, and both chains of a pair take the same one. Suppose that
every component leaves the probability `π` invariant and its coupled step couples it, and that the
chain starts in a set `A` that no component leaves. Let one component `j` with positive weight let
chains meet from most states. Let one component `i` with positive weight have an `a > 0` such that,
from every state in `A` and for every set `s` of probability 0 under `π`, one step ends outside `s`
with probability at least `a`. Then the law of the chain converges to `π` in total variation. The
other components can move from a point to a point.

```lean
Telescopic.tendsto_variation_family_of_escape.{u_1, u_2} {ι : Type u_1} {X : Type u_2} [Countable ι] [MeasurableSpace ι]
  [MeasurableSingletonClass ι] [MeasurableSpace X] {γ : MeasureTheory.Measure ι} {K : ι → ProbabilityTheory.Kernel X X}
  [MeasurableEq X] {Q : ι → ProbabilityTheory.Kernel (X × X) (X × X)} {π₀ π : MeasureTheory.Measure X}
  [MeasureTheory.IsProbabilityMeasure γ] [MeasureTheory.IsProbabilityMeasure π₀] [MeasureTheory.IsProbabilityMeasure π]
  (hK : ∀ (i : ι), ProbabilityTheory.IsMarkovKernel (K i)) (hπ : ∀ (i : ι), (K i).Invariant π)
  (hQ : ∀ (i : ι), Telescopic.Couples (K i) (Q i)) {A : Set X} (hstart : ∀ᵐ (x : X) ∂π₀, x ∈ A) (hA : MeasurableSet A)
  (hstay : ∀ (i : ι), ∀ x ∈ A, ((K i) x) Aᶜ = (0 : ENNReal)) {i : ι} (hi : γ {i} ≠ (0 : ENNReal)) {a : ENNReal}
  (ha : a ≠ (0 : ENNReal)) (hesc : ∀ x ∈ A, ∀ (s : Set X), MeasurableSet s → π s = (0 : ENNReal) → a ≤ ((K i) x) sᶜ)
  {j : ι} (hj : γ {j} ≠ (0 : ENNReal)) (hloc : Telescopic.MeetsLocally (Q j) π) :
  Filter.Tendsto
    (fun t => Telescopic.variation (Telescopic.chainLaw π₀ (Telescopic.mixture γ (Telescopic.family K)) t) π)
    Filter.atTop (nhds (0 : ENNReal))
```

Rests on: `Telescopic.Couples`, `Telescopic.MeetsLocally`, `Telescopic.variation`, `Telescopic.chainLaw`, `Telescopic.mixture`, `Telescopic.family`

### `Telescopic.blend`
<!-- Telescopic.blend | 12217146985268099382 | 13836463532631179830 -->

The components of a mixture of Langevin and independence kernels on the target of density `f`.
The component `i : ι` is the Langevin kernel with the factor `B i` and the drift `h i`, which is
MALA, tamed MALA or, for `h i = 0`, the random walk. The component `k : κ` proposes from the density
`q k` and accepts with the ratio of the weights `f / q k`. The mixture of the automatic mode has one
component of each kind.

```lean
Telescopic.blend.{u_1, u_2, u_3} {E : Type u_1} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]
  [MeasurableSpace E] [BorelSpace E] {ι : Type u_2} {κ : Type u_3} (B : ι → E ≃L[ℝ] E) (h : ι → E → E)
  (q : κ → E → ENNReal) (f : E → ENNReal) : ι ⊕ κ → ProbabilityTheory.Kernel E E :=
  Sum.elim (fun i => Telescopic.langevin (↑(B i)) (h i) f) fun k =>
  Telescopic.independence (MeasureTheory.volume.withDensity (q k)) fun e => f e.2 / q k e.2 / (f e.1 / q k e.1)
```

Rests on: `Telescopic.langevin`, `Telescopic.metropolis`, `Telescopic.moved`, `Telescopic.settle`, `Telescopic.langevinProposal`, `Telescopic.langevinRatio`, `Telescopic.independence`

### `Telescopic.coupledBlend`
<!-- Telescopic.coupledBlend | 3998770139258827729 | 7693791231908073649 -->

The coupled components of `blend`: the reflection coupling of the proposals for a Langevin
component, one shared proposal for an independence component, and one uniform in both.

```lean
Telescopic.coupledBlend.{u_1, u_2, u_3} {E : Type u_1} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
  [FiniteDimensional ℝ E] [MeasurableSpace E] [BorelSpace E] {ι : Type u_2} {κ : Type u_3} (B : ι → E ≃L[ℝ] E)
  (h : ι → E → E) (q : κ → E → ENNReal) (f : E → ENNReal) : ι ⊕ κ → ProbabilityTheory.Kernel (E × E) (E × E) :=
  Sum.elim (fun i => Telescopic.coupledLangevin (h i) (B i) f) fun k =>
  Telescopic.sharedIndependence (MeasureTheory.volume.withDensity (q k)) fun e => f e.2 / q k e.2 / (f e.1 / q k e.1)
```

Rests on: `Telescopic.coupledLangevin`, `Telescopic.coupledMetropolis`, `Telescopic.moved`, `Telescopic.sharedUniform`, `Telescopic.both`, `Telescopic.settle`, `Telescopic.reflectionNoise`, `Telescopic.residual`, `Telescopic.meets`, `Telescopic.reflect`, `Telescopic.whitened`, `Telescopic.langevinProposal`, `Telescopic.langevinRatio`, `Telescopic.sharedIndependence`, `Telescopic.common`

### `Telescopic.tendsto_variation_blend`
<!-- Telescopic.tendsto_variation_blend | 129851079769845449 | 9751965383666980166 -->

**A mixture of Langevin and independence kernels converges from every start.** The target has a
measurable density `f` that is finite at every point and has a finite and positive integral. The
components are those of `blend`, with invertible `B i`, measurable drifts `h i`, and proposal
densities `q k` that are measurable, finite and have integral 1. At least one Langevin component has
positive weight. Nothing is asked of the weights `f / q k`, and `q k` can vanish where `f` does not.
From every initial distribution, a single point included, the law of the chain converges to the
normalized target in total variation.

```lean
Telescopic.tendsto_variation_blend.{u_1, u_2, u_3} {E : Type u_1} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
  [FiniteDimensional ℝ E] [MeasurableSpace E] [BorelSpace E] {ι : Type u_2} {κ : Type u_3} (B : ι → E ≃L[ℝ] E)
  {h : ι → E → E} {q : κ → E → ENNReal} {f : E → ENNReal}
  [hq1 : ∀ (k : κ), MeasureTheory.IsProbabilityMeasure (MeasureTheory.volume.withDensity (q k))] (hf : Measurable f)
  (hh : ∀ (i : ι), Measurable (h i)) (hq : ∀ (k : κ), Measurable (q k)) [Countable ι] [Countable κ] [MeasurableSpace ι]
  [MeasurableSpace κ] [MeasurableSingletonClass ι] [MeasurableSingletonClass κ] {γ : MeasureTheory.Measure (ι ⊕ κ)}
  [MeasureTheory.IsProbabilityMeasure γ] {π₀ : MeasureTheory.Measure E} [MeasureTheory.IsProbabilityMeasure π₀]
  (hf' : ∀ (x : E), f x ≠ ⊤) (h0 : ∫⁻ (x : E), f x ≠ (0 : ENNReal)) (h1 : ∫⁻ (x : E), f x ≠ ⊤)
  (hq' : ∀ (k : κ) (x : E), q k x ≠ ⊤) {i : ι} (hi : γ {Sum.inl i} ≠ (0 : ENNReal)) :
  Filter.Tendsto
    (fun t =>
      Telescopic.variation
        (Telescopic.chainLaw π₀ (Telescopic.mixture γ (Telescopic.family (Telescopic.blend B h q f))) t)
        (Telescopic.normalized MeasureTheory.volume f))
    Filter.atTop (nhds (0 : ENNReal))
```

Rests on: `Telescopic.variation`, `Telescopic.chainLaw`, `Telescopic.mixture`, `Telescopic.family`, `Telescopic.blend`, `Telescopic.langevin`, `Telescopic.metropolis`, `Telescopic.moved`, `Telescopic.settle`, `Telescopic.langevinProposal`, `Telescopic.langevinRatio`, `Telescopic.independence`, `Telescopic.normalized`

## Telescopic.Convergence.Walk

### `Telescopic.walkAcceptance`
<!-- Telescopic.walkAcceptance | 15760857399382631369 | 10989393308018406230 -->

The probability that a random-walk step from `x` is accepted. The proposal is `x + B z`, with
`z` standard Gaussian, and is accepted with probability `min(1, f(x + B z) / f(x))`.

```lean
Telescopic.walkAcceptance.{u_1} {E : Type u_1} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]
  [MeasurableSpace E] (B : E →L[ℝ] E) (f : E → ENNReal) (x : E) : ENNReal :=
  ∫⁻ (z : E), min (1 : ENNReal) (f (x + B z) / f x) ∂ProbabilityTheory.stdGaussian E
```

### `Telescopic.half_le_walkAcceptance`
<!-- Telescopic.half_le_walkAcceptance | 14001401079902736415 | 12645161711660994146 -->

**A bound from the curvature.** The density is `exp(ℓ)`, normalized or not, and there are a
function `g` and an `M ≥ 0` such that `ℓ(y) ≥ ℓ(x) + ⟪g(x), y - x⟫ - (M / 2) ‖y - x‖²` for all `x`
and `y`. Then from every state the random walk is accepted with probability at least
`(1 / 2) E exp(-(M / 2) ‖B z‖²)`, with `z` standard Gaussian. The bound does not depend on the
state.

Proof: half of the steps have `⟪g(x), B z⟫ ≥ 0`, and for those the ratio is at least
`exp(-(M / 2) ‖B z‖²)`.

```lean
Telescopic.half_le_walkAcceptance.{u_1} {E : Type u_1} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
  [FiniteDimensional ℝ E] [MeasurableSpace E] [BorelSpace E] (B : E →L[ℝ] E) {ℓ : E → ℝ} {g : E → E} {M : ℝ}
  (hM : (0 : ℝ) ≤ M) (h : ∀ (x y : E), ℓ x + inner ℝ (g x) (y - x) - M / (2 : ℝ) * ‖y - x‖ ^ (2 : ℕ) ≤ ℓ y) (x : E) :
  (2 : ENNReal)⁻¹ *
      ∫⁻ (z : E), ENNReal.ofReal (Real.exp (-(M / (2 : ℝ)) * ‖B z‖ ^ (2 : ℕ))) ∂ProbabilityTheory.stdGaussian E ≤
    Telescopic.walkAcceptance B (fun x => ENNReal.ofReal (Real.exp (ℓ x))) x
```

Rests on: `Telescopic.walkAcceptance`

### `Telescopic.le_of_gradient`
<!-- Telescopic.le_of_gradient | 203295221 | 5854295687812794573 -->

**When the curvature is bounded.** Let `ℓ` have the gradient `g` at every point, and suppose
that `⟪g(y) - g(x), y - x⟫ ≥ -M ‖y - x‖²` for all `x` and `y`. A Lipschitz gradient with the
constant `M` has this property. Then `ℓ` meets the condition of `half_le_walkAcceptance`. The
condition limits how fast `ℓ` bends down. It holds with `M = 0` for a convex `ℓ`, and with `M = 1`
for the standard Gaussian.

```lean
Telescopic.le_of_gradient.{u_1} {E : Type u_1} [NormedAddCommGroup E] [InnerProductSpace ℝ E] {ℓ : E → ℝ} {g : E → E}
  {M : ℝ} (hℓ : ∀ (x : E), HasFDerivAt ℓ ((innerSL ℝ) (g x)) x)
  (hg : ∀ (x y : E), -M * ‖y - x‖ ^ (2 : ℕ) ≤ inner ℝ (g y - g x) (y - x)) (x y : E) :
  ℓ x + inner ℝ (g x) (y - x) - M / (2 : ℝ) * ‖y - x‖ ^ (2 : ℕ) ≤ ℓ y
```

### `Telescopic.exists_le_walkAcceptance`
<!-- Telescopic.exists_le_walkAcceptance | 2045717698691482294 | 4925889233284689519 -->

**A bound from balls near every state.** Suppose that there are a radius `r > 0`, a distance `D`
and a `κ > 0` such that every point `x` with `f(x) ≠ 0` lies within distance `D` of the center of
some ball of radius `r` on which `f` is at least `κ f(x)`. Then the probability that the random walk
is accepted from such a point is bounded below by a positive number that does not depend on the
point. The density can vanish outside a box, for example.

```lean
Telescopic.exists_le_walkAcceptance.{u_1} {E : Type u_1} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
  [FiniteDimensional ℝ E] [MeasurableSpace E] [BorelSpace E] (B : E ≃L[ℝ] E) {f : E → ENNReal}
  (hf' : ∀ (x : E), f x ≠ ⊤) {r D : ℝ} (hr : (0 : ℝ) < r) {κ : ENNReal} (hκ : κ ≠ (0 : ENNReal))
  (h : ∀ (x : E), f x ≠ (0 : ENNReal) → ∃ c, ‖c - x‖ ≤ D ∧ ∀ (y : E), ‖y - c‖ ≤ r → κ * f x ≤ f y) :
  ∃ a, a ≠ (0 : ENNReal) ∧ ∀ (x : E), f x ≠ (0 : ENNReal) → a ≤ Telescopic.walkAcceptance (↑B) f x
```

Rests on: `Telescopic.walkAcceptance`

### `Telescopic.tendsto_variation_hmc_of_acceptance`
<!-- Telescopic.tendsto_variation_hmc_of_acceptance | 6703041472769662176 | 15145254257634672931 -->

**HMC converges when its random walk is accepted often enough.** The target has a measurable
density `f` that is finite at every point and has a finite and positive integral. The random-walk
step is taken with positive probability. It is accepted with probability at least `a > 0` from every
point where `f` is positive and from almost every state of the start. The number `n` of leapfrog
steps, the law of the step size and the measurable function `g` are arbitrary. Then the law of the
chain converges to the normalized target in total variation. The start can be a single point. The
factor `B` of the random walk is invertible.

```lean
Telescopic.tendsto_variation_hmc_of_acceptance.{u_1} {E : Type u_1} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
  [FiniteDimensional ℝ E] [MeasurableSpace E] [BorelSpace E] (B : E ≃L[ℝ] E) {f : E → ENNReal} {g : E → E}
  {π₀ : MeasureTheory.Measure E} [MeasureTheory.IsProbabilityMeasure π₀] (C : E →L[ℝ] E) (n : ℕ)
  (ν : MeasureTheory.Measure ℝ) [MeasureTheory.IsProbabilityMeasure ν] (γ : MeasureTheory.Measure Bool)
  [MeasureTheory.IsProbabilityMeasure γ] (hf : Measurable f) (hf' : ∀ (x : E), f x ≠ ⊤)
  (h0 : ∫⁻ (x : E), f x ≠ (0 : ENNReal)) (h1 : ∫⁻ (x : E), f x ≠ ⊤) (hg : Measurable g) (hγ : γ {false} ≠ (0 : ENNReal))
  {a : ENNReal} (ha : a ≠ (0 : ENNReal))
  (hacc : ∀ (x : E), f x ≠ (0 : ENNReal) → a ≤ Telescopic.walkAcceptance (↑B) f x)
  (hstart : ∀ᵐ (x : E) ∂π₀, a ≤ Telescopic.walkAcceptance (↑B) f x) :
  Filter.Tendsto
    (fun t =>
      Telescopic.variation (Telescopic.chainLaw π₀ (Telescopic.hmc C g f n (↑B) ν γ) t)
        (Telescopic.normalized MeasureTheory.volume f))
    Filter.atTop (nhds (0 : ENNReal))
```

Rests on: `Telescopic.walkAcceptance`, `Telescopic.variation`, `Telescopic.chainLaw`, `Telescopic.hmc`, `Telescopic.mixture`, `Telescopic.family`, `Telescopic.trajectories`, `Telescopic.moved`, `Telescopic.trajectoryMap`, `Telescopic.settle`, `Telescopic.leap`, `Telescopic.leapRatio`, `Telescopic.randomWalk`, `Telescopic.metropolis`, `Telescopic.normalized`

## Telescopic.Convergence.Summary

### `Telescopic.RunConverges`
<!-- Telescopic.RunConverges | 7394790733497929436 | 5314546840095535102 -->

**What holds for a replicate `W` of a run with the kernel `P`, the start `π₀`, the target `π`
and the lag `L`.** The law of the chain converges, the pair meets, and estimates are unbiased under
a condition on the moments of `h` along the chain and one on the tail of the meeting time of this
pair. The estimate is the one that the engine records with `max_iter=None`. A cap on the number of
steps is not part of this statement. `cappedEstimate` treats it.

```lean
Telescopic.RunConverges.{u_1, u_2} {Ω : Type u_1} [MeasurableSpace Ω] {E : Type u_2} [MeasurableSpace E]
  (P : ProbabilityTheory.Kernel E E) (π₀ π : MeasureTheory.Measure E) (L : ℕ) (μ : MeasureTheory.Measure Ω)
  (W : ℕ → Ω → E × E) : Prop
Telescopic.RunConverges.mk.{u_1, u_2} {Ω : Type u_1} [MeasurableSpace Ω] {E : Type u_2} [MeasurableSpace E]
  {P : ProbabilityTheory.Kernel E E} {π₀ π : MeasureTheory.Measure E} {L : ℕ} {μ : MeasureTheory.Measure Ω}
  {W : ℕ → Ω → E × E}
  (tendsto_variation :
    Filter.Tendsto (fun t => Telescopic.variation (Telescopic.chainLaw π₀ P t) π) Filter.atTop (nhds (0 : ENNReal)))
  (meets : ∀ᵐ (ω : Ω) ∂μ, Telescopic.meetingTime L W ω ≠ ⊤)
  (estimate :
    ∀ (S : Finset ℕ),
      S.Nonempty →
        ∀ (h : E → ℝ) (p q : ENNReal),
          (1 : ENNReal) ≤ q →
            q < p →
              MeasureTheory.MemLp h p π →
                ∀ (M : ENNReal),
                  M ≠ ⊤ →
                    (∀ (t : ℕ), MeasureTheory.eLpNorm h p (Telescopic.chainLaw π₀ P t) ≤ M) →
                      ∑' (t : ℕ),
                            μ {ω | ↑t < Telescopic.meetingTime L W ω} ^ ((1 : ℝ) / q.toReal - (1 : ℝ) / p.toReal) ≠
                          ⊤ →
                        MeasureTheory.MemLp (Telescopic.replicateEstimate S L W h) q μ ∧
                          ∫ (ω : Ω), Telescopic.replicateEstimate S L W h ω ∂μ = ∫ (x : E), h x ∂π) :
  Telescopic.RunConverges P π₀ π L μ W
```

Rests on: `Telescopic.variation`, `Telescopic.chainLaw`, `Telescopic.meetingTime`, `Telescopic.replicateEstimate`, `Telescopic.estimate`, `Telescopic.lagCount`, `Telescopic.lagDiff`, `Telescopic.pathX`, `Telescopic.pathY`

### `Telescopic.RunConverges.estimate_bounded`
<!-- Telescopic.RunConverges.estimate_bounded | 4527225808578535444 | 16142321029416002752 -->

**Bounded functions.** For a run with `RunConverges`, every nonempty set `S` of averaged times,
every bounded measurable `h` and every finite `q ≥ 1` for which the sum over `t` of
`ℙ(τ > t) ^ (1 / q)` is finite, the estimate has a finite `q`-th moment and its mean is the
expectation of `h` under the target.

```lean
Telescopic.RunConverges.estimate_bounded.{u_1, u_2} {Ω : Type u_1} [MeasurableSpace Ω] {L : ℕ}
  {μ : MeasureTheory.Measure Ω} {E : Type u_2} [MeasurableSpace E] {P : ProbabilityTheory.Kernel E E}
  [ProbabilityTheory.IsMarkovKernel P] {π₀ π : MeasureTheory.Measure E} [MeasureTheory.IsProbabilityMeasure π₀]
  [MeasureTheory.IsProbabilityMeasure π] {W : ℕ → Ω → E × E} (hrun : Telescopic.RunConverges P π₀ π L μ W)
  {S : Finset ℕ} (hS : S.Nonempty) {h : E → ℝ} (hh : Measurable h) {C : ℝ} (hC : ∀ (x : E), |h x| ≤ C) {q : ENNReal}
  (hq : (1 : ENNReal) ≤ q) (hq' : q ≠ ⊤)
  (htail : ∑' (t : ℕ), μ {ω | ↑t < Telescopic.meetingTime L W ω} ^ ((1 : ℝ) / q.toReal) ≠ ⊤) :
  MeasureTheory.MemLp (Telescopic.replicateEstimate S L W h) q μ ∧
    ∫ (ω : Ω), Telescopic.replicateEstimate S L W h ω ∂μ = ∫ (x : E), h x ∂π
```

Rests on: `Telescopic.RunConverges`, `Telescopic.variation`, `Telescopic.chainLaw`, `Telescopic.meetingTime`, `Telescopic.replicateEstimate`, `Telescopic.estimate`, `Telescopic.lagCount`, `Telescopic.lagDiff`, `Telescopic.pathX`, `Telescopic.pathY`

### `Telescopic.RunConverges.estimate_of_start`
<!-- Telescopic.RunConverges.estimate_of_start | 7550049769740993332 | 763659966746853276 -->

**Unbounded functions, such as the coordinates and their squares.** For a run with
`RunConverges`, let `P` leave the target `π` invariant and let the start satisfy the bound of
Hölder's inequality with exponent `s ≥ 1` and a finite constant `M` (`HolderBound`). At `s = 1` the
start is at most `M` times the target. For `s > 1` it is enough that the density of the start with
respect to the target has a finite moment of order `s / (s - 1)` (`holderBound_withDensity`). Let
`1 ≤ q < p`, let `h` have a finite moment of order `p s` under the target, and let the sum over `t`
of `ℙ(τ > t) ^ (1 / q - 1 / p)` be finite. Then the estimate has a finite `q`-th moment and its mean
is the expectation of `h` under the target.

```lean
Telescopic.RunConverges.estimate_of_start.{u_1, u_2} {Ω : Type u_1} [MeasurableSpace Ω] {L : ℕ}
  {μ : MeasureTheory.Measure Ω} {E : Type u_2} [MeasurableSpace E] {P : ProbabilityTheory.Kernel E E}
  [ProbabilityTheory.IsMarkovKernel P] {π₀ π : MeasureTheory.Measure E} [MeasureTheory.IsProbabilityMeasure π₀]
  [MeasureTheory.IsProbabilityMeasure π] {W : ℕ → Ω → E × E} (hrun : Telescopic.RunConverges P π₀ π L μ W)
  (hP : P.Invariant π) {s : ℝ} (hs : (1 : ℝ) ≤ s) {M : ENNReal} (hM : M ≠ ⊤) (hb : Telescopic.HolderBound s M π₀ π)
  {S : Finset ℕ} (hS : S.Nonempty) {h : E → ℝ} {p q : ENNReal} (hq : (1 : ENNReal) ≤ q) (hqp : q < p)
  (hh : MeasureTheory.MemLp h (p * ENNReal.ofReal s) π)
  (htail : ∑' (t : ℕ), μ {ω | ↑t < Telescopic.meetingTime L W ω} ^ ((1 : ℝ) / q.toReal - (1 : ℝ) / p.toReal) ≠ ⊤) :
  MeasureTheory.MemLp (Telescopic.replicateEstimate S L W h) q μ ∧
    ∫ (ω : Ω), Telescopic.replicateEstimate S L W h ω ∂μ = ∫ (x : E), h x ∂π
```

Rests on: `Telescopic.RunConverges`, `Telescopic.variation`, `Telescopic.chainLaw`, `Telescopic.meetingTime`, `Telescopic.replicateEstimate`, `Telescopic.estimate`, `Telescopic.lagCount`, `Telescopic.lagDiff`, `Telescopic.pathX`, `Telescopic.pathY`, `Telescopic.HolderBound`

### `Telescopic.runConverges_of_variation`
<!-- Telescopic.runConverges_of_variation | 3395507179709435934 | 16315448648465163951 -->

**From convergence to the run.** The coupling moves each chain by `P`, chains can meet from most
states of `π`, the law of the chain converges to `π` in total variation, and the lag is at
least 1.

```lean
Telescopic.runConverges_of_variation.{u_1, u_2} {Ω : Type u_1} [MeasurableSpace Ω] {L : ℕ} {μ : MeasureTheory.Measure Ω}
  {E : Type u_2} [MeasurableSpace E] [MeasurableEq E] {P : ProbabilityTheory.Kernel E E}
  {Q : ProbabilityTheory.Kernel (E × E) (E × E)} [ProbabilityTheory.IsMarkovKernel P]
  [ProbabilityTheory.IsMarkovKernel Q] {π₀ π : MeasureTheory.Measure E} [MeasureTheory.IsProbabilityMeasure π₀]
  [MeasureTheory.IsProbabilityMeasure π] {W : ℕ → Ω → E × E} (hQ : Telescopic.IsCoupling P Q)
  (hW : Telescopic.IsReplicate P Q π₀ L μ W) (hL : (1 : ℕ) ≤ L) (hloc : Telescopic.MeetsLocally Q π)
  (hlim :
    Filter.Tendsto (fun t => Telescopic.variation (Telescopic.chainLaw π₀ P t) π) Filter.atTop (nhds (0 : ENNReal))) :
  Telescopic.RunConverges P π₀ π L μ W
```

Rests on: `Telescopic.IsCoupling`, `Telescopic.IsReplicate`, `Telescopic.laneStep`, `Telescopic.MeetsLocally`, `Telescopic.variation`, `Telescopic.chainLaw`, `Telescopic.RunConverges`, `Telescopic.meetingTime`, `Telescopic.replicateEstimate`, `Telescopic.estimate`, `Telescopic.lagCount`, `Telescopic.lagDiff`, `Telescopic.pathX`, `Telescopic.pathY`

### `Telescopic.runConverges_of_meetsLocally`
<!-- Telescopic.runConverges_of_meetsLocally | 7871785152600415603 | 15343633405622279894 -->

**Any kernel that leaves the target invariant and can meet from most states.** The start has a
density with respect to the probability `π`, bounded or not, and the lag is at least 1. A mixture
has the property `MeetsLocally` when one of its components does (`MeetsLocally.family`).

```lean
Telescopic.runConverges_of_meetsLocally.{u_1, u_2} {Ω : Type u_1} [MeasurableSpace Ω] {L : ℕ}
  {μ : MeasureTheory.Measure Ω} {E : Type u_2} [MeasurableSpace E] [MeasurableEq E] {P : ProbabilityTheory.Kernel E E}
  {Q : ProbabilityTheory.Kernel (E × E) (E × E)} [ProbabilityTheory.IsMarkovKernel P] {π₀ π : MeasureTheory.Measure E}
  [MeasureTheory.IsProbabilityMeasure π₀] [MeasureTheory.IsProbabilityMeasure π] {W : ℕ → Ω → E × E}
  (hP : P.Invariant π) (hQ : Telescopic.Couples P Q) (hloc : Telescopic.MeetsLocally Q π)
  (hπ₀ : π₀.AbsolutelyContinuous π) (hW : Telescopic.IsReplicate P Q π₀ L μ W) (hL : (1 : ℕ) ≤ L) :
  Telescopic.RunConverges P π₀ π L μ W
```

Rests on: `Telescopic.Couples`, `Telescopic.MeetsLocally`, `Telescopic.IsReplicate`, `Telescopic.laneStep`, `Telescopic.RunConverges`, `Telescopic.variation`, `Telescopic.chainLaw`, `Telescopic.meetingTime`, `Telescopic.replicateEstimate`, `Telescopic.estimate`, `Telescopic.lagCount`, `Telescopic.lagDiff`, `Telescopic.pathX`, `Telescopic.pathY`

### `Telescopic.runConverges_langevin`
<!-- Telescopic.runConverges_langevin | 1309751136250373623 | 11723088225672661287 -->

**MALA and tamed MALA, from every start.** The density `f` of the target is measurable, finite
at every point, and has a finite and positive integral. It need not be normalized, bounded or
positive. The drift `h` is any measurable function, `B` is invertible, the coupled step uses the
reflection coupling, and the lag is at least 1. The start can be a point, and can lie outside the
support.

```lean
Telescopic.runConverges_langevin.{u_1, u_2} {Ω : Type u_1} [MeasurableSpace Ω] {L : ℕ} {μ : MeasureTheory.Measure Ω}
  {E : Type u_2} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E] [MeasurableSpace E]
  [BorelSpace E] (B : E ≃L[ℝ] E) {h : E → E} {f : E → ENNReal} {π₀ : MeasureTheory.Measure E}
  [MeasureTheory.IsProbabilityMeasure π₀] {W : ℕ → Ω → E × E} (hf : Measurable f) (hf' : ∀ (x : E), f x ≠ ⊤)
  (h0 : ∫⁻ (x : E), f x ≠ (0 : ENNReal)) (h1 : ∫⁻ (x : E), f x ≠ ⊤) (hh : Measurable h)
  (hW : Telescopic.IsReplicate (Telescopic.langevin (↑B) h f) (Telescopic.coupledLangevin h B f) π₀ L μ W)
  (hL : (1 : ℕ) ≤ L) :
  Telescopic.RunConverges (Telescopic.langevin (↑B) h f) π₀ (Telescopic.normalized MeasureTheory.volume f) L μ W
```

Rests on: `Telescopic.IsReplicate`, `Telescopic.laneStep`, `Telescopic.langevin`, `Telescopic.metropolis`, `Telescopic.moved`, `Telescopic.settle`, `Telescopic.langevinProposal`, `Telescopic.langevinRatio`, `Telescopic.coupledLangevin`, `Telescopic.coupledMetropolis`, `Telescopic.sharedUniform`, `Telescopic.both`, `Telescopic.reflectionNoise`, `Telescopic.residual`, `Telescopic.meets`, `Telescopic.reflect`, `Telescopic.whitened`, `Telescopic.RunConverges`, `Telescopic.variation`, `Telescopic.chainLaw`, `Telescopic.meetingTime`, `Telescopic.replicateEstimate`, `Telescopic.estimate`, `Telescopic.lagCount`, `Telescopic.lagDiff`, `Telescopic.pathX`, `Telescopic.pathY`, `Telescopic.normalized`

### `Telescopic.runConverges_randomWalk`
<!-- Telescopic.runConverges_randomWalk | 15492716698001101700 | 13702011099869872330 -->

**The random walk, from every start and with both couplings.** The density `f` of the target is
measurable, finite at every point, and has a finite and positive integral. The factor `B` is
invertible and the lag is at least 1. The coupled step `Q` uses the reflection coupling or the
rejection coupling of the two proposals. The start can be a point, and can lie outside the
support.

```lean
Telescopic.runConverges_randomWalk.{u_1, u_2} {Ω : Type u_1} [MeasurableSpace Ω] {L : ℕ} {μ : MeasureTheory.Measure Ω}
  {E : Type u_2} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E] [MeasurableSpace E]
  [BorelSpace E] (B : E ≃L[ℝ] E) {f : E → ENNReal} {π₀ : MeasureTheory.Measure E}
  [MeasureTheory.IsProbabilityMeasure π₀] {W : ℕ → Ω → E × E} (hf : Measurable f) (hf' : ∀ (x : E), f x ≠ ⊤)
  (h0 : ∫⁻ (x : E), f x ≠ (0 : ENNReal)) (h1 : ∫⁻ (x : E), f x ≠ ⊤) {Q : ProbabilityTheory.Kernel (E × E) (E × E)}
  (hQ : Q = Telescopic.coupledLangevin (0 : E → E) B f ∨ Q = Telescopic.rejectionLangevin B ⋯ ⋯ f)
  (hW : Telescopic.IsReplicate (Telescopic.randomWalk (↑B) f) Q π₀ L μ W) (hL : (1 : ℕ) ≤ L) :
  Telescopic.RunConverges (Telescopic.randomWalk (↑B) f) π₀ (Telescopic.normalized MeasureTheory.volume f) L μ W
```

Rests on: `Telescopic.coupledLangevin`, `Telescopic.coupledMetropolis`, `Telescopic.moved`, `Telescopic.sharedUniform`, `Telescopic.both`, `Telescopic.settle`, `Telescopic.reflectionNoise`, `Telescopic.residual`, `Telescopic.meets`, `Telescopic.reflect`, `Telescopic.whitened`, `Telescopic.langevinProposal`, `Telescopic.langevinRatio`, `Telescopic.rejectionLangevin`, `Telescopic.rejectionKernel`, `Telescopic.rejectionCoupling`, `Telescopic.rowPair`, `Telescopic.meetSet`, `Telescopic.firstHit`, `Telescopic.acceptSet`, `Telescopic.rowLaw`, `Telescopic.iid`, `Telescopic.langevinDensity`, `Telescopic.gaussianWeight`, `Telescopic.langevinResidual`, `Telescopic.langevinMoveRatio`, `Telescopic.IsReplicate`, `Telescopic.laneStep`, `Telescopic.randomWalk`, `Telescopic.metropolis`, `Telescopic.RunConverges`, `Telescopic.variation`, `Telescopic.chainLaw`, `Telescopic.meetingTime`, `Telescopic.replicateEstimate`, `Telescopic.estimate`, `Telescopic.lagCount`, `Telescopic.lagDiff`, `Telescopic.pathX`, `Telescopic.pathY`, `Telescopic.normalized`

### `Telescopic.runConverges_hmc_of_end`
<!-- Telescopic.runConverges_hmc_of_end | 2201739176826445709 | 16679069939578272684 -->

**HMC, when the first trajectory ends in a law with a density.** The target is as in
`runConverges_langevin`, the random-walk step is taken with positive probability, `g` is any
measurable function, and the lag is at least 1. For every set `s` of volume 0, from almost every
state of the start and for almost every step size, a trajectory ends in `s` with probability 0. The
factor `B` of the random walk is invertible.

```lean
Telescopic.runConverges_hmc_of_end.{u_1, u_2} {Ω : Type u_1} [MeasurableSpace Ω] {L : ℕ} {μ : MeasureTheory.Measure Ω}
  {E : Type u_2} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E] [MeasurableSpace E]
  [BorelSpace E] (B : E ≃L[ℝ] E) {g : E → E} {f : E → ENNReal} {π₀ : MeasureTheory.Measure E}
  [MeasureTheory.IsProbabilityMeasure π₀] {W : ℕ → Ω → E × E} (C : E →L[ℝ] E) (n : ℕ) (ν : MeasureTheory.Measure ℝ)
  [MeasureTheory.IsProbabilityMeasure ν] (γ : MeasureTheory.Measure Bool) [MeasureTheory.IsProbabilityMeasure γ]
  (hf : Measurable f) (hf' : ∀ (x : E), f x ≠ ⊤) (h0 : ∫⁻ (x : E), f x ≠ (0 : ENNReal)) (h1 : ∫⁻ (x : E), f x ≠ ⊤)
  (hg : Measurable g) (hγ : γ {false} ≠ (0 : ENNReal))
  (hend :
    ∀ (s : Set E),
      MeasurableSet s →
        MeasureTheory.volume s = (0 : ENNReal) →
          ∀ᵐ (x : E) ∂π₀,
            ∀ᵐ (ε : ℝ) ∂ν,
              (ProbabilityTheory.stdGaussian E) {p | ((Telescopic.leap (ε • C) (ε • g))^[n] (x, p)).1 ∈ s} =
                (0 : ENNReal))
  (hW : Telescopic.IsReplicate (Telescopic.hmc C g f n (↑B) ν γ) (Telescopic.coupledHmc C g f n B ν γ) π₀ L μ W)
  (hL : (1 : ℕ) ≤ L) :
  Telescopic.RunConverges (Telescopic.hmc C g f n (↑B) ν γ) π₀ (Telescopic.normalized MeasureTheory.volume f) L μ W
```

Rests on: `Telescopic.leap`, `Telescopic.IsReplicate`, `Telescopic.laneStep`, `Telescopic.hmc`, `Telescopic.mixture`, `Telescopic.family`, `Telescopic.trajectories`, `Telescopic.moved`, `Telescopic.trajectoryMap`, `Telescopic.settle`, `Telescopic.leapRatio`, `Telescopic.randomWalk`, `Telescopic.metropolis`, `Telescopic.coupledHmc`, `Telescopic.coupledTrajectories`, `Telescopic.coupledLangevin`, `Telescopic.coupledMetropolis`, `Telescopic.sharedUniform`, `Telescopic.both`, `Telescopic.reflectionNoise`, `Telescopic.residual`, `Telescopic.meets`, `Telescopic.reflect`, `Telescopic.whitened`, `Telescopic.langevinProposal`, `Telescopic.langevinRatio`, `Telescopic.RunConverges`, `Telescopic.variation`, `Telescopic.chainLaw`, `Telescopic.meetingTime`, `Telescopic.replicateEstimate`, `Telescopic.estimate`, `Telescopic.lagCount`, `Telescopic.lagDiff`, `Telescopic.pathX`, `Telescopic.pathY`, `Telescopic.normalized`

### `Telescopic.runConverges_hmc`
<!-- Telescopic.runConverges_hmc | 18309676073549465294 | 4441828910590384450 -->

**HMC, from every start with a density** with respect to Lebesgue measure. The target is as in
`runConverges_langevin`, the random-walk step is taken with positive probability, `g` is any
measurable function, and the lag is at least 1. The factor `B` of the random walk is invertible.

```lean
Telescopic.runConverges_hmc.{u_1, u_2} {Ω : Type u_1} [MeasurableSpace Ω] {L : ℕ} {μ : MeasureTheory.Measure Ω}
  {E : Type u_2} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E] [MeasurableSpace E]
  [BorelSpace E] (B : E ≃L[ℝ] E) {g : E → E} {f : E → ENNReal} {π₀ : MeasureTheory.Measure E}
  [MeasureTheory.IsProbabilityMeasure π₀] {W : ℕ → Ω → E × E} (C : E →L[ℝ] E) (n : ℕ) (ν : MeasureTheory.Measure ℝ)
  [MeasureTheory.IsProbabilityMeasure ν] (γ : MeasureTheory.Measure Bool) [MeasureTheory.IsProbabilityMeasure γ]
  (hf : Measurable f) (hf' : ∀ (x : E), f x ≠ ⊤) (h0 : ∫⁻ (x : E), f x ≠ (0 : ENNReal)) (h1 : ∫⁻ (x : E), f x ≠ ⊤)
  (hg : Measurable g) (hγ : γ {false} ≠ (0 : ENNReal)) (hπ₀ : π₀.AbsolutelyContinuous MeasureTheory.volume)
  (hW : Telescopic.IsReplicate (Telescopic.hmc C g f n (↑B) ν γ) (Telescopic.coupledHmc C g f n B ν γ) π₀ L μ W)
  (hL : (1 : ℕ) ≤ L) :
  Telescopic.RunConverges (Telescopic.hmc C g f n (↑B) ν γ) π₀ (Telescopic.normalized MeasureTheory.volume f) L μ W
```

Rests on: `Telescopic.IsReplicate`, `Telescopic.laneStep`, `Telescopic.hmc`, `Telescopic.mixture`, `Telescopic.family`, `Telescopic.trajectories`, `Telescopic.moved`, `Telescopic.trajectoryMap`, `Telescopic.settle`, `Telescopic.leap`, `Telescopic.leapRatio`, `Telescopic.randomWalk`, `Telescopic.metropolis`, `Telescopic.coupledHmc`, `Telescopic.coupledTrajectories`, `Telescopic.coupledLangevin`, `Telescopic.coupledMetropolis`, `Telescopic.sharedUniform`, `Telescopic.both`, `Telescopic.reflectionNoise`, `Telescopic.residual`, `Telescopic.meets`, `Telescopic.reflect`, `Telescopic.whitened`, `Telescopic.langevinProposal`, `Telescopic.langevinRatio`, `Telescopic.RunConverges`, `Telescopic.variation`, `Telescopic.chainLaw`, `Telescopic.meetingTime`, `Telescopic.replicateEstimate`, `Telescopic.estimate`, `Telescopic.lagCount`, `Telescopic.lagDiff`, `Telescopic.pathX`, `Telescopic.pathY`, `Telescopic.normalized`

### `Telescopic.runConverges_hmc_of_acceptance`
<!-- Telescopic.runConverges_hmc_of_acceptance | 14324623721252061765 | 8841011398413082805 -->

**HMC, when the random walk is accepted often enough.** The target is as in
`runConverges_langevin`, the random-walk step is taken with positive probability, `g` is any
measurable function, and the lag is at least 1. The random-walk step is accepted with probability at
least `a > 0` from every point where `f` is positive and from almost every state of the start. The
number of leapfrog steps is arbitrary, and the start can be a point. The factor `B` of the random
walk is invertible.

```lean
Telescopic.runConverges_hmc_of_acceptance.{u_1, u_2} {Ω : Type u_1} [MeasurableSpace Ω] {L : ℕ}
  {μ : MeasureTheory.Measure Ω} {E : Type u_2} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]
  [MeasurableSpace E] [BorelSpace E] (B : E ≃L[ℝ] E) {g : E → E} {f : E → ENNReal} {π₀ : MeasureTheory.Measure E}
  [MeasureTheory.IsProbabilityMeasure π₀] {W : ℕ → Ω → E × E} (C : E →L[ℝ] E) (n : ℕ) (ν : MeasureTheory.Measure ℝ)
  [MeasureTheory.IsProbabilityMeasure ν] (γ : MeasureTheory.Measure Bool) [MeasureTheory.IsProbabilityMeasure γ]
  (hf : Measurable f) (hf' : ∀ (x : E), f x ≠ ⊤) (h0 : ∫⁻ (x : E), f x ≠ (0 : ENNReal)) (h1 : ∫⁻ (x : E), f x ≠ ⊤)
  (hg : Measurable g) (hγ : γ {false} ≠ (0 : ENNReal)) {a : ENNReal} (ha : a ≠ (0 : ENNReal))
  (hacc : ∀ (x : E), f x ≠ (0 : ENNReal) → a ≤ Telescopic.walkAcceptance (↑B) f x)
  (hstart : ∀ᵐ (x : E) ∂π₀, a ≤ Telescopic.walkAcceptance (↑B) f x)
  (hW : Telescopic.IsReplicate (Telescopic.hmc C g f n (↑B) ν γ) (Telescopic.coupledHmc C g f n B ν γ) π₀ L μ W)
  (hL : (1 : ℕ) ≤ L) :
  Telescopic.RunConverges (Telescopic.hmc C g f n (↑B) ν γ) π₀ (Telescopic.normalized MeasureTheory.volume f) L μ W
```

Rests on: `Telescopic.walkAcceptance`, `Telescopic.IsReplicate`, `Telescopic.laneStep`, `Telescopic.hmc`, `Telescopic.mixture`, `Telescopic.family`, `Telescopic.trajectories`, `Telescopic.moved`, `Telescopic.trajectoryMap`, `Telescopic.settle`, `Telescopic.leap`, `Telescopic.leapRatio`, `Telescopic.randomWalk`, `Telescopic.metropolis`, `Telescopic.coupledHmc`, `Telescopic.coupledTrajectories`, `Telescopic.coupledLangevin`, `Telescopic.coupledMetropolis`, `Telescopic.sharedUniform`, `Telescopic.both`, `Telescopic.reflectionNoise`, `Telescopic.residual`, `Telescopic.meets`, `Telescopic.reflect`, `Telescopic.whitened`, `Telescopic.langevinProposal`, `Telescopic.langevinRatio`, `Telescopic.RunConverges`, `Telescopic.variation`, `Telescopic.chainLaw`, `Telescopic.meetingTime`, `Telescopic.replicateEstimate`, `Telescopic.estimate`, `Telescopic.lagCount`, `Telescopic.lagDiff`, `Telescopic.pathX`, `Telescopic.pathY`, `Telescopic.normalized`

### `Telescopic.runConverges_hmc_of_curvature`
<!-- Telescopic.runConverges_hmc_of_curvature | 4491660066607089336 | 15193719397563573248 -->

**HMC, from every start, when the curvature of the log-density is bounded.** The target has the
density `exp(ℓ)` up to a constant, with `ℓ` measurable and `exp(ℓ)` integrable. There are a function
`G` and an `M ≥ 0` such that `ℓ(y) ≥ ℓ(x) + ⟪G(x), y - x⟫ - (M / 2) ‖y - x‖²` for all `x` and `y`.
This holds when `ℓ` has a Lipschitz gradient `G` with the constant `M` (`le_of_gradient`). The
random-walk step is taken with positive probability, `g` is any measurable function, the number of
leapfrog steps is arbitrary, and the lag is at least 1. The start is arbitrary, and can be a point.
The factor `B` of the random walk is invertible.

```lean
Telescopic.runConverges_hmc_of_curvature.{u_1, u_2} {Ω : Type u_1} [MeasurableSpace Ω] {L : ℕ}
  {μ : MeasureTheory.Measure Ω} {E : Type u_2} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]
  [MeasurableSpace E] [BorelSpace E] (B : E ≃L[ℝ] E) {g : E → E} {π₀ : MeasureTheory.Measure E}
  [MeasureTheory.IsProbabilityMeasure π₀] {W : ℕ → Ω → E × E} (C : E →L[ℝ] E) (n : ℕ) (ν : MeasureTheory.Measure ℝ)
  [MeasureTheory.IsProbabilityMeasure ν] (γ : MeasureTheory.Measure Bool) [MeasureTheory.IsProbabilityMeasure γ]
  {ℓ : E → ℝ} (hℓ : Measurable ℓ) (h1 : ∫⁻ (x : E), ENNReal.ofReal (Real.exp (ℓ x)) ≠ ⊤) {G : E → E} {M : ℝ}
  (hM : (0 : ℝ) ≤ M) (h : ∀ (x y : E), ℓ x + inner ℝ (G x) (y - x) - M / (2 : ℝ) * ‖y - x‖ ^ (2 : ℕ) ≤ ℓ y)
  (hg : Measurable g) (hγ : γ {false} ≠ (0 : ENNReal))
  (hW :
    Telescopic.IsReplicate (Telescopic.hmc C g (fun x => ENNReal.ofReal (Real.exp (ℓ x))) n (↑B) ν γ)
      (Telescopic.coupledHmc C g (fun x => ENNReal.ofReal (Real.exp (ℓ x))) n B ν γ) π₀ L μ W)
  (hL : (1 : ℕ) ≤ L) :
  Telescopic.RunConverges (Telescopic.hmc C g (fun x => ENNReal.ofReal (Real.exp (ℓ x))) n (↑B) ν γ) π₀
    (Telescopic.normalized MeasureTheory.volume fun x => ENNReal.ofReal (Real.exp (ℓ x))) L μ W
```

Rests on: `Telescopic.IsReplicate`, `Telescopic.laneStep`, `Telescopic.hmc`, `Telescopic.mixture`, `Telescopic.family`, `Telescopic.trajectories`, `Telescopic.moved`, `Telescopic.trajectoryMap`, `Telescopic.settle`, `Telescopic.leap`, `Telescopic.leapRatio`, `Telescopic.randomWalk`, `Telescopic.metropolis`, `Telescopic.coupledHmc`, `Telescopic.coupledTrajectories`, `Telescopic.coupledLangevin`, `Telescopic.coupledMetropolis`, `Telescopic.sharedUniform`, `Telescopic.both`, `Telescopic.reflectionNoise`, `Telescopic.residual`, `Telescopic.meets`, `Telescopic.reflect`, `Telescopic.whitened`, `Telescopic.langevinProposal`, `Telescopic.langevinRatio`, `Telescopic.RunConverges`, `Telescopic.variation`, `Telescopic.chainLaw`, `Telescopic.meetingTime`, `Telescopic.replicateEstimate`, `Telescopic.estimate`, `Telescopic.lagCount`, `Telescopic.lagDiff`, `Telescopic.pathX`, `Telescopic.pathY`, `Telescopic.normalized`

### `Telescopic.runConverges_hmc_of_balls`
<!-- Telescopic.runConverges_hmc_of_balls | 2870826297758485252 | 3844956044871248966 -->

**HMC, when the density is large in a ball near every state.** The target is as in
`runConverges_langevin`. There are an `r > 0`, a `D` and a `κ > 0` such that every point `x` with
`f(x) ≠ 0` lies within distance `D` of the center of some ball of radius `r` on which `f` is at
least `κ f(x)`. The random-walk step is taken with positive probability, `g` is any measurable
function, the number of leapfrog steps is arbitrary, and the lag is at least 1. The start gives
probability 0 to the points where `f` is 0, and is otherwise arbitrary. The factor `B` of the random
walk is invertible.

```lean
Telescopic.runConverges_hmc_of_balls.{u_1, u_2} {Ω : Type u_1} [MeasurableSpace Ω] {L : ℕ} {μ : MeasureTheory.Measure Ω}
  {E : Type u_2} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E] [MeasurableSpace E]
  [BorelSpace E] (B : E ≃L[ℝ] E) {g : E → E} {f : E → ENNReal} {π₀ : MeasureTheory.Measure E}
  [MeasureTheory.IsProbabilityMeasure π₀] {W : ℕ → Ω → E × E} (C : E →L[ℝ] E) (n : ℕ) (ν : MeasureTheory.Measure ℝ)
  [MeasureTheory.IsProbabilityMeasure ν] (γ : MeasureTheory.Measure Bool) [MeasureTheory.IsProbabilityMeasure γ]
  (hf : Measurable f) (hf' : ∀ (x : E), f x ≠ ⊤) (h0 : ∫⁻ (x : E), f x ≠ (0 : ENNReal)) (h1 : ∫⁻ (x : E), f x ≠ ⊤)
  (hg : Measurable g) (hγ : γ {false} ≠ (0 : ENNReal)) {r D : ℝ} (hr : (0 : ℝ) < r) {κ : ENNReal}
  (hκ : κ ≠ (0 : ENNReal))
  (h : ∀ (x : E), f x ≠ (0 : ENNReal) → ∃ c, ‖c - x‖ ≤ D ∧ ∀ (y : E), ‖y - c‖ ≤ r → κ * f x ≤ f y)
  (hstart : ∀ᵐ (x : E) ∂π₀, f x ≠ (0 : ENNReal))
  (hW : Telescopic.IsReplicate (Telescopic.hmc C g f n (↑B) ν γ) (Telescopic.coupledHmc C g f n B ν γ) π₀ L μ W)
  (hL : (1 : ℕ) ≤ L) :
  Telescopic.RunConverges (Telescopic.hmc C g f n (↑B) ν γ) π₀ (Telescopic.normalized MeasureTheory.volume f) L μ W
```

Rests on: `Telescopic.IsReplicate`, `Telescopic.laneStep`, `Telescopic.hmc`, `Telescopic.mixture`, `Telescopic.family`, `Telescopic.trajectories`, `Telescopic.moved`, `Telescopic.trajectoryMap`, `Telescopic.settle`, `Telescopic.leap`, `Telescopic.leapRatio`, `Telescopic.randomWalk`, `Telescopic.metropolis`, `Telescopic.coupledHmc`, `Telescopic.coupledTrajectories`, `Telescopic.coupledLangevin`, `Telescopic.coupledMetropolis`, `Telescopic.sharedUniform`, `Telescopic.both`, `Telescopic.reflectionNoise`, `Telescopic.residual`, `Telescopic.meets`, `Telescopic.reflect`, `Telescopic.whitened`, `Telescopic.langevinProposal`, `Telescopic.langevinRatio`, `Telescopic.RunConverges`, `Telescopic.variation`, `Telescopic.chainLaw`, `Telescopic.meetingTime`, `Telescopic.replicateEstimate`, `Telescopic.estimate`, `Telescopic.lagCount`, `Telescopic.lagDiff`, `Telescopic.pathX`, `Telescopic.pathY`, `Telescopic.normalized`

### `Telescopic.runConverges_independence`
<!-- Telescopic.runConverges_independence | 11485759751991056401 | 4753858791227385313 -->

**The independence kernel with shared draws.** It proposes from the law `ν` and accepts with the
ratio of the measurable weights `w`, whose mean under `ν` is finite and positive. The weights can be
unbounded. The target is `ν` weighted by `w`, normalized. The start gives probability 0 to the
states of infinite weight, and the lag is at least 1.

```lean
Telescopic.runConverges_independence.{u_1, u_2} {Ω : Type u_1} [MeasurableSpace Ω] {L : ℕ} {μ : MeasureTheory.Measure Ω}
  {X : Type u_2} [MeasurableSpace X] [MeasurableEq X] {ν π₀ : MeasureTheory.Measure X}
  [MeasureTheory.IsProbabilityMeasure ν] [MeasureTheory.IsProbabilityMeasure π₀] {w : X → ENNReal} (hw : Measurable w)
  (h0 : ∫⁻ (x : X), w x ∂ν ≠ (0 : ENNReal)) (h1 : ∫⁻ (x : X), w x ∂ν ≠ ⊤) (hstart : ∀ᵐ (x : X) ∂π₀, w x ≠ ⊤)
  {W : ℕ → Ω → X × X}
  (hW :
    Telescopic.IsReplicate (Telescopic.independence ν fun e => w e.2 / w e.1)
      (Telescopic.sharedIndependence ν fun e => w e.2 / w e.1) π₀ L μ W)
  (hL : (1 : ℕ) ≤ L) :
  Telescopic.RunConverges (Telescopic.independence ν fun e => w e.2 / w e.1) π₀ (Telescopic.normalized ν w) L μ W
```

Rests on: `Telescopic.IsReplicate`, `Telescopic.laneStep`, `Telescopic.independence`, `Telescopic.metropolis`, `Telescopic.moved`, `Telescopic.settle`, `Telescopic.sharedIndependence`, `Telescopic.coupledMetropolis`, `Telescopic.sharedUniform`, `Telescopic.both`, `Telescopic.common`, `Telescopic.RunConverges`, `Telescopic.variation`, `Telescopic.chainLaw`, `Telescopic.meetingTime`, `Telescopic.replicateEstimate`, `Telescopic.estimate`, `Telescopic.lagCount`, `Telescopic.lagDiff`, `Telescopic.pathX`, `Telescopic.pathY`, `Telescopic.normalized`

### `Telescopic.runConverges_independence_density`
<!-- Telescopic.runConverges_independence_density | 14408528903959283439 | 12393885165774712419 -->

**The independence kernel for two densities.** The proposal has the density `q` with respect to
`m` and the target the density `f`, both measurable and finite at every point, and `f` has a finite
and positive integral. The kernel accepts with the ratio of `f / q`. At almost every point where `f`
is positive, `q` is positive. The start gives probability 0 to the points where `f` is positive and
`q` is 0, from which the chain would never move, and the lag is at least 1.

```lean
Telescopic.runConverges_independence_density.{u_1, u_2} {Ω : Type u_1} [MeasurableSpace Ω] {L : ℕ}
  {μ : MeasureTheory.Measure Ω} {X : Type u_2} [MeasurableSpace X] [MeasurableEq X] {m π₀ : MeasureTheory.Measure X}
  {f q : X → ENNReal} [MeasureTheory.IsProbabilityMeasure (m.withDensity q)] [MeasureTheory.IsProbabilityMeasure π₀]
  (hf : Measurable f) (hf' : ∀ (x : X), f x ≠ ⊤) (hq : Measurable q) (hq' : ∀ (x : X), q x ≠ ⊤)
  (h0 : ∫⁻ (x : X), f x ∂m ≠ (0 : ENNReal)) (h1 : ∫⁻ (x : X), f x ∂m ≠ ⊤)
  (hpos : ∀ᵐ (x : X) ∂m, f x ≠ (0 : ENNReal) → q x ≠ (0 : ENNReal))
  (hstart : ∀ᵐ (x : X) ∂π₀, f x ≠ (0 : ENNReal) → q x ≠ (0 : ENNReal)) {W : ℕ → Ω → X × X}
  (hW :
    Telescopic.IsReplicate (Telescopic.independence (m.withDensity q) fun e => f e.2 / q e.2 / (f e.1 / q e.1))
      (Telescopic.sharedIndependence (m.withDensity q) fun e => f e.2 / q e.2 / (f e.1 / q e.1)) π₀ L μ W)
  (hL : (1 : ℕ) ≤ L) :
  Telescopic.RunConverges (Telescopic.independence (m.withDensity q) fun e => f e.2 / q e.2 / (f e.1 / q e.1)) π₀
    (Telescopic.normalized m f) L μ W
```

Rests on: `Telescopic.IsReplicate`, `Telescopic.laneStep`, `Telescopic.independence`, `Telescopic.metropolis`, `Telescopic.moved`, `Telescopic.settle`, `Telescopic.sharedIndependence`, `Telescopic.coupledMetropolis`, `Telescopic.sharedUniform`, `Telescopic.both`, `Telescopic.common`, `Telescopic.RunConverges`, `Telescopic.variation`, `Telescopic.chainLaw`, `Telescopic.meetingTime`, `Telescopic.replicateEstimate`, `Telescopic.estimate`, `Telescopic.lagCount`, `Telescopic.lagDiff`, `Telescopic.pathX`, `Telescopic.pathY`, `Telescopic.normalized`

## Telescopic.Convergence.Moments

### `Telescopic.lintegral_chainLaw_independence_le`
<!-- Telescopic.lintegral_chainLaw_independence_le | 13985902900110942260 | 14300837008542627356 -->

**Means along the chain are bounded.** Let the independence kernel propose from `ν` and accept
with the ratio of measurable weights `w ≤ M`, with `M` finite, and let `m`, the mean of `w` under
`ν`, be positive. Then for every nonnegative measurable `V` and every start `π₀`, the mean of `V`
under the law of the chain at every time is at most `∫ V dπ₀ + (M / m) ∫ V dν`.

Proof: one step takes the mean `a` of `V` to at most `(1 - m / M) a + ∫ V dν`.

```lean
Telescopic.lintegral_chainLaw_independence_le.{u_1} {X : Type u_1} [MeasurableSpace X] {ν π₀ : MeasureTheory.Measure X}
  [MeasureTheory.IsProbabilityMeasure ν] [MeasureTheory.IsProbabilityMeasure π₀] {w : X → ENNReal} {M : ENNReal}
  (hw : Measurable w) (hM : ∀ (x : X), w x ≤ M) (hM' : M ≠ ⊤) (h0 : ∫⁻ (x : X), w x ∂ν ≠ (0 : ENNReal))
  {V : X → ENNReal} (hV : Measurable V) (t : ℕ) :
  ∫⁻ (x : X), V x ∂Telescopic.chainLaw π₀ (Telescopic.independence ν fun e => w e.2 / w e.1) t ≤
    ∫⁻ (x : X), V x ∂π₀ + (M / ∫⁻ (x : X), w x ∂ν) * ∫⁻ (x : X), V x ∂ν
```

Rests on: `Telescopic.chainLaw`, `Telescopic.independence`, `Telescopic.metropolis`, `Telescopic.moved`, `Telescopic.settle`

### `Telescopic.estimate_independence_bounded`
<!-- Telescopic.estimate_independence_bounded | 6235515255565829396 | 10203951636862613827 -->

**No condition on the run is left.** The independence kernel proposes from `ν` and accepts with
the ratio of measurable weights `w`, which are at most a finite `M` and have a positive mean under
`ν`. The two chains of a pair share the proposal and the uniform. Let `1 ≤ q < p < ∞`, and let `h`
have a finite `p`-th moment under the proposal and under the start, which can be a point. Then for
every lag `L ≥ 1` and every nonempty set `S` of averaged times the estimate has a finite `q`-th
moment, and its mean is the expectation of `h` under the normalized target, which is `ν` weighted
by `w`.

```lean
Telescopic.estimate_independence_bounded.{u_1, u_2} {X : Type u_1} {Ω : Type u_2} [MeasurableSpace X]
  [MeasurableSpace Ω] {ν π₀ : MeasureTheory.Measure X} [MeasureTheory.IsProbabilityMeasure ν]
  [MeasureTheory.IsProbabilityMeasure π₀] {w : X → ENNReal} {M : ENNReal} [MeasurableEq X] {L : ℕ}
  {μ : MeasureTheory.Measure Ω} {W : ℕ → Ω → X × X} (hw : Measurable w) (hM : ∀ (x : X), w x ≤ M) (hM' : M ≠ ⊤)
  (h0 : ∫⁻ (x : X), w x ∂ν ≠ (0 : ENNReal))
  (hW :
    Telescopic.IsReplicate (Telescopic.independence ν fun e => w e.2 / w e.1)
      (Telescopic.sharedIndependence ν fun e => w e.2 / w e.1) π₀ L μ W)
  (hL : (1 : ℕ) ≤ L) {S : Finset ℕ} (hS : S.Nonempty) {h : X → ℝ} (hh : Measurable h) {p q : ENNReal}
  (hq : (1 : ENNReal) ≤ q) (hqp : q < p) (hp : p ≠ ⊤) (hν : MeasureTheory.MemLp h p ν)
  (hπ₀ : MeasureTheory.MemLp h p π₀) :
  MeasureTheory.MemLp (Telescopic.replicateEstimate S L W h) q μ ∧
    ∫ (ω : Ω), Telescopic.replicateEstimate S L W h ω ∂μ = ∫ (x : X), h x ∂Telescopic.normalized ν w
```

Rests on: `Telescopic.IsReplicate`, `Telescopic.laneStep`, `Telescopic.independence`, `Telescopic.metropolis`, `Telescopic.moved`, `Telescopic.settle`, `Telescopic.sharedIndependence`, `Telescopic.coupledMetropolis`, `Telescopic.sharedUniform`, `Telescopic.both`, `Telescopic.common`, `Telescopic.replicateEstimate`, `Telescopic.estimate`, `Telescopic.lagCount`, `Telescopic.lagDiff`, `Telescopic.meetingTime`, `Telescopic.pathX`, `Telescopic.pathY`, `Telescopic.normalized`

## Telescopic.Convergence.Warp

### `Telescopic.chainLaw_pullback`
<!-- Telescopic.chainLaw_pullback | 2069544765158462004 | 11092438359842022121 -->

The law of the chain of a pulled-back kernel is the image under `T` of the law of the chain in
the coordinates `u`, when `S` inverts `T` and almost every state of the start lies in the image
of `T`.

```lean
Telescopic.chainLaw_pullback.{u_1, u_2} {X : Type u_1} {U : Type u_2} [MeasurableSpace X] [MeasurableSpace U]
  {T : U → X} {S : X → U} {K : ProbabilityTheory.Kernel U U} {π₀ : MeasureTheory.Measure X} (hT : Measurable T)
  (hS : Measurable S) (hST : Function.LeftInverse S T) (hstart : ∀ᵐ (x : X) ∂π₀, T (S x) = x) (t : ℕ) :
  Telescopic.chainLaw π₀ (Telescopic.pullback T hS K) t =
    MeasureTheory.Measure.map T (Telescopic.chainLaw (MeasureTheory.Measure.map S π₀) K t)
```

Rests on: `Telescopic.chainLaw`, `Telescopic.pullback`

### `Telescopic.IsReplicate.of_pullback`
<!-- Telescopic.IsReplicate.of_pullback | 9865612143915996077 | 14467523280220794436 -->

**The coordinates of a run through a warp are a run.** Let `T` be measurable with the measurable
left inverse `S`. Take a replicate `W` of the kernel `K` and its coupling `Q` run through the warp,
from a start that lies in the image of `T` with probability 1. Then the pairs `(S X, S Y)` are a
replicate of `K` and `Q` themselves, from the image of the start under `S` and with the same
lag.

```lean
Telescopic.IsReplicate.of_pullback.{u_1, u_2, u_3} {X : Type u_1} {U : Type u_2} {Ω : Type u_3} [MeasurableSpace X]
  [MeasurableSpace U] [MeasurableSpace Ω] {T : U → X} {S : X → U} {K : ProbabilityTheory.Kernel U U}
  {Q : ProbabilityTheory.Kernel (U × U) (U × U)} {π₀ : MeasureTheory.Measure X} [MeasurableEq X] [MeasurableEq U]
  {L : ℕ} [ProbabilityTheory.IsMarkovKernel K] [ProbabilityTheory.IsMarkovKernel Q] {μ : MeasureTheory.Measure Ω}
  {W : ℕ → Ω → X × X} [MeasureTheory.IsProbabilityMeasure π₀] (hT : Measurable T) (hS : Measurable S)
  (hST : Function.LeftInverse S T) (hstart : ∀ᵐ (x : X) ∂π₀, T (S x) = x)
  (hW : Telescopic.IsReplicate (Telescopic.pullback T hS K) (Telescopic.pullback (Prod.map T T) ⋯ Q) π₀ L μ W) :
  Telescopic.IsReplicate K Q (MeasureTheory.Measure.map S π₀) L μ fun t ω => (S (W t ω).1, S (W t ω).2)
```

Rests on: `Telescopic.IsReplicate`, `Telescopic.laneStep`, `Telescopic.pullback`

### `Telescopic.normalized_map_pullback`
<!-- Telescopic.normalized_map_pullback | 4479606352008510377 | 563626932145616442 -->

**The pulled-back density gives the target.** Let `T` satisfy the conditions of
`map_pullback_density`: it is measurable and one-to-one, it has the derivative `T'` on a measurable
set `D` that holds almost every point, and `f` is 0 at almost every point outside `T(D)`. Then the
image under `T` of the normalized density `f(T u) |det T'(u)|` is the normalized density `f`, and
the two densities have the same integral.

```lean
Telescopic.normalized_map_pullback.{u_4} {E : Type u_4} [NormedAddCommGroup E] [NormedSpace ℝ E] [FiniteDimensional ℝ E]
  [MeasurableSpace E] [BorelSpace E] {T : E → E} {T' : E → E →L[ℝ] E} (hTm : Measurable T) (hT : Function.Injective T)
  (m : MeasureTheory.Measure E) [m.IsAddHaarMeasure] {D : Set E} (hD : MeasurableSet D) (hD0 : m Dᶜ = (0 : ENNReal))
  (hT' : ∀ u ∈ D, HasFDerivWithinAt T (T' u) D u) {f : E → ENNReal}
  (hsupp : ∀ᵐ (x : E) ∂m, x ∉ T '' D → f x = (0 : ENNReal)) :
  MeasureTheory.Measure.map T (Telescopic.normalized m fun u => f (T u) * ENNReal.ofReal |(T' u).det|) =
      Telescopic.normalized m f ∧
    ∫⁻ (u : E), f (T u) * ENNReal.ofReal |(T' u).det| ∂m = ∫⁻ (x : E), f x ∂m
```

Rests on: `Telescopic.normalized`

## Telescopic.Convergence.Automatic

### `Telescopic.RunConverges.pullback`
<!-- Telescopic.RunConverges.pullback | 11643708921109592086 | 8347133614190203069 -->

**What holds in the coordinates holds through the warp.** Let `T` be measurable with the
measurable left inverse `S`, and let the start `π₀` lie in the image of `T` with probability 1. Let
`W` be a replicate of the kernel `K` and its coupling `Q` run through the warp. If `RunConverges`
holds in the coordinates `u = S x`, for the pairs `(S X, S Y)`, the start `S(π₀)` and the target
`π'`, then it holds for `W`, with the start `π₀` and the target `T(π')`. By
`IsReplicate.of_pullback` the pairs `(S X, S Y)` are a replicate of `K` and `Q`, so the results for
runs without a warp give the assumption.

```lean
Telescopic.RunConverges.pullback.{u_1, u_2, u_3} {Ω : Type u_1} [MeasurableSpace Ω] {L : ℕ}
  {μ : MeasureTheory.Measure Ω} {X : Type u_2} {U : Type u_3} [MeasurableSpace X] [MeasurableSpace U] [MeasurableEq X]
  [MeasurableEq U] {T : U → X} {S : X → U} {K : ProbabilityTheory.Kernel U U} [ProbabilityTheory.IsMarkovKernel K]
  {Q : ProbabilityTheory.Kernel (U × U) (U × U)} [ProbabilityTheory.IsMarkovKernel Q] {π₀ : MeasureTheory.Measure X}
  [MeasureTheory.IsProbabilityMeasure π₀] {W : ℕ → Ω → X × X} (hT : Measurable T) (hS : Measurable S)
  (hST : Function.LeftInverse S T) (hstart : ∀ᵐ (x : X) ∂π₀, T (S x) = x)
  (hW : Telescopic.IsReplicate (Telescopic.pullback T hS K) (Telescopic.pullback (Prod.map T T) ⋯ Q) π₀ L μ W)
  {π' : MeasureTheory.Measure U}
  (hrun : Telescopic.RunConverges K (MeasureTheory.Measure.map S π₀) π' L μ fun t ω => (S (W t ω).1, S (W t ω).2)) :
  Telescopic.RunConverges (Telescopic.pullback T hS K) π₀ (MeasureTheory.Measure.map T π') L μ W
```

Rests on: `Telescopic.IsReplicate`, `Telescopic.laneStep`, `Telescopic.pullback`, `Telescopic.RunConverges`, `Telescopic.variation`, `Telescopic.chainLaw`, `Telescopic.meetingTime`, `Telescopic.replicateEstimate`, `Telescopic.estimate`, `Telescopic.lagCount`, `Telescopic.lagDiff`, `Telescopic.pathX`, `Telescopic.pathY`

### `Telescopic.runConverges_blend`
<!-- Telescopic.runConverges_blend | 16594121663883566245 | 13125144267071769418 -->

**A mixture of Langevin and independence kernels, from every start.** The density `f` of the
target is measurable, finite at every point, and has a finite and positive integral. The components
are those of `blend`: Langevin kernels with invertible factors `B i` and measurable drifts `h i`,
and independence kernels with proposal densities `q k` that are measurable, finite and have
integral 1. The two chains of a pair take the same component, and at least one Langevin component
has positive weight. The lag is at least 1. The start is arbitrary, the weights `f / q k` can be
unbounded, and `q k` can vanish where `f` does not. This covers the unwarped mixtures of the
automatic mode, a Langevin kernel alone, and the random walk.

```lean
Telescopic.runConverges_blend.{u_1, u_2, u_3, u_4} {Ω : Type u_1} [MeasurableSpace Ω] {L : ℕ}
  {μ : MeasureTheory.Measure Ω} {E : Type u_2} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]
  [MeasurableSpace E] [BorelSpace E] {ι : Type u_3} {κ : Type u_4} [Countable ι] [Countable κ] [MeasurableSpace ι]
  [MeasurableSpace κ] [MeasurableSingletonClass ι] [MeasurableSingletonClass κ] (B : ι → E ≃L[ℝ] E) {h : ι → E → E}
  {q : κ → E → ENNReal} {f : E → ENNReal}
  [∀ (k : κ), MeasureTheory.IsProbabilityMeasure (MeasureTheory.volume.withDensity (q k))]
  {γ : MeasureTheory.Measure (ι ⊕ κ)} [MeasureTheory.IsProbabilityMeasure γ] {π₀ : MeasureTheory.Measure E}
  [MeasureTheory.IsProbabilityMeasure π₀] {W : ℕ → Ω → E × E} (hf : Measurable f) (hf' : ∀ (x : E), f x ≠ ⊤)
  (h0 : ∫⁻ (x : E), f x ≠ (0 : ENNReal)) (h1 : ∫⁻ (x : E), f x ≠ ⊤) (hh : ∀ (i : ι), Measurable (h i))
  (hq : ∀ (k : κ), Measurable (q k)) (hq' : ∀ (k : κ) (x : E), q k x ≠ ⊤) {i : ι} (hi : γ {Sum.inl i} ≠ (0 : ENNReal))
  (hW :
    Telescopic.IsReplicate (Telescopic.mixture γ (Telescopic.family (Telescopic.blend B h q f)))
      (Telescopic.mixture γ (Telescopic.family (Telescopic.coupledBlend B h q f))) π₀ L μ W)
  (hL : (1 : ℕ) ≤ L) :
  Telescopic.RunConverges (Telescopic.mixture γ (Telescopic.family (Telescopic.blend B h q f))) π₀
    (Telescopic.normalized MeasureTheory.volume f) L μ W
```

Rests on: `Telescopic.IsReplicate`, `Telescopic.laneStep`, `Telescopic.mixture`, `Telescopic.family`, `Telescopic.blend`, `Telescopic.langevin`, `Telescopic.metropolis`, `Telescopic.moved`, `Telescopic.settle`, `Telescopic.langevinProposal`, `Telescopic.langevinRatio`, `Telescopic.independence`, `Telescopic.coupledBlend`, `Telescopic.coupledLangevin`, `Telescopic.coupledMetropolis`, `Telescopic.sharedUniform`, `Telescopic.both`, `Telescopic.reflectionNoise`, `Telescopic.residual`, `Telescopic.meets`, `Telescopic.reflect`, `Telescopic.whitened`, `Telescopic.sharedIndependence`, `Telescopic.common`, `Telescopic.RunConverges`, `Telescopic.variation`, `Telescopic.chainLaw`, `Telescopic.meetingTime`, `Telescopic.replicateEstimate`, `Telescopic.estimate`, `Telescopic.lagCount`, `Telescopic.lagDiff`, `Telescopic.pathX`, `Telescopic.pathY`, `Telescopic.normalized`

### `Telescopic.runConverges_pullback_blend`
<!-- Telescopic.runConverges_pullback_blend | 8955773497609148349 | 11169565211751598031 -->

**The same mixture through a warp.** The target in `x` has the density `f`, finite at every
point, with a finite and positive integral. The warp `T` is measurable and one-to-one, with the
measurable left inverse `S`. It has the derivative `T'` on a measurable set `D` that holds almost
every point, and `f` is 0 at almost every point outside `T(D)`. The kernel is the mixture of
`runConverges_blend` in the coordinates `u`, on the density `f(T u) |det T'(u)|`, which is
measurable, and the coupling is that of the mixture. The start lies in the image of `T` with
probability 1 and is otherwise arbitrary. The lag is at least 1. Then `RunConverges` holds for the
run in `x`, with the target `f`, normalized. This theorem and `runConverges_blend` cover the runs of
the automatic mode that do not use HMC.

```lean
Telescopic.runConverges_pullback_blend.{u_1, u_2, u_3, u_4} {Ω : Type u_1} [MeasurableSpace Ω] {L : ℕ}
  {μ : MeasureTheory.Measure Ω} {E : Type u_2} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]
  [MeasurableSpace E] [BorelSpace E] {ι : Type u_3} {κ : Type u_4} [Countable ι] [Countable κ] [MeasurableSpace ι]
  [MeasurableSpace κ] [MeasurableSingletonClass ι] [MeasurableSingletonClass κ] (B : ι → E ≃L[ℝ] E) {h : ι → E → E}
  {q : κ → E → ENNReal} {f : E → ENNReal}
  [∀ (k : κ), MeasureTheory.IsProbabilityMeasure (MeasureTheory.volume.withDensity (q k))]
  {γ : MeasureTheory.Measure (ι ⊕ κ)} [MeasureTheory.IsProbabilityMeasure γ] {π₀ : MeasureTheory.Measure E}
  [MeasureTheory.IsProbabilityMeasure π₀] {W : ℕ → Ω → E × E} (hf' : ∀ (x : E), f x ≠ ⊤)
  (h0 : ∫⁻ (x : E), f x ≠ (0 : ENNReal)) (h1 : ∫⁻ (x : E), f x ≠ ⊤) {T S : E → E} {T' : E → E →L[ℝ] E}
  (hT : Measurable T) (hS : Measurable S) (hST : Function.LeftInverse S T) {D : Set E} (hD : MeasurableSet D)
  (hD0 : MeasureTheory.volume Dᶜ = (0 : ENNReal)) (hT' : ∀ u ∈ D, HasFDerivWithinAt T (T' u) D u)
  (hsupp : ∀ᵐ (x : E), x ∉ T '' D → f x = (0 : ENNReal)) {p : E → ENNReal}
  (hp : p = fun u => f (T u) * ENNReal.ofReal |(T' u).det|) (hpm : Measurable p) (hh : ∀ (i : ι), Measurable (h i))
  (hq : ∀ (k : κ), Measurable (q k)) (hq' : ∀ (k : κ) (u : E), q k u ≠ ⊤) {i : ι} (hi : γ {Sum.inl i} ≠ (0 : ENNReal))
  (hstart : ∀ᵐ (x : E) ∂π₀, T (S x) = x)
  (hW :
    Telescopic.IsReplicate
      (Telescopic.pullback T hS (Telescopic.mixture γ (Telescopic.family (Telescopic.blend B h q p))))
      (Telescopic.pullback (Prod.map T T) ⋯
        (Telescopic.mixture γ (Telescopic.family (Telescopic.coupledBlend B h q p))))
      π₀ L μ W)
  (hL : (1 : ℕ) ≤ L) :
  Telescopic.RunConverges
    (Telescopic.pullback T hS (Telescopic.mixture γ (Telescopic.family (Telescopic.blend B h q p)))) π₀
    (Telescopic.normalized MeasureTheory.volume f) L μ W
```

Rests on: `Telescopic.IsReplicate`, `Telescopic.laneStep`, `Telescopic.pullback`, `Telescopic.mixture`, `Telescopic.family`, `Telescopic.blend`, `Telescopic.langevin`, `Telescopic.metropolis`, `Telescopic.moved`, `Telescopic.settle`, `Telescopic.langevinProposal`, `Telescopic.langevinRatio`, `Telescopic.independence`, `Telescopic.coupledBlend`, `Telescopic.coupledLangevin`, `Telescopic.coupledMetropolis`, `Telescopic.sharedUniform`, `Telescopic.both`, `Telescopic.reflectionNoise`, `Telescopic.residual`, `Telescopic.meets`, `Telescopic.reflect`, `Telescopic.whitened`, `Telescopic.sharedIndependence`, `Telescopic.common`, `Telescopic.RunConverges`, `Telescopic.variation`, `Telescopic.chainLaw`, `Telescopic.meetingTime`, `Telescopic.replicateEstimate`, `Telescopic.estimate`, `Telescopic.lagCount`, `Telescopic.lagDiff`, `Telescopic.pathX`, `Telescopic.pathY`, `Telescopic.normalized`

### `Telescopic.runConverges_family_of_escape`
<!-- Telescopic.runConverges_family_of_escape | 12366030872891740028 | 17690886491294968642 -->

**A mixture with one component that can leave every set of probability 0.** The kernels, the
target `π` and the start are as in `tendsto_variation_family_of_escape`, the two chains of a pair
take the same component, and the lag is at least 1.

```lean
Telescopic.runConverges_family_of_escape.{u_1, u_2, u_3} {Ω : Type u_1} [MeasurableSpace Ω] {L : ℕ}
  {μ : MeasureTheory.Measure Ω} {ι : Type u_2} {X : Type u_3} [Countable ι] [MeasurableSpace ι]
  [MeasurableSingletonClass ι] [MeasurableSpace X] [MeasurableEq X] {γ : MeasureTheory.Measure ι}
  [MeasureTheory.IsProbabilityMeasure γ] {K : ι → ProbabilityTheory.Kernel X X}
  {Q : ι → ProbabilityTheory.Kernel (X × X) (X × X)} {π₀ π : MeasureTheory.Measure X}
  [MeasureTheory.IsProbabilityMeasure π₀] [MeasureTheory.IsProbabilityMeasure π] {W : ℕ → Ω → X × X}
  (hK : ∀ (i : ι), ProbabilityTheory.IsMarkovKernel (K i)) (hπ : ∀ (i : ι), (K i).Invariant π)
  (hQ : ∀ (i : ι), Telescopic.Couples (K i) (Q i)) {A : Set X} (hstart : ∀ᵐ (x : X) ∂π₀, x ∈ A) (hA : MeasurableSet A)
  (hstay : ∀ (i : ι), ∀ x ∈ A, ((K i) x) Aᶜ = (0 : ENNReal)) {i : ι} (hi : γ {i} ≠ (0 : ENNReal)) {a : ENNReal}
  (ha : a ≠ (0 : ENNReal)) (hesc : ∀ x ∈ A, ∀ (s : Set X), MeasurableSet s → π s = (0 : ENNReal) → a ≤ ((K i) x) sᶜ)
  {j : ι} (hj : γ {j} ≠ (0 : ENNReal)) (hloc : Telescopic.MeetsLocally (Q j) π)
  (hW :
    Telescopic.IsReplicate (Telescopic.mixture γ (Telescopic.family K)) (Telescopic.mixture γ (Telescopic.family Q)) π₀
      L μ W)
  (hL : (1 : ℕ) ≤ L) : Telescopic.RunConverges (Telescopic.mixture γ (Telescopic.family K)) π₀ π L μ W
```

Rests on: `Telescopic.Couples`, `Telescopic.MeetsLocally`, `Telescopic.IsReplicate`, `Telescopic.laneStep`, `Telescopic.mixture`, `Telescopic.family`, `Telescopic.RunConverges`, `Telescopic.variation`, `Telescopic.chainLaw`, `Telescopic.meetingTime`, `Telescopic.replicateEstimate`, `Telescopic.estimate`, `Telescopic.lagCount`, `Telescopic.lagDiff`, `Telescopic.pathX`, `Telescopic.pathY`

### `Telescopic.runConverges_beside_hmc`
<!-- Telescopic.runConverges_beside_hmc | 6450740770278655158 | 16543193894750451920 -->

**Any kernel beside HMC, from every start.** The target has a measurable density `f`, finite at
every point, with a finite and positive integral. A step is one of the kernel `P` or, with positive
probability, one of HMC, and both chains of a pair take the same one. The kernel `P` leaves the
target invariant and `Q` couples it, and nothing else is asked of them. HMC takes its random-walk
step with positive probability, and from every state that step is accepted with probability at least
`a > 0`. The lag is at least 1. The start is arbitrary. This covers the strategy that runs a mixture
through a warp and a tenth of its steps with HMC. The factor `B` of the random walk is invertible.

```lean
Telescopic.runConverges_beside_hmc.{u_1, u_2} {Ω : Type u_1} [MeasurableSpace Ω] {L : ℕ} {μ : MeasureTheory.Measure Ω}
  {E : Type u_2} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E] [MeasurableSpace E]
  [BorelSpace E] (B : E ≃L[ℝ] E) {g : E → E} {f : E → ENNReal} {π₀ : MeasureTheory.Measure E}
  [MeasureTheory.IsProbabilityMeasure π₀] {W : ℕ → Ω → E × E} (C : E →L[ℝ] E) (n : ℕ) (ν : MeasureTheory.Measure ℝ)
  [MeasureTheory.IsProbabilityMeasure ν] (γ : MeasureTheory.Measure Bool) [MeasureTheory.IsProbabilityMeasure γ]
  (hf : Measurable f) (hf' : ∀ (x : E), f x ≠ ⊤) (h0 : ∫⁻ (x : E), f x ≠ (0 : ENNReal)) (h1 : ∫⁻ (x : E), f x ≠ ⊤)
  (hg : Measurable g) (hγ : γ {false} ≠ (0 : ENNReal)) {a : ENNReal} (ha : a ≠ (0 : ENNReal))
  (hacc : ∀ (x : E), a ≤ Telescopic.walkAcceptance (↑B) f x) {P : ProbabilityTheory.Kernel E E}
  [ProbabilityTheory.IsMarkovKernel P] {Q : ProbabilityTheory.Kernel (E × E) (E × E)}
  (hP : P.Invariant (Telescopic.normalized MeasureTheory.volume f)) (hQ : Telescopic.Couples P Q)
  {δ : MeasureTheory.Measure Bool} [MeasureTheory.IsProbabilityMeasure δ] (hδ : δ {false} ≠ (0 : ENNReal))
  (hW :
    Telescopic.IsReplicate
      (Telescopic.mixture δ (Telescopic.family fun b => bif b then P else Telescopic.hmc C g f n (↑B) ν γ))
      (Telescopic.mixture δ (Telescopic.family fun b => bif b then Q else Telescopic.coupledHmc C g f n B ν γ)) π₀ L μ
      W)
  (hL : (1 : ℕ) ≤ L) :
  Telescopic.RunConverges
    (Telescopic.mixture δ (Telescopic.family fun b => bif b then P else Telescopic.hmc C g f n (↑B) ν γ)) π₀
    (Telescopic.normalized MeasureTheory.volume f) L μ W
```

Rests on: `Telescopic.walkAcceptance`, `Telescopic.normalized`, `Telescopic.Couples`, `Telescopic.IsReplicate`, `Telescopic.laneStep`, `Telescopic.mixture`, `Telescopic.family`, `Telescopic.hmc`, `Telescopic.trajectories`, `Telescopic.moved`, `Telescopic.trajectoryMap`, `Telescopic.settle`, `Telescopic.leap`, `Telescopic.leapRatio`, `Telescopic.randomWalk`, `Telescopic.metropolis`, `Telescopic.coupledHmc`, `Telescopic.coupledTrajectories`, `Telescopic.coupledLangevin`, `Telescopic.coupledMetropolis`, `Telescopic.sharedUniform`, `Telescopic.both`, `Telescopic.reflectionNoise`, `Telescopic.residual`, `Telescopic.meets`, `Telescopic.reflect`, `Telescopic.whitened`, `Telescopic.langevinProposal`, `Telescopic.langevinRatio`, `Telescopic.RunConverges`, `Telescopic.variation`, `Telescopic.chainLaw`, `Telescopic.meetingTime`, `Telescopic.replicateEstimate`, `Telescopic.estimate`, `Telescopic.lagCount`, `Telescopic.lagDiff`, `Telescopic.pathX`, `Telescopic.pathY`

## Telescopic.Convergence.Example

### `Telescopic.Example.bell`
<!-- Telescopic.Example.bell | 2863874674485309382 | 10546415281785377148 -->

The density `exp(-‖x‖² / 2)`, which is not normalized.

```lean
Telescopic.Example.bell.{u_1} {E : Type u_1} [NormedAddCommGroup E] (x : E) : ENNReal :=
  ENNReal.ofReal (Real.exp (-‖x‖ ^ (2 : ℕ) / (2 : ℝ)))
```

### `Telescopic.Example.exists_randomWalk_from_point`
<!-- Telescopic.Example.exists_randomWalk_from_point | 10463673872519193479 | 4386265466420194328 -->

**A random walk from a point.** The target is the standard Gaussian on `E`, the two chains of a
pair start at the same point `x₀`, and the steps are standard Gaussians times `ε ≠ 0` with the
reflection coupling. For every lag `L ≥ 1` a replicate exists for which `RunConverges` holds. So the
law of the chain converges to the Gaussian in total variation, and the pair meets with
probability 1.

```lean
Telescopic.Example.exists_randomWalk_from_point.{u_1} {E : Type u_1} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
  [FiniteDimensional ℝ E] [MeasurableSpace E] [BorelSpace E] {ε : ℝ} (hε : ε ≠ (0 : ℝ)) (x₀ : E) {L : ℕ}
  (hL : (1 : ℕ) ≤ L) :
  ∃ μ,
    (Telescopic.IsReplicate
        (Telescopic.randomWalk ↑(ContinuousLinearEquiv.smulLeft (Units.mk0 ε hε)) fun x =>
          ↑(Telescopic.gaussianWeight x))
        (Telescopic.coupledLangevin (0 : E → E) (ContinuousLinearEquiv.smulLeft (Units.mk0 ε hε)) fun x =>
          ↑(Telescopic.gaussianWeight x))
        (MeasureTheory.Measure.dirac x₀) L μ fun t ω => ω t) ∧
      Telescopic.RunConverges
        (Telescopic.randomWalk ↑(ContinuousLinearEquiv.smulLeft (Units.mk0 ε hε)) fun x =>
          ↑(Telescopic.gaussianWeight x))
        (MeasureTheory.Measure.dirac x₀) (ProbabilityTheory.stdGaussian E) L μ fun t ω => ω t
```

Rests on: `Telescopic.IsReplicate`, `Telescopic.laneStep`, `Telescopic.randomWalk`, `Telescopic.metropolis`, `Telescopic.moved`, `Telescopic.settle`, `Telescopic.gaussianWeight`, `Telescopic.coupledLangevin`, `Telescopic.coupledMetropolis`, `Telescopic.sharedUniform`, `Telescopic.both`, `Telescopic.reflectionNoise`, `Telescopic.residual`, `Telescopic.meets`, `Telescopic.reflect`, `Telescopic.whitened`, `Telescopic.langevinProposal`, `Telescopic.langevinRatio`, `Telescopic.RunConverges`, `Telescopic.variation`, `Telescopic.chainLaw`, `Telescopic.meetingTime`, `Telescopic.replicateEstimate`, `Telescopic.estimate`, `Telescopic.lagCount`, `Telescopic.lagDiff`, `Telescopic.pathX`, `Telescopic.pathY`

### `Telescopic.Example.exists_estimate_from_point`
<!-- Telescopic.Example.exists_estimate_from_point | 16339519141735653723 | 4692582109920789229 -->

**Every condition holds, from a point.** The independence kernel proposes uniformly on `[0, 1]`
and has the weight `1 / 2 + u`, which is also the density of the target. The two chains of a pair
start at the same point `u₀`, so the start has no density with respect to the target. For every
bounded measurable `h`, every lag `L ≥ 1` and every nonempty set `S` of averaged times, the estimate
has a finite second moment and the mean of `h` under the target. No condition on the run is left.

```lean
Telescopic.Example.exists_estimate_from_point (u₀ : ↑unitInterval) {L : ℕ} (hL : (1 : ℕ) ≤ L) :
  ¬(MeasureTheory.Measure.dirac u₀).AbsolutelyContinuous Telescopic.Example.tiltLaw ∧
    ∃ μ,
      (Telescopic.IsReplicate Telescopic.Example.tiltStep Telescopic.Example.tiltPair (MeasureTheory.Measure.dirac u₀) L
          μ fun t ω => ω t) ∧
        ∀ (S : Finset ℕ),
          S.Nonempty →
            ∀ (h : ↑unitInterval → ℝ),
              Measurable h →
                (∃ C, ∀ (x : ↑unitInterval), |h x| ≤ C) →
                  MeasureTheory.MemLp (Telescopic.replicateEstimate S L (fun t ω => ω t) h) (2 : ENNReal) μ ∧
                    ∫ (ω : ℕ → ↑unitInterval × ↑unitInterval),
                        Telescopic.replicateEstimate S L (fun t ω => ω t) h ω ∂μ =
                      ∫ (u : ↑unitInterval), h u ∂Telescopic.Example.tiltLaw
```

Rests on: `Telescopic.Example.tiltLaw`, `Telescopic.Example.tilt`, `Telescopic.IsReplicate`, `Telescopic.laneStep`, `Telescopic.Example.tiltStep`, `Telescopic.independence`, `Telescopic.metropolis`, `Telescopic.moved`, `Telescopic.settle`, `Telescopic.Example.tiltPair`, `Telescopic.sharedIndependence`, `Telescopic.coupledMetropolis`, `Telescopic.sharedUniform`, `Telescopic.both`, `Telescopic.common`, `Telescopic.replicateEstimate`, `Telescopic.estimate`, `Telescopic.lagCount`, `Telescopic.lagDiff`, `Telescopic.meetingTime`, `Telescopic.pathX`, `Telescopic.pathY`

### `Telescopic.Example.exists_estimate_unbounded`
<!-- Telescopic.Example.exists_estimate_unbounded | 8871864905247729959 | 959303767784241496 -->

**An unbounded function, from a start with a bounded density.** The run is that of
`exists_estimate_from_point`, but the chains start from the uniform law, which is at most 2 times
the target. For every `h` with a finite fourth moment under the target, every lag `L ≥ 1` and every
nonempty set `S` of averaged times, the estimate has a finite second moment and the mean of `h`
under the target, by `RunConverges.estimate_of_start`.

```lean
Telescopic.Example.exists_estimate_unbounded {L : ℕ} (hL : (1 : ℕ) ≤ L) :
  ∃ μ,
    (Telescopic.IsReplicate Telescopic.Example.tiltStep Telescopic.Example.tiltPair MeasureTheory.volume L μ fun t ω =>
        ω t) ∧
      ∀ (S : Finset ℕ),
        S.Nonempty →
          ∀ (h : ↑unitInterval → ℝ),
            MeasureTheory.MemLp h (4 : ENNReal) Telescopic.Example.tiltLaw →
              MeasureTheory.MemLp (Telescopic.replicateEstimate S L (fun t ω => ω t) h) (2 : ENNReal) μ ∧
                ∫ (ω : ℕ → ↑unitInterval × ↑unitInterval), Telescopic.replicateEstimate S L (fun t ω => ω t) h ω ∂μ =
                  ∫ (u : ↑unitInterval), h u ∂Telescopic.Example.tiltLaw
```

Rests on: `Telescopic.IsReplicate`, `Telescopic.laneStep`, `Telescopic.Example.tiltStep`, `Telescopic.independence`, `Telescopic.metropolis`, `Telescopic.moved`, `Telescopic.settle`, `Telescopic.Example.tilt`, `Telescopic.Example.tiltPair`, `Telescopic.sharedIndependence`, `Telescopic.coupledMetropolis`, `Telescopic.sharedUniform`, `Telescopic.both`, `Telescopic.common`, `Telescopic.Example.tiltLaw`, `Telescopic.replicateEstimate`, `Telescopic.estimate`, `Telescopic.lagCount`, `Telescopic.lagDiff`, `Telescopic.meetingTime`, `Telescopic.pathX`, `Telescopic.pathY`

### `Telescopic.Example.exists_estimate_gaussian_from_point`
<!-- Telescopic.Example.exists_estimate_gaussian_from_point | 15240578391603336823 | 4763570482961199953 -->

**An unbounded function, from a point.** The independence kernel proposes from the standard
Gaussian on `E` and has the weight `exp(-‖x‖² / 2)`, so the target is a narrower Gaussian. The two
chains of a pair start at the same point `x₀`. For every measurable `h` with a finite third moment
under the proposal, such as a polynomial in the coordinates, every lag `L ≥ 1` and every nonempty
set `S` of averaged times, the estimate has a finite second moment and the mean of `h` under the
target, by `estimate_independence_bounded`.

```lean
Telescopic.Example.exists_estimate_gaussian_from_point.{u_1} {E : Type u_1} [NormedAddCommGroup E]
  [InnerProductSpace ℝ E] [FiniteDimensional ℝ E] [MeasurableSpace E] [BorelSpace E] (x₀ : E) {L : ℕ}
  (hL : (1 : ℕ) ≤ L) :
  ∃ μ,
    (Telescopic.IsReplicate
        (Telescopic.independence (ProbabilityTheory.stdGaussian E) fun e =>
          Telescopic.Example.bell e.2 / Telescopic.Example.bell e.1)
        (Telescopic.sharedIndependence (ProbabilityTheory.stdGaussian E) fun e =>
          Telescopic.Example.bell e.2 / Telescopic.Example.bell e.1)
        (MeasureTheory.Measure.dirac x₀) L μ fun t ω => ω t) ∧
      ∀ (S : Finset ℕ),
        S.Nonempty →
          ∀ (h : E → ℝ),
            Measurable h →
              MeasureTheory.MemLp h (3 : ENNReal) (ProbabilityTheory.stdGaussian E) →
                MeasureTheory.MemLp (Telescopic.replicateEstimate S L (fun t ω => ω t) h) (2 : ENNReal) μ ∧
                  ∫ (ω : ℕ → E × E), Telescopic.replicateEstimate S L (fun t ω => ω t) h ω ∂μ =
                    ∫ (x : E), h x ∂Telescopic.normalized (ProbabilityTheory.stdGaussian E) Telescopic.Example.bell
```

Rests on: `Telescopic.IsReplicate`, `Telescopic.laneStep`, `Telescopic.independence`, `Telescopic.metropolis`, `Telescopic.moved`, `Telescopic.settle`, `Telescopic.Example.bell`, `Telescopic.sharedIndependence`, `Telescopic.coupledMetropolis`, `Telescopic.sharedUniform`, `Telescopic.both`, `Telescopic.common`, `Telescopic.replicateEstimate`, `Telescopic.estimate`, `Telescopic.lagCount`, `Telescopic.lagDiff`, `Telescopic.meetingTime`, `Telescopic.pathX`, `Telescopic.pathY`, `Telescopic.normalized`

### `Telescopic.Example.wideDensity`
<!-- Telescopic.Example.wideDensity | 18210777721795249924 | 11222674484296895278 -->

The density at `x` of `a z`, for `z` standard Gaussian, with respect to the standard Gaussian:
`a ^ (-d) exp(‖x‖² (1 - 1 / a²) / 2)` with `d` the dimension of `E`.

```lean
Telescopic.Example.wideDensity.{u_1} {E : Type u_1} [NormedAddCommGroup E] [InnerProductSpace ℝ E] (a : ℝ) (x : E) :
  ENNReal :=
  ENNReal.ofReal ((a ^ Module.finrank ℝ E)⁻¹ * Real.exp (((1 : ℝ) - (a ^ (2 : ℕ))⁻¹) * ‖x‖ ^ (2 : ℕ) / (2 : ℝ)))
```

### `Telescopic.Example.wide_start`
<!-- Telescopic.Example.wide_start | 16365352369786676184 | 9945853156320573953 -->

**A start wider than the target.** For `a > 1` the law of `a z`, with `z` standard Gaussian, has
the density `wideDensity a` with respect to the standard Gaussian. The density has a finite moment
of order `r` when `1 < r` and `r (a² - 1) < a²`. When `E` is not a single point, no finite multiple
of the standard Gaussian bounds the law.

```lean
Telescopic.Example.wide_start.{u_1} {E : Type u_1} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
  [FiniteDimensional ℝ E] [MeasurableSpace E] [BorelSpace E] {a : ℝ} (ha : (1 : ℝ) < a) :
  MeasureTheory.Measure.map (fun z => a • z) (ProbabilityTheory.stdGaussian E) =
      (ProbabilityTheory.stdGaussian E).withDensity (Telescopic.Example.wideDensity a) ∧
    (∀ (r : ℝ),
        (1 : ℝ) < r →
          r * (a ^ (2 : ℕ) - (1 : ℝ)) < a ^ (2 : ℕ) →
            ∫⁻ (x : E), Telescopic.Example.wideDensity a x ^ r ∂ProbabilityTheory.stdGaussian E ≠ ⊤) ∧
      (Nontrivial E →
        ∀ (B : ENNReal),
          B ≠ ⊤ →
            ¬MeasureTheory.Measure.map (fun z => a • z) (ProbabilityTheory.stdGaussian E) ≤
                B • ProbabilityTheory.stdGaussian E)
```

Rests on: `Telescopic.Example.wideDensity`

### `Telescopic.Example.exists_estimate_wide_start`
<!-- Telescopic.Example.exists_estimate_wide_start | 1021844223144112559 | 11003969978511399894 -->

**The result on starts with an unbounded density applies.** The target is the standard Gaussian
on `E`, the start is `a` times wider with `a > 1`, and the kernel proposes from the target itself.
Let `1 < r`, `r (a² - 1) < a²` and `1 / r + 1 / s = 1`. For every lag `L ≥ 1` a replicate exists,
and its estimate has a finite second moment and the mean of `h` under the target, for every `h` with
a moment of order `4 s` under the target and every nonempty set `S` of averaged times.

```lean
Telescopic.Example.exists_estimate_wide_start.{u_1} {E : Type u_1} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
  [FiniteDimensional ℝ E] [MeasurableSpace E] [BorelSpace E] {a : ℝ} (ha : (1 : ℝ) < a) {r s : ℝ}
  (hrs : r.HolderConjugate s) (hr : r * (a ^ (2 : ℕ) - (1 : ℝ)) < a ^ (2 : ℕ)) {L : ℕ} (hL : (1 : ℕ) ≤ L) :
  ∃ μ,
    (Telescopic.IsReplicate (Telescopic.independence (ProbabilityTheory.stdGaussian E) fun x => (1 : ENNReal))
        (Telescopic.sharedIndependence (ProbabilityTheory.stdGaussian E) fun x => (1 : ENNReal))
        (MeasureTheory.Measure.map (fun z => a • z) (ProbabilityTheory.stdGaussian E)) L μ fun t ω => ω t) ∧
      ∀ (S : Finset ℕ),
        S.Nonempty →
          ∀ (h : E → ℝ),
            MeasureTheory.MemLp h ((4 : ENNReal) * ENNReal.ofReal s) (ProbabilityTheory.stdGaussian E) →
              MeasureTheory.MemLp (Telescopic.replicateEstimate S L (fun t ω => ω t) h) (2 : ENNReal) μ ∧
                ∫ (ω : ℕ → E × E), Telescopic.replicateEstimate S L (fun t ω => ω t) h ω ∂μ =
                  ∫ (x : E), h x ∂ProbabilityTheory.stdGaussian E
```

Rests on: `Telescopic.IsReplicate`, `Telescopic.laneStep`, `Telescopic.independence`, `Telescopic.metropolis`, `Telescopic.moved`, `Telescopic.settle`, `Telescopic.sharedIndependence`, `Telescopic.coupledMetropolis`, `Telescopic.sharedUniform`, `Telescopic.both`, `Telescopic.common`, `Telescopic.replicateEstimate`, `Telescopic.estimate`, `Telescopic.lagCount`, `Telescopic.lagDiff`, `Telescopic.meetingTime`, `Telescopic.pathX`, `Telescopic.pathY`

## Telescopic.Convergence.ExampleKernels

### `Telescopic.Example.SomeRunConverges`
<!-- Telescopic.Example.SomeRunConverges | 15269996669848085063 | 3150934664185724204 -->

A pair of a run with the kernel `P`, the coupling `Q`, the start `π₀` and the lag `L` exists for
which `RunConverges` holds with the target `π`.

```lean
Telescopic.Example.SomeRunConverges.{u_1} {E : Type u_1} [MeasurableSpace E] [MeasurableEq E]
  (P : ProbabilityTheory.Kernel E E) (Q : ProbabilityTheory.Kernel (E × E) (E × E)) (π₀ π : MeasureTheory.Measure E)
  (L : ℕ) : Prop :=
  ∃ μ, (Telescopic.IsReplicate P Q π₀ L μ fun t ω => ω t) ∧ Telescopic.RunConverges P π₀ π L μ fun t ω => ω t
```

Rests on: `Telescopic.IsReplicate`, `Telescopic.laneStep`, `Telescopic.RunConverges`, `Telescopic.variation`, `Telescopic.chainLaw`, `Telescopic.meetingTime`, `Telescopic.replicateEstimate`, `Telescopic.estimate`, `Telescopic.lagCount`, `Telescopic.lagDiff`, `Telescopic.pathX`, `Telescopic.pathY`

### `Telescopic.Example.exists_hmc_resonance`
<!-- Telescopic.Example.exists_hmc_resonance | 12768383217969370426 | 17326271515350896728 -->

**HMC from a point, with trajectories that all end at one point.** The target is the standard
Gaussian on `ℝ`, with its gradient `-y`. A trajectory has two leapfrog steps of size `√2`. Each step
of the kernel is a trajectory or a standard Gaussian random walk, with probability 1 / 2 each.

* From every `x` and for every momentum, the trajectory ends at `-x`.
* So the condition of `runConverges_hmc_of_end` on the first trajectory fails from every point `x₀`.
* For every point `x₀` and every lag `L ≥ 1` there is a replicate that starts at `x₀` and for which
  `RunConverges` holds, by `runConverges_hmc_of_curvature`.

```lean
Telescopic.Example.exists_hmc_resonance (x₀ : ℝ) {L : ℕ} (hL : (1 : ℕ) ≤ L) :
  (∀ (x p : ℝ),
      ((Telescopic.leap (√(2 : ℝ) • ContinuousLinearMap.id ℝ ℝ) (√(2 : ℝ) • fun y => -y))^[(2 : ℕ)] (x, p)).1 = -x) ∧
    (¬∀ (s : Set ℝ),
          MeasurableSet s →
            MeasureTheory.volume s = (0 : ENNReal) →
              ∀ᵐ (x : ℝ) ∂MeasureTheory.Measure.dirac x₀,
                ∀ᵐ (ε : ℝ) ∂MeasureTheory.Measure.dirac √(2 : ℝ),
                  (ProbabilityTheory.stdGaussian ℝ)
                      {p |
                        ((Telescopic.leap (ε • ContinuousLinearMap.id ℝ ℝ) (ε • fun y => -y))^[(2 : ℕ)] (x, p)).1 ∈ s} =
                    (0 : ENNReal)) ∧
      Telescopic.Example.SomeRunConverges
        (Telescopic.hmc (ContinuousLinearMap.id ℝ ℝ) (fun y => -y) Telescopic.Example.bell (2 : ℕ)
          (↑(ContinuousLinearEquiv.refl ℝ ℝ)) (MeasureTheory.Measure.dirac √(2 : ℝ)) Telescopic.Example.coin)
        (Telescopic.coupledHmc (ContinuousLinearMap.id ℝ ℝ) (fun y => -y) Telescopic.Example.bell (2 : ℕ)
          (ContinuousLinearEquiv.refl ℝ ℝ) (MeasureTheory.Measure.dirac √(2 : ℝ)) Telescopic.Example.coin)
        (MeasureTheory.Measure.dirac x₀) (ProbabilityTheory.stdGaussian ℝ) L
```

Rests on: `Telescopic.leap`, `Telescopic.Example.SomeRunConverges`, `Telescopic.IsReplicate`, `Telescopic.laneStep`, `Telescopic.RunConverges`, `Telescopic.variation`, `Telescopic.chainLaw`, `Telescopic.meetingTime`, `Telescopic.replicateEstimate`, `Telescopic.estimate`, `Telescopic.lagCount`, `Telescopic.lagDiff`, `Telescopic.pathX`, `Telescopic.pathY`, `Telescopic.hmc`, `Telescopic.mixture`, `Telescopic.family`, `Telescopic.trajectories`, `Telescopic.moved`, `Telescopic.trajectoryMap`, `Telescopic.settle`, `Telescopic.leapRatio`, `Telescopic.randomWalk`, `Telescopic.metropolis`, `Telescopic.Example.bell`, `Telescopic.Example.coin`, `Telescopic.coupledHmc`, `Telescopic.coupledTrajectories`, `Telescopic.coupledLangevin`, `Telescopic.coupledMetropolis`, `Telescopic.sharedUniform`, `Telescopic.both`, `Telescopic.reflectionNoise`, `Telescopic.residual`, `Telescopic.meets`, `Telescopic.reflect`, `Telescopic.whitened`, `Telescopic.langevinProposal`, `Telescopic.langevinRatio`

### `Telescopic.Example.exists_hmc_uniform`
<!-- Telescopic.Example.exists_hmc_uniform | 10013858424349704837 | 2254758717947016289 -->

**HMC on the uniform law of `[0, 1]`, from a point.** The density is 1 on `[0, 1]` and 0
elsewhere. The function `g` is any measurable one, the number `n` of leapfrog steps is arbitrary,
and the step size has any law `ν`. Half of the steps on average are standard Gaussian random walks.
For every point `x₀` of `[0, 1]` and every lag `L ≥ 1` there is a replicate that starts at `x₀` and
for which `RunConverges` holds, by `runConverges_hmc_of_balls`.

```lean
Telescopic.Example.exists_hmc_uniform {g : ℝ → ℝ} (hg : Measurable g) (n : ℕ) (ν : MeasureTheory.Measure ℝ)
  [MeasureTheory.IsProbabilityMeasure ν] {x₀ : ℝ} (hx₀ : x₀ ∈ Set.Icc (0 : ℝ) (1 : ℝ)) {L : ℕ} (hL : (1 : ℕ) ≤ L) :
  Telescopic.Example.SomeRunConverges
    (Telescopic.hmc (ContinuousLinearMap.id ℝ ℝ) g ((Set.Icc (0 : ℝ) (1 : ℝ)).indicator (1 : ℝ → ENNReal)) n
      (↑(ContinuousLinearEquiv.refl ℝ ℝ)) ν Telescopic.Example.coin)
    (Telescopic.coupledHmc (ContinuousLinearMap.id ℝ ℝ) g ((Set.Icc (0 : ℝ) (1 : ℝ)).indicator (1 : ℝ → ENNReal)) n
      (ContinuousLinearEquiv.refl ℝ ℝ) ν Telescopic.Example.coin)
    (MeasureTheory.Measure.dirac x₀) (MeasureTheory.volume.restrict (Set.Icc (0 : ℝ) (1 : ℝ))) L
```

Rests on: `Telescopic.Example.SomeRunConverges`, `Telescopic.IsReplicate`, `Telescopic.laneStep`, `Telescopic.RunConverges`, `Telescopic.variation`, `Telescopic.chainLaw`, `Telescopic.meetingTime`, `Telescopic.replicateEstimate`, `Telescopic.estimate`, `Telescopic.lagCount`, `Telescopic.lagDiff`, `Telescopic.pathX`, `Telescopic.pathY`, `Telescopic.hmc`, `Telescopic.mixture`, `Telescopic.family`, `Telescopic.trajectories`, `Telescopic.moved`, `Telescopic.trajectoryMap`, `Telescopic.settle`, `Telescopic.leap`, `Telescopic.leapRatio`, `Telescopic.randomWalk`, `Telescopic.metropolis`, `Telescopic.Example.coin`, `Telescopic.coupledHmc`, `Telescopic.coupledTrajectories`, `Telescopic.coupledLangevin`, `Telescopic.coupledMetropolis`, `Telescopic.sharedUniform`, `Telescopic.both`, `Telescopic.reflectionNoise`, `Telescopic.residual`, `Telescopic.meets`, `Telescopic.reflect`, `Telescopic.whitened`, `Telescopic.langevinProposal`, `Telescopic.langevinRatio`

### `Telescopic.Example.expDensity`
<!-- Telescopic.Example.expDensity | 12843803272412673902 | 4026845373841175210 -->

The exponential density: `exp(-x)` for `x > 0`, and 0 elsewhere.

```lean
Telescopic.Example.expDensity : ℝ → ENNReal :=
  (Set.Ioi (0 : ℝ)).indicator fun x => ENNReal.ofReal (Real.exp (-x))
```

### `Telescopic.Example.logDensity`
<!-- Telescopic.Example.logDensity | 7658660253818000475 | 11739270768667049407 -->

The density of `u = log x` when `x` has the density `expDensity`: `exp(u - exp(u))`.

```lean
Telescopic.Example.logDensity (u : ℝ) : ENNReal :=
  ENNReal.ofReal (Real.exp (u - Real.exp u))
```

### `Telescopic.Example.fairPair`
<!-- Telescopic.Example.fairPair | 4032109293369008395 | 16841223170335985733 -->

The two components with probability 1 / 2 each.

```lean
Telescopic.Example.fairPair : MeasureTheory.Measure (Unit ⊕ Unit) :=
  (1 / 2 : ENNReal) • MeasureTheory.Measure.dirac (Sum.inl ()) +
  (1 / 2 : ENNReal) • MeasureTheory.Measure.dirac (Sum.inr ())
```

### `Telescopic.Example.exists_mixture_warp`
<!-- Telescopic.Example.exists_mixture_warp | 7852204522700434412 | 1136601531930785394 -->

**A mixture through a warp, from a point.** The target is the exponential law on `x > 0`, and
the warp is `x = exp(u)`. In the coordinate `u` the density is `logDensity`. Each step is, with
probability 1 / 2 each, one of MALA with the step size 1 and the gradient `1 - exp(u)`, or one that
proposes `u` from the standard Gaussian. For every point `x₀ > 0` and every lag `L ≥ 1` there is a
replicate of the run through the warp that starts at `x₀` and for which `RunConverges` holds, by
`runConverges_pullback_blend`.

```lean
Telescopic.Example.exists_mixture_warp {x₀ : ℝ} (hx₀ : (0 : ℝ) < x₀) {L : ℕ} (hL : (1 : ℕ) ≤ L) :
  Telescopic.Example.SomeRunConverges
    (Telescopic.pullback Real.exp Real.measurable_log
      (Telescopic.mixture Telescopic.Example.fairPair
        (Telescopic.family
          (Telescopic.blend (fun x => ContinuousLinearEquiv.refl ℝ ℝ) (fun x u => (1 : ℝ) - Real.exp u)
            (fun x u => ↑(Telescopic.gaussianWeight u)) Telescopic.Example.logDensity))))
    (Telescopic.pullback (Prod.map Real.exp Real.exp) ⋯
      (Telescopic.mixture Telescopic.Example.fairPair
        (Telescopic.family
          (Telescopic.coupledBlend (fun x => ContinuousLinearEquiv.refl ℝ ℝ) (fun x u => (1 : ℝ) - Real.exp u)
            (fun x u => ↑(Telescopic.gaussianWeight u)) Telescopic.Example.logDensity))))
    (MeasureTheory.Measure.dirac x₀) (MeasureTheory.volume.withDensity Telescopic.Example.expDensity) L
```

Rests on: `Telescopic.Example.SomeRunConverges`, `Telescopic.IsReplicate`, `Telescopic.laneStep`, `Telescopic.RunConverges`, `Telescopic.variation`, `Telescopic.chainLaw`, `Telescopic.meetingTime`, `Telescopic.replicateEstimate`, `Telescopic.estimate`, `Telescopic.lagCount`, `Telescopic.lagDiff`, `Telescopic.pathX`, `Telescopic.pathY`, `Telescopic.pullback`, `Telescopic.mixture`, `Telescopic.Example.fairPair`, `Telescopic.family`, `Telescopic.blend`, `Telescopic.langevin`, `Telescopic.metropolis`, `Telescopic.moved`, `Telescopic.settle`, `Telescopic.langevinProposal`, `Telescopic.langevinRatio`, `Telescopic.independence`, `Telescopic.gaussianWeight`, `Telescopic.Example.logDensity`, `Telescopic.coupledBlend`, `Telescopic.coupledLangevin`, `Telescopic.coupledMetropolis`, `Telescopic.sharedUniform`, `Telescopic.both`, `Telescopic.reflectionNoise`, `Telescopic.residual`, `Telescopic.meets`, `Telescopic.reflect`, `Telescopic.whitened`, `Telescopic.sharedIndependence`, `Telescopic.common`, `Telescopic.Example.expDensity`

### `Telescopic.Example.exists_beside_hmc`
<!-- Telescopic.Example.exists_beside_hmc | 13675186497517149022 | 8014925675217966772 -->

**HMC beside a kernel that moves from a point to a point.** On the standard Gaussian on `ℝ`,
half of the steps change the sign of the state, for both chains of a pair, and the other half are
those of the HMC of `exists_hmc_resonance`. For every point `x₀` and every lag `L ≥ 1` there is a
replicate that starts at `x₀` and for which `RunConverges` holds, by `runConverges_beside_hmc`.

```lean
Telescopic.Example.exists_beside_hmc (x₀ : ℝ) {L : ℕ} (hL : (1 : ℕ) ≤ L) :
  Telescopic.Example.SomeRunConverges
    (Telescopic.mixture Telescopic.Example.coin
      (Telescopic.family fun b =>
        bif b then ProbabilityTheory.Kernel.deterministic (fun x => -x) ⋯
        else
          Telescopic.hmc (ContinuousLinearMap.id ℝ ℝ) (fun y => -y) Telescopic.Example.bell (2 : ℕ)
            (↑(ContinuousLinearEquiv.refl ℝ ℝ)) (MeasureTheory.Measure.dirac √(2 : ℝ)) Telescopic.Example.coin))
    (Telescopic.mixture Telescopic.Example.coin
      (Telescopic.family fun b =>
        bif b then ProbabilityTheory.Kernel.deterministic (Prod.map (fun x => -x) fun x => -x) ⋯
        else
          Telescopic.coupledHmc (ContinuousLinearMap.id ℝ ℝ) (fun y => -y) Telescopic.Example.bell (2 : ℕ)
            (ContinuousLinearEquiv.refl ℝ ℝ) (MeasureTheory.Measure.dirac √(2 : ℝ)) Telescopic.Example.coin))
    (MeasureTheory.Measure.dirac x₀) (ProbabilityTheory.stdGaussian ℝ) L
```

Rests on: `Telescopic.Example.SomeRunConverges`, `Telescopic.IsReplicate`, `Telescopic.laneStep`, `Telescopic.RunConverges`, `Telescopic.variation`, `Telescopic.chainLaw`, `Telescopic.meetingTime`, `Telescopic.replicateEstimate`, `Telescopic.estimate`, `Telescopic.lagCount`, `Telescopic.lagDiff`, `Telescopic.pathX`, `Telescopic.pathY`, `Telescopic.mixture`, `Telescopic.Example.coin`, `Telescopic.family`, `Telescopic.hmc`, `Telescopic.trajectories`, `Telescopic.moved`, `Telescopic.trajectoryMap`, `Telescopic.settle`, `Telescopic.leap`, `Telescopic.leapRatio`, `Telescopic.randomWalk`, `Telescopic.metropolis`, `Telescopic.Example.bell`, `Telescopic.coupledHmc`, `Telescopic.coupledTrajectories`, `Telescopic.coupledLangevin`, `Telescopic.coupledMetropolis`, `Telescopic.sharedUniform`, `Telescopic.both`, `Telescopic.reflectionNoise`, `Telescopic.residual`, `Telescopic.meets`, `Telescopic.reflect`, `Telescopic.whitened`, `Telescopic.langevinProposal`, `Telescopic.langevinRatio`

## Telescopic.Convergence.Gibbs

### `Telescopic.gibbs`
<!-- Telescopic.gibbs | 983498370142274832 | 2997881617876832668 -->

A sweep of the Gibbs kernel over the blocks of the list `l`, in this order. The map `e i` splits
a state into the coordinates outside the block `i` and the block, and `c i` gives the law of the
block from the other coordinates.

```lean
Telescopic.gibbs.{u_1, u_2, u_3, u_4} {X : Type u_1} {ι : Type u_2} {R : ι → Type u_3} {Y : ι → Type u_4}
  [MeasurableSpace X] [(i : ι) → MeasurableSpace (R i)] [(i : ι) → MeasurableSpace (Y i)] (e : (i : ι) → X ≃ᵐ R i × Y i)
  (c : (i : ι) → ProbabilityTheory.Kernel (R i) (Y i)) (l : List ι) : ProbabilityTheory.Kernel X X :=
  Telescopic.sweep (List.map (fun i => Telescopic.redraw (e i) (c i)) l)
```

Rests on: `Telescopic.sweep`, `Telescopic.redraw`, `Telescopic.moved`

### `Telescopic.coupledGibbs`
<!-- Telescopic.coupledGibbs | 4149129419854048124 | 13676098271725883847 -->

The coupled sweep over the blocks of the list `l`. For each block `i`, the two draws come from
the coupling `Γ i` of the laws given the current other coordinates of the two chains.

```lean
Telescopic.coupledGibbs.{u_1, u_2, u_3, u_4} {X : Type u_1} {ι : Type u_2} {R : ι → Type u_3} {Y : ι → Type u_4}
  [MeasurableSpace X] [(i : ι) → MeasurableSpace (R i)] [(i : ι) → MeasurableSpace (Y i)] (e : (i : ι) → X ≃ᵐ R i × Y i)
  (Γ : (i : ι) → ProbabilityTheory.Kernel (R i × R i) (Y i × Y i)) (l : List ι) :
  ProbabilityTheory.Kernel (X × X) (X × X) :=
  Telescopic.sweep (List.map (fun i => Telescopic.coupledRedraw (e i) (Γ i)) l)
```

Rests on: `Telescopic.sweep`, `Telescopic.coupledRedraw`, `Telescopic.moved`, `Telescopic.both`

### `Telescopic.DividesState`
<!-- Telescopic.DividesState | 8633840140991121579 | 15824492851443070717 -->

The blocks of the list `l` divide a state: two states with the same value of each block in `l`
are equal, and a change of one block leaves every other block as it is.

```lean
Telescopic.DividesState.{u_1, u_2, u_3, u_4} {X : Type u_1} {ι : Type u_2} {R : ι → Type u_3} {Y : ι → Type u_4}
  [MeasurableSpace X] [(i : ι) → MeasurableSpace (R i)] [(i : ι) → MeasurableSpace (Y i)] (e : (i : ι) → X ≃ᵐ R i × Y i)
  (l : List ι) : Prop
Telescopic.DividesState.mk.{u_1, u_2, u_3, u_4} {X : Type u_1} {ι : Type u_2} {R : ι → Type u_3} {Y : ι → Type u_4}
  [MeasurableSpace X] [(i : ι) → MeasurableSpace (R i)] [(i : ι) → MeasurableSpace (Y i)] {e : (i : ι) → X ≃ᵐ R i × Y i}
  {l : List ι} (ext : ∀ (x y : X), (∀ i ∈ l, ((e i) x).2 = ((e i) y).2) → x = y)
  (keep : ∀ (i j : ι), i ≠ j → ∀ (x : X) (z : Y i), ((e j) ((e i).symm (((e i) x).1, z))).2 = ((e j) x).2) :
  Telescopic.DividesState e l
```

### `Telescopic.invariant_gibbs`
<!-- Telescopic.invariant_gibbs | 4056662680120937398 | 17816344073049789756 -->

A sweep leaves the target invariant when the law of each block in the sweep is its full
conditional: under `π`, the block given the other coordinates has the law `c i`.

```lean
Telescopic.invariant_gibbs.{u_1, u_2, u_3, u_4} {X : Type u_1} {ι : Type u_2} {R : ι → Type u_3} {Y : ι → Type u_4}
  [MeasurableSpace X] [(i : ι) → MeasurableSpace (R i)] [(i : ι) → MeasurableSpace (Y i)] {e : (i : ι) → X ≃ᵐ R i × Y i}
  {c : (i : ι) → ProbabilityTheory.Kernel (R i) (Y i)} {l : List ι} {π : MeasureTheory.Measure X}
  [MeasureTheory.SFinite π] [∀ (i : ι), ProbabilityTheory.IsMarkovKernel (c i)]
  (h :
    ∀ i ∈ l,
      MeasureTheory.Measure.map (⇑(e i)) π = (MeasureTheory.Measure.map (fun x => ((e i) x).1) π).compProd (c i)) :
  (Telescopic.gibbs e c l).Invariant π
```

Rests on: `Telescopic.gibbs`, `Telescopic.sweep`, `Telescopic.redraw`, `Telescopic.moved`

### `Telescopic.shareAbove`
<!-- Telescopic.shareAbove | 9606950367487002427 | 16069213117592413664 -->

Run one chain through the blocks of a list with draws from the laws `ν i` in place of the
conditionals. This is the probability that the density `g i` of each draw, at the state from which
it is made, is at least `b`.

```lean
Telescopic.shareAbove.{u_1, u_2, u_3, u_4} {X : Type u_1} {ι : Type u_2} {R : ι → Type u_3} {Y : ι → Type u_4}
  [MeasurableSpace X] [(i : ι) → MeasurableSpace (R i)] [(i : ι) → MeasurableSpace (Y i)] (e : (i : ι) → X ≃ᵐ R i × Y i)
  (ν : (i : ι) → MeasureTheory.Measure (Y i)) (g : (i : ι) → R i → Y i → ENNReal) (b : ENNReal) : List ι → X → ENNReal
∀ {X : Type u_1} {ι : Type u_2} {R : ι → Type u_3} {Y : ι → Type u_4} [inst : MeasurableSpace X]
  [inst_1 : (i : ι) → MeasurableSpace (R i)] [inst_2 : (i : ι) → MeasurableSpace (Y i)] (e : (i : ι) → X ≃ᵐ R i × Y i)
  (ν : (i : ι) → MeasureTheory.Measure (Y i)) (g : (i : ι) → R i → Y i → ENNReal) (b : ENNReal) (x : X),
  Telescopic.shareAbove e ν g b [] x = (1 : ENNReal)
∀ {X : Type u_1} {ι : Type u_2} {R : ι → Type u_3} {Y : ι → Type u_4} [inst : MeasurableSpace X]
  [inst_1 : (i : ι) → MeasurableSpace (R i)] [inst_2 : (i : ι) → MeasurableSpace (Y i)] (e : (i : ι) → X ≃ᵐ R i × Y i)
  (ν : (i : ι) → MeasureTheory.Measure (Y i)) (g : (i : ι) → R i → Y i → ENNReal) (b : ENNReal) (x : X) (i : ι)
  (l : List ι),
  Telescopic.shareAbove e ν g b (i :: l) x =
    ∫⁻ (z : Y i),
      {z | b ≤ g i ((e i) x).1 z}.indicator (fun z => Telescopic.shareAbove e ν g b l ((e i).symm (((e i) x).1, z)))
        z ∂ν i
```

### `Telescopic.meetsLocally_coupledGibbs`
<!-- Telescopic.meetsLocally_coupledGibbs | 829640518664704716 | 6473258807743792890 -->

**A sweep can make two chains meet from most states.** The blocks in `l` divide the state. The
law `c i r` of the block `i` from the other coordinates `r` has the density `p i r` with respect to
the measure `m i`. The density is measurable in both arguments together and, for every `r`, positive
at `m i`-almost every point. For some `a > 0` and every measurable set `t`, the two draws of a block
are equal and fall in `t` with probability at least `a` times the integral over `t` of the smaller
of the two densities. Then the coupled sweep has the property `MeetsLocally` for every finite
measure `π`, the target or another one.

```lean
Telescopic.meetsLocally_coupledGibbs.{u_1, u_2, u_3, u_4} {X : Type u_1} {ι : Type u_2} {R : ι → Type u_3}
  {Y : ι → Type u_4} [MeasurableSpace X] [(i : ι) → MeasurableSpace (R i)] [(i : ι) → MeasurableSpace (Y i)]
  {e : (i : ι) → X ≃ᵐ R i × Y i} {c : (i : ι) → ProbabilityTheory.Kernel (R i) (Y i)}
  {m : (i : ι) → MeasureTheory.Measure (Y i)} {p : (i : ι) → R i → Y i → NNReal}
  {Γ : (i : ι) → ProbabilityTheory.Kernel (R i × R i) (Y i × Y i)} {l : List ι} [MeasurableEq X]
  [∀ (i : ι), MeasurableEq (Y i)] [∀ (i : ι), ProbabilityTheory.IsMarkovKernel (c i)]
  [∀ (i : ι), ProbabilityTheory.IsSFiniteKernel (Γ i)] (he : Telescopic.DividesState e l)
  (hp : ∀ (i : ι), Measurable (Function.uncurry (p i)))
  (hc : ∀ (i : ι) (r : R i), (c i) r = (m i).withDensity fun z => ↑(p i r z))
  (hpos : ∀ (i : ι) (r : R i), ∀ᵐ (z : Y i) ∂m i, p i r z ≠ (0 : NNReal)) {a : ENNReal} (ha : a ≠ (0 : ENNReal))
  (hΓ :
    ∀ (i : ι) (r r' : R i) (t : Set (Y i)),
      MeasurableSet t →
        a * ∫⁻ (z : Y i) in t, min ↑(p i r z) ↑(p i r' z) ∂m i ≤ ((Γ i) (r, r')) {z | z.1 = z.2 ∧ z.1 ∈ t})
  (π : MeasureTheory.Measure X) [MeasureTheory.IsFiniteMeasure π] :
  Telescopic.MeetsLocally (Telescopic.coupledGibbs e Γ l) π
```

Rests on: `Telescopic.DividesState`, `Telescopic.MeetsLocally`, `Telescopic.coupledGibbs`, `Telescopic.sweep`, `Telescopic.coupledRedraw`, `Telescopic.moved`, `Telescopic.both`

### `Telescopic.meetsLocally_coupledGibbs_of_isMaximal`
<!-- Telescopic.meetsLocally_coupledGibbs_of_isMaximal | 7748877167508105237 | 2891004589520464495 -->

**The same with maximal couplings.** The conditions on the blocks and their densities are those
of `meetsLocally_coupledGibbs`. From every two values of the other coordinates, `Γ i` is a maximal
coupling of the two laws of the block `i`.

```lean
Telescopic.meetsLocally_coupledGibbs_of_isMaximal.{u_1, u_2, u_3, u_4} {X : Type u_1} {ι : Type u_2} {R : ι → Type u_3}
  {Y : ι → Type u_4} [MeasurableSpace X] [(i : ι) → MeasurableSpace (R i)] [(i : ι) → MeasurableSpace (Y i)]
  {e : (i : ι) → X ≃ᵐ R i × Y i} {c : (i : ι) → ProbabilityTheory.Kernel (R i) (Y i)}
  {m : (i : ι) → MeasureTheory.Measure (Y i)} {p : (i : ι) → R i → Y i → NNReal}
  {Γ : (i : ι) → ProbabilityTheory.Kernel (R i × R i) (Y i × Y i)} {l : List ι} [MeasurableEq X]
  [∀ (i : ι), MeasurableEq (Y i)] [∀ (i : ι), ProbabilityTheory.IsMarkovKernel (c i)] (he : Telescopic.DividesState e l)
  (hp : ∀ (i : ι), Measurable (Function.uncurry (p i)))
  (hc : ∀ (i : ι) (r : R i), (c i) r = (m i).withDensity fun z => ↑(p i r z))
  (hpos : ∀ (i : ι) (r : R i), ∀ᵐ (z : Y i) ∂m i, p i r z ≠ (0 : NNReal))
  (hΓ : ∀ (i : ι), Telescopic.Couples (c i) (Γ i)) (hmax : ∀ (i : ι) (q : R i × R i), Telescopic.IsMaximal ((Γ i) q))
  (π : MeasureTheory.Measure X) [MeasureTheory.IsFiniteMeasure π] :
  Telescopic.MeetsLocally (Telescopic.coupledGibbs e Γ l) π
```

Rests on: `Telescopic.DividesState`, `Telescopic.Couples`, `Telescopic.IsMaximal`, `Telescopic.overlap`, `Telescopic.MeetsLocally`, `Telescopic.coupledGibbs`, `Telescopic.sweep`, `Telescopic.coupledRedraw`, `Telescopic.moved`, `Telescopic.both`

### `Telescopic.gibbs_absolutelyContinuous`
<!-- Telescopic.gibbs_absolutelyContinuous | 1858679993789583465 | 16433123099699547601 -->

**One sweep from any state has a density with respect to the target.** The conditions on the
blocks and their densities are those of `meetsLocally_coupledGibbs`, and the sweep leaves the
nonzero measure `π` invariant. Then a set of measure 0 under `π` has probability 0 after one sweep
from every state `x`.

Proof: with positive densities, the laws after a sweep from any two states have the same sets of
probability 0. By invariance, a set of measure 0 under `π` has probability 0 from `π`-almost every
state, so from some state, and therefore from every state.

```lean
Telescopic.gibbs_absolutelyContinuous.{u_1, u_2, u_3, u_4} {X : Type u_1} {ι : Type u_2} {R : ι → Type u_3}
  {Y : ι → Type u_4} [MeasurableSpace X] [(i : ι) → MeasurableSpace (R i)] [(i : ι) → MeasurableSpace (Y i)]
  {e : (i : ι) → X ≃ᵐ R i × Y i} {c : (i : ι) → ProbabilityTheory.Kernel (R i) (Y i)}
  {m : (i : ι) → MeasureTheory.Measure (Y i)} {p : (i : ι) → R i → Y i → NNReal} {l : List ι}
  [∀ (i : ι), ProbabilityTheory.IsMarkovKernel (c i)] (he : Telescopic.DividesState e l)
  (hc : ∀ (i : ι) (r : R i), (c i) r = (m i).withDensity fun z => ↑(p i r z))
  (hp : ∀ (i : ι), Measurable (Function.uncurry (p i)))
  (hpos : ∀ (i : ι) (r : R i), ∀ᵐ (z : Y i) ∂m i, p i r z ≠ (0 : NNReal)) {π : MeasureTheory.Measure X} [NeZero π]
  (hπ : (Telescopic.gibbs e c l).Invariant π) (x : X) : ((Telescopic.gibbs e c l) x).AbsolutelyContinuous π
```

Rests on: `Telescopic.DividesState`, `Telescopic.gibbs`, `Telescopic.sweep`, `Telescopic.redraw`, `Telescopic.moved`

### `Telescopic.blockCoupling`
<!-- Telescopic.blockCoupling | 1837841362753803745 | 2144608598204119543 -->

The coupling of two draws of a block in the package, with the cap `η` of the rejection coupling.
The two chains get one draw when their other coordinates agree, and the rejection coupling of their
two laws otherwise. The law from `r` has the density `p r` with respect to `m`.

```lean
Telescopic.blockCoupling.{u_5, u_6} {R : Type u_5} {Y : Type u_6} [MeasurableSpace R] [MeasurableSpace Y]
  {m : MeasureTheory.Measure Y} [MeasureTheory.SFinite m] {c : ProbabilityTheory.Kernel R Y}
  [ProbabilityTheory.IsMarkovKernel c] {p : R → Y → NNReal} [MeasurableEq R] (hp : Measurable (Function.uncurry p))
  (hc : ∀ (r : R), c r = m.withDensity fun z => ↑(p r z)) {η : NNReal} (hη : η ≤ (1 : NNReal)) :
  ProbabilityTheory.Kernel (R × R) (Y × Y) :=
  Telescopic.oneDrawIfEqual c (Telescopic.rejectionKernel hp hc hη)
```

Rests on: `Telescopic.oneDrawIfEqual`, `Telescopic.rejectionKernel`, `Telescopic.rejectionCoupling`, `Telescopic.rowPair`, `Telescopic.meetSet`, `Telescopic.firstHit`, `Telescopic.acceptSet`, `Telescopic.rowLaw`, `Telescopic.iid`

### `Telescopic.tendsto_variation_gibbs`
<!-- Telescopic.tendsto_variation_gibbs | 7960270384848252167 | 4750969374435572859 -->

**The Gibbs chain converges from every start.** The conditions on the blocks and their densities
are those of `meetsLocally_coupledGibbs`, with s-finite reference measures. The law `c i` of each
block in the sweep is its full conditional under the probability `π`. From every initial
distribution, a single point included, the law of the chain converges to `π` in total variation.

```lean
Telescopic.tendsto_variation_gibbs.{u_1, u_2, u_3, u_4} {X : Type u_1} {ι : Type u_2} {R : ι → Type u_3}
  {Y : ι → Type u_4} [MeasurableSpace X] [(i : ι) → MeasurableSpace (R i)] [(i : ι) → MeasurableSpace (Y i)]
  {e : (i : ι) → X ≃ᵐ R i × Y i} {c : (i : ι) → ProbabilityTheory.Kernel (R i) (Y i)}
  {m : (i : ι) → MeasureTheory.Measure (Y i)} {p : (i : ι) → R i → Y i → NNReal} {l : List ι} [MeasurableEq X]
  [∀ (i : ι), MeasurableEq (Y i)] [∀ (i : ι), MeasureTheory.SFinite (m i)]
  [∀ (i : ι), ProbabilityTheory.IsMarkovKernel (c i)] (he : Telescopic.DividesState e l)
  (hp : ∀ (i : ι), Measurable (Function.uncurry (p i)))
  (hc : ∀ (i : ι) (r : R i), (c i) r = (m i).withDensity fun z => ↑(p i r z))
  (hpos : ∀ (i : ι) (r : R i), ∀ᵐ (z : Y i) ∂m i, p i r z ≠ (0 : NNReal)) {π₀ π : MeasureTheory.Measure X}
  [MeasureTheory.IsProbabilityMeasure π₀] [MeasureTheory.IsProbabilityMeasure π]
  (hπ :
    ∀ i ∈ l,
      MeasureTheory.Measure.map (⇑(e i)) π = (MeasureTheory.Measure.map (fun x => ((e i) x).1) π).compProd (c i)) :
  Filter.Tendsto (fun t => Telescopic.variation (Telescopic.chainLaw π₀ (Telescopic.gibbs e c l) t) π) Filter.atTop
    (nhds (0 : ENNReal))
```

Rests on: `Telescopic.DividesState`, `Telescopic.variation`, `Telescopic.chainLaw`, `Telescopic.gibbs`, `Telescopic.sweep`, `Telescopic.redraw`, `Telescopic.moved`

### `Telescopic.runConverges_gibbs`
<!-- Telescopic.runConverges_gibbs | 2337104367139938512 | 6632677766471357026 -->

**What a run of the Gibbs kernel may rely on.** The conditions are those of
`tendsto_variation_gibbs`. The coupled sweep draws each block by the package's coupling
`"maximal"` with a cap `0 < η ≤ 1`, and the lag is at least 1. From every initial distribution, a
single point included, the law of the chain converges to `π`, the pair meets with probability 1, and
the estimates have the properties in `RunConverges`.

```lean
Telescopic.runConverges_gibbs.{u_1, u_2, u_3, u_4, u_5} {X : Type u_1} {ι : Type u_2} {R : ι → Type u_3}
  {Y : ι → Type u_4} [MeasurableSpace X] [(i : ι) → MeasurableSpace (R i)] [(i : ι) → MeasurableSpace (Y i)]
  {e : (i : ι) → X ≃ᵐ R i × Y i} {c : (i : ι) → ProbabilityTheory.Kernel (R i) (Y i)}
  {m : (i : ι) → MeasureTheory.Measure (Y i)} {p : (i : ι) → R i → Y i → NNReal} {l : List ι} {Ω : Type u_5}
  [MeasurableSpace Ω] {L : ℕ} {μ : MeasureTheory.Measure Ω} {W : ℕ → Ω → X × X} [MeasurableEq X]
  [∀ (i : ι), MeasurableEq (Y i)] [∀ (i : ι), MeasurableEq (R i)] [∀ (i : ι), MeasureTheory.SFinite (m i)]
  [∀ (i : ι), ProbabilityTheory.IsMarkovKernel (c i)] (he : Telescopic.DividesState e l)
  (hp : ∀ (i : ι), Measurable (Function.uncurry (p i)))
  (hc : ∀ (i : ι) (r : R i), (c i) r = (m i).withDensity fun z => ↑(p i r z))
  (hpos : ∀ (i : ι) (r : R i), ∀ᵐ (z : Y i) ∂m i, p i r z ≠ (0 : NNReal)) {π₀ π : MeasureTheory.Measure X}
  [MeasureTheory.IsProbabilityMeasure π₀] [MeasureTheory.IsProbabilityMeasure π]
  (hπ :
    ∀ i ∈ l, MeasureTheory.Measure.map (⇑(e i)) π = (MeasureTheory.Measure.map (fun x => ((e i) x).1) π).compProd (c i))
  {η : NNReal} (hη0 : η ≠ (0 : NNReal)) (hη : η ≤ (1 : NNReal))
  (hW :
    Telescopic.IsReplicate (Telescopic.gibbs e c l)
      (Telescopic.coupledGibbs e (fun i => Telescopic.blockCoupling ⋯ ⋯ hη) l) π₀ L μ W)
  (hL : (1 : ℕ) ≤ L) : Telescopic.RunConverges (Telescopic.gibbs e c l) π₀ π L μ W
```

Rests on: `Telescopic.DividesState`, `Telescopic.IsReplicate`, `Telescopic.laneStep`, `Telescopic.gibbs`, `Telescopic.sweep`, `Telescopic.redraw`, `Telescopic.moved`, `Telescopic.coupledGibbs`, `Telescopic.coupledRedraw`, `Telescopic.both`, `Telescopic.blockCoupling`, `Telescopic.oneDrawIfEqual`, `Telescopic.rejectionKernel`, `Telescopic.rejectionCoupling`, `Telescopic.rowPair`, `Telescopic.meetSet`, `Telescopic.firstHit`, `Telescopic.acceptSet`, `Telescopic.rowLaw`, `Telescopic.iid`, `Telescopic.RunConverges`, `Telescopic.variation`, `Telescopic.chainLaw`, `Telescopic.meetingTime`, `Telescopic.replicateEstimate`, `Telescopic.estimate`, `Telescopic.lagCount`, `Telescopic.lagDiff`, `Telescopic.pathX`, `Telescopic.pathY`

## Telescopic.Convergence.GibbsDensity

### `Telescopic.blockEquiv`
<!-- Telescopic.blockEquiv | 6168364108236347984 | 15959574016944601213 -->

Split a state with the coordinates `j` into those outside the block `i` and those in it, where
`b j` is the block of the coordinate `j`.

```lean
Telescopic.blockEquiv.{u_1, u_2, u_4} {κ : Type u_1} {ι : Type u_2} [DecidableEq ι] (α : κ → Type u_4)
  [(j : κ) → MeasurableSpace (α j)] (b : κ → ι) (i : ι) :
  ((j : κ) → α j) ≃ᵐ ((j : { j // ¬b j = i }) → α ↑j) × ((j : { j // b j = i }) → α ↑j) :=
  (MeasurableEquiv.piEquivPiSubtypeProd α fun j => b j = i).trans MeasurableEquiv.prodComm
```

### `Telescopic.blockMass`
<!-- Telescopic.blockMass | 10385215137793203993 | 5056267266292750060 -->

The integral of `f` over the block `i`, with the other coordinates `r` fixed.

```lean
Telescopic.blockMass.{u_1, u_2, u_3} {κ : Type u_1} {ι : Type u_2} [Fintype κ] {α : κ → Type u_3}
  [(j : κ) → MeasurableSpace (α j)] [DecidableEq ι] (ν : (j : κ) → MeasureTheory.Measure (α j))
  (f : ((j : κ) → α j) → NNReal) (b : κ → ι) (i : ι) (r : (j : { j // ¬b j = i }) → α ↑j) : ENNReal :=
  ∫⁻ (z : (i_1 : { j // b j = i }) → α ↑i_1),
  ↑(f ((Telescopic.blockEquiv α b i).symm (r, z))) ∂MeasureTheory.Measure.pi fun j => ν ↑j
```

Rests on: `Telescopic.blockEquiv`

### `Telescopic.blockDensity`
<!-- Telescopic.blockDensity | 9938968516407947329 | 3747120629103102482 -->

The density of the full conditional of the block `i` for the target density `f`: `f` as a
function of the block, divided by its integral over the block.

```lean
Telescopic.blockDensity.{u_1, u_2, u_3} {κ : Type u_1} {ι : Type u_2} [Fintype κ] {α : κ → Type u_3}
  [(j : κ) → MeasurableSpace (α j)] [DecidableEq ι] (ν : (j : κ) → MeasureTheory.Measure (α j))
  (f : ((j : κ) → α j) → NNReal) (b : κ → ι) (i : ι) (r : (j : { j // ¬b j = i }) → α ↑j)
  (z : (j : { j // b j = i }) → α ↑j) : NNReal :=
  f ((Telescopic.blockEquiv α b i).symm (r, z)) / (Telescopic.blockMass ν f b i r).toNNReal
```

Rests on: `Telescopic.blockEquiv`, `Telescopic.blockMass`

### `Telescopic.dividesState_blockEquiv`
<!-- Telescopic.dividesState_blockEquiv | 18340216530926936561 | 4118716930876333801 -->

Blocks of coordinates divide a state, when every coordinate is in a block of the list.

```lean
Telescopic.dividesState_blockEquiv.{u_1, u_2, u_3} {κ : Type u_1} {ι : Type u_2} {α : κ → Type u_3}
  [(j : κ) → MeasurableSpace (α j)] [DecidableEq ι] {b : κ → ι} {l : List ι} (hl : ∀ (j : κ), b j ∈ l) :
  Telescopic.DividesState (Telescopic.blockEquiv α b) l
```

Rests on: `Telescopic.DividesState`, `Telescopic.blockEquiv`

### `Telescopic.map_withDensity_eq_compProd`
<!-- Telescopic.map_withDensity_eq_compProd | 782579397 | 2262051045501283460 -->

**The full conditionals of a density.** The map `e` splits a state into two parts and takes the
measure `M` to the product of `N` and `m`. Let `f` be a measurable density with respect to `M`, and
let the law `c r`, multiplied by the integral of `z ↦ f (e⁻¹ (r, z))` under `m`, have the density
`z ↦ f (e⁻¹ (r, z))` with respect to `m`. Then `c` is the full conditional of the second part under
the measure with the density `f`.

```lean
Telescopic.map_withDensity_eq_compProd.{u_4, u_5, u_6} {X : Type u_4} {R : Type u_5} {Y : Type u_6} [MeasurableSpace X]
  [MeasurableSpace R] [MeasurableSpace Y] (e : X ≃ᵐ R × Y) {M : MeasureTheory.Measure X} [MeasureTheory.SFinite M]
  {N : MeasureTheory.Measure R} [MeasureTheory.SFinite N] {m : MeasureTheory.Measure Y} [MeasureTheory.SFinite m]
  (hM : MeasureTheory.Measure.map (⇑e) M = N.prod m) {f : X → ENNReal} (hf : Measurable f)
  {c : ProbabilityTheory.Kernel R Y} [ProbabilityTheory.IsMarkovKernel c]
  (hc : ∀ (r : R), (∫⁻ (z : Y), f (e.symm (r, z)) ∂m) • c r = m.withDensity fun z => f (e.symm (r, z))) :
  MeasureTheory.Measure.map (⇑e) (M.withDensity f) =
    (MeasureTheory.Measure.map (fun x => (e x).1) (M.withDensity f)).compProd c
```

### `Telescopic.exists_blockConditional`
<!-- Telescopic.exists_blockConditional | 16843336975088326881 | 6494118343781660268 -->

**The full conditionals exist.** If the density `f` is measurable and its integral over the
block `i` is positive and finite at every value of the other coordinates, there is a kernel whose
laws are probabilities with the densities `blockDensity`.

```lean
Telescopic.exists_blockConditional.{u_1, u_2, u_3} {κ : Type u_1} {ι : Type u_2} [Fintype κ] {α : κ → Type u_3}
  [(j : κ) → MeasurableSpace (α j)] [DecidableEq ι] {ν : (j : κ) → MeasureTheory.Measure (α j)}
  [∀ (j : κ), MeasureTheory.SigmaFinite (ν j)] {f : ((j : κ) → α j) → NNReal} {b : κ → ι} (hf : Measurable f) {i : ι}
  (h :
    ∀ (r : (j : { j // ¬b j = i }) → α ↑j),
      Telescopic.blockMass ν f b i r ≠ (0 : ENNReal) ∧ Telescopic.blockMass ν f b i r ≠ ⊤) :
  ∃ c,
    ProbabilityTheory.IsMarkovKernel c ∧
      ∀ (r : (j : { j // ¬b j = i }) → α ↑j),
        c r = (MeasureTheory.Measure.pi fun j => ν ↑j).withDensity fun z => ↑(Telescopic.blockDensity ν f b i r z)
```

Rests on: `Telescopic.blockMass`, `Telescopic.blockEquiv`, `Telescopic.blockDensity`

### `Telescopic.runConverges_gibbs_of_density`
<!-- Telescopic.runConverges_gibbs_of_density | 6819948298373572592 | 1513409886374892996 -->

**The Gibbs kernel of a positive density, from every start.** The state has finitely many
coordinates `x j`, each with a σ-finite reference measure `ν j`, and `b j` is the block of the
coordinate `j`. The target density `f` with respect to the product measure is measurable, finite and
positive at every point, and has a finite and positive integral. It need not be normalized. The law
`c i` of each block from the other coordinates is a probability with the density `blockDensity`,
which is `f` divided by its integral over the block. The sweep draws the blocks in the list `l`,
which holds the block of every coordinate, with the package's coupling `"maximal"` and a cap
`0 < η ≤ 1`. The lag is at least 1. From every initial distribution, a single point included,
`RunConverges` holds with the normalized target.

```lean
Telescopic.runConverges_gibbs_of_density.{u_1, u_2, u_3, u_4} {κ : Type u_1} {ι : Type u_2} [Fintype κ]
  {α : κ → Type u_3} [(j : κ) → MeasurableSpace (α j)] [DecidableEq ι] {ν : (j : κ) → MeasureTheory.Measure (α j)}
  [∀ (j : κ), MeasureTheory.SigmaFinite (ν j)] {f : ((j : κ) → α j) → NNReal} {b : κ → ι}
  [∀ (j : κ), MeasurableEq (α j)] (hf : Measurable f) (hf0 : ∀ (x : (j : κ) → α j), f x ≠ (0 : NNReal))
  (h0 : ∫⁻ (x : (i : κ) → α i), ↑(f x) ∂MeasureTheory.Measure.pi ν ≠ (0 : ENNReal))
  (h1 : ∫⁻ (x : (i : κ) → α i), ↑(f x) ∂MeasureTheory.Measure.pi ν ≠ ⊤)
  {c : (i : ι) → ProbabilityTheory.Kernel ((j : { j // ¬b j = i }) → α ↑j) ((j : { j // b j = i }) → α ↑j)}
  [∀ (i : ι), ProbabilityTheory.IsMarkovKernel (c i)]
  (hc :
    ∀ (i : ι) (r : (j : { j // ¬b j = i }) → α ↑j),
      (c i) r = (MeasureTheory.Measure.pi fun j => ν ↑j).withDensity fun z => ↑(Telescopic.blockDensity ν f b i r z))
  {l : List ι} (hl : ∀ (j : κ), b j ∈ l) {η : NNReal} (hη0 : η ≠ (0 : NNReal)) (hη : η ≤ (1 : NNReal))
  {π₀ : MeasureTheory.Measure ((j : κ) → α j)} [MeasureTheory.IsProbabilityMeasure π₀] {Ω : Type u_4}
  [MeasurableSpace Ω] {L : ℕ} {μ : MeasureTheory.Measure Ω} {W : ℕ → Ω → ((j : κ) → α j) × ((j : κ) → α j)}
  (hW :
    Telescopic.IsReplicate (Telescopic.gibbs (Telescopic.blockEquiv α b) c l)
      (Telescopic.coupledGibbs (Telescopic.blockEquiv α b) (fun i => Telescopic.blockCoupling ⋯ ⋯ hη) l) π₀ L μ W)
  (hL : (1 : ℕ) ≤ L) :
  Telescopic.RunConverges (Telescopic.gibbs (Telescopic.blockEquiv α b) c l) π₀
    (Telescopic.normalized (MeasureTheory.Measure.pi ν) fun x => ↑(f x)) L μ W
```

Rests on: `Telescopic.blockDensity`, `Telescopic.blockEquiv`, `Telescopic.blockMass`, `Telescopic.IsReplicate`, `Telescopic.laneStep`, `Telescopic.gibbs`, `Telescopic.sweep`, `Telescopic.redraw`, `Telescopic.moved`, `Telescopic.coupledGibbs`, `Telescopic.coupledRedraw`, `Telescopic.both`, `Telescopic.blockCoupling`, `Telescopic.oneDrawIfEqual`, `Telescopic.rejectionKernel`, `Telescopic.rejectionCoupling`, `Telescopic.rowPair`, `Telescopic.meetSet`, `Telescopic.firstHit`, `Telescopic.acceptSet`, `Telescopic.rowLaw`, `Telescopic.iid`, `Telescopic.RunConverges`, `Telescopic.variation`, `Telescopic.chainLaw`, `Telescopic.meetingTime`, `Telescopic.replicateEstimate`, `Telescopic.estimate`, `Telescopic.lagCount`, `Telescopic.lagDiff`, `Telescopic.pathX`, `Telescopic.pathY`, `Telescopic.normalized`

## Telescopic.Convergence.GibbsExample

### `Telescopic.Example.cubeDensity`
<!-- Telescopic.Example.cubeDensity | 15562048111501109644 | 8939730759538824342 -->

The density `1 + ∏ x j` on the cube, which is not normalized.

```lean
Telescopic.Example.cubeDensity.{u_1} {κ : Type u_1} [Fintype κ] (x : κ → ↑unitInterval) : NNReal :=
  (1 : NNReal) + ∏ j, (↑(x j)).toNNReal
```

### `Telescopic.Example.exists_gibbs_cube`
<!-- Telescopic.Example.exists_gibbs_cube | 7835928207704135805 | 8555431184572754133 -->

**A Gibbs sampler on the cube.** The target has a density proportional to `1 + ∏ x j` on the
cube, `b` gives the block of each coordinate, and the sweep `l` holds every block. For every initial
distribution, a single point included, every cap `0 < η ≤ 1` and every lag `L ≥ 1`, the full
conditionals and a replicate exist, and `RunConverges` holds for it.

```lean
Telescopic.Example.exists_gibbs_cube.{u_1, u_2} {κ : Type u_1} {ι : Type u_2} [Fintype κ] [DecidableEq ι] (b : κ → ι)
  {l : List ι} (hl : ∀ (j : κ), b j ∈ l) {η : NNReal} (hη0 : η ≠ (0 : NNReal)) (hη : η ≤ (1 : NNReal))
  (π₀ : MeasureTheory.Measure (κ → ↑unitInterval)) [MeasureTheory.IsProbabilityMeasure π₀] {L : ℕ} (hL : (1 : ℕ) ≤ L) :
  ∃ c,
    ∃ (x : ∀ (i : ι), ProbabilityTheory.IsMarkovKernel (c i)) (hc :
      ∀ (i : ι) (r : { j // ¬b j = i } → ↑unitInterval),
        (c i) r =
          (MeasureTheory.Measure.pi fun x => MeasureTheory.volume).withDensity fun z =>
            ↑(Telescopic.blockDensity (fun x => MeasureTheory.volume) Telescopic.Example.cubeDensity b i r z)),
      ∃ μ,
        (Telescopic.IsReplicate (Telescopic.gibbs (Telescopic.blockEquiv (fun x => ↑unitInterval) b) c l)
            (Telescopic.coupledGibbs (Telescopic.blockEquiv (fun x => ↑unitInterval) b)
              (fun i => Telescopic.blockCoupling ⋯ ⋯ hη) l)
            π₀ L μ fun t ω => ω t) ∧
          Telescopic.RunConverges (Telescopic.gibbs (Telescopic.blockEquiv (fun x => ↑unitInterval) b) c l) π₀
            (Telescopic.normalized (MeasureTheory.Measure.pi fun x => MeasureTheory.volume) fun x =>
              ↑(Telescopic.Example.cubeDensity x))
            L μ fun t ω => ω t
```

Rests on: `Telescopic.blockDensity`, `Telescopic.blockEquiv`, `Telescopic.blockMass`, `Telescopic.Example.cubeDensity`, `Telescopic.IsReplicate`, `Telescopic.laneStep`, `Telescopic.gibbs`, `Telescopic.sweep`, `Telescopic.redraw`, `Telescopic.moved`, `Telescopic.coupledGibbs`, `Telescopic.coupledRedraw`, `Telescopic.both`, `Telescopic.blockCoupling`, `Telescopic.oneDrawIfEqual`, `Telescopic.rejectionKernel`, `Telescopic.rejectionCoupling`, `Telescopic.rowPair`, `Telescopic.meetSet`, `Telescopic.firstHit`, `Telescopic.acceptSet`, `Telescopic.rowLaw`, `Telescopic.iid`, `Telescopic.RunConverges`, `Telescopic.variation`, `Telescopic.chainLaw`, `Telescopic.meetingTime`, `Telescopic.replicateEstimate`, `Telescopic.estimate`, `Telescopic.lagCount`, `Telescopic.lagDiff`, `Telescopic.pathX`, `Telescopic.pathY`, `Telescopic.normalized`

## Telescopic.Convergence.Kept

### `Telescopic.IsReplicate.edist_integral_cappedEstimate_le_window`
<!-- Telescopic.IsReplicate.edist_integral_cappedEstimate_le_window | 17477538503303374262 | 1914909704151135324 -->

**The bias when the stopped pairs are kept.** Let the lag `L` be at least 1, and let `c` be at
least every time in the nonempty set `S` of averaged times. Let `h` have a finite mean under the
law of the chain at every time. The mean of the estimate with the cap `c` differs from any `m` by at
most the largest distance between `m` and the mean of `h` under the chain at a time `t` with `t ≤ c`
and `c < t + L`. Nothing is asked of the meeting time.

```lean
Telescopic.IsReplicate.edist_integral_cappedEstimate_le_window.{u_1, u_2, u_3} {E : Type u_1} {Ω : Type u_2}
  {F : Type u_3} [NormedAddCommGroup F] [NormedSpace ℝ F] {L : ℕ} {W : ℕ → Ω → E × E} [MeasurableSpace E]
  [MeasurableEq E] [MeasurableSpace Ω] {P : ProbabilityTheory.Kernel E E} {Q : ProbabilityTheory.Kernel (E × E) (E × E)}
  {π₀ : MeasureTheory.Measure E} {μ : MeasureTheory.Measure Ω} [ProbabilityTheory.IsMarkovKernel P]
  [ProbabilityTheory.IsMarkovKernel Q] {S : Finset ℕ} {h : E → F} [MeasureTheory.IsProbabilityMeasure π₀]
  (hQ : Telescopic.IsCoupling P Q) (hW : Telescopic.IsReplicate P Q π₀ L μ W) (hL : (1 : ℕ) ≤ L) (hS : S.Nonempty)
  {c : ℕ} (hc : ∀ l ∈ S, l ≤ c) (hh : ∀ (t : ℕ), MeasureTheory.Integrable h (Telescopic.chainLaw π₀ P t)) (m : F) :
  edist (∫ (ω : Ω), Telescopic.cappedEstimate S L c W h ω ∂μ) m ≤
    ⨆ t ∈ {t | t ≤ c ∧ c < t + L}, edist (∫ (x : E), h x ∂Telescopic.chainLaw π₀ P t) m
```

Rests on: `Telescopic.IsCoupling`, `Telescopic.IsReplicate`, `Telescopic.laneStep`, `Telescopic.chainLaw`, `Telescopic.cappedEstimate`, `Telescopic.estimate`, `Telescopic.lagCount`, `Telescopic.lagDiff`, `Telescopic.meetingTime`, `Telescopic.pathX`, `Telescopic.pathY`

### `Telescopic.IsReplicate.integral_cappedEstimate_eq`
<!-- Telescopic.IsReplicate.integral_cappedEstimate_eq | 17215330749739531671 | 16185404112291697010 -->

**Keeping the stopped pairs gives the right mean near the target.** Let the lag `L` be at least
1, let `c` be at least every time in the nonempty set `S` of averaged times, and let `h` have a
finite mean under the law of the chain at every time. If this mean equals `m` at every time `t` with
`t ≤ c` and `c < t + L`, then the estimate with the cap `c` has the mean `m`. Nothing is asked of
the meeting time.

```lean
Telescopic.IsReplicate.integral_cappedEstimate_eq.{u_1, u_2, u_3} {E : Type u_1} {Ω : Type u_2} {F : Type u_3}
  [NormedAddCommGroup F] [NormedSpace ℝ F] {L : ℕ} {W : ℕ → Ω → E × E} [MeasurableSpace E] [MeasurableEq E]
  [MeasurableSpace Ω] {P : ProbabilityTheory.Kernel E E} {Q : ProbabilityTheory.Kernel (E × E) (E × E)}
  {π₀ : MeasureTheory.Measure E} {μ : MeasureTheory.Measure Ω} [ProbabilityTheory.IsMarkovKernel P]
  [ProbabilityTheory.IsMarkovKernel Q] {S : Finset ℕ} {h : E → F} {m : F} [MeasureTheory.IsProbabilityMeasure π₀]
  (hQ : Telescopic.IsCoupling P Q) (hW : Telescopic.IsReplicate P Q π₀ L μ W) (hL : (1 : ℕ) ≤ L) (hS : S.Nonempty)
  {c : ℕ} (hc : ∀ l ∈ S, l ≤ c) (hh : ∀ (t : ℕ), MeasureTheory.Integrable h (Telescopic.chainLaw π₀ P t))
  (hm : ∀ t ≤ c, c < t + L → ∫ (x : E), h x ∂Telescopic.chainLaw π₀ P t = m) :
  ∫ (ω : Ω), Telescopic.cappedEstimate S L c W h ω ∂μ = m
```

Rests on: `Telescopic.IsCoupling`, `Telescopic.IsReplicate`, `Telescopic.laneStep`, `Telescopic.chainLaw`, `Telescopic.cappedEstimate`, `Telescopic.estimate`, `Telescopic.lagCount`, `Telescopic.lagDiff`, `Telescopic.meetingTime`, `Telescopic.pathX`, `Telescopic.pathY`

### `Telescopic.IsReplicate.integral_cappedEstimate_of_invariant`
<!-- Telescopic.IsReplicate.integral_cappedEstimate_of_invariant | 11059750861824049505 | 13148233511427389344 -->

**No bias from the invariant law.** Let `P` leave the probability `π` invariant, let the chain
start from `π`, and let `h` have a finite mean under `π`. For every lag `L ≥ 1`, every nonempty set
`S` of averaged times and every cap `c` that is at least each of them, the estimate that keeps the
stopped pairs has the mean of `h` under `π`. Nothing is asked of the meeting time.

```lean
Telescopic.IsReplicate.integral_cappedEstimate_of_invariant.{u_1, u_2, u_3} {E : Type u_1} {Ω : Type u_2} {F : Type u_3}
  [NormedAddCommGroup F] [NormedSpace ℝ F] {L : ℕ} {W : ℕ → Ω → E × E} [MeasurableSpace E] [MeasurableEq E]
  [MeasurableSpace Ω] {P : ProbabilityTheory.Kernel E E} {Q : ProbabilityTheory.Kernel (E × E) (E × E)}
  {π : MeasureTheory.Measure E} {μ : MeasureTheory.Measure Ω} [ProbabilityTheory.IsMarkovKernel P]
  [ProbabilityTheory.IsMarkovKernel Q] {S : Finset ℕ} {h : E → F} [MeasureTheory.IsProbabilityMeasure π]
  (hQ : Telescopic.IsCoupling P Q) (hW : Telescopic.IsReplicate P Q π L μ W) (hπ : π.bind ⇑P = π) (hL : (1 : ℕ) ≤ L)
  (hS : S.Nonempty) {c : ℕ} (hc : ∀ l ∈ S, l ≤ c) (hh : MeasureTheory.Integrable h π) :
  ∫ (ω : Ω), Telescopic.cappedEstimate S L c W h ω ∂μ = ∫ (x : E), h x ∂π
```

Rests on: `Telescopic.IsCoupling`, `Telescopic.IsReplicate`, `Telescopic.laneStep`, `Telescopic.cappedEstimate`, `Telescopic.estimate`, `Telescopic.lagCount`, `Telescopic.lagDiff`, `Telescopic.meetingTime`, `Telescopic.pathX`, `Telescopic.pathY`

### `Telescopic.IsReplicate.edist_integral_cappedEstimate_le_variation`
<!-- Telescopic.IsReplicate.edist_integral_cappedEstimate_le_variation | 7000932279820938761 | 8137103458109112291 -->

**The bias for a bounded function.** Let the lag `L` be at least 1, let `c` be at least every
time in the nonempty set `S` of averaged times, let `π` be a probability, and let `h` be strongly
measurable with `‖h‖ ≤ C`. The mean of the estimate with the cap `c` differs from the mean of `h`
under `π` by at most `2 C` times the largest total variation distance between `π` and the law of the
chain at a time `t` with `t ≤ c` and `c < t + L`. Nothing is asked of the meeting time.

```lean
Telescopic.IsReplicate.edist_integral_cappedEstimate_le_variation.{u_1, u_2, u_3} {E : Type u_1} {Ω : Type u_2}
  {F : Type u_3} [NormedAddCommGroup F] [NormedSpace ℝ F] {L : ℕ} {W : ℕ → Ω → E × E} [MeasurableSpace E]
  [MeasurableEq E] [MeasurableSpace Ω] {P : ProbabilityTheory.Kernel E E} {Q : ProbabilityTheory.Kernel (E × E) (E × E)}
  {π₀ π : MeasureTheory.Measure E} {μ : MeasureTheory.Measure Ω} [ProbabilityTheory.IsMarkovKernel P]
  [ProbabilityTheory.IsMarkovKernel Q] {S : Finset ℕ} {h : E → F} [MeasureTheory.IsProbabilityMeasure π₀]
  [MeasureTheory.IsProbabilityMeasure π] (hQ : Telescopic.IsCoupling P Q) (hW : Telescopic.IsReplicate P Q π₀ L μ W)
  (hL : (1 : ℕ) ≤ L) (hS : S.Nonempty) {c : ℕ} (hc : ∀ l ∈ S, l ≤ c) (hh : MeasureTheory.StronglyMeasurable h) {C : ℝ}
  (hC : ∀ (x : E), ‖h x‖ ≤ C) :
  edist (∫ (ω : Ω), Telescopic.cappedEstimate S L c W h ω ∂μ) (∫ (x : E), h x ∂π) ≤
    (2 : ENNReal) * ENNReal.ofReal C *
      ⨆ t ∈ {t | t ≤ c ∧ c < t + L}, Telescopic.variation (Telescopic.chainLaw π₀ P t) π
```

Rests on: `Telescopic.IsCoupling`, `Telescopic.IsReplicate`, `Telescopic.laneStep`, `Telescopic.cappedEstimate`, `Telescopic.estimate`, `Telescopic.lagCount`, `Telescopic.lagDiff`, `Telescopic.meetingTime`, `Telescopic.pathX`, `Telescopic.pathY`, `Telescopic.variation`, `Telescopic.chainLaw`

### `Telescopic.IsReplicate.tendsto_integral_cappedEstimate`
<!-- Telescopic.IsReplicate.tendsto_integral_cappedEstimate | 17367957905598588938 | 14859050125891213281 -->

**The bias vanishes as the cap grows.** Let the lag `L` be at least 1 and `S` nonempty. If the
mean of `h` under the law of the chain is finite at every time and converges to `m`, then the mean
of the estimate with the cap `c` converges to `m` as `c` grows. Nothing is asked of the meeting
time.

```lean
Telescopic.IsReplicate.tendsto_integral_cappedEstimate.{u_1, u_2, u_3} {E : Type u_1} {Ω : Type u_2} {F : Type u_3}
  [NormedAddCommGroup F] [NormedSpace ℝ F] {L : ℕ} {W : ℕ → Ω → E × E} [MeasurableSpace E] [MeasurableEq E]
  [MeasurableSpace Ω] {P : ProbabilityTheory.Kernel E E} {Q : ProbabilityTheory.Kernel (E × E) (E × E)}
  {π₀ : MeasureTheory.Measure E} {μ : MeasureTheory.Measure Ω} [ProbabilityTheory.IsMarkovKernel P]
  [ProbabilityTheory.IsMarkovKernel Q] {S : Finset ℕ} {h : E → F} {m : F} [MeasureTheory.IsProbabilityMeasure π₀]
  (hQ : Telescopic.IsCoupling P Q) (hW : Telescopic.IsReplicate P Q π₀ L μ W) (hL : (1 : ℕ) ≤ L) (hS : S.Nonempty)
  (hh : ∀ (t : ℕ), MeasureTheory.Integrable h (Telescopic.chainLaw π₀ P t))
  (hlim : Filter.Tendsto (fun t => ∫ (x : E), h x ∂Telescopic.chainLaw π₀ P t) Filter.atTop (nhds m)) :
  Filter.Tendsto (fun c => ∫ (ω : Ω), Telescopic.cappedEstimate S L c W h ω ∂μ) Filter.atTop (nhds m)
```

Rests on: `Telescopic.IsCoupling`, `Telescopic.IsReplicate`, `Telescopic.laneStep`, `Telescopic.chainLaw`, `Telescopic.cappedEstimate`, `Telescopic.estimate`, `Telescopic.lagCount`, `Telescopic.lagDiff`, `Telescopic.meetingTime`, `Telescopic.pathX`, `Telescopic.pathY`

### `Telescopic.IsReplicate.tendsto_integral_cappedEstimate_of_variation`
<!-- Telescopic.IsReplicate.tendsto_integral_cappedEstimate_of_variation | 7807041618209831217 | 11644689547292416488 -->

**The same from the convergence of the law.** Let the lag `L` be at least 1 and `S` nonempty.
Suppose that the law of the chain converges to the probability `π` in total variation, and that `h`
has `p > 1` moments under `π` and `p`-norms under the chain that are bounded in time. A bounded
strongly measurable `h` is the case `p = ∞`. Then the mean of the estimate with the cap `c`
converges to the mean of `h` under `π` as `c` grows. Nothing is asked of the meeting time.

```lean
Telescopic.IsReplicate.tendsto_integral_cappedEstimate_of_variation.{u_1, u_2, u_3} {E : Type u_1} {Ω : Type u_2}
  {F : Type u_3} [NormedAddCommGroup F] [NormedSpace ℝ F] {L : ℕ} {W : ℕ → Ω → E × E} [MeasurableSpace E]
  [MeasurableEq E] [MeasurableSpace Ω] {P : ProbabilityTheory.Kernel E E} {Q : ProbabilityTheory.Kernel (E × E) (E × E)}
  {π₀ π : MeasureTheory.Measure E} {μ : MeasureTheory.Measure Ω} [ProbabilityTheory.IsMarkovKernel P]
  [ProbabilityTheory.IsMarkovKernel Q] {S : Finset ℕ} {h : E → F} [MeasureTheory.IsProbabilityMeasure π₀]
  [MeasureTheory.IsProbabilityMeasure π] (hQ : Telescopic.IsCoupling P Q) (hW : Telescopic.IsReplicate P Q π₀ L μ W)
  (hL : (1 : ℕ) ≤ L) (hS : S.Nonempty)
  (hlim :
    Filter.Tendsto (fun t => Telescopic.variation (Telescopic.chainLaw π₀ P t) π) Filter.atTop (nhds (0 : ENNReal)))
  {p : ENNReal} (hp : (1 : ENNReal) < p) (hh : MeasureTheory.MemLp h p π) {M : ENNReal} (hM : M ≠ ⊤)
  (hmom : ∀ (t : ℕ), MeasureTheory.eLpNorm h p (Telescopic.chainLaw π₀ P t) ≤ M) :
  Filter.Tendsto (fun c => ∫ (ω : Ω), Telescopic.cappedEstimate S L c W h ω ∂μ) Filter.atTop (nhds (∫ (x : E), h x ∂π))
```

Rests on: `Telescopic.IsCoupling`, `Telescopic.IsReplicate`, `Telescopic.laneStep`, `Telescopic.variation`, `Telescopic.chainLaw`, `Telescopic.cappedEstimate`, `Telescopic.estimate`, `Telescopic.lagCount`, `Telescopic.lagDiff`, `Telescopic.meetingTime`, `Telescopic.pathX`, `Telescopic.pathY`

## Telescopic.Convergence.KeptExample

### `Telescopic.Example.rareLaw`
<!-- Telescopic.Example.rareLaw | 10346084244459204499 | 10364417954732626614 -->

The law on two states that gives `true` the probability 1/5.

```lean
Telescopic.Example.rareLaw : MeasureTheory.Measure Bool :=
  (4 / 5 : NNReal) • MeasureTheory.Measure.dirac false + (1 / 5 : NNReal) • MeasureTheory.Measure.dirac true
```

### `Telescopic.Example.lazyDraw`
<!-- Telescopic.Example.lazyDraw | 3226692092423651367 | 16111284719745858009 -->

From either state, stay with probability 3/4, and otherwise draw a new state from `rareLaw`.

```lean
Telescopic.Example.lazyDraw : ProbabilityTheory.Kernel Bool Bool :=
  ProbabilityTheory.Kernel.ofFunOfCountable fun x =>
  (3 / 4 : NNReal) • MeasureTheory.Measure.dirac x + (1 / 4 : NNReal) • Telescopic.Example.rareLaw
```

Rests on: `Telescopic.Example.rareLaw`

### `Telescopic.Example.exists_dropped_wrong_kept_right`
<!-- Telescopic.Example.exists_dropped_wrong_kept_right | 3251358040617161140 | 6569478133306269572 -->

**Leaving out the stopped pairs gives a wrong mean, and keeping them gives the right one.** The
chain `lazyDraw` starts from its invariant law `rareLaw`, under which `true` has the probability
1/5. The lag is 1, the only averaged time is 0, and the cap is 1. For every coupled step `Q` that
moves each chain by `lazyDraw`, such as the independent one, there is a replicate whose pair meets
by the cap with probability 17/25. The mean of the estimate of the probability of `true` is 8/85
over the pairs that met by the cap. It is 1/5 when the stopped pairs are kept.

```lean
Telescopic.Example.exists_dropped_wrong_kept_right {Q : ProbabilityTheory.Kernel (Bool × Bool) (Bool × Bool)}
  [ProbabilityTheory.IsMarkovKernel Q] (hQ : Telescopic.IsCoupling Telescopic.Example.lazyDraw Q) :
  Telescopic.Example.rareLaw.bind ⇑Telescopic.Example.lazyDraw = Telescopic.Example.rareLaw ∧
    ∫ (x : Bool), Telescopic.Example.isTrue x ∂Telescopic.Example.rareLaw = (1 / 5 : ℝ) ∧
      ∃ μ W,
        Telescopic.IsReplicate Telescopic.Example.lazyDraw Q Telescopic.Example.rareLaw (1 : ℕ) μ W ∧
          μ.real {ω | Telescopic.meetingTime (1 : ℕ) W ω ≤ ↑(1 : ℕ)} = (17 / 25 : ℝ) ∧
            ∫ (ω : ℕ → Bool × Bool),
                  Telescopic.replicateEstimate {(0 : ℕ)} (1 : ℕ) W Telescopic.Example.isTrue
                    ω ∂μ[|{ω | Telescopic.meetingTime (1 : ℕ) W ω ≤ ↑(1 : ℕ)}] =
                (8 / 85 : ℝ) ∧
              ∫ (ω : ℕ → Bool × Bool),
                  Telescopic.cappedEstimate {(0 : ℕ)} (1 : ℕ) (1 : ℕ) W Telescopic.Example.isTrue ω ∂μ =
                (1 / 5 : ℝ)
```

Rests on: `Telescopic.IsCoupling`, `Telescopic.Example.lazyDraw`, `Telescopic.Example.rareLaw`, `Telescopic.Example.isTrue`, `Telescopic.IsReplicate`, `Telescopic.laneStep`, `Telescopic.meetingTime`, `Telescopic.replicateEstimate`, `Telescopic.estimate`, `Telescopic.lagCount`, `Telescopic.lagDiff`, `Telescopic.pathX`, `Telescopic.pathY`, `Telescopic.cappedEstimate`

### `Telescopic.Example.exists_kept_from_point`
<!-- Telescopic.Example.exists_kept_from_point | 16593210009383692848 | 4708096680574207208 -->

**The bias vanishes from a point.** The chain is the one of `exists_bounded_weights`, whose
target has the density `1 / 2 + u` on `[0, 1]`, and both chains of a pair start at the point `u₀`.
For every lag `L ≥ 1` and every nonempty set `S` of averaged times there is a replicate for which
the mean of the estimate of the mean of `u` that keeps the stopped pairs has two properties. For
every cap `c` that is at least each averaged time, its bias is at most twice the largest total
variation distance between the target and the law of the chain at a time `t` with `t ≤ c` and
`c < t + L`. As `c` grows, it converges to the mean of `u` under the target.

```lean
Telescopic.Example.exists_kept_from_point (u₀ : ↑unitInterval) {L : ℕ} (hL : (1 : ℕ) ≤ L) {S : Finset ℕ}
  (hS : S.Nonempty) :
  ∃ μ W,
    Telescopic.IsReplicate Telescopic.Example.tiltStep Telescopic.Example.tiltPair (MeasureTheory.Measure.dirac u₀) L μ
        W ∧
      (∀ (c : ℕ),
          (∀ l ∈ S, l ≤ c) →
            edist (∫ (ω : ℕ → ↑unitInterval × ↑unitInterval), Telescopic.cappedEstimate S L c W (fun u => ↑u) ω ∂μ)
                (∫ (u : ↑unitInterval), ↑u ∂Telescopic.Example.tiltLaw) ≤
              (2 : ENNReal) *
                ⨆ t ∈ {t | t ≤ c ∧ c < t + L},
                  Telescopic.variation
                    (Telescopic.chainLaw (MeasureTheory.Measure.dirac u₀) Telescopic.Example.tiltStep t)
                    Telescopic.Example.tiltLaw) ∧
        Filter.Tendsto
          (fun c => ∫ (ω : ℕ → ↑unitInterval × ↑unitInterval), Telescopic.cappedEstimate S L c W (fun u => ↑u) ω ∂μ)
          Filter.atTop (nhds (∫ (u : ↑unitInterval), ↑u ∂Telescopic.Example.tiltLaw))
```

Rests on: `Telescopic.IsReplicate`, `Telescopic.laneStep`, `Telescopic.Example.tiltStep`, `Telescopic.independence`, `Telescopic.metropolis`, `Telescopic.moved`, `Telescopic.settle`, `Telescopic.Example.tilt`, `Telescopic.Example.tiltPair`, `Telescopic.sharedIndependence`, `Telescopic.coupledMetropolis`, `Telescopic.sharedUniform`, `Telescopic.both`, `Telescopic.common`, `Telescopic.cappedEstimate`, `Telescopic.estimate`, `Telescopic.lagCount`, `Telescopic.lagDiff`, `Telescopic.meetingTime`, `Telescopic.pathX`, `Telescopic.pathY`, `Telescopic.Example.tiltLaw`, `Telescopic.variation`, `Telescopic.chainLaw`

## Telescopic.Control.Line

### `Telescopic.integral_test_real`
<!-- Telescopic.integral_test_real | 3911466584 | 185852987152731501 -->

**Integration by parts on the line.** Let `f'` be integrable on every bounded interval, and let
`f t = c + ∫ s in 0..t, f' s` for almost every `t`. Then the integral of `ψ f' + ψ' f` over `ℝ` is
0 for every continuously differentiable `ψ` that vanishes outside a bounded interval.

```lean
Telescopic.integral_test_real {f f' : ℝ → ℝ} (hf' : ∀ (a b : ℝ), IntervalIntegrable f' MeasureTheory.volume a b) {c : ℝ}
  (hf : ∀ᵐ (t : ℝ), f t = c + ∫ (s : ℝ) in (0 : ℝ)..t, f' s) {ψ : ℝ → ℝ} (hψ : ContDiff ℝ (1 : WithTop ℕ∞) ψ)
  (hψ' : HasCompactSupport ψ) : ∫ (t : ℝ), ψ t * f' t + deriv ψ t * f t = (0 : ℝ)
```

### `Telescopic.HasLineIntegral`
<!-- Telescopic.HasLineIntegral | 13442887122916326498 | 5074487393193552462 -->

Along almost every line parallel to `v`, the function `f'` integrates to the differences of
`f`: for almost every `x` in `E` and almost every real `t`, `f (x + t v) - f x` is the integral of
`f' (x + s v)` over `s` from 0 to `t`. For a density `f` and `f' = f g`, where `g` is the reported
derivative of `log f` in the direction `v`, this says that `f` has no jumps along these lines, up
to changes on a set of measure 0, and that `g` is right almost everywhere. Kinks are allowed. Lean
gives an integral that does not converge the value 0. The results below ask for an integrable `f'`,
which excludes this case on almost every line.

```lean
Telescopic.HasLineIntegral.{u_1} {E : Type u_1} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]
  [MeasurableSpace E] [BorelSpace E] (f f' : E → ℝ) (v : E) : Prop :=
  ∀ᵐ (x : E) (t : ℝ), f (x + t • v) - f x = ∫ (s : ℝ) in (0 : ℝ)..t, f' (x + s • v)
```

### `Telescopic.IsWeakDeriv`
<!-- Telescopic.IsWeakDeriv | 3869088160831991721 | 7047167428406866054 -->

`f'` is the weak derivative of `f` in the direction `v`: the integral of `ψ f' + (∂ᵥψ) f` is 0
for every continuously differentiable `ψ` that vanishes outside a bounded set.

```lean
Telescopic.IsWeakDeriv.{u_1} {E : Type u_1} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]
  [MeasurableSpace E] [BorelSpace E] (f f' : E → ℝ) (v : E) : Prop :=
  ∀ (ψ : E → ℝ),
  ContDiff ℝ (1 : WithTop ℕ∞) ψ → HasCompactSupport ψ → ∫ (x : E), ψ x * f' x + (fderiv ℝ ψ x) v * f x = (0 : ℝ)
```

### `Telescopic.hasLineIntegral_of_forall`
<!-- Telescopic.hasLineIntegral_of_forall | 3469205834206986957 | 4116289941514213723 -->

The condition as a check of lines states it. If for almost every `x` the difference
`f (x + b v) - f (x + a v)` is the integral of `f' (x + s v)` over `s` from `a` to `b` for all
`a < b`, then `HasLineIntegral f f' v` holds.

```lean
Telescopic.hasLineIntegral_of_forall.{u_1} {E : Type u_1} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
  [FiniteDimensional ℝ E] [MeasurableSpace E] [BorelSpace E] {f f' : E → ℝ} {v : E}
  (h : ∀ᵐ (x : E), ∀ (a b : ℝ), a < b → f (x + b • v) - f (x + a • v) = ∫ (s : ℝ) in a..b, f' (x + s • v)) :
  Telescopic.HasLineIntegral f f' v
```

Rests on: `Telescopic.HasLineIntegral`

### `Telescopic.hasLineIntegral_of_log`
<!-- Telescopic.hasLineIntegral_of_log | 16500470914385374552 | 11570898665223132266 -->

**The condition stated for the log-density.** Let `f` be positive almost everywhere. Suppose
that for almost every `x` and almost every real `t` the function `g (x + s v)` of `s` is integrable
from 0 to `t`, and its integral is `log f (x + t v) - log f x`. Then `f g` integrates to the
differences of `f` along almost every line parallel to `v`.

```lean
Telescopic.hasLineIntegral_of_log.{u_1} {E : Type u_1} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
  [FiniteDimensional ℝ E] [MeasurableSpace E] [BorelSpace E] {f g : E → ℝ} {v : E} (hpos : ∀ᵐ (x : E), (0 : ℝ) < f x)
  (h :
    ∀ᵐ (x : E) (t : ℝ),
      IntervalIntegrable (fun s => g (x + s • v)) MeasureTheory.volume (0 : ℝ) t ∧
        Real.log (f (x + t • v)) - Real.log (f x) = ∫ (s : ℝ) in (0 : ℝ)..t, g (x + s • v)) :
  Telescopic.HasLineIntegral f (fun x => f x * g x) v
```

Rests on: `Telescopic.HasLineIntegral`

### `Telescopic.HasLineIntegral.isWeakDeriv`
<!-- Telescopic.HasLineIntegral.isWeakDeriv | 15979487839549592077 | 16186643382049898602 -->

If `f` and `f'` are integrable over `E`, `v` is not 0, and `f'` integrates to the differences
of `f` along almost every line parallel to `v`, then `f'` is the weak derivative of `f` in the
direction `v`. The proof applies `integral_test_real` on almost every line and integrates over the
lines.

```lean
Telescopic.HasLineIntegral.isWeakDeriv.{u_1} {E : Type u_1} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
  [FiniteDimensional ℝ E] [MeasurableSpace E] [BorelSpace E] {f f' : E → ℝ} {v : E}
  (h : Telescopic.HasLineIntegral f f' v) (hv : v ≠ (0 : E)) (hf : MeasureTheory.Integrable f MeasureTheory.volume)
  (hf' : MeasureTheory.Integrable f' MeasureTheory.volume) : Telescopic.IsWeakDeriv f f' v
```

Rests on: `Telescopic.HasLineIntegral`, `Telescopic.IsWeakDeriv`

### `Telescopic.IsWeakDeriv.integral_affine`
<!-- Telescopic.IsWeakDeriv.integral_affine | 5902275870440994604 | 7116469127645730989 -->

**Integration by parts without a boundary term.** Let `f'` be the weak derivative of `f` in the
direction `v`, `ℓ` a linear function and `a` a real number. If `f` and `(ℓ + a) f'` are integrable,
then the integral of `(ℓ + a) f' + ℓ(v) f` is 0. With `ℓ = 0` and `a = 1` the integral of `f'` is
0. With `a = 0` and `ℓ` the coordinate `x_j` along `v = e_j`, the integral of `x_j f' + f` is 0.
The theorem asks for no decay of `f` at infinity and no integrability of `ℓ f`. The proof takes `ψ`
equal to `ℓ + a` times a smooth function that is 1 on a ball and 0 outside a larger one, and lets
the balls grow.

```lean
Telescopic.IsWeakDeriv.integral_affine.{u_1} {E : Type u_1} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
  [FiniteDimensional ℝ E] [MeasurableSpace E] [BorelSpace E] {f f' : E → ℝ} {v : E} (h : Telescopic.IsWeakDeriv f f' v)
  (hf : MeasureTheory.Integrable f MeasureTheory.volume) (ℓ : E →L[ℝ] ℝ) (a : ℝ)
  (hf' : MeasureTheory.Integrable (fun x => (ℓ x + a) * f' x) MeasureTheory.volume) :
  ∫ (x : E), (ℓ x + a) * f' x + ℓ v * f x = (0 : ℝ)
```

Rests on: `Telescopic.IsWeakDeriv`

## Telescopic.Control.Segment

### `Telescopic.SegmentIntegral`
<!-- Telescopic.SegmentIntegral | 5929204457629695322 | 14040804871587335495 -->

The condition on one segment. The gradient `G` that the user reports, taken along the segment
from `x` to `y`, has an integrable inner product with `y - x`, and its integral is the difference of
the log-density: `log f y - log f x` is the integral of `⟪G (x + s (y - x)), y - x⟫` over `s` from
0 to 1.

```lean
Telescopic.SegmentIntegral.{u_1} {E : Type u_1} [NormedAddCommGroup E] [InnerProductSpace ℝ E] (f : E → ℝ) (G : E → E)
  (x y : E) : Prop :=
  IntervalIntegrable (fun s => inner ℝ (G (x + s • (y - x))) (y - x)) MeasureTheory.volume (0 : ℝ) (1 : ℝ) ∧
  Real.log (f y) - Real.log (f x) = ∫ (s : ℝ) in (0 : ℝ)..(1 : ℝ), inner ℝ (G (x + s • (y - x))) (y - x)
```

### `Telescopic.ae_line_of_ae_prod`
<!-- Telescopic.ae_line_of_ae_prod | 2804084213 | 15907125278830378458 -->

What holds for almost every pair of points holds along almost every line in almost every
direction: for almost every `v`, almost every `x` and almost every `t` it holds for the pair of `x`
and `x + t v`.

```lean
Telescopic.ae_line_of_ae_prod.{u_1} {E : Type u_1} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
  [FiniteDimensional ℝ E] [MeasurableSpace E] [BorelSpace E] {p : E × E → Prop}
  (h : ∀ᵐ (q : E × E) ∂MeasureTheory.volume.prod MeasureTheory.volume, p q) :
  ∀ᵐ (v : E) (x : E) (t : ℝ), p (x, x + t • v)
```

### `Telescopic.isWeakDeriv_of_segments`
<!-- Telescopic.isWeakDeriv_of_segments | 5294111059704271435 | 5703640003660840746 -->

**What the condition on almost every segment gives.** Let `f` be integrable and positive almost
everywhere, let `f G` be integrable, and suppose that almost every pair of points of `E`
satisfies `SegmentIntegral`, in the sense of Lebesgue measure on `E × E`. Then for every direction
`v` the function `f ⟪G, v⟫` is the weak derivative of `f` in the direction `v`.

In dimension 2 or more, the pairs whose difference is parallel to a given `v` have measure 0, so
the condition says nothing about the lines parallel to that `v`. It gives `HasLineIntegral` for
almost every direction, hence the weak derivative in almost every direction. The integrals that
define a weak derivative are linear in the direction, so a set of directions of full measure gives
all of them.

```lean
Telescopic.isWeakDeriv_of_segments.{u_1} {E : Type u_1} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
  [FiniteDimensional ℝ E] [MeasurableSpace E] [BorelSpace E] {f : E → ℝ} {G : E → E} (hpos : ∀ᵐ (x : E), (0 : ℝ) < f x)
  (h : ∀ᵐ (q : E × E) ∂MeasureTheory.volume.prod MeasureTheory.volume, Telescopic.SegmentIntegral f G q.1 q.2)
  (hf : MeasureTheory.Integrable f MeasureTheory.volume)
  (hfG : MeasureTheory.Integrable (fun x => f x • G x) MeasureTheory.volume) (v : E) :
  Telescopic.IsWeakDeriv f (fun x => f x * inner ℝ (G x) v) v
```

Rests on: `Telescopic.SegmentIntegral`, `Telescopic.IsWeakDeriv`

## Telescopic.Control.Stein

### `Telescopic.realDensity`
<!-- Telescopic.realDensity | 9174783519630896413 | 6015261747191549694 -->

The measure on `ℝ ^ ι` with the density `f`, where a negative value of `f` counts as 0. The
total mass need not be 1.

```lean
Telescopic.realDensity.{u_1} {ι : Type u_1} [Fintype ι] (f : EuclideanSpace ℝ ι → ℝ) :
  MeasureTheory.Measure (EuclideanSpace ℝ ι) :=
  MeasureTheory.volume.withDensity fun u => ENNReal.ofReal (f u)
```

### `Telescopic.steinTerms`
<!-- Telescopic.steinTerms | 749018581381042653 | 10476133504011792134 -->

The Stein terms at `u` for the reported gradient `G`, in the order of the code: `G_j(u)` for
each coordinate `j`, then `u_j G_j(u) + 1` for each coordinate `j`.

```lean
Telescopic.steinTerms.{u_1} {ι : Type u_1} (G : EuclideanSpace ℝ ι → EuclideanSpace ℝ ι) (u : EuclideanSpace ℝ ι) :
  ι ⊕ ι → ℝ :=
  Sum.elim (fun j => (G u).ofLp j) fun j => u.ofLp j * (G u).ofLp j + (1 : ℝ)
```

### `Telescopic.integral_steinTerms`
<!-- Telescopic.integral_steinTerms | 3217252938342314441 | 12907679133403345228 -->

**The Stein terms have mean 0.** Let `f` be integrable and nonnegative almost everywhere, let
the Stein terms be integrable under `f`, and let `f G_j` be the weak derivative of `f` along the
coordinate `j`, for every `j`. Then the integral of every Stein term against `f` is 0. The theorem
asks for no decay of `f` at infinity. It covers a density that is 0 outside a region if the
condition on the weak derivative holds across the edge of the region.

```lean
Telescopic.integral_steinTerms.{u_1} {ι : Type u_1} [Fintype ι] {f : EuclideanSpace ℝ ι → ℝ}
  {G : EuclideanSpace ℝ ι → EuclideanSpace ℝ ι} [DecidableEq ι] (hf : MeasureTheory.Integrable f MeasureTheory.volume)
  (hf0 : ∀ᵐ (u : EuclideanSpace ℝ ι), (0 : ℝ) ≤ f u)
  (hD : ∀ (j : ι), Telescopic.IsWeakDeriv f (fun u => f u * (G u).ofLp j) (EuclideanSpace.single j (1 : ℝ)))
  (hz : MeasureTheory.Integrable (Telescopic.steinTerms G) (Telescopic.realDensity f)) :
  ∫ (u : EuclideanSpace ℝ ι), Telescopic.steinTerms G u ∂Telescopic.realDensity f = (0 : ι ⊕ ι → ℝ)
```

Rests on: `Telescopic.IsWeakDeriv`, `Telescopic.steinTerms`, `Telescopic.realDensity`

### `Telescopic.integral_steinTerms_of_lines`
<!-- Telescopic.integral_steinTerms_of_lines | 3228708341230943869 | 8347868539959909006 -->

**From lines along the axes.** Let `f` be integrable and nonnegative almost everywhere, and let
the Stein terms be integrable under `f`. Suppose that for every coordinate `j` and almost every
point `u`, `f (u + b e_j) - f (u + a e_j) = ∫ s in a..b, f (u + s e_j) G_j(u + s e_j)` for all
`a < b`. This is absolute continuity along these lines with the derivative `f G_j`. It allows kinks
and excludes jumps. Then the integral of every Stein term against `f` is 0.

```lean
Telescopic.integral_steinTerms_of_lines.{u_1} {ι : Type u_1} [Fintype ι] {f : EuclideanSpace ℝ ι → ℝ}
  {G : EuclideanSpace ℝ ι → EuclideanSpace ℝ ι} [DecidableEq ι] (hf : MeasureTheory.Integrable f MeasureTheory.volume)
  (hf0 : ∀ᵐ (u : EuclideanSpace ℝ ι), (0 : ℝ) ≤ f u)
  (h :
    ∀ (j : ι),
      ∀ᵐ (u : EuclideanSpace ℝ ι),
        ∀ (a b : ℝ),
          a < b →
            f (u + b • EuclideanSpace.single j (1 : ℝ)) - f (u + a • EuclideanSpace.single j (1 : ℝ)) =
              ∫ (s : ℝ) in a..b,
                f (u + s • EuclideanSpace.single j (1 : ℝ)) * (G (u + s • EuclideanSpace.single j (1 : ℝ))).ofLp j)
  (hz : MeasureTheory.Integrable (Telescopic.steinTerms G) (Telescopic.realDensity f)) :
  ∫ (u : EuclideanSpace ℝ ι), Telescopic.steinTerms G u ∂Telescopic.realDensity f = (0 : ι ⊕ ι → ℝ)
```

Rests on: `Telescopic.steinTerms`, `Telescopic.realDensity`

### `Telescopic.integral_steinTerms_of_log_lines`
<!-- Telescopic.integral_steinTerms_of_log_lines | 8304675857866759950 | 3670774464775056871 -->

**From lines along the axes, for the log-density.** Let `f` be integrable and positive almost
everywhere, and let the Stein terms be integrable under `f`. Suppose that for every coordinate `j`,
almost every point `u` and almost every real `t`, the function `G_j(u + s e_j)` of `s` is
integrable from 0 to `t` with the integral `log f (u + t e_j) - log f u`. Then the integral of
every Stein term against `f` is 0.

```lean
Telescopic.integral_steinTerms_of_log_lines.{u_1} {ι : Type u_1} [Fintype ι] {f : EuclideanSpace ℝ ι → ℝ}
  {G : EuclideanSpace ℝ ι → EuclideanSpace ℝ ι} [DecidableEq ι] (hf : MeasureTheory.Integrable f MeasureTheory.volume)
  (hpos : ∀ᵐ (u : EuclideanSpace ℝ ι), (0 : ℝ) < f u)
  (h :
    ∀ (j : ι),
      ∀ᵐ (u : EuclideanSpace ℝ ι) (t : ℝ),
        IntervalIntegrable (fun s => (G (u + s • EuclideanSpace.single j (1 : ℝ))).ofLp j) MeasureTheory.volume (0 : ℝ)
            t ∧
          Real.log (f (u + t • EuclideanSpace.single j (1 : ℝ))) - Real.log (f u) =
            ∫ (s : ℝ) in (0 : ℝ)..t, (G (u + s • EuclideanSpace.single j (1 : ℝ))).ofLp j)
  (hz : MeasureTheory.Integrable (Telescopic.steinTerms G) (Telescopic.realDensity f)) :
  ∫ (u : EuclideanSpace ℝ ι), Telescopic.steinTerms G u ∂Telescopic.realDensity f = (0 : ι ⊕ ι → ℝ)
```

Rests on: `Telescopic.steinTerms`, `Telescopic.realDensity`

### `Telescopic.isWeakDeriv_of_segments_ae`
<!-- Telescopic.isWeakDeriv_of_segments_ae | 13556712828258117509 | 4245505362271733902 -->

`isWeakDeriv_of_segments` for the coordinates and for pairs of points drawn from a law `ν`. The
law must give a positive probability to every set of positive Lebesgue measure, as it does when the
two points are independent draws from densities that are positive everywhere. If a pair drawn from
`ν` satisfies `SegmentIntegral` with probability 1, then `f G_j` is the weak derivative of `f`
along every coordinate `j`. The other conditions are that `f` is integrable and positive
almost everywhere and that the Stein terms are integrable under `f`.

```lean
Telescopic.isWeakDeriv_of_segments_ae.{u_1} {ι : Type u_1} [Fintype ι] {f : EuclideanSpace ℝ ι → ℝ}
  {G : EuclideanSpace ℝ ι → EuclideanSpace ℝ ι} [DecidableEq ι]
  {ν : MeasureTheory.Measure (EuclideanSpace ℝ ι × EuclideanSpace ℝ ι)}
  (hν : MeasureTheory.volume.AbsolutelyContinuous ν) (hf : MeasureTheory.Integrable f MeasureTheory.volume)
  (hpos : ∀ᵐ (u : EuclideanSpace ℝ ι), (0 : ℝ) < f u)
  (h : ∀ᵐ (p : EuclideanSpace ℝ ι × EuclideanSpace ℝ ι) ∂ν, Telescopic.SegmentIntegral f G p.1 p.2)
  (hz : MeasureTheory.Integrable (Telescopic.steinTerms G) (Telescopic.realDensity f)) (j : ι) :
  Telescopic.IsWeakDeriv f (fun u => f u * (G u).ofLp j) (EuclideanSpace.single j (1 : ℝ))
```

Rests on: `Telescopic.SegmentIntegral`, `Telescopic.steinTerms`, `Telescopic.realDensity`, `Telescopic.IsWeakDeriv`

### `Telescopic.integral_steinTerms_of_segments`
<!-- Telescopic.integral_steinTerms_of_segments | 2760539193016085648 | 14336049314004933720 -->

**From random segments.** Under the conditions of `isWeakDeriv_of_segments_ae` the integral of
every Stein term against `f` is 0. So if `f` and the Stein terms are integrable, `f` is positive
almost everywhere and the integral of one Stein term is not 0, a pair drawn from `ν` fails the
check of its segment with positive probability.

```lean
Telescopic.integral_steinTerms_of_segments.{u_1} {ι : Type u_1} [Fintype ι] {f : EuclideanSpace ℝ ι → ℝ}
  {G : EuclideanSpace ℝ ι → EuclideanSpace ℝ ι} {ν : MeasureTheory.Measure (EuclideanSpace ℝ ι × EuclideanSpace ℝ ι)}
  (hν : MeasureTheory.volume.AbsolutelyContinuous ν) (hf : MeasureTheory.Integrable f MeasureTheory.volume)
  (hpos : ∀ᵐ (u : EuclideanSpace ℝ ι), (0 : ℝ) < f u)
  (h : ∀ᵐ (p : EuclideanSpace ℝ ι × EuclideanSpace ℝ ι) ∂ν, Telescopic.SegmentIntegral f G p.1 p.2)
  (hz : MeasureTheory.Integrable (Telescopic.steinTerms G) (Telescopic.realDensity f)) :
  ∫ (u : EuclideanSpace ℝ ι), Telescopic.steinTerms G u ∂Telescopic.realDensity f = (0 : ι ⊕ ι → ℝ)
```

Rests on: `Telescopic.SegmentIntegral`, `Telescopic.steinTerms`, `Telescopic.realDensity`

### `Telescopic.estimate_steinTerms`
<!-- Telescopic.estimate_steinTerms | 7092237733185556147 | 505464624536822693 -->

**The Stein term `z_r` of a replicate has mean 0.** The conditions on the run are those of
`IsReplicate.memLp_and_integral_of_variation`: the coupling `Q` moves each chain by `P`, the law of
the chain converges to the normalized density `f` in total variation, the lag is `L ≥ 1`, and the
sum over `t` of `ℙ(τ > t) ^ (1 / q - 1 / p)` is finite. The condition on the test function falls on
the Stein terms: they have `p > q ≥ 1` moments under the target, and `p`-norms along the chain that
are at most a finite `M` at every time. It does not follow from the moments of the user's `h`. Last,
`f` is integrable and nonnegative almost everywhere, and `f G_j` is its weak derivative along every
coordinate `j`. Then the estimate that the replicate gives of the Stein terms has a finite `q`-th
moment and the mean 0.

```lean
Telescopic.estimate_steinTerms.{u_1, u_2} {ι : Type u_1} [Fintype ι] {f : EuclideanSpace ℝ ι → ℝ}
  {G : EuclideanSpace ℝ ι → EuclideanSpace ℝ ι} [DecidableEq ι] {Ω : Type u_2} [MeasurableSpace Ω]
  {π₀ : MeasureTheory.Measure (EuclideanSpace ℝ ι)} [MeasureTheory.IsProbabilityMeasure π₀]
  [MeasureTheory.IsProbabilityMeasure (Telescopic.realDensity f)] {L : ℕ} {μ : MeasureTheory.Measure Ω}
  {W : ℕ → Ω → EuclideanSpace ℝ ι × EuclideanSpace ℝ ι}
  {P : ProbabilityTheory.Kernel (EuclideanSpace ℝ ι) (EuclideanSpace ℝ ι)} [ProbabilityTheory.IsMarkovKernel P]
  {Q : ProbabilityTheory.Kernel (EuclideanSpace ℝ ι × EuclideanSpace ℝ ι) (EuclideanSpace ℝ ι × EuclideanSpace ℝ ι)}
  [ProbabilityTheory.IsMarkovKernel Q] (hQ : Telescopic.IsCoupling P Q) (hW : Telescopic.IsReplicate P Q π₀ L μ W)
  (hlim :
    Filter.Tendsto (fun t => Telescopic.variation (Telescopic.chainLaw π₀ P t) (Telescopic.realDensity f)) Filter.atTop
      (nhds (0 : ENNReal)))
  (hL : (1 : ℕ) ≤ L) {S : Finset ℕ} (hS : S.Nonempty) (hf : MeasureTheory.Integrable f MeasureTheory.volume)
  (hf0 : ∀ᵐ (u : EuclideanSpace ℝ ι), (0 : ℝ) ≤ f u)
  (hD : ∀ (j : ι), Telescopic.IsWeakDeriv f (fun u => f u * (G u).ofLp j) (EuclideanSpace.single j (1 : ℝ)))
  {p q : ENNReal} (hq : (1 : ENNReal) ≤ q) (hqp : q < p)
  (hz : MeasureTheory.MemLp (Telescopic.steinTerms G) p (Telescopic.realDensity f)) {M : ENNReal} (hM : M ≠ ⊤)
  (hzM : ∀ (t : ℕ), MeasureTheory.eLpNorm (Telescopic.steinTerms G) p (Telescopic.chainLaw π₀ P t) ≤ M)
  (htail : ∑' (t : ℕ), μ {ω | ↑t < Telescopic.meetingTime L W ω} ^ ((1 : ℝ) / q.toReal - (1 : ℝ) / p.toReal) ≠ ⊤) :
  MeasureTheory.MemLp (Telescopic.replicateEstimate S L W (Telescopic.steinTerms G)) q μ ∧
    ∫ (ω : Ω), Telescopic.replicateEstimate S L W (Telescopic.steinTerms G) ω ∂μ = (0 : ι ⊕ ι → ℝ)
```

Rests on: `Telescopic.realDensity`, `Telescopic.IsCoupling`, `Telescopic.IsReplicate`, `Telescopic.laneStep`, `Telescopic.variation`, `Telescopic.chainLaw`, `Telescopic.IsWeakDeriv`, `Telescopic.steinTerms`, `Telescopic.meetingTime`, `Telescopic.replicateEstimate`, `Telescopic.estimate`, `Telescopic.lagCount`, `Telescopic.lagDiff`, `Telescopic.pathX`, `Telescopic.pathY`

## Telescopic.Control.CrossFit

### `Telescopic.adjusted`
<!-- Telescopic.adjusted | 9281627467258478548 | 186457544820571414 -->

The adjusted value of the replicate `r`: `a_r - ∑ k, z_{r,k} b_k`, with the weights that the
rule `b` gives the fold of `r`. The rule for the fold `c` is a function of the rows of the
replicates that are not in `c`.

```lean
Telescopic.adjusted.{u_1, u_2, u_3} {I : Type u_1} {J : Type u_2} {K : Type u_3} [Fintype K] (fold : I → J)
  (b : (c : J) → ({ s // fold s ≠ c } → ℝ × (K → ℝ)) → K → ℝ) (x : I → ℝ × (K → ℝ)) (r : I) : ℝ :=
  (x r).1 - ∑ k, (x r).2 k * b (fold r) (fun s => x ↑s) k
```

### `Telescopic.crossFitEstimate`
<!-- Telescopic.crossFitEstimate | 7787858043336397119 | 12246826748225678740 -->

The adjusted estimate: the average of the adjusted values over all replicates.

```lean
Telescopic.crossFitEstimate.{u_1, u_2, u_3} {I : Type u_1} {J : Type u_2} {K : Type u_3} [Fintype K] [Fintype I]
  (fold : I → J) (b : (c : J) → ({ s // fold s ≠ c } → ℝ × (K → ℝ)) → K → ℝ) (x : I → ℝ × (K → ℝ)) : ℝ :=
  (∑ r, Telescopic.adjusted fold b x r) / ↑(Fintype.card I)
```

Rests on: `Telescopic.adjusted`

### `Telescopic.plainEstimate`
<!-- Telescopic.plainEstimate | 8644055367260483517 | 9105076247693220703 -->

The plain estimate: the average of the `a_r` over all replicates.

```lean
Telescopic.plainEstimate.{u_1, u_3} {I : Type u_1} {K : Type u_3} [Fintype I] (x : I → ℝ × (K → ℝ)) : ℝ :=
  (∑ r, (x r).1) / ↑(Fintype.card I)
```

### `Telescopic.integrable_and_integral_adjusted`
<!-- Telescopic.integrable_and_integral_adjusted | 9205745611723653012 | 11684052031128546090 -->

Let the rows of the replicates be independent and integrable, and let the weights of every fold
be measurable and integrable. Then the adjusted value of the replicate `r` is integrable, and its
mean is `E[a_r] - ∑ k, E[z_{r,k}] E[b_k]`, with the weights `b` of its fold. The rows need not have
the same law.

```lean
Telescopic.integrable_and_integral_adjusted.{u_1, u_2, u_3, u_4} {I : Type u_1} {J : Type u_2} {K : Type u_3}
  {Ω : Type u_4} [Fintype K] {fold : I → J} {b : (c : J) → ({ s // fold s ≠ c } → ℝ × (K → ℝ)) → K → ℝ}
  [MeasurableSpace Ω] {μ : MeasureTheory.Measure Ω} {X : I → Ω → ℝ × (K → ℝ)} [Finite I]
  (hX : ProbabilityTheory.iIndepFun X μ) (hXi : ∀ (r : I), MeasureTheory.Integrable (X r) μ)
  (hb : ∀ (c : J), Measurable (b c)) (hbi : ∀ (c : J), MeasureTheory.Integrable (fun ω => b c fun s => X (↑s) ω) μ)
  (r : I) :
  MeasureTheory.Integrable (fun ω => Telescopic.adjusted fold b (fun s => X s ω) r) μ ∧
    ∫ (ω : Ω), Telescopic.adjusted fold b (fun s => X s ω) r ∂μ =
      ∫ (ω : Ω), (X r ω).1 ∂μ - ∑ k, (∫ (ω : Ω), (X r ω).2 k ∂μ) * ∫ (ω : Ω), b (fold r) (fun s => X (↑s) ω) k ∂μ
```

Rests on: `Telescopic.adjusted`

### `Telescopic.integral_crossFitEstimate_eq`
<!-- Telescopic.integral_crossFitEstimate_eq | 16297690362869997032 | 8052594400566087501 -->

**The mean of the adjusted estimate for any mean of `z`.** Let the rows be independent and
integrable, with the same means `α` of `a_r` and `ζ` of `z_r` for all replicates, as they have when
the rows are identically distributed. Let the weights of every fold be measurable and integrable.
Then the mean of the adjusted estimate is `α - ∑ k, ζ_k b̄_k`, where `b̄` is the average over the
replicates of the mean weights of their folds.

```lean
Telescopic.integral_crossFitEstimate_eq.{u_1, u_2, u_3, u_4} {I : Type u_1} {J : Type u_2} {K : Type u_3} {Ω : Type u_4}
  [Fintype K] {fold : I → J} {b : (c : J) → ({ s // fold s ≠ c } → ℝ × (K → ℝ)) → K → ℝ} [MeasurableSpace Ω]
  {μ : MeasureTheory.Measure Ω} {X : I → Ω → ℝ × (K → ℝ)} [Fintype I] [Nonempty I]
  (hX : ProbabilityTheory.iIndepFun X μ) (hXi : ∀ (r : I), MeasureTheory.Integrable (X r) μ)
  (hb : ∀ (c : J), Measurable (b c)) (hbi : ∀ (c : J), MeasureTheory.Integrable (fun ω => b c fun s => X (↑s) ω) μ)
  {α : ℝ} {ζ : K → ℝ} (hα : ∀ (r : I), ∫ (ω : Ω), (X r ω).1 ∂μ = α)
  (hζ : ∀ (r : I) (k : K), ∫ (ω : Ω), (X r ω).2 k ∂μ = ζ k) :
  ∫ (ω : Ω), Telescopic.crossFitEstimate fold b fun s => X s ω ∂μ =
    α - ∑ k, ζ k * ((∑ r, ∫ (ω : Ω), b (fold r) (fun s => X (↑s) ω) k ∂μ) / ↑(Fintype.card I))
```

Rests on: `Telescopic.crossFitEstimate`, `Telescopic.adjusted`

### `Telescopic.integral_crossFitEstimate`
<!-- Telescopic.integral_crossFitEstimate | 6968649011006157842 | 15762653569028030885 -->

**The adjusted estimate is unbiased.** Let the rows of the replicates be independent and
integrable, with `E[a_r] = α` and `E[z_r] = 0` for every `r`. Then for every partition into folds
and every rule for the weights that is measurable in the rows of the other folds and gives
integrable weights, the adjusted estimate is integrable and has the mean `α`.

```lean
Telescopic.integral_crossFitEstimate.{u_1, u_2, u_3, u_4} {I : Type u_1} {J : Type u_2} {K : Type u_3} {Ω : Type u_4}
  [Fintype K] {fold : I → J} {b : (c : J) → ({ s // fold s ≠ c } → ℝ × (K → ℝ)) → K → ℝ} [MeasurableSpace Ω]
  {μ : MeasureTheory.Measure Ω} {X : I → Ω → ℝ × (K → ℝ)} [Fintype I] [Nonempty I]
  (hX : ProbabilityTheory.iIndepFun X μ) (hXi : ∀ (r : I), MeasureTheory.Integrable (X r) μ)
  (hb : ∀ (c : J), Measurable (b c)) (hbi : ∀ (c : J), MeasureTheory.Integrable (fun ω => b c fun s => X (↑s) ω) μ)
  {α : ℝ} (hα : ∀ (r : I), ∫ (ω : Ω), (X r ω).1 ∂μ = α) (hz : ∀ (r : I), ∫ (ω : Ω), (X r ω).2 ∂μ = (0 : K → ℝ)) :
  MeasureTheory.Integrable (fun ω => Telescopic.crossFitEstimate fold b fun s => X s ω) μ ∧
    ∫ (ω : Ω), Telescopic.crossFitEstimate fold b fun s => X s ω ∂μ = α
```

Rests on: `Telescopic.crossFitEstimate`, `Telescopic.adjusted`

### `Telescopic.integrable_weights`
<!-- Telescopic.integrable_weights | 2101801276 | 12452117599537941996 -->

Weights with `|b_k| ≤ C ∑ s, |a_s|`, where the sum is over the training rows, are integrable
when the rows are. `LeastSquares.lean` derives such a bound for least squares.

```lean
Telescopic.integrable_weights.{u_1, u_2, u_3, u_4} {I : Type u_1} {J : Type u_2} {K : Type u_3} {Ω : Type u_4}
  [Fintype K] {fold : I → J} {b : (c : J) → ({ s // fold s ≠ c } → ℝ × (K → ℝ)) → K → ℝ} [MeasurableSpace Ω]
  {μ : MeasureTheory.Measure Ω} {X : I → Ω → ℝ × (K → ℝ)} [Fintype I] [DecidableEq J]
  (hXi : ∀ (r : I), MeasureTheory.Integrable (X r) μ) (hb : ∀ (c : J), Measurable (b c)) {C : ℝ}
  (hC : ∀ (c : J) (x : { s // fold s ≠ c } → ℝ × (K → ℝ)) (k : K), |b c x k| ≤ C * ∑ s, |(x s).1|) (c : J) :
  MeasureTheory.Integrable (fun ω => b c fun s => X (↑s) ω) μ
```

### `Telescopic.measurable_and_abs_guarded_le`
<!-- Telescopic.measurable_and_abs_guarded_le | 882959831 | 16017610501147621288 -->

**Rules that set the weights to 0.** Let `A c` be a measurable set of training rows for each
fold `c`, such as those that pass a test. The rule that keeps the weights `b` when the training
rows are in `A c` and otherwise sets them to 0 is again measurable, and it satisfies the same
bound. So the results above cover it.

```lean
Telescopic.measurable_and_abs_guarded_le.{u_1, u_2, u_3} {I : Type u_1} {J : Type u_2} {K : Type u_3} {fold : I → J}
  {b : (c : J) → ({ s // fold s ≠ c } → ℝ × (K → ℝ)) → K → ℝ} [Fintype I] [DecidableEq J]
  (hb : ∀ (c : J), Measurable (b c)) {C : ℝ}
  (hC : ∀ (c : J) (x : { s // fold s ≠ c } → ℝ × (K → ℝ)) (k : K), |b c x k| ≤ C * ∑ s, |(x s).1|)
  {A : (c : J) → Set ({ s // fold s ≠ c } → ℝ × (K → ℝ))} (hA : ∀ (c : J), MeasurableSet (A c))
  [(c : J) → DecidablePred fun x => x ∈ A c] :
  (∀ (c : J), Measurable fun x => if x ∈ A c then b c x else (0 : K → ℝ)) ∧
    ∀ (c : J) (x : { s // fold s ≠ c } → ℝ × (K → ℝ)) (k : K),
      |(if x ∈ A c then b c x else (0 : K → ℝ)) k| ≤ C * ∑ s, |(x s).1|
```

### `Telescopic.integral_ite_of_indepFun`
<!-- Telescopic.integral_ite_of_indepFun | 2339833150 | 11408947752254072753 -->

Let `T₁` and `T₂` be two estimates with the same mean `α`, and let `d` be random numbers that
are independent of each of them. The estimate that is `T₁` when `d` falls in a set `A` and `T₂`
otherwise has the mean `α`.

```lean
Telescopic.integral_ite_of_indepFun.{u_4, u_5} {Ω : Type u_4} [MeasurableSpace Ω] {μ : MeasureTheory.Measure Ω}
  {D : Type u_5} [MeasurableSpace D] {d : Ω → D} (hd : Measurable d) {A : Set D} (hA : MeasurableSet A)
  [DecidablePred fun x => x ∈ A] {T₁ T₂ : Ω → ℝ} {α : ℝ} (h₁ : MeasureTheory.Integrable T₁ μ)
  (h₂ : MeasureTheory.Integrable T₂ μ) (hd₁ : ProbabilityTheory.IndepFun d T₁ μ)
  (hd₂ : ProbabilityTheory.IndepFun d T₂ μ) [MeasureTheory.IsProbabilityMeasure μ] (hT₁ : ∫ (ω : Ω), T₁ ω ∂μ = α)
  (hT₂ : ∫ (ω : Ω), T₂ ω ∂μ = α) : ∫ (ω : Ω), if d ω ∈ A then T₁ ω else T₂ ω ∂μ = α
```

### `Telescopic.integral_ite_crossFitEstimate`
<!-- Telescopic.integral_ite_crossFitEstimate | 15658246164265165488 | 12669707667237286118 -->

**A choice made before the run.** Under the conditions of `integral_crossFitEstimate`, let `d`
be random numbers that are independent of the rows of all replicates. The estimate that is the
adjusted one when `d` falls in a set `A` and the plain one otherwise has the mean `α`. A choice
that depends on the replicates it is applied to can bias the estimate, as
`Example.integral_own_decision` shows.

```lean
Telescopic.integral_ite_crossFitEstimate.{u_1, u_2, u_3, u_4, u_5} {I : Type u_1} {J : Type u_2} {K : Type u_3}
  {Ω : Type u_4} [Fintype K] {fold : I → J} {b : (c : J) → ({ s // fold s ≠ c } → ℝ × (K → ℝ)) → K → ℝ}
  [MeasurableSpace Ω] {μ : MeasureTheory.Measure Ω} {X : I → Ω → ℝ × (K → ℝ)} [Fintype I] [Nonempty I]
  (hX : ProbabilityTheory.iIndepFun X μ) (hXi : ∀ (r : I), MeasureTheory.Integrable (X r) μ)
  (hb : ∀ (c : J), Measurable (b c)) (hbi : ∀ (c : J), MeasureTheory.Integrable (fun ω => b c fun s => X (↑s) ω) μ)
  {α : ℝ} (hα : ∀ (r : I), ∫ (ω : Ω), (X r ω).1 ∂μ = α) (hz : ∀ (r : I), ∫ (ω : Ω), (X r ω).2 ∂μ = (0 : K → ℝ))
  {D : Type u_5} [MeasurableSpace D] {d : Ω → D} (hd : Measurable d)
  (hdX : ProbabilityTheory.IndepFun d (fun ω r => X r ω) μ) {A : Set D} (hA : MeasurableSet A)
  [DecidablePred fun x => x ∈ A] :
  ∫ (ω : Ω),
      if d ω ∈ A then Telescopic.crossFitEstimate fold b fun s => X s ω
      else Telescopic.plainEstimate fun s => X s ω ∂μ =
    α
```

Rests on: `Telescopic.crossFitEstimate`, `Telescopic.adjusted`, `Telescopic.plainEstimate`

### `Telescopic.integral_of_pilot`
<!-- Telescopic.integral_of_pilot | 145041662 | 11391970415819971300 -->

**A choice made in a pilot.** The pilot has the outcome `d`, drawn from `ν`, and the run has
the law `κ d`, which can depend on `d` through tuned settings. Let `T d` be the estimate used after
the outcome `d`. If `T` is integrable over pilot and run, and its mean over the run is `α` for
almost every outcome of the pilot, then its mean over pilot and run is `α`. So a pilot may choose
between the plain and the adjusted estimate when both are unbiased for the settings that it
chose.

```lean
Telescopic.integral_of_pilot.{u_4, u_5} {Ω : Type u_4} [MeasurableSpace Ω] {D : Type u_5} [MeasurableSpace D]
  {ν : MeasureTheory.Measure D} [MeasureTheory.IsProbabilityMeasure ν] {κ : ProbabilityTheory.Kernel D Ω}
  [ProbabilityTheory.IsMarkovKernel κ] {T : D → Ω → ℝ} {α : ℝ}
  (hT : MeasureTheory.Integrable (fun p => T p.1 p.2) (ν.compProd κ)) (h : ∀ᵐ (d : D) ∂ν, ∫ (ω : Ω), T d ω ∂κ d = α) :
  ∫ (p : D × Ω), T p.1 p.2 ∂ν.compProd κ = α
```

## Telescopic.Control.LeastSquares

### `Telescopic.flooredSolve`
<!-- Telescopic.flooredSolve | 2956757993194668569 | 5618780919046506704 -->

The coefficients that a pseudo-inverse with the cutoff `c` gives for the values `y`, when the
design is `∑ i, s_i u_i v_iᵀ`: the sum over the `i` with `s_i > c` of `(⟪u_i, y⟫ / s_i) v_i`.

```lean
Telescopic.flooredSolve.{u_1, u_2, u_3} {K : Type u_1} {V : Type u_2} {U : Type u_3} [Fintype K] [NormedAddCommGroup V]
  [InnerProductSpace ℝ V] [NormedAddCommGroup U] [InnerProductSpace ℝ U] (u : K → U) (s : K → ℝ) (v : K → V) (c : ℝ)
  (y : U) : V :=
  ∑ i, (if c < s i then (s i)⁻¹ * inner ℝ (u i) y else (0 : ℝ)) • v i
```

### `Telescopic.norm_flooredSolve_le`
<!-- Telescopic.norm_flooredSolve_le | 9495068912766197742 | 14923624721930387550 -->

For orthonormal `u_i` and orthonormal `v_i` and a cutoff `c > 0`, the coefficients have a norm
of at most `‖y‖ / c`.

```lean
Telescopic.norm_flooredSolve_le.{u_1, u_2, u_3} {K : Type u_1} {V : Type u_2} {U : Type u_3} [Fintype K]
  [NormedAddCommGroup V] [InnerProductSpace ℝ V] [NormedAddCommGroup U] [InnerProductSpace ℝ U] {u : K → U}
  (hu : Orthonormal ℝ u) {v : K → V} (hv : Orthonormal ℝ v) (s : K → ℝ) {c : ℝ} (hc : (0 : ℝ) < c) (y : U) :
  ‖Telescopic.flooredSolve u s v c y‖ ≤ c⁻¹ * ‖y‖
```

Rests on: `Telescopic.flooredSolve`

### `Telescopic.norm_le_of_singular`
<!-- Telescopic.norm_le_of_singular | 2419385841 | 15566685556689656155 -->

A matrix `∑ i, s_i u_i v_iᵀ` with orthonormal `u_i`, orthonormal `v_i` and `|s_i| ≤ m` for all
`i` increases a norm by at most the factor `m`.

```lean
Telescopic.norm_le_of_singular.{u_1, u_2, u_3} {K : Type u_1} {V : Type u_2} {U : Type u_3} [Fintype K]
  [NormedAddCommGroup V] [InnerProductSpace ℝ V] [NormedAddCommGroup U] [InnerProductSpace ℝ U] {u : K → U}
  (hu : Orthonormal ℝ u) {v : K → V} (hv : Orthonormal ℝ v) {s : K → ℝ} {m : ℝ} (hm : (0 : ℝ) ≤ m)
  (hs : ∀ (i : K), |s i| ≤ m) {w : V} : ‖∑ i, (s i * inner ℝ (v i) w) • u i‖ ≤ m * ‖w‖
```

### `Telescopic.abs_flooredSolve_le`
<!-- Telescopic.abs_flooredSolve_le | 15785080235966130119 | 6803950173033225022 -->

**The weights are bounded by the values.** The design has a row for each training replicate
`n`, with a 1 in the column `none` and `z n j` in the column `some j`. Let `∑ i, s_i u_i v_iᵀ` be a
singular value decomposition of it, with orthonormal `u_i` and `v_i` and `|s_i| ≤ m`, and let the
cutoff be `ε m` for some `ε > 0`. Then the coefficient of each column of `z` is at most `1 / ε`
times `∑ n, |y n|`. The bound does not depend on `z`. The column of ones makes the largest singular
value at least 1, so the cutoff is at least `ε`.

```lean
Telescopic.abs_flooredSolve_le.{u_1, u_4, u_5} {K : Type u_1} [Fintype K] {N : Type u_4} {Q : Type u_5} [Fintype N]
  [Fintype Q] [Nonempty N] {z : N → Q → ℝ} {u : K → EuclideanSpace ℝ N} (hu : Orthonormal ℝ u)
  {v : K → EuclideanSpace ℝ (Option Q)} (hv : Orthonormal ℝ v) {s : K → ℝ} {m ε : ℝ} (hs : ∀ (i : K), |s i| ≤ m)
  (hε : (0 : ℝ) < ε) (hsvd : ∀ (n : N) (j : Option Q), j.elim (1 : ℝ) (z n) = ∑ i, s i * (u i).ofLp n * (v i).ofLp j)
  (y : EuclideanSpace ℝ N) (k : Q) : |(Telescopic.flooredSolve u s v (ε * m) y).ofLp (some k)| ≤ ε⁻¹ * ∑ n, |y.ofLp n|
```

Rests on: `Telescopic.flooredSolve`

## Telescopic.Control.PseudoInverse

### `Telescopic.IsSvd`
<!-- Telescopic.IsSvd | 13634569497898358510 | 9649701249548669392 -->

A singular value decomposition of the design with a row for each training replicate `n`, a 1 in
the column `none` and `z n j` in the column `some j`. The design is `∑ i, s_i u_i v_iᵀ` with
orthonormal `u_i`, orthonormal `v_i` and `s_i ≥ 0`, and `m` is the largest of the `s_i`.

```lean
Telescopic.IsSvd.{u_1, u_2, u_3} {N : Type u_1} {Q : Type u_2} {K : Type u_3} [Fintype N] [Fintype Q] [Fintype K]
  (z : N → Q → ℝ) (u : K → EuclideanSpace ℝ N) (s : K → ℝ) (v : K → EuclideanSpace ℝ (Option Q)) (m : ℝ) : Prop
Telescopic.IsSvd.mk.{u_1, u_2, u_3} {N : Type u_1} {Q : Type u_2} {K : Type u_3} [Fintype N] [Fintype Q] [Fintype K]
  {z : N → Q → ℝ} {u : K → EuclideanSpace ℝ N} {s : K → ℝ} {v : K → EuclideanSpace ℝ (Option Q)} {m : ℝ}
  (left : Orthonormal ℝ u) (right : Orthonormal ℝ v) (nonneg : ∀ (i : K), (0 : ℝ) ≤ s i) (le : ∀ (i : K), s i ≤ m)
  (max : ∃ i, s i = m)
  (entry : ∀ (n : N) (j : Option Q), j.elim (1 : ℝ) (z n) = ∑ i, s i * (u i).ofLp n * (v i).ofLp j) :
  Telescopic.IsSvd z u s v m
```

### `Telescopic.unitMap`
<!-- Telescopic.unitMap | 5424580227931857546 | 12819689175446472222 -->

The matrix with a 1 at the row `n` and the column `j` and 0 elsewhere, as a linear map.

```lean
Telescopic.unitMap.{u_1, u_2} {N : Type u_1} {Q : Type u_2} [Fintype N] [DecidableEq N] (n : N) (j : Option Q) :
  EuclideanSpace ℝ (Option Q) →L[ℝ] EuclideanSpace ℝ N :=
  ContinuousLinearMap.smulRight (EuclideanSpace.proj j) (EuclideanSpace.single n (1 : ℝ))
```

### `Telescopic.designMap`
<!-- Telescopic.designMap | 7928929939623782065 | 4324892408787114867 -->

The design as a linear map of the coefficients. It has a row for each training replicate `n`,
with a 1 in the column `none` and `z n j` in the column `some j`.

```lean
Telescopic.designMap.{u_1, u_2} {N : Type u_1} {Q : Type u_2} [Fintype N] [Fintype Q] [DecidableEq N] (z : N → Q → ℝ) :
  EuclideanSpace ℝ (Option Q) →L[ℝ] EuclideanSpace ℝ N :=
  ∑ n, ∑ j, j.elim (1 : ℝ) (z n) • Telescopic.unitMap n j
```

Rests on: `Telescopic.unitMap`

### `Telescopic.polySolve`
<!-- Telescopic.polySolve | 4935064630674357332 | 8775556356667860726 -->

An approximation to the least-squares coefficients, for a polynomial `p`. With the scale `c`,
the design `A` as a matrix and the values `y` it is `c p(c AᵀA) Aᵀ y`.

```lean
Telescopic.polySolve.{u_1, u_2} {N : Type u_1} {Q : Type u_2} [Fintype N] [Fintype Q] [DecidableEq N] (p : Polynomial ℝ)
  (a : ℝ × (N → Q → ℝ) × EuclideanSpace ℝ N) : EuclideanSpace ℝ (Option Q) :=
  a.1 •
  ((Polynomial.aeval (a.1 • ContinuousLinearMap.adjoint (Telescopic.designMap a.2.1) ∘SL Telescopic.designMap a.2.1)) p)
    ((ContinuousLinearMap.adjoint (Telescopic.designMap a.2.1)) a.2.2)
```

Rests on: `Telescopic.designMap`, `Telescopic.unitMap`

### `Telescopic.IsSvd.flooredSolve_eq`
<!-- Telescopic.IsSvd.flooredSolve_eq | 15207425618104147769 | 2016065756661676745 -->

**The solution does not depend on the decomposition.** Two singular value decompositions of the
same design give the same coefficients for all values `y`, with the cutoff `ε > 0` times the largest
singular value.

```lean
Telescopic.IsSvd.flooredSolve_eq.{u_1, u_2, u_3, u_4} {N : Type u_1} {Q : Type u_2} {K : Type u_3} [Fintype N]
  [Fintype Q] [Fintype K] {K' : Type u_4} [Fintype K'] {z : N → Q → ℝ} {u : K → EuclideanSpace ℝ N} {s : K → ℝ}
  {v : K → EuclideanSpace ℝ (Option Q)} {m : ℝ} {u' : K' → EuclideanSpace ℝ N} {s' : K' → ℝ}
  {v' : K' → EuclideanSpace ℝ (Option Q)} {m' : ℝ} (h : Telescopic.IsSvd z u s v m)
  (h' : Telescopic.IsSvd z u' s' v' m') {ε : ℝ} (hε : (0 : ℝ) < ε) (y : EuclideanSpace ℝ N) :
  Telescopic.flooredSolve u s v (ε * m) y = Telescopic.flooredSolve u' s' v' (ε * m') y
```

Rests on: `Telescopic.IsSvd`, `Telescopic.flooredSolve`

### `Telescopic.measurable_flooredSolve`
<!-- Telescopic.measurable_flooredSolve | 16340080075292217018 | 15514127783372848830 -->

**Least squares through a pseudo-inverse is measurable.** The design `z` and the values `y`
depend measurably on `x`. For every `x` take any singular value decomposition of the design, which
may be chosen without any regularity in `x`. Let `ε > 0`, and let the cutoff be `ε` times the
largest singular value. Then the coefficients `flooredSolve` are a measurable function of `x`.

Proof: with `A` the design as a matrix, the coefficients are the limit of `p_n(AᵀA / m²) Aᵀ y / m²`
for polynomials `p_n`, and each of these is continuous in `A`, `y` and `1 / m²`.

```lean
Telescopic.measurable_flooredSolve.{u_1, u_2, u_4, u_5} {N : Type u_1} {Q : Type u_2} [Fintype N] [Fintype Q]
  {X : Type u_4} [MeasurableSpace X] {z : X → N → Q → ℝ} (hz : Measurable z) {y : X → EuclideanSpace ℝ N}
  (hy : Measurable y) {κ : X → Type u_5} [(x : X) → Fintype (κ x)] {u : (x : X) → κ x → EuclideanSpace ℝ N}
  {s : (x : X) → κ x → ℝ} {v : (x : X) → κ x → EuclideanSpace ℝ (Option Q)} {m : X → ℝ}
  (h : ∀ (x : X), Telescopic.IsSvd (z x) (u x) (s x) (v x) (m x)) {ε : ℝ} (hε : (0 : ℝ) < ε) :
  Measurable fun x => Telescopic.flooredSolve (u x) (s x) (v x) (ε * m x) (y x)
```

Rests on: `Telescopic.IsSvd`, `Telescopic.flooredSolve`

### `Telescopic.exists_isSvd`
<!-- Telescopic.exists_isSvd | 7907399948618774134 | 8941856356773728847 -->

**A singular value decomposition exists** for the design of every nonempty set of training
rows. The number of its terms is the rank of the design, which depends on the rows.

```lean
Telescopic.exists_isSvd.{u_1, u_2} {N : Type u_1} {Q : Type u_2} [Fintype N] [Fintype Q] [Nonempty N] (z : N → Q → ℝ) :
  ∃ k x u s v m, Telescopic.IsSvd z u s v m
```

Rests on: `Telescopic.IsSvd`

## Telescopic.Control.Rule

### `Telescopic.IsCutoffSolve`
<!-- Telescopic.IsCutoffSolve | 2185709640261596954 | 387869915196927092 -->

The function `solve` takes a design `z` and values `y` to the least-squares coefficients of `y`
on `(1, z)` through a pseudo-inverse with the relative cutoff `ε`. For every design there is a
singular value decomposition from which `solve` computes them for all `y` by `flooredSolve`, with
the cutoff `ε` times the largest singular value. Nothing is said about which decomposition
`solve` takes.

```lean
Telescopic.IsCutoffSolve.{u_1, u_2} {N : Type u_1} {K : Type u_2} [Fintype N] [Fintype K] (ε : ℝ)
  (solve : (N → K → ℝ) → (N → ℝ) → Option K → ℝ) : Prop :=
  ∀ (z : N → K → ℝ),
  ∃ k x u s v m,
    Telescopic.IsSvd z u s v m ∧
      ∀ (y : N → ℝ) (j : Option K),
        solve z y j = (Telescopic.flooredSolve u s v (ε * m) (WithLp.toLp (2 : ENNReal) y)).ofLp j
```

Rests on: `Telescopic.IsSvd`, `Telescopic.flooredSolve`

### `Telescopic.exists_isCutoffSolve`
<!-- Telescopic.exists_isCutoffSolve | 15567317085178154440 | 16555972100622961824 -->

Such a function exists for every nonempty set of training rows.

```lean
Telescopic.exists_isCutoffSolve.{u_1, u_2} {N : Type u_1} {K : Type u_2} [Fintype N] [Fintype K] [Nonempty N] (ε : ℝ) :
  ∃ solve, Telescopic.IsCutoffSolve ε solve
```

Rests on: `Telescopic.IsCutoffSolve`, `Telescopic.IsSvd`, `Telescopic.flooredSolve`

### `Telescopic.mean`
<!-- Telescopic.mean | 15985835816139016373 | 5958334064608144943 -->

The mean of the values.

```lean
Telescopic.mean.{u_1} {N : Type u_1} [Fintype N] (a : N → ℝ) : ℝ :=
  (∑ n, a n) / ↑(Fintype.card N)
```

### `Telescopic.spread`
<!-- Telescopic.spread | 5887395016671179643 | 10654891482829190317 -->

The sum of the squared deviations from the mean.

```lean
Telescopic.spread.{u_1} {N : Type u_1} [Fintype N] (a : N → ℝ) : ℝ :=
  ∑ n, (a n - Telescopic.mean a) ^ (2 : ℕ)
```

Rests on: `Telescopic.mean`

### `Telescopic.FarFromZero`
<!-- Telescopic.FarFromZero | 9727604994660168114 | 7292830470636751489 -->

**Test 1.** The mean of the values differs from 0 by more than `t` times its standard error,
`√(spread / (n - 1)) / √n` for `n` values.

```lean
Telescopic.FarFromZero.{u_1} {N : Type u_1} [Fintype N] (t : ℝ) (a : N → ℝ) : Prop :=
  t * (√(Telescopic.spread a / (↑(Fintype.card N) - (1 : ℝ))) / √↑(Fintype.card N)) < |Telescopic.mean a|
```

Rests on: `Telescopic.spread`, `Telescopic.mean`

### `Telescopic.HeavyTail`
<!-- Telescopic.HeavyTail | 8241356121348804170 | 14565467874691369974 -->

**Test 2.** One value holds more than half of the spread, and the spread exceeds the allowance
`n (ρ |a_n|)²` for rounding at every value. The code takes `ρ` as 8 times the spacing of floating
point numbers at 1.

```lean
Telescopic.HeavyTail.{u_1} {N : Type u_1} [Fintype N] (ρ : ℝ) (a : N → ℝ) : Prop :=
  (∀ (n : N), ↑(Fintype.card N) * (ρ * |a n|) ^ (2 : ℕ) < Telescopic.spread a) ∧
  ∃ n, Telescopic.spread a / (2 : ℝ) < (a n - Telescopic.mean a) ^ (2 : ℕ)
```

Rests on: `Telescopic.spread`, `Telescopic.mean`

### `Telescopic.leverage`
<!-- Telescopic.leverage | 7792847481857911240 | 7857817173751681402 -->

The leverage of the row `n`: the diagonal entry of the design times its pseudo-inverse, whose
column `n` is the solution for the values that are 1 at `n` and 0 elsewhere.

```lean
Telescopic.leverage.{u_1, u_2} {N : Type u_1} {K : Type u_2} [Fintype K] [DecidableEq N]
  (solve : (N → K → ℝ) → (N → ℝ) → Option K → ℝ) (z : N → K → ℝ) (n : N) : ℝ :=
  ∑ j, j.elim (1 : ℝ) (z n) * solve z (Pi.single n (1 : ℝ)) j
```

### `Telescopic.looResidual`
<!-- Telescopic.looResidual | 12804952629981748512 | 11759325261708815525 -->

The leave-one-out residual of the row `n`: the residual divided by 1 minus the leverage.

```lean
Telescopic.looResidual.{u_1, u_2} {N : Type u_1} {K : Type u_2} [Fintype K] [DecidableEq N]
  (solve : (N → K → ℝ) → (N → ℝ) → Option K → ℝ) (z : N → K → ℝ) (y : N → ℝ) (n : N) : ℝ :=
  (y n - ∑ j, j.elim (1 : ℝ) (z n) * solve z y j) / ((1 : ℝ) - Telescopic.leverage solve z n)
```

Rests on: `Telescopic.leverage`

### `Telescopic.codeWeights`
<!-- Telescopic.codeWeights | 12521736232092424072 | 15385590194973536228 -->

**The weights of the code** for the training rows `x n = (a_n, z_n)`. They are the coefficients
of `z` from `solve`, or 0 in each of these cases:

1. a column of `z` is far from 0 in the mean (`FarFromZero t`),
2. a column of `z` has a heavy tail (`HeavyTail ρ`),
3. a leverage exceeds `1 - η`, or
4. the mean square of the leave-one-out residuals is not below that of the mean alone, which is
   `spread a / n (n / (n - 1))²`.

```lean
Telescopic.codeWeights.{u_1, u_2} {N : Type u_1} {K : Type u_2} [Fintype N] [Fintype K] [DecidableEq N]
  (solve : (N → K → ℝ) → (N → ℝ) → Option K → ℝ) (t ρ η : ℝ) (x : N → ℝ × (K → ℝ)) (k : K) : ℝ :=
  if
    (∃ j, Telescopic.FarFromZero t fun n => (x n).2 j) ∨
      (∃ j, Telescopic.HeavyTail ρ fun n => (x n).2 j) ∨
        (∃ n, (1 : ℝ) - η < Telescopic.leverage solve (fun n => (x n).2) n) ∨
          (Telescopic.spread fun n => (x n).1) / ↑(Fintype.card N) *
              (↑(Fintype.card N) / (↑(Fintype.card N) - (1 : ℝ))) ^ (2 : ℕ) ≤
            Telescopic.mean fun n => Telescopic.looResidual solve (fun n => (x n).2) (fun n => (x n).1) n ^ (2 : ℕ) then
  (0 : ℝ)
else solve (fun n => (x n).2) (fun n => (x n).1) (some k)
```

Rests on: `Telescopic.FarFromZero`, `Telescopic.spread`, `Telescopic.mean`, `Telescopic.HeavyTail`, `Telescopic.leverage`, `Telescopic.looResidual`

### `Telescopic.measurable_and_abs_codeWeights_le`
<!-- Telescopic.measurable_and_abs_codeWeights_le | 10008723643130308786 | 14169013724596987031 -->

**The rule of the code meets the conditions of `crossFitEstimate_unbiased`.** Let `solve`
compute least squares through a pseudo-inverse with a relative cutoff `ε > 0`. Then for all values
of the constants `t`, `ρ` and `η` the weights are a measurable function of the training rows, and
each is at most `1 / ε` times the sum of the `|a_n|`.

```lean
Telescopic.measurable_and_abs_codeWeights_le.{u_1, u_2} {N : Type u_1} {K : Type u_2} [Fintype N] [Fintype K] {ε : ℝ}
  {solve : (N → K → ℝ) → (N → ℝ) → Option K → ℝ} [DecidableEq N] (hs : Telescopic.IsCutoffSolve ε solve)
  (hε : (0 : ℝ) < ε) (t ρ η : ℝ) :
  Measurable (Telescopic.codeWeights solve t ρ η) ∧
    ∀ (x : N → ℝ × (K → ℝ)) (k : K), |Telescopic.codeWeights solve t ρ η x k| ≤ ε⁻¹ * ∑ n, |(x n).1|
```

Rests on: `Telescopic.IsCutoffSolve`, `Telescopic.IsSvd`, `Telescopic.flooredSolve`, `Telescopic.codeWeights`, `Telescopic.FarFromZero`, `Telescopic.spread`, `Telescopic.mean`, `Telescopic.HeavyTail`, `Telescopic.leverage`, `Telescopic.looResidual`

## Telescopic.Control.Estimate

### `Telescopic.IsReplicate.comp_measurePreserving`
<!-- Telescopic.IsReplicate.comp_measurePreserving | 16309646954382067397 | 9071138730333225644 -->

A replicate stays one when its probability space is replaced by a larger one, such as the space
of several replicates: `W t (φ ω)` is a replicate if `W t ω` is and `φ` preserves the measure.

```lean
Telescopic.IsReplicate.comp_measurePreserving.{u_1, u_2, u_3} {E : Type u_1} {Ω : Type u_2} {Ω' : Type u_3}
  [MeasurableSpace E] [MeasurableEq E] [MeasurableSpace Ω] [MeasurableSpace Ω'] {P : ProbabilityTheory.Kernel E E}
  {Q : ProbabilityTheory.Kernel (E × E) (E × E)} {π₀ : MeasureTheory.Measure E} {L : ℕ} {μ : MeasureTheory.Measure Ω}
  {μ' : MeasureTheory.Measure Ω'} {W : ℕ → Ω → E × E} (hW : Telescopic.IsReplicate P Q π₀ L μ W) {φ : Ω' → Ω}
  (hφ : MeasureTheory.MeasurePreserving φ μ' μ) : Telescopic.IsReplicate P Q π₀ L μ' fun t ω => W t (φ ω)
```

Rests on: `Telescopic.IsReplicate`, `Telescopic.laneStep`

### `Telescopic.replicateRow`
<!-- Telescopic.replicateRow | 17459853649338216360 | 13161807789122542563 -->

The row `(a_r, z_r)` of a replicate: its estimate of `h` and its estimates of the Stein terms
for the reported gradient `G`, from the same pair of chains.

```lean
Telescopic.replicateRow.{u_1, u_4} {ι : Type u_1} {Ω : Type u_4} (S : Finset ℕ) (L : ℕ)
  (W : ℕ → Ω → EuclideanSpace ℝ ι × EuclideanSpace ℝ ι) (h : EuclideanSpace ℝ ι → ℝ)
  (G : EuclideanSpace ℝ ι → EuclideanSpace ℝ ι) (ω : Ω) : ℝ × (ι ⊕ ι → ℝ) :=
  (Telescopic.replicateEstimate S L W h ω, Telescopic.replicateEstimate S L W (Telescopic.steinTerms G) ω)
```

Rests on: `Telescopic.replicateEstimate`, `Telescopic.estimate`, `Telescopic.lagCount`, `Telescopic.lagDiff`, `Telescopic.meetingTime`, `Telescopic.pathX`, `Telescopic.pathY`, `Telescopic.steinTerms`

### `Telescopic.integrable_and_integral_replicateRow`
<!-- Telescopic.integrable_and_integral_replicateRow | 12693896557151371681 | 1217560372992812211 -->

**The row of one replicate.** Let the coupling `Q` move each chain by `P`, let the law of the
chain converge to the normalized density `f` in total variation, and let the lag be `L ≥ 1`. Let `h`
and the Stein terms have `p > 1` moments under the target, and `p`-norms under the law of the chain
that are at most a finite `M` at every time. Let the sum over `t` of `ℙ(τ > t) ^ (1 - 1 / p)` be
finite, where `τ` is the meeting time of the replicate. Let `f` be integrable and nonnegative almost
everywhere, and let `f G_j` be its weak derivative along every coordinate `j`. Then the row of the
replicate is integrable, `a_r` has the mean of `h` under the target, and `z_r` has the mean 0. The
start can be a point, and the two initial states may depend on each other.

```lean
Telescopic.integrable_and_integral_replicateRow.{u_1, u_4} {ι : Type u_1} {Ω : Type u_4} [Fintype ι] [MeasurableSpace Ω]
  {f : EuclideanSpace ℝ ι → ℝ} {G : EuclideanSpace ℝ ι → EuclideanSpace ℝ ι}
  {π₀ : MeasureTheory.Measure (EuclideanSpace ℝ ι)} [MeasureTheory.IsProbabilityMeasure π₀]
  [MeasureTheory.IsProbabilityMeasure (Telescopic.realDensity f)] {L : ℕ} {μ : MeasureTheory.Measure Ω} [DecidableEq ι]
  {P : ProbabilityTheory.Kernel (EuclideanSpace ℝ ι) (EuclideanSpace ℝ ι)} [ProbabilityTheory.IsMarkovKernel P]
  {Q : ProbabilityTheory.Kernel (EuclideanSpace ℝ ι × EuclideanSpace ℝ ι) (EuclideanSpace ℝ ι × EuclideanSpace ℝ ι)}
  [ProbabilityTheory.IsMarkovKernel Q] (hQ : Telescopic.IsCoupling P Q)
  {W : ℕ → Ω → EuclideanSpace ℝ ι × EuclideanSpace ℝ ι} (hW : Telescopic.IsReplicate P Q π₀ L μ W)
  (hlim :
    Filter.Tendsto (fun t => Telescopic.variation (Telescopic.chainLaw π₀ P t) (Telescopic.realDensity f)) Filter.atTop
      (nhds (0 : ENNReal)))
  (hL : (1 : ℕ) ≤ L) {S : Finset ℕ} (hS : S.Nonempty) (hf : MeasureTheory.Integrable f MeasureTheory.volume)
  (hf0 : ∀ᵐ (u : EuclideanSpace ℝ ι), (0 : ℝ) ≤ f u)
  (hD : ∀ (j : ι), Telescopic.IsWeakDeriv f (fun u => f u * (G u).ofLp j) (EuclideanSpace.single j (1 : ℝ)))
  {h : EuclideanSpace ℝ ι → ℝ} {p : ENNReal} (hp : (1 : ENNReal) < p)
  (hh : MeasureTheory.MemLp h p (Telescopic.realDensity f))
  (hz : MeasureTheory.MemLp (Telescopic.steinTerms G) p (Telescopic.realDensity f)) {M : ENNReal} (hM : M ≠ ⊤)
  (hhM : ∀ (t : ℕ), MeasureTheory.eLpNorm h p (Telescopic.chainLaw π₀ P t) ≤ M)
  (hzM : ∀ (t : ℕ), MeasureTheory.eLpNorm (Telescopic.steinTerms G) p (Telescopic.chainLaw π₀ P t) ≤ M)
  (htail : ∑' (t : ℕ), μ {ω | ↑t < Telescopic.meetingTime L W ω} ^ ((1 : ℝ) - (1 : ℝ) / p.toReal) ≠ ⊤) :
  MeasureTheory.Integrable (Telescopic.replicateRow S L W h G) μ ∧
    ∫ (ω : Ω), (Telescopic.replicateRow S L W h G ω).1 ∂μ = ∫ (u : EuclideanSpace ℝ ι), h u ∂Telescopic.realDensity f ∧
      ∫ (ω : Ω), (Telescopic.replicateRow S L W h G ω).2 ∂μ = (0 : ι ⊕ ι → ℝ)
```

Rests on: `Telescopic.realDensity`, `Telescopic.IsCoupling`, `Telescopic.IsReplicate`, `Telescopic.laneStep`, `Telescopic.variation`, `Telescopic.chainLaw`, `Telescopic.IsWeakDeriv`, `Telescopic.steinTerms`, `Telescopic.meetingTime`, `Telescopic.replicateRow`, `Telescopic.replicateEstimate`, `Telescopic.estimate`, `Telescopic.lagCount`, `Telescopic.lagDiff`, `Telescopic.pathX`, `Telescopic.pathY`

### `Telescopic.crossFitEstimate_unbiased`
<!-- Telescopic.crossFitEstimate_unbiased | 5740271167450660972 | 16630340877137814667 -->

**The adjusted estimate is unbiased.** Let every replicate meet the conditions of
`integrable_and_integral_replicateRow`, and let the rows of the replicates be independent. Take any
partition into folds that is fixed before the run, and any rule for the weights of a fold that is a
measurable function of the rows of the other folds, with `|b_k| ≤ C ∑ s, |a_s|` over these rows.
Then the adjusted estimate is integrable and its mean is the mean of `h` under the target. The rule
of the code meets both conditions (`Rule.lean`).

```lean
Telescopic.crossFitEstimate_unbiased.{u_1, u_2, u_3, u_4} {ι : Type u_1} {I : Type u_2} {J : Type u_3} {Ω : Type u_4}
  [Fintype ι] [Fintype I] [Nonempty I] [DecidableEq J] [MeasurableSpace Ω] {f : EuclideanSpace ℝ ι → ℝ}
  {G : EuclideanSpace ℝ ι → EuclideanSpace ℝ ι} {π₀ : MeasureTheory.Measure (EuclideanSpace ℝ ι)}
  [MeasureTheory.IsProbabilityMeasure π₀] [MeasureTheory.IsProbabilityMeasure (Telescopic.realDensity f)] {L : ℕ}
  {μ : MeasureTheory.Measure Ω} {W : I → ℕ → Ω → EuclideanSpace ℝ ι × EuclideanSpace ℝ ι} [DecidableEq ι]
  {P : ProbabilityTheory.Kernel (EuclideanSpace ℝ ι) (EuclideanSpace ℝ ι)} [ProbabilityTheory.IsMarkovKernel P]
  {Q : ProbabilityTheory.Kernel (EuclideanSpace ℝ ι × EuclideanSpace ℝ ι) (EuclideanSpace ℝ ι × EuclideanSpace ℝ ι)}
  [ProbabilityTheory.IsMarkovKernel Q] (hQ : Telescopic.IsCoupling P Q)
  (hW : ∀ (r : I), Telescopic.IsReplicate P Q π₀ L μ (W r))
  (hlim :
    Filter.Tendsto (fun t => Telescopic.variation (Telescopic.chainLaw π₀ P t) (Telescopic.realDensity f)) Filter.atTop
      (nhds (0 : ENNReal)))
  (hL : (1 : ℕ) ≤ L) {S : Finset ℕ} (hS : S.Nonempty) (hf : MeasureTheory.Integrable f MeasureTheory.volume)
  (hf0 : ∀ᵐ (u : EuclideanSpace ℝ ι), (0 : ℝ) ≤ f u)
  (hD : ∀ (j : ι), Telescopic.IsWeakDeriv f (fun u => f u * (G u).ofLp j) (EuclideanSpace.single j (1 : ℝ)))
  {h : EuclideanSpace ℝ ι → ℝ} {p : ENNReal} (hp : (1 : ENNReal) < p)
  (hh : MeasureTheory.MemLp h p (Telescopic.realDensity f))
  (hz : MeasureTheory.MemLp (Telescopic.steinTerms G) p (Telescopic.realDensity f)) {M : ENNReal} (hM : M ≠ ⊤)
  (hhM : ∀ (t : ℕ), MeasureTheory.eLpNorm h p (Telescopic.chainLaw π₀ P t) ≤ M)
  (hzM : ∀ (t : ℕ), MeasureTheory.eLpNorm (Telescopic.steinTerms G) p (Telescopic.chainLaw π₀ P t) ≤ M)
  (htail : ∀ (r : I), ∑' (t : ℕ), μ {ω | ↑t < Telescopic.meetingTime L (W r) ω} ^ ((1 : ℝ) - (1 : ℝ) / p.toReal) ≠ ⊤)
  (hrows : ProbabilityTheory.iIndepFun (fun r => Telescopic.replicateRow S L (W r) h G) μ) {fold : I → J}
  {b : (c : J) → ({ s // fold s ≠ c } → ℝ × (ι ⊕ ι → ℝ)) → ι ⊕ ι → ℝ} (hb : ∀ (c : J), Measurable (b c)) {C : ℝ}
  (hC : ∀ (c : J) (x : { s // fold s ≠ c } → ℝ × (ι ⊕ ι → ℝ)) (k : ι ⊕ ι), |b c x k| ≤ C * ∑ s, |(x s).1|) :
  MeasureTheory.Integrable
      (fun ω => Telescopic.crossFitEstimate fold b fun r => Telescopic.replicateRow S L (W r) h G ω) μ ∧
    ∫ (ω : Ω), Telescopic.crossFitEstimate fold b fun r => Telescopic.replicateRow S L (W r) h G ω ∂μ =
      ∫ (u : EuclideanSpace ℝ ι), h u ∂Telescopic.realDensity f
```

Rests on: `Telescopic.realDensity`, `Telescopic.IsCoupling`, `Telescopic.IsReplicate`, `Telescopic.laneStep`, `Telescopic.variation`, `Telescopic.chainLaw`, `Telescopic.IsWeakDeriv`, `Telescopic.steinTerms`, `Telescopic.meetingTime`, `Telescopic.replicateRow`, `Telescopic.replicateEstimate`, `Telescopic.estimate`, `Telescopic.lagCount`, `Telescopic.lagDiff`, `Telescopic.pathX`, `Telescopic.pathY`, `Telescopic.crossFitEstimate`, `Telescopic.adjusted`

### `Telescopic.integrable_and_integral_replicateRow_of_start`
<!-- Telescopic.integrable_and_integral_replicateRow_of_start | 6456702668378681728 | 12339549340922353220 -->

**The row of one replicate, with conditions on the target.** Let `P` leave the normalized
density `f` invariant and let `Q` couple it. Let the two chains start independently from `π₀`, which
satisfies the bound of Hölder's inequality with exponent `s ≥ 1` and a finite constant `B`
(`HolderBound`), with a lag `L ≥ 1`. At `s = 1` the start is at most `B` times the target. For `s >
1` it is enough that its density with respect to the target has a finite moment of order `s / (s -
1)`, as for a start that is somewhat wider than the target. Let `h` and the Stein terms have moments
of order `p s` under the target, with `p > 1`. Let the sum over `t` of `ℙ(τ' > t) ^ ((1 - 1 / p) /
s)` be finite, where `τ'` is the time at which two chains started independently from the target and
coupled without a lag meet. The conditions on `f` and `G` are those of
`integrable_and_integral_replicateRow`. Then the row of the replicate is integrable, `a_r` has the
mean of `h` under the target, and `z_r` has the mean 0.

```lean
Telescopic.integrable_and_integral_replicateRow_of_start.{u_1, u_4, u_5} {ι : Type u_1} {Ω : Type u_4} {Ω' : Type u_5}
  [Fintype ι] [MeasurableSpace Ω] [MeasurableSpace Ω'] {f : EuclideanSpace ℝ ι → ℝ}
  {G : EuclideanSpace ℝ ι → EuclideanSpace ℝ ι} {π₀ : MeasureTheory.Measure (EuclideanSpace ℝ ι)}
  [MeasureTheory.IsProbabilityMeasure π₀] [MeasureTheory.IsProbabilityMeasure (Telescopic.realDensity f)] {L : ℕ}
  {μ : MeasureTheory.Measure Ω} {μ' : MeasureTheory.Measure Ω'} {W' : ℕ → Ω' → EuclideanSpace ℝ ι × EuclideanSpace ℝ ι}
  [DecidableEq ι] {P : ProbabilityTheory.Kernel (EuclideanSpace ℝ ι) (EuclideanSpace ℝ ι)}
  [ProbabilityTheory.IsMarkovKernel P]
  {Q : ProbabilityTheory.Kernel (EuclideanSpace ℝ ι × EuclideanSpace ℝ ι) (EuclideanSpace ℝ ι × EuclideanSpace ℝ ι)}
  (hP : P.Invariant (Telescopic.realDensity f)) (hQ : Telescopic.Couples P Q)
  {W : ℕ → Ω → EuclideanSpace ℝ ι × EuclideanSpace ℝ ι} (hW : Telescopic.IsReplicate P Q π₀ L μ W)
  (hind : MeasureTheory.Measure.map (W (0 : ℕ)) μ = π₀.prod π₀)
  (hW' : Telescopic.IsReplicate P Q (Telescopic.realDensity f) (0 : ℕ) μ' W')
  (hind' : MeasureTheory.Measure.map (W' (0 : ℕ)) μ' = (Telescopic.realDensity f).prod (Telescopic.realDensity f))
  {s : ℝ} (hs : (1 : ℝ) ≤ s) {B : ENNReal} (hB : B ≠ ⊤)
  (hstart : Telescopic.HolderBound s B π₀ (Telescopic.realDensity f)) (hL : (1 : ℕ) ≤ L) {S : Finset ℕ}
  (hS : S.Nonempty) (hf : MeasureTheory.Integrable f MeasureTheory.volume)
  (hf0 : ∀ᵐ (u : EuclideanSpace ℝ ι), (0 : ℝ) ≤ f u)
  (hD : ∀ (j : ι), Telescopic.IsWeakDeriv f (fun u => f u * (G u).ofLp j) (EuclideanSpace.single j (1 : ℝ)))
  {h : EuclideanSpace ℝ ι → ℝ} {p : ENNReal} (hp : (1 : ENNReal) < p)
  (hh : MeasureTheory.MemLp h (p * ENNReal.ofReal s) (Telescopic.realDensity f))
  (hz : MeasureTheory.MemLp (Telescopic.steinTerms G) (p * ENNReal.ofReal s) (Telescopic.realDensity f))
  (htail : ∑' (t : ℕ), μ' {ω | ↑t < Telescopic.meetingTime (0 : ℕ) W' ω} ^ (((1 : ℝ) - (1 : ℝ) / p.toReal) / s) ≠ ⊤) :
  MeasureTheory.Integrable (Telescopic.replicateRow S L W h G) μ ∧
    ∫ (ω : Ω), (Telescopic.replicateRow S L W h G ω).1 ∂μ = ∫ (u : EuclideanSpace ℝ ι), h u ∂Telescopic.realDensity f ∧
      ∫ (ω : Ω), (Telescopic.replicateRow S L W h G ω).2 ∂μ = (0 : ι ⊕ ι → ℝ)
```

Rests on: `Telescopic.realDensity`, `Telescopic.Couples`, `Telescopic.IsReplicate`, `Telescopic.laneStep`, `Telescopic.HolderBound`, `Telescopic.IsWeakDeriv`, `Telescopic.steinTerms`, `Telescopic.meetingTime`, `Telescopic.replicateRow`, `Telescopic.replicateEstimate`, `Telescopic.estimate`, `Telescopic.lagCount`, `Telescopic.lagDiff`, `Telescopic.pathX`, `Telescopic.pathY`

### `Telescopic.crossFitEstimate_unbiased_of_start`
<!-- Telescopic.crossFitEstimate_unbiased_of_start | 12611530104287228801 | 16483616787357004635 -->

**The adjusted estimate is unbiased, with conditions on the target.** Let every replicate meet
the conditions of `integrable_and_integral_replicateRow_of_start`, and let the rows of the
replicates be independent. The start can be wider than the target. Take folds that are fixed before
the run and a rule for the weights as in `crossFitEstimate_unbiased`: measurable in the rows of the
other folds, with `|b_k| ≤ C ∑ s, |a_s|`. Then the adjusted estimate is integrable and its mean is
the mean of `h` under the target.

```lean
Telescopic.crossFitEstimate_unbiased_of_start.{u_1, u_2, u_3, u_4, u_5} {ι : Type u_1} {I : Type u_2} {J : Type u_3}
  {Ω : Type u_4} {Ω' : Type u_5} [Fintype ι] [Fintype I] [Nonempty I] [DecidableEq J] [MeasurableSpace Ω]
  [MeasurableSpace Ω'] {f : EuclideanSpace ℝ ι → ℝ} {G : EuclideanSpace ℝ ι → EuclideanSpace ℝ ι}
  {π₀ : MeasureTheory.Measure (EuclideanSpace ℝ ι)} [MeasureTheory.IsProbabilityMeasure π₀]
  [MeasureTheory.IsProbabilityMeasure (Telescopic.realDensity f)] {L : ℕ} {μ : MeasureTheory.Measure Ω}
  {W : I → ℕ → Ω → EuclideanSpace ℝ ι × EuclideanSpace ℝ ι} {μ' : MeasureTheory.Measure Ω'}
  {W' : ℕ → Ω' → EuclideanSpace ℝ ι × EuclideanSpace ℝ ι} [DecidableEq ι]
  {P : ProbabilityTheory.Kernel (EuclideanSpace ℝ ι) (EuclideanSpace ℝ ι)} [ProbabilityTheory.IsMarkovKernel P]
  {Q : ProbabilityTheory.Kernel (EuclideanSpace ℝ ι × EuclideanSpace ℝ ι) (EuclideanSpace ℝ ι × EuclideanSpace ℝ ι)}
  (hP : P.Invariant (Telescopic.realDensity f)) (hQ : Telescopic.Couples P Q)
  (hW : ∀ (r : I), Telescopic.IsReplicate P Q π₀ L μ (W r))
  (hind : ∀ (r : I), MeasureTheory.Measure.map (W r (0 : ℕ)) μ = π₀.prod π₀)
  (hW' : Telescopic.IsReplicate P Q (Telescopic.realDensity f) (0 : ℕ) μ' W')
  (hind' : MeasureTheory.Measure.map (W' (0 : ℕ)) μ' = (Telescopic.realDensity f).prod (Telescopic.realDensity f))
  {s : ℝ} (hs : (1 : ℝ) ≤ s) {B : ENNReal} (hB : B ≠ ⊤)
  (hstart : Telescopic.HolderBound s B π₀ (Telescopic.realDensity f)) (hL : (1 : ℕ) ≤ L) {S : Finset ℕ}
  (hS : S.Nonempty) (hf : MeasureTheory.Integrable f MeasureTheory.volume)
  (hf0 : ∀ᵐ (u : EuclideanSpace ℝ ι), (0 : ℝ) ≤ f u)
  (hD : ∀ (j : ι), Telescopic.IsWeakDeriv f (fun u => f u * (G u).ofLp j) (EuclideanSpace.single j (1 : ℝ)))
  {h : EuclideanSpace ℝ ι → ℝ} {p : ENNReal} (hp : (1 : ENNReal) < p)
  (hh : MeasureTheory.MemLp h (p * ENNReal.ofReal s) (Telescopic.realDensity f))
  (hz : MeasureTheory.MemLp (Telescopic.steinTerms G) (p * ENNReal.ofReal s) (Telescopic.realDensity f))
  (htail : ∑' (t : ℕ), μ' {ω | ↑t < Telescopic.meetingTime (0 : ℕ) W' ω} ^ (((1 : ℝ) - (1 : ℝ) / p.toReal) / s) ≠ ⊤)
  (hrows : ProbabilityTheory.iIndepFun (fun r => Telescopic.replicateRow S L (W r) h G) μ) {fold : I → J}
  {b : (c : J) → ({ s // fold s ≠ c } → ℝ × (ι ⊕ ι → ℝ)) → ι ⊕ ι → ℝ} (hb : ∀ (c : J), Measurable (b c)) {C : ℝ}
  (hC : ∀ (c : J) (x : { s // fold s ≠ c } → ℝ × (ι ⊕ ι → ℝ)) (k : ι ⊕ ι), |b c x k| ≤ C * ∑ s, |(x s).1|) :
  MeasureTheory.Integrable
      (fun ω => Telescopic.crossFitEstimate fold b fun r => Telescopic.replicateRow S L (W r) h G ω) μ ∧
    ∫ (ω : Ω), Telescopic.crossFitEstimate fold b fun r => Telescopic.replicateRow S L (W r) h G ω ∂μ =
      ∫ (u : EuclideanSpace ℝ ι), h u ∂Telescopic.realDensity f
```

Rests on: `Telescopic.realDensity`, `Telescopic.Couples`, `Telescopic.IsReplicate`, `Telescopic.laneStep`, `Telescopic.HolderBound`, `Telescopic.IsWeakDeriv`, `Telescopic.steinTerms`, `Telescopic.meetingTime`, `Telescopic.replicateRow`, `Telescopic.replicateEstimate`, `Telescopic.estimate`, `Telescopic.lagCount`, `Telescopic.lagDiff`, `Telescopic.pathX`, `Telescopic.pathY`, `Telescopic.crossFitEstimate`, `Telescopic.adjusted`

## Telescopic.Control.Example

### `Telescopic.Example.laplace`
<!-- Telescopic.Example.laplace | 16766209249755366352 | 8229783060596073981 -->

The product over the coordinates `j` of `exp(-|u_j|) / 2`.

```lean
Telescopic.Example.laplace.{u_1} {ι : Type u_1} [Fintype ι] (u : EuclideanSpace ℝ ι) : ℝ :=
  ∏ j, Real.exp (-|u.ofLp j|) / (2 : ℝ)
```

### `Telescopic.Example.laplaceGrad`
<!-- Telescopic.Example.laplaceGrad | 7063651968850964984 | 15997290616524277851 -->

The reported gradient of `log laplace`: the coordinate `j` is `-u_j / |u_j|`, which Lean takes
to be 0 at `u_j = 0`, where the derivative does not exist.

```lean
Telescopic.Example.laplaceGrad.{u_1} {ι : Type u_1} (u : EuclideanSpace ℝ ι) : EuclideanSpace ℝ ι :=
  WithLp.toLp (2 : ENNReal) fun j => -(u.ofLp j / |u.ofLp j|)
```

### `Telescopic.Example.segmentIntegral_laplace`
<!-- Telescopic.Example.segmentIntegral_laplace | 16397659025462364858 | 17735089151632129504 -->

Every segment satisfies the condition. For all points `x` and `y` the reported gradient
integrates to the difference of the log-density, also across the kinks.

```lean
Telescopic.Example.segmentIntegral_laplace.{u_1} {ι : Type u_1} [Fintype ι] (x y : EuclideanSpace ℝ ι) :
  Telescopic.SegmentIntegral Telescopic.Example.laplace Telescopic.Example.laplaceGrad x y
```

Rests on: `Telescopic.SegmentIntegral`, `Telescopic.Example.laplace`, `Telescopic.Example.laplaceGrad`

### `Telescopic.Example.memLp_steinTerms_laplace`
<!-- Telescopic.Example.memLp_steinTerms_laplace | 10895280535085355097 | 4865005559546673140 -->

The Stein terms have finite moments of every order under this density.

```lean
Telescopic.Example.memLp_steinTerms_laplace.{u_1} {ι : Type u_1} [Fintype ι] {n : ℕ} (hn : n ≠ (0 : ℕ)) :
  MeasureTheory.MemLp (Telescopic.steinTerms Telescopic.Example.laplaceGrad) (↑n)
    (Telescopic.realDensity Telescopic.Example.laplace)
```

Rests on: `Telescopic.steinTerms`, `Telescopic.Example.laplaceGrad`, `Telescopic.realDensity`, `Telescopic.Example.laplace`

### `Telescopic.Example.isWeakDeriv_laplace`
<!-- Telescopic.Example.isWeakDeriv_laplace | 12946066664145096605 | 8558421941994732909 -->

The product of the density and the coordinate `j` of the reported gradient is the weak
derivative of the density along the coordinate `j`.

```lean
Telescopic.Example.isWeakDeriv_laplace.{u_1} {ι : Type u_1} [Fintype ι] [DecidableEq ι] (j : ι) :
  Telescopic.IsWeakDeriv Telescopic.Example.laplace
    (fun u => Telescopic.Example.laplace u * (Telescopic.Example.laplaceGrad u).ofLp j)
    (EuclideanSpace.single j (1 : ℝ))
```

Rests on: `Telescopic.IsWeakDeriv`, `Telescopic.Example.laplace`, `Telescopic.Example.laplaceGrad`

### `Telescopic.Example.integral_steinTerms_laplace`
<!-- Telescopic.Example.integral_steinTerms_laplace | 16511770999414175918 | 15363549956603037979 -->

The Stein terms have mean 0 under this density.

```lean
Telescopic.Example.integral_steinTerms_laplace.{u_1} {ι : Type u_1} [Fintype ι] :
  ∫ (u : EuclideanSpace ℝ ι),
      Telescopic.steinTerms Telescopic.Example.laplaceGrad u ∂Telescopic.realDensity Telescopic.Example.laplace =
    (0 : ι ⊕ ι → ℝ)
```

Rests on: `Telescopic.realDensity`, `Telescopic.Example.laplace`, `Telescopic.steinTerms`, `Telescopic.Example.laplaceGrad`

## Telescopic.Control.ExampleRun

### `Telescopic.Example.wideLaplace`
<!-- Telescopic.Example.wideLaplace | 14912727870389706895 | 6834768628207454346 -->

The product over the coordinates `j` of `exp(-|u_j| / 2) / 4`. It is the density of `2 u` when
`u` has the density `laplace`.

```lean
Telescopic.Example.wideLaplace.{u_1} {ι : Type u_1} [Fintype ι] (u : EuclideanSpace ℝ ι) : ℝ :=
  ∏ j, Real.exp (-(1 / 2 : ℝ) * |u.ofLp j|) / (4 : ℝ)
```

### `Telescopic.Example.laplaceWeight`
<!-- Telescopic.Example.laplaceWeight | 2558179663895947046 | 2858239799798396780 -->

The ratio of `laplace` to `wideLaplace`, the product over `j` of `2 exp(-|u_j| / 2)`.

```lean
Telescopic.Example.laplaceWeight.{u_1} {ι : Type u_1} [Fintype ι] (u : EuclideanSpace ℝ ι) : ENNReal :=
  ENNReal.ofReal (∏ j, (2 : ℝ) * Real.exp (-(1 / 2 : ℝ) * |u.ofLp j|))
```

### `Telescopic.Example.wideLaplace_start`
<!-- Telescopic.Example.wideLaplace_start | 12044845138236952928 | 6855570371965685938 -->

**A start wider than the target.** The law of density `wideLaplace` satisfies the bound of
Hölder's inequality with respect to the law of density `laplace`, with the exponent `s = 3` and a
finite constant. When there is at least one coordinate, no finite multiple of the target bounds
it.

```lean
Telescopic.Example.wideLaplace_start.{u_1} {ι : Type u_1} [Fintype ι] :
  (∃ B,
      B ≠ ⊤ ∧
        Telescopic.HolderBound (3 : ℝ) B (Telescopic.realDensity Telescopic.Example.wideLaplace)
          (Telescopic.realDensity Telescopic.Example.laplace)) ∧
    (Nonempty ι →
      ∀ (B : ENNReal),
        B ≠ ⊤ →
          ¬Telescopic.realDensity Telescopic.Example.wideLaplace ≤
              B • Telescopic.realDensity Telescopic.Example.laplace)
```

Rests on: `Telescopic.HolderBound`, `Telescopic.realDensity`, `Telescopic.Example.wideLaplace`, `Telescopic.Example.laplace`

### `Telescopic.Example.laplaceStep`
<!-- Telescopic.Example.laplaceStep | 462635729481837800 | 8039406237384605943 -->

The independence kernel that proposes from `wideLaplace` and has the target `laplace`.

```lean
Telescopic.Example.laplaceStep.{u_1} {ι : Type u_1} [Fintype ι] :
  ProbabilityTheory.Kernel (EuclideanSpace ℝ ι) (EuclideanSpace ℝ ι) :=
  Telescopic.independence (Telescopic.realDensity Telescopic.Example.wideLaplace) fun e =>
  Telescopic.Example.laplaceWeight e.2 / Telescopic.Example.laplaceWeight e.1
```

Rests on: `Telescopic.independence`, `Telescopic.metropolis`, `Telescopic.moved`, `Telescopic.settle`, `Telescopic.realDensity`, `Telescopic.Example.wideLaplace`, `Telescopic.Example.laplaceWeight`

### `Telescopic.Example.laplacePair`
<!-- Telescopic.Example.laplacePair | 16744575233781189192 | 16435383043501350138 -->

The coupled step of `laplaceStep`, with a shared proposal and a shared uniform.

```lean
Telescopic.Example.laplacePair.{u_1} {ι : Type u_1} [Fintype ι] :
  ProbabilityTheory.Kernel (EuclideanSpace ℝ ι × EuclideanSpace ℝ ι) (EuclideanSpace ℝ ι × EuclideanSpace ℝ ι) :=
  Telescopic.sharedIndependence (Telescopic.realDensity Telescopic.Example.wideLaplace) fun e =>
  Telescopic.Example.laplaceWeight e.2 / Telescopic.Example.laplaceWeight e.1
```

Rests on: `Telescopic.sharedIndependence`, `Telescopic.coupledMetropolis`, `Telescopic.moved`, `Telescopic.sharedUniform`, `Telescopic.both`, `Telescopic.settle`, `Telescopic.common`, `Telescopic.realDensity`, `Telescopic.Example.wideLaplace`, `Telescopic.Example.laplaceWeight`

### `Telescopic.Example.exists_crossFitEstimate_laplace`
<!-- Telescopic.Example.exists_crossFitEstimate_laplace | 7901379966333023886 | 9984190520269112004 -->

**The conditions of `crossFitEstimate_unbiased_of_start` hold together, with the weights of the
code.** The target has the density `laplace` on `ℝ ^ ι`, with a kink wherever a coordinate is 0. The
kernel proposes from `wideLaplace`, which is twice as wide, and the chains start from it too. The
weights of the proposal are bounded. Take any finite number of replicates, any folds, any `h` with a
finite sixth moment, any lag `L ≥ 1` and any nonempty set `S` of averaged times. For every fold let
`solve` compute least squares through a pseudo-inverse with a relative cutoff `ε`, and let the
weights be those of the code, for all values of its constants. Such functions exist when every fold
has a training row (`exists_isCutoffSolve`). Then replicates with independent rows exist, and the
mean of their adjusted estimate is the mean of `h` under the target. When there is at least one
coordinate, each pair is still apart any number `n` of steps after the lag with positive
probability. By `wideLaplace_start`, no finite multiple of the target then bounds the start.

```lean
Telescopic.Example.exists_crossFitEstimate_laplace.{u_1, u_2, u_3} {ι : Type u_1} [Fintype ι] {I : Type u_2}
  {J : Type u_3} [Fintype I] [Nonempty I] [DecidableEq I] [DecidableEq J] {h : EuclideanSpace ℝ ι → ℝ}
  (hh : MeasureTheory.MemLp h (6 : ENNReal) (Telescopic.realDensity Telescopic.Example.laplace)) {L : ℕ}
  (hL : (1 : ℕ) ≤ L) {S : Finset ℕ} (hS : S.Nonempty) {fold : I → J} {ε : ℝ} (hε : (0 : ℝ) < ε)
  {solve : (c : J) → ({ s // fold s ≠ c } → ι ⊕ ι → ℝ) → ({ s // fold s ≠ c } → ℝ) → Option (ι ⊕ ι) → ℝ}
  (hsolve : ∀ (c : J), Telescopic.IsCutoffSolve ε (solve c)) (t : J → ℝ) (ρ η : ℝ) :
  ∃ μ,
    (∀ (r : I),
        Telescopic.IsReplicate Telescopic.Example.laplaceStep Telescopic.Example.laplacePair
          (Telescopic.realDensity Telescopic.Example.wideLaplace) L μ fun t ω => ω r t) ∧
      ProbabilityTheory.iIndepFun
          (fun r => Telescopic.replicateRow S L (fun t ω => ω r t) h Telescopic.Example.laplaceGrad) μ ∧
        ∫ (ω : I → ℕ → EuclideanSpace ℝ ι × EuclideanSpace ℝ ι),
              Telescopic.crossFitEstimate fold (fun c => Telescopic.codeWeights (solve c) (t c) ρ η) fun r =>
                Telescopic.replicateRow S L (fun t ω => ω r t) h Telescopic.Example.laplaceGrad ω ∂μ =
            ∫ (u : EuclideanSpace ℝ ι), h u ∂Telescopic.realDensity Telescopic.Example.laplace ∧
          (Nonempty ι →
            ∀ (r : I) (n : ℕ), (0 : ENNReal) < μ {ω | ↑(n + L) < Telescopic.meetingTime L (fun t ω => ω r t) ω})
```

Rests on: `Telescopic.realDensity`, `Telescopic.Example.laplace`, `Telescopic.IsCutoffSolve`, `Telescopic.IsSvd`, `Telescopic.flooredSolve`, `Telescopic.IsReplicate`, `Telescopic.laneStep`, `Telescopic.Example.laplaceStep`, `Telescopic.independence`, `Telescopic.metropolis`, `Telescopic.moved`, `Telescopic.settle`, `Telescopic.Example.wideLaplace`, `Telescopic.Example.laplaceWeight`, `Telescopic.Example.laplacePair`, `Telescopic.sharedIndependence`, `Telescopic.coupledMetropolis`, `Telescopic.sharedUniform`, `Telescopic.both`, `Telescopic.common`, `Telescopic.replicateRow`, `Telescopic.replicateEstimate`, `Telescopic.estimate`, `Telescopic.lagCount`, `Telescopic.lagDiff`, `Telescopic.meetingTime`, `Telescopic.pathX`, `Telescopic.pathY`, `Telescopic.steinTerms`, `Telescopic.Example.laplaceGrad`, `Telescopic.crossFitEstimate`, `Telescopic.adjusted`, `Telescopic.codeWeights`, `Telescopic.FarFromZero`, `Telescopic.spread`, `Telescopic.mean`, `Telescopic.HeavyTail`, `Telescopic.leverage`, `Telescopic.looResidual`

### `Telescopic.Example.exists_crossFitEstimate_point`
<!-- Telescopic.Example.exists_crossFitEstimate_point | 3509543775294987994 | 3048617168524173617 -->

**The conditions of `crossFitEstimate_unbiased` hold together, from a point.** The target, the
kernel, the folds and the weights are those of `exists_crossFitEstimate_laplace`, and all chains
start at the same point `x₀`. Let `h` be measurable with a finite second moment under the proposal
law. Then replicates with independent rows exist, and the mean of their adjusted estimate is the
mean of `h` under the target.

```lean
Telescopic.Example.exists_crossFitEstimate_point.{u_1, u_2, u_3} {ι : Type u_1} [Fintype ι] {I : Type u_2}
  {J : Type u_3} [Fintype I] [Nonempty I] [DecidableEq I] [DecidableEq J] (x₀ : EuclideanSpace ℝ ι)
  {h : EuclideanSpace ℝ ι → ℝ} (hh : Measurable h)
  (hν : MeasureTheory.MemLp h (2 : ENNReal) (Telescopic.realDensity Telescopic.Example.wideLaplace)) {L : ℕ}
  (hL : (1 : ℕ) ≤ L) {S : Finset ℕ} (hS : S.Nonempty) {fold : I → J} {ε : ℝ} (hε : (0 : ℝ) < ε)
  {solve : (c : J) → ({ s // fold s ≠ c } → ι ⊕ ι → ℝ) → ({ s // fold s ≠ c } → ℝ) → Option (ι ⊕ ι) → ℝ}
  (hsolve : ∀ (c : J), Telescopic.IsCutoffSolve ε (solve c)) (t : J → ℝ) (ρ η : ℝ) :
  ∃ μ,
    (∀ (r : I),
        Telescopic.IsReplicate Telescopic.Example.laplaceStep Telescopic.Example.laplacePair
          (MeasureTheory.Measure.dirac x₀) L μ fun t ω => ω r t) ∧
      ProbabilityTheory.iIndepFun
          (fun r => Telescopic.replicateRow S L (fun t ω => ω r t) h Telescopic.Example.laplaceGrad) μ ∧
        ∫ (ω : I → ℕ → EuclideanSpace ℝ ι × EuclideanSpace ℝ ι),
            Telescopic.crossFitEstimate fold (fun c => Telescopic.codeWeights (solve c) (t c) ρ η) fun r =>
              Telescopic.replicateRow S L (fun t ω => ω r t) h Telescopic.Example.laplaceGrad ω ∂μ =
          ∫ (u : EuclideanSpace ℝ ι), h u ∂Telescopic.realDensity Telescopic.Example.laplace
```

Rests on: `Telescopic.realDensity`, `Telescopic.Example.wideLaplace`, `Telescopic.IsCutoffSolve`, `Telescopic.IsSvd`, `Telescopic.flooredSolve`, `Telescopic.IsReplicate`, `Telescopic.laneStep`, `Telescopic.Example.laplaceStep`, `Telescopic.independence`, `Telescopic.metropolis`, `Telescopic.moved`, `Telescopic.settle`, `Telescopic.Example.laplaceWeight`, `Telescopic.Example.laplacePair`, `Telescopic.sharedIndependence`, `Telescopic.coupledMetropolis`, `Telescopic.sharedUniform`, `Telescopic.both`, `Telescopic.common`, `Telescopic.replicateRow`, `Telescopic.replicateEstimate`, `Telescopic.estimate`, `Telescopic.lagCount`, `Telescopic.lagDiff`, `Telescopic.meetingTime`, `Telescopic.pathX`, `Telescopic.pathY`, `Telescopic.steinTerms`, `Telescopic.Example.laplaceGrad`, `Telescopic.crossFitEstimate`, `Telescopic.adjusted`, `Telescopic.codeWeights`, `Telescopic.FarFromZero`, `Telescopic.spread`, `Telescopic.mean`, `Telescopic.HeavyTail`, `Telescopic.leverage`, `Telescopic.looResidual`, `Telescopic.Example.laplace`

## Telescopic.Control.Jump

### `Telescopic.Example.integral_step`
<!-- Telescopic.Example.integral_step | 2350641291 | 9458062222347971846 -->

**A step shifts the mean of the first Stein term.** Let `f` and `f g` be integrable on `ℝ`, and
let `f b - f a = ∫ x in a..b, f x g x` for all `a < b`. Multiply `f` by `α` on the left of 0 and by
`α + s` on the right, and keep the reported derivative `g` of the log-density. The integral of `g`
against the new function is `-s f(0)`, the size of the jump at 0 with a minus sign. With `α = 0`,
`s = 1` and `f x = exp(-x)` on the right of 0, the new function is the exponential density.

```lean
Telescopic.Example.integral_step {f g : ℝ → ℝ} (hf : MeasureTheory.Integrable f MeasureTheory.volume)
  (hfg : MeasureTheory.Integrable (fun x => f x * g x) MeasureTheory.volume)
  (h : ∀ (a b : ℝ), a < b → f b - f a = ∫ (x : ℝ) in a..b, f x * g x) (α s : ℝ) :
  ∫ (x : ℝ), (α + if (0 : ℝ) < x then s else (0 : ℝ)) * f x * g x = -(s * f (0 : ℝ))
```

### `Telescopic.Example.integral_offset`
<!-- Telescopic.Example.integral_offset | 3555595244 | 12155609579298388360 -->

**A gradient that is off by a constant.** If the integral of `g` against `f` is 0, then the
integral of `g + c` against `f` is `c` times the integral of `f`.

```lean
Telescopic.Example.integral_offset {f g : ℝ → ℝ} (hf : MeasureTheory.Integrable f MeasureTheory.volume)
  (hfg : MeasureTheory.Integrable (fun x => f x * g x) MeasureTheory.volume) (h : ∫ (x : ℝ), f x * g x = (0 : ℝ))
  (c : ℝ) : ∫ (x : ℝ), f x * (g x + c) = c * ∫ (x : ℝ), f x
```

### `Telescopic.Example.exp_neg_abs_sub`
<!-- Telescopic.Example.exp_neg_abs_sub | 1968902892 | 8271361805194879505 -->

The differences of `exp(-|x|)` are the integrals of `exp(-|x|)` times `-x / |x|`, across the
kink at 0 too.

```lean
Telescopic.Example.exp_neg_abs_sub (a b : ℝ) :
  Real.exp (-|b|) - Real.exp (-|a|) = ∫ (x : ℝ) in a..b, Real.exp (-|x|) * -(x / |x|)
```

### `Telescopic.Example.step_fails`
<!-- Telescopic.Example.step_fails | 1235396068545503242 | 10172151347547499167 -->

**A step in a positive density.** The function `exp(-|x|)` is multiplied by `α > 0` on the left
of 0 and by `α + s > 0` on the right, with `s ≠ 0`, and the reported derivative of the logarithm is
`-x / |x|`, which is right at every point other than 0. The integral of the first Stein term
against the function is `-s`. The condition along lines fails, and the pairs of points that fail
the condition on their segment have positive Lebesgue measure.

```lean
Telescopic.Example.step_fails {α s : ℝ} (hα : (0 : ℝ) < α) (hαs : (0 : ℝ) < α + s) (hs : s ≠ (0 : ℝ)) :
  have f := fun x => (α + if (0 : ℝ) < x then s else (0 : ℝ)) * Real.exp (-|x|);
  have g := fun x => -(x / |x|);
  ∫ (x : ℝ), f x * g x = -s ∧
    ¬Telescopic.HasLineIntegral f (fun x => f x * g x) (1 : ℝ) ∧ ¬∀ᵐ (p : ℝ × ℝ), Telescopic.SegmentIntegral f g p.1 p.2
```

Rests on: `Telescopic.HasLineIntegral`, `Telescopic.SegmentIntegral`

### `Telescopic.Example.integral_exponential`
<!-- Telescopic.Example.integral_exponential | 1910694474 | 1654519795775178852 -->

The exponential density on the right of 0 with the reported derivative `-1` of its logarithm.
The integral of the first Stein term against the density is `-1`.

```lean
Telescopic.Example.integral_exponential :
  ∫ (x : ℝ), (if (0 : ℝ) < x then Real.exp (-x) else (0 : ℝ)) * (-1 : ℝ) = (-1 : ℝ)
```

### `Telescopic.Example.integral_offset_laplace`
<!-- Telescopic.Example.integral_offset_laplace | 901799526 | 9707935082261801569 -->

The density `exp(-|x|) / 2` with a reported derivative that is off by `c` at every point. The
mean of the first Stein term is `c`.

```lean
Telescopic.Example.integral_offset_laplace (c : ℝ) : ∫ (x : ℝ), Real.exp (-|x|) / (2 : ℝ) * (-(x / |x|) + c) = c
```

## Telescopic.Control.Choice

### `Telescopic.Example.flipLaw`
<!-- Telescopic.Example.flipLaw | 240851645051050799 | 9784512098428930584 -->

The law of a fair coin.

```lean
Telescopic.Example.flipLaw : MeasureTheory.Measure Bool :=
  (2 : ENNReal)⁻¹ • MeasureTheory.Measure.count
```

### `Telescopic.Example.flipRow`
<!-- Telescopic.Example.flipRow | 7107410244909364190 | 11191490868739174059 -->

The row of the replicate `r` for two flips `ω`: the value `a_r = 0`, and the Stein term `z_r`
equal to 1 on heads and `-1` on tails.

```lean
Telescopic.Example.flipRow (r : Fin (2 : ℕ)) (ω : Fin (2 : ℕ) → Bool) : ℝ × (Unit → ℝ) :=
  ((0 : ℝ), fun x => if ω r = true then (1 : ℝ) else (-1 : ℝ))
```

### `Telescopic.Example.integral_own_decision`
<!-- Telescopic.Example.integral_own_decision | 10820246448820964862 | 10926157196720791163 -->

**A choice that reads the replicates it adjusts can bias the estimate.** Two independent
replicates have the rows `flipRow`, each is a fold of its own, and the weight is 1. The means of
`z_r`, of the plain estimate and of the adjusted estimate are 0. The estimate that is the adjusted
one if both flips are heads and the plain one otherwise has the mean `-1/4`. A program makes a
choice of this kind when it falls back to the plain estimate after an event anywhere in the run.

```lean
Telescopic.Example.integral_own_decision :
  have b := fun x x_1 x_2 => (1 : ℝ);
  have μ := MeasureTheory.Measure.pi fun x => Telescopic.Example.flipLaw;
  ProbabilityTheory.iIndepFun Telescopic.Example.flipRow μ ∧
    (∀ (r : Fin (2 : ℕ)), ∫ (ω : Fin (2 : ℕ) → Bool), (Telescopic.Example.flipRow r ω).2 ∂μ = (0 : Unit → ℝ)) ∧
      ∫ (ω : Fin (2 : ℕ) → Bool), Telescopic.plainEstimate fun r => Telescopic.Example.flipRow r ω ∂μ = (0 : ℝ) ∧
        ∫ (ω : Fin (2 : ℕ) → Bool), Telescopic.crossFitEstimate id b fun r => Telescopic.Example.flipRow r ω ∂μ =
            (0 : ℝ) ∧
          ∫ (ω : Fin (2 : ℕ) → Bool),
              if ∀ (r : Fin (2 : ℕ)), ω r = true then
                Telescopic.crossFitEstimate id b fun r => Telescopic.Example.flipRow r ω
              else Telescopic.plainEstimate fun r => Telescopic.Example.flipRow r ω ∂μ =
            -(1 / 4 : ℝ)
```

Rests on: `Telescopic.Example.flipLaw`, `Telescopic.Example.flipRow`, `Telescopic.plainEstimate`, `Telescopic.crossFitEstimate`, `Telescopic.adjusted`

### `Telescopic.Example.integral_independent_decision`
<!-- Telescopic.Example.integral_independent_decision | 6810739453545161386 | 9716475815477244178 -->

A choice made with a third flip `p.1`, which is independent of the two replicates, keeps the
mean at 0, as `integral_ite_crossFitEstimate` says.

```lean
Telescopic.Example.integral_independent_decision :
  have b := fun x x_1 x_2 => (1 : ℝ);
  ∫ (p : Bool × (Fin (2 : ℕ) → Bool)),
      if p.1 ∈ {true} then Telescopic.crossFitEstimate id b fun r => Telescopic.Example.flipRow r p.2
      else
        Telescopic.plainEstimate fun r =>
          Telescopic.Example.flipRow r
            p.2 ∂Telescopic.Example.flipLaw.prod (MeasureTheory.Measure.pi fun x => Telescopic.Example.flipLaw) =
    (0 : ℝ)
```

Rests on: `Telescopic.Example.flipLaw`, `Telescopic.crossFitEstimate`, `Telescopic.adjusted`, `Telescopic.Example.flipRow`, `Telescopic.plainEstimate`

### `Telescopic.Example.integral_pilot_decision`
<!-- Telescopic.Example.integral_pilot_decision | 7005981236400033904 | 13896283133543852021 -->

An example for `integral_of_pilot`. The pilot is one flip. After heads the run uses the
adjusted estimate, and after tails the plain one. The mean over pilot and run is 0.

```lean
Telescopic.Example.integral_pilot_decision :
  have b := fun x x_1 x_2 => (1 : ℝ);
  ∫ (p : Bool × (Fin (2 : ℕ) → Bool)),
      if p.1 = true then Telescopic.crossFitEstimate id b fun r => Telescopic.Example.flipRow r p.2
      else
        Telescopic.plainEstimate fun r =>
          Telescopic.Example.flipRow r
            p.2 ∂Telescopic.Example.flipLaw.compProd
        (ProbabilityTheory.Kernel.const Bool (MeasureTheory.Measure.pi fun x => Telescopic.Example.flipLaw)) =
    (0 : ℝ)
```

Rests on: `Telescopic.Example.flipLaw`, `Telescopic.crossFitEstimate`, `Telescopic.adjusted`, `Telescopic.Example.flipRow`, `Telescopic.plainEstimate`

### `Telescopic.Example.exists_flooredSolve`
<!-- Telescopic.Example.exists_flooredSolve | 15546991702574500509 | 17900126206636788987 -->

An example for `abs_flooredSolve_le`. Two replicates have `z = 1` and `z = -1`. The design has
a singular value decomposition with both singular values equal to `√2`, and for every share `ε`
between 0 and 1 the coefficient of `z` is the slope `(y 0 - y 1) / 2` of the line through the two
points.

```lean
Telescopic.Example.exists_flooredSolve :
  ∃ u v s,
    Orthonormal ℝ u ∧
      Orthonormal ℝ v ∧
        (∀ (i : Option Unit), |s i| ≤ √(2 : ℝ)) ∧
          (∀ (n : Fin (2 : ℕ)) (j : Option Unit),
              (j.elim (1 : ℝ) fun x => ![(1 : ℝ), (-1 : ℝ)] n) = ∑ i, s i * (u i).ofLp n * (v i).ofLp j) ∧
            ∀ (ε : ℝ),
              (0 : ℝ) < ε →
                ε < (1 : ℝ) →
                  ∀ (y : EuclideanSpace ℝ (Fin (2 : ℕ))),
                    (Telescopic.flooredSolve u s v (ε * √(2 : ℝ)) y).ofLp (some ()) =
                      (y.ofLp (0 : Fin (2 : ℕ)) - y.ofLp (1 : Fin (2 : ℕ))) / (2 : (fun x => ℝ) (some ()))
```

Rests on: `Telescopic.flooredSolve`

### `Telescopic.Example.codeWeights_eq_one`
<!-- Telescopic.Example.codeWeights_eq_one | 11975547450545610864 | 3069424798358834745 -->

**The rule of the code does not always give 0.** Four training replicates have
`z = 1, 1, -1, -1` and `a = z`. Let `solve` compute least squares through a pseudo-inverse with a
relative cutoff `0 < ε < 1`. For every `t ≥ 0`, every `ρ` and every `η ≤ 1 / 2` the training rows
pass the four tests, and the weight is the slope 1.

```lean
Telescopic.Example.codeWeights_eq_one {ε : ℝ} (hε : (0 : ℝ) < ε) (hε' : ε < (1 : ℝ))
  {solve : (Fin (4 : ℕ) → Unit → ℝ) → (Fin (4 : ℕ) → ℝ) → Option Unit → ℝ} (hs : Telescopic.IsCutoffSolve ε solve)
  {t : ℝ} (ht : (0 : ℝ) ≤ t) (ρ : ℝ) {η : ℝ} (hη : η ≤ (1 / 2 : ℝ)) (k : Unit) :
  Telescopic.codeWeights solve t ρ η
      (fun n => (![(1 : ℝ), (1 : ℝ), (-1 : ℝ), (-1 : ℝ)] n, fun x => ![(1 : ℝ), (1 : ℝ), (-1 : ℝ), (-1 : ℝ)] n)) k =
    (1 : ℝ)
```

Rests on: `Telescopic.IsCutoffSolve`, `Telescopic.IsSvd`, `Telescopic.flooredSolve`, `Telescopic.codeWeights`, `Telescopic.FarFromZero`, `Telescopic.spread`, `Telescopic.mean`, `Telescopic.HeavyTail`, `Telescopic.leverage`, `Telescopic.looResidual`

## Telescopic.Errors.Mean

### `Telescopic.sampleVariance`
<!-- Telescopic.sampleVariance | 14193613416292983355 | 15637335479600068165 -->

The sample variance: the sum of the squared distances to the mean, `spread x`, divided by the
number of replicates less 1.

```lean
Telescopic.sampleVariance.{u_1} {I : Type u_1} [Fintype I] (x : I → ℝ) : ℝ :=
  Telescopic.spread x / (↑(Fintype.card I) - (1 : ℝ))
```

Rests on: `Telescopic.spread`, `Telescopic.mean`

### `Telescopic.standardError`
<!-- Telescopic.standardError | 16223989403202273259 | 10795082809829095707 -->

The standard error of the mean: the square root of the sample variance divided by the number of
replicates.

```lean
Telescopic.standardError.{u_1} {I : Type u_1} [Fintype I] (x : I → ℝ) : ℝ :=
  √(Telescopic.sampleVariance x / ↑(Fintype.card I))
```

Rests on: `Telescopic.sampleVariance`, `Telescopic.spread`, `Telescopic.mean`

### `Telescopic.firstReplicates`
<!-- Telescopic.firstReplicates | 8813162488207377248 | 539150350003183743 -->

The values of the first `R` replicates of a sequence.

```lean
Telescopic.firstReplicates.{u_2} {Ω : Type u_2} (a : ℕ → Ω → ℝ) (R : ℕ) (ω : Ω) : Fin R → ℝ :=
  a (↑r) ω
```

### `Telescopic.integral_sampleMean`
<!-- Telescopic.integral_sampleMean | 5478654977033397255 | 13900105871480784468 -->

**The mean over replicates is unbiased.** If there is at least one replicate and every replicate
is integrable with the mean `θ`, then the mean over the replicates is integrable with the mean `θ`.
The replicates need not be independent.

```lean
Telescopic.integral_sampleMean.{u_1, u_2} {I : Type u_1} {Ω : Type u_2} [Fintype I] [MeasurableSpace Ω]
  {μ : MeasureTheory.Measure Ω} {a : I → Ω → ℝ} {θ : ℝ} [Nonempty I] (ha : ∀ (r : I), MeasureTheory.Integrable (a r) μ)
  (hθ : ∀ (r : I), ∫ (ω : Ω), a r ω ∂μ = θ) :
  MeasureTheory.Integrable (fun ω => Telescopic.mean fun r => a r ω) μ ∧
    ∫ (ω : Ω), Telescopic.mean fun r => a r ω ∂μ = θ
```

Rests on: `Telescopic.mean`

### `Telescopic.variance_sampleMean`
<!-- Telescopic.variance_sampleMean | 7736077069885987470 | 18110576249474288328 -->

**The variance of the mean.** If the replicates are pairwise independent, with finite second
moments and the same variance `v`, then the variance of their mean is `v / R` for `R`
replicates.

```lean
Telescopic.variance_sampleMean.{u_1, u_2} {I : Type u_1} {Ω : Type u_2} [Fintype I] [MeasurableSpace Ω]
  {μ : MeasureTheory.Measure Ω} {a : I → Ω → ℝ} {v : ℝ} (ha : ∀ (r : I), MeasureTheory.MemLp (a r) (2 : ENNReal) μ)
  (hind : Pairwise (Function.onFun (fun x1 x2 => ProbabilityTheory.IndepFun x1 x2 μ) a))
  (hv : ∀ (r : I), ProbabilityTheory.variance (a r) μ = v) :
  ProbabilityTheory.variance (fun ω => Telescopic.mean fun r => a r ω) μ = v / ↑(Fintype.card I)
```

Rests on: `Telescopic.mean`

### `Telescopic.integral_sampleVariance`
<!-- Telescopic.integral_sampleVariance | 12490488286843855445 | 9410902986947078219 -->

**The sample variance is unbiased.** Let there be at least two replicates. If they are pairwise
independent, with finite second moments, the same mean `θ` and the same variance `v`, then the
sample variance is integrable with the mean `v`.

```lean
Telescopic.integral_sampleVariance.{u_1, u_2} {I : Type u_1} {Ω : Type u_2} [Fintype I] [MeasurableSpace Ω]
  {μ : MeasureTheory.Measure Ω} {a : I → Ω → ℝ} {θ v : ℝ} [MeasureTheory.IsProbabilityMeasure μ]
  (hI : (2 : ℕ) ≤ Fintype.card I) (ha : ∀ (r : I), MeasureTheory.MemLp (a r) (2 : ENNReal) μ)
  (hind : Pairwise (Function.onFun (fun x1 x2 => ProbabilityTheory.IndepFun x1 x2 μ) a))
  (hθ : ∀ (r : I), ∫ (ω : Ω), a r ω ∂μ = θ) (hv : ∀ (r : I), ProbabilityTheory.variance (a r) μ = v) :
  MeasureTheory.Integrable (fun ω => Telescopic.sampleVariance fun r => a r ω) μ ∧
    ∫ (ω : Ω), Telescopic.sampleVariance fun r => a r ω ∂μ = v
```

Rests on: `Telescopic.sampleVariance`, `Telescopic.spread`, `Telescopic.mean`

### `Telescopic.integral_standardError_sq`
<!-- Telescopic.integral_standardError_sq | 7940990061612731397 | 10354174401044148739 -->

**The square of the standard error is unbiased for the variance of the mean.** Under the
conditions of `integral_sampleVariance`, its mean is the variance of the mean over the
replicates.

```lean
Telescopic.integral_standardError_sq.{u_1, u_2} {I : Type u_1} {Ω : Type u_2} [Fintype I] [MeasurableSpace Ω]
  {μ : MeasureTheory.Measure Ω} {a : I → Ω → ℝ} {θ v : ℝ} [MeasureTheory.IsProbabilityMeasure μ]
  (hI : (2 : ℕ) ≤ Fintype.card I) (ha : ∀ (r : I), MeasureTheory.MemLp (a r) (2 : ENNReal) μ)
  (hind : Pairwise (Function.onFun (fun x1 x2 => ProbabilityTheory.IndepFun x1 x2 μ) a))
  (hθ : ∀ (r : I), ∫ (ω : Ω), a r ω ∂μ = θ) (hv : ∀ (r : I), ProbabilityTheory.variance (a r) μ = v) :
  ∫ (ω : Ω), (Telescopic.standardError fun r => a r ω) ^ (2 : ℕ) ∂μ =
    ProbabilityTheory.variance (fun ω => Telescopic.mean fun r => a r ω) μ
```

Rests on: `Telescopic.standardError`, `Telescopic.sampleVariance`, `Telescopic.spread`, `Telescopic.mean`

### `Telescopic.ae_tendsto_sampleMean`
<!-- Telescopic.ae_tendsto_sampleMean | 10237217198670659863 | 246812770288362119 -->

**The mean converges.** If the replicates are pairwise independent and identically distributed
and have a finite mean, then the mean of the first `R` converges to it with probability 1 as `R`
grows.

```lean
Telescopic.ae_tendsto_sampleMean.{u_1} {Ω : Type u_1} [MeasurableSpace Ω] {μ : MeasureTheory.Measure Ω} {a : ℕ → Ω → ℝ}
  (hint : MeasureTheory.Integrable (a (0 : ℕ)) μ)
  (hind : Pairwise (Function.onFun (fun x1 x2 => ProbabilityTheory.IndepFun x1 x2 μ) a))
  (hident : ∀ (r : ℕ), ProbabilityTheory.IdentDistrib (a r) (a (0 : ℕ)) μ μ) :
  ∀ᵐ (ω : Ω) ∂μ,
    Filter.Tendsto (fun R => Telescopic.mean (Telescopic.firstReplicates a R ω)) Filter.atTop
      (nhds (∫ (ω : Ω), a (0 : ℕ) ω ∂μ))
```

Rests on: `Telescopic.mean`, `Telescopic.firstReplicates`

### `Telescopic.ae_tendsto_sampleVariance`
<!-- Telescopic.ae_tendsto_sampleVariance | 10457867463139599116 | 18011853521008119829 -->

**The sample variance converges.** If the replicates are pairwise independent and identically
distributed with a finite second moment, then the sample variance of the first `R` converges to
the variance of one replicate with probability 1 as `R` grows.

```lean
Telescopic.ae_tendsto_sampleVariance.{u_1} {Ω : Type u_1} [MeasurableSpace Ω] {μ : MeasureTheory.Measure Ω}
  {a : ℕ → Ω → ℝ} [MeasureTheory.IsProbabilityMeasure μ] (ha : MeasureTheory.MemLp (a (0 : ℕ)) (2 : ENNReal) μ)
  (hind : Pairwise (Function.onFun (fun x1 x2 => ProbabilityTheory.IndepFun x1 x2 μ) a))
  (hident : ∀ (r : ℕ), ProbabilityTheory.IdentDistrib (a r) (a (0 : ℕ)) μ μ) :
  ∀ᵐ (ω : Ω) ∂μ,
    Filter.Tendsto (fun R => Telescopic.sampleVariance (Telescopic.firstReplicates a R ω)) Filter.atTop
      (nhds (ProbabilityTheory.variance (a (0 : ℕ)) μ))
```

Rests on: `Telescopic.sampleVariance`, `Telescopic.spread`, `Telescopic.mean`, `Telescopic.firstReplicates`

## Telescopic.Errors.LawQuantile

### `Telescopic.lawQuantile`
<!-- Telescopic.lawQuantile | 6887312357946669114 | 5787278166345475982 -->

The `ℓ`-quantile of a law on the real line: the infimum of the numbers `c` at which the
probability of `(-∞, c]` is at least `ℓ`.

```lean
Telescopic.lawQuantile (ν : MeasureTheory.Measure ℝ) (ℓ : ℝ) : ℝ :=
  sInf {c | ℓ ≤ ν.real (Set.Iic c)}
```

### `Telescopic.real_Iic_lawQuantile`
<!-- Telescopic.real_Iic_lawQuantile | 14709546395073868849 | 3830304524566222261 -->

For a law without atoms and `0 < ℓ < 1`, the probability up to the `ℓ`-quantile is `ℓ`.

```lean
Telescopic.real_Iic_lawQuantile {ν : MeasureTheory.Measure ℝ} [MeasureTheory.IsProbabilityMeasure ν] {ℓ : ℝ}
  [MeasureTheory.NullSingletonClass ν] (h0 : (0 : ℝ) < ℓ) (h1 : ℓ < (1 : ℝ)) :
  ν.real (Set.Iic (Telescopic.lawQuantile ν ℓ)) = ℓ
```

Rests on: `Telescopic.lawQuantile`

### `Telescopic.tendsto_lawQuantile`
<!-- Telescopic.tendsto_lawQuantile | 9069026109874621667 | 10535197327470364847 -->

**Convergence of quantiles.** Let the distribution functions of the laws `ν i` converge to that
of `ν` at every point. If the distribution function of `ν` exceeds `ℓ` at every point above its
`ℓ`-quantile, where `0 < ℓ < 1`, then the `ℓ`-quantiles of the `ν i` converge to that of `ν`.

```lean
Telescopic.tendsto_lawQuantile.{u_1} {ν : MeasureTheory.Measure ℝ} [MeasureTheory.IsProbabilityMeasure ν] {ℓ : ℝ}
  {ι : Type u_1} {l : Filter ι} {νs : ι → MeasureTheory.Measure ℝ}
  (hνs : ∀ᶠ (i : ι) in l, MeasureTheory.IsProbabilityMeasure (νs i))
  (h : ∀ (c : ℝ), Filter.Tendsto (fun i => (νs i).real (Set.Iic c)) l (nhds (ν.real (Set.Iic c)))) (h0 : (0 : ℝ) < ℓ)
  (h1 : ℓ < (1 : ℝ)) (hν : ∀ (c : ℝ), Telescopic.lawQuantile ν ℓ < c → ℓ < ν.real (Set.Iic c)) :
  Filter.Tendsto (fun i => Telescopic.lawQuantile (νs i) ℓ) l (nhds (Telescopic.lawQuantile ν ℓ))
```

Rests on: `Telescopic.lawQuantile`

## Telescopic.Errors.Interval

### `Telescopic.tendsto_coverage_of_scaled`
<!-- Telescopic.tendsto_coverage_of_scaled | 3415149134 | 1528873606010249705 -->

**Coverage in the limit.** Let the scaled error `D i` converge in distribution to a normal
variable with mean 0 and variance `σ²`, where `σ > 0`. Let the scaled error bar `V i` converge in
probability to `σ`, and let the multiplier `C i` converge in probability to the number `c`. Then
the probability of `|D i| ≤ C i * V i` converges to `P(|Z| ≤ c)` for `Z` standard normal. The index
`i` can be the number of replicates or any other parameter along which the limits hold.

```lean
Telescopic.tendsto_coverage_of_scaled.{u_1, u_2, u_3} {Ω : Type u_1} {Ω' : Type u_2} [MeasurableSpace Ω]
  [MeasurableSpace Ω'] {μ : MeasureTheory.Measure Ω} [MeasureTheory.IsProbabilityMeasure μ]
  {μ' : MeasureTheory.Measure Ω'} [MeasureTheory.IsProbabilityMeasure μ'] {ι : Type u_3} {l : Filter ι}
  [l.IsCountablyGenerated] {D V C : ι → Ω → ℝ} {c σ : ℝ} {Y : Ω' → ℝ} (hσ : (0 : ℝ) < σ)
  (hY : ProbabilityTheory.HasLaw Y (ProbabilityTheory.gaussianReal (0 : ℝ) (σ ^ (2 : ℕ)).toNNReal) μ')
  (hD : MeasureTheory.TendstoInDistribution D l Y (fun x => μ) μ')
  (hV : MeasureTheory.TendstoInMeasure μ V l fun x => σ) (hVm : ∀ (i : ι), AEMeasurable (V i) μ)
  (hC : MeasureTheory.TendstoInMeasure μ C l fun x => c) (hCm : ∀ (i : ι), AEMeasurable (C i) μ) :
  Filter.Tendsto (fun i => μ.real {ω | |D i ω| ≤ C i ω * V i ω}) l
    (nhds ((ProbabilityTheory.gaussianReal (0 : ℝ) (1 : NNReal)).real {z | |z| ≤ c}))
```

### `Telescopic.tendsto_coverage`
<!-- Telescopic.tendsto_coverage | 3319836777 | 6547812010436203528 -->

**Coverage of an estimate with an error bar.** Let `T R` be estimates of `θ` and `s R` their
error bars. If `√R (T R - θ)` converges in distribution to a normal variable with mean 0 and
variance `σ²`, where `σ > 0`, if `√R (s R)` converges in probability to `σ`, and if the multipliers
`c R` converge to `c`, then the probability that the interval `T R ± c R * s R` contains `θ`
converges to `P(|Z| ≤ c)` for `Z` standard normal.

```lean
Telescopic.tendsto_coverage.{u_1, u_2} {Ω : Type u_1} {Ω' : Type u_2} [MeasurableSpace Ω] [MeasurableSpace Ω']
  {μ : MeasureTheory.Measure Ω} [MeasureTheory.IsProbabilityMeasure μ] {μ' : MeasureTheory.Measure Ω'}
  [MeasureTheory.IsProbabilityMeasure μ'] {T s : ℕ → Ω → ℝ} {c : ℕ → ℝ} {θ c' σ : ℝ} {Y : Ω' → ℝ} (hσ : (0 : ℝ) < σ)
  (hY : ProbabilityTheory.HasLaw Y (ProbabilityTheory.gaussianReal (0 : ℝ) (σ ^ (2 : ℕ)).toNNReal) μ')
  (hT : MeasureTheory.TendstoInDistribution (fun R ω => √↑R * (T R ω - θ)) Filter.atTop Y (fun x => μ) μ')
  (hs : MeasureTheory.TendstoInMeasure μ (fun R ω => √↑R * s R ω) Filter.atTop fun x => σ)
  (hsm : ∀ (R : ℕ), AEMeasurable (s R) μ) (hc : Filter.Tendsto c Filter.atTop (nhds c')) :
  Filter.Tendsto (fun R => μ.real {ω | |T R ω - θ| ≤ c R * s R ω}) Filter.atTop
    (nhds ((ProbabilityTheory.gaussianReal (0 : ℝ) (1 : NNReal)).real {z | |z| ≤ c'}))
```

### `Telescopic.tendsto_coverage_sampleMean`
<!-- Telescopic.tendsto_coverage_sampleMean | 2450092464127729709 | 17152275873182103439 -->

**The interval of the code in the limit.** Let the replicates be independent and identically
distributed with the mean `θ` and a finite and positive variance. If the multipliers `c R`
converge to `c`, then the probability that the interval of the first `R` replicates, their mean
plus and minus `c R` times their standard error, contains `θ` converges to `P(|Z| ≤ c)` for `Z`
standard normal. In Mathlib the variance of a variable without a finite second moment is 0, so the
condition `Var[a 0; μ] ≠ 0` says that the variance is finite and positive.

```lean
Telescopic.tendsto_coverage_sampleMean.{u_1} {Ω : Type u_1} [MeasurableSpace Ω] {μ : MeasureTheory.Measure Ω}
  [MeasureTheory.IsProbabilityMeasure μ] {a : ℕ → Ω → ℝ} (hind : ProbabilityTheory.iIndepFun a μ)
  (hident : ∀ (r : ℕ), ProbabilityTheory.IdentDistrib (a r) (a (0 : ℕ)) μ μ)
  (hv : ProbabilityTheory.variance (a (0 : ℕ)) μ ≠ (0 : ℝ)) {θ : ℝ} (hθ : ∫ (ω : Ω), a (0 : ℕ) ω ∂μ = θ) {c : ℕ → ℝ}
  {c' : ℝ} (hc : Filter.Tendsto c Filter.atTop (nhds c')) :
  Filter.Tendsto
    (fun R =>
      μ.real
        {ω |
          |Telescopic.mean (Telescopic.firstReplicates a R ω) - θ| ≤
            c R * Telescopic.standardError (Telescopic.firstReplicates a R ω)})
    Filter.atTop (nhds ((ProbabilityTheory.gaussianReal (0 : ℝ) (1 : NNReal)).real {z | |z| ≤ c'}))
```

Rests on: `Telescopic.mean`, `Telescopic.firstReplicates`, `Telescopic.standardError`, `Telescopic.sampleVariance`, `Telescopic.spread`

## Telescopic.Errors.Student

### `Telescopic.studentRatio`
<!-- Telescopic.studentRatio | 13290357784847575188 | 1631875230769106346 -->

The ratio of the mean to the standard error. For standard normal values it is the statistic of
Student's t. It is 0 where the standard error is 0.

```lean
Telescopic.studentRatio.{u_1} {I : Type u_1} [Fintype I] (z : I → ℝ) : ℝ :=
  Telescopic.mean z / Telescopic.standardError z
```

Rests on: `Telescopic.mean`, `Telescopic.standardError`, `Telescopic.sampleVariance`, `Telescopic.spread`

### `Telescopic.normalReplicates`
<!-- Telescopic.normalReplicates | 2142024354461809506 | 9017709475581630832 -->

The joint law of independent standard normal values, one for each replicate.

```lean
Telescopic.normalReplicates.{u_2} (I : Type u_2) [Fintype I] : MeasureTheory.Measure (I → ℝ) :=
  MeasureTheory.Measure.pi fun x => ProbabilityTheory.gaussianReal (0 : ℝ) (1 : NNReal)
```

### `Telescopic.absStudentLaw`
<!-- Telescopic.absStudentLaw | 9703043337529001210 | 6382536849822335705 -->

The law of the absolute value of `studentRatio` for `R` independent standard normal values. For
`R ≥ 2` this is the law of `|T|` for `T` with Student's t distribution with `R - 1` degrees of
freedom, a classical fact that is not proved here.

```lean
Telescopic.absStudentLaw (R : ℕ) : MeasureTheory.Measure ℝ :=
  MeasureTheory.Measure.map (fun z => |Telescopic.studentRatio z|) (Telescopic.normalReplicates (Fin R))
```

Rests on: `Telescopic.studentRatio`, `Telescopic.mean`, `Telescopic.standardError`, `Telescopic.sampleVariance`, `Telescopic.spread`, `Telescopic.normalReplicates`

### `Telescopic.studentMultiplier`
<!-- Telescopic.studentMultiplier | 4218133357773866550 | 16175933873593767637 -->

The multiplier of the code for the confidence level `ℓ`, with `0 < ℓ < 1`, and `R ≥ 2`
replicates: the `ℓ`-quantile of `|T|`, where `T` has Student's t distribution with `R - 1` degrees
of freedom. As this distribution is symmetric and has no atoms, it is the quantile of `T` at
`(1 + ℓ) / 2`.

```lean
Telescopic.studentMultiplier (ℓ : ℝ) (R : ℕ) : ℝ :=
  Telescopic.lawQuantile (Telescopic.absStudentLaw R) ℓ
```

Rests on: `Telescopic.lawQuantile`, `Telescopic.absStudentLaw`, `Telescopic.studentRatio`, `Telescopic.mean`, `Telescopic.standardError`, `Telescopic.sampleVariance`, `Telescopic.spread`, `Telescopic.normalReplicates`

### `Telescopic.normalMultiplier`
<!-- Telescopic.normalMultiplier | 17659194332091028275 | 6347702947871372718 -->

The multiplier of the normal distribution for the confidence level `ℓ`: the `ℓ`-quantile of
`|Z|` for `Z` standard normal.

```lean
Telescopic.normalMultiplier (ℓ : ℝ) : ℝ :=
  Telescopic.lawQuantile (MeasureTheory.Measure.map (fun z => |z|) (ProbabilityTheory.gaussianReal (0 : ℝ) (1 : NNReal)))
  ℓ
```

Rests on: `Telescopic.lawQuantile`

### `Telescopic.measureReal_abs_sub_le_of_normal`
<!-- Telescopic.measureReal_abs_sub_le_of_normal | 3184792074497479084 | 14988822138101183316 -->

**The coverage for normal replicates with any multiplier.** Let `R ≥ 2` replicates be
independent and normal with the mean `θ` and the variance `v > 0`. Then the interval of the mean
plus and minus `c` standard errors contains `θ` with the probability `P(|T| ≤ c)`, where `T` has
Student's t distribution with `R - 1` degrees of freedom (see `absStudentLaw`). The number `c` is
fixed before the run.

```lean
Telescopic.measureReal_abs_sub_le_of_normal.{u_2} {Ω : Type u_2} [MeasurableSpace Ω] {μ : MeasureTheory.Measure Ω}
  {R : ℕ} (hR : (2 : ℕ) ≤ R) {a : Fin R → Ω → ℝ} (hind : ProbabilityTheory.iIndepFun a μ) {θ : ℝ} {v : NNReal}
  (hv : v ≠ (0 : NNReal)) (ha : ∀ (r : Fin R), ProbabilityTheory.HasLaw (a r) (ProbabilityTheory.gaussianReal θ v) μ)
  (c : ℝ) :
  μ.real {ω | |(Telescopic.mean fun r => a r ω) - θ| ≤ c * Telescopic.standardError fun r => a r ω} =
    (Telescopic.absStudentLaw R).real (Set.Iic c)
```

Rests on: `Telescopic.mean`, `Telescopic.standardError`, `Telescopic.sampleVariance`, `Telescopic.spread`, `Telescopic.absStudentLaw`, `Telescopic.studentRatio`, `Telescopic.normalReplicates`

### `Telescopic.measureReal_interval_of_normal`
<!-- Telescopic.measureReal_interval_of_normal | 16518780547123790937 | 268903692847670783 -->

**Exact intervals for normal replicates.** Let `R ≥ 2` replicates be independent and normal
with the mean `θ` and the variance `v > 0`. Then the interval of the code at the confidence level
`ℓ`, with `0 < ℓ < 1`, contains `θ` with the probability `ℓ`.

```lean
Telescopic.measureReal_interval_of_normal.{u_2} {Ω : Type u_2} [MeasurableSpace Ω] {μ : MeasureTheory.Measure Ω} {R : ℕ}
  (hR : (2 : ℕ) ≤ R) {a : Fin R → Ω → ℝ} (hind : ProbabilityTheory.iIndepFun a μ) {θ : ℝ} {v : NNReal}
  (hv : v ≠ (0 : NNReal)) (ha : ∀ (r : Fin R), ProbabilityTheory.HasLaw (a r) (ProbabilityTheory.gaussianReal θ v) μ)
  {ℓ : ℝ} (h0 : (0 : ℝ) < ℓ) (h1 : ℓ < (1 : ℝ)) :
  μ.real
      {ω |
        |(Telescopic.mean fun r => a r ω) - θ| ≤
          Telescopic.studentMultiplier ℓ R * Telescopic.standardError fun r => a r ω} =
    ℓ
```

Rests on: `Telescopic.mean`, `Telescopic.studentMultiplier`, `Telescopic.lawQuantile`, `Telescopic.absStudentLaw`, `Telescopic.studentRatio`, `Telescopic.standardError`, `Telescopic.sampleVariance`, `Telescopic.spread`, `Telescopic.normalReplicates`

### `Telescopic.measureReal_abs_le_normalMultiplier`
<!-- Telescopic.measureReal_abs_le_normalMultiplier | 10676075906345252612 | 4935022153192056129 -->

For `0 < ℓ < 1`, a standard normal variable `Z` satisfies `|Z| ≤ normalMultiplier ℓ` with the
probability `ℓ`.

```lean
Telescopic.measureReal_abs_le_normalMultiplier {ℓ : ℝ} (h0 : (0 : ℝ) < ℓ) (h1 : ℓ < (1 : ℝ)) :
  (ProbabilityTheory.gaussianReal (0 : ℝ) (1 : NNReal)).real {z | |z| ≤ Telescopic.normalMultiplier ℓ} = ℓ
```

Rests on: `Telescopic.normalMultiplier`, `Telescopic.lawQuantile`

### `Telescopic.measureReal_studentRatio_le`
<!-- Telescopic.measureReal_studentRatio_le | 1875315201619700092 | 2192310007639482872 -->

**The multiplier as a quantile of `T`.** Let `R ≥ 2` and `0 < ℓ < 1`, and let `T` be the ratio
of the mean to the standard error of `R` independent standard normal values. Then `T` is at most
the multiplier with the probability `(1 + ℓ) / 2`, the level at which the code takes the quantile
of Student's t.

```lean
Telescopic.measureReal_studentRatio_le {ℓ : ℝ} (h0 : (0 : ℝ) < ℓ) (h1 : ℓ < (1 : ℝ)) {R : ℕ} (hR : (2 : ℕ) ≤ R) :
  (Telescopic.normalReplicates (Fin R)).real {z | Telescopic.studentRatio z ≤ Telescopic.studentMultiplier ℓ R} =
    ((1 : ℝ) + ℓ) / (2 : ℝ)
```

Rests on: `Telescopic.normalReplicates`, `Telescopic.studentRatio`, `Telescopic.mean`, `Telescopic.standardError`, `Telescopic.sampleVariance`, `Telescopic.spread`, `Telescopic.studentMultiplier`, `Telescopic.lawQuantile`, `Telescopic.absStudentLaw`

### `Telescopic.exists_normal_replicates`
<!-- Telescopic.exists_normal_replicates | 487956973 | 3798261574769213560 -->

**An example that meets the conditions.** For every mean `θ` and every variance `v > 0` there
is a sequence of independent replicates with this normal law. They are identically distributed,
with the mean `θ` and a finite and positive variance, as the results on the coverage ask.

```lean
Telescopic.exists_normal_replicates (θ : ℝ) {v : NNReal} (hv : v ≠ (0 : NNReal)) :
  ∃ P,
    ProbabilityTheory.iIndepFun (fun r ω => ω r) P ∧
      (∀ (r : ℕ), ProbabilityTheory.HasLaw (fun ω => ω r) (ProbabilityTheory.gaussianReal θ v) P) ∧
        (∀ (r : ℕ), ProbabilityTheory.IdentDistrib (fun ω => ω r) (fun ω => ω (0 : ℕ)) P P) ∧
          ∫ (ω : ℕ → ℝ), ω (0 : ℕ) ∂P = θ ∧ ProbabilityTheory.variance (fun ω => ω (0 : ℕ)) P ≠ (0 : ℝ)
```

### `Telescopic.tendsto_studentMultiplier`
<!-- Telescopic.tendsto_studentMultiplier | 7153366851462369804 | 9565724825997408144 -->

**The multiplier of the code in the limit.** As the number of replicates grows, the multiplier
at the confidence level `ℓ`, with `0 < ℓ < 1`, converges to the multiplier of the normal
distribution. The proof applies `tendsto_coverage_sampleMean` to normal replicates.

```lean
Telescopic.tendsto_studentMultiplier {ℓ : ℝ} (h0 : (0 : ℝ) < ℓ) (h1 : ℓ < (1 : ℝ)) :
  Filter.Tendsto (Telescopic.studentMultiplier ℓ) Filter.atTop (nhds (Telescopic.normalMultiplier ℓ))
```

Rests on: `Telescopic.studentMultiplier`, `Telescopic.lawQuantile`, `Telescopic.absStudentLaw`, `Telescopic.studentRatio`, `Telescopic.mean`, `Telescopic.standardError`, `Telescopic.sampleVariance`, `Telescopic.spread`, `Telescopic.normalReplicates`, `Telescopic.normalMultiplier`

### `Telescopic.tendsto_coverage_studentMultiplier`
<!-- Telescopic.tendsto_coverage_studentMultiplier | 14581195727250083478 | 12997859262780394744 -->

**The interval of the code reaches its confidence level.** Let the replicates be independent
and identically distributed with the mean `θ` and a finite and positive variance. Then the
probability that the interval of the first `R` replicates at the confidence level `ℓ`, with
`0 < ℓ < 1`, contains `θ` converges to `ℓ` as `R` grows. In Mathlib the variance of a variable
without a finite second moment is 0, so the condition `Var[a 0; μ] ≠ 0` says that the variance is
finite and positive.

```lean
Telescopic.tendsto_coverage_studentMultiplier.{u_2} {Ω : Type u_2} [MeasurableSpace Ω] {μ : MeasureTheory.Measure Ω}
  {a : ℕ → Ω → ℝ} (hind : ProbabilityTheory.iIndepFun a μ)
  (hident : ∀ (r : ℕ), ProbabilityTheory.IdentDistrib (a r) (a (0 : ℕ)) μ μ)
  (hv : ProbabilityTheory.variance (a (0 : ℕ)) μ ≠ (0 : ℝ)) {θ : ℝ} (hθ : ∫ (ω : Ω), a (0 : ℕ) ω ∂μ = θ) {ℓ : ℝ}
  (h0 : (0 : ℝ) < ℓ) (h1 : ℓ < (1 : ℝ)) :
  Filter.Tendsto
    (fun R =>
      μ.real
        {ω |
          |Telescopic.mean (Telescopic.firstReplicates a R ω) - θ| ≤
            Telescopic.studentMultiplier ℓ R * Telescopic.standardError (Telescopic.firstReplicates a R ω)})
    Filter.atTop (nhds ℓ)
```

Rests on: `Telescopic.mean`, `Telescopic.firstReplicates`, `Telescopic.studentMultiplier`, `Telescopic.lawQuantile`, `Telescopic.absStudentLaw`, `Telescopic.studentRatio`, `Telescopic.standardError`, `Telescopic.sampleVariance`, `Telescopic.spread`, `Telescopic.normalReplicates`

## Telescopic.Errors.Covariance

### `Telescopic.sampleCovariance`
<!-- Telescopic.sampleCovariance | 940346424030683648 | 14521380238428730552 -->

The sample covariance of two columns: the sum over the replicates of the products of the
distances to the two means, divided by the number of replicates less 1.

```lean
Telescopic.sampleCovariance.{u_1} {I : Type u_1} [Fintype I] (x y : I → ℝ) : ℝ :=
  (∑ r, (x r - Telescopic.mean x) * (y r - Telescopic.mean y)) / (↑(Fintype.card I) - (1 : ℝ))
```

Rests on: `Telescopic.mean`

### `Telescopic.unbiasedCovariance`
<!-- Telescopic.unbiasedCovariance | 6540156091103494919 | 7875222230611401448 -->

The estimate of the code for the covariance of `h_j` and `h_k` under the target. `first r j` is
the value `a_{r,j}`, and `second` holds the means over the replicates of the values `b_{r,jk}`. The
code averages `second` with its transpose, which changes nothing when `second` is symmetric.

```lean
Telescopic.unbiasedCovariance.{u_1, u_2} {I : Type u_1} {K : Type u_2} [Fintype I] (first : I → K → ℝ)
  (second : K → K → ℝ) (j k : K) : ℝ :=
  ((second j k + second k j) / (2 : ℝ) - (Telescopic.mean fun r => first r j) * Telescopic.mean fun r => first r k) +
  (Telescopic.sampleCovariance (fun r => first r j) fun r => first r k) / ↑(Fintype.card I)
```

Rests on: `Telescopic.mean`, `Telescopic.sampleCovariance`

### `Telescopic.unbiasedVariance`
<!-- Telescopic.unbiasedVariance | 4857461721405014401 | 11976005049435821478 -->

The estimate of the code for the variance of `h_j` under the target. `second j` is the mean over
the replicates of the estimates of the expectation of `h_j²`.

```lean
Telescopic.unbiasedVariance.{u_1, u_2} {I : Type u_1} {K : Type u_2} [Fintype I] (first : I → K → ℝ) (second : K → ℝ)
  (j : K) : ℝ :=
  second j - (Telescopic.mean fun r => first r j) ^ (2 : ℕ) +
  (Telescopic.sampleVariance fun r => first r j) / ↑(Fintype.card I)
```

Rests on: `Telescopic.mean`, `Telescopic.sampleVariance`, `Telescopic.spread`

### `Telescopic.unbiasedVariance_eq`
<!-- Telescopic.unbiasedVariance_eq | 14717804127238647949 | 5935592294793563707 -->

The variance estimate of the code is the diagonal of its covariance estimate.

```lean
Telescopic.unbiasedVariance_eq.{u_1, u_2} {I : Type u_1} {K : Type u_2} [Fintype I] (first : I → K → ℝ)
  (second : K → K → ℝ) (j : K) :
  Telescopic.unbiasedVariance first (fun j => second j j) j = Telescopic.unbiasedCovariance first second j j
```

Rests on: `Telescopic.unbiasedVariance`, `Telescopic.mean`, `Telescopic.sampleVariance`, `Telescopic.spread`, `Telescopic.unbiasedCovariance`, `Telescopic.sampleCovariance`

### `Telescopic.mul_sampleMean_sub_sampleCovariance`
<!-- Telescopic.mul_sampleMean_sub_sampleCovariance | 6042183378584955403 | 8613354043624477533 -->

**The correction removes the products within a replicate.** For `R ≥ 2` replicates, the product
of the two means less the sample covariance divided by `R` is the sum of the products `x_r y_s` over
the pairs of different replicates, divided by their number `R (R - 1)`.

```lean
Telescopic.mul_sampleMean_sub_sampleCovariance.{u_1} {I : Type u_1} [Fintype I] (hI : (2 : ℕ) ≤ Fintype.card I)
  (x y : I → ℝ) :
  Telescopic.mean x * Telescopic.mean y - Telescopic.sampleCovariance x y / ↑(Fintype.card I) =
    (∑ r, ∑ s ∈ Finset.univ.erase r, x r * y s) / (↑(Fintype.card I) * (↑(Fintype.card I) - (1 : ℝ)))
```

Rests on: `Telescopic.mean`, `Telescopic.sampleCovariance`

### `Telescopic.integral_mul_sampleMean_sub`
<!-- Telescopic.integral_mul_sampleMean_sub | 12407199101820843684 | 6017818914634512431 -->

**The product of two expectations.** Let there be `R ≥ 2` replicates whose values `a r` and
`a' r` are integrable with the means `α` and `α'`, and let `a r` and `a' s` be independent for
different replicates `r` and `s`. Then the product of the two means over the replicates, less the
sample covariance divided by `R`, is integrable with the mean `α α'`. Nothing is asked of the
product of `a r` and `a' r` from one replicate.

```lean
Telescopic.integral_mul_sampleMean_sub.{u_1, u_3} {I : Type u_1} {Ω : Type u_3} [Fintype I] [MeasurableSpace Ω]
  {μ : MeasureTheory.Measure Ω} (hI : (2 : ℕ) ≤ Fintype.card I) {a a' : I → Ω → ℝ} {α α' : ℝ}
  (ha : ∀ (r : I), MeasureTheory.Integrable (a r) μ) (ha' : ∀ (r : I), MeasureTheory.Integrable (a' r) μ)
  (hind : ∀ (r s : I), r ≠ s → ProbabilityTheory.IndepFun (a r) (a' s) μ) (hα : ∀ (r : I), ∫ (ω : Ω), a r ω ∂μ = α)
  (hα' : ∀ (r : I), ∫ (ω : Ω), a' r ω ∂μ = α') :
  MeasureTheory.Integrable
      (fun ω =>
        ((Telescopic.mean fun r => a r ω) * Telescopic.mean fun r => a' r ω) -
          (Telescopic.sampleCovariance (fun r => a r ω) fun r => a' r ω) / ↑(Fintype.card I))
      μ ∧
    ∫ (ω : Ω),
        ((Telescopic.mean fun r => a r ω) * Telescopic.mean fun r => a' r ω) -
          (Telescopic.sampleCovariance (fun r => a r ω) fun r => a' r ω) / ↑(Fintype.card I) ∂μ =
      α * α'
```

Rests on: `Telescopic.mean`, `Telescopic.sampleCovariance`

### `Telescopic.integral_unbiasedCovariance`
<!-- Telescopic.integral_unbiasedCovariance | 8805799904447486997 | 5682625666685852612 -->

**The covariance estimate is unbiased.** Let there be `R ≥ 2` replicates. Let `a r ω j` be the
estimate of replicate `r` for the expectation of `h_j`, integrable with the mean `α j`, and let
`b r ω j k` be its estimate for the expectation of `h_j h_k`, integrable with the mean `β j k`,
where `β j k = β k j`. Let the vectors `a r` of different replicates be independent. Then the
estimate of the code for the pair `j, k` is integrable with the mean `β j k - α j α k`. This is the
covariance of `h_j` and `h_k` under the target when each replicate is unbiased. The values `a r` and
`b r` of one replicate may depend on each other, and no second moment is needed.

```lean
Telescopic.integral_unbiasedCovariance.{u_1, u_2, u_3} {I : Type u_1} {K : Type u_2} {Ω : Type u_3} [Fintype I]
  [MeasurableSpace Ω] {μ : MeasureTheory.Measure Ω} (hI : (2 : ℕ) ≤ Fintype.card I) {a : I → Ω → K → ℝ}
  {b : I → Ω → K → K → ℝ} {α : K → ℝ} {β : K → K → ℝ}
  (hind : Pairwise fun x1 x2 => ProbabilityTheory.IndepFun (a x1) (a x2) μ)
  (ha : ∀ (r : I) (j : K), MeasureTheory.Integrable (fun ω => a r ω j) μ)
  (hb : ∀ (r : I) (j k : K), MeasureTheory.Integrable (fun ω => b r ω j k) μ)
  (hα : ∀ (r : I) (j : K), ∫ (ω : Ω), a r ω j ∂μ = α j) (hβ : ∀ (r : I) (j k : K), ∫ (ω : Ω), b r ω j k ∂μ = β j k)
  (hsymm : ∀ (j k : K), β j k = β k j) (j k : K) :
  MeasureTheory.Integrable
      (fun ω => Telescopic.unbiasedCovariance (fun r => a r ω) (fun j k => Telescopic.mean fun r => b r ω j k) j k) μ ∧
    ∫ (ω : Ω), Telescopic.unbiasedCovariance (fun r => a r ω) (fun j k => Telescopic.mean fun r => b r ω j k) j k ∂μ =
      β j k - α j * α k
```

Rests on: `Telescopic.unbiasedCovariance`, `Telescopic.mean`, `Telescopic.sampleCovariance`

### `Telescopic.integral_unbiasedCovariance_eq_covariance`
<!-- Telescopic.integral_unbiasedCovariance_eq_covariance | 10761966643070071779 | 3242287970805356025 -->

**The covariance under the target.** Let `π` be a probability measure and let `h_j` have finite
second moments under `π`. Let there be `R ≥ 2` replicates, whose estimates `a r` of `h` and `b r` of
the products `h_j h_k` are integrable and unbiased. The mean of `a r` is `∫ h ∂π`, and that of `b r`
is `∫ h_j h_k ∂π`. Let the vectors `a r` of different replicates be independent. Then the estimate
of the code for the pair `j, k` is integrable, and its mean is the covariance of `h_j` and `h_k`
under `π`. `IsReplicate.memLp_and_integral` with `q = 1`, applied to `h` and to the products, gives
the conditions on one replicate. They also hold when a replicate is one draw `x` from `π` with
`a r = h x` and `b r = h_j(x) h_k(x)`, which the example below proves.

```lean
Telescopic.integral_unbiasedCovariance_eq_covariance.{u_1, u_2, u_3, u_4} {I : Type u_1} {K : Type u_2} {Ω : Type u_3}
  [Fintype I] [MeasurableSpace Ω] {μ : MeasureTheory.Measure Ω} [Fintype K] {E : Type u_4} [MeasurableSpace E]
  {π : MeasureTheory.Measure E} [MeasureTheory.IsProbabilityMeasure π] {h : E → K → ℝ}
  (hh : ∀ (j : K), MeasureTheory.MemLp (fun x => h x j) (2 : ENNReal) π) (hI : (2 : ℕ) ≤ Fintype.card I)
  {a : I → Ω → K → ℝ} {b : I → Ω → K → K → ℝ} (hind : Pairwise fun x1 x2 => ProbabilityTheory.IndepFun (a x1) (a x2) μ)
  (ha : ∀ (r : I), MeasureTheory.Integrable (a r) μ ∧ ∫ (ω : Ω), a r ω ∂μ = ∫ (x : E), h x ∂π)
  (hb : ∀ (r : I), MeasureTheory.Integrable (b r) μ ∧ ∫ (ω : Ω), b r ω ∂μ = ∫ (x : E) (j : K) (k : K), h x j * h x k ∂π)
  (j k : K) :
  MeasureTheory.Integrable
      (fun ω => Telescopic.unbiasedCovariance (fun r => a r ω) (fun j k => Telescopic.mean fun r => b r ω j k) j k) μ ∧
    ∫ (ω : Ω), Telescopic.unbiasedCovariance (fun r => a r ω) (fun j k => Telescopic.mean fun r => b r ω j k) j k ∂μ =
      ProbabilityTheory.covariance (fun x => h x j) (fun x => h x k) π
```

Rests on: `Telescopic.unbiasedCovariance`, `Telescopic.mean`, `Telescopic.sampleCovariance`

## Telescopic.Errors.Small

### `Telescopic.measureReal_forall_notMem`
<!-- Telescopic.measureReal_forall_notMem | 680751974 | 9430454290169624057 -->

**A rare event can be absent from a run.** Let the values of the replicates be independent, and
let each fall in the set `s` with the probability `p`. Then none of `R` replicates falls in `s` with
the probability `(1 - p) ^ R`.

```lean
Telescopic.measureReal_forall_notMem.{u_1, u_2, u_3} {I : Type u_1} {Ω : Type u_2} {E : Type u_3} [Fintype I]
  [MeasurableSpace Ω] [MeasurableSpace E] {μ : MeasureTheory.Measure Ω} {X : I → Ω → E}
  (hind : ProbabilityTheory.iIndepFun X μ) (hX : ∀ (r : I), AEMeasurable (X r) μ) {s : Set E} (hs : MeasurableSet s)
  {p : ℝ} (hp : ∀ (r : I), μ.real {ω | X r ω ∈ s} = p) :
  μ.real {ω | ∀ (r : I), X r ω ∉ s} = ((1 : ℝ) - p) ^ Fintype.card I
```

### `Telescopic.twoPoint`
<!-- Telescopic.twoPoint | 12242577442464264035 | 1361614888565878549 -->

The law on the points 0 and 1 that gives 1 the probability `p`.

```lean
Telescopic.twoPoint (p : ℝ) : MeasureTheory.Measure ℝ :=
  ENNReal.ofReal ((1 : ℝ) - p) • MeasureTheory.Measure.dirac (0 : ℝ) +
  ENNReal.ofReal p • MeasureTheory.Measure.dirac (1 : ℝ)
```

### `Telescopic.exists_coverage_le`
<!-- Telescopic.exists_coverage_le | 6149895873811479036 | 1135074759487127546 -->

**No number of replicates is enough for every law.** For every `R ≥ 1` and `ε > 0` there is a
probability `p` strictly between 0 and 1 for which the following holds. The law on the points 0 and
1 that gives 1 the probability `p` has the mean `p` and the variance `p (1 - p) > 0`. For `R`
independent replicates with this law, the interval of the mean plus and minus `c` standard errors
contains `p` with probability at most `ε`, for every multiplier `c`, which may depend on the
replicates. The probability is an outer measure when `c` is not measurable.

```lean
Telescopic.exists_coverage_le {R : ℕ} (hR₁ : (1 : ℕ) ≤ R) {ε : ℝ} (hε : (0 : ℝ) < ε) :
  ∃ p,
    (0 : ℝ) < p ∧
      p < (1 : ℝ) ∧
        ∫ (x : ℝ), x ∂Telescopic.twoPoint p = p ∧
          ProbabilityTheory.variance id (Telescopic.twoPoint p) = p * ((1 : ℝ) - p) ∧
            ∀ (c : (Fin R → ℝ) → ℝ),
              (MeasureTheory.Measure.pi fun x => Telescopic.twoPoint p).real
                  {x | |Telescopic.mean x - p| ≤ c x * Telescopic.standardError x} ≤
                ε
```

Rests on: `Telescopic.twoPoint`, `Telescopic.mean`, `Telescopic.standardError`, `Telescopic.sampleVariance`, `Telescopic.spread`

## Telescopic.Errors.Maximal

### `Telescopic.pastFiltration`
<!-- Telescopic.pastFiltration | 17006399754485664734 | 13795160131774876758 -->

The events that the first `n` variables of the sequence determine.

```lean
Telescopic.pastFiltration.{u_1} {Ω : Type u_1} [MeasurableSpace Ω] (X : ℕ → Ω → ℝ) (hX : ∀ (r : ℕ), Measurable (X r)) :
  MeasureTheory.Filtration ℕ inst✝ :=
  { seq := fun n => MeasurableSpace.comap (fun ω r => X (↑r) ω) inferInstance, mono' := ⋯, le' := ⋯ }
```

### `Telescopic.measureReal_exists_abs_sum_le`
<!-- Telescopic.measureReal_exists_abs_sum_le | 3235262769 | 13717051727133120296 -->

**Kolmogorov's maximal inequality.** Let the variables `X r` be independent, with the mean 0
and the variance `v`. Then for every `ε > 0`, the probability that the absolute value of some sum of
the first `j ≤ n` variables reaches `ε` is at most `n v / ε²`.

```lean
Telescopic.measureReal_exists_abs_sum_le.{u_1} {Ω : Type u_1} [MeasurableSpace Ω] {μ : MeasureTheory.Measure Ω}
  {X : ℕ → Ω → ℝ} (hX : ∀ (r : ℕ), Measurable (X r)) (h2 : ∀ (r : ℕ), MeasureTheory.MemLp (X r) (2 : ENNReal) μ)
  (hind : ProbabilityTheory.iIndepFun X μ) (h0 : ∀ (r : ℕ), ∫ (ω : Ω), X r ω ∂μ = (0 : ℝ)) {v : ℝ}
  (hv : ∀ (r : ℕ), ProbabilityTheory.variance (X r) μ = v) (n : ℕ) {ε : ℝ} (hε : (0 : ℝ) < ε) :
  μ.real {ω | ∃ j ≤ n, ε ≤ |∑ r ∈ Finset.range j, X r ω|} ≤ ↑n * v / ε ^ (2 : ℕ)
```

## Telescopic.Errors.Anscombe

### `Telescopic.tendstoInMeasure_sum_sub`
<!-- Telescopic.tendstoInMeasure_sum_sub | 958091879 | 11195489573386832557 -->

**Sums at a random time.** Let the variables `X r` be independent with the mean 0 and the same
finite variance. If the numbers `k n` grow without bound and the random numbers `N n / k n` converge
to 1 in probability, then the sums of the first `N n` and of the first `k n` variables, both divided
by `√(k n)`, differ by an amount that converges to 0 in probability.

```lean
Telescopic.tendstoInMeasure_sum_sub.{u_1} {Ω : Type u_1} [MeasurableSpace Ω] {μ : MeasureTheory.Measure Ω}
  {X : ℕ → Ω → ℝ} (hX : ∀ (r : ℕ), Measurable (X r)) (h2 : ∀ (r : ℕ), MeasureTheory.MemLp (X r) (2 : ENNReal) μ)
  (hind : ProbabilityTheory.iIndepFun X μ) (h0 : ∀ (r : ℕ), ∫ (ω : Ω), X r ω ∂μ = (0 : ℝ)) {v : ℝ}
  (hv : ∀ (r : ℕ), ProbabilityTheory.variance (X r) μ = v) {N : ℕ → Ω → ℕ} {k : ℕ → ℕ}
  (hk : Filter.Tendsto k Filter.atTop Filter.atTop)
  (hN : MeasureTheory.TendstoInMeasure μ (fun n ω => ↑(N n ω) / ↑(k n)) Filter.atTop fun x => (1 : ℝ)) :
  MeasureTheory.TendstoInMeasure μ
    (fun n ω => (√↑(k n))⁻¹ * ∑ r ∈ Finset.range (N n ω), X r ω - (√↑(k n))⁻¹ * ∑ r ∈ Finset.range (k n), X r ω)
    Filter.atTop fun x => (0 : ℝ)
```

### `Telescopic.tendsto_coverage_random`
<!-- Telescopic.tendsto_coverage_random | 1897378503654592044 | 17923033661241118504 -->

**Coverage after a random number of replicates.** Let the replicates be independent and
identically distributed with the mean `θ` and a finite and positive variance. Let `N n` be random
numbers of replicates, at least 1 for large `n`, which may depend on the replicates, and let `k n`
be fixed numbers that grow without bound. If `N n / k n` converges to 1 with probability 1, and the
multipliers `c R` converge to `c` as `R` grows, then the probability that the interval of the first
`N n` replicates, with the multiplier `c (N n)`, contains `θ` converges to `P(|Z| ≤ c)` for `Z`
standard normal.

```lean
Telescopic.tendsto_coverage_random.{u_1} {Ω : Type u_1} [MeasurableSpace Ω] {μ : MeasureTheory.Measure Ω}
  {a : ℕ → Ω → ℝ} {θ : ℝ} (ha : ∀ (r : ℕ), Measurable (a r)) (hind : ProbabilityTheory.iIndepFun a μ)
  (hident : ∀ (r : ℕ), ProbabilityTheory.IdentDistrib (a r) (a (0 : ℕ)) μ μ)
  (hv : ProbabilityTheory.variance (a (0 : ℕ)) μ ≠ (0 : ℝ)) (hθ : ∫ (ω : Ω), a (0 : ℕ) ω ∂μ = θ) {N : ℕ → Ω → ℕ}
  (hNm : ∀ (n : ℕ), Measurable (N n)) {k : ℕ → ℕ} (hk : Filter.Tendsto k Filter.atTop Filter.atTop)
  (hN : ∀ᵐ (ω : Ω) ∂μ, Filter.Tendsto (fun n => ↑(N n ω) / ↑(k n)) Filter.atTop (nhds (1 : ℝ)))
  (hN1 : ∀ᶠ (n : ℕ) in Filter.atTop, ∀ᵐ (ω : Ω) ∂μ, (1 : ℕ) ≤ N n ω) {c : ℕ → ℝ} {c' : ℝ}
  (hc : Filter.Tendsto c Filter.atTop (nhds c')) :
  Filter.Tendsto
    (fun n =>
      μ.real
        {ω |
          |Telescopic.mean (Telescopic.firstReplicates a (N n ω) ω) - θ| ≤
            c (N n ω) * Telescopic.standardError (Telescopic.firstReplicates a (N n ω) ω)})
    Filter.atTop (nhds ((ProbabilityTheory.gaussianReal (0 : ℝ) (1 : NNReal)).real {z | |z| ≤ c'}))
```

Rests on: `Telescopic.mean`, `Telescopic.firstReplicates`, `Telescopic.standardError`, `Telescopic.sampleVariance`, `Telescopic.spread`

## Telescopic.Errors.Stopping

### `Telescopic.stoppingNumber`
<!-- Telescopic.stoppingNumber | 8969044533911931621 | 6197246410697730735 -->

The number of replicates at which the run stops: the first `R ≥ R₀` at which the standard error
of the first `R` replicates is at most `w`, and 0 if there is none.

```lean
Telescopic.stoppingNumber.{u_1} {Ω : Type u_1} (a : ℕ → Ω → ℝ) (R₀ : ℕ) (w : ℝ) (ω : Ω) : ℕ :=
  sInf {R | R₀ ≤ R ∧ Telescopic.standardError (Telescopic.firstReplicates a R ω) ≤ w}
```

Rests on: `Telescopic.standardError`, `Telescopic.sampleVariance`, `Telescopic.spread`, `Telescopic.mean`, `Telescopic.firstReplicates`

### `Telescopic.tendsto_coverage_stoppingNumber`
<!-- Telescopic.tendsto_coverage_stoppingNumber | 623673303510519621 | 5788912388914154028 -->

**Stopping when the error bar is small, for values without atoms.** Let the replicates be
independent and identically distributed with the mean `θ` and a finite and positive variance, and
let no single value have a positive probability. The run stops at the first `N ≥ R₀` at which the
standard error is at most `w`, with a fixed minimum `R₀ ≥ 2`. If the multipliers `c R` converge to
`c` as `R` grows, then the probability that the interval of these `N` replicates, with the
multiplier `c N`, contains `θ` converges to `P(|Z| ≤ c)` for `Z` standard normal, as `w > 0` goes to
0.

```lean
Telescopic.tendsto_coverage_stoppingNumber.{u_1} {Ω : Type u_1} [MeasurableSpace Ω] {μ : MeasureTheory.Measure Ω}
  {a : ℕ → Ω → ℝ} {θ : ℝ} (ha : ∀ (r : ℕ), Measurable (a r)) (hind : ProbabilityTheory.iIndepFun a μ)
  (hident : ∀ (r : ℕ), ProbabilityTheory.IdentDistrib (a r) (a (0 : ℕ)) μ μ)
  [MeasureTheory.NullSingletonClass (MeasureTheory.Measure.map (a (0 : ℕ)) μ)]
  (hv : ProbabilityTheory.variance (a (0 : ℕ)) μ ≠ (0 : ℝ)) (hθ : ∫ (ω : Ω), a (0 : ℕ) ω ∂μ = θ) {R₀ : ℕ}
  (hR₀ : (2 : ℕ) ≤ R₀) {c : ℕ → ℝ} {c' : ℝ} (hc : Filter.Tendsto c Filter.atTop (nhds c')) :
  Filter.Tendsto
    (fun w =>
      μ.real
        {ω |
          |Telescopic.mean (Telescopic.firstReplicates a (Telescopic.stoppingNumber a R₀ w ω) ω) - θ| ≤
            c (Telescopic.stoppingNumber a R₀ w ω) *
              Telescopic.standardError (Telescopic.firstReplicates a (Telescopic.stoppingNumber a R₀ w ω) ω)})
    (nhdsWithin (0 : ℝ) (Set.Ioi (0 : ℝ)))
    (nhds ((ProbabilityTheory.gaussianReal (0 : ℝ) (1 : NNReal)).real {z | |z| ≤ c'}))
```

Rests on: `Telescopic.mean`, `Telescopic.stoppingNumber`, `Telescopic.standardError`, `Telescopic.sampleVariance`, `Telescopic.spread`, `Telescopic.firstReplicates`

### `Telescopic.tendsto_coverage_stoppingNumber_of_growing`
<!-- Telescopic.tendsto_coverage_stoppingNumber_of_growing | 2308657392680227122 | 2640545973673510459 -->

**Stopping when the error bar is small, with a growing minimum.** Let the replicates be
independent and identically distributed with the mean `θ` and a finite and positive variance. The
run stops at the first `N ≥ R₀ w` at which the standard error is at most `w`. Let the minimum `R₀ w`
grow without bound and `R₀ w * w²` go to 0 as `w > 0` goes to 0, as they do when `R₀ w` is `1 / w`
rounded up. If the multipliers `c R` converge to `c` as `R` grows, then the probability that the
interval of these `N` replicates, with the multiplier `c N`, contains `θ` converges to
`P(|Z| ≤ c)` for `Z` standard normal. The values may have atoms.

```lean
Telescopic.tendsto_coverage_stoppingNumber_of_growing.{u_1} {Ω : Type u_1} [MeasurableSpace Ω]
  {μ : MeasureTheory.Measure Ω} {a : ℕ → Ω → ℝ} {θ : ℝ} (ha : ∀ (r : ℕ), Measurable (a r))
  (hind : ProbabilityTheory.iIndepFun a μ) (hident : ∀ (r : ℕ), ProbabilityTheory.IdentDistrib (a r) (a (0 : ℕ)) μ μ)
  (hv : ProbabilityTheory.variance (a (0 : ℕ)) μ ≠ (0 : ℝ)) (hθ : ∫ (ω : Ω), a (0 : ℕ) ω ∂μ = θ) {R₀ : ℝ → ℕ}
  (hR₀ : Filter.Tendsto R₀ (nhdsWithin (0 : ℝ) (Set.Ioi (0 : ℝ))) Filter.atTop)
  (hR₀' : Filter.Tendsto (fun w => ↑(R₀ w) * w ^ (2 : ℕ)) (nhdsWithin (0 : ℝ) (Set.Ioi (0 : ℝ))) (nhds (0 : ℝ)))
  {c : ℕ → ℝ} {c' : ℝ} (hc : Filter.Tendsto c Filter.atTop (nhds c')) :
  Filter.Tendsto
    (fun w =>
      μ.real
        {ω |
          |Telescopic.mean (Telescopic.firstReplicates a (Telescopic.stoppingNumber a (R₀ w) w ω) ω) - θ| ≤
            c (Telescopic.stoppingNumber a (R₀ w) w ω) *
              Telescopic.standardError (Telescopic.firstReplicates a (Telescopic.stoppingNumber a (R₀ w) w ω) ω)})
    (nhdsWithin (0 : ℝ) (Set.Ioi (0 : ℝ)))
    (nhds ((ProbabilityTheory.gaussianReal (0 : ℝ) (1 : NNReal)).real {z | |z| ≤ c'}))
```

Rests on: `Telescopic.mean`, `Telescopic.stoppingNumber`, `Telescopic.standardError`, `Telescopic.sampleVariance`, `Telescopic.spread`, `Telescopic.firstReplicates`

### `Telescopic.tendsto_coverage_stoppingNumber_studentMultiplier`
<!-- Telescopic.tendsto_coverage_stoppingNumber_studentMultiplier | 4429643164181151733 | 3396804793870116477 -->

**The interval of the code after stopping.** Under the conditions of
`tendsto_coverage_stoppingNumber`, the probability that the interval of the code at the confidence
level `ℓ`, with `0 < ℓ < 1`, contains `θ` at the number of replicates at which the run stops
converges to `ℓ` as `w > 0` goes to 0.

```lean
Telescopic.tendsto_coverage_stoppingNumber_studentMultiplier.{u_1} {Ω : Type u_1} [MeasurableSpace Ω]
  {μ : MeasureTheory.Measure Ω} {a : ℕ → Ω → ℝ} {θ : ℝ} (ha : ∀ (r : ℕ), Measurable (a r))
  (hind : ProbabilityTheory.iIndepFun a μ) (hident : ∀ (r : ℕ), ProbabilityTheory.IdentDistrib (a r) (a (0 : ℕ)) μ μ)
  [MeasureTheory.NullSingletonClass (MeasureTheory.Measure.map (a (0 : ℕ)) μ)]
  (hv : ProbabilityTheory.variance (a (0 : ℕ)) μ ≠ (0 : ℝ)) (hθ : ∫ (ω : Ω), a (0 : ℕ) ω ∂μ = θ) {R₀ : ℕ}
  (hR₀ : (2 : ℕ) ≤ R₀) {ℓ : ℝ} (h0 : (0 : ℝ) < ℓ) (h1 : ℓ < (1 : ℝ)) :
  Filter.Tendsto
    (fun w =>
      μ.real
        {ω |
          |Telescopic.mean (Telescopic.firstReplicates a (Telescopic.stoppingNumber a R₀ w ω) ω) - θ| ≤
            Telescopic.studentMultiplier ℓ (Telescopic.stoppingNumber a R₀ w ω) *
              Telescopic.standardError (Telescopic.firstReplicates a (Telescopic.stoppingNumber a R₀ w ω) ω)})
    (nhdsWithin (0 : ℝ) (Set.Ioi (0 : ℝ))) (nhds ℓ)
```

Rests on: `Telescopic.mean`, `Telescopic.stoppingNumber`, `Telescopic.standardError`, `Telescopic.sampleVariance`, `Telescopic.spread`, `Telescopic.firstReplicates`, `Telescopic.studentMultiplier`, `Telescopic.lawQuantile`, `Telescopic.absStudentLaw`, `Telescopic.studentRatio`, `Telescopic.normalReplicates`

### `Telescopic.coverage_stoppingNumber_le`
<!-- Telescopic.coverage_stoppingNumber_le | 11418333929654205835 | 11069350539232818364 -->

**With atoms and a fixed minimum the rule can fail.** Let the replicates be independent, and let
each take a value `x ≠ θ` with the probability `p`. The run stops at the first `N ≥ R₀` at which
the standard error is at most `w`, with `R₀ ≥ 1`. Then the probability that the interval of these
`N` replicates contains `θ` is at most `1 - p ^ R₀`, for every `w ≥ 0` and all multipliers.

```lean
Telescopic.coverage_stoppingNumber_le.{u_1} {Ω : Type u_1} [MeasurableSpace Ω] {μ : MeasureTheory.Measure Ω}
  {a : ℕ → Ω → ℝ} {θ : ℝ} (ha : ∀ (r : ℕ), Measurable (a r)) (hind : ProbabilityTheory.iIndepFun a μ) {x p : ℝ}
  (hx : x ≠ θ) (hp : ∀ (r : ℕ), μ.real {ω | a r ω = x} = p) {R₀ : ℕ} (hR₀ : (1 : ℕ) ≤ R₀) {w : ℝ} (hw : (0 : ℝ) ≤ w)
  (c : ℕ → ℝ) :
  μ.real
      {ω |
        |Telescopic.mean (Telescopic.firstReplicates a (Telescopic.stoppingNumber a R₀ w ω) ω) - θ| ≤
          c (Telescopic.stoppingNumber a R₀ w ω) *
            Telescopic.standardError (Telescopic.firstReplicates a (Telescopic.stoppingNumber a R₀ w ω) ω)} ≤
    (1 : ℝ) - p ^ R₀
```

Rests on: `Telescopic.mean`, `Telescopic.stoppingNumber`, `Telescopic.standardError`, `Telescopic.sampleVariance`, `Telescopic.spread`, `Telescopic.firstReplicates`

## Telescopic.Errors.Largest

### `Telescopic.ae_eventually_forall_le`
<!-- Telescopic.ae_eventually_forall_le | 2306294432 | 11252343333964594205 -->

**The largest of `R` values is a vanishing share of `R`.** Let `V_0, V_1, ...` be pairwise
independent and identically distributed, with a finite mean. Then, with probability 1, for every
`δ > 0` all of `V_0, ..., V_(R-1)` are at most `δ R` once `R` is large enough. For `V = |v|²` this
says that the largest `|v_r|²` divided by `R` tends to 0 when `|v|²` has a finite mean.

```lean
Telescopic.ae_eventually_forall_le.{u_1} {Ω : Type u_1} [MeasurableSpace Ω] {μ : MeasureTheory.Measure Ω}
  {V : ℕ → Ω → ℝ} (hV : MeasureTheory.Integrable (V (0 : ℕ)) μ)
  (hind : Pairwise (Function.onFun (fun x1 x2 => ProbabilityTheory.IndepFun x1 x2 μ) V))
  (hid : ∀ (r : ℕ), ProbabilityTheory.IdentDistrib (V r) (V (0 : ℕ)) μ μ) :
  ∀ᵐ (ω : Ω) ∂μ, ∀ δ > (0 : ℝ), ∀ᶠ (R : ℕ) in Filter.atTop, ∀ r < R, V r ω ≤ δ * ↑R
```

### `Telescopic.varianceShare`
<!-- Telescopic.varianceShare | 3063177427459066489 | 7697054330447376210 -->

The largest share of one value in the spread of the values `a`: the largest of the squared
deviations from the mean, divided by their sum. It is 0 when the spread is at most the allowance
`n (ρ |a_n|)²` for rounding at some value `a_n`. The code takes `ρ` as 8 times the spacing of
floating point numbers at 1.

```lean
Telescopic.varianceShare.{u_2} {N : Type u_2} [Fintype N] (ρ : ℝ) (a : N → ℝ) : ℝ :=
  if ∀ (n : N), ↑(Fintype.card N) * (ρ * |a n|) ^ (2 : ℕ) < Telescopic.spread a then
  ⨆ n, (a n - Telescopic.mean a) ^ (2 : ℕ) / Telescopic.spread a
else (0 : ℝ)
```

Rests on: `Telescopic.spread`, `Telescopic.mean`

### `Telescopic.heavyTail_iff`
<!-- Telescopic.heavyTail_iff | 6276313138033143572 | 17000449572579150069 -->

The test for heavy tails of the control variates asks whether the largest share exceeds one
half.

```lean
Telescopic.heavyTail_iff.{u_2} {N : Type u_2} [Fintype N] (ρ : ℝ) (a : N → ℝ) :
  Telescopic.HeavyTail ρ a ↔ (1 / 2 : ℝ) < Telescopic.varianceShare ρ a
```

Rests on: `Telescopic.HeavyTail`, `Telescopic.spread`, `Telescopic.mean`, `Telescopic.varianceShare`

### `Telescopic.ae_tendsto_varianceShare`
<!-- Telescopic.ae_tendsto_varianceShare | 996286323044159542 | 387567507429360632 -->

**The largest share of one replicate tends to 0.** Let the values `V_0, V_1, ...` be pairwise
independent and identically distributed, with a finite variance. Then, with probability 1, the
largest share of one value in the spread of the first `R` tends to 0 as `R` grows, for every
allowance `ρ` for rounding. Values without variance have the share 0.

```lean
Telescopic.ae_tendsto_varianceShare.{u_1} {Ω : Type u_1} [MeasurableSpace Ω] {μ : MeasureTheory.Measure Ω}
  [MeasureTheory.IsProbabilityMeasure μ] {V : ℕ → Ω → ℝ} (hV : MeasureTheory.MemLp (V (0 : ℕ)) (2 : ENNReal) μ)
  (hind : Pairwise (Function.onFun (fun x1 x2 => ProbabilityTheory.IndepFun x1 x2 μ) V))
  (hid : ∀ (r : ℕ), ProbabilityTheory.IdentDistrib (V r) (V (0 : ℕ)) μ μ) (ρ : ℝ) :
  ∀ᵐ (ω : Ω) ∂μ, Filter.Tendsto (fun R => Telescopic.varianceShare ρ fun r => V (↑r) ω) Filter.atTop (nhds (0 : ℝ))
```

Rests on: `Telescopic.varianceShare`, `Telescopic.spread`, `Telescopic.mean`

## Telescopic.Errors.Normal

### `Telescopic.rowDot`
<!-- Telescopic.rowDot | 6912278309685919230 | 8617476566939990210 -->

The row `(1, z)` of the design times the coefficients `w`.

```lean
Telescopic.rowDot.{u_2} {K : Type u_2} [Fintype K] (z : K → ℝ) (w : Option K → ℝ) : ℝ :=
  ∑ j, j.elim (1 : ℝ) z * w j
```

### `Telescopic.rowSq`
<!-- Telescopic.rowSq | 11410856114935498371 | 4720511156590405197 -->

The squared length `1 + ∑ k, z_k²` of the row `(1, z)` of the design.

```lean
Telescopic.rowSq.{u_2} {K : Type u_2} [Fintype K] (z : K → ℝ) : ℝ :=
  ∑ j, j.elim (1 : ℝ) z ^ (2 : ℕ)
```

### `Telescopic.IsCutoffSolve.normal`
<!-- Telescopic.IsCutoffSolve.normal | 8631106648748577933 | 18428504524462960652 -->

**The normal equations.** Let `solve` compute least squares through a pseudo-inverse with the
relative cutoff `ε`. Suppose that the squared length of the design times `w` is between `l |w|²` and
`L |w|²` for every `w`, and that `ε² L < l`. Then the residual of the solution is orthogonal to
every column of the design, for all values `y`.

```lean
Telescopic.IsCutoffSolve.normal.{u_1, u_2} {N : Type u_1} {K : Type u_2} [Fintype N] [Fintype K] {ε : ℝ}
  {solve : (N → K → ℝ) → (N → ℝ) → Option K → ℝ} (hs : Telescopic.IsCutoffSolve ε solve) {z : N → K → ℝ} {l L : ℝ}
  (hlow : ∀ (w : Option K → ℝ), l * ∑ j, w j ^ (2 : ℕ) ≤ ∑ n, Telescopic.rowDot (z n) w ^ (2 : ℕ))
  (hup : ∀ (w : Option K → ℝ), ∑ n, Telescopic.rowDot (z n) w ^ (2 : ℕ) ≤ L * ∑ j, w j ^ (2 : ℕ))
  (hεL : ε ^ (2 : ℕ) * L < l) (y : N → ℝ) (j : Option K) :
  ∑ n, j.elim (1 : ℝ) (z n) * (y n - Telescopic.rowDot (z n) (solve z y)) = (0 : ℝ)
```

Rests on: `Telescopic.IsCutoffSolve`, `Telescopic.IsSvd`, `Telescopic.flooredSolve`, `Telescopic.rowDot`

### `Telescopic.normal_without_row`
<!-- Telescopic.normal_without_row | 7097907988048635361 | 5325594737771345870 -->

**Leaving out a training row.** Let the solution of least squares satisfy the normal equations
for all values, and let the leverage of the row `i` differ from 1. Subtract from the solution the
column `i` of the pseudo-inverse times the leave-one-out residual of `i`. The result satisfies the
normal equations of the training rows without `i`. So it is the fit without this row, which the
jackknife of the code uses.

```lean
Telescopic.normal_without_row.{u_1, u_2} {N : Type u_1} {K : Type u_2} [Fintype N] [Fintype K]
  {solve : (N → K → ℝ) → (N → ℝ) → Option K → ℝ} [DecidableEq N] {z : N → K → ℝ}
  (h : ∀ (y : N → ℝ) (j : Option K), ∑ n, j.elim (1 : ℝ) (z n) * (y n - Telescopic.rowDot (z n) (solve z y)) = (0 : ℝ))
  (y : N → ℝ) {i : N} (hi : Telescopic.leverage solve z i ≠ (1 : ℝ)) (j : Option K) :
  ∑ n with n ≠ i,
      j.elim (1 : ℝ) (z n) *
        (y n -
          Telescopic.rowDot (z n) fun k =>
            solve z y k - Telescopic.looResidual solve z y i * solve z (Pi.single i (1 : ℝ)) k) =
    (0 : ℝ)
```

Rests on: `Telescopic.rowDot`, `Telescopic.leverage`, `Telescopic.looResidual`

## Telescopic.Errors.Weights

### `Telescopic.SettledRows`
<!-- Telescopic.SettledRows | 6686471673516151085 | 2608872644112991199 -->

The averages over the training rows converge. `x R n` is the row `(a, z)` of the training
replicate `n` in the set number `R`. `M` holds the limits of the averages of the products of two
columns of the design `(1, z)`. The residual at `β` has an average product with every column that
tends to 0, and `V` bounds its average square from some `R` on. The number of training rows tends to
infinity, and the largest squared row divided by this number tends to 0.

```lean
Telescopic.SettledRows.{u_1, u_2} {K : Type u_1} [Fintype K] {N : ℕ → Type u_2} [(R : ℕ) → Fintype (N R)]
  (x : (R : ℕ) → N R → ℝ × (K → ℝ)) (M : Option K → Option K → ℝ) (β : Option K → ℝ) (V : ℝ) : Prop
Telescopic.SettledRows.mk.{u_1, u_2} {K : Type u_1} [Fintype K] {N : ℕ → Type u_2} [(R : ℕ) → Fintype (N R)]
  {x : (R : ℕ) → N R → ℝ × (K → ℝ)} {M : Option K → Option K → ℝ} {β : Option K → ℝ} {V : ℝ}
  (card : Filter.Tendsto (fun R => ↑(Fintype.card (N R))) Filter.atTop Filter.atTop)
  (gram :
    ∀ (j k : Option K),
      Filter.Tendsto (fun R => Telescopic.mean fun n => j.elim (1 : ℝ) (x R n).2 * k.elim (1 : ℝ) (x R n).2)
        Filter.atTop (nhds (M j k)))
  (cross :
    ∀ (j : Option K),
      Filter.Tendsto
        (fun R => Telescopic.mean fun n => j.elim (1 : ℝ) (x R n).2 * ((x R n).1 - Telescopic.rowDot (x R n).2 β))
        Filter.atTop (nhds (0 : ℝ)))
  (resid :
    ∀ᶠ (R : ℕ) in Filter.atTop, (Telescopic.mean fun n => ((x R n).1 - Telescopic.rowDot (x R n).2 β) ^ (2 : ℕ)) ≤ V)
  (small :
    ∀ δ > (0 : ℝ), ∀ᶠ (R : ℕ) in Filter.atTop, ∀ (n : N R), Telescopic.rowSq (x R n).2 ≤ δ * ↑(Fintype.card (N R))) :
  Telescopic.SettledRows x M β V
```

Rests on: `Telescopic.mean`, `Telescopic.rowDot`, `Telescopic.rowSq`

### `Telescopic.quad`
<!-- Telescopic.quad | 3056752242909046884 | 4675715665166479304 -->

The quadratic form of `M` at `w`.

```lean
Telescopic.quad.{u_1} {K : Type u_1} [Fintype K] (M : Option K → Option K → ℝ) (w : Option K → ℝ) : ℝ :=
  ∑ j, ∑ k, M j k * (w j * w k)
```

### `Telescopic.Drops`
<!-- Telescopic.Drops | 2084176532675376168 | 8092791877168881907 -->

The tests of the code that depend on the tails and on the fit: a column of `z` has a heavy
tail, a leverage exceeds `1 - η`, or the leave-one-out error of the fit is not below that of the
mean alone. The weights are then 0.

```lean
Telescopic.Drops.{u_1, u_2} {K : Type u_1} [Fintype K] {N : Type u_2} [Fintype N] [DecidableEq N]
  (solve : (N → K → ℝ) → (N → ℝ) → Option K → ℝ) (ρ η : ℝ) (x : N → ℝ × (K → ℝ)) : Prop :=
  (∃ j, Telescopic.HeavyTail ρ fun n => (x n).2 j) ∨
  (∃ n, (1 : ℝ) - η < Telescopic.leverage solve (fun n => (x n).2) n) ∨
    (Telescopic.spread fun n => (x n).1) / ↑(Fintype.card N) *
        (↑(Fintype.card N) / (↑(Fintype.card N) - (1 : ℝ))) ^ (2 : ℕ) ≤
      Telescopic.mean fun n => Telescopic.looResidual solve (fun n => (x n).2) (fun n => (x n).1) n ^ (2 : ℕ)
```

Rests on: `Telescopic.HeavyTail`, `Telescopic.spread`, `Telescopic.mean`, `Telescopic.leverage`, `Telescopic.looResidual`

### `Telescopic.SettledRows.tendsto_solve`
<!-- Telescopic.SettledRows.tendsto_solve | 14043995407217351842 | 9148891101569165082 -->

**The least-squares coefficients converge.** Let the rows satisfy `SettledRows`. Let `l > 0` and
`l |w|² ≤ quad M w ≤ L |w|²` for every `w`. From some `R` on, let `solve` compute least squares
through a pseudo-inverse with the relative cutoff `ε`, where `ε² L < l`. Then the coefficients of
the training rows converge to `β`.

```lean
Telescopic.SettledRows.tendsto_solve.{u_1, u_2} {K : Type u_1} [Fintype K] {N : ℕ → Type u_2} [(R : ℕ) → Fintype (N R)]
  {x : (R : ℕ) → N R → ℝ × (K → ℝ)} {M : Option K → Option K → ℝ} {β : Option K → ℝ} {V : ℝ}
  (h : Telescopic.SettledRows x M β V) {l L ε : ℝ} (hl : (0 : ℝ) < l)
  (hlow : ∀ (w : Option K → ℝ), l * ∑ j, w j ^ (2 : ℕ) ≤ Telescopic.quad M w)
  (hup : ∀ (w : Option K → ℝ), Telescopic.quad M w ≤ L * ∑ j, w j ^ (2 : ℕ)) (hεL : ε ^ (2 : ℕ) * L < l)
  {solve : (R : ℕ) → (N R → K → ℝ) → (N R → ℝ) → Option K → ℝ}
  (hs : ∀ᶠ (R : ℕ) in Filter.atTop, Telescopic.IsCutoffSolve ε (solve R)) (j : Option K) :
  Filter.Tendsto (fun R => solve R (fun n => (x R n).2) (fun n => (x R n).1) j) Filter.atTop (nhds (β j))
```

Rests on: `Telescopic.SettledRows`, `Telescopic.mean`, `Telescopic.rowDot`, `Telescopic.rowSq`, `Telescopic.quad`, `Telescopic.IsCutoffSolve`, `Telescopic.IsSvd`, `Telescopic.flooredSolve`

### `Telescopic.SettledRows.eventually_leverage_le`
<!-- Telescopic.SettledRows.eventually_leverage_le | 6933198775197889632 | 17324507431390838247 -->

**The leverages tend to 0.** Let the rows satisfy `SettledRows`. Let `l > 0` and
`l |w|² ≤ quad M w ≤ L |w|²` for every `w`. From some `R` on, let `solve` compute least squares
through a pseudo-inverse with the relative cutoff `ε`, where `ε² L < l`. Then, for every `δ > 0` and
from some `R` on, every leverage is at most `δ` in absolute value.

```lean
Telescopic.SettledRows.eventually_leverage_le.{u_1, u_2} {K : Type u_1} [Fintype K] {N : ℕ → Type u_2}
  [(R : ℕ) → Fintype (N R)] {x : (R : ℕ) → N R → ℝ × (K → ℝ)} {M : Option K → Option K → ℝ} {β : Option K → ℝ} {V : ℝ}
  (h : Telescopic.SettledRows x M β V) {l L ε : ℝ} (hl : (0 : ℝ) < l)
  (hlow : ∀ (w : Option K → ℝ), l * ∑ j, w j ^ (2 : ℕ) ≤ Telescopic.quad M w)
  (hup : ∀ (w : Option K → ℝ), Telescopic.quad M w ≤ L * ∑ j, w j ^ (2 : ℕ)) (hεL : ε ^ (2 : ℕ) * L < l)
  {solve : (R : ℕ) → (N R → K → ℝ) → (N R → ℝ) → Option K → ℝ}
  (hs : ∀ᶠ (R : ℕ) in Filter.atTop, Telescopic.IsCutoffSolve ε (solve R)) [(R : ℕ) → DecidableEq (N R)] {δ : ℝ}
  (hδ : (0 : ℝ) < δ) :
  ∀ᶠ (R : ℕ) in Filter.atTop, ∀ (n : N R), |Telescopic.leverage (solve R) (fun n => (x R n).2) n| ≤ δ
```

Rests on: `Telescopic.SettledRows`, `Telescopic.mean`, `Telescopic.rowDot`, `Telescopic.rowSq`, `Telescopic.quad`, `Telescopic.IsCutoffSolve`, `Telescopic.IsSvd`, `Telescopic.flooredSolve`, `Telescopic.leverage`

### `Telescopic.SettledRows.eventually_not_drops`
<!-- Telescopic.SettledRows.eventually_not_drops | 10092501488886634168 | 3825038002959650673 -->

**The code keeps the weights from some point on.** Let the rows satisfy `SettledRows`. Let
`l > 0` and `l |w|² ≤ quad M w ≤ L |w|²` for every `w`. From some `R` on, let `solve` compute least
squares through a pseudo-inverse with the relative cutoff `ε`, where `ε² L < l`. Let `η < 1`, and
let some weight in `β` differ from 0. Then from some `R` on no column of `z` has a heavy tail, no
leverage exceeds `1 - η`, and the leave-one-out error of the fit is below that of the mean alone.

```lean
Telescopic.SettledRows.eventually_not_drops.{u_1, u_2} {K : Type u_1} [Fintype K] {N : ℕ → Type u_2}
  [(R : ℕ) → Fintype (N R)] {x : (R : ℕ) → N R → ℝ × (K → ℝ)} {M : Option K → Option K → ℝ} {β : Option K → ℝ} {V : ℝ}
  (h : Telescopic.SettledRows x M β V) {l L ε : ℝ} (hl : (0 : ℝ) < l)
  (hlow : ∀ (w : Option K → ℝ), l * ∑ j, w j ^ (2 : ℕ) ≤ Telescopic.quad M w)
  (hup : ∀ (w : Option K → ℝ), Telescopic.quad M w ≤ L * ∑ j, w j ^ (2 : ℕ)) (hεL : ε ^ (2 : ℕ) * L < l)
  {solve : (R : ℕ) → (N R → K → ℝ) → (N R → ℝ) → Option K → ℝ}
  (hs : ∀ᶠ (R : ℕ) in Filter.atTop, Telescopic.IsCutoffSolve ε (solve R)) [(R : ℕ) → DecidableEq (N R)] (ρ : ℝ) {η : ℝ}
  (hη : η < (1 : ℝ)) {k : K} (hk : β (some k) ≠ (0 : ℝ)) :
  ∀ᶠ (R : ℕ) in Filter.atTop, ¬Telescopic.Drops (solve R) ρ η (x R)
```

Rests on: `Telescopic.SettledRows`, `Telescopic.mean`, `Telescopic.rowDot`, `Telescopic.rowSq`, `Telescopic.quad`, `Telescopic.IsCutoffSolve`, `Telescopic.IsSvd`, `Telescopic.flooredSolve`, `Telescopic.Drops`, `Telescopic.HeavyTail`, `Telescopic.spread`, `Telescopic.leverage`, `Telescopic.looResidual`

### `Telescopic.SettledRows.eventually_sum_sq_change_le`
<!-- Telescopic.SettledRows.eventually_sum_sq_change_le | 12103239333548504351 | 15448837138533544678 -->

**The part that the jackknife adds is small.** Let the rows satisfy `SettledRows`. Let `l > 0`
and `l |w|² ≤ quad M w ≤ L |w|²` for every `w`. From some `R` on, let `solve` compute least squares
through a pseudo-inverse with the relative cutoff `ε`, where `ε² L < l`. Without the training row
`n`, the coefficients of `z` change by minus the column `n` of the pseudo-inverse times the
leave-one-out residual. For a vector `S` take the product of `S` with these changes. For every
`δ > 0`, the sum of its square over the training rows is at most `δ |S|²` from some point on, for
all `S` at once.

```lean
Telescopic.SettledRows.eventually_sum_sq_change_le.{u_1, u_2} {K : Type u_1} [Fintype K] {N : ℕ → Type u_2}
  [(R : ℕ) → Fintype (N R)] {x : (R : ℕ) → N R → ℝ × (K → ℝ)} {M : Option K → Option K → ℝ} {β : Option K → ℝ} {V : ℝ}
  (h : Telescopic.SettledRows x M β V) {l L ε : ℝ} (hl : (0 : ℝ) < l)
  (hlow : ∀ (w : Option K → ℝ), l * ∑ j, w j ^ (2 : ℕ) ≤ Telescopic.quad M w)
  (hup : ∀ (w : Option K → ℝ), Telescopic.quad M w ≤ L * ∑ j, w j ^ (2 : ℕ)) (hεL : ε ^ (2 : ℕ) * L < l)
  {solve : (R : ℕ) → (N R → K → ℝ) → (N R → ℝ) → Option K → ℝ}
  (hs : ∀ᶠ (R : ℕ) in Filter.atTop, Telescopic.IsCutoffSolve ε (solve R)) [(R : ℕ) → DecidableEq (N R)] {δ : ℝ}
  (hδ : (0 : ℝ) < δ) :
  ∀ᶠ (R : ℕ) in Filter.atTop,
    ∀ (S : K → ℝ),
      ∑ n,
          ((∑ k, S k * solve R (fun n => (x R n).2) (Pi.single n (1 : ℝ)) (some k)) *
              Telescopic.looResidual (solve R) (fun n => (x R n).2) (fun n => (x R n).1) n) ^
            (2 : ℕ) ≤
        δ * ∑ k, S k ^ (2 : ℕ)
```

Rests on: `Telescopic.SettledRows`, `Telescopic.mean`, `Telescopic.rowDot`, `Telescopic.rowSq`, `Telescopic.quad`, `Telescopic.IsCutoffSolve`, `Telescopic.IsSvd`, `Telescopic.flooredSolve`, `Telescopic.looResidual`, `Telescopic.leverage`

## Telescopic.Errors.Folds

### `Telescopic.ControlRows`
<!-- Telescopic.ControlRows | 3365548527451802423 | 4543018886267566431 -->

**The conditions on the rows.** The rows `X r = (a_r, z_r)` of the replicates are independent
and have the same law, with finite second moments. `θ` is the mean of `a`, and `z` has mean 0. The
vector `b` is the best weight, for which the error `a - θ - z · b` is uncorrelated with every column
of `z`, and `σ² > 0` is its variance. The constants `l > 0` and `L` bound the mean of the square of
`w₀ + z · w` by `l |(w₀, w)|²` from below and by `L |(w₀, w)|²` from above. The lower bound says
that the covariance matrix of `z` is invertible.

```lean
Telescopic.ControlRows.{u_1, u_2} {K : Type u_1} {Ω : Type u_2} [Fintype K] [MeasurableSpace Ω]
  (μ : MeasureTheory.Measure Ω) (X : ℕ → Ω → ℝ × (K → ℝ)) (θ : ℝ) (b : K → ℝ) (σ l L : ℝ) : Prop
Telescopic.ControlRows.mk.{u_1, u_2} {K : Type u_1} {Ω : Type u_2} [Fintype K] [MeasurableSpace Ω]
  {μ : MeasureTheory.Measure Ω} {X : ℕ → Ω → ℝ × (K → ℝ)} {θ : ℝ} {b : K → ℝ} {σ l L : ℝ}
  (measurable : ∀ (r : ℕ), Measurable (X r)) (indep : ProbabilityTheory.iIndepFun X μ)
  (ident : ∀ (r : ℕ), ProbabilityTheory.IdentDistrib (X r) (X (0 : ℕ)) μ μ)
  (memLp : MeasureTheory.MemLp (X (0 : ℕ)) (2 : ENNReal) μ) (mean_fst : ∫ (ω : Ω), (X (0 : ℕ) ω).1 ∂μ = θ)
  (mean_snd : ∀ (k : K), ∫ (ω : Ω), (X (0 : ℕ) ω).2 k ∂μ = (0 : ℝ))
  (normal : ∀ (k : K), ∫ (ω : Ω), (X (0 : ℕ) ω).2 k * ((X (0 : ℕ) ω).1 - θ - ∑ i, (X (0 : ℕ) ω).2 i * b i) ∂μ = (0 : ℝ))
  (resid : ∫ (ω : Ω), ((X (0 : ℕ) ω).1 - θ - ∑ i, (X (0 : ℕ) ω).2 i * b i) ^ (2 : ℕ) ∂μ = σ ^ (2 : ℕ))
  (pos : (0 : ℝ) < σ) (low_pos : (0 : ℝ) < l)
  (low : ∀ (w : Option K → ℝ), l * ∑ j, w j ^ (2 : ℕ) ≤ ∫ (ω : Ω), Telescopic.rowDot (X (0 : ℕ) ω).2 w ^ (2 : ℕ) ∂μ)
  (up : ∀ (w : Option K → ℝ), ∫ (ω : Ω), Telescopic.rowDot (X (0 : ℕ) ω).2 w ^ (2 : ℕ) ∂μ ≤ L * ∑ j, w j ^ (2 : ℕ)) :
  Telescopic.ControlRows μ X θ b σ l L
```

Rests on: `Telescopic.rowDot`

### `Telescopic.withIntercept`
<!-- Telescopic.withIntercept | 12790309703314277685 | 4851035690535524397 -->

The coefficients of `(1, z)` with the intercept `θ` and the weights `b`.

```lean
Telescopic.withIntercept.{u_1} {K : Type u_1} (θ : ℝ) (b : K → ℝ) (j : Option K) : ℝ :=
  j.elim θ b
```

### `Telescopic.positionFold`
<!-- Telescopic.positionFold | 2387412153943675814 | 6512535928192407862 -->

The fold of the replicate `r` in the code: its position modulo the number `J` of folds.

```lean
Telescopic.positionFold (J : ℕ) [NeZero J] (r : ℕ) : Fin J :=
  Fin.ofNat J r
```

### `Telescopic.infinite_positionFold_ne`
<!-- Telescopic.infinite_positionFold_ne | 2125170343222028719 | 12588605301944133604 -->

With at least two folds by position, infinitely many replicates lie outside each fold.

```lean
Telescopic.infinite_positionFold_ne {J : ℕ} [NeZero J] (hJ : (1 : ℕ) < J) (c : Fin J) :
  {r | Telescopic.positionFold J r ≠ c}.Infinite
```

Rests on: `Telescopic.positionFold`

### `Telescopic.ae_tendsto_mean_training`
<!-- Telescopic.ae_tendsto_mean_training | 3516975805522644245 | 16471905921258231670 -->

**The averages over the training rows converge.** Let the rows be independent with the same law,
and let infinitely many of them lie outside the fold `c`. For every measurable function `g` of a row
with a finite mean, its average over the rows outside `c` among the first `R` converges to this mean
with probability 1.

```lean
Telescopic.ae_tendsto_mean_training.{u_2, u_3, u_4} {Ω : Type u_2} [MeasurableSpace Ω] {C : Type u_3} [DecidableEq C]
  {fold : ℕ → C} {μ : MeasureTheory.Measure Ω} {E : Type u_4} [MeasurableSpace E] {X : ℕ → Ω → E}
  (hind : ProbabilityTheory.iIndepFun X μ) (hid : ∀ (r : ℕ), ProbabilityTheory.IdentDistrib (X r) (X (0 : ℕ)) μ μ)
  {c : C} (hc : {r | fold r ≠ c}.Infinite) {g : E → ℝ} (hg : Measurable g)
  (hint : MeasureTheory.Integrable (fun ω => g (X (0 : ℕ) ω)) μ) :
  ∀ᵐ (ω : Ω) ∂μ,
    Filter.Tendsto (fun R => Telescopic.mean fun s => g (X (↑↑s) ω)) Filter.atTop (nhds (∫ (ω : Ω), g (X (0 : ℕ) ω) ∂μ))
```

Rests on: `Telescopic.mean`

### `Telescopic.ControlRows.ae_settledRows`
<!-- Telescopic.ControlRows.ae_settledRows | 17457604591902512192 | 14644207435446212000 -->

**The averages over the training rows of every fold converge.** Under the conditions on the
rows, and when infinitely many rows lie outside each fold, the training rows of every fold satisfy
`SettledRows` with probability 1. The limits of the coefficients are `θ` and `b`.

```lean
Telescopic.ControlRows.ae_settledRows.{u_1, u_2, u_3} {K : Type u_1} {Ω : Type u_2} [Fintype K] [MeasurableSpace Ω]
  {μ : MeasureTheory.Measure Ω} {X : ℕ → Ω → ℝ × (K → ℝ)} {θ : ℝ} {b : K → ℝ} {σ l L : ℝ}
  (h : Telescopic.ControlRows μ X θ b σ l L) [MeasureTheory.IsProbabilityMeasure μ] {C : Type u_3} [Finite C]
  [DecidableEq C] {fold : ℕ → C} (hfold : ∀ (c : C), {r | fold r ≠ c}.Infinite) :
  ∀ᵐ (ω : Ω) ∂μ,
    ∀ (c : C),
      Telescopic.SettledRows (fun x s => X (↑↑s) ω)
        (fun j k => ∫ (ω : Ω), j.elim (1 : ℝ) (X (0 : ℕ) ω).2 * k.elim (1 : ℝ) (X (0 : ℕ) ω).2 ∂μ)
        (Telescopic.withIntercept θ b) (σ ^ (2 : ℕ) + (1 : ℝ))
```

Rests on: `Telescopic.ControlRows`, `Telescopic.rowDot`, `Telescopic.SettledRows`, `Telescopic.mean`, `Telescopic.rowSq`, `Telescopic.withIntercept`

## Telescopic.Errors.Jackknife

### `Telescopic.Rejects`
<!-- Telescopic.Rejects | 469559097251231725 | 3977555718039637357 -->

The first test of the code: some column of `z` has a mean over the training rows that is far
from 0 (`FarFromZero t`).

```lean
Telescopic.Rejects.{u_1, u_2} {K : Type u_1} {N : Type u_2} [Fintype N] (t : ℝ) (x : N → ℝ × (K → ℝ)) : Prop :=
  ∃ j, Telescopic.FarFromZero t fun n => (x n).2 j
```

Rests on: `Telescopic.FarFromZero`, `Telescopic.spread`, `Telescopic.mean`

### `Telescopic.keptWeights`
<!-- Telescopic.keptWeights | 5354284058514335124 | 7712628705981093806 -->

The least-squares weights where `keep` holds for the training rows, and 0 elsewhere.

```lean
Telescopic.keptWeights.{u_1, u_2} {K : Type u_1} {N : Type u_2} (solve : (N → K → ℝ) → (N → ℝ) → Option K → ℝ)
  (keep : (N → ℝ × (K → ℝ)) → Prop) (x : N → ℝ × (K → ℝ)) (k : K) : ℝ :=
  if keep x then solve (fun n => (x n).2) (fun n => (x n).1) (some k) else (0 : ℝ)
```

### `Telescopic.codeWeights_eq`
<!-- Telescopic.codeWeights_eq | 84593973841313667 | 15607667340698950077 -->

The weights of the code are the least-squares weights where neither the first test nor one of
the others rejects, and 0 elsewhere.

```lean
Telescopic.codeWeights_eq.{u_1, u_2} {K : Type u_1} [Fintype K] {N : Type u_2} [Fintype N] [DecidableEq N]
  {solve : (N → K → ℝ) → (N → ℝ) → Option K → ℝ} (t ρ η : ℝ) :
  Telescopic.codeWeights solve t ρ η =
    Telescopic.keptWeights solve fun x => ¬(Telescopic.Rejects t x ∨ Telescopic.Drops solve ρ η x)
```

Rests on: `Telescopic.codeWeights`, `Telescopic.FarFromZero`, `Telescopic.spread`, `Telescopic.mean`, `Telescopic.HeavyTail`, `Telescopic.leverage`, `Telescopic.looResidual`, `Telescopic.keptWeights`, `Telescopic.Rejects`, `Telescopic.Drops`

### `Telescopic.SettledRows.tendsto_keptWeights`
<!-- Telescopic.SettledRows.tendsto_keptWeights | 9930232218881315726 | 9843238044169584786 -->

**The weights converge.** Let the rows satisfy `SettledRows`. Let `l > 0` and
`l |w|² ≤ quad M w ≤ L |w|²` for every `w`. From some `R` on, let `solve` compute least squares
through a pseudo-inverse with the relative cutoff `ε`, where `ε² L < l`. Let `η < 1`. Then the
weights converge to the limits of the least-squares coefficients, whether or not the tests other
than the first keep them. Where such a limit is not 0, the tests keep the weights from some point
on. Where it is 0, both choices tend to 0.

```lean
Telescopic.SettledRows.tendsto_keptWeights.{u_1, u_2} {K : Type u_1} [Fintype K] {N : ℕ → Type u_2}
  [(R : ℕ) → Fintype (N R)] [(R : ℕ) → DecidableEq (N R)] {x : (R : ℕ) → N R → ℝ × (K → ℝ)}
  {M : Option K → Option K → ℝ} {β : Option K → ℝ} {V : ℝ} (h : Telescopic.SettledRows x M β V) {l L ε : ℝ}
  (hl : (0 : ℝ) < l) (hlow : ∀ (w : Option K → ℝ), l * ∑ j, w j ^ (2 : ℕ) ≤ Telescopic.quad M w)
  (hup : ∀ (w : Option K → ℝ), Telescopic.quad M w ≤ L * ∑ j, w j ^ (2 : ℕ)) (hεL : ε ^ (2 : ℕ) * L < l)
  {solve : (R : ℕ) → (N R → K → ℝ) → (N R → ℝ) → Option K → ℝ}
  (hs : ∀ᶠ (R : ℕ) in Filter.atTop, Telescopic.IsCutoffSolve ε (solve R)) (ρ : ℝ) {η : ℝ} (hη : η < (1 : ℝ)) (k : K) :
  Filter.Tendsto (fun R => Telescopic.keptWeights (solve R) (fun x => ¬Telescopic.Drops (solve R) ρ η x) (x R) k)
    Filter.atTop (nhds (β (some k)))
```

Rests on: `Telescopic.SettledRows`, `Telescopic.mean`, `Telescopic.rowDot`, `Telescopic.rowSq`, `Telescopic.quad`, `Telescopic.IsCutoffSolve`, `Telescopic.IsSvd`, `Telescopic.flooredSolve`, `Telescopic.keptWeights`, `Telescopic.Drops`, `Telescopic.HeavyTail`, `Telescopic.spread`, `Telescopic.leverage`, `Telescopic.looResidual`

### `Telescopic.foldSum`
<!-- Telescopic.foldSum | 3362866346056329475 | 5737832525426320133 -->

The sum of the column `k` of `z` over the replicates of the fold `c`.

```lean
Telescopic.foldSum.{u_1, u_2, u_3} {K : Type u_1} {I : Type u_2} {J : Type u_3} [Fintype I] [DecidableEq J]
  (fold : I → J) (x : I → ℝ × (K → ℝ)) (c : J) (k : K) : ℝ :=
  ∑ s with fold s = c, (x s).2 k
```

### `Telescopic.foldChange`
<!-- Telescopic.foldChange | 13544632342976582011 | 8230040137499920814 -->

For a replicate `n` that trains the fold `c`: the sums of `z` over `c` times the column `n` of
the pseudo-inverse, times the leave-one-out residual of `n`. This is the change of the sum of the
adjusted values of `c` when `n` leaves the training rows.

```lean
Telescopic.foldChange.{u_1, u_2, u_3} {K : Type u_1} [Fintype K] {I : Type u_2} {J : Type u_3} [Fintype I]
  [DecidableEq I] [DecidableEq J] (fold : I → J)
  (solve : (c : J) → ({ s // fold s ≠ c } → K → ℝ) → ({ s // fold s ≠ c } → ℝ) → Option K → ℝ) (x : I → ℝ × (K → ℝ))
  (c : J) (n : { s // fold s ≠ c }) : ℝ :=
  (∑ k, Telescopic.foldSum fold x c k * solve c (fun s => (x ↑s).2) (Pi.single n (1 : ℝ)) (some k)) *
  Telescopic.looResidual (solve c) (fun s => (x ↑s).2) (fun s => (x ↑s).1) n
```

Rests on: `Telescopic.foldSum`, `Telescopic.looResidual`, `Telescopic.leverage`

### `Telescopic.pseudoValue`
<!-- Telescopic.pseudoValue | 14291938058290667632 | 18230263213012125642 -->

**The pseudo-values of the code.** The adjusted value of the replicate `r`, minus the sum of
`foldChange` over the folds that `r` trains and whose weights are kept.

```lean
Telescopic.pseudoValue.{u_1, u_2, u_3} {K : Type u_1} [Fintype K] {I : Type u_2} {J : Type u_3} [Fintype I]
  [DecidableEq I] [Fintype J] [DecidableEq J] (fold : I → J)
  (solve : (c : J) → ({ s // fold s ≠ c } → K → ℝ) → ({ s // fold s ≠ c } → ℝ) → Option K → ℝ)
  (keep : (c : J) → ({ s // fold s ≠ c } → ℝ × (K → ℝ)) → Prop) (x : I → ℝ × (K → ℝ)) (r : I) : ℝ :=
  Telescopic.adjusted fold (fun c => Telescopic.keptWeights (solve c) (keep c)) x r -
  ∑ c,
    if h : fold r ≠ c then if keep c fun s => x ↑s then Telescopic.foldChange fold solve x c ⟨r, h⟩ else (0 : ℝ)
    else (0 : ℝ)
```

Rests on: `Telescopic.adjusted`, `Telescopic.keptWeights`, `Telescopic.foldChange`, `Telescopic.foldSum`, `Telescopic.looResidual`, `Telescopic.leverage`

### `Telescopic.fixedValue`
<!-- Telescopic.fixedValue | 3841109512914596611 | 1804404813533670315 -->

The value `a_r - z_r · b` of a replicate at the fixed weights `b`.

```lean
Telescopic.fixedValue.{u_1} {K : Type u_1} [Fintype K] (b : K → ℝ) (x : ℝ × (K → ℝ)) : ℝ :=
  x.1 - ∑ k, x.2 k * b k
```

### `Telescopic.sum_sq_pseudoValue_sub_le`
<!-- Telescopic.sum_sq_pseudoValue_sub_le | 3742959580477501977 | 5245307780866330331 -->

**The distance of the pseudo-values from the values at fixed weights.** Let the squared error of
the weights of every fold be at most `δ₁`. For every fold let the squares of `foldChange` add up to
at most `δ₂` times the squared length of the sums of `z` over the fold. Then the squared distances
between the pseudo-values and the values at the weights `b` add up to at most
`2 δ₁ ∑ |z_r|² + 2 J δ₂ ∑ |S_c|²`, for `J` folds with the sums `S_c`.

```lean
Telescopic.sum_sq_pseudoValue_sub_le.{u_1, u_2, u_3} {K : Type u_1} [Fintype K] {I : Type u_2} {J : Type u_3}
  [Fintype I] [DecidableEq I] [Fintype J] [DecidableEq J] {fold : I → J}
  {solve : (c : J) → ({ s // fold s ≠ c } → K → ℝ) → ({ s // fold s ≠ c } → ℝ) → Option K → ℝ}
  {keep : (c : J) → ({ s // fold s ≠ c } → ℝ × (K → ℝ)) → Prop} {b : K → ℝ} {x : I → ℝ × (K → ℝ)} {δ₁ δ₂ : ℝ}
  (h₁ : ∀ (c : J), ∑ k, (Telescopic.keptWeights (solve c) (keep c) (fun s => x ↑s) k - b k) ^ (2 : ℕ) ≤ δ₁)
  (h₂ :
    ∀ (c : J),
      ∑ n, Telescopic.foldChange fold solve x c n ^ (2 : ℕ) ≤ δ₂ * ∑ k, Telescopic.foldSum fold x c k ^ (2 : ℕ)) :
  ∑ r, (Telescopic.pseudoValue fold solve keep x r - Telescopic.fixedValue b (x r)) ^ (2 : ℕ) ≤
    (2 : ℝ) * (δ₁ * ∑ r, ∑ k, (x r).2 k ^ (2 : ℕ)) +
      (2 : ℝ) * (↑(Fintype.card J) * (δ₂ * ∑ c, ∑ k, Telescopic.foldSum fold x c k ^ (2 : ℕ)))
```

Rests on: `Telescopic.keptWeights`, `Telescopic.foldChange`, `Telescopic.foldSum`, `Telescopic.looResidual`, `Telescopic.leverage`, `Telescopic.pseudoValue`, `Telescopic.adjusted`, `Telescopic.fixedValue`

## Telescopic.Errors.Close

### `Telescopic.tendstoInMeasure_zero_of_abs_le`
<!-- Telescopic.tendstoInMeasure_zero_of_abs_le | 2457597161 | 4085443288321070766 -->

**A bound in the mean and a vanishing factor.** Let the nonnegative quantities `U R` have means
of at most `C`. Suppose that for every `δ > 0`, with probability 1, `|T R| ≤ δ U R` from some `R`
on. Then `T R` tends to 0 in probability.

```lean
Telescopic.tendstoInMeasure_zero_of_abs_le.{u_1} {Ω : Type u_1} [MeasurableSpace Ω] {μ : MeasureTheory.Measure Ω}
  [MeasureTheory.IsProbabilityMeasure μ] {T U : ℕ → Ω → ℝ} (hT : ∀ (R : ℕ), Measurable (T R))
  (hU : ∀ (R : ℕ), Measurable (U R)) (hU0 : ∀ (R : ℕ) (ω : Ω), (0 : ℝ) ≤ U R ω)
  (hUi : ∀ (R : ℕ), MeasureTheory.Integrable (U R) μ) {C : ℝ} (hC : ∀ (R : ℕ), ∫ (ω : Ω), U R ω ∂μ ≤ C)
  (h : ∀ δ > (0 : ℝ), ∀ᵐ (ω : Ω) ∂μ, ∀ᶠ (R : ℕ) in Filter.atTop, |T R ω| ≤ δ * U R ω) :
  MeasureTheory.TendstoInMeasure μ T Filter.atTop fun x => (0 : ℝ)
```

### `Telescopic.tendsto_coverage_of_close`
<!-- Telescopic.tendsto_coverage_of_close | 14488388755655044190 | 4008976842961707322 -->

**Coverage of an estimate that is close to a mean.** Let `v 0, v 1, ...` be independent with
the same law, with the mean `θ` and a finite variance that is not 0. Let `T R` be estimates with
`√R (T R - v̄_R) → 0` in probability, where `v̄_R` is the mean of the first `R` values. Let `p R` be
`R` numbers whose average squared distance from the first `R` values tends to 0 in probability.
Let the multipliers `c R` converge to `c'`. Then the probability that the interval `T R ± c R se`
contains `θ` converges to `P(|Z| ≤ c')` for `Z` standard normal, where `se` is the standard error
of the mean of the numbers `p R`.

```lean
Telescopic.tendsto_coverage_of_close.{u_1} {Ω : Type u_1} [MeasurableSpace Ω] {μ : MeasureTheory.Measure Ω}
  [MeasureTheory.IsProbabilityMeasure μ] {v : ℕ → Ω → ℝ} (hv : MeasureTheory.MemLp (v (0 : ℕ)) (2 : ENNReal) μ)
  (hind : ProbabilityTheory.iIndepFun v μ) (hid : ∀ (r : ℕ), ProbabilityTheory.IdentDistrib (v r) (v (0 : ℕ)) μ μ)
  (hvar : ProbabilityTheory.variance (v (0 : ℕ)) μ ≠ (0 : ℝ)) {T : ℕ → Ω → ℝ} {p : (R : ℕ) → Ω → Fin R → ℝ}
  (hTm : ∀ (R : ℕ), Measurable (T R)) (hpm : ∀ (R : ℕ), Measurable (p R))
  (hT :
    MeasureTheory.TendstoInMeasure μ (fun R ω => √↑R * (T R ω - Telescopic.mean (Telescopic.firstReplicates v R ω)))
      Filter.atTop fun x => (0 : ℝ))
  (hp :
    MeasureTheory.TendstoInMeasure μ (fun R ω => (∑ r, (p R ω r - v (↑r) ω) ^ (2 : ℕ)) / ↑R) Filter.atTop fun x =>
      (0 : ℝ))
  {c : ℕ → ℝ} {c' : ℝ} (hc : Filter.Tendsto c Filter.atTop (nhds c')) :
  Filter.Tendsto (fun R => μ.real {ω | |T R ω - ∫ (ω : Ω), v (0 : ℕ) ω ∂μ| ≤ c R * Telescopic.standardError (p R ω)})
    Filter.atTop (nhds ((ProbabilityTheory.gaussianReal (0 : ℝ) (1 : NNReal)).real {z | |z| ≤ c'}))
```

Rests on: `Telescopic.mean`, `Telescopic.firstReplicates`, `Telescopic.standardError`, `Telescopic.sampleVariance`, `Telescopic.spread`

## Telescopic.Errors.Distance

### `Telescopic.firstRows`
<!-- Telescopic.firstRows | 10910927153364799486 | 10013374535497749892 -->

The rows of the first `R` replicates.

```lean
Telescopic.firstRows.{u_1, u_2} {K : Type u_1} {Ω : Type u_2} (X : ℕ → Ω → ℝ × (K → ℝ)) (R : ℕ) (ω : Ω) (r : Fin R) :
  ℝ × (K → ℝ) :=
  X (↑r) ω
```

### `Telescopic.FoldSolver`
<!-- Telescopic.FoldSolver | 15634771371780546978 | 3425021807732850311 -->

A solver for the training rows of every fold, for every number `R` of replicates.

```lean
Telescopic.FoldSolver.{u_3, u_4} {C : Type u_3} (K : Type u_4) (fold : ℕ → C) : Type (max u_3 u_4) :=
  (R : ℕ) → (c : C) → ({ s // fold ↑s ≠ c } → K → ℝ) → ({ s // fold ↑s ≠ c } → ℝ) → Option K → ℝ
```

### `Telescopic.SolvesFolds`
<!-- Telescopic.SolvesFolds | 9096037258024707483 | 6384544583446157920 -->

The solver computes least squares through a pseudo-inverse with the relative cutoff `ε`, for
every fold that has at least one training row.

```lean
Telescopic.SolvesFolds.{u_1, u_3} {K : Type u_1} {C : Type u_3} [Fintype K] [DecidableEq C] {fold : ℕ → C} (ε : ℝ)
  (solve : Telescopic.FoldSolver K fold) : Prop :=
  ∀ (R : ℕ) (c : C), Nonempty { s // fold ↑s ≠ c } → Telescopic.IsCutoffSolve ε (solve R c)
```

Rests on: `Telescopic.FoldSolver`, `Telescopic.IsCutoffSolve`, `Telescopic.IsSvd`, `Telescopic.flooredSolve`

### `Telescopic.exists_solvesFolds`
<!-- Telescopic.exists_solvesFolds | 7760086840197981603 | 1365488050436173403 -->

Such a solver exists.

```lean
Telescopic.exists_solvesFolds.{u_3, u_4} {C : Type u_3} [DecidableEq C] (K : Type u_4) [Fintype K] (fold : ℕ → C)
  (ε : ℝ) : ∃ solve, Telescopic.SolvesFolds ε solve
```

Rests on: `Telescopic.FoldSolver`, `Telescopic.SolvesFolds`, `Telescopic.IsCutoffSolve`, `Telescopic.IsSvd`, `Telescopic.flooredSolve`

### `Telescopic.FoldRule`
<!-- Telescopic.FoldRule | 13918763977968790450 | 7076779354031804948 -->

A rule for every fold and every number `R` of replicates that decides from the training rows
whether the weights are kept.

```lean
Telescopic.FoldRule.{u_3, u_4} {C : Type u_3} (K : Type u_4) (fold : ℕ → C) : Type (max u_3 u_4) :=
  (R : ℕ) → (c : C) → ({ s // fold ↑s ≠ c } → ℝ × (K → ℝ)) → Prop
```

### `Telescopic.adjustedEstimate`
<!-- Telescopic.adjustedEstimate | 8510124528365479649 | 12384172763081843238 -->

The adjusted estimate from the first `R` replicates, with the least-squares weights for the
folds whose training rows satisfy `keep` and the weights 0 for the others.

```lean
Telescopic.adjustedEstimate.{u_1, u_3} {K : Type u_1} {C : Type u_3} [Fintype K] {fold : ℕ → C}
  (solve : Telescopic.FoldSolver K fold) (keep : Telescopic.FoldRule K fold) (R : ℕ) (x : Fin R → ℝ × (K → ℝ)) : ℝ :=
  Telescopic.crossFitEstimate (fun s => fold ↑s) (fun c => Telescopic.keptWeights (solve R c) (keep R c)) x
```

Rests on: `Telescopic.FoldSolver`, `Telescopic.FoldRule`, `Telescopic.crossFitEstimate`, `Telescopic.adjusted`, `Telescopic.keptWeights`

### `Telescopic.adjustedError`
<!-- Telescopic.adjustedError | 6548055462504228751 | 17229297699723966502 -->

The jackknife standard error from the first `R` replicates: the standard error of the mean of
the pseudo-values.

```lean
Telescopic.adjustedError.{u_1, u_3} {K : Type u_1} {C : Type u_3} [Fintype K] [DecidableEq C] {fold : ℕ → C} [Fintype C]
  (solve : Telescopic.FoldSolver K fold) (keep : Telescopic.FoldRule K fold) (R : ℕ) (x : Fin R → ℝ × (K → ℝ)) : ℝ :=
  Telescopic.standardError (Telescopic.pseudoValue (fun s => fold ↑s) (solve R) (keep R) x)
```

Rests on: `Telescopic.FoldSolver`, `Telescopic.FoldRule`, `Telescopic.standardError`, `Telescopic.sampleVariance`, `Telescopic.spread`, `Telescopic.mean`, `Telescopic.pseudoValue`, `Telescopic.adjusted`, `Telescopic.keptWeights`, `Telescopic.foldChange`, `Telescopic.foldSum`, `Telescopic.looResidual`, `Telescopic.leverage`

### `Telescopic.foldSize`
<!-- Telescopic.foldSize | 11978654932091832025 | 16020581486849392955 -->

One plus the squared lengths of the sums of `z` over the folds, divided by `R`. Its mean stays
bounded as `R` grows, and it bounds the errors that the weights cause.

```lean
Telescopic.foldSize.{u_1, u_3} {K : Type u_1} {C : Type u_3} [Fintype K] [DecidableEq C] [Fintype C] (fold : ℕ → C)
  (R : ℕ) (x : Fin R → ℝ × (K → ℝ)) : ℝ :=
  (1 : ℝ) + (∑ c, ∑ k, Telescopic.foldSum (fun s => fold ↑s) x c k ^ (2 : ℕ)) / ↑R
```

Rests on: `Telescopic.foldSum`

### `Telescopic.ControlRows.ae_eventually_close`
<!-- Telescopic.ControlRows.ae_eventually_close | 151301840689916857 | 1844297985457222257 -->

**The estimate and the pseudo-values are close to independent values.** Let the rows satisfy
`ControlRows`, and let infinitely many replicates lie outside each fold. Let `solve` compute least
squares through a pseudo-inverse with a relative cutoff `ε` such that `ε² L < l`, and let `η < 1`.
Keep the weights of a fold unless a training row makes a column of `z` heavy-tailed, a leverage
exceeds `1 - η`, or the leave-one-out error of the fit is not below that of the mean alone. With
probability 1, for every `δ > 0` and from some `R` on, two quantities are at most `δ` times
`foldSize`. The first is `√R` times the distance between the adjusted estimate and the mean of
`a_r - z_r · b`. The second is the average squared distance between the pseudo-values and the values
`a_r - z_r · b`.

```lean
Telescopic.ControlRows.ae_eventually_close.{u_1, u_2, u_3} {K : Type u_1} {Ω : Type u_2} {C : Type u_3} [Fintype K]
  [MeasurableSpace Ω] [DecidableEq C] {μ : MeasureTheory.Measure Ω} [MeasureTheory.IsProbabilityMeasure μ]
  {X : ℕ → Ω → ℝ × (K → ℝ)} {θ : ℝ} {b : K → ℝ} {σ l L : ℝ} {fold : ℕ → C} (h : Telescopic.ControlRows μ X θ b σ l L)
  [Fintype C] (hfold : ∀ (c : C), {r | fold r ≠ c}.Infinite) {ε : ℝ} (hεL : ε ^ (2 : ℕ) * L < l)
  {solve : Telescopic.FoldSolver K fold} (hs : Telescopic.SolvesFolds ε solve) (ρ : ℝ) {η : ℝ} (hη : η < (1 : ℝ))
  {keep : Telescopic.FoldRule K fold}
  (hkeep : ∀ (R : ℕ) (c : C), keep R c = fun x => ¬Telescopic.Drops (solve R c) ρ η x) :
  ∀ᵐ (ω : Ω) ∂μ,
    ∀ δ > (0 : ℝ),
      ∀ᶠ (R : ℕ) in Filter.atTop,
        |√↑R *
                (Telescopic.adjustedEstimate solve keep R (Telescopic.firstRows X R ω) -
                  Telescopic.mean fun r => Telescopic.fixedValue b (Telescopic.firstRows X R ω r))| ≤
            δ * Telescopic.foldSize fold R (Telescopic.firstRows X R ω) ∧
          (∑ r,
                (Telescopic.pseudoValue (fun s => fold ↑s) (solve R) (keep R) (Telescopic.firstRows X R ω) r -
                    Telescopic.fixedValue b (Telescopic.firstRows X R ω r)) ^
                  (2 : ℕ)) /
              ↑R ≤
            δ * Telescopic.foldSize fold R (Telescopic.firstRows X R ω)
```

Rests on: `Telescopic.ControlRows`, `Telescopic.rowDot`, `Telescopic.FoldSolver`, `Telescopic.SolvesFolds`, `Telescopic.IsCutoffSolve`, `Telescopic.IsSvd`, `Telescopic.flooredSolve`, `Telescopic.FoldRule`, `Telescopic.Drops`, `Telescopic.HeavyTail`, `Telescopic.spread`, `Telescopic.mean`, `Telescopic.leverage`, `Telescopic.looResidual`, `Telescopic.adjustedEstimate`, `Telescopic.crossFitEstimate`, `Telescopic.adjusted`, `Telescopic.keptWeights`, `Telescopic.firstRows`, `Telescopic.fixedValue`, `Telescopic.foldSize`, `Telescopic.foldSum`, `Telescopic.pseudoValue`, `Telescopic.foldChange`

## Telescopic.Errors.FalseAlarm

### `Telescopic.testValue`
<!-- Telescopic.testValue | 13204078715536105980 | 7621167130662905947 -->

The largest values of the first test, as the code takes them: a function `T` of the number of
training rows of the fold. In the code `T n` is a quantile of Student's t distribution with `n - 1`
degrees of freedom.

```lean
Telescopic.testValue.{u_3} {C : Type u_3} [DecidableEq C] (fold : ℕ → C) (T : ℕ → ℝ) (R : ℕ) (c : C) : ℝ :=
  T (Fintype.card { s // fold ↑s ≠ c })
```

### `Telescopic.ControlRows.eventually_measure_rejects_le`
<!-- Telescopic.ControlRows.eventually_measure_rejects_le | 2959710818982907659 | 2234869294137037819 -->

**The first test seldom rejects.** Let the rows satisfy `ControlRows`, and let infinitely many
replicates lie outside each fold. Let the largest values `T n` of the test for `n` training rows
converge to `τ` as `n` grows. For every `δ > 0` and from some `R` on, the probability that the test
for a mean of `z` far from 0 rejects some fold is at most `J q P(|Z| > τ) + δ`, for `J` folds, `q`
columns of `z` and `Z` standard normal. The code takes the quantiles for which `P(|Z| > τ)` is
`10⁻³ / (J q)`, so that the first part is `10⁻³`.

```lean
Telescopic.ControlRows.eventually_measure_rejects_le.{u_1, u_2, u_3} {K : Type u_1} {Ω : Type u_2} {C : Type u_3}
  [Fintype K] [MeasurableSpace Ω] [DecidableEq C] {μ : MeasureTheory.Measure Ω} [MeasureTheory.IsProbabilityMeasure μ]
  {X : ℕ → Ω → ℝ × (K → ℝ)} {θ : ℝ} {b : K → ℝ} {σ l L : ℝ} {fold : ℕ → C} (h : Telescopic.ControlRows μ X θ b σ l L)
  [Fintype C] (hfold : ∀ (c : C), {r | fold r ≠ c}.Infinite) {T : ℕ → ℝ} {τ : ℝ}
  (hT : Filter.Tendsto T Filter.atTop (nhds τ)) {δ : ℝ} (hδ : (0 : ℝ) < δ) :
  ∀ᶠ (R : ℕ) in Filter.atTop,
    μ.real {ω | ∃ c, Telescopic.Rejects (Telescopic.testValue fold T R c) fun s => X (↑↑s) ω} ≤
      ↑(Fintype.card C) * ↑(Fintype.card K) * (ProbabilityTheory.gaussianReal (0 : ℝ) (1 : NNReal)).real {z | τ < |z|} +
        δ
```

Rests on: `Telescopic.ControlRows`, `Telescopic.rowDot`, `Telescopic.Rejects`, `Telescopic.FarFromZero`, `Telescopic.spread`, `Telescopic.mean`, `Telescopic.testValue`

## Telescopic.Errors.Adjusted

### `Telescopic.codeKeeps`
<!-- Telescopic.codeKeeps | 10024994734572523934 | 16862704659657982357 -->

**The decisions of the code.** The weights of the fold `c` are kept if its training rows pass
the test for a mean of `z` far from 0, with the largest value `t R c`, and the other tests
(`Drops`).

```lean
Telescopic.codeKeeps.{u_1, u_3} {K : Type u_1} {C : Type u_3} [Fintype K] [DecidableEq C] {fold : ℕ → C}
  (solve : Telescopic.FoldSolver K fold) (t : ℕ → C → ℝ) (ρ η : ℝ) : Telescopic.FoldRule K fold :=
  ¬(Telescopic.Rejects (t R c) x ∨ Telescopic.Drops (solve R c) ρ η x)
```

Rests on: `Telescopic.FoldSolver`, `Telescopic.FoldRule`, `Telescopic.Rejects`, `Telescopic.FarFromZero`, `Telescopic.spread`, `Telescopic.mean`, `Telescopic.Drops`, `Telescopic.HeavyTail`, `Telescopic.leverage`, `Telescopic.looResidual`

### `Telescopic.adjustedEstimate_codeKeeps`
<!-- Telescopic.adjustedEstimate_codeKeeps | 12259211296212995196 | 1716659762719523704 -->

With these decisions the adjusted estimate is the cross-fitted estimate with `codeWeights`.

```lean
Telescopic.adjustedEstimate_codeKeeps.{u_1, u_3} {K : Type u_1} {C : Type u_3} [Fintype K] [DecidableEq C]
  {fold : ℕ → C} (solve : Telescopic.FoldSolver K fold) (t : ℕ → C → ℝ) (ρ η : ℝ) (R : ℕ) :
  Telescopic.adjustedEstimate solve (Telescopic.codeKeeps solve t ρ η) R =
    Telescopic.crossFitEstimate (fun s => fold ↑s) fun c => Telescopic.codeWeights (solve R c) (t R c) ρ η
```

Rests on: `Telescopic.FoldSolver`, `Telescopic.adjustedEstimate`, `Telescopic.FoldRule`, `Telescopic.crossFitEstimate`, `Telescopic.adjusted`, `Telescopic.keptWeights`, `Telescopic.codeKeeps`, `Telescopic.Rejects`, `Telescopic.FarFromZero`, `Telescopic.spread`, `Telescopic.mean`, `Telescopic.Drops`, `Telescopic.HeavyTail`, `Telescopic.leverage`, `Telescopic.looResidual`, `Telescopic.codeWeights`

### `Telescopic.ControlRows.tendsto_coverage_adjusted`
<!-- Telescopic.ControlRows.tendsto_coverage_adjusted | 11141424348439707220 | 5920377702496579485 -->

**The interval without the first test.** Let the rows satisfy `ControlRows`, and let infinitely
many replicates lie outside each fold. Let `solve` compute least squares through a pseudo-inverse
with a relative cutoff `ε > 0` such that `ε² L < l`, and let `η < 1`. The weights of a fold are kept
or set to 0 by the tests of the code, except the test for a mean of `z` far from 0. Let the
multipliers `c R` converge to `c'`. Then the probability that the interval of the adjusted estimate
with the jackknife standard error contains `θ` converges to `P(|Z| ≤ c')` for `Z` standard
normal.

```lean
Telescopic.ControlRows.tendsto_coverage_adjusted.{u_1, u_2, u_3} {K : Type u_1} {Ω : Type u_2} {C : Type u_3}
  [Fintype K] [MeasurableSpace Ω] [DecidableEq C] {μ : MeasureTheory.Measure Ω} [MeasureTheory.IsProbabilityMeasure μ]
  {X : ℕ → Ω → ℝ × (K → ℝ)} {θ : ℝ} {b : K → ℝ} {σ l L : ℝ} {fold : ℕ → C} (h : Telescopic.ControlRows μ X θ b σ l L)
  [Fintype C] (hfold : ∀ (c : C), {r | fold r ≠ c}.Infinite) {ε : ℝ} (hε : (0 : ℝ) < ε) (hεL : ε ^ (2 : ℕ) * L < l)
  {solve : Telescopic.FoldSolver K fold} (hs : Telescopic.SolvesFolds ε solve) (ρ : ℝ) {η : ℝ} (hη : η < (1 : ℝ))
  {c : ℕ → ℝ} {c' : ℝ} (hc : Filter.Tendsto c Filter.atTop (nhds c')) :
  Filter.Tendsto
    (fun R =>
      μ.real
        {ω |
          |Telescopic.adjustedEstimate solve (fun R c x => ¬Telescopic.Drops (solve R c) ρ η x) R
                  (Telescopic.firstRows X R ω) -
                θ| ≤
            c R *
              Telescopic.adjustedError solve (fun R c x => ¬Telescopic.Drops (solve R c) ρ η x) R
                (Telescopic.firstRows X R ω)})
    Filter.atTop (nhds ((ProbabilityTheory.gaussianReal (0 : ℝ) (1 : NNReal)).real {z | |z| ≤ c'}))
```

Rests on: `Telescopic.ControlRows`, `Telescopic.rowDot`, `Telescopic.FoldSolver`, `Telescopic.SolvesFolds`, `Telescopic.IsCutoffSolve`, `Telescopic.IsSvd`, `Telescopic.flooredSolve`, `Telescopic.adjustedEstimate`, `Telescopic.FoldRule`, `Telescopic.crossFitEstimate`, `Telescopic.adjusted`, `Telescopic.keptWeights`, `Telescopic.Drops`, `Telescopic.HeavyTail`, `Telescopic.spread`, `Telescopic.mean`, `Telescopic.leverage`, `Telescopic.looResidual`, `Telescopic.firstRows`, `Telescopic.adjustedError`, `Telescopic.standardError`, `Telescopic.sampleVariance`, `Telescopic.pseudoValue`, `Telescopic.foldChange`, `Telescopic.foldSum`

### `Telescopic.ControlRows.eventually_abs_coverage_code_sub_le`
<!-- Telescopic.ControlRows.eventually_abs_coverage_code_sub_le | 7779905359459031133 | 17259155535833006347 -->

**The interval of the code.** Let the rows satisfy `ControlRows`, and let infinitely many
replicates lie outside each fold. Let `solve` compute least squares through a pseudo-inverse with a
relative cutoff `ε > 0` such that `ε² L < l`, and let `η < 1`. Let the multipliers `c R` converge to
`c'`. The estimate takes the weights of the code (`codeWeights`), and its standard error is that of
the mean of the pseudo-values. Then, for every `δ > 0` and from some `R` on, the coverage of the
interval differs from `P(|Z| ≤ c')` by at most `δ` plus the probability that the test for a mean of
`z` far from 0 rejects some fold. Here `Z` is standard normal. The largest values `t R c` of the
test can be any numbers.

```lean
Telescopic.ControlRows.eventually_abs_coverage_code_sub_le.{u_1, u_2, u_3} {K : Type u_1} {Ω : Type u_2} {C : Type u_3}
  [Fintype K] [MeasurableSpace Ω] [DecidableEq C] {μ : MeasureTheory.Measure Ω} [MeasureTheory.IsProbabilityMeasure μ]
  {X : ℕ → Ω → ℝ × (K → ℝ)} {θ : ℝ} {b : K → ℝ} {σ l L : ℝ} {fold : ℕ → C} (h : Telescopic.ControlRows μ X θ b σ l L)
  [Fintype C] (hfold : ∀ (c : C), {r | fold r ≠ c}.Infinite) {ε : ℝ} (hε : (0 : ℝ) < ε) (hεL : ε ^ (2 : ℕ) * L < l)
  {solve : Telescopic.FoldSolver K fold} (hs : Telescopic.SolvesFolds ε solve) (t : ℕ → C → ℝ) (ρ : ℝ) {η : ℝ}
  (hη : η < (1 : ℝ)) {c : ℕ → ℝ} {c' : ℝ} (hc : Filter.Tendsto c Filter.atTop (nhds c')) {δ : ℝ} (hδ : (0 : ℝ) < δ) :
  ∀ᶠ (R : ℕ) in Filter.atTop,
    |μ.real
            {ω |
              |Telescopic.crossFitEstimate (fun s => fold ↑s) (fun c => Telescopic.codeWeights (solve R c) (t R c) ρ η)
                      (Telescopic.firstRows X R ω) -
                    θ| ≤
                c R *
                  Telescopic.adjustedError solve (Telescopic.codeKeeps solve t ρ η) R (Telescopic.firstRows X R ω)} -
          (ProbabilityTheory.gaussianReal (0 : ℝ) (1 : NNReal)).real {z | |z| ≤ c'}| ≤
      δ + μ.real {ω | ∃ c, Telescopic.Rejects (t R c) fun s => X (↑↑s) ω}
```

Rests on: `Telescopic.ControlRows`, `Telescopic.rowDot`, `Telescopic.FoldSolver`, `Telescopic.SolvesFolds`, `Telescopic.IsCutoffSolve`, `Telescopic.IsSvd`, `Telescopic.flooredSolve`, `Telescopic.crossFitEstimate`, `Telescopic.adjusted`, `Telescopic.codeWeights`, `Telescopic.FarFromZero`, `Telescopic.spread`, `Telescopic.mean`, `Telescopic.HeavyTail`, `Telescopic.leverage`, `Telescopic.looResidual`, `Telescopic.firstRows`, `Telescopic.adjustedError`, `Telescopic.FoldRule`, `Telescopic.standardError`, `Telescopic.sampleVariance`, `Telescopic.pseudoValue`, `Telescopic.keptWeights`, `Telescopic.foldChange`, `Telescopic.foldSum`, `Telescopic.codeKeeps`, `Telescopic.Rejects`, `Telescopic.Drops`

### `Telescopic.ControlRows.eventually_abs_coverage_code_sub_le_level`
<!-- Telescopic.ControlRows.eventually_abs_coverage_code_sub_le_level | 12018139253118037705 | 9004156318439571006 -->

**The interval of the code with the size of its first test.** Under the conditions of
`eventually_abs_coverage_code_sub_le`, let the largest value of the test for a mean of `z` far from
0 be `T n` for `n` training rows, and let `T n` converge to `τ`. Then, for every `δ > 0` and from
some `R` on, the coverage of the interval differs from `P(|Z| ≤ c')` by at most `δ` plus
`J q P(|Z| > τ)`, for `J` folds and `q` columns of `z`. `AdjustedExample.lean` applies this theorem
to rows that satisfy all conditions, and `Invertible.lean` shows when `ControlRows` holds.

```lean
Telescopic.ControlRows.eventually_abs_coverage_code_sub_le_level.{u_1, u_2, u_3} {K : Type u_1} {Ω : Type u_2}
  {C : Type u_3} [Fintype K] [MeasurableSpace Ω] [DecidableEq C] {μ : MeasureTheory.Measure Ω}
  [MeasureTheory.IsProbabilityMeasure μ] {X : ℕ → Ω → ℝ × (K → ℝ)} {θ : ℝ} {b : K → ℝ} {σ l L : ℝ} {fold : ℕ → C}
  (h : Telescopic.ControlRows μ X θ b σ l L) [Fintype C] (hfold : ∀ (c : C), {r | fold r ≠ c}.Infinite) {ε : ℝ}
  (hε : (0 : ℝ) < ε) (hεL : ε ^ (2 : ℕ) * L < l) {solve : Telescopic.FoldSolver K fold}
  (hs : Telescopic.SolvesFolds ε solve) {T : ℕ → ℝ} {τ : ℝ} (hT : Filter.Tendsto T Filter.atTop (nhds τ)) (ρ : ℝ)
  {η : ℝ} (hη : η < (1 : ℝ)) {c : ℕ → ℝ} {c' : ℝ} (hc : Filter.Tendsto c Filter.atTop (nhds c')) {δ : ℝ}
  (hδ : (0 : ℝ) < δ) :
  ∀ᶠ (R : ℕ) in Filter.atTop,
    |μ.real
            {ω |
              |Telescopic.crossFitEstimate (fun s => fold ↑s)
                      (fun c => Telescopic.codeWeights (solve R c) (Telescopic.testValue fold T R c) ρ η)
                      (Telescopic.firstRows X R ω) -
                    θ| ≤
                c R *
                  Telescopic.adjustedError solve (Telescopic.codeKeeps solve (Telescopic.testValue fold T) ρ η) R
                    (Telescopic.firstRows X R ω)} -
          (ProbabilityTheory.gaussianReal (0 : ℝ) (1 : NNReal)).real {z | |z| ≤ c'}| ≤
      δ +
        ↑(Fintype.card C) * ↑(Fintype.card K) * (ProbabilityTheory.gaussianReal (0 : ℝ) (1 : NNReal)).real {z | τ < |z|}
```

Rests on: `Telescopic.ControlRows`, `Telescopic.rowDot`, `Telescopic.FoldSolver`, `Telescopic.SolvesFolds`, `Telescopic.IsCutoffSolve`, `Telescopic.IsSvd`, `Telescopic.flooredSolve`, `Telescopic.crossFitEstimate`, `Telescopic.adjusted`, `Telescopic.codeWeights`, `Telescopic.FarFromZero`, `Telescopic.spread`, `Telescopic.mean`, `Telescopic.HeavyTail`, `Telescopic.leverage`, `Telescopic.looResidual`, `Telescopic.testValue`, `Telescopic.firstRows`, `Telescopic.adjustedError`, `Telescopic.FoldRule`, `Telescopic.standardError`, `Telescopic.sampleVariance`, `Telescopic.pseudoValue`, `Telescopic.keptWeights`, `Telescopic.foldChange`, `Telescopic.foldSum`, `Telescopic.codeKeeps`, `Telescopic.Rejects`, `Telescopic.Drops`

### `Telescopic.ControlRows.eventually_abs_coverage_code_sub_level_le`
<!-- Telescopic.ControlRows.eventually_abs_coverage_code_sub_level_le | 15919081170321316138 | 1493989236554534079 -->

**The interval of the code at its level.** Under the conditions of
`eventually_abs_coverage_code_sub_le`, let the multiplier be `studentMultiplier ℓ R`, and let the
largest value of the first test for `n` training rows be `studentMultiplier (1 - α / (J q)) n`, for
`J` folds and `q` columns of `z`, with `0 < ℓ < 1` and `0 < α < 1`. Then, for every `δ > 0` and from
some `R` on, the coverage of the interval differs from `ℓ` by at most `δ + α`. The code takes
`α = 10⁻³`.

```lean
Telescopic.ControlRows.eventually_abs_coverage_code_sub_level_le.{u_1, u_2, u_3} {K : Type u_1} {Ω : Type u_2}
  {C : Type u_3} [Fintype K] [MeasurableSpace Ω] [DecidableEq C] {μ : MeasureTheory.Measure Ω}
  [MeasureTheory.IsProbabilityMeasure μ] {X : ℕ → Ω → ℝ × (K → ℝ)} {θ : ℝ} {b : K → ℝ} {σ l L : ℝ} {fold : ℕ → C}
  (h : Telescopic.ControlRows μ X θ b σ l L) [Nonempty K] [Fintype C] [Nonempty C]
  (hfold : ∀ (c : C), {r | fold r ≠ c}.Infinite) {ε : ℝ} (hε : (0 : ℝ) < ε) (hεL : ε ^ (2 : ℕ) * L < l)
  {solve : Telescopic.FoldSolver K fold} (hs : Telescopic.SolvesFolds ε solve) (ρ : ℝ) {η : ℝ} (hη : η < (1 : ℝ))
  {α ℓ : ℝ} (hα : α ∈ Set.Ioo (0 : ℝ) (1 : ℝ)) (hℓ : ℓ ∈ Set.Ioo (0 : ℝ) (1 : ℝ)) {T : ℕ → ℝ}
  (hT : T = Telescopic.studentMultiplier ((1 : ℝ) - α / (↑(Fintype.card C) * ↑(Fintype.card K)))) {δ : ℝ}
  (hδ : (0 : ℝ) < δ) :
  ∀ᶠ (R : ℕ) in Filter.atTop,
    |μ.real
            {ω |
              |Telescopic.crossFitEstimate (fun s => fold ↑s)
                      (fun c => Telescopic.codeWeights (solve R c) (Telescopic.testValue fold T R c) ρ η)
                      (Telescopic.firstRows X R ω) -
                    θ| ≤
                Telescopic.studentMultiplier ℓ R *
                  Telescopic.adjustedError solve (Telescopic.codeKeeps solve (Telescopic.testValue fold T) ρ η) R
                    (Telescopic.firstRows X R ω)} -
          ℓ| ≤
      δ + α
```

Rests on: `Telescopic.ControlRows`, `Telescopic.rowDot`, `Telescopic.FoldSolver`, `Telescopic.SolvesFolds`, `Telescopic.IsCutoffSolve`, `Telescopic.IsSvd`, `Telescopic.flooredSolve`, `Telescopic.studentMultiplier`, `Telescopic.lawQuantile`, `Telescopic.absStudentLaw`, `Telescopic.studentRatio`, `Telescopic.mean`, `Telescopic.standardError`, `Telescopic.sampleVariance`, `Telescopic.spread`, `Telescopic.normalReplicates`, `Telescopic.crossFitEstimate`, `Telescopic.adjusted`, `Telescopic.codeWeights`, `Telescopic.FarFromZero`, `Telescopic.HeavyTail`, `Telescopic.leverage`, `Telescopic.looResidual`, `Telescopic.testValue`, `Telescopic.firstRows`, `Telescopic.adjustedError`, `Telescopic.FoldRule`, `Telescopic.pseudoValue`, `Telescopic.keptWeights`, `Telescopic.foldChange`, `Telescopic.foldSum`, `Telescopic.codeKeeps`, `Telescopic.Rejects`, `Telescopic.Drops`

## Telescopic.Errors.Invertible

### `Telescopic.exists_controlRows`
<!-- Telescopic.exists_controlRows | 14379371759855341835 | 8392447192912552530 -->

**The conditions on the rows hold** for some best weight `b` and some constants `σ`, `l` and `L`
in the following case. The rows `(a_r, z_r)` are independent with the same law and have finite
second moments, and `z` has mean 0. The covariance matrix of `z` is invertible, which means that no
combination `z · v` with `v ≠ 0` has the second moment 0. And no affine function of `z` equals `a`
with probability 1. The rows of `AdjustedExample.lean` satisfy these conditions.

```lean
Telescopic.exists_controlRows.{u_1, u_2} {K : Type u_1} {Ω : Type u_2} [Fintype K] [MeasurableSpace Ω]
  {μ : MeasureTheory.Measure Ω} [MeasureTheory.IsProbabilityMeasure μ] {X : ℕ → Ω → ℝ × (K → ℝ)}
  (hX : ∀ (r : ℕ), Measurable (X r)) (hind : ProbabilityTheory.iIndepFun X μ)
  (hid : ∀ (r : ℕ), ProbabilityTheory.IdentDistrib (X r) (X (0 : ℕ)) μ μ)
  (hmem : MeasureTheory.MemLp (X (0 : ℕ)) (2 : ENNReal) μ) (hz : ∀ (k : K), ∫ (ω : Ω), (X (0 : ℕ) ω).2 k ∂μ = (0 : ℝ))
  (hcov : ∀ (v : K → ℝ), v ≠ (0 : K → ℝ) → (0 : ℝ) < ∫ (ω : Ω), (∑ k, (X (0 : ℕ) ω).2 k * v k) ^ (2 : ℕ) ∂μ)
  (ha : ∀ (θ : ℝ) (b : K → ℝ), ¬∀ᵐ (ω : Ω) ∂μ, (X (0 : ℕ) ω).1 = θ + ∑ k, (X (0 : ℕ) ω).2 k * b k) :
  ∃ b σ l L, Telescopic.ControlRows μ X (∫ (ω : Ω), (X (0 : ℕ) ω).1 ∂μ) b σ l L
```

Rests on: `Telescopic.ControlRows`, `Telescopic.rowDot`

## Telescopic.Errors.AdjustedExample

### `Telescopic.Example.coinSign`
<!-- Telescopic.Example.coinSign | 2527276828484933648 | 18384254093706182554 -->

The value `1` or `-1` of a coin.

```lean
Telescopic.Example.coinSign (x : Bool) : ℝ :=
  if x = true then (1 : ℝ) else (-1 : ℝ)
```

### `Telescopic.Example.coins`
<!-- Telescopic.Example.coins | 6321389679444530575 | 7428177929421011356 -->

The law of two independent fair coins.

```lean
Telescopic.Example.coins : MeasureTheory.Measure (Bool × Bool) :=
  (4 : ENNReal)⁻¹ • MeasureTheory.Measure.count
```

### `Telescopic.Example.coinRow`
<!-- Telescopic.Example.coinRow | 7794093226087226102 | 17508277674193809715 -->

The row `(a, z)` of a replicate: the sum of its coins and the first coin.

```lean
Telescopic.Example.coinRow (x : Bool × Bool) : ℝ × (Unit → ℝ) :=
  (Telescopic.Example.coinSign x.1 + Telescopic.Example.coinSign x.2, fun x_1 => Telescopic.Example.coinSign x.1)
```

Rests on: `Telescopic.Example.coinSign`

### `Telescopic.Example.ae_tendsto_varianceShare_coins`
<!-- Telescopic.Example.ae_tendsto_varianceShare_coins | 1536646359920477605 | 5596672552629415453 -->

The largest share of one replicate in the variance of these estimates `a` tends to 0 with
probability 1.

```lean
Telescopic.Example.ae_tendsto_varianceShare_coins (ρ : ℝ) :
  ∀ᵐ (ω : ℕ → Bool × Bool) ∂MeasureTheory.Measure.infinitePi fun x => Telescopic.Example.coins,
    Filter.Tendsto (fun R => Telescopic.varianceShare ρ fun r => (Telescopic.Example.coinRow (ω ↑r)).1) Filter.atTop
      (nhds (0 : ℝ))
```

Rests on: `Telescopic.varianceShare`, `Telescopic.spread`, `Telescopic.mean`, `Telescopic.Example.coinRow`, `Telescopic.Example.coinSign`, `Telescopic.Example.coins`

### `Telescopic.Example.eventually_abs_coverage_coins_sub_le`
<!-- Telescopic.Example.eventually_abs_coverage_coins_sub_le | 4048383166118717926 | 10296876717361572084 -->

**The interval of the code for these rows.** With four folds by position, a relative cutoff `ε`
between 0 and 1, largest values `T n` of the first test that converge to `τ`, and multipliers that
converge to `c'`, the coverage differs from `P(|Z| ≤ c')` by at most `δ + 4 P(|Z| > τ)` from some
number of replicates on, for every `δ > 0`.

```lean
Telescopic.Example.eventually_abs_coverage_coins_sub_le {ε : ℝ} (hε : (0 : ℝ) < ε) (hε1 : ε < (1 : ℝ))
  {solve : Telescopic.FoldSolver Unit (Telescopic.positionFold (4 : ℕ))} (hs : Telescopic.SolvesFolds ε solve)
  {T : ℕ → ℝ} {τ : ℝ} (hT : Filter.Tendsto T Filter.atTop (nhds τ)) (ρ : ℝ) {η : ℝ} (hη : η < (1 : ℝ)) {c : ℕ → ℝ}
  {c' : ℝ} (hc : Filter.Tendsto c Filter.atTop (nhds c')) {δ : ℝ} (hδ : (0 : ℝ) < δ) :
  ∀ᶠ (R : ℕ) in Filter.atTop,
    |(MeasureTheory.Measure.infinitePi fun x => Telescopic.Example.coins).real
            {ω |
              |(Telescopic.crossFitEstimate (fun s => Telescopic.positionFold (4 : ℕ) ↑s)
                      (fun c =>
                        Telescopic.codeWeights (solve R c)
                          (Telescopic.testValue (Telescopic.positionFold (4 : ℕ)) T R c) ρ η)
                      fun r => Telescopic.Example.coinRow (ω ↑r)) -
                    (0 : ℝ)| ≤
                c R *
                  Telescopic.adjustedError solve
                    (Telescopic.codeKeeps solve (Telescopic.testValue (Telescopic.positionFold (4 : ℕ)) T) ρ η) R
                    fun r => Telescopic.Example.coinRow (ω ↑r)} -
          (ProbabilityTheory.gaussianReal (0 : ℝ) (1 : NNReal)).real {z | |z| ≤ c'}| ≤
      δ + (4 : ℝ) * (ProbabilityTheory.gaussianReal (0 : ℝ) (1 : NNReal)).real {z | τ < |z|}
```

Rests on: `Telescopic.FoldSolver`, `Telescopic.positionFold`, `Telescopic.SolvesFolds`, `Telescopic.IsCutoffSolve`, `Telescopic.IsSvd`, `Telescopic.flooredSolve`, `Telescopic.Example.coins`, `Telescopic.crossFitEstimate`, `Telescopic.adjusted`, `Telescopic.codeWeights`, `Telescopic.FarFromZero`, `Telescopic.spread`, `Telescopic.mean`, `Telescopic.HeavyTail`, `Telescopic.leverage`, `Telescopic.looResidual`, `Telescopic.testValue`, `Telescopic.Example.coinRow`, `Telescopic.Example.coinSign`, `Telescopic.adjustedError`, `Telescopic.FoldRule`, `Telescopic.standardError`, `Telescopic.sampleVariance`, `Telescopic.pseudoValue`, `Telescopic.keptWeights`, `Telescopic.foldChange`, `Telescopic.foldSum`, `Telescopic.codeKeeps`, `Telescopic.Rejects`, `Telescopic.Drops`

## Telescopic.Errors.Isotonic

### `Telescopic.IsIsotonicRegression`
<!-- Telescopic.IsIsotonicRegression | 6182208244314518451 | 16902977953776196135 -->

`p` is an isotonic regression of `g` if it is non-decreasing and no non-decreasing `q` has a
smaller sum of squared distances `∑ i, (g i - q i) ^ 2`. Every entry has the same weight.

```lean
Telescopic.IsIsotonicRegression.{u_1} {ι : Type u_1} [Fintype ι] [Preorder ι] (g p : ι → ℝ) : Prop
Telescopic.IsIsotonicRegression.mk.{u_1} {ι : Type u_1} [Fintype ι] [Preorder ι] {g p : ι → ℝ} (monotone : Monotone p)
  (sum_le : ∀ (q : ι → ℝ), Monotone q → ∑ i, (g i - p i) ^ (2 : ℕ) ≤ ∑ i, (g i - q i) ^ (2 : ℕ)) :
  Telescopic.IsIsotonicRegression g p
```

### `Telescopic.exists_isIsotonicRegression`
<!-- Telescopic.exists_isIsotonicRegression | 11230572340122160905 | 15630702921969814873 -->

**The isotonic regression exists**, for every `g` on a finite ordered set. The non-decreasing
functions form a closed convex set, and a point has a nearest point in such a set.

```lean
Telescopic.exists_isIsotonicRegression.{u_1} {ι : Type u_1} [Fintype ι] [Preorder ι] (g : ι → ℝ) :
  ∃ p, Telescopic.IsIsotonicRegression g p
```

Rests on: `Telescopic.IsIsotonicRegression`

### `Telescopic.IsIsotonicRegression.unique`
<!-- Telescopic.IsIsotonicRegression.unique | 9711268934017555756 | 14718760540189242714 -->

**The isotonic regression is unique.**

```lean
Telescopic.IsIsotonicRegression.unique.{u_1} {ι : Type u_1} [Fintype ι] [Preorder ι] {g p q : ι → ℝ}
  (hp : Telescopic.IsIsotonicRegression g p) (hq : Telescopic.IsIsotonicRegression g q) : p = q
```

Rests on: `Telescopic.IsIsotonicRegression`

### `Telescopic.IsIsotonicRegression.abs_sub_le`
<!-- Telescopic.IsIsotonicRegression.abs_sub_le | 1380479027184516825 | 1295204469475646460 -->

**Isotonic regression does not increase the largest error.** If `F` is non-decreasing and `g` is
within `δ` of `F` at every index, so is the isotonic regression `p` of `g`. With `δ` the largest
distance from `g` to `F`, this says that the largest distance from `p` to `F` is no larger.

Proof: clip `p` to the band from `F - δ` to `F + δ`. The result is non-decreasing, and it is closer
to `g` wherever it differs from `p`. So it does not differ from `p`.

```lean
Telescopic.IsIsotonicRegression.abs_sub_le.{u_1} {ι : Type u_1} [Fintype ι] [Preorder ι] {g p : ι → ℝ}
  (hp : Telescopic.IsIsotonicRegression g p) {F : ι → ℝ} (hF : Monotone F) {δ : ℝ} (hg : ∀ (i : ι), |g i - F i| ≤ δ)
  (i : ι) : |p i - F i| ≤ δ
```

Rests on: `Telescopic.IsIsotonicRegression`

### `Telescopic.IsIsotonicRegression.le_last`
<!-- Telescopic.IsIsotonicRegression.le_last | 12807257369012121251 | 1365402581173241596 -->

At the largest index the isotonic regression is at least as large as the sequence itself. So the
last projected cumulative weight is at least the total weight.

```lean
Telescopic.IsIsotonicRegression.le_last.{u_1} {ι : Type u_1} [Fintype ι] [PartialOrder ι] {g p : ι → ℝ}
  (hp : Telescopic.IsIsotonicRegression g p) {a : ι} (ha : ∀ (i : ι), i ≤ a) : g a ≤ p a
```

Rests on: `Telescopic.IsIsotonicRegression`

### `Telescopic.isotonicRegression`
<!-- Telescopic.isotonicRegression | 14888131581994902780 | 9807300953589876201 -->

The isotonic regression of `g`, the array that `isotonic_regression(g).x` stands for.

```lean
Telescopic.isotonicRegression.{u_1} {ι : Type u_1} [Fintype ι] [Preorder ι] (g : ι → ℝ) : ι → ℝ :=
  ⋯.choose
```

Rests on: `Telescopic.IsIsotonicRegression`

### `Telescopic.clippedRegression`
<!-- Telescopic.clippedRegression | 10446220525318069032 | 11287546942130956873 -->

The isotonic regression of `g`, clipped to `[0, 1]`. It is the array `cdf` in
`weighted_quantile` when `g` holds the cumulative weights.

```lean
Telescopic.clippedRegression.{u_1} {ι : Type u_1} [Fintype ι] [Preorder ι] (g : ι → ℝ) (i : ι) : ℝ :=
  max (0 : ℝ) (min (1 : ℝ) (Telescopic.isotonicRegression g i))
```

Rests on: `Telescopic.isotonicRegression`, `Telescopic.IsIsotonicRegression`

### `Telescopic.abs_clippedRegression_sub_le`
<!-- Telescopic.abs_clippedRegression_sub_le | 4573427332919715480 | 13406687198264989928 -->

**The projection and the clipping together.** If `F` is non-decreasing with values in `[0, 1]`
and `g` is within `δ` of `F` at every index, so is the clipped isotonic regression of `g`.

```lean
Telescopic.abs_clippedRegression_sub_le.{u_1} {ι : Type u_1} [Fintype ι] [Preorder ι] {g F : ι → ℝ} (hF : Monotone F)
  (h0 : ∀ (i : ι), (0 : ℝ) ≤ F i) (h1 : ∀ (i : ι), F i ≤ (1 : ℝ)) {δ : ℝ} (hg : ∀ (i : ι), |g i - F i| ≤ δ) (i : ι) :
  |Telescopic.clippedRegression g i - F i| ≤ δ
```

Rests on: `Telescopic.clippedRegression`, `Telescopic.isotonicRegression`, `Telescopic.IsIsotonicRegression`

## Telescopic.Errors.Uniform

### `Telescopic.ae_tendstoUniformly_measure`
<!-- Telescopic.ae_tendstoUniformly_measure | 2972267307 | 12037714201032756049 -->

**Uniform convergence for random measures on the line.** Let `ξ 0, ξ 1, ...` be pairwise
independent with the same law, and let `ν` turn each of them into a finite measure on the line, in a
measurable way. Let the total mass of `ν (ξ 0)` have a finite mean. Then, with probability 1, the
average over `r < R` of the distribution functions of `ν (ξ r)` converges as `R → ∞` to its mean,
uniformly over the line. No distribution function has to be continuous.

Proof: the strong law of large numbers holds at the same time for countably many sets. For each
`ε > 0` finitely many half-lines and the whole line control the distribution function at all points
up to `2 ε`, since every distribution function is non-decreasing.

```lean
Telescopic.ae_tendstoUniformly_measure.{u_1, u_2} {Ω : Type u_1} {S : Type u_2} [MeasurableSpace Ω] [MeasurableSpace S]
  {μ : MeasureTheory.Measure Ω} {ν : S → MeasureTheory.Measure ℝ} (hν : Measurable ν)
  [∀ (a : S), MeasureTheory.IsFiniteMeasure (ν a)] {ξ : ℕ → Ω → S}
  (hindep : Pairwise fun i j => ProbabilityTheory.IndepFun (ξ i) (ξ j) μ)
  (hident : ∀ (r : ℕ), ProbabilityTheory.IdentDistrib (ξ r) (ξ (0 : ℕ)) μ μ)
  (hint : MeasureTheory.Integrable (fun ω => (ν (ξ (0 : ℕ) ω)).real Set.univ) μ) :
  ∀ᵐ (ω : Ω) ∂μ,
    TendstoUniformly (fun R t => (∑ r ∈ Finset.range R, (ν (ξ r ω)).real (Set.Iic t)) / ↑R)
      (fun t => ∫ (ω : Ω), (ν (ξ (0 : ℕ) ω)).real (Set.Iic t) ∂μ) Filter.atTop
```

### `Telescopic.signedCdf`
<!-- Telescopic.signedCdf | 8874530565799625527 | 3916061883391262874 -->

The distribution function of a signed measure with finitely many atoms: the sum of the weights
`w i` of the atoms `i` in `s` whose value `x i` is at most `t`. It can decrease in `t`.

```lean
Telescopic.signedCdf.{u_3} {ι : Type u_3} (s : Finset ι) (x w : ι → ℝ) (t : ℝ) : ℝ :=
  ∑ i ∈ s with x i ≤ t, w i
```

### `Telescopic.ae_tendstoUniformly_signedCdf`
<!-- Telescopic.ae_tendstoUniformly_signedCdf | 5537841317924738487 | 14620305524596231559 -->

**The pooled distribution function converges uniformly.** Replicate `r` is a function of a
random element `ξ r`, such as its two paths. It gives a finite set `s` of atoms from a countable
index set, with the values `x i` on the line and the signed weights `w i`. The atoms, and their
number, are random. The theorem assumes:

* the `ξ r` are pairwise independent and have the same law,
* the events `i ∈ s`, the values and the weights are measurable functions of `ξ r`,
* the total absolute weight `∑ i ∈ s, |w i|` has a finite mean,
* the distribution function of one replicate at `t` has the mean `F t`, for every `t`.

Then, with probability 1, the average of the distribution functions of the first `R` replicates
converges to `F` uniformly over the line as `R → ∞`. `F` need not be continuous.

Proof: the distribution function of the positive weights and that of the negative weights each
converge uniformly to their means, and `F` is the difference of these means.

```lean
Telescopic.ae_tendstoUniformly_signedCdf.{u_1, u_2, u_3} {Ω : Type u_1} {S : Type u_2} [MeasurableSpace Ω]
  [MeasurableSpace S] {μ : MeasureTheory.Measure Ω} {ι : Type u_3} [Countable ι] {s : S → Finset ι} {x w : S → ι → ℝ}
  (hs : ∀ (i : ι), MeasurableSet {a | i ∈ s a}) (hx : ∀ (i : ι), Measurable fun a => x a i)
  (hw : ∀ (i : ι), Measurable fun a => w a i) {ξ : ℕ → Ω → S}
  (hindep : Pairwise fun i j => ProbabilityTheory.IndepFun (ξ i) (ξ j) μ)
  (hident : ∀ (r : ℕ), ProbabilityTheory.IdentDistrib (ξ r) (ξ (0 : ℕ)) μ μ)
  (hV : MeasureTheory.Integrable (fun ω => ∑ i ∈ s (ξ (0 : ℕ) ω), |w (ξ (0 : ℕ) ω) i|) μ) {F : ℝ → ℝ}
  (hF : ∀ (t : ℝ), ∫ (ω : Ω), Telescopic.signedCdf (s (ξ (0 : ℕ) ω)) (x (ξ (0 : ℕ) ω)) (w (ξ (0 : ℕ) ω)) t ∂μ = F t) :
  ∀ᵐ (ω : Ω) ∂μ,
    TendstoUniformly
      (fun R t => (∑ r ∈ Finset.range R, Telescopic.signedCdf (s (ξ r ω)) (x (ξ r ω)) (w (ξ r ω)) t) / ↑R) F
      Filter.atTop
```

Rests on: `Telescopic.signedCdf`

## Telescopic.Errors.Quantile

### `Telescopic.mergedWeight`
<!-- Telescopic.mergedWeight | 11646068830372463639 | 12238590211197307468 -->

The weight of the distinct value `v` after the atoms with equal values are merged. It is the
entry for `v` of the array `mass` in `weighted_quantile`. The distinct values are the elements of
`s.image x`, in the order of the real numbers.

```lean
Telescopic.mergedWeight.{u_1} {ι : Type u_1} (s : Finset ι) (x w : ι → ℝ) (v : ↥(Finset.image x s)) : ℝ :=
  ∑ i ∈ s with x i = ↑v, w i
```

### `Telescopic.cumulativeWeight`
<!-- Telescopic.cumulativeWeight | 3552217265151047768 | 2931807134297467178 -->

The cumulative weight at the distinct value `u`, the sum of the merged weights of all distinct
values up to `u`. It is the entry for `u` of the array `np.cumsum(mass)`.

```lean
Telescopic.cumulativeWeight.{u_1} {ι : Type u_1} (s : Finset ι) (x w : ι → ℝ) (u : ↥(Finset.image x s)) : ℝ :=
  ∑ v with v ≤ u, Telescopic.mergedWeight s x w v
```

Rests on: `Telescopic.mergedWeight`

### `Telescopic.weightedQuantile`
<!-- Telescopic.weightedQuantile | 4357901628733061762 | 745254439358213127 -->

The `β`-quantile of the signed measure with the atoms `x i` and the weights `w i` for `i ∈ s`,
as `weighted_quantile` computes it. It is the smallest distinct value `u` at which the cumulative
weights, after isotonic regression and clipping to `[0, 1]`, are at least `β`. If there is no such
value, it is the largest distinct value. The code refuses an empty set of atoms, for which the
number here is 0.

```lean
Telescopic.weightedQuantile.{u_1} {ι : Type u_1} (s : Finset ι) (x w : ι → ℝ) (β : ℝ) : ℝ :=
  sInf
  {u |
    ∃ (hu : u ∈ Finset.image x s),
      β ≤ Telescopic.clippedRegression (Telescopic.cumulativeWeight s x w) ⟨u, hu⟩ ∨ ∀ v ∈ Finset.image x s, v ≤ u}
```

Rests on: `Telescopic.clippedRegression`, `Telescopic.isotonicRegression`, `Telescopic.IsIsotonicRegression`, `Telescopic.cumulativeWeight`, `Telescopic.mergedWeight`

### `Telescopic.isLeast_weightedQuantile`
<!-- Telescopic.isLeast_weightedQuantile | 11790346933660542981 | 16506075266385389736 -->

**Some value always qualifies.** If the weights sum to 1 and `β ≤ 1`, the reported quantile is
the smallest distinct value whose clipped cumulative weight is at least `β`. The last clipped weight
is 1, so the code never has to fall back on the largest value in exact arithmetic.

```lean
Telescopic.isLeast_weightedQuantile.{u_1} {ι : Type u_1} {s : Finset ι} {x w : ι → ℝ} {β : ℝ}
  (hw : ∑ i ∈ s, w i = (1 : ℝ)) (hβ : β ≤ (1 : ℝ)) :
  IsLeast
    {u | ∃ (hu : u ∈ Finset.image x s), β ≤ Telescopic.clippedRegression (Telescopic.cumulativeWeight s x w) ⟨u, hu⟩}
    (Telescopic.weightedQuantile s x w β)
```

Rests on: `Telescopic.clippedRegression`, `Telescopic.isotonicRegression`, `Telescopic.IsIsotonicRegression`, `Telescopic.cumulativeWeight`, `Telescopic.mergedWeight`, `Telescopic.weightedQuantile`

### `Telescopic.weightedQuantile_mem_Ioc`
<!-- Telescopic.weightedQuantile_mem_Ioc | 8792253441259461080 | 2788903038912512712 -->

**The error of a quantile.** Let `F` be non-decreasing with values in `[0, 1]`, and let the
distribution function of the atoms be within `δ` of `F` at every point. If `F a + δ < β` and
`β + 3 δ ≤ F b`, the reported `β`-quantile lies in `(a, b]`. The weights need not sum to 1.

Proof: the clipped weights are within `δ` of `F`. So no value up to `a` qualifies. The largest atom
up to `b` has the same cumulative weight as `b` itself, so it qualifies.

```lean
Telescopic.weightedQuantile_mem_Ioc.{u_1} {ι : Type u_1} {s : Finset ι} {x w : ι → ℝ} {β : ℝ} {F : ℝ → ℝ}
  (hF : Monotone F) (h0 : ∀ (t : ℝ), (0 : ℝ) ≤ F t) (h1 : ∀ (t : ℝ), F t ≤ (1 : ℝ)) {δ a b : ℝ}
  (hδ : ∀ (t : ℝ), |Telescopic.signedCdf s x w t - F t| ≤ δ) (ha : F a + δ < β) (hb : β + (3 : ℝ) * δ ≤ F b) :
  Telescopic.weightedQuantile s x w β ∈ Set.Ioc a b
```

Rests on: `Telescopic.signedCdf`, `Telescopic.weightedQuantile`, `Telescopic.clippedRegression`, `Telescopic.isotonicRegression`, `Telescopic.IsIsotonicRegression`, `Telescopic.cumulativeWeight`, `Telescopic.mergedWeight`

### `Telescopic.eventually_weightedQuantile_mem`
<!-- Telescopic.eventually_weightedQuantile_mem | 5802739674279426367 | 9853809956924842445 -->

**Uniform convergence gives convergence of the quantiles.** Let `F` be non-decreasing with
values in `[0, 1]`, below `β` to the left of `q₁` and above `β` to the right of `q₂`. Let the
distribution functions of a sequence of signed measures with finitely many atoms converge to `F`
uniformly. Then for every `ε > 0` the reported `β`-quantiles lie in `(q₁ - ε, q₂ + ε]` from some
index on.

```lean
Telescopic.eventually_weightedQuantile_mem.{u_1} {ι : Type u_1} {s : ℕ → Finset ι} {x w : ℕ → ι → ℝ} {F : ℝ → ℝ}
  (hF : Monotone F) (h0 : ∀ (t : ℝ), (0 : ℝ) ≤ F t) (h1 : ∀ (t : ℝ), F t ≤ (1 : ℝ))
  (hlim : TendstoUniformly (fun n => Telescopic.signedCdf (s n) (x n) (w n)) F Filter.atTop) {β q₁ q₂ : ℝ}
  (hlt : ∀ t < q₁, F t < β) (hgt : ∀ t > q₂, β < F t) {ε : ℝ} (hε : (0 : ℝ) < ε) :
  ∀ᶠ (n : ℕ) in Filter.atTop, Telescopic.weightedQuantile (s n) (x n) (w n) β ∈ Set.Ioc (q₁ - ε) (q₂ + ε)
```

Rests on: `Telescopic.signedCdf`, `Telescopic.weightedQuantile`, `Telescopic.clippedRegression`, `Telescopic.isotonicRegression`, `Telescopic.IsIsotonicRegression`, `Telescopic.cumulativeWeight`, `Telescopic.mergedWeight`

### `Telescopic.pooledQuantile`
<!-- Telescopic.pooledQuantile | 5998101020587316555 | 1838212484113476846 -->

The `β`-quantile that `Result.quantile` reports for the first `R` of the replicates
`ξ 0, ξ 1, ...`. Replicate `r` has the atoms `i ∈ s (ξ r)` with values `x (ξ r) i` and weights
`w (ξ r) i`. All atoms are pooled, with their weights divided by `R`.

```lean
Telescopic.pooledQuantile.{u_1, u_2} {ι : Type u_1} {S : Type u_2} (s : S → Finset ι) (x w : S → ι → ℝ) (β : ℝ)
  (ξ : ℕ → S) (R : ℕ) : ℝ :=
  Telescopic.weightedQuantile ((Finset.range R).sigma fun r => s (ξ r)) (fun p => x (ξ p.fst) p.snd)
  (fun p => w (ξ p.fst) p.snd / ↑R) β
```

Rests on: `Telescopic.weightedQuantile`, `Telescopic.clippedRegression`, `Telescopic.isotonicRegression`, `Telescopic.IsIsotonicRegression`, `Telescopic.cumulativeWeight`, `Telescopic.mergedWeight`

### `Telescopic.ae_eventually_pooledQuantile_mem`
<!-- Telescopic.ae_eventually_pooledQuantile_mem | 12373338393678323831 | 3585601257683196232 -->

**The reported quantile approaches the quantiles of the target.** Let the replicates satisfy the
conditions of `ae_tendstoUniformly_signedCdf`, where the mean of the distribution function of one
replicate is that of `π`. Let the distribution function of `π` be below `β` to the left of `q₁`
and above `β` to the right of `q₂`. Then, with probability 1, for every `ε > 0` the reported
`β`-quantile of the first `R` replicates lies in `(q₁ - ε, q₂ + ε]` for all large `R`.

```lean
Telescopic.ae_eventually_pooledQuantile_mem.{u_1, u_2, u_3} {ι : Type u_1} {S : Type u_2} {Ω : Type u_3}
  [MeasurableSpace Ω] [MeasurableSpace S] {μ : MeasureTheory.Measure Ω} [Countable ι] {s : S → Finset ι}
  {x w : S → ι → ℝ} {ξ : ℕ → Ω → S} {π : MeasureTheory.Measure ℝ} (hs : ∀ (i : ι), MeasurableSet {a | i ∈ s a})
  (hx : ∀ (i : ι), Measurable fun a => x a i) (hw : ∀ (i : ι), Measurable fun a => w a i)
  (hindep : Pairwise fun i j => ProbabilityTheory.IndepFun (ξ i) (ξ j) μ)
  (hident : ∀ (r : ℕ), ProbabilityTheory.IdentDistrib (ξ r) (ξ (0 : ℕ)) μ μ)
  (hV : MeasureTheory.Integrable (fun ω => ∑ i ∈ s (ξ (0 : ℕ) ω), |w (ξ (0 : ℕ) ω) i|) μ)
  (hF :
    ∀ (t : ℝ),
      ∫ (ω : Ω), Telescopic.signedCdf (s (ξ (0 : ℕ) ω)) (x (ξ (0 : ℕ) ω)) (w (ξ (0 : ℕ) ω)) t ∂μ =
        (ProbabilityTheory.cdf π) t)
  {β q₁ q₂ : ℝ} (hlt : ∀ t < q₁, (ProbabilityTheory.cdf π) t < β) (hgt : ∀ t > q₂, β < (ProbabilityTheory.cdf π) t) :
  ∀ᵐ (ω : Ω) ∂μ,
    ∀ ε > (0 : ℝ),
      ∀ᶠ (R : ℕ) in Filter.atTop, Telescopic.pooledQuantile s x w β (fun r => ξ r ω) R ∈ Set.Ioc (q₁ - ε) (q₂ + ε)
```

Rests on: `Telescopic.signedCdf`, `Telescopic.pooledQuantile`, `Telescopic.weightedQuantile`, `Telescopic.clippedRegression`, `Telescopic.isotonicRegression`, `Telescopic.IsIsotonicRegression`, `Telescopic.cumulativeWeight`, `Telescopic.mergedWeight`

### `Telescopic.ae_tendsto_pooledQuantile`
<!-- Telescopic.ae_tendsto_pooledQuantile | 8744475808634862364 | 427877187183443022 -->

**The reported quantile is consistent.** Let the replicates satisfy the conditions of
`ae_tendstoUniformly_signedCdf`, where the mean of the distribution function of one replicate is
that of `π`. Let the distribution function of `π` be below `β` to the left of `q` and above `β` to
the right of `q`. Nothing is asked at `q` itself, where `π` may have an atom. Then, with
probability 1, the reported `β`-quantile of the first `R` replicates converges to `q` as
`R → ∞`.

```lean
Telescopic.ae_tendsto_pooledQuantile.{u_1, u_2, u_3} {ι : Type u_1} {S : Type u_2} {Ω : Type u_3} [MeasurableSpace Ω]
  [MeasurableSpace S] {μ : MeasureTheory.Measure Ω} [Countable ι] {s : S → Finset ι} {x w : S → ι → ℝ} {ξ : ℕ → Ω → S}
  {π : MeasureTheory.Measure ℝ} (hs : ∀ (i : ι), MeasurableSet {a | i ∈ s a})
  (hx : ∀ (i : ι), Measurable fun a => x a i) (hw : ∀ (i : ι), Measurable fun a => w a i)
  (hindep : Pairwise fun i j => ProbabilityTheory.IndepFun (ξ i) (ξ j) μ)
  (hident : ∀ (r : ℕ), ProbabilityTheory.IdentDistrib (ξ r) (ξ (0 : ℕ)) μ μ)
  (hV : MeasureTheory.Integrable (fun ω => ∑ i ∈ s (ξ (0 : ℕ) ω), |w (ξ (0 : ℕ) ω) i|) μ)
  (hF :
    ∀ (t : ℝ),
      ∫ (ω : Ω), Telescopic.signedCdf (s (ξ (0 : ℕ) ω)) (x (ξ (0 : ℕ) ω)) (w (ξ (0 : ℕ) ω)) t ∂μ =
        (ProbabilityTheory.cdf π) t)
  {β q : ℝ} (hlt : ∀ t < q, (ProbabilityTheory.cdf π) t < β) (hgt : ∀ t > q, β < (ProbabilityTheory.cdf π) t) :
  ∀ᵐ (ω : Ω) ∂μ, Filter.Tendsto (Telescopic.pooledQuantile s x w β fun r => ξ r ω) Filter.atTop (nhds q)
```

Rests on: `Telescopic.signedCdf`, `Telescopic.pooledQuantile`, `Telescopic.weightedQuantile`, `Telescopic.clippedRegression`, `Telescopic.isotonicRegression`, `Telescopic.IsIsotonicRegression`, `Telescopic.cumulativeWeight`, `Telescopic.mergedWeight`

## Telescopic.Errors.QuantileRun

### `Telescopic.atomIndex`
<!-- Telescopic.atomIndex | 6427944791387064872 | 17864359499314073019 -->

The atoms of one replicate with meeting time `τ`. The first kind is one atom for each averaged
time `l ∈ S`. The second and the third kind are one atom each for every time `t` with `L ≤ t < τ`
whose weight `c_t` is positive. The engine stores no atoms for times with `c_t = 0`.

```lean
Telescopic.atomIndex (S : Finset ℕ) (L τ : ℕ) : Finset (ℕ ⊕ ℕ ⊕ ℕ) :=
  S.disjSum
  ({t ∈ Finset.Ico L τ | (0 : ℕ) < Telescopic.lagCount S L t}.disjSum
    ({t ∈ Finset.Ico L τ | (0 : ℕ) < Telescopic.lagCount S L t}))
```

Rests on: `Telescopic.lagCount`

### `Telescopic.atomValue`
<!-- Telescopic.atomValue | 16134718420961720374 | 11348608455002897966 -->

The values of the atoms: `h (X l)`, `h (X t)` and `h (Y (t - L))`. With `h` a coordinate, these
are the values that `Result.quantile` sorts.

```lean
Telescopic.atomValue.{u_1} {E : Type u_1} (L : ℕ) (x y : ℕ → E) (h : E → ℝ) : ℕ ⊕ ℕ ⊕ ℕ → ℝ :=
  match x✝ with
| Sum.inl l => h (x l)
| Sum.inr (Sum.inl t) => h (x t)
| Sum.inr (Sum.inr t) => h (y (t - L))
```

### `Telescopic.atomWeight`
<!-- Telescopic.atomWeight | 4235998821268440631 | 8650071957121937051 -->

The weights of the atoms: `1 / |S|` for `X l`, `c_t` for `X t`, and `-c_t` for `Y (t - L)`.

```lean
Telescopic.atomWeight (S : Finset ℕ) (L : ℕ) : ℕ ⊕ ℕ ⊕ ℕ → ℝ :=
  match x✝ with
| Sum.inl val => (↑S.card)⁻¹
| Sum.inr (Sum.inl t) => ↑(Telescopic.lagCount S L t) / ↑S.card
| Sum.inr (Sum.inr t) => -(↑(Telescopic.lagCount S L t) / ↑S.card)
```

Rests on: `Telescopic.lagCount`

### `Telescopic.sum_atoms`
<!-- Telescopic.sum_atoms | 2498425338096137427 | 5564084698565829998 -->

**The atoms give the estimate.** For every function `g` on the line, the sum of `g` over the
values of the atoms, with their weights, is the estimate of `g ∘ h` from the replicate.

```lean
Telescopic.sum_atoms.{u_1} {E : Type u_1} (S : Finset ℕ) (L τ : ℕ) (x y : ℕ → E) (h : E → ℝ) (g : ℝ → ℝ) :
  ∑ i ∈ Telescopic.atomIndex S L τ, Telescopic.atomWeight S L i * g (Telescopic.atomValue L x y h i) =
    Telescopic.estimate S L τ x y fun z => g (h z)
```

Rests on: `Telescopic.atomIndex`, `Telescopic.lagCount`, `Telescopic.atomWeight`, `Telescopic.atomValue`, `Telescopic.estimate`, `Telescopic.lagDiff`

### `Telescopic.sum_atomWeight`
<!-- Telescopic.sum_atomWeight | 8055069454066073032 | 12873946373886548510 -->

The weights of the atoms of one replicate sum to 1. So do the pooled weights of `R ≥ 1`
replicates divided by `R`, and `isLeast_weightedQuantile` applies.

```lean
Telescopic.sum_atomWeight {S : Finset ℕ} (hS : S.Nonempty) (L τ : ℕ) :
  ∑ i ∈ Telescopic.atomIndex S L τ, Telescopic.atomWeight S L i = (1 : ℝ)
```

Rests on: `Telescopic.atomIndex`, `Telescopic.lagCount`, `Telescopic.atomWeight`

### `Telescopic.sum_abs_atomWeight_le`
<!-- Telescopic.sum_abs_atomWeight_le | 2955893992612516668 | 6245377900904332474 -->

The total absolute weight of one replicate is at most `1 + 2 τ`.

```lean
Telescopic.sum_abs_atomWeight_le (S : Finset ℕ) (L τ : ℕ) :
  ∑ i ∈ Telescopic.atomIndex S L τ, |Telescopic.atomWeight S L i| ≤ (1 : ℝ) + (2 : ℝ) * ↑τ
```

Rests on: `Telescopic.atomIndex`, `Telescopic.lagCount`, `Telescopic.atomWeight`

### `Telescopic.pathTime`
<!-- Telescopic.pathTime | 3338230105925834082 | 1467999739595492442 -->

The meeting time of a pair of paths, as a natural number. It is 0 for a pair that never meets,
an event of probability 0 in the theorems below.

```lean
Telescopic.pathTime.{u_1} {E : Type u_1} (L : ℕ) (p : ℕ → E × E) : ℕ :=
  (Telescopic.meetingTime L (fun t p => p t) p).toNat
```

Rests on: `Telescopic.meetingTime`

### `Telescopic.runQuantile`
<!-- Telescopic.runQuantile | 4950424446637097029 | 2983574331311737700 -->

The `β`-quantile of `h` that `Result.quantile` reports from the first `R` replicates, where
`W r t` is the pair of replicate `r` at time `t`.

```lean
Telescopic.runQuantile.{u_1, u_2} {E : Type u_1} {Ω : Type u_2} (S : Finset ℕ) (L : ℕ) (h : E → ℝ) (β : ℝ)
  (W : ℕ → ℕ → Ω → E × E) (R : ℕ) (ω : Ω) : ℝ :=
  Telescopic.pooledQuantile (fun p => Telescopic.atomIndex S L (Telescopic.pathTime L p))
  (fun p => Telescopic.atomValue L (fun t => (p t).1) (fun t => (p (t + L)).2) h) (fun x => Telescopic.atomWeight S L) β
  (fun r t => W r t ω) R
```

Rests on: `Telescopic.pooledQuantile`, `Telescopic.weightedQuantile`, `Telescopic.clippedRegression`, `Telescopic.isotonicRegression`, `Telescopic.IsIsotonicRegression`, `Telescopic.cumulativeWeight`, `Telescopic.mergedWeight`, `Telescopic.atomIndex`, `Telescopic.lagCount`, `Telescopic.pathTime`, `Telescopic.meetingTime`, `Telescopic.atomValue`, `Telescopic.atomWeight`

### `Telescopic.ae_eventually_runQuantile_mem`
<!-- Telescopic.ae_eventually_runQuantile_mem | 3559910724411252222 | 9862244557885611073 -->

**The quantiles of a run approach those of the target.** The assumptions are:

* the pairs of paths of the replicates are pairwise independent, and each has the law `ν`,
* `RunConverges` holds for the law `ν`, so the law of the chain converges to the target `π` in total
  variation and the pair meets with probability 1 (`Convergence/Summary.lean` derives this for each
  kernel),
* the sum over `t` of `ℙ(τ > t)`, which is the mean of the meeting time, is finite,
* `S` is nonempty and `h` is measurable,
* the distribution function of `h` under `π` is below `β` to the left of `q₁` and above `β` to the
  right of `q₂`.

Then, with probability 1, for every `ε > 0` the reported `β`-quantile of `h` from the first `R`
replicates lies in `(q₁ - ε, q₂ + ε]` for all large `R`.

```lean
Telescopic.ae_eventually_runQuantile_mem.{u_1, u_2} {E : Type u_1} [MeasurableSpace E] {L : ℕ} [MeasurableEq E]
  {Ω : Type u_2} [MeasurableSpace Ω] {μ : MeasureTheory.Measure Ω} {P : ProbabilityTheory.Kernel E E}
  [ProbabilityTheory.IsMarkovKernel P] {π₀ π : MeasureTheory.Measure E} [MeasureTheory.IsProbabilityMeasure π₀]
  [MeasureTheory.IsProbabilityMeasure π] {ν : MeasureTheory.Measure (ℕ → E × E)} [MeasureTheory.IsProbabilityMeasure ν]
  {W : ℕ → ℕ → Ω → E × E} {S : Finset ℕ} (hS : S.Nonempty) {h : E → ℝ} (hh : Measurable h)
  (hindep : Pairwise fun i j => ProbabilityTheory.IndepFun (fun ω t => W i t ω) (fun ω t => W j t ω) μ)
  (hlaw : ∀ (r : ℕ), MeasureTheory.MeasurePreserving (fun ω t => W r t ω) μ ν)
  (hrun : Telescopic.RunConverges P π₀ π L ν fun t p => p t)
  (htail : ∑' (t : ℕ), ν {p | ↑t < Telescopic.meetingTime L (fun t p => p t) p} ≠ ⊤) {β q₁ q₂ : ℝ}
  (hlt : ∀ t < q₁, (ProbabilityTheory.cdf (MeasureTheory.Measure.map h π)) t < β)
  (hgt : ∀ t > q₂, β < (ProbabilityTheory.cdf (MeasureTheory.Measure.map h π)) t) :
  ∀ᵐ (ω : Ω) ∂μ,
    ∀ ε > (0 : ℝ), ∀ᶠ (R : ℕ) in Filter.atTop, Telescopic.runQuantile S L h β W R ω ∈ Set.Ioc (q₁ - ε) (q₂ + ε)
```

Rests on: `Telescopic.RunConverges`, `Telescopic.variation`, `Telescopic.chainLaw`, `Telescopic.meetingTime`, `Telescopic.replicateEstimate`, `Telescopic.estimate`, `Telescopic.lagCount`, `Telescopic.lagDiff`, `Telescopic.pathX`, `Telescopic.pathY`, `Telescopic.runQuantile`, `Telescopic.pooledQuantile`, `Telescopic.weightedQuantile`, `Telescopic.clippedRegression`, `Telescopic.isotonicRegression`, `Telescopic.IsIsotonicRegression`, `Telescopic.cumulativeWeight`, `Telescopic.mergedWeight`, `Telescopic.atomIndex`, `Telescopic.pathTime`, `Telescopic.atomValue`, `Telescopic.atomWeight`

### `Telescopic.ae_tendsto_runQuantile`
<!-- Telescopic.ae_tendsto_runQuantile | 5888792978813586700 | 3525532306194602369 -->

**The quantiles of a run are consistent.** Under the assumptions of
`ae_eventually_runQuantile_mem`, let the distribution function of `h` under the target be below `β`
to the left of `q` and above `β` to the right of `q`. Then, with probability 1, the reported
`β`-quantile of `h` from the first `R` replicates converges to `q` as `R → ∞`. At `q` itself the law
of `h` may have an atom.

```lean
Telescopic.ae_tendsto_runQuantile.{u_1, u_2} {E : Type u_1} [MeasurableSpace E] {L : ℕ} [MeasurableEq E] {Ω : Type u_2}
  [MeasurableSpace Ω] {μ : MeasureTheory.Measure Ω} {P : ProbabilityTheory.Kernel E E}
  [ProbabilityTheory.IsMarkovKernel P] {π₀ π : MeasureTheory.Measure E} [MeasureTheory.IsProbabilityMeasure π₀]
  [MeasureTheory.IsProbabilityMeasure π] {ν : MeasureTheory.Measure (ℕ → E × E)} [MeasureTheory.IsProbabilityMeasure ν]
  {W : ℕ → ℕ → Ω → E × E} {S : Finset ℕ} (hS : S.Nonempty) {h : E → ℝ} (hh : Measurable h)
  (hindep : Pairwise fun i j => ProbabilityTheory.IndepFun (fun ω t => W i t ω) (fun ω t => W j t ω) μ)
  (hlaw : ∀ (r : ℕ), MeasureTheory.MeasurePreserving (fun ω t => W r t ω) μ ν)
  (hrun : Telescopic.RunConverges P π₀ π L ν fun t p => p t)
  (htail : ∑' (t : ℕ), ν {p | ↑t < Telescopic.meetingTime L (fun t p => p t) p} ≠ ⊤) {β q : ℝ}
  (hlt : ∀ t < q, (ProbabilityTheory.cdf (MeasureTheory.Measure.map h π)) t < β)
  (hgt : ∀ t > q, β < (ProbabilityTheory.cdf (MeasureTheory.Measure.map h π)) t) :
  ∀ᵐ (ω : Ω) ∂μ, Filter.Tendsto (fun R => Telescopic.runQuantile S L h β W R ω) Filter.atTop (nhds q)
```

Rests on: `Telescopic.RunConverges`, `Telescopic.variation`, `Telescopic.chainLaw`, `Telescopic.meetingTime`, `Telescopic.replicateEstimate`, `Telescopic.estimate`, `Telescopic.lagCount`, `Telescopic.lagDiff`, `Telescopic.pathX`, `Telescopic.pathY`, `Telescopic.runQuantile`, `Telescopic.pooledQuantile`, `Telescopic.weightedQuantile`, `Telescopic.clippedRegression`, `Telescopic.isotonicRegression`, `Telescopic.IsIsotonicRegression`, `Telescopic.cumulativeWeight`, `Telescopic.mergedWeight`, `Telescopic.atomIndex`, `Telescopic.pathTime`, `Telescopic.atomValue`, `Telescopic.atomWeight`

## Telescopic.Errors.QuantileExample

### `Telescopic.Example.exists_quantile_from_point`
<!-- Telescopic.Example.exists_quantile_from_point | 9218550221092122960 | 11074492389068787684 -->

**The assumptions hold together.** The target has the density `1 / 2 + u` on `[0, 1]`, and the
kernel is the independence kernel with uniform proposals. Each pair starts with both chains at
`u₀`. For every lag `L ≥ 1` there is a law `ν` of a replicate for which independent draws
`ω 0, ω 1, ...` have this property: for every nonempty set `S` of averaged times and every `q` with
`0 < q < 1`, the reported `(q + q²) / 2`-quantile converges to `q` with probability 1.

```lean
Telescopic.Example.exists_quantile_from_point (u₀ : ↑unitInterval) {L : ℕ} (hL : (1 : ℕ) ≤ L) :
  ∃ ν,
    ∃ (_ : MeasureTheory.IsProbabilityMeasure ν),
      (Telescopic.IsReplicate Telescopic.Example.tiltStep Telescopic.Example.tiltPair (MeasureTheory.Measure.dirac u₀) L
          ν fun t p => p t) ∧
        ∀ (S : Finset ℕ),
          S.Nonempty →
            ∀ q ∈ Set.Ioo (0 : ℝ) (1 : ℝ),
              ∀ᵐ (ω : ℕ → ℕ → ↑unitInterval × ↑unitInterval) ∂MeasureTheory.Measure.infinitePi fun x => ν,
                Filter.Tendsto
                  (fun R =>
                    Telescopic.runQuantile S L Subtype.val ((q + q ^ (2 : ℕ)) / (2 : ℝ)) (fun r t ω => ω r t) R ω)
                  Filter.atTop (nhds q)
```

Rests on: `Telescopic.IsReplicate`, `Telescopic.laneStep`, `Telescopic.Example.tiltStep`, `Telescopic.independence`, `Telescopic.metropolis`, `Telescopic.moved`, `Telescopic.settle`, `Telescopic.Example.tilt`, `Telescopic.Example.tiltPair`, `Telescopic.sharedIndependence`, `Telescopic.coupledMetropolis`, `Telescopic.sharedUniform`, `Telescopic.both`, `Telescopic.common`, `Telescopic.runQuantile`, `Telescopic.pooledQuantile`, `Telescopic.weightedQuantile`, `Telescopic.clippedRegression`, `Telescopic.isotonicRegression`, `Telescopic.IsIsotonicRegression`, `Telescopic.cumulativeWeight`, `Telescopic.mergedWeight`, `Telescopic.atomIndex`, `Telescopic.lagCount`, `Telescopic.pathTime`, `Telescopic.meetingTime`, `Telescopic.atomValue`, `Telescopic.atomWeight`

## Telescopic.Diagnostics.Silent

### `Telescopic.IsRun`
<!-- Telescopic.IsRun | 15414466877610058905 | 8204505595409732256 -->

`W` is a run of the kernels `K 0`, `K 1`, and so on from the initial law `π₀`: given all states
up to time `t`, the next state is drawn by `K t` from the state at time `t`.

```lean
Telescopic.IsRun.{u, u_1} {S : Type u} {Ω : Type u_1} [MeasurableSpace S] [MeasurableSpace Ω]
  (K : ℕ → ProbabilityTheory.Kernel S S) (π₀ : MeasureTheory.Measure S) (μ : MeasureTheory.Measure Ω) (W : ℕ → Ω → S) :
  Prop
Telescopic.IsRun.mk.{u, u_1} {S : Type u} {Ω : Type u_1} [MeasurableSpace S] [MeasurableSpace Ω]
  {K : ℕ → ProbabilityTheory.Kernel S S} {π₀ : MeasureTheory.Measure S} {μ : MeasureTheory.Measure Ω} {W : ℕ → Ω → S}
  (measurable : ∀ (t : ℕ), Measurable (W t)) (zero : MeasureTheory.Measure.map (W (0 : ℕ)) μ = π₀)
  (step :
    ∀ (t : ℕ),
      MeasureTheory.Measure.map (fun ω => (fun i => W (↑i) ω, W (t + (1 : ℕ)) ω)) μ =
        (MeasureTheory.Measure.map (fun ω i => W (↑i) ω) μ).compProd ((K t).comap (fun x => x ⟨t, ⋯⟩) ⋯)) :
  Telescopic.IsRun K π₀ μ W
```

### `Telescopic.MovesWithin`
<!-- Telescopic.MovesWithin | 16145581770382119505 | 4892383649458075616 -->

The moves of `K` that stay in `A` are moves of `K'` too: from a state in `A`, `K` goes to any
part of `A` with at most the probability that `K'` has.

```lean
Telescopic.MovesWithin.{u} {S : Type u} [MeasurableSpace S] (A : Set S) (K K' : ProbabilityTheory.Kernel S S) : Prop :=
  ∀ x ∈ A, (K x).restrict A ≤ K' x
```

### `Telescopic.IsRun.prob_path_le`
<!-- Telescopic.IsRun.prob_path_le | 6062218968855198117 | 10914786785093124963 -->

**A run of `n` steps.** Let `W` be a run of the kernels `K t` and `W'` one of the kernels
`K' t` with the same initial law, where the moves of `K t` that stay in `A` are moves of `K' t`.
Then every event `D` about the states up to time `n` has nearly the same probability for both runs.
The two probabilities differ by at most the probability that one of the states
`W 0`, ..., `W n` is outside `A`. So a rule that reads these states and is silent on `W'` with
probability `1 - α` is silent on `W` with at least this probability minus that one.

```lean
Telescopic.IsRun.prob_path_le.{u, u_1, u_2} {S : Type u} {Ω : Type u_1} {Ω' : Type u_2} [MeasurableSpace S]
  [MeasurableSpace Ω] [MeasurableSpace Ω'] {K K' : ℕ → ProbabilityTheory.Kernel S S} {π₀ : MeasureTheory.Measure S}
  {μ : MeasureTheory.Measure Ω} {μ' : MeasureTheory.Measure Ω'} {W : ℕ → Ω → S} {W' : ℕ → Ω' → S} {A : Set S}
  [MeasureTheory.IsProbabilityMeasure π₀] [∀ (t : ℕ), ProbabilityTheory.IsMarkovKernel (K t)]
  [∀ (t : ℕ), ProbabilityTheory.IsMarkovKernel (K' t)] (h : Telescopic.IsRun K π₀ μ W)
  (h' : Telescopic.IsRun K' π₀ μ' W') (hA : MeasurableSet A) (hKA : ∀ (t : ℕ), Telescopic.MovesWithin A (K t) (K' t))
  {n : ℕ} {D : Set (↥(Finset.Iic n) → S)} (hD : MeasurableSet D) :
  μ {ω | (fun i => W (↑i) ω) ∈ D} ≤ μ' {ω | (fun i => W' (↑i) ω) ∈ D} + μ {ω | ∃ t ≤ n, W t ω ∉ A} ∧
    μ' {ω | (fun i => W' (↑i) ω) ∈ D} ≤ μ {ω | (fun i => W (↑i) ω) ∈ D} + μ {ω | ∃ t ≤ n, W t ω ∉ A}
```

Rests on: `Telescopic.IsRun`, `Telescopic.MovesWithin`

### `Telescopic.IsRun.prob_replicates_le`
<!-- Telescopic.IsRun.prob_replicates_le | 7058840401797747268 | 14686396086939599372 -->

**`R` replicates.** Let the runs `W r` of the kernels `K t` be independent, and likewise the
runs `W' r` of the kernels `K' t`, all with the initial law `π₀`. Let the moves of `K t` that stay
in `A` be moves of `K' t`. Then every event `D` about all states of all runs has nearly the same
probability for both sets of runs. The two probabilities differ by at most the sum over the runs of
the probability that `W r` has a state outside `A` at some time. A run that stops counts as one
whose kernels keep the state from the stop on, as in `stopAt`, so only the states up to the stop
count.

```lean
Telescopic.IsRun.prob_replicates_le.{u, u_1, u_2, u_3} {S : Type u} {Ω : Type u_1} {Ω' : Type u_2} [MeasurableSpace S]
  [MeasurableSpace Ω] [MeasurableSpace Ω'] {K K' : ℕ → ProbabilityTheory.Kernel S S} {π₀ : MeasureTheory.Measure S}
  {μ : MeasureTheory.Measure Ω} {μ' : MeasureTheory.Measure Ω'} {A : Set S} {ι : Type u_3} [Fintype ι]
  [MeasureTheory.IsProbabilityMeasure π₀] [∀ (t : ℕ), ProbabilityTheory.IsMarkovKernel (K t)]
  [∀ (t : ℕ), ProbabilityTheory.IsMarkovKernel (K' t)] {W : ι → ℕ → Ω → S} {W' : ι → ℕ → Ω' → S}
  (h : ∀ (r : ι), Telescopic.IsRun K π₀ μ (W r)) (h' : ∀ (r : ι), Telescopic.IsRun K' π₀ μ' (W' r))
  (hind : ProbabilityTheory.iIndepFun (fun r ω t => W r t ω) μ)
  (hind' : ProbabilityTheory.iIndepFun (fun r ω t => W' r t ω) μ') (hA : MeasurableSet A)
  (hKA : ∀ (t : ℕ), Telescopic.MovesWithin A (K t) (K' t)) {D : Set (ι → ℕ → S)} (hD : MeasurableSet D) :
  μ {ω | (fun r t => W r t ω) ∈ D} ≤ μ' {ω | (fun r t => W' r t ω) ∈ D} + ∑ r, μ {ω | ∃ t, W r t ω ∉ A} ∧
    μ' {ω | (fun r t => W' r t ω) ∈ D} ≤ μ {ω | (fun r t => W r t ω) ∈ D} + ∑ r, μ {ω | ∃ t, W r t ω ∉ A}
```

Rests on: `Telescopic.IsRun`, `Telescopic.MovesWithin`

### `Telescopic.IsRun.prob_leave_le`
<!-- Telescopic.IsRun.prob_leave_le | 2769433255929489834 | 939784318331938800 -->

**The chance of leaving.** Let a run start in `A`, and from every state in `A` let each kernel
`K t` leave `A` with probability at most `ε`. Then a run of `n` steps leaves `A` with probability at
most `n ε`.

```lean
Telescopic.IsRun.prob_leave_le.{u, u_1} {S : Type u} {Ω : Type u_1} [MeasurableSpace S] [MeasurableSpace Ω]
  {K : ℕ → ProbabilityTheory.Kernel S S} {π₀ : MeasureTheory.Measure S} {μ : MeasureTheory.Measure Ω} {W : ℕ → Ω → S}
  {A : Set S} [MeasureTheory.IsProbabilityMeasure π₀] [∀ (t : ℕ), ProbabilityTheory.IsSFiniteKernel (K t)]
  (h : Telescopic.IsRun K π₀ μ W) (hA : MeasurableSet A) (h0 : π₀ Aᶜ = (0 : ENNReal)) {ε : ENNReal}
  (hε : ∀ (t : ℕ), ∀ x ∈ A, ((K t) x) Aᶜ ≤ ε) (n : ℕ) : μ {ω | ∃ t ≤ n, W t ω ∉ A} ≤ ↑n * ε
```

Rests on: `Telescopic.IsRun`

### `Telescopic.exists_isRun`
<!-- Telescopic.exists_isRun | 6645997891126751579 | 3293590795388937901 -->

Runs exist for all Markov kernels and every initial law.

```lean
Telescopic.exists_isRun.{u} {S : Type u} [MeasurableSpace S] (K : ℕ → ProbabilityTheory.Kernel S S)
  [∀ (t : ℕ), ProbabilityTheory.IsMarkovKernel (K t)] (π₀ : MeasureTheory.Measure S)
  [MeasureTheory.IsProbabilityMeasure π₀] : ∃ μ, Telescopic.IsRun K π₀ μ fun t ω => ω t
```

Rests on: `Telescopic.IsRun`

### `Telescopic.exists_independent_runs`
<!-- Telescopic.exists_independent_runs | 10744965069967404127 | 10519219899416430994 -->

Independent runs exist, for every number of them. So the conditions of `prob_replicates_le` can
hold for all Markov kernels.

```lean
Telescopic.exists_independent_runs.{u} {S : Type u} [MeasurableSpace S] (ι : Type)
  (K : ℕ → ProbabilityTheory.Kernel S S) [∀ (t : ℕ), ProbabilityTheory.IsMarkovKernel (K t)]
  (π₀ : MeasureTheory.Measure S) [MeasureTheory.IsProbabilityMeasure π₀] :
  ∃ Ω x μ W, (∀ (r : ι), Telescopic.IsRun K π₀ μ (W r)) ∧ ProbabilityTheory.iIndepFun (fun r ω t => W r t ω) μ
```

Rests on: `Telescopic.IsRun`

## Telescopic.Diagnostics.Restricted

### `Telescopic.confined`
<!-- Telescopic.confined | 9447349665490027939 | 14615536881971706118 -->

The kernel `K` with every move that ends outside `A` replaced by staying put.

```lean
Telescopic.confined.{u_1} {S : Type u_1} [MeasurableSpace S] (A : Set S) (K : ProbabilityTheory.Kernel S S) :
  ProbabilityTheory.Kernel S S :=
  Telescopic.moved K fun p => if p.2 ∈ A then p.2 else p.1
```

Rests on: `Telescopic.moved`

### `Telescopic.confined_compl`
<!-- Telescopic.confined_compl | 18443019613131308414 | 6069386418833316329 -->

From a state in `A`, the confined kernel stays in `A` with probability one.

```lean
Telescopic.confined_compl.{u_1} {S : Type u_1} [MeasurableSpace S] {A : Set S} (hA : MeasurableSet A)
  (K : ProbabilityTheory.Kernel S S) [ProbabilityTheory.IsSFiniteKernel K] {x : S} (hx : x ∈ A) :
  ((Telescopic.confined A K) x) Aᶜ = (0 : ENNReal)
```

Rests on: `Telescopic.confined`, `Telescopic.moved`

### `Telescopic.movesWithin_confined`
<!-- Telescopic.movesWithin_confined | 6280223957913054684 | 16158390823447737080 -->

The confined kernel makes the moves of `K` that stay in `A`.

```lean
Telescopic.movesWithin_confined.{u_1} {S : Type u_1} [MeasurableSpace S] {A : Set S} (hA : MeasurableSet A)
  (K : ProbabilityTheory.Kernel S S) [ProbabilityTheory.IsSFiniteKernel K] :
  Telescopic.MovesWithin A K (Telescopic.confined A K)
```

Rests on: `Telescopic.MovesWithin`, `Telescopic.confined`, `Telescopic.moved`

### `Telescopic.isReversible_confined`
<!-- Telescopic.isReversible_confined | 17388742330152697876 | 8547405145166724400 -->

If `K` is reversible with respect to `π`, then the confined kernel is reversible with respect to
`π` restricted to `A`.

```lean
Telescopic.isReversible_confined.{u_1} {S : Type u_1} [MeasurableSpace S] {A : Set S} (hA : MeasurableSet A)
  {K : ProbabilityTheory.Kernel S S} [ProbabilityTheory.IsSFiniteKernel K] {π : MeasureTheory.Measure S}
  (h : K.IsReversible π) : (Telescopic.confined A K).IsReversible (π.restrict A)
```

Rests on: `Telescopic.confined`, `Telescopic.moved`

### `Telescopic.rejectOutside`
<!-- Telescopic.rejectOutside | 4972755182601588016 | 15086289381856121298 -->

The acceptance ratio `r`, set to zero for a proposal outside `A`.

```lean
Telescopic.rejectOutside.{u_1, u_2} {S : Type u_1} {V : Type u_2} (A : Set S) (next : S × V → S) (r : S × V → ENNReal)
  (e : S × V) : ENNReal :=
  if next e ∈ A then r e else (0 : ENNReal)
```

### `Telescopic.confined_metropolis`
<!-- Telescopic.confined_metropolis | 6086750682949434636 | 5326920838132086131 -->

A Metropolis-Hastings kernel that cannot leave `A` is the same kernel with the ratio zero for
proposals outside `A`.

```lean
Telescopic.confined_metropolis.{u_1, u_2} {S : Type u_1} {V : Type u_2} [MeasurableSpace S] [MeasurableSpace V]
  {A : Set S} (hA : MeasurableSet A) (κ : ProbabilityTheory.Kernel S V) {next : S × V → S} {r : S × V → ENNReal}
  (hnext : Measurable next) (hr : Measurable r) :
  Telescopic.confined A (Telescopic.metropolis κ next r) =
    Telescopic.metropolis κ next (Telescopic.rejectOutside A next r)
```

Rests on: `Telescopic.confined`, `Telescopic.moved`, `Telescopic.metropolis`, `Telescopic.settle`, `Telescopic.rejectOutside`

### `Telescopic.metropolis_indicator`
<!-- Telescopic.metropolis_indicator | 2119427062009982770 | 1491523443142725911 -->

Let the target have the density `f` and the proposal the density `q`. The ratio for the density
that is `f` in `A` and zero outside is, from a state in `A`, the ratio for `f` set to zero for a
proposal outside `A`. So from there the step of the code for the restricted target is the step for
`f` that cannot leave `A`.

```lean
Telescopic.metropolis_indicator.{u_1} {S : Type u_1} [MeasurableSpace S] {A : Set S} (hA : MeasurableSet A)
  (κ : ProbabilityTheory.Kernel S S) [ProbabilityTheory.IsSFiniteKernel κ] {f : S → ENNReal} (hf : Measurable f)
  {q : S × S → ENNReal} (hq : Measurable q) {x : S} (hx : x ∈ A) :
  (Telescopic.metropolis κ Prod.snd fun e => A.indicator f e.2 * q (e.2, e.1) / (A.indicator f e.1 * q e)) x =
    (Telescopic.confined A (Telescopic.metropolis κ Prod.snd fun e => f e.2 * q (e.2, e.1) / (f e.1 * q e))) x
```

Rests on: `Telescopic.metropolis`, `Telescopic.moved`, `Telescopic.settle`, `Telescopic.confined`

### `Telescopic.movesWithin_coupledMetropolis`
<!-- Telescopic.movesWithin_coupledMetropolis | 1528596553757119854 | 4152166958956931878 -->

The coupled step for the ratio that is zero outside `A` makes the moves of the coupled step for
`r` that keep both chains in `A`.

```lean
Telescopic.movesWithin_coupledMetropolis.{u_1, u_2} {S : Type u_1} {V : Type u_2} [MeasurableSpace S]
  [MeasurableSpace V] {A : Set S} (hA : MeasurableSet A) (Γ : ProbabilityTheory.Kernel (S × S) (V × V))
  {next : S × V → S} {r : S × V → ENNReal} (hnext : Measurable next) (hr : Measurable r) :
  Telescopic.MovesWithin (A ×ˢ A) (Telescopic.coupledMetropolis Γ next r)
    (Telescopic.coupledMetropolis Γ next (Telescopic.rejectOutside A next r))
```

Rests on: `Telescopic.MovesWithin`, `Telescopic.coupledMetropolis`, `Telescopic.moved`, `Telescopic.sharedUniform`, `Telescopic.both`, `Telescopic.settle`, `Telescopic.rejectOutside`

### `Telescopic.movesWithin_mixture`
<!-- Telescopic.movesWithin_mixture | 14292006252040385335 | 3160325900043863592 -->

A mixture of kernels draws a component whatever the state. If the moves of every component
`K (θ, ·)` that stay in `A` are moves of `K' (θ, ·)`, then the same holds for the mixtures. With
`A ×ˢ A` for `A` this covers the coupled step of a mixture, whose two chains take the same
component.

```lean
Telescopic.movesWithin_mixture.{u_1, u_5} {S : Type u_1} [MeasurableSpace S] {A : Set S} {Θ : Type u_5}
  [MeasurableSpace Θ] (hA : MeasurableSet A) {ρ : MeasureTheory.Measure Θ} [MeasureTheory.SFinite ρ]
  {K K' : ProbabilityTheory.Kernel (Θ × S) S} (h : ∀ (θ : Θ), ∀ x ∈ A, (K (θ, x)).restrict A ≤ K' (θ, x)) :
  Telescopic.MovesWithin A (Telescopic.mixture ρ K) (Telescopic.mixture ρ K')
```

Rests on: `Telescopic.MovesWithin`, `Telescopic.mixture`

### `Telescopic.movesWithin_laneStep`
<!-- Telescopic.movesWithin_laneStep | 18048654899709633694 | 281016353175966993 -->

One iteration of the engine on a pair keeps the property. If the moves of `P` that stay in `A`
are moves of `P'`, and the moves of `Q` that keep both chains in `A` are moves of `Q'`, then the
same holds for the iterations with `P` and `Q` and with `P'` and `Q'`, at every time and every
lag.

```lean
Telescopic.movesWithin_laneStep.{u_1} {S : Type u_1} [MeasurableSpace S] {A : Set S} [MeasurableEq S]
  (hA : MeasurableSet A) {P P' : ProbabilityTheory.Kernel S S} [ProbabilityTheory.IsMarkovKernel P]
  [ProbabilityTheory.IsMarkovKernel P'] {Q Q' : ProbabilityTheory.Kernel (S × S) (S × S)}
  (hP : Telescopic.MovesWithin A P P') (hQ : Telescopic.MovesWithin (A ×ˢ A) Q Q') (L t : ℕ) :
  Telescopic.MovesWithin (A ×ˢ A) (Telescopic.laneStep P Q L t) (Telescopic.laneStep P' Q' L t)
```

Rests on: `Telescopic.MovesWithin`, `Telescopic.laneStep`

### `Telescopic.IsRun.isReplicate`
<!-- Telescopic.IsRun.isReplicate | 8215815266321070237 | 4347202427489249690 -->

A run of the engine's iterations, started from a pair whose two states each have the law `π₀`,
is a replicate in the sense of `IsReplicate`.

```lean
Telescopic.IsRun.isReplicate.{u_1, u_3} {S : Type u_1} {Ω : Type u_3} [MeasurableSpace S] [MeasurableSpace Ω]
  [MeasurableEq S] {P : ProbabilityTheory.Kernel S S} {Q : ProbabilityTheory.Kernel (S × S) (S × S)}
  [ProbabilityTheory.IsMarkovKernel P] [ProbabilityTheory.IsMarkovKernel Q] {π₀ : MeasureTheory.Measure S}
  {ρ : MeasureTheory.Measure (S × S)} [MeasureTheory.IsProbabilityMeasure ρ]
  (h1 : MeasureTheory.Measure.map Prod.fst ρ = π₀) (h2 : MeasureTheory.Measure.map Prod.snd ρ = π₀) {L : ℕ}
  {μ : MeasureTheory.Measure Ω} {W : ℕ → Ω → S × S} (h : Telescopic.IsRun (Telescopic.laneStep P Q L) ρ μ W) :
  Telescopic.IsReplicate P Q π₀ L μ W
```

Rests on: `Telescopic.IsRun`, `Telescopic.laneStep`, `Telescopic.IsReplicate`

### `Telescopic.stopAt`
<!-- Telescopic.stopAt | 10884096288619554682 | 16179447525544815259 -->

The kernel `K t` for a run that stops: from a state in the stopping set `D t` the state stays
what it is. The engine stops a pair at the first time `t ≥ max L m` with equal states, and at
`max_iter`.

```lean
Telescopic.stopAt.{u_1} {S : Type u_1} [MeasurableSpace S] {D : ℕ → Set S} (hD : ∀ (t : ℕ), MeasurableSet (D t))
  (K : ℕ → ProbabilityTheory.Kernel S S) (t : ℕ) : ProbabilityTheory.Kernel S S :=
  ProbabilityTheory.Kernel.piecewise ⋯ ProbabilityTheory.Kernel.id (K t)
```

### `Telescopic.prob_diagnostic_le`
<!-- Telescopic.prob_diagnostic_le | 7655833128890049930 | 11680927145943302271 -->

**Every diagnostic has nearly the same probability under the restricted target.** Let `W r` be
`R` independent replicates of the package for a Metropolis-Hastings kernel with the ratio `r`, whose
coupled step draws the two proposals from any coupling `Γ` of the proposal `κ` and uses one uniform
for both chains. Let `W' r` be the same for the ratio set to zero for proposals outside `A`, the
kernel for the target restricted to `A`. Both have the same law of the initial pair, and a pair
stops by the same rule `D`. Let `F` be any event about all pairs of states of all replicates, such
as the event that a warning fires or that an interval misses the value under the restricted target.
Its probabilities under the two targets differ by at most the sum over the replicates of the
probability that one of the two chains is outside `A` at some time up to the stop of its pair.

```lean
Telescopic.prob_diagnostic_le.{u_1, u_2, u_3, u_4, u_5} {S : Type u_1} {V : Type u_2} {Ω : Type u_3} {Ω' : Type u_4}
  [MeasurableSpace S] [MeasurableSpace V] [MeasurableSpace Ω] [MeasurableSpace Ω'] {A : Set S} {ι : Type u_5}
  [Fintype ι] [MeasurableEq S] {μ : MeasureTheory.Measure Ω} {μ' : MeasureTheory.Measure Ω'}
  {ρ : MeasureTheory.Measure (S × S)} [MeasureTheory.IsProbabilityMeasure ρ] (hA : MeasurableSet A)
  {κ : ProbabilityTheory.Kernel S V} [ProbabilityTheory.IsMarkovKernel κ] {Γ : ProbabilityTheory.Kernel (S × S) (V × V)}
  [ProbabilityTheory.IsMarkovKernel Γ] (hΓ : Telescopic.Couples κ Γ) {next : S × V → S} {r : S × V → ENNReal}
  (hnext : Measurable next) (hr : Measurable r) (L : ℕ) {D : ℕ → Set (S × S)} (hD : ∀ (t : ℕ), MeasurableSet (D t))
  {W : ι → ℕ → Ω → S × S} {W' : ι → ℕ → Ω' → S × S}
  (hW :
    ∀ (i : ι),
      Telescopic.IsRun
        (Telescopic.stopAt hD
          (Telescopic.laneStep (Telescopic.metropolis κ next r) (Telescopic.coupledMetropolis Γ next r) L))
        ρ μ (W i))
  (hW' :
    ∀ (i : ι),
      Telescopic.IsRun
        (Telescopic.stopAt hD
          (Telescopic.laneStep (Telescopic.metropolis κ next (Telescopic.rejectOutside A next r))
            (Telescopic.coupledMetropolis Γ next (Telescopic.rejectOutside A next r)) L))
        ρ μ' (W' i))
  (hind : ProbabilityTheory.iIndepFun (fun i ω t => W i t ω) μ)
  (hind' : ProbabilityTheory.iIndepFun (fun i ω t => W' i t ω) μ') {F : Set (ι → ℕ → S × S)} (hF : MeasurableSet F) :
  μ {ω | (fun i t => W i t ω) ∈ F} ≤ μ' {ω | (fun i t => W' i t ω) ∈ F} + ∑ i, μ {ω | ∃ t, W i t ω ∉ A ×ˢ A} ∧
    μ' {ω | (fun i t => W' i t ω) ∈ F} ≤ μ {ω | (fun i t => W i t ω) ∈ F} + ∑ i, μ {ω | ∃ t, W i t ω ∉ A ×ˢ A}
```

Rests on: `Telescopic.Couples`, `Telescopic.IsRun`, `Telescopic.stopAt`, `Telescopic.laneStep`, `Telescopic.metropolis`, `Telescopic.moved`, `Telescopic.settle`, `Telescopic.coupledMetropolis`, `Telescopic.sharedUniform`, `Telescopic.both`, `Telescopic.rejectOutside`

## Telescopic.Diagnostics.Absent

### `Telescopic.prob_all_zero_le`
<!-- Telescopic.prob_all_zero_le | 2912046227 | 12265930082311918398 -->

**Replicates that are all 0.** Let the estimates `H r` of `R` replicates be independent and at
most 1, each with the mean `p`, such as the estimates of the probability `p` of a region when every
pair meets in time with probability 1. Let `δ < 1`. Then all of them are within `δ` of 0 with
probability at most `((1 - p) / (1 - δ)) ^ R`. With `δ = 0` this is `(1 - p) ^ R`, the chance that
the `marginal` warning computes. The code takes `δ = 10⁻⁹` to allow for rounding.

```lean
Telescopic.prob_all_zero_le.{u_1, u_2} {ι : Type u_1} {Ω : Type u_2} [Fintype ι] [MeasurableSpace Ω]
  {μ : MeasureTheory.Measure Ω} [MeasureTheory.IsProbabilityMeasure μ] {H : ι → Ω → ℝ}
  (hind : ProbabilityTheory.iIndepFun H μ) (hH : ∀ (r : ι), MeasureTheory.Integrable (H r) μ)
  (h1 : ∀ (r : ι), ∀ᵐ (ω : Ω) ∂μ, H r ω ≤ (1 : ℝ)) {p : ℝ} (hp : ∀ (r : ι), ∫ (ω : Ω), H r ω ∂μ = p) {δ : ℝ}
  (hδ : δ < (1 : ℝ)) : μ.real {ω | ∀ (r : ι), |H r ω| ≤ δ} ≤ (((1 : ℝ) - p) / ((1 : ℝ) - δ)) ^ Fintype.card ι
```

### `Telescopic.prob_all_one_le`
<!-- Telescopic.prob_all_one_le | 1314226710 | 12977376242730923802 -->

**Replicates that are all 1.** Let the estimates `H r` of `R` replicates be independent and at
least 0, each with the mean `p`. Let `δ < 1`. Then all of them are within `δ` of 1 with probability
at most `(p / (1 - δ)) ^ R`, which is `p ^ R` with `δ = 0`.

```lean
Telescopic.prob_all_one_le.{u_1, u_2} {ι : Type u_1} {Ω : Type u_2} [Fintype ι] [MeasurableSpace Ω]
  {μ : MeasureTheory.Measure Ω} [MeasureTheory.IsProbabilityMeasure μ] {H : ι → Ω → ℝ}
  (hind : ProbabilityTheory.iIndepFun H μ) (hH : ∀ (r : ι), MeasureTheory.Integrable (H r) μ)
  (h0 : ∀ (r : ι), ∀ᵐ (ω : Ω) ∂μ, (0 : ℝ) ≤ H r ω) {p : ℝ} (hp : ∀ (r : ι), ∫ (ω : Ω), H r ω ∂μ = p) {δ : ℝ}
  (hδ : δ < (1 : ℝ)) : μ.real {ω | ∀ (r : ι), |H r ω - (1 : ℝ)| ≤ δ} ≤ (p / ((1 : ℝ) - δ)) ^ Fintype.card ι
```

### `Telescopic.map_count_eq_binomial`
<!-- Telescopic.map_count_eq_binomial | 326381424 | 18095065134792968372 -->

The number of events among `R` independent ones that each have the probability `p` has the
binomial law.

```lean
Telescopic.map_count_eq_binomial.{u_1, u_2} {ι : Type u_1} {Ω : Type u_2} [Fintype ι] [MeasurableSpace Ω]
  {μ : MeasureTheory.Measure Ω} [MeasureTheory.IsProbabilityMeasure μ] {E : ι → Set Ω}
  (hE : ∀ (r : ι), MeasurableSet (E r)) (hind : ProbabilityTheory.iIndepSet E μ) {p : ↑unitInterval}
  (hp : ∀ (r : ι), μ.real (E r) = ↑p) :
  MeasureTheory.Measure.map (fun ω => {r | ω ∈ E r}.ncard) μ = ProbabilityTheory.binomial (Fintype.card ι) p
```

## Telescopic.Diagnostics.UpperLimit

### `Telescopic.measureReal_tail_lt_le`
<!-- Telescopic.measureReal_tail_lt_le | 4063305471 | 5983600531119288491 -->

For a probability measure `ν` on the whole numbers, the number drawn from `ν` is one whose lower
tail `ν {0, ..., k}` is below `α` with probability at most `α`.

```lean
Telescopic.measureReal_tail_lt_le (ν : MeasureTheory.Measure ℕ) [MeasureTheory.IsProbabilityMeasure ν] {α : ℝ}
  (hα : (0 : ℝ) ≤ α) : ν.real {k | ν.real (Set.Iic k) < α} ≤ α
```

### `Telescopic.lowerTail`
<!-- Telescopic.lowerTail | 3955759120120644203 | 18086534494886814758 -->

The probability of at most `k` events among `R` independent ones of probability `q`.

```lean
Telescopic.lowerTail (R k : ℕ) (q : ℝ) : ℝ :=
  ∑ i ∈ Finset.range (k + (1 : ℕ)), ↑(R.choose i) * q ^ i * ((1 : ℝ) - q) ^ (R - i)
```

### `Telescopic.upperLimit`
<!-- Telescopic.upperLimit | 16352069053180391855 | 14625812602506609534 -->

The one-sided upper limit of Clopper and Pearson at the level `1 - α`: the largest `q` in
`[0, 1]` under which at most `k` events among `R` have a probability of at least `α`.

```lean
Telescopic.upperLimit (α : ℝ) (R k : ℕ) : ℝ :=
  sSup {q | q ∈ Set.Icc (0 : ℝ) (1 : ℝ) ∧ α ≤ Telescopic.lowerTail R k q}
```

Rests on: `Telescopic.lowerTail`

### `Telescopic.upperLimit_eq_iff`
<!-- Telescopic.upperLimit_eq_iff | 2732629372852455206 | 8313393836302174664 -->

The upper limit is the number that the code computes. For `k < R` it is the one point `q` of
`[0, 1]` where the probability of at most `k` events is equal to `α`.

```lean
Telescopic.upperLimit_eq_iff {α : ℝ} (hα : α ∈ Set.Ioo (0 : ℝ) (1 : ℝ)) {R k : ℕ} (hk : k < R) {q : ℝ}
  (hq : q ∈ Set.Icc (0 : ℝ) (1 : ℝ)) : Telescopic.upperLimit α R k = q ↔ Telescopic.lowerTail R k q = α
```

Rests on: `Telescopic.upperLimit`, `Telescopic.lowerTail`

### `Telescopic.upperLimit_self`
<!-- Telescopic.upperLimit_self | 13918892535615114977 | 5013295284995538457 -->

When all `R` events occur, the upper limit is 1, for every `α ≤ 1`.

```lean
Telescopic.upperLimit_self {α : ℝ} (hα : α ≤ (1 : ℝ)) (R : ℕ) : Telescopic.upperLimit α R R = (1 : ℝ)
```

Rests on: `Telescopic.upperLimit`, `Telescopic.lowerTail`

### `Telescopic.upperLimit_zero`
<!-- Telescopic.upperLimit_zero | 4249455682587799240 | 17554405993941904715 -->

When none of `R ≥ 1` events occurs, the upper limit is `1 - α ^ (1 / R)`.

```lean
Telescopic.upperLimit_zero {α : ℝ} (hα : α ∈ Set.Ioo (0 : ℝ) (1 : ℝ)) {R : ℕ} (hR : (0 : ℕ) < R) :
  Telescopic.upperLimit α R (0 : ℕ) = (1 : ℝ) - α ^ ((1 : ℝ) / ↑R)
```

Rests on: `Telescopic.upperLimit`, `Telescopic.lowerTail`

### `Telescopic.upperLimit_covers`
<!-- Telescopic.upperLimit_covers | 4139118099559564788 | 16860462880526083313 -->

**The upper limit covers.** Let `E r` be `R` independent events of the same probability `p`,
such as the event that the pair of the replicate `r` is still unmet `k` steps after the lag. Let `K`
be the number of events that occur, or any larger count. Then the upper limit from `K` is at least
`p` with probability at least `1 - α`. The code takes `α = 0.05`.

```lean
Telescopic.upperLimit_covers.{u_1, u_2} {ι : Type u_1} {Ω : Type u_2} [Fintype ι] [MeasurableSpace Ω]
  {μ : MeasureTheory.Measure Ω} [MeasureTheory.IsProbabilityMeasure μ] {E : ι → Set Ω}
  (hE : ∀ (r : ι), MeasurableSet (E r)) (hind : ProbabilityTheory.iIndepSet E μ) {p : ↑unitInterval}
  (hp : ∀ (r : ι), μ.real (E r) = ↑p) {K : Ω → ℕ} (hK : ∀ (ω : Ω), {r | ω ∈ E r}.ncard ≤ K ω) {α : ℝ}
  (hα : (0 : ℝ) ≤ α) : (1 : ℝ) - α ≤ μ.real {ω | ↑p ≤ Telescopic.upperLimit α (Fintype.card ι) (K ω)}
```

Rests on: `Telescopic.upperLimit`, `Telescopic.lowerTail`

## Telescopic.Diagnostics.Tail

### `Telescopic.logExcess`
<!-- Telescopic.logExcess | 2658884039932812 | 16739013419093743552 -->

The mean of `log (T / u)` over the outcomes with `T > u`.

```lean
Telescopic.logExcess.{u_1} {Ω : Type u_1} [MeasurableSpace Ω] (μ : MeasureTheory.Measure Ω) (T : Ω → ℝ) (u : ℝ) : ℝ :=
  ∫ (ω : Ω), Real.log (T ω / u) ∂μ[|{ω | u < T ω}]
```

### `Telescopic.tailIndex`
<!-- Telescopic.tailIndex | 16215971348204993546 | 14614128968102765044 -->

The tail index of `T` at the threshold `u`: one over the mean of `log (T / u)` over the outcomes
with `T > u`. Hill's estimate from the `k` largest values of a sample without ties is this index for
the sample, with the threshold that `k` of the values exceed.

```lean
Telescopic.tailIndex.{u_1} {Ω : Type u_1} [MeasurableSpace Ω] (μ : MeasureTheory.Measure Ω) (T : Ω → ℝ) (u : ℝ) : ℝ :=
  (Telescopic.logExcess μ T u)⁻¹
```

Rests on: `Telescopic.logExcess`

### `Telescopic.logExcess_le`
<!-- Telescopic.logExcess_le | 13458161124398454417 | 3251540553768288352 -->

**The index from the mean excess.** Let `T` have a finite mean and let `u > 0`. Then one over
the tail index at `u` is at most the mean of `T - u` over the outcomes with `T > u`, divided by
`u`.

```lean
Telescopic.logExcess_le.{u_1} {Ω : Type u_1} [MeasurableSpace Ω] {μ : MeasureTheory.Measure Ω} {T : Ω → ℝ} {u : ℝ}
  (hTm : Measurable T) (hT : MeasureTheory.Integrable T μ) (hu : (0 : ℝ) < u) :
  Telescopic.logExcess μ T u ≤ (∫ (ω : Ω), T ω - u ∂μ[|{ω | u < T ω}]) / u
```

Rests on: `Telescopic.logExcess`

### `Telescopic.log_le_tailIndex_exponential`
<!-- Telescopic.log_le_tailIndex_exponential | 13425995553876421197 | 10000764173674387078 -->

**Exponential tails do not cross the threshold.** Let `P(T > t) = exp(-λ t)` for `t ≥ 0`. Let a
share `s` of the mass lie above `u`, that is `P(T > u) = s < 1`. Then the tail index at `u` is at
least `log (1 / s)`, whatever the rate `λ`. At `s = 1 / 10` this is above 2.

```lean
Telescopic.log_le_tailIndex_exponential.{u_1} {Ω : Type u_1} [MeasurableSpace Ω] {μ : MeasureTheory.Measure Ω}
  {T : Ω → ℝ} {u : ℝ} [MeasureTheory.IsProbabilityMeasure μ] (hTm : Measurable T) {lam : ℝ} (hlam : (0 : ℝ) < lam)
  (h : ∀ (t : ℝ), (0 : ℝ) ≤ t → μ.real {ω | t < T ω} = Real.exp (-lam * t)) (hu : (0 : ℝ) < u) :
  Real.log ((1 : ℝ) / μ.real {ω | u < T ω}) ≤ Telescopic.tailIndex μ T u
```

Rests on: `Telescopic.tailIndex`, `Telescopic.logExcess`

### `Telescopic.two_lt_log_ten`
<!-- Telescopic.two_lt_log_ten | 3774432738 | 7161732202907254304 -->

At the share `1 / 10` that the code takes, `log (1 / s)` is above the threshold 2.

```lean
Telescopic.two_lt_log_ten : (2 : ℝ) < Real.log ((1 : ℝ) / (1 / 10 : ℝ))
```

### `Telescopic.tailIndex_pareto`
<!-- Telescopic.tailIndex_pareto | 14659131618274761259 | 17494090462372214502 -->

**The index of a Pareto tail.** Let `P(T > t) = (t / t₀) ^ (-a)` for `t ≥ t₀`, with `t₀ > 0` and
`a > 0`. Then the tail index at every threshold `u ≥ t₀` is `a`.

```lean
Telescopic.tailIndex_pareto.{u_1} {Ω : Type u_1} [MeasurableSpace Ω] {μ : MeasureTheory.Measure Ω} {T : Ω → ℝ} {u : ℝ}
  [MeasureTheory.IsProbabilityMeasure μ] (hTm : Measurable T) {a t₀ : ℝ} (ha : (0 : ℝ) < a) (ht₀ : (0 : ℝ) < t₀)
  (h : ∀ (t : ℝ), t₀ ≤ t → μ.real {ω | t < T ω} = (t / t₀) ^ (-a)) (hu : t₀ ≤ u) : Telescopic.tailIndex μ T u = a
```

Rests on: `Telescopic.tailIndex`, `Telescopic.logExcess`

### `Telescopic.log_mul_le_tailIndex_geometric`
<!-- Telescopic.log_mul_le_tailIndex_geometric | 2398217153916180500 | 3810625253159519334 -->

**Geometric tails.** Let `N` take the values 1, 2, and so on with `P(N > n) = ρ ^ n` for a `ρ`
in `(0, 1)`, as the number of steps `τ - L` does when every step after the lag meets with
probability `1 - ρ`. Let `s` be the share `P(N > n)` above the threshold `n ≥ 1`. Then the tail
index of `N` at `n` is at least `log (1 / s) * 2 ρ / (1 + ρ)`. The factor `2 ρ / (1 + ρ)` comes from
the spacing of the whole numbers and is close to 1 for slow meetings. At `s = 1 / 10` and for
`ρ ≥ 4 / 5` the bound is above 2. For a small `ρ` the index of `N` can be below 2, as in
`Example.exists_light_tail_below_two`. The code reads `τ - L + 1`, which is `N + 1`, and
`log_mul_le_tailIndex_meeting` is about that value.

```lean
Telescopic.log_mul_le_tailIndex_geometric.{u_1} {Ω : Type u_1} [MeasurableSpace Ω] {μ : MeasureTheory.Measure Ω}
  [MeasureTheory.IsProbabilityMeasure μ] {N : Ω → ℕ} (hN : Measurable N) {ρ : ℝ} (hρ : ρ ∈ Set.Ioo (0 : ℝ) (1 : ℝ))
  (h : ∀ (n : ℕ), μ.real {ω | n < N ω} = ρ ^ n) {n : ℕ} (hn : (1 : ℕ) ≤ n) :
  Real.log ((1 : ℝ) / μ.real {ω | n < N ω}) * ((2 : ℝ) * ρ / ((1 : ℝ) + ρ)) ≤
    Telescopic.tailIndex μ (fun ω => ↑(N ω)) ↑n
```

Rests on: `Telescopic.tailIndex`, `Telescopic.logExcess`

### `Telescopic.log_mul_le_tailIndex_meeting`
<!-- Telescopic.log_mul_le_tailIndex_meeting | 13481296428440571023 | 1765380824433583713 -->

**Geometric meeting times as the code reads them.** Let `N`, the number of steps `τ - L`, be as
in `log_mul_le_tailIndex_geometric`. The code reads the value `N + 1`. Let `s` be the share
`P(N > n)` of these values above the threshold `n + 1`, with `n ≥ 1`. Then the tail index of `N + 1`
at `n + 1` is at least `log (1 / s) * 2 ρ / (1 + ρ)`, which is above 2 at `s = 1 / 10` for
`ρ ≥ 4 / 5`. The added 1 raises the index.

```lean
Telescopic.log_mul_le_tailIndex_meeting.{u_1} {Ω : Type u_1} [MeasurableSpace Ω] {μ : MeasureTheory.Measure Ω}
  [MeasureTheory.IsProbabilityMeasure μ] {N : Ω → ℕ} (hN : Measurable N) {ρ : ℝ} (hρ : ρ ∈ Set.Ioo (0 : ℝ) (1 : ℝ))
  (h : ∀ (n : ℕ), μ.real {ω | n < N ω} = ρ ^ n) {n : ℕ} (hn : (1 : ℕ) ≤ n) :
  Real.log ((1 : ℝ) / μ.real {ω | n < N ω}) * ((2 : ℝ) * ρ / ((1 : ℝ) + ρ)) ≤
    Telescopic.tailIndex μ (fun ω => ↑(N ω) + (1 : ℝ)) (↑n + (1 : ℝ))
```

Rests on: `Telescopic.tailIndex`, `Telescopic.logExcess`

## Telescopic.Diagnostics.TailLimit

### `Telescopic.descending`
<!-- Telescopic.descending | 8682508280185684895 | 10361470905124201960 -->

The first `n` values of `x`, sorted from the largest to the smallest.

```lean
Telescopic.descending (x : ℕ → ℝ) (n : ℕ) : List ℝ :=
  (List.map x (List.range n)).mergeSort fun a b => decide (b ≤ a)
```

### `Telescopic.hillThreshold`
<!-- Telescopic.hillThreshold | 4041903317430637727 | 15965749707543915166 -->

The `k + 1`-th largest of the first `n` values, which the code takes as the threshold.

```lean
Telescopic.hillThreshold (x : ℕ → ℝ) (n k : ℕ) : ℝ :=
  (Telescopic.descending x n).getD k (0 : ℝ)
```

Rests on: `Telescopic.descending`

### `Telescopic.hillEstimate`
<!-- Telescopic.hillEstimate | 4539593796318119783 | 4686697615720006209 -->

Hill's estimate from the `k` largest of the first `n` values, as the code computes it: one over
the average of the logarithms of these values divided by the threshold. Where the average is 0, the
code returns `inf` and this definition 0. The code returns `nan` where ties make the smallest value
the threshold, which this definition leaves out.

```lean
Telescopic.hillEstimate (x : ℕ → ℝ) (n k : ℕ) : ℝ :=
  ((List.map (fun y => Real.log (y / Telescopic.hillThreshold x n k)) (List.take k (Telescopic.descending x n))).sum /
    ↑k)⁻¹
```

Rests on: `Telescopic.hillThreshold`, `Telescopic.descending`

### `Telescopic.tendsto_hill`
<!-- Telescopic.tendsto_hill | 3248204668365774678 | 5291460495509035537 -->

**The limit of Hill's estimate for a fixed share.** Let `T i` be independent positive values of
one law, with `log T` integrable above `u`. Let the code use the `k n` largest of `n` values, where
`k n / n` tends to a share `s` in `(0, 1)`, and let `u` be the point that a share `s` of the law
exceeds. This means that `P(T > v)` is above `s` for `v < u` and below `s` for `v > u`. Let `T`
exceed `u` with positive probability. Then with probability 1 the estimate tends to the tail index
at `u` times `s / P(T > u)`. For a law without atoms the last factor is 1. Where a share of more
than `1 - s` of the law lies at its smallest value, the code returns `nan`, and this limit does not
describe it.

```lean
Telescopic.tendsto_hill.{u_1} {Ω : Type u_1} [MeasurableSpace Ω] {μ : MeasureTheory.Measure Ω}
  [MeasureTheory.IsProbabilityMeasure μ] {T : ℕ → Ω → ℝ} (hT : ∀ (i : ℕ), Measurable (T i))
  (h0 : ∀ (i : ℕ), ∀ᵐ (ω : Ω) ∂μ, (0 : ℝ) < T i ω) (hind : Pairwise fun i j => ProbabilityTheory.IndepFun (T i) (T j) μ)
  (hid : ∀ (i : ℕ), ProbabilityTheory.IdentDistrib (T i) (T (0 : ℕ)) μ μ) {k : ℕ → ℕ} {s u : ℝ}
  (hs : s ∈ Set.Ioo (0 : ℝ) (1 : ℝ)) (hu : (0 : ℝ) < u)
  (hk : Filter.Tendsto (fun n => ↑(k n) / ↑n) Filter.atTop (nhds s))
  (hbelow : ∀ v < u, s < μ.real {ω | v < T (0 : ℕ) ω}) (habove : ∀ (v : ℝ), u < v → μ.real {ω | v < T (0 : ℕ) ω} < s)
  (hint : MeasureTheory.Integrable (fun ω => max (0 : ℝ) (Real.log (T (0 : ℕ) ω / u))) μ)
  (hpos : μ.real {ω | u < T (0 : ℕ) ω} ≠ (0 : ℝ)) :
  ∀ᵐ (ω : Ω) ∂μ,
    Filter.Tendsto (fun n => Telescopic.hillEstimate (fun i => T i ω) n (k n)) Filter.atTop
      (nhds (s / μ.real {ω | u < T (0 : ℕ) ω} * Telescopic.tailIndex μ (T (0 : ℕ)) u))
```

Rests on: `Telescopic.hillEstimate`, `Telescopic.hillThreshold`, `Telescopic.descending`, `Telescopic.tailIndex`, `Telescopic.logExcess`

### `Telescopic.tendsto_tenth`
<!-- Telescopic.tendsto_tenth | 1955808336 | 14166896022914069137 -->

The count of values that the `tail` warning reads, a tenth of `n` rounded down, is a share that
tends to `1 / 10`.

```lean
Telescopic.tendsto_tenth : Filter.Tendsto (fun n => ↑(n / (10 : ℕ)) / ↑n) Filter.atTop (nhds (1 / 10 : ℝ))
```

### `Telescopic.tendsto_hill_exponential`
<!-- Telescopic.tendsto_hill_exponential | 11823135457020754546 | 17894401608854539133 -->

**For an exponential tail the limit is above the threshold.** Let `T i` be independent values of
one law with `P(T > t) = exp(-λ t)`. Then Hill's estimate from the largest tenth of `n` values tends
with probability 1 to a limit above 2, whatever the rate `λ`.

```lean
Telescopic.tendsto_hill_exponential.{u_1} {Ω : Type u_1} [MeasurableSpace Ω] {μ : MeasureTheory.Measure Ω}
  [MeasureTheory.IsProbabilityMeasure μ] {T : ℕ → Ω → ℝ} (hT : ∀ (i : ℕ), Measurable (T i))
  (hind : Pairwise fun i j => ProbabilityTheory.IndepFun (T i) (T j) μ)
  (hid : ∀ (i : ℕ), ProbabilityTheory.IdentDistrib (T i) (T (0 : ℕ)) μ μ) {lam : ℝ} (hlam : (0 : ℝ) < lam)
  (h : ∀ (t : ℝ), (0 : ℝ) ≤ t → μ.real {ω | t < T (0 : ℕ) ω} = Real.exp (-lam * t)) :
  ∃ a,
    (2 : ℝ) < a ∧
      ∀ᵐ (ω : Ω) ∂μ,
        Filter.Tendsto (fun n => Telescopic.hillEstimate (fun i => T i ω) n (n / (10 : ℕ))) Filter.atTop (nhds a)
```

Rests on: `Telescopic.hillEstimate`, `Telescopic.hillThreshold`, `Telescopic.descending`

## Telescopic.Diagnostics.Example

### `Telescopic.Example.exists_silent_run`
<!-- Telescopic.Example.exists_silent_run | 15886734456376165090 | 11615875143387412689 -->

An example of a missed region. The chain on two states changes its state with probability `δ`
at every step, so its target gives each state the mass `1 / 2` (`invariant_flipChain`). A run of
`n` steps from the state `true` exists. For every rule that is silent when all `n + 1` states are
`true`, it is silent with probability at least `1 - n δ`. With `δ = 10⁻⁶` and a thousand steps this
is 0.999, although the run has missed half of the target.

```lean
Telescopic.Example.exists_silent_run (δ : ↑unitInterval) :
  ∃ μ,
    (Telescopic.IsRun (fun x => Telescopic.Example.flipChain δ) (MeasureTheory.Measure.dirac true) μ fun t ω => ω t) ∧
      ∀ (n : ℕ) (D : Set (↥(Finset.Iic n) → Bool)),
        (fun x => true) ∈ D → (1 : ENNReal) ≤ μ {ω | (fun i => ω ↑i) ∈ D} + ↑n * ENNReal.ofReal ↑δ
```

Rests on: `Telescopic.IsRun`, `Telescopic.Example.flipChain`

### `Telescopic.Example.exists_independent_events`
<!-- Telescopic.Example.exists_independent_events | 517830159 | 11178868772412817498 -->

Independent events of the same probability exist, for every number of them and every probability
`p`. With them the conditions of `upperLimit_covers` hold, and with the estimates `H r` that are 1
on `E r` and 0 elsewhere also those of `prob_all_zero_le` and `prob_all_one_le`.

```lean
Telescopic.Example.exists_independent_events (ι : Type) (p : ↑unitInterval) :
  ∃ Ω x μ E,
    MeasureTheory.IsProbabilityMeasure μ ∧
      (∀ (r : ι), MeasurableSet (E r)) ∧
        ProbabilityTheory.iIndepSet E μ ∧
          (∀ (r : ι), μ.real (E r) = ↑p) ∧ ProbabilityTheory.iIndepFun (fun r => (E r).indicator (1 : Ω → ℝ)) μ
```

## Telescopic.Diagnostics.ExampleTail

### `Telescopic.Example.exists_exponential_and_pareto`
<!-- Telescopic.Example.exists_exponential_and_pareto | 16986065830136571429 | 10865037416625258741 -->

An example for the exponential and the Pareto tails. For every rate there is a value `T` with an
exponential tail, and for every exponent `a > 0` the value `exp(T)` with the rate `a` has the Pareto
tail `P(exp(T) > t) = t ^ (-a)` for `t ≥ 1`. Its tail index is `a` at every threshold `u ≥ 1`.

```lean
Telescopic.Example.exists_exponential_and_pareto {a : ℝ} (ha : (0 : ℝ) < a) :
  ∃ μ,
    MeasureTheory.IsProbabilityMeasure μ ∧
      (∀ (t : ℝ), (0 : ℝ) ≤ t → μ.real {x | t < id x} = Real.exp (-a * t)) ∧
        (∀ (t : ℝ), (1 : ℝ) ≤ t → μ.real {x | t < Real.exp x} = (t / (1 : ℝ)) ^ (-a)) ∧
          ∀ (u : ℝ), (1 : ℝ) ≤ u → Telescopic.tailIndex μ Real.exp u = a
```

Rests on: `Telescopic.tailIndex`, `Telescopic.logExcess`

### `Telescopic.Example.apart`
<!-- Telescopic.Example.apart | 4859715545952800892 | 2604080564926210197 -->

The probability that a pair is still apart after a step, in the example below.

```lean
Telescopic.Example.apart : ℝ :=
  (39 / 125 : ℝ)
```

### `Telescopic.Example.exists_light_tail_below_two`
<!-- Telescopic.Example.exists_light_tail_below_two | 18098531192088289084 | 3508180286237815664 -->

An example of a light tail that Hill's estimate reads as a heavy one. The values are geometric
with `P(N > n) = 0.312 ^ n`, and all their moments are finite. For independent values of this law,
Hill's estimate from the largest tenth tends with probability 1 to a limit below 2. So an estimate
below 2 does not show an infinite variance. The code reads `τ - L + 1`. It has this law when a pair
has equal states at the lag with probability 0.688, and then at each later step with the same
probability. For a pair with different states at the lag the value is larger by 1, which this
example does not cover.

```lean
Telescopic.Example.exists_light_tail_below_two :
  ∃ Ω x μ N,
    MeasureTheory.IsProbabilityMeasure μ ∧
      (∀ (i : ℕ), Measurable (N i)) ∧
        ProbabilityTheory.iIndepFun N μ ∧
          (∀ (i n : ℕ), μ.real {ω | n < N i ω} = 0.312 ^ n) ∧
            ∃ a < (2 : ℝ),
              ∀ᵐ (ω : Ω) ∂μ,
                Filter.Tendsto (fun n => Telescopic.hillEstimate (fun i => ↑(N i ω)) n (n / (10 : ℕ))) Filter.atTop
                  (nhds a)
```

Rests on: `Telescopic.hillEstimate`, `Telescopic.hillThreshold`, `Telescopic.descending`

## Telescopic.Tuning.Share

### `Telescopic.effectiveShare`
<!-- Telescopic.effectiveShare | 15960046908391687364 | 17962195280153409339 -->

The effective share of the weights `w` under the proposal `ν`: `(E w)² / E w²`. The weights need
not be normalized.

```lean
Telescopic.effectiveShare.{u_1} {X : Type u_1} [MeasurableSpace X] (ν : MeasureTheory.Measure X) (w : X → NNReal) : ℝ :=
  (∫ (x : X), ↑(w x) ∂ν) ^ (2 : ℕ) / ∫ (x : X), ↑(w x) ^ (2 : ℕ) ∂ν
```

### `Telescopic.stationaryAcceptance`
<!-- Telescopic.stationaryAcceptance | 8005045416169248602 | 8501137203758202708 -->

The probability that the independence kernel with the proposal `ν` and the weights `w` accepts a
proposal, for a state `x` drawn from its target. The target has the density `w / E w` with respect
to `ν`, and the step accepts `y` with probability `min 1 (w y / w x)`.

```lean
Telescopic.stationaryAcceptance.{u_1} {X : Type u_1} [MeasurableSpace X] (ν : MeasureTheory.Measure X)
  (w : X → NNReal) : ENNReal :=
  (∫⁻ (x : X), ∫⁻ (y : X), min (1 : ENNReal) (↑(w y) / ↑(w x)) ∂ν ∂ν.withDensity fun x => ↑(w x)) / ∫⁻ (x : X), ↑(w x) ∂ν
```

### `Telescopic.pairAcceptance`
<!-- Telescopic.pairAcceptance | 11838656024378058570 | 15371614990682768689 -->

The same probability for a state `x` drawn from the proposal. The code averages it over pairs of
consecutive draws.

```lean
Telescopic.pairAcceptance.{u_1} {X : Type u_1} [MeasurableSpace X] (ν : MeasureTheory.Measure X) (w : X → NNReal) :
  ENNReal :=
  ∫⁻ (x : X), ∫⁻ (y : X), min (1 : ENNReal) (↑(w y) / ↑(w x)) ∂ν ∂ν
```

### `Telescopic.effectiveShare_mem`
<!-- Telescopic.effectiveShare_mem | 10021641493467485245 | 1134309678999788280 -->

The effective share of weights with a positive mean and a finite second moment is in
`(0, 1]`.

```lean
Telescopic.effectiveShare_mem.{u_1} {X : Type u_1} [MeasurableSpace X] {ν : MeasureTheory.Measure X} {w : X → NNReal}
  [MeasureTheory.IsProbabilityMeasure ν] (h2 : MeasureTheory.MemLp (fun x => ↑(w x)) (2 : ENNReal) ν)
  (hm : (0 : ℝ) < ∫ (x : X), ↑(w x) ∂ν) : Telescopic.effectiveShare ν w ∈ Set.Ioc (0 : ℝ) (1 : ℝ)
```

Rests on: `Telescopic.effectiveShare`

### `Telescopic.div_le_effectiveShare`
<!-- Telescopic.div_le_effectiveShare | 2393953488712085676 | 5356599821351777433 -->

Weights that are at most `B` have an effective share of at least `E w / B`, which is `1 / B` for
weights with the mean 1.

```lean
Telescopic.div_le_effectiveShare.{u_1} {X : Type u_1} [MeasurableSpace X] {ν : MeasureTheory.Measure X} {w : X → NNReal}
  [MeasureTheory.IsProbabilityMeasure ν] (h2 : MeasureTheory.MemLp (fun x => ↑(w x)) (2 : ENNReal) ν)
  (hm : (0 : ℝ) < ∫ (x : X), ↑(w x) ∂ν) {B : ℝ} (hB : ∀ (x : X), ↑(w x) ≤ B) :
  (∫ (x : X), ↑(w x) ∂ν) / B ≤ Telescopic.effectiveShare ν w
```

Rests on: `Telescopic.effectiveShare`

### `Telescopic.integral_sq_eq_share`
<!-- Telescopic.integral_sq_eq_share | 15502661245592536337 | 8050623391629352686 -->

**The share and the chi-square distance.** For weights with a positive mean and a finite second
moment, the mean of `(w / E w - 1)²` under the proposal is `1 / s - 1`.

```lean
Telescopic.integral_sq_eq_share.{u_1} {X : Type u_1} [MeasurableSpace X] {ν : MeasureTheory.Measure X} {w : X → NNReal}
  [MeasureTheory.IsProbabilityMeasure ν] (h2 : MeasureTheory.MemLp (fun x => ↑(w x)) (2 : ENNReal) ν)
  (hm : (0 : ℝ) < ∫ (x : X), ↑(w x) ∂ν) :
  ∫ (x : X), (↑(w x) / ∫ (x : X), ↑(w x) ∂ν - (1 : ℝ)) ^ (2 : ℕ) ∂ν = (1 : ℝ) / Telescopic.effectiveShare ν w - (1 : ℝ)
```

Rests on: `Telescopic.effectiveShare`

### `Telescopic.le_stationaryAcceptance`
<!-- Telescopic.le_stationaryAcceptance | 2421737516863923045 | 10822407857913899178 -->

**The acceptance from the effective share.** Let the weights of an independence kernel have a
positive mean and a finite second moment, and let `s` be their effective share. At stationarity the
kernel accepts a proposal with probability at least `s / 2`, and with probability at least
`1 - √((1 / s - 1) / 2)`. So at `s = 0.9` the chain accepts more than 76% of the proposals.

```lean
Telescopic.le_stationaryAcceptance.{u_1} {X : Type u_1} [MeasurableSpace X] {ν : MeasureTheory.Measure X}
  {w : X → NNReal} [MeasureTheory.IsProbabilityMeasure ν] (hw : Measurable w)
  (h2 : MeasureTheory.MemLp (fun x => ↑(w x)) (2 : ENNReal) ν) (hm : (0 : ℝ) < ∫ (x : X), ↑(w x) ∂ν) :
  ENNReal.ofReal (Telescopic.effectiveShare ν w / (2 : ℝ)) ≤ Telescopic.stationaryAcceptance ν w ∧
    ENNReal.ofReal ((1 : ℝ) - √(((1 : ℝ) / Telescopic.effectiveShare ν w - (1 : ℝ)) / (2 : ℝ))) ≤
      Telescopic.stationaryAcceptance ν w
```

Rests on: `Telescopic.effectiveShare`, `Telescopic.stationaryAcceptance`

### `Telescopic.stationaryAcceptance_eq_independence`
<!-- Telescopic.stationaryAcceptance_eq_independence | 15320928744493533886 | 15485172216799550493 -->

**The acceptance is that of the kernel.** When the proposal gives no mass to single points, the
stationary acceptance is the probability that one step of the library's `independence` with the
ratio `w y / w x` changes a state drawn from the target.

```lean
Telescopic.stationaryAcceptance_eq_independence.{u_1} {X : Type u_1} [MeasurableSpace X] {ν : MeasureTheory.Measure X}
  {w : X → NNReal} [MeasureTheory.IsProbabilityMeasure ν] [MeasurableSingletonClass X]
  [MeasureTheory.NullSingletonClass ν] (hw : Measurable w) :
  Telescopic.stationaryAcceptance ν w =
    (∫⁻ (x : X), ((Telescopic.independence ν fun e => ↑(w e.2) / ↑(w e.1)) x) {x}ᶜ ∂ν.withDensity fun x => ↑(w x)) /
      ∫⁻ (x : X), ↑(w x) ∂ν
```

Rests on: `Telescopic.stationaryAcceptance`, `Telescopic.independence`, `Telescopic.metropolis`, `Telescopic.moved`, `Telescopic.settle`

### `Telescopic.stationaryAcceptance_le_pairAcceptance`
<!-- Telescopic.stationaryAcceptance_le_pairAcceptance | 7975911937695601837 | 5309201456566324528 -->

**The reported acceptance.** Let the weights have a positive and finite mean. The mean
acceptance from one draw of the proposal to another, which the code estimates from its draws, is at
least the acceptance of the kernel at stationarity. The two can differ because the target puts more
mass on states with a large weight, which accept less.

```lean
Telescopic.stationaryAcceptance_le_pairAcceptance.{u_1} {X : Type u_1} [MeasurableSpace X] {ν : MeasureTheory.Measure X}
  {w : X → NNReal} [MeasureTheory.IsProbabilityMeasure ν] (hw : Measurable w)
  (h1 : MeasureTheory.Integrable (fun x => ↑(w x)) ν) (hm : (0 : ℝ) < ∫ (x : X), ↑(w x) ∂ν) :
  Telescopic.stationaryAcceptance ν w ≤ Telescopic.pairAcceptance ν w
```

Rests on: `Telescopic.stationaryAcceptance`, `Telescopic.pairAcceptance`

### `Telescopic.tendsto_sample_share`
<!-- Telescopic.tendsto_sample_share | 1356888395608081228 | 6678668279316593838 -->

**The share from draws.** For independent draws `x i` of the proposal, the number
`(∑ w)² / (n ∑ w²)` that the code computes tends to the effective share with probability 1, when the
weights have a positive mean and a finite second moment.

```lean
Telescopic.tendsto_sample_share.{u_1, u_2} {X : Type u_1} [MeasurableSpace X] {ν : MeasureTheory.Measure X}
  {w : X → NNReal} [MeasureTheory.IsProbabilityMeasure ν] (hw : Measurable w)
  (h2 : MeasureTheory.MemLp (fun x => ↑(w x)) (2 : ENNReal) ν) (hm : (0 : ℝ) < ∫ (x : X), ↑(w x) ∂ν) {Ω : Type u_2}
  [MeasurableSpace Ω] {μ : MeasureTheory.Measure Ω} {x : ℕ → Ω → X} (hx : ∀ (i : ℕ), Measurable (x i))
  (hlaw : ∀ (i : ℕ), MeasureTheory.Measure.map (x i) μ = ν)
  (hind : Pairwise fun i j => ProbabilityTheory.IndepFun (x i) (x j) μ) :
  ∀ᵐ (ω : Ω) ∂μ,
    Filter.Tendsto
      (fun n => (∑ i ∈ Finset.range n, ↑(w (x i ω))) ^ (2 : ℕ) / (↑n * ∑ i ∈ Finset.range n, ↑(w (x i ω)) ^ (2 : ℕ)))
      Filter.atTop (nhds (Telescopic.effectiveShare ν w))
```

Rests on: `Telescopic.effectiveShare`

## Telescopic.Tuning.Floor

### `Telescopic.floorWeight`
<!-- Telescopic.floorWeight | 7945115639158820467 | 5054470806552714088 -->

The weight of the component `j`: a share `1 - φ` of its estimated mass `z j`, and an equal part
of the share `φ`.

```lean
Telescopic.floorWeight.{u_1} {J : Type u_1} [Fintype J] (φ : ENNReal) (z : J → ENNReal) (j : J) : ENNReal :=
  ((1 : ENNReal) - φ) * z j + φ / ↑(Fintype.card J)
```

### `Telescopic.sum_floorWeight`
<!-- Telescopic.sum_floorWeight | 12162779177729175740 | 428672620915874941 -->

The weights add up to 1 when the estimated masses do and `φ ≤ 1`.

```lean
Telescopic.sum_floorWeight.{u_1} {J : Type u_1} [Fintype J] [Nonempty J] {φ : ENNReal} (hφ : φ ≤ (1 : ENNReal))
  {z : J → ENNReal} (hz : ∑ j, z j = (1 : ENNReal)) : ∑ j, Telescopic.floorWeight φ z j = (1 : ENNReal)
```

Rests on: `Telescopic.floorWeight`

### `Telescopic.weight_le_of_floor`
<!-- Telescopic.weight_le_of_floor | 1198555036 | 15781795546657600433 -->

**The floor bounds the importance weights.** Let the density `f` of the target be at most `M`
times the sum of the densities `q j` of the `J` components, and let the mixture give each component
a weight `b j` of at least `φ / J`, with `0 < φ < ∞`. Then the importance weight of the target over
the mixture is at most `M J / φ` everywhere, whatever the weights are beyond the floor.

```lean
Telescopic.weight_le_of_floor.{u_1, u_2} {J : Type u_1} {X : Type u_2} [Fintype J] {φ M : ENNReal}
  (hφ : φ ≠ (0 : ENNReal)) (hφ' : φ ≠ ⊤) {b : J → ENNReal} (hb : ∀ (j : J), φ / ↑(Fintype.card J) ≤ b j)
  {q : J → X → ENNReal} {f : X → ENNReal} (hf : ∀ (x : X), f x ≤ M * ∑ j, q j x) (x : X) :
  f x / ∑ j, b j * q j x ≤ M * ↑(Fintype.card J) / φ
```

### `Telescopic.floor_tail_le`
<!-- Telescopic.floor_tail_le | 3959819626371952679 | 5056448672244693048 -->

**The floor gives a geometric tail.** Let the target have the normalized density `f` with
respect to `lam`, at most `M` times the sum of the densities of the `J` components, and let the
proposal `ν` be their mixture with weights of at least `φ / J`. For the independence kernel with
this proposal and chains that share the proposal and the uniform, a pair has not met `n` steps
after the lag with probability at most `(1 - φ / (M J)) ^ n`.

```lean
Telescopic.floor_tail_le.{u_1, u_2, u_3} {J : Type u_1} {X : Type u_2} {Ω : Type u_3} [Fintype J] [MeasurableSpace X]
  [MeasurableSpace Ω] [MeasurableEq X] {lam : MeasureTheory.Measure X} {φ M : ENNReal} (hφ : φ ≠ (0 : ENNReal))
  (hφ' : φ ≠ ⊤) {b : J → ENNReal} (hb : ∀ (j : J), φ / ↑(Fintype.card J) ≤ b j) {q : J → X → ENNReal}
  (hq : ∀ (j : J), Measurable (q j)) {f : X → ENNReal} (hfm : Measurable f) (hf1 : ∫⁻ (x : X), f x ∂lam = (1 : ENNReal))
  (hf : ∀ (x : X), f x ≤ M * ∑ j, q j x) {ν : MeasureTheory.Measure X} [MeasureTheory.IsProbabilityMeasure ν]
  (hν : ν = lam.withDensity fun x => ∑ j, b j * q j x) {π₀ : MeasureTheory.Measure X}
  [MeasureTheory.IsProbabilityMeasure π₀] {L : ℕ} {μ : MeasureTheory.Measure Ω} {W : ℕ → Ω → X × X} {w : X → ENNReal}
  (hw : w = fun x => f x / ∑ j, b j * q j x)
  (hW :
    Telescopic.IsReplicate (Telescopic.independence ν fun e => w e.2 / w e.1)
      (Telescopic.sharedIndependence ν fun e => w e.2 / w e.1) π₀ L μ W)
  (n : ℕ) : μ {ω | ↑(n + L) < Telescopic.meetingTime L W ω} ≤ ((1 : ENNReal) - φ / (M * ↑(Fintype.card J))) ^ n
```

Rests on: `Telescopic.IsReplicate`, `Telescopic.laneStep`, `Telescopic.independence`, `Telescopic.metropolis`, `Telescopic.moved`, `Telescopic.settle`, `Telescopic.sharedIndependence`, `Telescopic.coupledMetropolis`, `Telescopic.sharedUniform`, `Telescopic.both`, `Telescopic.common`, `Telescopic.meetingTime`

## Telescopic.Tuning.Jitter

### `Telescopic.leapAngle`
<!-- Telescopic.leapAngle | 9122059200312298202 | 8513328151948348546 -->

The angle `θ` of one leapfrog step of size `ε` in a Gaussian direction of frequency `w`, with
`cos θ = 1 - (ε w)² / 2`.

```lean
Telescopic.leapAngle (w ε : ℝ) : ℝ :=
  Real.arccos ((1 : ℝ) - (ε * w) ^ (2 : ℕ) / (2 : ℝ))
```

### `Telescopic.gaussianLeap`
<!-- Telescopic.gaussianLeap | 7685837331714146982 | 7893626335436261254 -->

One leapfrog step of size `ε` for the density `exp(-w² x² / 2)` on the real line, whose gradient
of the logarithm is `-w² x`.

```lean
Telescopic.gaussianLeap (w ε : ℝ) : ℝ × ℝ → ℝ × ℝ :=
  Telescopic.leap (ε • ContinuousLinearMap.id ℝ ℝ) fun x => -(ε * w ^ (2 : ℕ) * x)
```

Rests on: `Telescopic.leap`

### `Telescopic.leapAngle_eq`
<!-- Telescopic.leapAngle_eq | 15829551947183050232 | 7743663290518923846 -->

The angle is twice the arcsine of `ε w / 2`, for a stable step.

```lean
Telescopic.leapAngle_eq {w ε : ℝ} (h0 : (0 : ℝ) ≤ ε * w) (h2 : ε * w ≤ (2 : ℝ)) :
  Telescopic.leapAngle w ε = (2 : ℝ) * Real.arcsin (ε * w / (2 : ℝ))
```

Rests on: `Telescopic.leapAngle`

### `Telescopic.iterate_gaussianLeap`
<!-- Telescopic.iterate_gaussianLeap | 11385269655086269579 | 13386044326811365692 -->

**The end of a trajectory.** Let `0 < ε w < 2`. After `n` leapfrog steps from the position `x`
and the momentum `p`, the position is `cos (n θ) x + ε sin (n θ) / sin θ p`. So the trajectory
multiplies the starting position by `cos (n θ)` and adds a term that depends on the momentum
alone.

```lean
Telescopic.iterate_gaussianLeap {w ε : ℝ} (h0 : (0 : ℝ) < ε * w) (h2 : ε * w < (2 : ℝ)) (n : ℕ) (x p : ℝ) :
  ((Telescopic.gaussianLeap w ε)^[n] (x, p)).1 =
    Real.cos (↑n * Telescopic.leapAngle w ε) * x +
      ε * Real.sin (↑n * Telescopic.leapAngle w ε) / Real.sin (Telescopic.leapAngle w ε) * p
```

Rests on: `Telescopic.gaussianLeap`, `Telescopic.leap`, `Telescopic.leapAngle`

### `Telescopic.iterate_gaussianLeap_sub`
<!-- Telescopic.iterate_gaussianLeap_sub | 11605607023668717556 | 3137514809920752417 -->

Two chains that share their momentum start at `x` and `y`. The difference of their positions
after `n` leapfrog steps is `cos (n θ) (x - y)`.

```lean
Telescopic.iterate_gaussianLeap_sub {w ε : ℝ} (h0 : (0 : ℝ) < ε * w) (h2 : ε * w < (2 : ℝ)) (n : ℕ) (x y p : ℝ) :
  ((Telescopic.gaussianLeap w ε)^[n] (x, p)).1 - ((Telescopic.gaussianLeap w ε)^[n] (y, p)).1 =
    Real.cos (↑n * Telescopic.leapAngle w ε) * (x - y)
```

Rests on: `Telescopic.gaussianLeap`, `Telescopic.leap`, `Telescopic.leapAngle`

### `Telescopic.exists_resonance`
<!-- Telescopic.exists_resonance | 4499302603509051276 | 14324508162431036647 -->

**Without jitter a trajectory can leave the distance of the chains unchanged.** For every
frequency `w > 0` and every number of steps `n ≥ 2` there is a stable step size for which the
distance of two chains that share their momentum is the same after the `n` steps as before.

```lean
Telescopic.exists_resonance {w : ℝ} (hw : (0 : ℝ) < w) {n : ℕ} (hn : (2 : ℕ) ≤ n) :
  ∃ ε,
    (0 : ℝ) < ε * w ∧
      ε * w < (2 : ℝ) ∧
        ∀ (x y p : ℝ),
          |((Telescopic.gaussianLeap w ε)^[n] (x, p)).1 - ((Telescopic.gaussianLeap w ε)^[n] (y, p)).1| = |x - y|
```

Rests on: `Telescopic.gaussianLeap`, `Telescopic.leap`

### `Telescopic.jitterStep`
<!-- Telescopic.jitterStep | 8969380303977740487 | 16873938976584637432 -->

The step size of a trajectory, `ε (1 + j (2 u - 1))`, from the uniform number `u`.

```lean
Telescopic.jitterStep (ε j : ℝ) (u : ↑unitInterval) : ℝ :=
  ε * ((1 : ℝ) + j * ((2 : ℝ) * ↑u - (1 : ℝ)))
```

### `Telescopic.integral_cos_sq_lt_one`
<!-- Telescopic.integral_cos_sq_lt_one | 14236089889653689898 | 11713459496092095391 -->

**The jitter removes the resonance.** Let the jitter satisfy `0 < j < 1` and let every step size
that it can give be stable in the direction of frequency `w > 0`, that is `ε (1 + j) w < 2`. Then
for every number of steps `n ≥ 1` the mean of `cos² (n θ)` over the uniform number of the jitter is
below 1.

```lean
Telescopic.integral_cos_sq_lt_one {ε j w : ℝ} (hε : (0 : ℝ) < ε) (hw : (0 : ℝ) < w) (hj : j ∈ Set.Ioo (0 : ℝ) (1 : ℝ))
  (hmax : ε * ((1 : ℝ) + j) * w < (2 : ℝ)) {n : ℕ} (hn : (1 : ℕ) ≤ n) :
  ∫ (u : ↑unitInterval), Real.cos (↑n * Telescopic.leapAngle w (Telescopic.jitterStep ε j u)) ^ (2 : ℕ) < (1 : ℝ)
```

Rests on: `Telescopic.leapAngle`, `Telescopic.jitterStep`

### `Telescopic.integral_sub_sq_lt`
<!-- Telescopic.integral_sub_sq_lt | 1002719583706495173 | 1495219170343383788 -->

**The mean square distance falls.** Under the same conditions, two chains at different positions
that share the momentum and the uniform number of the jitter have, after a trajectory, a mean square
distance below the square of their distance before it. The mean is over the uniform number and holds
for every momentum. By `iterate_gaussianLeap_sub` the factor is the mean of `cos² (n θ)`, which does
not depend on the positions.

```lean
Telescopic.integral_sub_sq_lt {ε j w : ℝ} (hε : (0 : ℝ) < ε) (hw : (0 : ℝ) < w) (hj : j ∈ Set.Ioo (0 : ℝ) (1 : ℝ))
  (hmax : ε * ((1 : ℝ) + j) * w < (2 : ℝ)) {n : ℕ} (hn : (1 : ℕ) ≤ n) {x y : ℝ} (hxy : x ≠ y) (p : ℝ) :
  ∫ (u : ↑unitInterval),
      (((Telescopic.gaussianLeap w (Telescopic.jitterStep ε j u))^[n] (x, p)).1 -
          ((Telescopic.gaussianLeap w (Telescopic.jitterStep ε j u))^[n] (y, p)).1) ^
        (2 : ℕ) <
    (x - y) ^ (2 : ℕ)
```

Rests on: `Telescopic.gaussianLeap`, `Telescopic.leap`, `Telescopic.jitterStep`

## Telescopic.Tuning.Example

### `Telescopic.Example.tiltWeight`
<!-- Telescopic.Example.tiltWeight | 15975768887783706351 | 11626346596847165661 -->

The weight `1 / 2 + u` as a nonnegative real number.

```lean
Telescopic.Example.tiltWeight (u : ↑unitInterval) : NNReal :=
  Nonneg.mk ((1 / 2 : ℝ) + ↑u) ⋯
```

### `Telescopic.Example.effectiveShare_tilt`
<!-- Telescopic.Example.effectiveShare_tilt | 8882107760837021069 | 991912568418433595 -->

An example for the effective share. Uniform draws on `[0, 1]` with the weights `1 / 2 + u` have
the effective share `12 / 13`. So the independence kernel with this proposal accepts at stationarity
with probability at least `1 - √(1 / 24)`, which is above 0.79.

```lean
Telescopic.Example.effectiveShare_tilt :
  Telescopic.effectiveShare MeasureTheory.volume Telescopic.Example.tiltWeight = (12 / 13 : ℝ) ∧
    ENNReal.ofReal ((1 : ℝ) - √(1 / 24 : ℝ)) ≤
      Telescopic.stationaryAcceptance MeasureTheory.volume Telescopic.Example.tiltWeight
```

Rests on: `Telescopic.effectiveShare`, `Telescopic.Example.tiltWeight`, `Telescopic.stationaryAcceptance`

### `Telescopic.Example.middle`
<!-- Telescopic.Example.middle | 13166583265598287122 | 18083829224965525182 -->

The middle of `[0, 1]`.

```lean
Telescopic.Example.middle : ↑unitInterval :=
  ⟨(1 / 2 : ℝ), Telescopic.Example.middle._proof_1⟩
```

### `Telescopic.Example.half`
<!-- Telescopic.Example.half | 9922530103455556862 | 10358502564823057002 -->

The density of the uniform law on one half of `[0, 1]`: the lower half for `false`, and the
upper half for `true`.

```lean
Telescopic.Example.half (j : Bool) : ↑unitInterval → ENNReal :=
  (if j = true then Set.Ici Telescopic.Example.middle else Set.Iio Telescopic.Example.middle).indicator fun x =>
  (2 : ENNReal)
```

Rests on: `Telescopic.Example.middle`

### `Telescopic.Example.wrongMass`
<!-- Telescopic.Example.wrongMass | 11407657773197139870 | 11693556530073592909 -->

The estimated masses of the two halves, all on the lower one. The target has the mass `5 / 8` on
the upper one.

```lean
Telescopic.Example.wrongMass (j : Bool) : ENNReal :=
  if j = true then (0 : ENNReal) else (1 : ENNReal)
```

### `Telescopic.Example.flooredMixture`
<!-- Telescopic.Example.flooredMixture | 11802355586475357854 | 18236267640286547512 -->

The mixture of the two halves with the weight floor `1 / 10` and the wrong estimated masses. It
gives the upper half the weight `1 / 20`.

```lean
Telescopic.Example.flooredMixture (u : ↑unitInterval) : ENNReal :=
  ∑ j, Telescopic.floorWeight (1 / 10 : ENNReal) Telescopic.Example.wrongMass j * Telescopic.Example.half j u
```

Rests on: `Telescopic.floorWeight`, `Telescopic.Example.wrongMass`, `Telescopic.Example.half`, `Telescopic.Example.middle`

### `Telescopic.Example.flooredWeight`
<!-- Telescopic.Example.flooredWeight | 18227678422461367683 | 12784284658658007126 -->

The importance weight of the target `1 / 2 + u` over the mixture.

```lean
Telescopic.Example.flooredWeight (u : ↑unitInterval) : ENNReal :=
  Telescopic.Example.tilt u / Telescopic.Example.flooredMixture u
```

Rests on: `Telescopic.Example.tilt`, `Telescopic.Example.flooredMixture`, `Telescopic.floorWeight`, `Telescopic.Example.wrongMass`, `Telescopic.Example.half`, `Telescopic.Example.middle`

### `Telescopic.Example.exists_floored`
<!-- Telescopic.Example.exists_floored | 2702257788255062448 | 1350488195064254179 -->

An example for the weight floor. The target has the density `1 / 2 + u`, and the proposal is the
mixture `flooredMixture`, whose estimated masses are wrong. For every start and every lag there is a
replicate with a shared proposal and uniform, and its pair has not met `n` steps after the lag with
probability at most `(14 / 15) ^ n`.

```lean
Telescopic.Example.exists_floored (π₀ : MeasureTheory.Measure ↑unitInterval) [MeasureTheory.IsProbabilityMeasure π₀]
  (L : ℕ) :
  ∃ μ,
    (Telescopic.IsReplicate
        (Telescopic.independence (MeasureTheory.volume.withDensity Telescopic.Example.flooredMixture) fun e =>
          Telescopic.Example.flooredWeight e.2 / Telescopic.Example.flooredWeight e.1)
        (Telescopic.sharedIndependence (MeasureTheory.volume.withDensity Telescopic.Example.flooredMixture) fun e =>
          Telescopic.Example.flooredWeight e.2 / Telescopic.Example.flooredWeight e.1)
        π₀ L μ fun t ω => ω t) ∧
      ∀ (n : ℕ), μ {ω | ↑(n + L) < Telescopic.meetingTime L (fun t ω => ω t) ω} ≤ (14 / 15 : ENNReal) ^ n
```

Rests on: `Telescopic.IsReplicate`, `Telescopic.laneStep`, `Telescopic.independence`, `Telescopic.metropolis`, `Telescopic.moved`, `Telescopic.settle`, `Telescopic.Example.flooredMixture`, `Telescopic.floorWeight`, `Telescopic.Example.wrongMass`, `Telescopic.Example.half`, `Telescopic.Example.middle`, `Telescopic.Example.flooredWeight`, `Telescopic.Example.tilt`, `Telescopic.sharedIndependence`, `Telescopic.coupledMetropolis`, `Telescopic.sharedUniform`, `Telescopic.both`, `Telescopic.common`, `Telescopic.meetingTime`
