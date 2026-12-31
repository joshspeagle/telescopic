import Telescopic.Estimator.Run

/-!
# Couplings of two draws of a kernel

A coupled step moves two chains so that each, on its own, moves by the kernel. This file defines
that property for a whole step and for the random numbers behind one. It carries over when steps
follow each other, when a rule picks one of two couplings, and when both chains use the same map of
coupled random numbers.

Code: `Kernel.coupled_step` in `src/telescopic/kernels/base.py`.
-/

namespace Telescopic

open MeasureTheory ProbabilityTheory Set
open scoped ENNReal

variable {A B C N Θ : Type*} [MeasurableSpace A] [MeasurableSpace B] [MeasurableSpace C]
  [MeasurableSpace N] [MeasurableSpace Θ]

/-! ### Couplings of kernels -/

/-- `Q` couples two draws of the kernel `P`: from the pair `(x, y)`, the first draw alone has the
law `P x`, and the second has the law `P y`. This holds from equal states too, which `IsCoupling`
does not ask. The kernel can be a whole step, or only the random numbers behind one. -/
structure Couples (P : Kernel A B) (Q : Kernel (A × A) (B × B)) : Prop where
  /-- The first draw has the law of `P` from the first state. -/
  fst : ∀ x y, (Q (x, y)).map Prod.fst = P x
  /-- The second draw has the law of `P` from the second state. -/
  snd : ∀ x y, (Q (x, y)).map Prod.snd = P y

/-- `Q` keeps equal states equal: from `(x, x)`, both draws are the same with probability one. -/
def Faithful (Q : Kernel (A × A) (B × B)) : Prop :=
  ∀ x, ∀ᵐ p ∂Q (x, x), p.1 = p.2

/-- A coupling that holds from every pair is what the engine needs. -/
theorem Couples.isCoupling {P : Kernel A A} {Q : Kernel (A × A) (A × A)} (h : Couples P Q) :
    IsCoupling P Q :=
  ⟨fun x y _ => h.fst x y, fun x y _ => h.snd x y⟩

theorem Couples.isMarkovKernel {P : Kernel A B} [IsMarkovKernel P] {Q : Kernel (A × A) (B × B)}
    (h : Couples P Q) : IsMarkovKernel Q := by
  refine ⟨fun p => ⟨?_⟩⟩
  rw [← measure_univ (μ := P p.1), ← h.fst p.1 p.2, Measure.map_apply measurable_fst .univ,
    preimage_univ]

theorem Couples.map_fst {P : Kernel A B} {Q : Kernel (A × A) (B × B)} (h : Couples P Q) :
    Q.map Prod.fst = P.comap Prod.fst measurable_fst := by
  ext1 p
  rw [Kernel.map_apply _ measurable_fst, Kernel.comap_apply, h.fst p.1 p.2]

theorem Couples.map_snd {P : Kernel A B} {Q : Kernel (A × A) (B × B)} (h : Couples P Q) :
    Q.map Prod.snd = P.comap Prod.snd measurable_snd := by
  ext1 p
  rw [Kernel.map_apply _ measurable_snd, Kernel.comap_apply, h.snd p.1 p.2]

/-- Two coupled steps in turn couple the two steps in turn, as in a sweep over blocks. -/
theorem Couples.comp {P : Kernel A B} {R : Kernel B C} {K : Kernel (A × A) (B × B)}
    {Q : Kernel (B × B) (C × C)} (hR : Couples R Q) (hP : Couples P K) :
    Couples (R ∘ₖ P) (Q ∘ₖ K) where
  fst x y := by
    rw [Kernel.comp_apply, Measure.map_comp _ _ measurable_fst, hR.map_fst, Kernel.comp_apply,
      ← hP.fst x y, Measure.bind_map (by fun_prop) (by fun_prop)]
    rfl
  snd x y := by
    rw [Kernel.comp_apply, Measure.map_comp _ _ measurable_snd, hR.map_snd, Kernel.comp_apply,
      ← hP.snd x y, Measure.bind_map (by fun_prop) (by fun_prop)]
    rfl

theorem Faithful.comp [MeasurableEq C] {K : Kernel (A × A) (B × B)}
    {Q : Kernel (B × B) (C × C)} (hQ : Faithful Q) (hK : Faithful K) : Faithful (Q ∘ₖ K) := by
  intro x
  rw [Kernel.comp_apply]
  refine Measure.ae_comp_of_ae_ae measurableSet_diagonal ?_
  filter_upwards [hK x] with p hp
  obtain ⟨a, b⟩ := p
  obtain rfl : a = b := hp
  exact hQ a

open Classical in
/-- A coupled step can choose between two couplings by a rule that reads both states, as the
two-scale coupling does with their distance. -/
theorem Couples.piecewise {P : Kernel A B} {Q Q' : Kernel (A × A) (B × B)} {s : Set (A × A)}
    (hs : MeasurableSet s) (h : Couples P Q) (h' : Couples P Q') :
    Couples P (Kernel.piecewise hs Q Q') where
  fst x y := by rw [Kernel.piecewise_apply]; split_ifs <;> simp only [h.fst, h'.fst]
  snd x y := by rw [Kernel.piecewise_apply]; split_ifs <;> simp only [h.snd, h'.snd]

open Classical in
theorem Faithful.piecewise {Q Q' : Kernel (A × A) (B × B)} {s : Set (A × A)}
    (hs : MeasurableSet s) (h : Faithful Q) (h' : Faithful Q') :
    Faithful (Kernel.piecewise hs Q Q') := by
  intro x
  rw [Kernel.piecewise_apply]
  split_ifs
  exacts [h x, h' x]

open Classical in
/-- Use one draw of `P` for both chains when the states are equal, and `Q` when they differ. -/
noncomputable def oneDrawIfEqual [MeasurableEq A] (P : Kernel A B)
    (Q : Kernel (A × A) (B × B)) : Kernel (A × A) (B × B) :=
  Kernel.piecewise (measurableSet_diagonal (α := A))
    ((P.map fun x => (x, x)).comap Prod.fst measurable_fst) Q

open Classical in
theorem oneDrawIfEqual_self [MeasurableEq A] (P : Kernel A B) (Q : Kernel (A × A) (B × B)) (x : A) :
    oneDrawIfEqual P Q (x, x) = (P x).map fun y => (y, y) := by
  rw [oneDrawIfEqual, Kernel.piecewise_apply, ite_eq_left (by simp), Kernel.comap_apply,
    Kernel.map_apply _ (by fun_prop)]

open Classical in
theorem oneDrawIfEqual_of_ne [MeasurableEq A] (P : Kernel A B) (Q : Kernel (A × A) (B × B))
    {x y : A} (h : x ≠ y) : oneDrawIfEqual P Q (x, y) = Q (x, y) := by
  rw [oneDrawIfEqual, Kernel.piecewise_apply, ite_eq_right (by simpa using h)]

/-- A coupling that holds from different states becomes one from every pair, when equal states use
one draw for both chains. -/
theorem couples_oneDrawIfEqual [MeasurableEq A] {P : Kernel A B} {Q : Kernel (A × A) (B × B)}
    (h₁ : ∀ x y, x ≠ y → (Q (x, y)).map Prod.fst = P x)
    (h₂ : ∀ x y, x ≠ y → (Q (x, y)).map Prod.snd = P y) : Couples P (oneDrawIfEqual P Q) := by
  constructor <;> intro x y <;> obtain rfl | h := eq_or_ne x y
  · simp (disch := fun_prop) [oneDrawIfEqual_self, Measure.map_map, Function.comp_def]
  · rw [oneDrawIfEqual_of_ne P Q h, h₁ x y h]
  · simp (disch := fun_prop) [oneDrawIfEqual_self, Measure.map_map, Function.comp_def]
  · rw [oneDrawIfEqual_of_ne P Q h, h₂ x y h]

/-- With one draw for both chains from equal states, equal states stay equal. -/
theorem faithful_oneDrawIfEqual [MeasurableEq A] [MeasurableEq B] (P : Kernel A B)
    (Q : Kernel (A × A) (B × B)) : Faithful (oneDrawIfEqual P Q) := by
  intro x
  rw [oneDrawIfEqual_self, ae_map_iff (by fun_prop) measurableSet_diagonal]
  exact ae_of_all _ fun _ => rfl

theorem Couples.comap {R : Type*} [MeasurableSpace R] {P : Kernel A B}
    {Q : Kernel (A × A) (B × B)} (h : Couples P Q) {f : R → A} (hf : Measurable f) :
    Couples (P.comap f hf) (Q.comap (Prod.map f f) (hf.prodMap hf)) :=
  ⟨fun x y => h.fst (f x) (f y), fun x y => h.snd (f x) (f y)⟩

theorem Faithful.comap {R : Type*} [MeasurableSpace R] {Q : Kernel (A × A) (B × B)}
    (h : Faithful Q) {f : R → A} (hf : Measurable f) :
    Faithful (Q.comap (Prod.map f f) (hf.prodMap hf)) :=
  fun x => h (f x)

/-! ### Moves driven by random numbers -/

/-- Draw `n` from `κ x` and go to `F (x, n)`. -/
noncomputable def moved (κ : Kernel A N) (F : A × N → B) : Kernel A B :=
  (Kernel.id ×ₖ κ).map F

theorem moved_apply (κ : Kernel A N) [IsSFiniteKernel κ] {F : A × N → B} (hF : Measurable F)
    (x : A) : moved κ F x = (κ x).map fun n => F (x, n) := by
  rw [moved, Kernel.map_apply _ hF, Kernel.prod_apply, Kernel.id_apply, Measure.dirac_prod,
    Measure.map_map hF (by fun_prop)]
  rfl

instance (κ : Kernel A N) (F : A × N → B) : IsSFiniteKernel (moved κ F) := by
  unfold moved; infer_instance

theorem isMarkovKernel_moved (κ : Kernel A N) [IsMarkovKernel κ] {F : A × N → B}
    (hF : Measurable F) : IsMarkovKernel (moved κ F) := Kernel.IsMarkovKernel.map _ hF

/-- Run the two chains by the same map, each on its own random numbers of a coupled pair. -/
def both (F : A × N → B) (p : (A × A) × (N × N)) : B × B :=
  (F (p.1.1, p.2.1), F (p.1.2, p.2.2))

@[fun_prop]
theorem measurable_both {F : A × N → B} (hF : Measurable F) : Measurable (both F) := by
  unfold both; fun_prop

/-- When the random numbers of the two chains are coupled, so are their moves. -/
theorem Couples.moved {κ : Kernel A N} [IsSFiniteKernel κ] {Γ : Kernel (A × A) (N × N)}
    [IsSFiniteKernel Γ] (h : Couples κ Γ) {F : A × N → B} (hF : Measurable F) :
    Couples (moved κ F) (moved Γ (both F)) := by
  constructor <;> intro x y <;>
    rw [moved_apply _ (measurable_both hF), moved_apply _ hF,
      Measure.map_map (by fun_prop) (by fun_prop)]
  · rw [← h.fst x y, Measure.map_map (by fun_prop) (by fun_prop)]; rfl
  · rw [← h.snd x y, Measure.map_map (by fun_prop) (by fun_prop)]; rfl

theorem Faithful.moved [MeasurableEq B] {Γ : Kernel (A × A) (N × N)} [IsSFiniteKernel Γ]
    (h : Faithful Γ) {F : A × N → B} (hF : Measurable F) : Faithful (moved Γ (both F)) := by
  intro x
  rw [moved_apply _ (measurable_both hF), ae_map_iff (by fun_prop) measurableSet_diagonal]
  filter_upwards [h x] with p hp
  simp [both, hp]

/-- Common random numbers: both chains use the same draw of `ν`. -/
noncomputable def common (A : Type*) [MeasurableSpace A] (ν : Measure N) :
    Kernel (A × A) (N × N) :=
  Kernel.const _ (ν.map fun n => (n, n))

instance (ν : Measure N) [SFinite ν] : IsSFiniteKernel (common A ν) := by
  unfold common; infer_instance

/-- Common random numbers couple the random numbers of the two chains, and keep them equal. -/
theorem couples_common (ν : Measure N) : Couples (Kernel.const A ν) (common A ν) where
  fst x y := by simp (disch := fun_prop) [common, Measure.map_map, Function.comp_def]
  snd x y := by simp (disch := fun_prop) [common, Measure.map_map, Function.comp_def]

theorem faithful_common [MeasurableEq N] (ν : Measure N) : Faithful (common A ν) := by
  intro x
  rw [common, Kernel.const_apply, ae_map_iff (by fun_prop) measurableSet_diagonal]
  exact ae_of_all _ fun _ => rfl

end Telescopic
