import Telescopic.Estimator.Run
import Mathlib.Probability.Kernel.IonescuTulcea.Traj

/-!
# Replicates exist

The theorems about replicates start from a sequence of random pairs whose steps have the laws of
the engine's iterations. This file constructs such a sequence for every initial distribution, every
kernel and every coupling, by the Ionescu-Tulcea theorem.
-/

namespace Telescopic

open MeasureTheory ProbabilityTheory Set

variable {E : Type*} [MeasurableSpace E] [MeasurableEq E]

/-- **Replicates exist** for every initial distribution, every kernel and every coupling. One of
them is the infinite run of the engine: `X 0` and `Y 0` are independent draws from `π₀`, and given
all states up to time `t`, the next pair is drawn by one iteration from the pair at time `t`. -/
theorem exists_isReplicate (P : Kernel E E) (Q : Kernel (E × E) (E × E)) (π₀ : Measure E) (L : ℕ)
    [IsMarkovKernel P] [IsMarkovKernel Q] [IsProbabilityMeasure π₀] :
    ∃ μ : Measure (ℕ → E × E), IsReplicate P Q π₀ L μ (fun t ω => ω t) ∧
      μ.map (fun ω => ω 0) = π₀.prod π₀ ∧
      ∀ t, μ.map (fun ω => (Preorder.frestrictLe (π := fun _ => E × E) t ω, ω (t + 1))) =
        μ.map (Preorder.frestrictLe t) ⊗ₘ
          (laneStep P Q L t).comap (fun x => x ⟨t, Finset.mem_Iic.2 le_rfl⟩) (by fun_prop) := by
  let κ : (n : ℕ) → Kernel ((i : Finset.Iic n) → E × E) (E × E) := fun n =>
    (laneStep P Q L n).comap (fun x => x ⟨n, Finset.mem_Iic.2 le_rfl⟩) (by fun_prop)
  let μ : Measure (ℕ → E × E) := Kernel.trajMeasure (X := fun _ => E × E) (π₀.prod π₀) κ
  have h0 : μ.map (fun ω => ω 0) = π₀.prod π₀ := by
    have h1 : (fun ω : ℕ → E × E => ω 0) =
        (MeasurableEquiv.piUnique fun _ : Finset.Iic 0 => E × E) ∘ Preorder.frestrictLe 0 := rfl
    rw [h1, ← Measure.map_map (MeasurableEquiv.measurable _) (by fun_prop)]
    simp only [μ, Kernel.trajMeasure]
    rw [Measure.map_comp _ _ (by fun_prop), Kernel.traj_map_frestrictLe, Kernel.partialTraj_self,
      Measure.id_comp,
      Measure.map_map (MeasurableEquiv.measurable _) (MeasurableEquiv.measurable _),
      MeasurableEquiv.self_comp_symm, Measure.map_id]
  refine ⟨μ, ⟨fun t => measurable_pi_apply t, ?_, ?_, fun t => ?_⟩, h0, fun t =>
    (Kernel.map_frestrictLe_trajMeasure_compProd_eq_map_trajMeasure
      (X := fun _ => E × E) (μ₀ := π₀.prod π₀) (κ := κ) (a := t)).symm⟩
  · have : μ.map (fun ω => (ω 0).1) = (μ.map fun ω => ω 0).map Prod.fst :=
      (Measure.map_map measurable_fst (by fun_prop)).symm
    rw [this, h0, Measure.map_fst_prod]; simp
  · have : μ.map (fun ω => (ω 0).2) = (μ.map fun ω => ω 0).map Prod.snd :=
      (Measure.map_map measurable_snd (by fun_prop)).symm
    rw [this, h0, Measure.map_snd_prod]; simp
  · have h := Kernel.map_frestrictLe_trajMeasure_compProd_eq_map_trajMeasure
      (X := fun _ => E × E) (μ₀ := π₀.prod π₀) (κ := κ) (a := t)
    let f : ((i : Finset.Iic t) → E × E) → E × E := fun x => x ⟨t, Finset.mem_Iic.2 le_rfl⟩
    have hf : Measurable f := by fun_prop
    have h1 : μ.map (fun ω => (ω t, ω (t + 1))) =
        (μ.map fun ω => (Preorder.frestrictLe t ω, ω (t + 1))).map (Prod.map f id) := by
      rw [Measure.map_map (by fun_prop) (by fun_prop)]
      rfl
    have h2 : μ.map (fun ω => ω t) = (μ.map (Preorder.frestrictLe t)).map f := by
      rw [Measure.map_map hf (by fun_prop)]
      rfl
    rw [h1, ← h, h2]
    ext s hs
    rw [Measure.map_apply (by fun_prop) hs, Measure.compProd_apply (by measurability),
      Measure.compProd_apply hs, lintegral_map (Kernel.measurable_kernel_prodMk_left hs) hf]
    rfl

end Telescopic
