import TTsDGMRES.BTTSDominate
import TTsDGMRES.BTTSTail
import TTsDGMRES.BTTSTheorem

/-! Theorem 3.1, high-moment alternative. No scalar moment, net-size or
failure-probability assumption is required of any block. -/
noncomputable section
open MeasureTheory ProbabilityTheory
namespace TTsDGMRES.BTTS
variable {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]
variable {q P R k : ℕ} {L : Shape}

/-- A comparison law for each block is realized on a common product space. -/
theorem stacked_even {U : Fin P → Ω → ℝ} (hp : 0 < P) (hR : 0 < R)
    (cap : capped R L) (hh : 0 < cuts L) (hs : ∀ i, Sweep μ 1 L (U i))
    (iu : iIndepFun U μ) (hk : 1 ≤ k)
    (hr : 2 * (cuts L:ℝ) * (2*(k:ℝ)-1) ≤ R) :
    Integrable (fun w => ((stacked U w - 1)^2)^k) μ ∧
    (∫ w, ((stacked U w - 1)^2)^k ∂μ) ≤
      (2 * Real.exp 1 * cuts L * (2*k-1) / ((P:ℝ)*R))^k := by
  choose ν hv using fun i => (hs i).dominate cap
  letI : ∀ i, IsProbabilityMeasure (ν i) := fun i => (hv i).prob
  let V (i : Fin P) (v : Fin P → ℝ) := v i
  have iv : iIndepFun V (Measure.pi ν) :=
    iIndepFun_pi (μ := ν) (X := fun _ => (id : ℝ → ℝ))
      (fun _ => measurable_id.aemeasurable)
  have ev (i : Fin P) : MeasurePreserving (V i) (Measure.pi ν) (ν i) :=
    measurePreserving_eval ν i
  have vm (i : Fin P) : Mild (Measure.pi ν) (V i) := by
    refine ⟨(ev i).measurable, fun n => ?_⟩
    have e := (hv i).mild.moments n
    rw [← (ev i).map_eq,integrable_map_measure (by fun_prop) (ev i).measurable.aemeasurable] at e
    exact e
  have ord (i : Fin P) : Below μ (U i) (Measure.pi ν) (V i) := by
    intro j a b
    have hm : Measurable (test j a b) := by unfold test; fun_prop
    rw [← integral_map (ev i).measurable.aemeasurable hm.aestronglyMeasurable,(ev i).map_eq]
    exact (hv i).order j a b
  have raw (i : Fin P) (n : ℕ) :
      (∫ v, V i v ^ n ∂Measure.pi ν) = rising (2/R) n ^ cuts L := by
    have hm : Measurable (fun t : ℝ => t^n) := by fun_prop
    rw [← integral_map (ev i).measurable.aemeasurable hm.aestronglyMeasurable,(ev i).map_eq,
      (hv i).raw,one_pow,one_mul]
  obtain ⟨hint,e⟩ := stack_order (fun i => (hs i).mild) vm iu iv ord k
  refine ⟨hint,e.trans ?_⟩
  rw [comparison_exact hp iv (fun i => (vm i).meas) (by exact_mod_cast hR : 0 < (R:ℝ)) raw k]
  exact count_bound hp hk hh hr

theorem gaussian_eq37b (T : Fin P → Ω → Rows R q)
    (hp : 0 < P) (hR : 0 < R) (hq : 0 < q)
    (paths : ∀ x b, GaussianSweep μ (mass x) L (blockEnergy T x b))
    (ind : iIndepFun T μ) (cap : capped R L) (hh : 0 < cuts L)
    {δ η : ℝ} (hd : 0 < δ) (he : 0 < η)
    (hk : 1 ≤ k) (ho : q * Real.log 9 + Real.log (1/η) ≤ k)
    (hr : 2 * (cuts L:ℝ) * (2*(k:ℝ)-1) ≤ R)
    (hs : 8 * (Real.exp 1)^2 * cuts L * (2*k-1) / δ^2 ≤ (P:ℝ)*R) :
    1 - η ≤ μ.real {w | isometry T δ w} := by
  refine net_embedding T hp hR hq hd he hk ho hs ?_
  intro x hx
  have hm : Measurable (fun M : Rows R q => mass (act M x)) := by
    unfold mass act; fun_prop
  refine stacked_even hp hR cap hh (fun b => ?_)
    (ind.comp (fun _ M => mass (act M x)) (fun _ => hm)) hk hr
  rw [← hx]
  exact (paths x b).toSweep

end TTsDGMRES.BTTS
