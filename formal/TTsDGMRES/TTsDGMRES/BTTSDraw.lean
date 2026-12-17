import TTsDGMRES.BTTSQR
import TTsDGMRES.BTTSTheorem
import Mathlib.Analysis.SpecialFunctions.Gaussian.FourierTransform
import Mathlib.MeasureTheory.Integral.Pi

/-! A normalized law for a full matrix and transport of a sweep to a
larger independent sample space. -/
noncomputable section
open MeasureTheory ProbabilityTheory Filter
open scoped ENNReal
namespace TTsDGMRES.BTTS

def normalization (r d : ℕ) : ℝ :=
  (((Real.pi / (1/2:ℝ)) ^ ((d:ℝ)/2)) ^ r)⁻¹

theorem standard_gauss (r d : ℕ) :
    IsProbabilityMeasure (gauss r d (normalization r d)) := by
  let ν := Measure.pi (fun _ : Fin r => (volume : Measure (Space d)))
  let f := fun z : Sample r d => normalization r d * Real.exp (-(∑ i, ‖z i‖^2)/2)
  have e (z : Sample r d) : Real.exp (-(∑ i, ‖z i‖^2)/2) =
      ∏ i, Real.exp (-(1/2:ℝ) * ‖z i‖^2) := by
    rw [← Real.exp_sum,← Finset.mul_sum]; congr 1; ring
  have he : (∫ z, f z ∂ν) = 1 := by
    simp only [f,ν,e,integral_const_mul]
    rw [integral_fintype_prod_eq_pow (fun x : Space d => Real.exp (-(1/2:ℝ) * ‖x‖^2)),
      GaussianFourier.integral_rexp_neg_mul_sq_norm (by norm_num : (0:ℝ) < 1/2)]
    simp only [Space,finrank_euclideanSpace,Fintype.card_fin,normalization]
    exact inv_mul_cancel₀ (by positivity)
  have hn : 0 ≤ᶠ[ae ν] f := Eventually.of_forall fun z => by
    change 0 ≤ normalization r d * _
    unfold normalization
    positivity
  have hm : Measurable f := by unfold f; fun_prop
  rw [integral_eq_lintegral_of_nonneg_ae hn hm.aestronglyMeasurable] at he
  constructor
  rw [gauss,withDensity_apply _ MeasurableSet.univ,Measure.restrict_univ]
  exact (ENNReal.toReal_eq_one_iff _).mp he

variable {Ω Λ : Type*} [MeasurableSpace Ω] [MeasurableSpace Λ]
    {μ : Measure Ω} {ν : Measure Λ} [IsProbabilityMeasure μ] [IsProbabilityMeasure ν]
    {L : Shape} {m : ℝ} {Y : Ω → ℝ}

omit [IsProbabilityMeasure μ] [IsProbabilityMeasure ν] in
lemma move_law {E : Type*} [MeasurableSpace E] {f : Λ → Ω} (hf : MeasurePreserving f ν μ)
    {X : Ω → E} (hx : Measurable X) : ν.map (X ∘ f) = μ.map X := by
  rw [← Measure.map_map hx hf.measurable,hf.map_eq]

theorem GaussianSweep.pull {f : Λ → Ω} (s : GaussianSweep μ m L Y)
    (hf : MeasurePreserving f ν μ) : GaussianSweep ν m L (Y ∘ f) := by
  induction s with
  | input eq => exact .input (fun w => eq (f w))
  | @next d n r Z Q c X L Y hd hr mz law qr mx ind _ eq ih =>
    refine GaussianSweep.next (Z := Z ∘ f) (X := X ∘ f) hd hr (mz.comp hf.measurable)
      ((move_law hf mz).trans law) qr (mx.comp hf.measurable) ?_ ih (fun w => eq (f w))
    rw [indepFun_iff_map_prod_eq_prod_map_map (mx.comp hf.measurable).aemeasurable
      (mz.comp hf.measurable).aemeasurable,move_law hf mx,move_law hf mz]
    exact (move_law hf (mx.prodMk mz)).trans
      ((indepFun_iff_map_prod_eq_prod_map_map mx.aemeasurable mz.aemeasurable).mp ind)

end TTsDGMRES.BTTS
