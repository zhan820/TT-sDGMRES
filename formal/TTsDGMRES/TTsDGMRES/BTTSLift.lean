import TTsDGMRES.BTTSOrder
import TTsDGMRES.BTTSRadial
import TTsDGMRES.BTTSGamma

/-! Construct the comparison law by pushing the scalar core times an
independent mean-one multiplier forward to ℝ. -/
noncomputable section
open MeasureTheory
namespace TTsDGMRES.BTTS
variable {Ω Λ : Type*} [MeasurableSpace Ω] [MeasurableSpace Λ]
    {μ : Measure Ω} {ν : Measure Λ} {X : Ω → ℝ} {W : Λ → ℝ}

structure Major (μ : Measure Ω) (X : Ω → ℝ) (ξ : Measure ℝ) (m : ℕ → ℝ) : Prop where
  prob : IsProbabilityMeasure ξ
  mild : Mild ξ id
  raw : ∀ n, (∫ t, t^n ∂ξ) = m n
  order : Below μ X ξ id

lemma major_map [IsProbabilityMeasure ν] {m : ℕ → ℝ} (hw : Mild ν W)
    (hm : ∀ n, (∫ z, W z^n ∂ν) = m n) (hb : Below μ X ν W) :
    Major μ X (ν.map W) m := by
  refine ⟨Measure.isProbabilityMeasure_map hw.meas.aemeasurable,hw.push,?_,?_⟩
  · intro n
    rw [integral_map hw.meas.aemeasurable (by fun_prop)]
    exact hm n
  · intro k a b
    change _ ≤ ∫ t, test k a b t ∂ν.map W
    rw [integral_map hw.meas.aemeasurable (by unfold test; fun_prop)]
    exact hb k a b

variable [IsProbabilityMeasure μ] {d r : ℕ} {A : Ω → Form d}

lemma Core.mild_energy (C : Core μ A r) (x : Vec d) :
    Mild μ (fun w => energy r (A w) x) :=
  Mild.scale (X := fun w => quad (A w) x)
    ⟨(quad_measurable x).comp C.meas,C.finite_moment x⟩ _

lemma lift_order [IsProbabilityMeasure ν] (hx : Mild μ X)
    (hw : Mild ν W) (h1 : (∫ z, W z ∂ν) = 1) :
    Below μ X (μ.prod ν) (fun p => X p.1 * W p.2) := by
  intro k a b
  have gi := (hx.product hw).test_int k a b
  rw [integral_prod _ gi]
  refine integral_mono (hx.test_int k a b) gi.integral_prod_left (fun w => ?_)
  have e := affine_jensen hw k (a*X w) b
  rw [h1] at e
  simpa only [test,mul_one,mul_assoc] using e

theorem Core.major (C : Core μ A r) :
    ∃ ξ, Major μ (beta A r ⟨0,C.hd⟩) ξ (rising (2/r)) := by
  have ha : 0 < (d:ℝ)/2 := half_pos (by exact_mod_cast C.hd)
  letI := multiplier_probability ha
  have hw : Mild (multiplier ((d:ℝ)/2)) id := ⟨measurable_id,multiplier_integrable ha⟩
  have hx : Mild μ (beta A r ⟨0,C.hd⟩) := C.mild_energy _
  refine ⟨_,major_map (hx.product hw) ?_ (lift_order hx hw (multiplier_mean ha))⟩
  intro n
  simp only [id_eq,mul_pow]
  rw [integral_prod_mul (f := fun w => beta A r ⟨0,C.hd⟩ w ^ n) (g := fun z : ℝ => z ^ n),
      multiplier_moment ha,show 1/((d:ℝ)/2) = 2/(d:ℝ) by ring]
  exact C.beta_lift n

end TTsDGMRES.BTTS
