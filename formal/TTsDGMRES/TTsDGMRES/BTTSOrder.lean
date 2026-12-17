import TTsDGMRES.BTTSBlock

/-! Testing with shifted even powers is closed under affine changes of
one argument. It suffices for products and sums with independent factors. -/
noncomputable section
open MeasureTheory ProbabilityTheory Filter
namespace TTsDGMRES.BTTS
variable {Ω Λ : Type*} [MeasurableSpace Ω] [MeasurableSpace Λ]
    {μ : Measure Ω} {ν : Measure Λ} {X Y : Ω → ℝ} {W : Λ → ℝ}

structure Mild (μ : Measure Ω) (X : Ω → ℝ) : Prop where
  meas : Measurable X
  moments : ∀ n : ℕ, Integrable (fun w => X w ^ n) μ

def test (k : ℕ) (a b x : ℝ) := (a*x+b)^(2*k)

def Below (μ : Measure Ω) (X : Ω → ℝ) (ν : Measure Λ) (W : Λ → ℝ) :=
  ∀ (k : ℕ) (a b : ℝ), (∫ w, test k a b (X w) ∂μ) ≤ ∫ z, test k a b (W z) ∂ν

lemma Mild.int (hx : Mild μ X) : Integrable X μ := by simpa using hx.moments 1

lemma Mild.add (hx : Mild μ X) (hy : Mild μ Y) : Mild μ (fun w => X w + Y w) := by
  refine ⟨hx.meas.add hy.meas, fun n => ?_⟩
  refine (((hx.moments n).norm.add (hy.moments n).norm).const_mul ((2:ℝ)^n)).mono'
    (((hx.meas.add hy.meas).pow_const n).aestronglyMeasurable) (Eventually.of_forall fun w => ?_)
  simp only [Pi.add_apply,norm_pow]
  rcases le_total ‖X w‖ ‖Y w‖ with h|h
  · have ht : ‖X w + Y w‖ ≤ 2*‖Y w‖ := (norm_add_le _ _).trans (by linarith)
    refine (pow_le_pow_left₀ (norm_nonneg _) ht n).trans ?_
    rw [mul_pow]; gcongr; exact le_add_of_nonneg_left (by positivity)
  · have ht : ‖X w + Y w‖ ≤ 2*‖X w‖ := (norm_add_le _ _).trans (by linarith)
    refine (pow_le_pow_left₀ (norm_nonneg _) ht n).trans ?_
    rw [mul_pow]; gcongr; exact le_add_of_nonneg_right (by positivity)

lemma Mild.scale (hx : Mild μ X) (a : ℝ) : Mild μ (fun w => a*X w) := by
  refine ⟨measurable_const.mul hx.meas,fun n => ?_⟩
  simp only [mul_pow]; exact (hx.moments n).const_mul _

lemma Mild.product (hx : Mild μ X) (hw : Mild ν W) :
    Mild (μ.prod ν) (fun z => X z.1 * W z.2) := by
  refine ⟨(hx.meas.comp measurable_fst).mul (hw.meas.comp measurable_snd),fun n => ?_⟩
  simp only [mul_pow]
  exact (hx.moments n).mul_prod (hw.moments n)

lemma Mild.sum_pair (hx : Mild μ X) (hw : Mild ν W)
    [IsProbabilityMeasure μ] [IsProbabilityMeasure ν] :
    Mild (μ.prod ν) (fun z => X z.1 + W z.2) :=
  Mild.add (X := fun z : Ω × Λ => X z.1) (Y := fun z => W z.2)
    ⟨hx.meas.comp measurable_fst,fun n => (hx.moments n).comp_fst ν⟩
    ⟨hw.meas.comp measurable_snd,fun n => (hw.moments n).comp_snd μ⟩

lemma Mild.push (hx : Mild μ X) : Mild (μ.map X) id := by
  refine ⟨measurable_id,fun n => ?_⟩
  rw [integrable_map_measure (by fun_prop) hx.meas.aemeasurable]
  exact hx.moments n

variable [IsProbabilityMeasure μ]

lemma constant_mild (m : ℝ) : Mild μ (fun _ => m) :=
  ⟨measurable_const,fun _ => integrable_const _⟩

lemma Mild.test_int (hx : Mild μ X) (k : ℕ) (a b : ℝ) :
    Integrable (fun w => test k a b (X w)) μ :=
  ((hx.scale a).add (constant_mild b)).moments (2*k)

def slope (k : ℕ) (x : ℝ) := (2*k:ℕ) * x^(2*k) / x

lemma tangent (k : ℕ) (x y : ℝ) :
    x^(2*k) + slope k x * (y-x) ≤ y^(2*k) := by
  by_cases hx : x = 0
  · subst x
    cases k with
    | zero => simp [slope]
    | succ m =>
      simp only [slope,div_zero,zero_mul,add_zero,zero_pow (by omega : 2*(m+1) ≠ 0)]
      rw [pow_mul]
      positivity
  have h : 1 + (2*k:ℕ) * (y/x - 1) ≤ (y/x)^(2*k) := by
    have e := one_add_mul_sub_le_pow (show -1 ≤ |y/x| by linarith [abs_nonneg (y/x)]) (2*k)
    rw [pow_mul,sq_abs,← pow_mul] at e
    exact le_trans (by gcongr; exact le_abs_self _) e
  have ht := mul_le_mul_of_nonneg_left h (show 0 ≤ x^(2*k) by rw [pow_mul]; positivity)
  rw [div_pow, mul_div_cancel₀ _ (pow_ne_zero _ hx)] at ht
  refine le_trans (le_of_eq ?_) ht
  unfold slope
  field_simp

lemma affine_jensen (hx : Mild μ X) (k : ℕ) (a b : ℝ) :
    test k a b (∫ w, X w ∂μ) ≤ ∫ w, test k a b (X w) ∂μ := by
  let t := a*(∫ w, X w ∂μ)+b
  have hu : Integrable (fun w => (a * X w + b) - t) μ :=
    ((hx.int.const_mul a).add (integrable_const b)).sub (integrable_const t)
  have he : (∫ w, ((a * X w + b) - t) ∂μ) = 0 := by
    have hi : Integrable (fun w => a * X w + b) μ :=
      (hx.int.const_mul a).add (integrable_const b)
    rw [integral_sub hi (integrable_const t), integral_add (hx.int.const_mul a)
      (integrable_const b), integral_const_mul]
    simp [t]
  have h := integral_mono ((integrable_const (t^(2*k))).add (hu.const_mul (slope k t)))
    (hx.test_int k a b) (fun w => tangent k t _)
  simp only [Pi.add_apply] at h
  rw [integral_add (integrable_const _) (hu.const_mul _), integral_const_mul,he] at h
  simpa [test,t] using h

end TTsDGMRES.BTTS
