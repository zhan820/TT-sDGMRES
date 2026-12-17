import TTsDGMRES.BTTSCore
import Mathlib.Probability.Independence.Integration

/-! Jensen for the reshaped input. All columns see the *same* core.
Independence is used only between the fresh core and the input matrix. -/
noncomputable section
open MeasureTheory ProbabilityTheory Filter
namespace TTsDGMRES.BTTS
variable {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]
variable {d r n : ℕ} {A : Ω → Form d}

def total (X : Rows n d) : ℝ := ∑ j, mass (X j)
def step (r : ℕ) (X : Rows n d) (H : Form d) : ℝ := ∑ j, energy r H (X j)

lemma energy_zero (H : Form d) (r : ℕ) {x : Vec d} (hx : mass x = 0) :
    energy r H x = 0 := by
  have he (i : Fin d) : x i = 0 := by
    have hi := Finset.single_le_sum (f := fun i => (x i)^2)
      (fun i _ => sq_nonneg _) (Finset.mem_univ i)
    unfold mass at hx
    nlinarith
  simp [energy,quad,he]

theorem weighted_square (X : Rows n d) (H : Form d) (r : ℕ) :
    step r X H ^ 2 ≤ total X * ∑ j, (energy r H (X j))^2 / mass (X j) := by
  have hh := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ
    (fun j => Real.sqrt (mass (X j))) (fun j => energy r H (X j) / Real.sqrt (mass (X j)))
  have e (j : Fin n) : Real.sqrt (mass (X j)) *
      (energy r H (X j) / Real.sqrt (mass (X j))) = energy r H (X j) := by
    rcases (mass_nonneg (X j)).eq_or_lt with hz|hp
    · rw [energy_zero H r hz.symm, zero_div, mul_zero]
    · exact mul_div_cancel₀ _ (Real.sqrt_pos.mpr hp).ne'
  simp only [e, div_pow, Real.sq_sqrt (mass_nonneg _)] at hh
  exact hh

lemma Core.integrable_energy (C : Core μ A r) (x : Vec d) :
    Integrable (fun w => energy r (A w) x) μ :=
  (C.int_quad x).const_mul _

lemma Core.int_energy_sq (C : Core μ A r) (x : Vec d) :
    Integrable (fun w => energy r (A w) x ^ 2) μ := by
  simp only [energy,mul_pow]
  exact (C.finite_moment x 2).const_mul _

theorem Core.step_mean (C : Core μ A r) (X : Rows n d) :
    (∫ w, step r X (A w) ∂μ) = total X := by
  unfold step total
  rw [sum_int (fun j => C.integrable_energy (X j))]
  simp only [C.first]

theorem Core.step_second (C : Core μ A r) (X : Rows n d) :
    (∫ w, step r X (A w) ^ 2 ∂μ) ≤ factor d r * total X ^ 2 := by
  have hi (j : Fin n) := (C.int_energy_sq (X j)).div_const (mass (X j))
  have H := (int_sum hi).const_mul (total X)
  have Hmeas : Measurable (fun w => step r X (A w) ^ 2) := by
    have ha := C.meas
    unfold step energy quad
    fun_prop
  have hs : Integrable (fun w => step r X (A w) ^ 2) μ :=
    H.mono' Hmeas.aestronglyMeasurable (Eventually.of_forall fun w => by
      rw [Real.norm_eq_abs,abs_of_nonneg (sq_nonneg _)]
      exact weighted_square X (A w) r)
  refine (integral_mono hs H (fun w => weighted_square X (A w) r)).trans ?_
  rw [integral_const_mul, sum_int hi]
  have ee (j : Fin n) :
      (∫ w, energy r (A w) (X j) ^ 2 / mass (X j) ∂μ) =
        factor d r * mass (X j) := by
    rw [integral_div, C.second]
    by_cases hm : mass (X j) = 0
    · simp [hm]
    · field_simp
  simp only [ee, ← Finset.mul_sum,total]
  exact le_of_eq (by ring)

/-- Decouple the two inputs of a nonlinear map using their actual joint law. -/
lemma decouple {E F : Type*} [MeasurableSpace E] [MeasurableSpace F]
    {X : Ω → E} {Y : Ω → F} (hx : Measurable X) (hy : Measurable Y)
    (hxy : IndepFun X Y μ) {f : E × F → ℝ} (hf : Measurable f)
    (hi : Integrable (fun w => f (X w,Y w)) μ) :
    Integrable (fun w => ∫ u, f (X w,Y u) ∂μ) μ ∧
    (∫ w, f (X w,Y w) ∂μ) = ∫ w, ∫ u, f (X w,Y u) ∂μ ∂μ := by
  have hj := hx.prodMk hy
  have hs := hx.prodMap hy
  have h := (indepFun_iff_map_prod_eq_prod_map_map hx.aemeasurable hy.aemeasurable).mp hxy
  rw [Measure.map_prod_map _ _ hx hy] at h
  have hp : Integrable (f ∘ Prod.map X Y) (μ.prod μ) := by
    rw [← integrable_map_measure hf.aestronglyMeasurable hs.aemeasurable,← h,
      integrable_map_measure hf.aestronglyMeasurable hj.aemeasurable]
    exact hi
  refine ⟨hp.integral_prod_left,?_⟩
  rw [← integral_map hj.aemeasurable (f := f) hf.aestronglyMeasurable,h,
    integral_map hs.aemeasurable hf.aestronglyMeasurable]
  exact integral_prod _ hp

lemma step_meas (r : ℕ) : Measurable (fun p : Rows n d × Form d => step r p.1 p.2) := by
  unfold step energy quad
  fun_prop

omit [IsProbabilityMeasure μ] in
lemma Core.bound (C : Core μ A r) (X : Rows n d) (w : Ω) :
    |step r X (A w)| ≤ d * total X := by
  obtain ⟨Q,h,e⟩ := C.frame w
  rw [e]
  unfold total step
  rw [Finset.mul_sum]
  refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun j _ => ?_)
  rw [energy,abs_mul,abs_of_nonneg (by positivity : 0 ≤ (d:ℝ)/r)]
  refine (mul_le_mul_of_nonneg_left (gram_bound h _) (by positivity : 0 ≤ (d:ℝ)/r)).trans ?_
  have hr : 0 < (r:ℝ) := by exact_mod_cast C.hr
  exact le_of_eq (by field_simp)

lemma fresh_step {E F : Type*} [MeasurableSpace E] [MeasurableSpace F]
    {X : Ω → E} {A' : Ω → F} (hx : Measurable X) (ha : Measurable A')
    (ind : IndepFun X A' μ) (f : E × F → ℝ) (t : E → ℝ) (c k : ℝ)
    (mf : Measurable f) (hb : ∀ x w, |f (x,A' w)| ≤ c * t x)
    (hm1 : ∀ x, (∫ w, f (x,A' w) ∂μ) = t x)
    (hm2 : ∀ x, (∫ w, f (x,A' w)^2 ∂μ) ≤ k * t x ^ 2)
    (h1 : Integrable (fun w => t (X w)) μ)
    (h2 : Integrable (fun w => t (X w)^2) μ) :
    Integrable (fun w => f (X w,A' w)) μ ∧
    Integrable (fun w => f (X w,A' w)^2) μ ∧
    (∫ w, f (X w,A' w) ∂μ) = (∫ w, t (X w) ∂μ) ∧
    (∫ w, f (X w,A' w)^2 ∂μ) ≤ k * ∫ w, t (X w)^2 ∂μ := by
  have hm : Measurable (fun w => f (X w,A' w)) := mf.comp (hx.prodMk ha)
  have i1 : Integrable (fun w => f (X w,A' w)) μ :=
    (h1.const_mul c).mono' hm.aestronglyMeasurable
      (Eventually.of_forall fun w => by rw [Real.norm_eq_abs]; exact hb _ _)
  have i2 : Integrable (fun w => f (X w,A' w)^2) μ := by
    refine (h2.const_mul (c^2)).mono' (hm.pow_const 2).aestronglyMeasurable
      (Eventually.of_forall fun w => ?_)
    rw [Real.norm_eq_abs,abs_pow,← mul_pow]
    exact pow_le_pow_left₀ (abs_nonneg _) (hb _ _) 2
  have t1 := decouple hx ha ind mf i1
  have t2 := decouple (f := fun p => f p ^ 2) hx ha ind (mf.pow_const 2) i2
  refine ⟨i1,i2,?_,?_⟩
  · simpa only [hm1] using t1.2
  · rw [t2.2,← integral_const_mul]
    exact integral_mono t2.1 (h2.const_mul _) fun w => hm2 (X w)

theorem Core.independent_step (C : Core μ A r) {X : Ω → Rows n d}
    (hx : Measurable X) (ha : IndepFun X A μ)
    (h1 : Integrable (fun w => total (X w)) μ)
    (h2 : Integrable (fun w => total (X w)^2) μ) :
    Integrable (fun w => step r (X w) (A w)) μ ∧
    Integrable (fun w => step r (X w) (A w)^2) μ ∧
    (∫ w, step r (X w) (A w) ∂μ) = (∫ w, total (X w) ∂μ) ∧
    (∫ w, step r (X w) (A w)^2 ∂μ) ≤ factor d r * ∫ w, total (X w)^2 ∂μ :=
  fresh_step hx C.meas ha (fun p => step r p.1 p.2) total d (factor d r)
    (step_meas (n := n) (d := d) r) C.bound C.step_mean C.step_second h1 h2

end TTsDGMRES.BTTS
