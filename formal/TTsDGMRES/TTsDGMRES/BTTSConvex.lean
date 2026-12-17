import TTsDGMRES.BTTSLift

/-! Jensen's inequality on the fibres of a single contraction, including
zero columns and a possibly zero reshaped input. -/
noncomputable section
open MeasureTheory ProbabilityTheory Filter
namespace TTsDGMRES.BTTS
variable {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]
variable {d n r : ℕ} {A : Ω → Form d}

lemma mix_test (k : ℕ) (a b : ℝ) (p u : Fin n → ℝ)
    (hp : ∀ j, 0 ≤ p j) (h1 : ∑ j, p j = 1) :
    test k a b (∑ j, p j * u j) ≤ ∑ j, p j * test k a b (u j) := by
  let t := a * (∑ j, p j * u j) + b
  have h (j : Fin n) : p j * t^(2*k) + (slope k t*a)*(p j*u j) +
      p j * (slope k t*(b-t)) ≤ p j * test k a b (u j) := by
    refine le_trans (le_of_eq ?_) (mul_le_mul_of_nonneg_left (tangent k t (a*u j+b)) (hp j))
    ring
  have e := Finset.sum_le_sum (s := Finset.univ) (fun j _ => h j)
  rw [Finset.sum_add_distrib,Finset.sum_add_distrib,← Finset.sum_mul,← Finset.mul_sum,
    ← Finset.sum_mul,h1] at e
  refine le_trans (le_of_eq ?_) e
  unfold test t
  ring

omit [IsProbabilityMeasure μ] in
lemma Core.mild_step (C : Core μ A r) {X : Ω → Rows n d} (hx : Measurable X)
    (hi : Mild μ (fun w => total (X w))) :
    Mild μ (fun w => step r (X w) (A w)) := by
  have hm : Measurable (fun w => step r (X w) (A w)) := by
    have ha := C.meas
    unfold step energy quad
    fun_prop
  refine ⟨hm,fun p => ((hi.moments p).const_mul ((d:ℝ)^p)).mono'
    (hm.pow_const p).aestronglyMeasurable (Eventually.of_forall fun w => ?_)⟩
  rw [Real.norm_eq_abs,abs_pow,← mul_pow]
  exact pow_le_pow_left₀ (abs_nonneg _) (C.bound (X w) w) p

theorem Sweep.mild {m : ℝ} {L : Shape} {Y : Ω → ℝ} (s : Sweep μ m L Y) :
    Mild μ Y := by
  induction s with
  | input eq =>
    rw [show _ = (fun _ : Ω => m) from funext eq]
    exact constant_mild _
  | next core mx _ _ eq ih =>
    rw [funext eq]
    exact core.mild_step mx ih

omit [IsProbabilityMeasure μ] in
lemma Core.one_fibre (C : Core μ A r) (x : Vec d) (M : ℝ)
    (k : ℕ) (a b : ℝ) (h : mass x ≠ 0) :
    (∫ w, test k a b (M / mass x * energy r (A w) x) ∂μ) =
    ∫ w, test k a b (M * beta A r ⟨0,C.hd⟩ w) ∂μ := by
  have h1 : Measurable (fun w => quad (A w) x) := (quad_measurable x).comp C.meas
  have h2 : Measurable (fun w => mass x * quad (A w) (axis ⟨0,C.hd⟩)) :=
    measurable_const.mul ((quad_measurable _).comp C.meas)
  have hf : Measurable (fun z : ℝ => test k a b (M / mass x * ((d:ℝ)/r * z))) := by
    unfold test; fun_prop
  unfold beta energy
  rw [← integral_map h1.aemeasurable hf.aestronglyMeasurable, C.rotate x,
      integral_map h2.aemeasurable hf.aestronglyMeasurable]
  congr 1
  funext w
  congr 1
  field_simp

theorem Core.fibre_test (C : Core μ A r) (X : Rows n d) (k : ℕ) (a b : ℝ) :
    (∫ w, test k a b (step r X (A w)) ∂μ) ≤
      ∫ w, test k a b (total X * beta A r ⟨0,C.hd⟩ w) ∂μ := by
  have hm : 0 ≤ total X := Finset.sum_nonneg fun i _ => mass_nonneg (X i)
  rcases hm.eq_or_lt with hz|ht
  · have ez (w : Ω) : step r X (A w) = 0 := by
      apply abs_nonpos_iff.mp
      simpa [← hz] using C.bound X w
    simp only [ez,← hz,zero_mul,le_refl]
  let p (j : Fin n) := mass (X j) / total X
  let u (j : Fin n) (w : Ω) := total X / mass (X j) * energy r (A w) (X j)
  have p0 (j : Fin n) : 0 ≤ p j := div_nonneg (mass_nonneg _) ht.le
  have p1 : ∑ j, p j = 1 := by
    unfold p
    rw [← Finset.sum_div]
    exact div_self ht.ne'
  have e (j : Fin n) (w : Ω) : p j * u j w = energy r (A w) (X j) := by
    unfold p u
    by_cases h : mass (X j) = 0
    · simp [h,energy_zero _ _ h]
    field_simp
  have h (w : Ω) := mix_test k a b p (fun j => u j w) p0 p1
  simp only [e] at h
  have hi (j : Fin n) : Integrable (fun w => p j * test k a b (u j w)) μ :=
    (((C.mild_energy (X j)).scale _).test_int k a b).const_mul _
  have hs := C.mild_step (X := fun _ => X) measurable_const (constant_mild (total X))
  refine (integral_mono (hs.test_int k a b) (int_sum hi) h).trans ?_
  rw [sum_int hi]
  have he (j : Fin n) : (∫ w, p j * test k a b (u j w) ∂μ) =
      p j * ∫ w, test k a b (total X * beta A r ⟨0,C.hd⟩ w) ∂μ := by
    rw [integral_const_mul]
    by_cases h0 : mass (X j) = 0
    · simp [p,h0]
    rw [show (∫ w, test k a b (u j w) ∂μ) = _ from C.one_fibre (X j) (total X) k a b h0]
  simp only [he,← Finset.sum_mul,p1,one_mul,le_refl]

end TTsDGMRES.BTTS
