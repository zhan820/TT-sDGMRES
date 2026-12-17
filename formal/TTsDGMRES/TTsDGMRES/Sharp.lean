import TTsDGMRES.Joint

/-! Sharpness of (4.11). Both coordinates of the witnessing sketch are explicit.
The argument concerns general sketched least squares, not a distribution over BTTS. -/
noncomputable section
namespace TTsDGMRES.Sharp

def gram (h u x y : ℝ) := h*x^2 + 2*u*x*y + (2-h)*y^2

theorem attain {δ ρ τ : ℝ} (hd : 0 ≤ δ) (hd1 : δ < 1) (ht : 0 < τ)
    (lo : (1-δ)*τ^2 ≤ ρ^2) (hi : ρ^2 ≤ (1+δ)*τ^2) :
    ∃ h u z : ℝ,
      (1-δ ≤ h ∧ h ≤ 1+δ) ∧
      (∀ x y, gram h u x y =
        ((h*x + u*y) / Real.sqrt h)^2 +
        ((Real.sqrt (1-δ^2)*y) / Real.sqrt h)^2) ∧
      (∀ x y, (1-δ)*(x^2+y^2) ≤ gram h u x y ∧ gram h u x y ≤ (1+δ)*(x^2+y^2)) ∧
      (∀ y : ℝ, τ^2 ≤ τ^2 + y^2) ∧
      (∀ y, ρ^2 ≤ gram h u (-y) τ) ∧ gram h u (-z) τ = ρ^2 ∧
      τ^2 + z^2 = joint ρ τ δ := by
  have hd2 := denom_pos hd hd1
  have hl : 0 < 1-δ := sub_pos.mpr hd1
  have hr : 0 < ρ^2 := (mul_pos hl (pow_pos ht 2)).trans_le lo
  let h := (1-δ^2)*τ^2 / ρ^2
  have h0 : 0 < h := div_pos (mul_pos hd2 (pow_pos ht _)) hr
  have hh : h*ρ^2 = (1-δ^2)*τ^2 := div_mul_cancel₀ _ hr.ne'
  have h1 : 1-δ ≤ h := by
    apply (le_div_iff₀ hr).2
    linarith only [mul_le_mul_of_nonneg_left hi hl.le]
  have h2 : h ≤ 1+δ := by
    apply (div_le_iff₀ hr).2
    linarith only [mul_le_mul_of_nonneg_left lo (show 0 ≤ 1+δ by linarith)]
  let u := Real.sqrt (δ^2 - (h-1)^2)
  have hu : u^2 = δ^2 - (h-1)^2 := Real.sq_sqrt (by
    linarith only [mul_nonneg (sub_nonneg.mpr h1) (sub_nonneg.mpr h2)])
  let z := u*τ/h
  have hs (y : ℝ) : gram h u (-y) τ = h*(y-z)^2 + ρ^2 := by
    unfold gram z
    field_simp
    linarith only [hh, congrArg (fun t : ℝ => t*τ^2) hu]
  refine ⟨h,u,z,⟨h1,h2⟩,?_,?_,fun y => le_add_of_nonneg_right (sq_nonneg y),?_,?_,?_⟩
  · intro x y
    simp only [gram, div_pow, mul_pow, Real.sq_sqrt h0.le, Real.sq_sqrt hd2.le]
    field_simp
    linarith only [congrArg (fun t : ℝ => t*y^2) hu]
  · intro x y
    have hsq : (gram h u x y - (x^2 + y^2))^2 ≤ (δ*(x^2+y^2))^2 := by
      unfold gram
      linarith only [congrArg (fun t : ℝ => t*(x^2+y^2)^2) hu,
        sq_nonneg (u*(x^2-y^2) - 2*(h-1)*x*y)]
    have hle := Real.sqrt_le_sqrt hsq
    rw [Real.sqrt_sq_eq_abs, Real.sqrt_sq (mul_nonneg hd (by positivity))] at hle
    obtain ⟨hp,hm⟩ := abs_le.mp hle
    constructor <;> linarith only [hp,hm]
  · intro y
    rw [hs]
    exact le_add_of_nonneg_left (mul_nonneg h0.le (sq_nonneg _))
  · rw [hs z, sub_self, zero_pow (by decide : (2:ℕ) ≠ 0), mul_zero, zero_add]
  · have hρ : ρ^2 = (1-δ^2)*τ^2/h := (eq_div_iff h0.ne').mpr (by linarith only [hh])
    unfold joint z
    rw [show ρ^4 = (ρ^2)^2 by ring, hρ, div_pow, mul_pow u, hu]
    field_simp
    ring

end TTsDGMRES.Sharp
