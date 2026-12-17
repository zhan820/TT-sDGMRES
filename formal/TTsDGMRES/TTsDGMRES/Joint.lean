import TTsDGMRES.Residual

/-! Two least-squares problems on the same affine residual family.
The proof uses polarization on the residual subspace instead of an SVD of Q. -/
noncomputable section
open scoped InnerProductSpace
namespace TTsDGMRES
variable {E F C : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
  [NormedAddCommGroup F] [InnerProductSpace ℝ F] [AddCommGroup C] [Module ℝ C]
  {S : E →ₗ[ℝ] F} {U : Submodule ℝ E} {δ : ℝ} {r u : E}

/-- r = r_a(y_m), u = r_a(y_★). All four optimality consequences below
are *proved* from the two minimizations in 'ofBest'. -/
structure Pair (S : E →ₗ[ℝ] F) (U : Submodule ℝ E) (δ : ℝ) (r u : E) : Prop where
  nonneg : 0 ≤ δ
  lt_one : δ < 1
  emb : Embeds S U δ
  rmem : r ∈ U
  umem : u ∈ U
  best : ‖u‖ ≤ ‖r‖
  sbest : ‖S r‖ ≤ ‖S u‖
  orth : ⟪r, u⟫_ℝ = ‖u‖ ^ 2
  sorth : ⟪S r, S u⟫_ℝ = ‖S r‖ ^ 2

theorem ofBest {g : E} {B : C →ₗ[ℝ] E} {y z : C}
    (h0 : 0 ≤ δ) (h1 : δ < 1) (he : Embeds S U δ)
    (hg : g ∈ U) (hB : ∀ w, B w ∈ U)
    (hy : Best (S g) (S.comp B) y) (hz : Best g B z) :
    Pair S U δ (g - B y) (g - B z) := by
  refine ⟨h0, h1, he, U.sub_mem hg (hB y), U.sub_mem hg (hB z), hz y, ?_, ?_, ?_⟩
  · simpa only [map_sub, LinearMap.comp_apply] using hy z
  · have h : ⟪g - B z, (g - B y) - (g - B z)⟫_ℝ = 0 := by
      rw [show g - B y - (g - B z) = B (z - y) by rw [map_sub]; abel]
      exact normal hz _
    rw [inner_sub_right, real_inner_self_eq_norm_sq] at h
    rw [real_inner_comm]
    exact sub_eq_zero.mp h
  · have h : ⟪S (g - B y), S (g - B z) - S (g - B y)⟫_ℝ = 0 := by
      rw [← map_sub, show g - B z - (g - B y) = B (y - z) by rw [map_sub]; abel,
        map_sub S g]
      exact normal hy (y - z)
    rw [inner_sub_right, real_inner_self_eq_norm_sq] at h
    exact sub_eq_zero.mp h

theorem polar (he : Embeds S U δ) {x y : E} (hx : x ∈ U) (hy : y ∈ U) :
    2 * (⟪x,y⟫_ℝ - ⟪S x,S y⟫_ℝ) ≤ δ * (‖x‖^2 + ‖y‖^2) := by
  have hp := (he _ (U.add_mem hx hy)).1
  have hm := (he _ (U.sub_mem hx hy)).2
  rw [map_add, norm_add_sq_real, norm_add_sq_real] at hp
  rw [map_sub, norm_sub_sq_real, norm_sub_sq_real] at hm
  linarith only [hp, hm]

def joint (ρ τ δ : ℝ) : ℝ := (2 * ρ^2 - ρ^4 / τ^2) / (1 - δ^2)

lemma denom_pos (h0 : 0 ≤ δ) (h1 : δ < 1) : 0 < 1 - δ^2 := by
  nlinarith [mul_pos (sub_pos.mpr h1) (show 0 < 1 + δ by linarith)]

namespace Pair
variable (h : Pair S U δ r u)
include h

theorem sandwich :
    (1 - δ) * ‖u‖ ^ 2 ≤ (1 - δ) * ‖r‖ ^ 2 ∧
    (1 - δ) * ‖r‖ ^ 2 ≤ ‖S r‖ ^ 2 ∧ ‖S r‖ ^ 2 ≤ (1 + δ) * ‖u‖ ^ 2 := by
  exact ⟨mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (norm_nonneg _) h.best 2)
    (sub_nonneg.mpr h.lt_one.le), (h.emb _ h.rmem).1,
    le_trans (pow_le_pow_left₀ (norm_nonneg _) h.sbest 2) (h.emb _ h.umem).2⟩

theorem exact_of_zero (hu : ‖u‖ = 0) : r = 0 := by
  have hb := h.sandwich.2.1.trans h.sandwich.2.2
  rw [hu, zero_pow (by decide : (2:ℕ) ≠ 0), mul_zero] at hb
  by_contra hn
  exact (not_lt_of_ge hb) (mul_pos (sub_pos.mpr h.lt_one) (pow_pos (norm_pos_iff.mpr hn) _))

/-- (4.15) squared. Test the polarized embedding on δ r and e = r - t u. -/
theorem defect_sq (t : ℝ) (ht : t * ‖u‖ ^ 2 = ‖S r‖ ^ 2) :
    ‖r - t • u‖ ^ 2 ≤ δ ^ 2 * ‖r‖ ^ 2 := by
  let e := r - t • u
  have he : e ∈ U := U.sub_mem h.rmem (U.smul_mem t h.umem)
  have hid : ⟪r,e⟫_ℝ - ⟪S r,S e⟫_ℝ = ‖e‖ ^ 2 := by
    dsimp [e]
    rw [map_sub, map_smul, inner_sub_right, inner_sub_right, real_inner_smul_right,
      real_inner_smul_right, real_inner_self_eq_norm_sq, real_inner_self_eq_norm_sq,
      norm_sub_sq_real, real_inner_smul_right, h.orth, h.sorth, norm_smul,
      Real.norm_eq_abs, mul_pow, sq_abs]
    rw [← ht]
    ring
  rcases eq_or_lt_of_le h.nonneg with hd | hd
  · have hp := polar h.emb h.rmem he
    rw [hid, ← hd, zero_mul] at hp
    rw [← hd, zero_pow (by decide : (2:ℕ) ≠ 0), zero_mul]
    change ‖e‖ ^ 2 ≤ 0
    linarith only [hp]
  · have hp := polar h.emb (U.smul_mem δ h.rmem) he
    rw [map_smul, real_inner_smul_left, real_inner_smul_left, ← mul_sub, hid,
        norm_smul, Real.norm_eq_abs, mul_pow, sq_abs] at hp
    change ‖e‖ ^ 2 ≤ δ ^ 2 * ‖r‖ ^ 2
    apply le_of_mul_le_mul_left _ hd
    linarith only [hp]

theorem joint_le (hu : 0 < ‖u‖) : ‖r‖ ^ 2 ≤ joint ‖S r‖ ‖u‖ δ := by
  have hn := (pow_pos hu 2).ne'
  have hdef := h.defect_sq (‖S r‖ ^ 2 / ‖u‖ ^ 2) (div_mul_cancel₀ _ hn)
  have hid : ‖r - (‖S r‖ ^ 2 / ‖u‖ ^ 2) • u‖ ^ 2 =
      ‖r‖ ^ 2 - 2 * ‖S r‖ ^ 2 + ‖S r‖ ^ 4 / ‖u‖ ^ 2 := by
    rw [norm_sub_sq_real, real_inner_smul_right, h.orth, norm_smul, Real.norm_eq_abs,
      mul_pow, sq_abs]
    field_simp
  rw [hid] at hdef
  apply (le_div_iff₀ (denom_pos h.nonneg h.lt_one)).mpr
  linarith only [hdef]

theorem joint_min (hu : 0 < ‖u‖) :
    joint ‖S r‖ ‖u‖ δ ≤ min (‖S r‖ ^ 2 / (1-δ)) (‖u‖ ^ 2 / (1-δ^2)) := by
  have hd := denom_pos h.nonneg h.lt_one
  have ht := pow_pos hu 2
  have hl := h.sandwich.1.trans h.sandwich.2.1
  unfold joint
  apply le_min
  · apply (div_le_iff₀ hd).mpr
    rw [show 1 - δ ^ 2 = (1-δ)*(1+δ) by ring, ← mul_assoc,
      div_mul_cancel₀ _ (sub_pos.mpr h.lt_one).ne', sub_le_comm]
    apply (le_div_iff₀ ht).mpr
    linarith only [mul_le_mul_of_nonneg_left hl (sq_nonneg ‖S r‖)]
  · apply div_le_div_of_nonneg_right _ hd.le
    rw [sub_le_comm]
    apply (le_div_iff₀ ht).mpr
    linarith only [sq_nonneg (‖u‖ ^ 2 - ‖S r‖ ^ 2)]

theorem after_rounding (hu : 0 < ‖u‖) (e : E) :
    ‖r - e‖ ≤ Real.sqrt (joint ‖S r‖ ‖u‖ δ) + ‖e‖ := by
  have hs := Real.sqrt_le_sqrt (h.joint_le hu)
  rw [Real.sqrt_sq (norm_nonneg _)] at hs
  exact (norm_sub_le _ _).trans (add_le_add hs le_rfl)

end Pair
end TTsDGMRES
