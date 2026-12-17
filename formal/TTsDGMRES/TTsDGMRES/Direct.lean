import TTsDGMRES.Joint

/-! Connect the geometric estimate to the actual stored basis V and iterate xhat.
No orthogonality of V or bound for the rounding routine is required. -/
noncomputable section
namespace TTsDGMRES
variable {E F C : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
  [NormedAddCommGroup F] [InnerProductSpace ℝ F] [AddCommGroup C] [Module ℝ C]
  {S : E →ₗ[ℝ] F} {U : Submodule ℝ E} {δ : ℝ} {r u : E}

theorem Pair.simple (h : Pair S U δ r u) :
    ‖r‖ ≤ ‖u‖ / Real.sqrt (1 - δ ^ 2) := by
  rcases eq_or_lt_of_le (norm_nonneg u) with hu | hu
  · rw [h.exact_of_zero hu.symm, norm_zero, ← hu, zero_div]
  have hs := Real.sqrt_le_sqrt ((h.joint_le hu).trans (le_trans (h.joint_min hu)
    (min_le_right _ _)))
  rw [Real.sqrt_sq (norm_nonneg _), Real.sqrt_div (sq_nonneg _),
      Real.sqrt_sq (norm_nonneg _)] at hs
  exact hs

/-- A posteriori criterion (4.16), applicable without knowing either minimizer. -/
theorem posterior (h0 : 0 ≤ δ) (h1 : δ < 1) (he : Embeds S U δ)
    (hr : r ∈ U) (e : E) :
    ‖S r‖ / Real.sqrt (1 + δ) - ‖e‖ ≤ ‖r - e‖ ∧
    ‖r - e‖ ≤ ‖S r‖ / Real.sqrt (1 - δ) + ‖e‖ := by
  have hlo := Real.sqrt_le_sqrt (he _ hr).1
  have hhi := Real.sqrt_le_sqrt (he _ hr).2
  rw [Real.sqrt_mul (sub_nonneg.mpr h1.le), Real.sqrt_sq (norm_nonneg _),
    Real.sqrt_sq (norm_nonneg _), mul_comm] at hlo
  rw [Real.sqrt_mul (show 0 ≤ 1 + δ by linarith), Real.sqrt_sq (norm_nonneg _),
    Real.sqrt_sq (norm_nonneg _), mul_comm] at hhi
  constructor
  · have h := (div_le_iff₀ (Real.sqrt_pos.2 (show 0 < 1 + δ by linarith))).2 hhi
    linarith only [h, norm_sub_norm_le r e]
  · exact (norm_sub_le _ _).trans (add_le_add
      ((le_div_iff₀ (Real.sqrt_pos.2 (sub_pos.mpr h1))).2 hlo) le_rfl)

/-- (4.17) normalized by the initial residual. -/
theorem posterior_relative {g : E} (h0 : 0 ≤ δ) (h1 : δ < 1)
    (he : Embeds S U δ) (hr : r ∈ U) (hg : g ∈ U) (hne : g ≠ 0) (e : E) :
    ‖r - e‖ / ‖g‖ ≤ Real.sqrt ((1+δ)/(1-δ)) * (‖S r‖ / ‖S g‖) + ‖e‖ / ‖g‖ := by
  have hg0 := norm_pos_iff.mpr hne
  have hsg : 0 < ‖S g‖ := by
    by_contra! hn
    have hzero := le_antisymm hn (norm_nonneg _)
    have hpos := lt_of_lt_of_le (mul_pos (sub_pos.mpr h1) (pow_pos hg0 2)) (he _ hg).1
    rw [hzero] at hpos
    norm_num at hpos
  have hb := Real.sqrt_le_sqrt (he _ hg).2
  rw [Real.sqrt_mul (show 0 ≤ 1+δ by linarith), Real.sqrt_sq (norm_nonneg _),
      Real.sqrt_sq (norm_nonneg _)] at hb
  refine (div_le_div_of_nonneg_right (posterior h0 h1 he hr e).2 hg0.le).trans ?_
  rw [add_div, Real.sqrt_div (show 0 ≤ 1+δ by linarith)]
  apply add_le_add _ le_rfl
  have hd := Real.sqrt_pos.2 (sub_pos.mpr h1)
  have hb' := mul_le_mul_of_nonneg_left hb (norm_nonneg (S r))
  field_simp
  linarith only [hb']

/- The actual hypotheses in (4.1), (4.2), (4.8), (4.9).
U may be exactly the span in (4.9). -/
variable {A : E →L[ℝ] E} {a : ℕ} {b x₀ : E} {V : C →ₗ[ℝ] E} {y z : C}
structure Cycle (A : E →L[ℝ] E) (a : ℕ) (b x₀ : E) (V : C →ₗ[ℝ] E)
    (S : E →ₗ[ℝ] F) (U : Submodule ℝ E) (δ : ℝ) (y z : C) : Prop where
  nonneg : 0 ≤ δ
  lt_one : δ < 1
  emb : Embeds S U δ
  init : trRes A a b x₀ ∈ U
  image : ∀ w, imageMap A a V w ∈ U
  sketch_best : Best (S (trRes A a b x₀)) (S.comp (imageMap A a V)) y
  true_best : Best (trRes A a b x₀) (imageMap A a V) z

namespace Cycle
variable (h : Cycle A a b x₀ V S U δ y z)
include h

theorem pair : Pair S U δ (trRes A a b (x₀ + V y)) (trRes A a b (x₀ + V z)) := by
  rw [shift, shift A a b x₀ (V z)]
  exact ofBest (B := imageMap A a V) (y := y) (z := z)
    h.nonneg h.lt_one h.emb h.init h.image h.sketch_best h.true_best

/-- (4.11), including the comparison with *both* simpler bounds. -/
theorem eq411 (hz : 0 < ‖trRes A a b (x₀ + V z)‖) :
    let ρ := ‖S (trRes A a b x₀) - (S.comp (imageMap A a V)) y‖
    let τ := ‖trRes A a b (x₀ + V z)‖
    ‖trRes A a b (x₀ + V y)‖ ^ 2 ≤ joint ρ τ δ ∧
      joint ρ τ δ ≤ min (ρ ^ 2 / (1 - δ)) (τ ^ 2 / (1 - δ ^ 2)) := by
  dsimp only
  rw [direct]
  exact ⟨h.pair.joint_le hz, h.pair.joint_min hz⟩

/-- (4.12) with rho computed from the small least-squares problem and d_m
computed from the stored iterate. -/
theorem eq412 (xhat : E) (hz : 0 < ‖trRes A a b (x₀ + V z)‖) :
    let ρ := ‖S (trRes A a b x₀) - (S.comp (imageMap A a V)) y‖
    let τ := ‖trRes A a b (x₀ + V z)‖
    let d := xhat - (x₀ + V y)
    ‖trRes A a b xhat‖ ≤ Real.sqrt ((2*ρ^2 - ρ^4/τ^2)/(1-δ^2)) + ‖(A ^ (a+1)) d‖ := by
  dsimp only
  rw [direct, show trRes A a b xhat = trRes A a b (x₀ + V y) -
      (A ^ (a+1)) (xhat - (x₀ + V y)) from by
        have hx := gap A a b (x₀ + V y) xhat
        exact (sub_eq_iff_eq_add.mp hx).trans (by abel)]
  exact h.pair.after_rounding hz _

theorem zero_case (xhat : E) (hz : ‖trRes A a b (x₀ + V z)‖ = 0) :
    trRes A a b (x₀ + V y) = 0 ∧
    ‖trRes A a b xhat‖ = ‖(A ^ (a+1)) (xhat - (x₀ + V y))‖ := by
  have hr := h.pair.exact_of_zero hz
  exact ⟨hr, by simpa only [hr, sub_zero] using gap_norm A a b (x₀ + V y) xhat⟩

end Cycle
end TTsDGMRES
