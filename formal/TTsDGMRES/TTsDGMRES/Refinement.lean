import TTsDGMRES.Decay

noncomputable section
namespace TTsDGMRES
variable {E F : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
  [NormedAddCommGroup F] [InnerProductSpace ℝ F] {S : E →ₗ[ℝ] F}
  {U : Submodule ℝ E} {δ : ℝ} {r u : E}

/-- Here u = (I-P)g and e = (I-P)(g-p(A)g). -/
def upper (g u e : E) (ρ δ : ℝ) : ℝ :=
  min ‖g‖ (min (ρ / Real.sqrt (1-δ)) (‖u-e‖ + ‖e‖))

theorem Pair.upper_gap (h : Pair S U δ r u) {g : E} (hg : ‖u‖ ≤ ‖g‖) (e : E) :
    ‖u‖ ≤ upper g u e ‖S r‖ δ ∧ upper g u e ‖S r‖ δ - ‖u‖ ≤ 2*‖e‖ := by
  have hs := (posterior h.nonneg h.lt_one h.emb h.rmem 0).2
  rw [sub_zero, norm_zero, add_zero] at hs
  unfold upper
  constructor
  · exact le_min hg (le_min (h.best.trans hs) (by linarith only [norm_sub_norm_le u e]))
  · have hl := (min_le_right ‖g‖ _).trans
      (min_le_right (‖S r‖ / Real.sqrt (1-δ)) (‖u-e‖ + ‖e‖))
    linarith only [hl,norm_sub_le u e]

/-- Monotonicity of the joint bound in its second argument, and the upper
comparison in (4.26a). The un-factored radicand avoids 0/0 when τ = 0. -/
theorem Pair.refine_bound (h : Pair S U δ r u) {t : ℝ}
    (hu : 0 < ‖u‖) (ht : ‖u‖ ≤ t) (e : E) :
    ‖r-e‖ ≤ Real.sqrt (joint ‖S r‖ t δ) + ‖e‖ ∧
    Real.sqrt (joint ‖S r‖ t δ) + ‖e‖ ≤ t / Real.sqrt (1-δ^2) + ‖e‖ := by
  have hd := denom_pos h.nonneg h.lt_one
  have hp := hu.trans_le ht
  have hmono : joint ‖S r‖ ‖u‖ δ ≤ joint ‖S r‖ t δ := by
    apply div_le_div_of_nonneg_right _ hd.le
    exact sub_le_sub_left (div_le_div_of_nonneg_left (by positivity) (pow_pos hu 2)
      (pow_le_pow_left₀ hu.le ht 2)) _
  have hup : joint ‖S r‖ t δ ≤ t^2/(1-δ^2) := by
    apply div_le_div_of_nonneg_right _ hd.le
    rw [sub_le_comm]
    apply (le_div_iff₀ (pow_pos hp 2)).mpr
    linarith only [sq_nonneg (t^2 - ‖S r‖^2)]
  have hh := Real.sqrt_le_sqrt hup
  rw [Real.sqrt_div (sq_nonneg _), Real.sqrt_sq hp.le] at hh
  exact ⟨(h.after_rounding hu e).trans (add_le_add (Real.sqrt_le_sqrt hmono) le_rfl),
    add_le_add hh le_rfl⟩

theorem factored_joint {ρ t : ℝ} (hρ : 0 ≤ ρ) (hj : 0 ≤ 2 - ρ^2 / t^2) :
    Real.sqrt (joint ρ t δ) =
      ρ / Real.sqrt (1-δ^2) * Real.sqrt (2 - ρ^2 / t^2) := by
  unfold joint
  rw [show 2 * ρ^2 - ρ^4 / t^2 = ρ^2 * (2 - ρ^2/t^2) by ring,
      Real.sqrt_div (mul_nonneg (sq_nonneg _) hj), Real.sqrt_mul (sq_nonneg _),
      Real.sqrt_sq hρ, div_mul_eq_mul_div]

end TTsDGMRES
