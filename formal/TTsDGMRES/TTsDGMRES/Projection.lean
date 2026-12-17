import TTsDGMRES.Drazin

noncomputable section
open Filter Topology
namespace TTsDGMRES
variable {E F C : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
  [NormedAddCommGroup F] [InnerProductSpace ℝ F] [AddCommGroup C] [Module ℝ C]
  {A D : E →L[ℝ] E} {a : ℕ} {l L : ℝ}

/-- Singular-value inequalities on the *restriction* to range(A^a). -/
structure Restricted (A : E →L[ℝ] E) (a : ℕ) (l L : ℝ) : Prop where
  pos : 0 < l
  posMax : 0 < L
  bounds : ∀ v ∈ stable A a, l * ‖v‖ ≤ ‖(A ^ (a+1)) v‖ ∧ ‖(A ^ (a+1)) v‖ ≤ L * ‖v‖

namespace Drazin
variable (h : Drazin A D a)
include h

/-- There always exist positive lower and upper constants.
The inequalities below also hold for the optimal constants. -/
theorem restricted_exists : ∃ l L, Restricted A a l L := by
  let M := ‖D ^ (a+1)‖ + 1
  have hp : 0 < M := by unfold M; positivity
  refine ⟨1/M, ‖A ^ (a+1)‖ + 1, div_pos one_pos hp, by positivity, ?_⟩
  intro v hv
  have he : (D ^ (a+1)) ((A ^ (a+1)) v) = v := by
    rw [← ContinuousLinearMap.mul_apply, h.pow_inverse, h.fixed hv]
  constructor
  · rw [div_mul_eq_mul_div, one_mul]
    apply (div_le_iff₀ hp).mpr
    have hle := (D ^ (a+1)).le_opNorm ((A ^ (a+1)) v)
    rw [he] at hle
    dsimp only [M]
    linarith only [hle, norm_nonneg ((A ^ (a+1)) v)]
  · exact ((A ^ (a+1)).le_opNorm v).trans
      (mul_le_mul_of_nonneg_right (le_add_of_nonneg_right zero_le_one) (norm_nonneg _))

theorem range_bounds (s : Restricted A a l L) (b x : E) :
    ‖trRes A a b x‖ / L ≤ ‖(A*D) x - D b‖ ∧
    ‖(A*D) x - D b‖ ≤ ‖trRes A a b x‖ / l := by
  have hb := s.bounds _ ((stable A a).sub_mem (h.in_stable x) (h.target_mem b))
  rw [h.projected_error, norm_neg] at hb
  rw [div_le_iff₀ s.posMax, le_div_iff₀ s.pos]
  constructor <;> linarith only [hb.1,hb.2]

/-- (4.37) for arbitrary output, in particular a rounded SSFP output. -/
theorem eq437 (s : Restricted A a l L) (b x out : E) :
    ‖trRes A a b x‖ / L - ‖out - (A*D) x‖ ≤ ‖out - D b‖ ∧
    ‖out - D b‖ ≤ ‖trRes A a b x‖ / l + ‖out - (A*D) x‖ := by
  obtain ⟨hlo,hhi⟩ := h.range_bounds s b x
  have ht := abs_norm_sub_norm_le (out - D b) ((A*D) x - D b)
  rw [sub_sub_sub_cancel_right] at ht
  obtain ⟨hn,hp⟩ := abs_le.mp ht
  constructor <;> linarith only [hlo,hhi,hn,hp]

variable {b x₀ : E} {V : C →ₗ[ℝ] E} {S : E →ₗ[ℝ] F}
  {U : Submodule ℝ E} {δ : ℝ} {y z : C}

theorem eq438 (s : Restricted A a l L) (cy : Cycle A a b x₀ V S U δ y z)
    (hz : 0 < ‖trRes A a b (x₀ + V z)‖) (d out : E) :
    let ρ := ‖S (trRes A a b x₀) - (S.comp (imageMap A a V)) y‖
    let τ := ‖trRes A a b (x₀ + V z)‖
    ‖out - D b‖ ≤ Real.sqrt (joint ρ τ δ) / l +
      ‖(A*D) d + (out - (A*D) (x₀ + V y + d))‖ := by
  have hb := Real.sqrt_le_sqrt (cy.eq411 hz).1
  rw [Real.sqrt_sq (norm_nonneg _)] at hb
  have hh := (h.range_bounds s b (x₀ + V y)).2.trans
    (div_le_div_of_nonneg_right hb s.pos.le)
  have hd := h.output_decomposition b (x₀ + V y) d out
  rw [← h.range_inverse] at hd
  dsimp only
  rw [hd]
  exact (norm_add_le _ _).trans (add_le_add hh le_rfl)

theorem projected_zero_case (cy : Cycle A a b x₀ V S U δ y z)
    (hz : ‖trRes A a b (x₀ + V z)‖ = 0) (d out : E) :
    out - D b = (A*D) d + (out - (A*D) (x₀ + V y + d)) := by
  have he := h.output_decomposition b (x₀ + V y) d out
  rw [cy.pair.exact_of_zero hz, map_zero, neg_zero, zero_add] at he
  exact he

theorem corrected_iff (b : E) (x : ℕ → E) :
    Tendsto (fun m => (A*D) (x m)) atTop (𝓝 (D b)) ↔
    Tendsto (fun m => ‖trRes A a b (x m)‖) atTop (𝓝 0) := by
  rw [← tendsto_zero_iff_norm_tendsto_zero]
  constructor
  · intro hx
    have ht := ((A ^ (a+1)).continuous.tendsto _).comp
      (hx.sub (tendsto_const_nhds (x := D b)))
    simpa only [Function.comp_def, h.projected_error, sub_self, map_zero, neg_neg, neg_zero]
      using ht.neg
  · intro hr
    have ht := ((D ^ (a+1)).continuous.tendsto _).comp hr
    have hs := ht.neg.add (tendsto_const_nhds (x := D b))
    simpa only [Function.comp_def, ← h.range_inverse, sub_add_cancel, map_zero, neg_zero,
      zero_add] using hs

/-- (4.40), first line. No rate for the sign approximation is assumed or inferred. -/
theorem output_iff (b : E) (x out : ℕ → E)
    (he : Tendsto (fun m => ‖out m - (A*D) (x m)‖) atTop (𝓝 0)) :
    Tendsto out atTop (𝓝 (D b)) ↔
    Tendsto (fun m => ‖trRes A a b (x m)‖) atTop (𝓝 0) := by
  rw [← h.corrected_iff b x]
  rw [← tendsto_zero_iff_norm_tendsto_zero] at he
  constructor
  · intro ht
    simpa only [sub_sub_cancel, sub_zero] using ht.sub he
  · intro ht
    simpa only [sub_add_cancel, zero_add] using he.add ht

/-- (4.40), second line. A transformed residual alone cannot see the null component. -/
theorem uncorrected_iff (b : E) (x : ℕ → E) :
    Tendsto x atTop (𝓝 (D b)) ↔
      Tendsto (fun m => ‖trRes A a b (x m)‖) atTop (𝓝 0) ∧
      Tendsto (fun m => ‖x m - (A*D) (x m)‖) atTop (𝓝 0) := by
  constructor
  · intro hx
    have hp : Tendsto (fun m => (A*D) (x m)) atTop (𝓝 (D b)) := by
      simpa only [Function.comp_def, h.fixed (h.target_mem b)] using
        ((A*D).continuous.tendsto _).comp hx
    exact ⟨(h.corrected_iff b x).mp hp, by simpa only [sub_self,norm_zero] using (hx.sub hp).norm⟩
  · rintro ⟨hr,hn⟩
    exact (h.output_iff b x x hn).mpr hr

end Drazin
end TTsDGMRES
