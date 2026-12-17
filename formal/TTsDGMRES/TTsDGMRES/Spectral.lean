import TTsDGMRES.Polynomial
import Mathlib.Analysis.InnerProductSpace.Orthonormal

/-! Explicit spectral weights (4.30). The eigenbasis (including zero modes)
and expansions are hypotheses, not empirical observations. -/
noncomputable section
open scoped InnerProductSpace
namespace TTsDGMRES
variable {E ι : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [Fintype ι]
  {A : E →L[ℝ] E} {u : ι → E} {ev : ι → ℝ}

theorem diag_pow {v : E} {l : ℝ} (he : A v = l • v) (m : ℕ) :
    (A^m) v = l^m • v := by
  induction m with
  | zero => simp
  | succ m ih =>
    rw [pow_succ',ContinuousLinearMap.mul_apply,ih,map_smul,he,smul_smul,pow_succ]

theorem diag_norm (hu : Orthonormal ℝ u) (c : ι → ℝ) :
    ‖∑ i, c i • u i‖ ^ 2 = ∑ i, (c i)^2 := by
  rw [← real_inner_self_eq_norm_sq, hu.inner_sum]
  simp [sq]

theorem weighted_round (hu : Orthonormal ℝ u) (he : ∀ i, A (u i) = ev i • u i)
    (d : E) (hd : d = ∑ i, ⟪u i,d⟫_ℝ • u i) :
    ‖(A^2) d‖ ^ 2 = ∑ i, ev i ^ 4 * ⟪u i,d⟫_ℝ^2 := by
  conv_lhs => rw [hd,map_sum]
  simp_rw [map_smul, fun i => diag_pow (he i) 2,smul_smul]
  rw [diag_norm hu]
  exact Finset.sum_congr rfl fun _ _ => by ring

theorem neumann_vector (he : ∀ i, A (u i) = ev i • u i)
    (r₀ : E) (hr : r₀ = ∑ i, ⟪u i,r₀⟫_ℝ • u i) (ω : ℝ) (m : ℕ) :
    polyVec A 1 m ω r₀ =
    ∑ i, ((1 - ω*ev i)^m * (1 + (m : ℝ)*ω*ev i) * ev i * ⟪u i,r₀⟫_ℝ) • u i := by
  let T := (1 : E →L[ℝ] E) - ω • A
  have hv (i : ι) : T (u i) = (1 - ω*ev i) • u i := by
    simp only [T,ContinuousLinearMap.sub_apply,ContinuousLinearMap.one_apply,
      ContinuousLinearMap.smul_apply,he,smul_smul,sub_smul,one_smul]
  have hx (k : ℕ) : (T^m) ((A^k) r₀) =
      ∑ i, (⟪u i,r₀⟫_ℝ * ev i ^ k * (1 - ω*ev i)^m) • u i := by
    conv_lhs => rw [hr,map_sum,map_sum]
    simp_rw [map_smul,fun i => diag_pow (he i) k, map_smul,fun i => diag_pow (hv i) m,smul_smul]
    simp only [mul_assoc]
  unfold polyVec
  rw [Finset.sum_range_succ,Finset.sum_range_one]
  change _ • ((T^m) ((A^(1+0)) r₀)) + _ • ((T^m) ((A^(1+1)) r₀)) = _
  rw [hx,hx,Finset.smul_sum,Finset.smul_sum,← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [smul_smul,smul_smul,← add_smul]
  congr 1
  simp
  ring

theorem neumann_weight (hu : Orthonormal ℝ u) (he : ∀ i, A (u i) = ev i • u i)
    (r₀ : E) (hr : r₀ = ∑ i, ⟪u i,r₀⟫_ℝ • u i) (ω : ℝ) (m : ℕ) :
    ‖polyVec A 1 m ω r₀‖^2 =
    ∑ i, |1 - ω*ev i|^(2*m) * (1 + (m : ℝ)*ω*ev i)^2 * ev i^2 * ⟪u i,r₀⟫_ℝ^2 := by
  rw [neumann_vector he r₀ hr ω m,diag_norm hu]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [pow_mul, sq_abs, mul_pow, mul_pow, mul_pow, ← pow_mul, ← pow_mul, Nat.mul_comm m 2]

theorem gram_reconstruction (x : E) (v : ι → E) (y : ι → ℝ) :
    ‖x + ∑ i, y i • v i‖^2 = ‖x‖^2 +
    2*(∑ i, y i * ⟪x,v i⟫_ℝ) + ∑ i, ∑ j, y i*y j*⟪v i,v j⟫_ℝ := by
  rw [norm_add_sq_real, ← real_inner_self_eq_norm_sq (∑ i, y i • v i)]
  simp_rw [sum_inner,inner_sum,real_inner_smul_left,real_inner_smul_right,mul_assoc]

end TTsDGMRES
