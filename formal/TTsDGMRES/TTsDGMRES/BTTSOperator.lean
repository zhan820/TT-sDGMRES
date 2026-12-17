import TTsDGMRES.BTTSTensor

/-! The operator-norm formulation of (3.5). -/
noncomputable section
open MeasureTheory
open scoped InnerProductSpace
namespace TTsDGMRES.BTTS
variable {q P R : ℕ} {Ω : Type*}

def matrixOp (H : Form q) : Space q →L[ℝ] Space q :=
  LinearMap.toContinuousLinearMap ({
    toFun := fun x : Space q => vec (act H x.ofLp)
    map_add' := by
      intro x y
      ext i
      simp [vec,act,mul_add,Finset.sum_add_distrib]
    map_smul' := by
      intro c x
      ext i
      simp [vec,act,Finset.mul_sum,mul_left_comm] } : Space q →ₗ[ℝ] Space q)

lemma op_inner (H : Form q) (x y : Space q) :
    ⟪x,matrixOp H y⟫_ℝ = ∑ i, ∑ j, H i j * x i * y j := by
  change ⟪vec x.ofLp,vec (act H y.ofLp)⟫_ℝ = _
  rw [vec_inner]
  simp only [act,Finset.sum_mul]
  refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
  change H i j * y j * x i = _
  ring

lemma op_symmetric (H : Form q) (hh : symm H) (x y : Space q) :
    ⟪x,matrixOp H y⟫_ℝ = ⟪y,matrixOp H x⟫_ℝ := by
  rw [op_inner,op_inner,Finset.sum_comm]
  refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
  rw [hh j i]
  ring

theorem op_bound (H : Form q) (hh : symm H) {δ : ℝ} (hd : 0 ≤ δ) :
    ‖matrixOp H‖ ≤ δ ↔ ∀ x, |quad H x| ≤ δ * mass x := by
  have e (x : Space q) : ⟪x,matrixOp H x⟫_ℝ = quad H x.ofLp := op_inner H x x
  constructor
  · intro h x
    have he := abs_real_inner_le_norm (vec x) (matrixOp H (vec x))
    rw [e] at he
    refine he.trans ?_
    rw [← vec_norm]
    nlinarith only [mul_le_mul_of_nonneg_left
      ((matrixOp H).le_of_opNorm_le h (vec x)) (norm_nonneg (vec x))]
  intro h
  have hc (x : Space q) : |⟪x,matrixOp H x⟫_ℝ| ≤ δ * ‖x‖^2 := by
    rw [e]
    exact (h _).trans_eq (congrArg (δ * ·) (vec_norm x.ofLp).symm)
  apply ContinuousLinearMap.opNorm_le_of_unit_norm hd
  intro x hx
  by_cases hz : matrixOp H x = 0
  · simpa [hz] using hd
  let y := ‖matrixOp H x‖⁻¹ • matrixOp H x
  have hu := norm_pos_iff.mpr hz
  have hy : ‖y‖ = 1 := by
    simp [y,norm_smul,hu.ne']
  have ht : ⟪y,matrixOp H x⟫_ℝ = ‖matrixOp H x‖ := by
    unfold y
    rw [real_inner_smul_left,real_inner_self_eq_norm_sq]
    field_simp
  have a := (abs_le.mp (hc (x+y))).2
  have b := (abs_le.mp (hc (x-y))).1
  rw [norm_add_sq_real,hx,hy,map_add,inner_add_left,inner_add_right,inner_add_right,
    op_symmetric H hh x y,ht] at a
  rw [norm_sub_sq_real,hx,hy,map_sub,inner_sub_left,inner_sub_right,inner_sub_right,
    op_symmetric H hh x y,ht] at b
  linarith only [a,b]

theorem eq35 (T : Fin P → Ω → Rows R q) {δ : ℝ} (hd : 0 ≤ δ) (w : Ω) :
    isometry T δ w ↔ ‖matrixOp (defect T w)‖ ≤ δ := by
  rw [op_bound _ (defect_symmetric T w) hd]
  unfold isometry
  refine forall_congr' fun x => ?_
  rw [defect_quad,abs_le]
  exact and_congr (by constructor <;> intro <;> linarith) (by constructor <;> intro <;> linarith)

/-- The probability statement expressed using the spectral norm of the
restricted Gram error. The statement includes measurability of the event. -/
theorem tensor_operator (l : List ℕ) (B : Rows q l.prod) (hb : orthRows B)
    (hp : 0 < P) (hr : 0 < R) (hN : R ≤ l.prod) (hq : 0 < q)
    {δ η : ℝ} (hd : 0 < δ) (he : 0 < η) (he1 : η < 1)
    (hs : sufficient q P R (dimensions R l) δ η) :
    let S := (tensorPlan l B hb hr hN).val.block hr
    let E := {w | ‖matrixOp (defect (S.matrices P) w)‖ ≤ δ}
    MeasurableSet E ∧ 1 - η ≤ (S.draws P).real E := by
  let S := (tensorPlan l B hb hr hN).val.block hr
  have h := tensor_embedding l B hb hp hr hN hq hd he he1 hs
  simp only [sketch_sq] at h
  change MeasurableSet {w | isometry (S.matrices P) δ w} ∧
    1 - η ≤ (S.draws P).real {w | isometry (S.matrices P) δ w} at h
  simpa only [eq35 _ hd.le] using h

end TTsDGMRES.BTTS
