import TTsDGMRES.BTTSRank

/-! The normalized Gram--Schmidt columns give a measurable Q. On the
rank-deficient null set, use the first r coordinate directions. -/
noncomputable section
open MeasureTheory Filter InnerProductSpace
open scoped InnerProductSpace Classical
namespace TTsDGMRES.BTTS
variable {d r : ℕ}

lemma gram_measurable (i : Fin r) :
    Measurable (fun z : Sample r d => gramSchmidt ℝ z i) := by
  induction i using WellFoundedLT.induction with
  | ind i ih =>
    have h (z : Sample r d) : gramSchmidt ℝ z i = z i - ∑ j ∈ Finset.Iio i,
        (⟪gramSchmidt ℝ z j, z i⟫_ℝ / ‖gramSchmidt ℝ z j‖ ^ 2) • gramSchmidt ℝ z j := by
      rw [eq_sub_iff_add_eq]
      simpa using (gramSchmidt_def'' ℝ z i).symm
    simp only [h]
    apply (measurable_pi_apply i).sub
    refine Finset.measurable_sum _ fun j hj => ?_
    have hh := ih j (Finset.mem_Iio.mp hj)
    fun_prop

def choiceQ (h : r ≤ d) (z : Sample r d) : Rows r d :=
  if LinearIndependent ℝ z then fun i => (gramSchmidtNormed ℝ z i).ofLp
  else fun i => axis (Fin.castLE h i)

theorem choiceQ_meas (h : r ≤ d) : Measurable (choiceQ h) := by
  refine Measurable.ite isOpen_setOf_linearIndependent.measurableSet ?_ measurable_const
  refine measurable_pi_lambda _ fun i => ?_
  have hg := gram_measurable (d := d) i
  have hn : Measurable (fun z : Sample r d => gramSchmidtNormed ℝ z i) := by
    unfold gramSchmidtNormed
    exact hg.norm.inv.smul hg
  exact (PiLp.continuous_ofLp 2 (fun _ : Fin d => ℝ)).measurable.comp hn

theorem choiceQ_orth (h : r ≤ d) (z : Sample r d) : orthRows (choiceQ h z) := by
  unfold choiceQ
  split
  · next hz =>
      intro k l
      have e := orthonormal_iff_ite.mp (gramSchmidtNormed_orthonormal hz) l k
      rw [← vec_inner]
      exact e
  · intro k l
    simp [axis,eq_comm]

theorem choiceQ_thin (c : ℝ) (h : r ≤ d) : ThinQR (choiceQ h) c := by
  refine ⟨?_,choiceQ_orth h,?_⟩
  · have hm := choiceQ_meas h
    unfold gram
    fun_prop
  · filter_upwards [gaussian_full_rank c h] with z hz
    have e : liftRows (choiceQ h z) = gramSchmidtNormed ℝ z := by
      simp only [choiceQ,if_pos hz]
      rfl
    rw [e,colSpace,span_gramSchmidtNormed_range,span_gramSchmidt]
    rfl

end TTsDGMRES.BTTS
