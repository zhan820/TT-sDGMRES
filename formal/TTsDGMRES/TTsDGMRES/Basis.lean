import TTsDGMRES.Residual

/-! Separation of basis errors from reconstruction errors. All products below
are ordered. No commutation of the perturbation and the operator is assumed. -/
noncomputable section
namespace TTsDGMRES
variable {E C : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
  [NormedAddCommGroup C] [InnerProductSpace ℝ C]

/-- (4.23). Here w includes the projected directions and the final update. -/
theorem local_defect {g u w : E} {V : C →ₗ[ℝ] E} {z : C}
    (h : Best g V z) (hw : w ∈ LinearMap.range V) :
    ‖g - V z‖ ≤ ‖g-u‖ + ‖u-w‖ := by
  obtain ⟨c,rfl⟩ := hw
  exact (h c).trans (by simpa using norm_add_le (g-u) (u-V c))

/-- Full column rank supplies a left inverse J. For J=V† the estimates use
the two explicitly stated norm bounds. -/
theorem defect_map (V F : C →L[ℝ] E) (J : E →L[ℝ] C)
    (h : ∀ x, J (V x) = x) {s f : ℝ} (hf : ‖F‖ ≤ f) (hj : ‖J‖ ≤ 1/s) :
    (∀ x, F.comp J (V x) = F x) ∧ ‖F.comp J‖ ≤ f/s := by
  refine ⟨fun x => by simp only [ContinuousLinearMap.comp_apply, h], ?_⟩
  have hprod := mul_le_mul hf hj (norm_nonneg _) ((norm_nonneg _).trans hf)
  simpa only [mul_one_div] using (F.opNorm_comp_le J).trans hprod

theorem power_difference {R : Type*} [Ring R] (X Y : R) (j : ℕ) :
    X^j - Y^j = ∑ i ∈ Finset.range j, X^(j-1-i) * (X-Y) * Y^i := by
  induction j with
  | zero => simp
  | succ j ih =>
    rw [Finset.sum_range_succ, Nat.add_sub_cancel, Nat.sub_self, pow_zero, one_mul]
    have hs : ∑ i ∈ Finset.range j, X^(j-i)*(X-Y)*Y^i =
        X * ∑ i ∈ Finset.range j, X^(j-1-i)*(X-Y)*Y^i := by
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun i hi => ?_
      have hi' := Finset.mem_range.mp hi
      rw [show j-i = j-1-i+1 by omega, pow_succ']
      simp only [mul_assoc]
    rw [hs, ← ih, mul_sub, sub_mul, pow_succ', pow_succ' Y]
    abel

theorem perturbed_space {m : ℕ} (K : ℕ → Submodule ℝ E) (B : E →L[ℝ] E)
    {g : E} (h0 : g ∈ K 0)
    (hs : ∀ i < m, ∀ v ∈ K i, B v ∈ K (i+1)) :
    ∀ j ≤ m, (B^j) g ∈ K j := by
  intro j hj
  induction j with
  | zero => simpa
  | succ j ih =>
    rw [pow_succ', ContinuousLinearMap.mul_apply]
    exact hs j hj _ (ih (by omega))

/-- Put T = (I-P) A^(a+1), B = A - ΔA. The constant term cancels too. -/
theorem defect_expansion (A B T : E →L[ℝ] E) (g : E) (c : ℕ → ℝ) (m : ℕ)
    (hk : ∀ j < m, T ((B^j) g) = 0) :
    T (∑ j ∈ Finset.range m, c j • ((A^j) g)) =
      ∑ j ∈ Finset.range m, c j •
        ∑ i ∈ Finset.range j, (T * A^(j-1-i)) ((A-B) ((B^i) g)) := by
  rw [map_sum]
  refine Finset.sum_congr rfl fun j hj => ?_
  rw [map_smul]
  congr 1
  calc
    T ((A^j) g) = T ((A^j - B^j) g) := by
      rw [ContinuousLinearMap.sub_apply, map_sub, hk j (Finset.mem_range.mp hj), sub_zero]
    _ = _ := by
      rw [power_difference, ContinuousLinearMap.sum_apply, map_sum]
      simp only [ContinuousLinearMap.mul_apply]

theorem defect_estimate (A B T : E →L[ℝ] E) (g : E) (c : ℕ → ℝ) (m : ℕ)
    (hk : ∀ j < m, T ((B^j) g) = 0) {M : ℝ} (hd : ‖A-B‖ ≤ M) :
    ‖T (∑ j ∈ Finset.range m, c j • ((A^j) g))‖ ≤
      M * ∑ j ∈ Finset.range m, |c j| *
        ∑ i ∈ Finset.range j, ‖T * A^(j-1-i)‖ * ‖(B^i) g‖ := by
  rw [defect_expansion A B T g c m hk, Finset.mul_sum]
  refine (norm_sum_le _ _).trans (Finset.sum_le_sum ?_)
  intro j _
  rw [norm_smul, Real.norm_eq_abs, mul_left_comm M, Finset.mul_sum]
  apply mul_le_mul_of_nonneg_left _ (abs_nonneg _)
  refine (norm_sum_le _ _).trans (Finset.sum_le_sum ?_)
  intro i _
  have ha := ((A-B).le_opNorm ((B^i) g)).trans (mul_le_mul_of_nonneg_right hd (norm_nonneg _))
  exact ((T * A^(j-1-i)).le_opNorm _).trans
    ((mul_le_mul_of_nonneg_left ha (norm_nonneg _)).trans_eq (by ring))

end TTsDGMRES
