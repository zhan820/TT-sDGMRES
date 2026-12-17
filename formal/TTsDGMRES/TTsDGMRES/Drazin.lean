import TTsDGMRES.Direct

/-! The identities of (2.1) suffice for the decomposition. No assumption
that the spectral projector is orthogonal, and no assumption that A is normal. -/
noncomputable section
namespace TTsDGMRES
variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
  {A D : E →L[ℝ] E} {a : ℕ}

structure Drazin (A D : E →L[ℝ] E) (a : ℕ) : Prop where
  comm : Commute A D
  outer : D * A * D = D
  indexLaw : A ^ (a+1) * D = A ^ a

def stable (A : E →L[ℝ] E) (a : ℕ) := LinearMap.range (A ^ a).toLinearMap

theorem tr_formula (A : E →L[ℝ] E) (a : ℕ) (b x : E) :
    trRes A a b x = (A ^ a) b - (A ^ (a+1)) x := by
  rw [trRes, map_sub, pow_succ, ContinuousLinearMap.mul_apply]

theorem invisible (A : E →L[ℝ] E) (a : ℕ) (b x z : E) (hz : (A ^ a) z = 0) :
    trRes A a b (x + z) = trRes A a b x := by
  rw [shift, pow_succ', ContinuousLinearMap.mul_apply, hz, map_zero, sub_zero]

namespace Drazin
variable (h : Drazin A D a)
include h

theorem idem : (A * D) * (A * D) = A * D := by
  rw [mul_assoc A D, ← mul_assoc D A, h.outer]

theorem pow_proj (n : ℕ) : A ^ (n+1) * D ^ (n+1) = A * D := by
  rw [← h.comm.mul_pow]
  induction n with
  | zero => simp
  | succ n ih => rw [pow_succ (A*D) (n+1), ih, h.idem]

theorem pow_inverse : D ^ (a+1) * A ^ (a+1) = A * D := by
  rw [← h.comm.symm.mul_pow, h.comm.eq.symm, h.comm.mul_pow, h.pow_proj]

theorem left_inverse : D ^ (a+1) * A ^ a = D := by
  rw [← h.indexLaw, ← mul_assoc, h.pow_inverse, h.comm.eq, h.outer]

theorem in_stable (x : E) : (A * D) x ∈ stable A a := by
  rw [← h.pow_proj a, pow_succ A]
  exact ⟨A ((D ^ (a+1)) x), rfl⟩

theorem target_mem (b : E) : D b ∈ stable A a := by
  have he : (A * D) * D = D := h.comm.eq.symm ▸ h.outer
  have hh := h.in_stable (D b)
  rwa [← ContinuousLinearMap.mul_apply, he] at hh

theorem preserves (x : E) : (A ^ a) ((A*D) x) = (A ^ a) x := by
  rw [← ContinuousLinearMap.mul_apply, ← mul_assoc, ← pow_succ, h.indexLaw]

theorem fixed {x : E} (hx : x ∈ stable A a) : (A * D) x = x := by
  obtain ⟨v, hv⟩ := hx
  change (A ^ a) v = x at hv
  rw [← hv, ← ContinuousLinearMap.mul_apply, mul_assoc, (h.comm.symm.pow_right a).eq,
      ← mul_assoc, ← pow_succ', h.indexLaw]

/-- (4.32) gives the range and kernel components and their uniqueness. -/
theorem split (x : E) :
    (A*D) x ∈ stable A a ∧ (A ^ a) (x - (A*D) x) = 0 ∧
    ∀ v ∈ stable A a, ∀ z, (A ^ a) z = 0 → v + z = x → v = (A*D) x ∧ z = x - (A*D) x := by
  refine ⟨h.in_stable _, by rw [map_sub, h.preserves, sub_self], ?_⟩
  intro v hv z hz hsum
  have hkill : (A*D) z = 0 := by
    rw [← h.pow_inverse, ContinuousLinearMap.mul_apply, pow_succ' A,
        ContinuousLinearMap.mul_apply, hz, map_zero, map_zero]
  rw [← hsum, map_add, h.fixed hv, hkill, add_zero]
  exact ⟨rfl, by abel⟩

theorem preserves_residual (b x : E) : trRes A a b ((A*D) x) = trRes A a b x := by
  have hv := invisible A a b ((A*D) x) (x - (A*D) x) (h.split x).2.1
  rw [add_sub_cancel] at hv
  exact hv.symm

theorem target_eq (b : E) : (A ^ (a+1)) (D b) = (A ^ a) b := by
  rw [← ContinuousLinearMap.mul_apply, h.indexLaw]

theorem projected_error (b x : E) :
    (A ^ (a+1)) ((A*D) x - D b) = -trRes A a b x := by
  rw [map_sub, h.target_eq, ← h.preserves_residual b x, tr_formula, neg_sub]

theorem range_inverse (b x : E) :
    (A*D) x - D b = -(D ^ (a+1)) (trRes A a b x) := by
  rw [tr_formula, map_sub, neg_sub, ← ContinuousLinearMap.mul_apply, h.pow_inverse,
      ← ContinuousLinearMap.mul_apply, h.left_inverse]

theorem unique (b x : E) (hx : x ∈ stable A a) :
    (A ^ (a+1)) x = (A ^ a) b ↔ x = D b := by
  constructor
  · intro he
    have hx' := h.range_inverse b x
    rw [h.fixed hx, tr_formula, he, sub_self, map_zero, neg_zero] at hx'
    exact sub_eq_zero.mp hx'
  · rintro rfl
    exact h.target_eq _

/-- (4.39) with the actual projection error, not a zero-error idealization. -/
theorem output_decomposition (b x d out : E) :
    out - D b = -(D ^ (a+1)) (trRes A a b x) +
      ((A*D) d + (out - (A*D) (x + d))) := by
  rw [← h.range_inverse, map_add]
  abel

end Drazin

/-- (4.35), linearity on the *actual* finite sum for any projection N. -/
theorem basis_components (N : E →L[ℝ] E) {m : ℕ} (x d : E)
    (v : Fin m → E) (y : Fin m → ℝ) :
    N (x + ∑ i, y i • v i + d) = N x + ∑ i, y i • N (v i) + N d := by
  simp only [map_add, map_sum, map_smul]

end TTsDGMRES
