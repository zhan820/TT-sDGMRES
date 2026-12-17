import TTsDGMRES.Drazin

noncomputable section
namespace TTsDGMRES
variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
  {A D : E →L[ℝ] E} {a : ℕ}

omit [InnerProductSpace ℝ E] in
/-- The sum of the actual stepwise TT errors, for arbitrary window length n.
term j = h_{j,i} v_j, w 0 = u_i, w n = w_i. -/
theorem round_chain (n : ℕ) (w term : ℕ → E) (R : E → E)
    (hr : ∀ j < n, w (j+1) = R (w j - term j)) :
    w n = w 0 - ∑ j ∈ Finset.range n, term j +
      ∑ j ∈ Finset.range n, (R (w j - term j) - (w j - term j)) := by
  have he : ∑ j ∈ Finset.range n, (R (w j - term j) - (w j - term j)) =
      ∑ j ∈ Finset.range n, ((w (j+1) - w j) + term j) := by
    refine Finset.sum_congr rfl fun j hj => ?_
    rw [← hr j (Finset.mem_range.mp hj)]
    abel
  rw [he, Finset.sum_add_distrib, Finset.sum_range_sub]
  abel

namespace Drazin
variable (h : Drazin A D a)
include h

theorem commute_null (x : E) : (A x - (A*D) (A x)) = A (x - (A*D) x) := by
  rw [map_sub, ← ContinuousLinearMap.mul_apply (A*D) A, mul_assoc A D A, h.comm.eq.symm]
  rfl

/-- (4.34). The scale may be either real normalization used in the manuscript. -/
theorem basis_leak (n : ℕ) (w term : ℕ → E) (R : E → E)
    (hr : ∀ j < n, w (j+1) = R (w j - term j)) (v vNext : E)
    (scale : ℝ) (hs : scale • vNext = w n) :
    let N := (1 : E →L[ℝ] E) - A*D
    scale • N vNext = A (N v) - ∑ j ∈ Finset.range n, N (term j) +
      N (w 0 - A v) + ∑ j ∈ Finset.range n, N (R (w j - term j) - (w j - term j)) := by
  let N := (1 : E →L[ℝ] E) - A*D
  have hn : A (N v) = N (A v) := (h.commute_null v).symm
  change scale • N vNext = A (N v) - _ + _ + _
  rw [← map_smul, hs, round_chain n w term R hr, map_add, map_sub, map_sum,
    map_sum, hn, map_sub]
  abel

/-- Given the two actions of the shifted sign, (4.36) follows. -/
theorem sign_projection (sign : E →L[ℝ] E)
    (hp : ∀ v ∈ stable A a, sign v = v)
    (hn : ∀ v, (A ^ a) v = 0 → sign v = -v) (x : E) :
    (1/2 : ℝ) • (x + sign x) = (A*D) x := by
  have he := hn _ (h.split x).2.1
  rw [map_sub, hp _ (h.in_stable x)] at he
  have he' := sub_eq_iff_eq_add.mp he
  rw [he']
  module

/-- A concrete obstruction to inferring solution accuracy from residual tests. -/
theorem invisible_error (b z : E) (hz : (A ^ a) z = 0) :
    trRes A a b (D b + z) = 0 ∧ ‖D b + z - D b‖ = ‖z‖ := by
  rw [invisible A a b (D b) z hz, tr_formula, h.target_eq, sub_self, add_sub_cancel_left]
  exact ⟨rfl,rfl⟩
end Drazin
end TTsDGMRES
