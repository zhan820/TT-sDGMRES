import TTsDGMRES.BTTSExpansion

/-! Exponential generating bound after scaling every edge by t. -/
noncomputable section
open scoped Classical
namespace TTsDGMRES.BTTS
variable {p h k P : ℕ}

lemma position_sum (p : ℕ) : (∑ i : Fin p, (i.val:ℝ)) = p*((p:ℝ)-1)/2 := by
  induction p with
  | zero => simp
  | succ n ih =>
    rw [Fin.sum_univ_castSucc]
    simp only [Fin.val_castSucc,Fin.val_last,ih,Nat.cast_succ]
    ring

lemma slot_sum (p h : ℕ) (v : ℝ) :
    (∑ a : Slot p h, (a.1.val:ℝ) * v) = h*v*p*((p:ℝ)-1)/2 := by
  rw [Fintype.sum_prod_type]
  change (∑ i : Fin p, ∑ _ : Fin h, (i.val:ℝ)*v) = _
  simp only [Finset.sum_const,Finset.card_univ,Fintype.card_fin,nsmul_eq_mul,
    ← Finset.mul_sum,← Finset.sum_mul,position_sum]
  ring

lemma all_weights (p h : ℕ) {v : ℝ} (hv : 0 ≤ v) :
    (∑ g : Diagram p h, v^(edges g).card) ≤ Real.exp (h*v*p*((p:ℝ)-1)/2) := by
  simp_rw [← weight]
  rw [← Fintype.prod_sum (fun a (u : Pick a) => token a u v),
    ← slot_sum p h v,Real.exp_sum]
  have e (a : Slot p h) : ∑ u, token a u v = 1 + (a.1.val:ℝ)*v := by
    rw [Fintype.sum_option]
    simp [token]
  simp only [e]
  apply Finset.prod_le_prod
  · intro a _; positivity
  · intro a _; rw [add_comm]; exact Real.add_one_le_exp _

lemma marked_bound {v t : ℝ} (hv : 0 ≤ v) (ht : 1 ≤ t)
    (hp : 0 < P) (g : Diagram (2*k) h) :
    t^k * (∑ b : Labels (2*k) P, if full g ∧ fits g b then v^(edges g).card else 0) ≤
      (P:ℝ)^k * (t*v)^(edges g).card := by
  have ht' : 0 < t := by linarith
  by_cases hg : full g
  · have he : k ≤ (edges g).card := by have := edges_lower hg; omega
    have hl : ((labels g P).card : ℝ) ≤ (P:ℝ)^k := by exact_mod_cast label_bound hg hp rfl
    simp only [hg,true_and,← Finset.sum_filter,Finset.sum_const,nsmul_eq_mul,
      ← mul_assoc, mul_pow]
    rw [mul_comm (t^k)]
    exact mul_le_mul_of_nonneg_right (mul_le_mul hl (pow_le_pow_right₀ ht he)
      (by positivity) (by positivity)) (by positivity)
  · simp only [hg,false_and,if_false,Finset.sum_const_zero,mul_zero]
    positivity

theorem tilted_bound (h k : ℕ) {v t : ℝ} (hv : 0 ≤ v) (ht : 1 ≤ t)
    (hp : 0 < P) :
    t^k * (∑ b : Labels (2*k) P, central b h v) ≤
      (P:ℝ)^k * Real.exp (h*(t*v)*(2*k:ℕ)*(((2*k:ℕ):ℝ)-1)/2) := by
  simp_rw [central_expansion]
  rw [Finset.sum_comm,Finset.mul_sum]
  refine (Finset.sum_le_sum (fun g _ => marked_bound hv ht hp g)).trans ?_
  rw [← Finset.mul_sum]
  exact mul_le_mul_of_nonneg_left (all_weights _ _ (mul_nonneg (by linarith) hv)) (by positivity)

def comparison (k P h : ℕ) (R : ℝ) : ℝ :=
  (∑ b : Labels (2*k) P, central b h (2/R)) / (P:ℝ)^(2*k)

/-- The exact central-moment polynomial of the comparison variables satisfies
the target bound. Only here is the condition R ≥ 2h(2k-1) used. -/
theorem count_bound (hp : 0 < P) (hk : 1 ≤ k) (hh : 0 < h) {R : ℝ}
    (hr : 2*h*(2*(k:ℝ)-1) ≤ R) :
    comparison k P h R ≤ (2*Real.exp 1*h*(2*(k:ℝ)-1)/((P:ℝ)*R))^k := by
  have hk' : 1 ≤ (k:ℝ) := by exact_mod_cast hk
  have hh' : 0 < (h:ℝ) := by exact_mod_cast hh
  have hp' : 0 < (P:ℝ) := by exact_mod_cast hp
  have hz : 0 < 2*(k:ℝ)-1 := by linarith
  have ha : 0 < 2*h*(2*(k:ℝ)-1) := by positivity
  have hr' : 0 < R := ha.trans_le hr
  let t := R/(2*h*(2*(k:ℝ)-1))
  have ht : 1 ≤ t := (one_le_div ha).mpr hr
  have ht' : 0 < t := by linarith
  have he : h*(t*(2/R))*(2*k:ℕ)*(((2*k:ℕ):ℝ)-1)/2 = (k:ℝ)*1 := by
    unfold t
    push_cast
    field_simp
  have hb := tilted_bound h k (show 0 ≤ 2/R by positivity) ht hp
  rw [he,Real.exp_nat_mul] at hb
  apply le_of_mul_le_mul_left _ (pow_pos ht' k)
  unfold comparison
  rw [← mul_div_assoc]
  refine (div_le_div_of_nonneg_right hb (by positivity)).trans ?_
  rw [pow_mul,← mul_pow,← div_pow,← mul_pow]
  apply le_of_eq
  congr 1
  unfold t
  field_simp

end TTsDGMRES.BTTS
