import TTsDGMRES.BTTSGaussian

/-! A deterministic quarter-net chosen before drawing the sketch. -/
noncomputable section
open MeasureTheory Metric
namespace TTsDGMRES.BTTS
variable {q : ℕ}

def packing (s : Finset (Space q)) : Prop :=
  (∀ x ∈ s, ‖x‖ = 1) ∧ ∀ x ∈ s, ∀ y ∈ s, x ≠ y → 1/4 < dist x y

theorem packing_size {s : Finset (Space q)} (h : packing s) : s.card ≤ 9^q := by
  let V := (volume : Measure (Space q))
  let f := fun x : Space q => closedBall x (1/8)
  have hd : (↑s : Set (Space q)).PairwiseDisjoint f := by
    intro x hx y hy hxy
    exact closedBall_disjoint_closedBall (by linarith only [h.2 x hx y hy hxy])
  have hsub : (⋃ x ∈ s, f x) ⊆ closedBall (0 : Space q) (9/8) := by
    intro z hz
    obtain ⟨x,hx⟩ := Set.mem_iUnion.mp hz
    obtain ⟨ht,ht'⟩ := Set.mem_iUnion.mp hx
    have hxz := mem_closedBall.mp ht'
    have he : dist x 0 = 1 := by rw [dist_zero_right,h.1 x ht]
    exact mem_closedBall.mpr (by linarith only [dist_triangle z x 0,hxz,he])
  have hv := measureReal_mono (μ := V) hsub measure_closedBall_lt_top.ne
  rw [measureReal_biUnion_finset hd (fun _ _ => measurableSet_closedBall)
        (fun _ _ => measure_closedBall_lt_top.ne)] at hv
  have h8 (x : Space q) := Measure.addHaar_real_closedBall V x (show (0:ℝ) ≤ 1/8 by norm_num)
  rw [Measure.addHaar_real_closedBall V _ (show (0:ℝ) ≤ 9/8 by norm_num)] at hv
  simp only [f,h8,finrank_euclideanSpace,Fintype.card_fin,Finset.sum_const,nsmul_eq_mul] at hv
  have hp : 0 < V.real (ball (0 : Space q) 1) :=
    ENNReal.toReal_pos (measure_ball_pos V _ zero_lt_one).ne' measure_ball_lt_top.ne
  have hs : (s.card : ℝ) ≤ (9:ℝ)^q := by
    apply le_of_mul_le_mul_right _ (show 0 < (1/8:ℝ)^q * V.real (ball (0 : Space q) 1)
      from mul_pos (pow_pos (by norm_num) _) hp)
    rw [← mul_assoc ((9:ℝ)^q),← mul_pow,show (9:ℝ)*(1/8) = 9/8 by norm_num]
    exact hv
  exact_mod_cast hs

theorem quarter_net (q : ℕ) : ∃ s : Finset (Space q),
    s.card ≤ 9^q ∧ (∀ x ∈ s, ‖x‖ = 1) ∧
    ∀ z : Space q, ‖z‖ = 1 → ∃ x ∈ s, ‖z-x‖ ≤ 1/4 := by
  classical
  let P := fun m => ∃ s : Finset (Space q), packing s ∧ s.card = m
  have h0 : P 0 := ⟨∅,by simp [packing]⟩
  obtain ⟨s,h,he⟩ := Nat.findGreatest_spec (Nat.zero_le (9^q)) h0
  refine ⟨s,packing_size h,h.1,?_⟩
  intro z hz
  by_contra! hf
  have hn : z ∉ s := fun hz' => by have h' := hf z hz'; norm_num at h'
  have ht : packing (insert z s) := by
    constructor
    · intro x hx
      rcases Finset.mem_insert.mp hx with rfl | hx
      · exact hz
      · exact h.1 _ hx
    · intro x hx y hy hxy
      rcases Finset.mem_insert.mp hx with hx' | hx'
      · subst x
        rcases Finset.mem_insert.mp hy with hy' | hy'
        · exact False.elim (hxy hy'.symm)
        · rw [dist_eq_norm]; exact hf y hy'
      · rcases Finset.mem_insert.mp hy with hy' | hy'
        · subst y; rw [dist_comm,dist_eq_norm]; exact hf x hx'
        · exact h.2 x hx' y hy' hxy
  have hn' := Nat.le_findGreatest (P := P) (packing_size ht) ⟨_,ht,rfl⟩
  rw [Finset.card_insert_of_notMem hn,← he] at hn'
  exact Nat.not_succ_le_self _ hn'

def ray (H : Form q) (x : Space q) := quad H x.ofLp

lemma ray_cont (H : Form q) : Continuous (ray H) := by
  unfold ray quad
  fun_prop

lemma ray_hom (H : Form q) (c : ℝ) (x : Space q) :
    ray H (c • x) = c^2 * ray H x := by
  simp only [ray,quad, PiLp.smul_apply,smul_eq_mul,Finset.mul_sum]
  refine Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => ?_
  ring

/-- The constants 8 and 1 in this polarization balance the errors
8*(1/4) and 1*(1+1). -/
lemma ray_difference (H : Form q) (z w : Space q) :
    ray H ((8:ℝ) • (z-w) + (z+w)) - ray H ((8:ℝ) • (z-w) - (z+w)) =
    32*(ray H z - ray H w) := by
  simp only [ray,quad, PiLp.smul_apply,PiLp.add_apply,PiLp.sub_apply,smul_eq_mul,
    ← Finset.sum_sub_distrib,Finset.mul_sum]
  refine Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => ?_
  ring

lemma ray_control (H : Form q) (z : Space q) (hm : ∀ y, ‖y‖ = 1 → |ray H y| ≤ |ray H z|)
    (x : Space q) : |ray H x| ≤ |ray H z| * ‖x‖^2 := by
  by_cases h : x = 0
  · subst x; simp [ray,quad]
  have hp := norm_pos_iff.mpr h
  have hh := hm (‖x‖⁻¹ • x) (by rw [norm_smul,Real.norm_eq_abs,abs_inv,
    abs_of_nonneg hp.le,inv_mul_cancel₀ hp.ne'])
  rw [ray_hom,abs_mul,abs_of_nonneg (sq_nonneg _),inv_pow,inv_mul_le_iff₀ (by positivity)]
    at hh
  exact hh.trans_eq (mul_comm _ _)

theorem ray_net_point (H : Form q) (z w : Space q) (hz : ‖z‖ = 1) (hw : ‖w‖ = 1)
    (hm : ∀ y, ‖y‖ = 1 → |ray H y| ≤ |ray H z|) (hd : ‖z-w‖ ≤ 1/4) :
    |ray H z| ≤ 2 * |ray H w| := by
  let u := (8:ℝ) • (z-w)
  let v := z+w
  have hu : ‖u‖ ≤ 2 := by
    rw [show u = (8:ℝ) • (z-w) by rfl,norm_smul,Real.norm_eq_abs,abs_of_pos (by norm_num : (0:ℝ)<8)]
    linarith
  have hv : ‖v‖ ≤ 2 := (norm_add_le z w).trans (by linarith)
  have hs : ‖u+v‖^2 + ‖u-v‖^2 ≤ 16 := by
    rw [norm_add_sq_real,norm_sub_sq_real]
    linarith only [pow_le_pow_left₀ (norm_nonneg u) hu 2, pow_le_pow_left₀ (norm_nonneg v) hv 2]
  have ha := (abs_sub (ray H (u+v)) (ray H (u-v))).trans
    (add_le_add (ray_control H z hm (u+v)) (ray_control H z hm (u-v)))
  rw [← mul_add,ray_difference H z w,abs_mul,abs_of_pos (by norm_num : (0:ℝ)<32)] at ha
  linarith only [ha,mul_le_mul_of_nonneg_left hs (abs_nonneg (ray H z)),
    abs_sub_abs_le_abs_sub (ray H z) (ray H w)]

theorem ray_max (H : Form q) (hq : 0 < q) :
    ∃ z : Space q, ‖z‖ = 1 ∧ ∀ y : Space q, ‖y‖ = 1 → |ray H y| ≤ |ray H z| := by
  have hn : (sphere (0 : Space q) 1).Nonempty := by
    refine ⟨vec (axis ⟨0,hq⟩),?_⟩
    rw [mem_sphere,dist_zero_right]
    have e := vec_norm (axis (d := q) ⟨0,hq⟩)
    rw [mass_axis] at e
    nlinarith [norm_nonneg (vec (axis (d := q) ⟨0,hq⟩))]
  obtain ⟨z,hz,hm⟩ := (isCompact_sphere _ _).exists_isMaxOn hn (ray_cont H).abs.continuousOn
  refine ⟨z,by simpa using hz,?_⟩
  intro y hy
  exact hm (show y ∈ sphere (0 : Space q) 1 by simpa using hy)

end TTsDGMRES.BTTS
