import TTsDGMRES.BTTSCount
import TTsDGMRES.BTTSBlock

/-! Recover the ordered graph product from ordinary univariate moments
by grouping positions that have the same block index. -/
noncomputable section
open MeasureTheory ProbabilityTheory
namespace TTsDGMRES.BTTS
variable {p h P : ℕ}

/-- r is represented by v = 2/r. -/
def rising (v : ℝ) (m : ℕ) := ∏ i ∈ Finset.range m, (1 + i * v)
def copies (b : Labels p P) (s : Finset (Fin p)) (a : Fin P) :=
  s.filter (fun i => b i = a)

lemma ordered_product (s : Finset (Fin p)) (v : ℝ) :
    (∏ j ∈ s, (1 + ((s.filter fun i => i < j).card:ℝ) * v)) = rising v s.card := by
  induction s using Finset.induction_on_max with
  | h0 => simp [rising]
  | step a s ha ih =>
    have hn : a ∉ s := fun h => (ha _ h).false
    have h0 : (insert a s).filter (fun i => i < a) = s := by
      rw [Finset.filter_insert,if_neg (lt_irrefl _),Finset.filter_true_of_mem ha]
    rw [Finset.prod_insert hn,h0,Finset.card_insert_of_notMem hn]
    have he (j : Fin p) (hj : j ∈ s) :
        (insert a s).filter (fun i => i < j) = s.filter (fun i => i < j) := by
      rw [Finset.filter_insert, if_neg (ha j hj).not_gt]
    have ht : (∏ j ∈ s, (1 + (((insert a s).filter fun i => i < j).card:ℝ) * v)) =
        rising v s.card := by
      refine Eq.trans (Finset.prod_congr rfl ?_) ih
      intro j hj; rw [he j hj]
    rw [ht]
    unfold rising
    rw [Finset.prod_range_succ,mul_comm]

lemma previous_count (b : Labels p P) (K : Finset (Fin p)) (j : Fin p) (a : Fin P)
    (ha : b j = a) (v : ℝ) :
    (∑ i : Fin j.val, if b j = b (earlier j i) ∧ earlier j i ∉ K then v else 0) =
    (((copies b Kᶜ a).filter fun i => i < j).card:ℝ) * v := by
  rw [← Finset.sum_filter,Finset.sum_const,nsmul_eq_mul]
  congr 2
  refine Finset.card_bij (fun i _ => earlier j i) ?_ ?_ ?_
  · intro i hi
    have he := (Finset.mem_filter.mp hi).2
    exact Finset.mem_filter.mpr ⟨Finset.mem_filter.mpr
      ⟨Finset.mem_compl.mpr he.2,he.1.symm.trans ha⟩, i.isLt⟩
  · intro i _ l _ h
    exact Fin.ext (congrArg (@Fin.val p) h)
  · intro i hi
    obtain ⟨ht,hi'⟩ := Finset.mem_filter.mp hi
    obtain ⟨hu,hb⟩ := Finset.mem_filter.mp ht
    exact ⟨⟨i.val,hi'⟩, Finset.mem_filter.mpr ⟨Finset.mem_univ _,ha.trans hb.symm,
      Finset.mem_compl.mp hu⟩, rfl⟩

theorem raw_by_block (b : Labels p P) (K : Finset (Fin p)) (h : ℕ) (v : ℝ) :
    raw b K h v = ∏ a, (rising v (copies b Kᶜ a).card)^h := by
  unfold raw
  rw [← Finset.prod_fiberwise _ b]
  refine Finset.prod_congr rfl fun a _ => ?_
  rw [← ordered_product, ← Finset.prod_pow]
  refine Finset.prod_congr rfl fun j hj => ?_
  rw [previous_count b K j a (Finset.mem_filter.mp hj).2]

lemma grouped_product (b : Labels p P) (s : Finset (Fin p)) (Y : Fin P → ℝ) :
    (∏ j ∈ s, Y (b j)) = ∏ a, (Y a) ^ (copies b s a).card := by
  rw [← Finset.prod_fiberwise' s b Y]
  simp only [Finset.prod_const,copies]

variable {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω}

theorem raw_moment {Y : Fin P → Ω → ℝ} (hi : iIndepFun Y μ)
    (hm : ∀ i, Measurable (Y i)) {v : ℝ}
    (hy : ∀ i n, (∫ w, Y i w ^ n ∂μ) = (rising v n)^h)
    (b : Labels p P) (K : Finset (Fin p)) :
    (∫ w, ∏ j ∈ Kᶜ, Y (b j) w ∂μ) = raw b K h v := by
  have he (w : Ω) := grouped_product b Kᶜ (fun i => Y i w)
  simp_rw [he]
  rw [raw_by_block]
  let f := fun a (y : ℝ) => y^(copies b Kᶜ a).card
  have hf (i) : Measurable (f i) := by unfold f; fun_prop
  rw [hi.integral_fun_prod_comp (f := f) (fun i => (hm i).aemeasurable)
    (fun i => (hf i).aestronglyMeasurable)]
  exact Finset.prod_congr rfl fun i _ => hy i _

lemma rising_pos (n : ℕ) {v : ℝ} (hv : 0 ≤ v) : 0 < rising v n :=
  Finset.prod_pos fun i _ => by positivity

omit [MeasurableSpace Ω] in
lemma product_center (b : Labels p P) (Y : Fin P → Ω → ℝ) (w : Ω) :
    (∏ j, (Y (b j) w - 1)) =
      ∑ K : Finset (Fin p), (-1:ℝ)^K.card * ∏ j ∈ Kᶜ, Y (b j) w := by
  rw [Finset.prod_sub (fun j => Y (b j) w) (fun _ => (1:ℝ))]
  simp [Finset.compl_eq_univ_sdiff]

theorem central_moment {Y : Fin P → Ω → ℝ} (hi : iIndepFun Y μ)
    (hm : ∀ i, Measurable (Y i)) {v : ℝ} (hv : 0 ≤ v)
    (hy : ∀ i n, (∫ w, Y i w ^ n ∂μ) = (rising v n)^h)
    (b : Labels p P) :
    Integrable (fun w => ∏ j, (Y (b j) w - 1)) μ ∧
    (∫ w, ∏ j, (Y (b j) w - 1) ∂μ) = central b h v := by
  have hp (K : Finset (Fin p)) : 0 < raw b K h v := by
    rw [raw_by_block]
    exact Finset.prod_pos fun _ _ => pow_pos (rising_pos _ hv) _
  have hint (K : Finset (Fin p)) :
      Integrable (fun w => (-1:ℝ)^K.card * ∏ j ∈ Kᶜ, Y (b j) w) μ := by
    apply Integrable.const_mul
    by_contra hn
    have hu := raw_moment hi hm hy b K
    rw [integral_undef hn] at hu
    exact (hp K).ne hu
  simp_rw [product_center b Y]
  refine ⟨int_sum hint,?_⟩
  rw [sum_int hint]
  exact Finset.sum_congr rfl fun K _ => by rw [integral_const_mul,raw_moment hi hm hy]

theorem comparison_exact {Y : Fin P → Ω → ℝ} (hp : 0 < P) (hi : iIndepFun Y μ)
    (hm : ∀ i, Measurable (Y i)) {R : ℝ} (hr : 0 < R)
    (hy : ∀ i n, (∫ w, Y i w ^ n ∂μ) = (rising (2/R) n)^h) (k : ℕ) :
    (∫ w, ((stacked Y w - 1)^2)^k ∂μ) = comparison k P h R := by
  have h' (w : Ω) : ((stacked Y w - 1)^2)^k =
      (∑ b : Labels (2*k) P, ∏ j, (Y (b j) w - 1)) / (P:ℝ)^(2*k) := by
    have e : stacked Y w - 1 = (∑ i, (Y i w - 1)) / (P:ℝ) := by
      have hpp : 0 < (P:ℝ) := by exact_mod_cast hp
      simp only [stacked,Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ,
        Fintype.card_fin,nsmul_eq_mul,mul_one]
      field_simp
    rw [e,← pow_mul,div_pow,Fintype.sum_pow]
  have hs (b : Labels (2*k) P) := central_moment hi hm (show 0 ≤ 2/R by positivity) hy b
  simp_rw [h']
  rw [integral_div,sum_int (fun b => (hs b).1)]
  unfold comparison
  exact congrArg (fun a : ℝ => a/(P:ℝ)^(2*k)) (Finset.sum_congr rfl fun b _ => (hs b).2)

end TTsDGMRES.BTTS
