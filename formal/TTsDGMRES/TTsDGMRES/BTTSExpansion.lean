import TTsDGMRES.BTTSGraph

/-! Exact inclusion-exclusion. K below consists of *omitted* factors.
Signs are therefore (-1)^|K|. -/
noncomputable section
open scoped Classical
namespace TTsDGMRES.BTTS
variable {p h P : ℕ}

def token (a : Slot p h) (u : Pick a) (v : ℝ) := if u ≠ none then v else 1
def piece (b : Labels p P) (K : Finset (Fin p)) (v : ℝ) (a : Slot p h) (u : Pick a) :=
  if same b a u ∧ ∀ i ∈ ends a u, i ∉ K then token a u v else 0
def raw (b : Labels p P) (K : Finset (Fin p)) (h : ℕ) (v : ℝ) : ℝ :=
  ∏ j ∈ Kᶜ, (1 + ∑ i : Fin j.val,
    if b j = b (earlier j i) ∧ earlier j i ∉ K then v else 0)^h
def central (b : Labels p P) (h : ℕ) (v : ℝ) : ℝ :=
  ∑ K : Finset (Fin p), (-1:ℝ) ^ K.card * raw b K h v

lemma weight (g : Diagram p h) (v : ℝ) :
    (∏ a, token a (g a) v) = v ^ (edges g).card := by
  unfold token edges
  rw [← Finset.prod_filter,Finset.prod_const]

lemma piece_product (b : Labels p P) (K : Finset (Fin p)) (v : ℝ) (g : Diagram p h) :
    (∏ a, piece b K v a (g a)) =
    if fits g b ∧ K ⊆ (touched g)ᶜ then v^(edges g).card else 0 := by
  have he : (fits g b ∧ K ⊆ (touched g)ᶜ) ↔
      ∀ a, same b a (g a) ∧ ∀ i ∈ ends a (g a), i ∉ K := by
    constructor
    · rintro ⟨hf,hs⟩ a
      exact ⟨hf a,fun i hi hi' => Finset.mem_compl.mp (hs hi')
        (Finset.mem_biUnion.mpr ⟨a,Finset.mem_univ _,hi⟩)⟩
    · intro ha
      refine ⟨fun a => (ha a).1,fun i hi => Finset.mem_compl.mpr ?_⟩
      intro he'
      obtain ⟨a,_,ha'⟩ := Finset.mem_biUnion.mp he'
      exact (ha a).2 i ha' hi
  split
  · rename_i ht
    rw [← weight]
    exact Finset.prod_congr rfl fun a _ => if_pos (he.mp ht a)
  · rename_i ht
    rw [he,not_forall] at ht
    obtain ⟨a,ha⟩ := ht
    exact Finset.prod_eq_zero (Finset.mem_univ a) (if_neg ha)

lemma piece_sum (b : Labels p P) (K : Finset (Fin p)) (v : ℝ) (a : Slot p h) :
    (∑ u, piece b K v a u) =
    if a.1 ∈ Kᶜ then 1 + ∑ i : Fin a.1.val,
      if b a.1 = b (earlier a.1 i) ∧ earlier a.1 i ∉ K then v else 0 else 1 := by
  rw [Fintype.sum_option]
  by_cases ht : a.1 ∈ K
  · simp [piece,same,ends,token,ht]
  · simp [piece,same,ends,token,ht]

theorem raw_expansion (b : Labels p P) (K : Finset (Fin p)) (h : ℕ) (v : ℝ) :
    raw b K h v = ∑ g : Diagram p h,
      if fits g b ∧ K ⊆ (touched g)ᶜ then v^(edges g).card else 0 := by
  simp_rw [← piece_product]
  rw [← Fintype.prod_sum,Fintype.prod_prod_type]
  simp only [piece_sum]
  let f := fun j : Fin p => 1 + ∑ i : Fin j.val,
    if b j = b (earlier j i) ∧ earlier j i ∉ K then v else 0
  change (∏ j ∈ Kᶜ, f j ^ h) = ∏ j, ∏ _ : Fin h, if j ∈ Kᶜ then f j else 1
  have h1 (j : Fin p) : (if j ∈ Kᶜ then f j else 1)^h = if j ∈ Kᶜ then f j^h else 1 := by
    split <;> simp
  simp only [Finset.prod_const,Finset.card_univ,Fintype.card_fin,h1,
    Finset.prod_ite_mem,Finset.univ_inter]

lemma omitted_sum (L : Finset (Fin p)) :
    (∑ K : Finset (Fin p), if K ⊆ Lᶜ then (-1:ℝ)^K.card else 0) =
    if L = Finset.univ then 1 else 0 := by
  have hf : Finset.univ.filter (fun K : Finset (Fin p) => K ⊆ Lᶜ) = Lᶜ.powerset := by
    ext K; simp
  rw [← Finset.sum_filter,hf]
  have hi := Finset.sum_pow_mul_eq_add_pow (-1:ℝ) 1 (Lᶜ)
  simp only [one_pow,mul_one,neg_add_cancel] at hi
  rw [hi]
  split
  · subst L; simp
  · rename_i hn
    exact zero_pow (by simpa using hn)

theorem central_expansion (b : Labels p P) (h : ℕ) (v : ℝ) :
    central b h v = ∑ g : Diagram p h, if full g ∧ fits g b then v^(edges g).card else 0 := by
  simp only [central,raw_expansion,Finset.mul_sum]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun g _ => ?_
  by_cases hb : fits g b
  · have e (K : Finset (Fin p)) :
        (-1:ℝ)^K.card * (if fits g b ∧ K ⊆ (touched g)ᶜ then v^(edges g).card else 0) =
        (if K ⊆ (touched g)ᶜ then (-1:ℝ)^K.card else 0) * v^(edges g).card := by
      simp [hb,ite_mul,mul_ite]
    simp only [e,← Finset.sum_mul,omitted_sum]
    simp [full,hb,ite_mul]
  · simp [hb]

end TTsDGMRES.BTTS
