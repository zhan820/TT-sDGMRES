import TTsDGMRES.BTTS

/-! The coloured expansion of the comparison moment. Vertices are moment
positions. Each of h slots at position j may select any one earlier position
or no edge. Repeated edges count with their multiplicity. -/
noncomputable section
open scoped Classical
namespace TTsDGMRES.BTTS
variable {p h P k : ℕ}

abbrev Slot (p h : ℕ) := Fin p × Fin h
abbrev Pick (a : Slot p h) := Option (Fin a.1.val)
abbrev Diagram (p h : ℕ) := (a : Slot p h) → Pick a
abbrev Labels (p P : ℕ) := Fin p → Fin P

def earlier (j : Fin p) (i : Fin j.val) : Fin p := ⟨i.val,lt_trans i.isLt j.isLt⟩
def ends (a : Slot p h) (u : Pick a) : Finset (Fin p) :=
  match u with
  | none => ∅
  | some i => {a.1,earlier a.1 i}

def same (b : Labels p P) (a : Slot p h) (u : Pick a) : Prop :=
  match u with
  | none => True
  | some i => b a.1 = b (earlier a.1 i)

def edges (g : Diagram p h) := Finset.univ.filter (fun a => g a ≠ none)
def touched (g : Diagram p h) := Finset.univ.biUnion (fun a => ends a (g a))
def full (g : Diagram p h) := touched g = Finset.univ
def fits (g : Diagram p h) (b : Labels p P) := ∀ a, same b a (g a)
def labels (g : Diagram p h) (P : ℕ) := Finset.univ.filter (fun b : Labels p P => fits g b)

lemma earlier_ne (j : Fin p) (i : Fin j.val) : j ≠ earlier j i :=
  (show earlier j i < j from i.isLt).ne'

/-- There must be at least p/2 edge selections after cancellation. -/
theorem edges_lower {g : Diagram p h} (hg : full g) : p ≤ 2 * (edges g).card := by
  have hle (a : Slot p h) : (ends a (g a)).card ≤ if g a ≠ none then 2 else 0 := by
    cases g a with
    | none => simp [ends]
    | some i => simp [ends,earlier_ne]
  have h := (Finset.card_biUnion_le (s := Finset.univ) (t := fun a => ends a (g a))).trans
    (Finset.sum_le_sum (fun a _ => hle a))
  change (touched g).card ≤ _ at h
  unfold full at hg
  rw [hg,Finset.card_univ,Fintype.card_fin,← Finset.sum_filter,
    Finset.sum_const,smul_eq_mul,mul_comm] at h
  exact h

lemma neighbour {g : Diagram p h} (hg : full g) (i : Fin p) :
    ∃ j : Fin p, i ≠ j ∧ ∀ b : Labels p P, fits g b → b i = b j := by
  have hi : i ∈ touched g := by rw [hg]; exact Finset.mem_univ _
  obtain ⟨a,_,ha⟩ := Finset.mem_biUnion.mp hi
  cases ht : g a with
  | none => simp [ht,ends] at ha
  | some m =>
    have he (b : Labels p P) (hb : fits g b) : b a.1 = b (earlier a.1 m) := by
      simpa only [ht,same] using hb a
    simp only [ht,ends,Finset.mem_insert,Finset.mem_singleton] at ha
    rcases ha with rfl|rfl
    · exact ⟨_,earlier_ne _ _,he⟩
    · exact ⟨_,(earlier_ne _ _).symm,fun b hb => (he b hb).symm⟩

/-- The signature of a vertex records its colour in every compatible labelling.
Every signature occurs at least twice. This avoids a separate connectivity API. -/
theorem label_bound {g : Diagram p h} (hg : full g) (hp : 0 < P) (hk : p = 2*k) :
    (labels g P).card ≤ P ^ k := by
  let sig := fun i : Fin p => fun b : ↥(labels g P) => b.val i
  let s := Finset.univ.image sig
  have hf (y) (hy : y ∈ s) : 2 ≤ (Finset.univ.filter (fun i => sig i = y)).card := by
    obtain ⟨i,_,rfl⟩ := Finset.mem_image.mp hy
    obtain ⟨j,hj,he⟩ := neighbour (P := P) hg i
    have hji : sig j = sig i := funext fun b =>
      (he b.val (Finset.mem_filter.mp b.property).2).symm
    have sub : ({i,j} : Finset (Fin p)) ⊆ Finset.univ.filter (fun t => sig t = sig i) := by
      intro t ht
      rcases Finset.mem_insert.mp ht with h|h
      · simp [h]
      · simp [Finset.mem_singleton.mp h,hji]
    simpa [hj] using Finset.card_le_card sub
  have hs : s.card ≤ k := by
    have hsum := Finset.sum_le_sum (s := s) (fun y hy => hf y hy)
    rw [Finset.sum_card_fiberwise_eq_card_filter] at hsum
    have he (i : Fin p) : sig i ∈ s := Finset.mem_image_of_mem _ (Finset.mem_univ i)
    simp [he] at hsum
    omega
  let embed := fun b : ↥(labels g P) => fun y : ↥s => y.val b
  have hi : Function.Injective embed := by
    intro b c he
    apply Subtype.ext
    funext i
    exact congrFun he (⟨sig i,Finset.mem_image_of_mem _ (Finset.mem_univ i)⟩ : ↥s)
  have hle := Fintype.card_le_of_injective embed hi
  simp only [Fintype.card_fun,Fintype.card_fin,Fintype.card_coe] at hle
  exact hle.trans (Nat.pow_le_pow_right hp hs)

end TTsDGMRES.BTTS
