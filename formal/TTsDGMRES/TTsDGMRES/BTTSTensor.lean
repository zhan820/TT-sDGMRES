import TTsDGMRES.BTTSPlan

/-! A canonical TT layout from the mode sizes. At each step the remaining
prefix has n entries, the current mode has m, and the suffix rank is b.
Both sides of the reindexing use the last index as the fastest one. -/
noncomputable section
open MeasureTheory
namespace TTsDGMRES.BTTS
variable {q N R P n m b : ℕ}

def nextIndex (n m b : ℕ) : Fin n × Fin (m*b) ≃ Fin (n*m) × Fin b :=
  finProdFinEquiv.trans ((finCongr (Nat.mul_assoc n m b).symm).trans finProdFinEquiv.symm)

lemma cap_next (hm : 0 < m) : min R (m*b) = min R (m*min R b) := by
  rcases le_total R b with h|h
  · have e : R ≤ m*R := by simpa using Nat.mul_le_mul_right R hm
    rw [min_eq_left h,min_eq_left (e.trans (Nat.mul_le_mul_left m h)),min_eq_left e]
  · rw [min_eq_right h]

/-- At site μ the suffix has size l.prod, hence ρ_μ = min R l.prod.
This list of (D_μ, ρ_{μ-1}) is independent of the basis and all samples. -/
def dimensions (R : ℕ) : List ℕ → Shape
  | [] => []
  | m::l => (m*min R l.prod, min R (m*min R l.prod)) :: dimensions R l

lemma dimensions_length (R : ℕ) (l : List ℕ) : (dimensions R l).length = l.length := by
  induction l with
  | nil => rfl
  | cons _ _ ih => simp [dimensions,ih]

lemma cuts_le_order (R : ℕ) (l : List ℕ) : cuts (dimensions R l) ≤ l.length :=
  (cuts_le _).trans_eq (dimensions_length R l)

def fromModes (B : Rows q N) (hb : orthRows B) (hr : 0 < R) (hN : 0 < N)
    (l : List ℕ) (n : ℕ) (e : n*l.prod = N) :
    {p : Plan q R n (min R l.prod) // p.shape = dimensions R l} := by
  induction l generalizing n with
  | nil =>
    simp only [List.prod_nil,Nat.mul_one] at e
    rw [e,List.prod_nil,min_eq_right hr]
    exact ⟨.start B hb,rfl⟩
  | cons m l ih =>
    rw [List.prod_cons] at e ⊢
    have h : 0 < m*l.prod := Nat.pos_of_ne_zero (by
      intro hh
      rw [hh,mul_zero] at e
      omega)
    have hm : 0 < m := Nat.pos_of_ne_zero (by intro hm; simp [hm] at h)
    have hl : 0 < l.prod := Nat.pos_of_ne_zero (by intro hl; simp [hl] at h)
    rw [cap_next hm]
    obtain ⟨old,ho⟩ := ih (n*m) (by rw [Nat.mul_assoc,e])
    exact ⟨.core old (nextIndex n m (min R l.prod)) (Nat.mul_pos hm (lt_min hr hl)),
      by rw [Plan.shape,ho]; rfl⟩

/-- The dimensions and reshapes depend only on the mode sizes and R. -/
def tensorPlan (l : List ℕ) (B : Rows q l.prod) (hb : orthRows B)
    (hr : 0 < R) (hN : R ≤ l.prod) : {p : Plan q R 1 R // p.shape = dimensions R l} := by
  have p := fromModes B hb hr (hr.trans_le hN) l 1 (one_mul _)
  rw [min_eq_left hN] at p
  exact p

/-- User-facing form of Theorem 3.1. The input contains the mode sizes,
an orthonormal basis (stored rowwise), and deterministic scalar parameters. -/
theorem tensor_embedding (l : List ℕ) (B : Rows q l.prod) (hb : orthRows B)
    (hp : 0 < P) (hr : 0 < R) (hN : R ≤ l.prod) (hq : 0 < q)
    {δ η : ℝ} (hd : 0 < δ) (he : 0 < η) (he1 : η < 1)
    (hs : sufficient q P R (dimensions R l) δ η) :
    let S := (tensorPlan l B hb hr hN).val.block hr
    let E := {w | ∀ x, (1-δ) * mass x ≤ total (sketch (S.matrices P) w x) ∧
      total (sketch (S.matrices P) w x) ≤ (1+δ) * mass x}
    MeasurableSet E ∧ 1 - η ≤ (S.draws P).real E := by
  let t := tensorPlan l B hb hr hN
  exact t.val.embedding hp hr hq hd he he1 (by rw [t.property]; exact hs)

end TTsDGMRES.BTTS
