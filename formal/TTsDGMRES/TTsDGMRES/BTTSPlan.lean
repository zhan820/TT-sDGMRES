import TTsDGMRES.BTTSAssembly
import TTsDGMRES.BTTSMain

/-! End-to-end embedding for a fixed orthonormal basis and a specified
sequence of TT reshapes. All random inputs are constructed here. -/
noncomputable section
open MeasureTheory ProbabilityTheory
namespace TTsDGMRES.BTTS
variable {q N P R a b n d : ℕ} {L : Shape}

/-- An initial basis, then a list of reshapes in contraction order.
The two output indices are the remaining prefix size and the current rank.
A reshape is specified by a bijection, including the usual lexicographic one. -/
inductive Plan (q R : ℕ) : ℕ → ℕ → Type
  | start {N} (B : Rows q N) (ortho : orthRows B) : Plan q R N 1
  | core {a b n d} (old : Plan q R a b) (e : Fin n × Fin d ≃ Fin a × Fin b)
      (hd : 0 < d) : Plan q R n (min R d)

def Plan.shape : {n d : ℕ} → Plan q R n d → Shape
  | _,_, .start _ _ => []
  | _,_, @Plan.core _ _ _ _ _ d old _ _ => (d,min R d)::old.shape

lemma Plan.capped_shape (p : Plan q R n d) : capped R p.shape := by
  induction p with
  | start => simp [capped,Plan.shape]
  | core _ _ _ ih =>
    simp only [Plan.shape,capped,List.forall_mem_cons]
    exact ⟨trivial,ih⟩

def Plan.block (hr : 0 < R) : {n d : ℕ} → (t : Plan q R n d) → Block q n d t.shape
  | _,_, .start B hb => initial B hb
  | _,_, .core old e hd => (old.block hr).grow e (lt_min hr hd) (min_le_right _ _)

/-- One block restricted to the given q-dimensional subspace. -/
def Block.matrix (S : Block q 1 R L) (w : S.Ω) : Rows R q :=
  fun i j => S.basis w j 0 i

lemma Block.path (S : Block q 1 R L) (x : Vec q) :
    GaussianSweep S.μ (mass x) L (fun w => mass (act (S.matrix w) x)) := by
  have h (w : S.Ω) : total (combine (S.basis w) x) = mass (act (S.matrix w) x) := by
    simp only [total,Fin.sum_univ_one]
    rfl
  simpa only [h] using S.sweep x

def Block.draws (S : Block q 1 R L) (P : ℕ) : Measure (Fin P → S.Ω) :=
  Measure.pi fun _ => S.μ

def Block.matrices (S : Block q 1 R L) (P : ℕ) (i : Fin P) (w : Fin P → S.Ω) :=
  S.matrix (w i)

theorem Block.output_paths (S : Block q 1 R L) (P : ℕ) (x : Vec q) (i : Fin P) :
    GaussianSweep (S.draws P) (mass x) L (blockEnergy (S.matrices P) x i) :=
  by
    letI : IsProbabilityMeasure (S.draws P) := by unfold Block.draws; infer_instance
    exact (S.path x).pull (measurePreserving_eval (fun _ : Fin P => S.μ) i)

theorem Block.independent (S : Block q 1 R L) (P : ℕ) :
    iIndepFun (S.matrices P) (S.draws P) := by
  have hm : Measurable S.matrix := by
    have h := S.mb
    unfold matrix
    fun_prop
  exact iIndepFun_pi (μ := fun _ : Fin P => S.μ) (X := fun _ => S.matrix)
    (fun _ => hm.aemeasurable)

/-- No reduction means exact norm preservation for every realization. -/
theorem Plan.exact (p : Plan q R 1 R) (hp : 0 < P) (hr : 0 < R)
    (hz : cuts p.shape = 0) (x : Vec q) (w : Fin P → (p.block hr).Ω) :
    total (sketch ((p.block hr).matrices P) w x) = mass x := by
  rw [sketch_sq]
  exact gaussian_exact _ hp ((p.block hr).output_paths P)
    (zero_cuts p.capped_shape hz) x w

/-- Theorem 3.1 for the product of normalized Gaussian matrix laws.
No hypothesis about a sampled law, QR factor, sweep, moment, net or
probability is passed by the caller. -/
theorem Plan.embedding (p : Plan q R 1 R) (hp : 0 < P) (hr : 0 < R) (hq : 0 < q)
    {δ η : ℝ} (hd : 0 < δ) (he : 0 < η) (he1 : η < 1)
    (hs : sufficient q P R p.shape δ η) :
    let S := p.block hr
    let E := {w | ∀ x, (1-δ) * mass x ≤ total (sketch (S.matrices P) w x) ∧
      total (sketch (S.matrices P) w x) ≤ (1+δ) * mass x}
    MeasurableSet E ∧ 1 - η ≤ (S.draws P).real E := by
  let S := p.block hr
  letI : IsProbabilityMeasure (S.draws P) := by unfold Block.draws; infer_instance
  exact theorem31 (S.matrices P) hp hr hq (S.output_paths P) (S.independent P)
    p.capped_shape hd he he1 hs

end TTsDGMRES.BTTS
