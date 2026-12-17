import TTsDGMRES.BTTSDraw

/-! Realize a full block on the product of the Gaussian sample spaces.
The input is an orthonormal basis of a fixed subspace. Every reindexing is a
bijection of tensor entries. This supplies the energy-path certificate. -/
noncomputable section
open MeasureTheory ProbabilityTheory
namespace TTsDGMRES.BTTS
variable {q N a b n d r : ℕ} {L : Shape}

abbrev Bank (q n d : ℕ) := Fin q → Rows n d

def combine (B : Bank q n d) (x : Vec q) : Rows n d :=
  fun i j => ∑ k, B k i j * x k

def unpack (e : Fin n × Fin d ≃ Fin a × Fin b) (X : Rows a b) : Rows n d :=
  fun i j => X (e (i,j)).1 (e (i,j)).2

lemma unpack_sq (e : Fin n × Fin d ≃ Fin a × Fin b) (X : Rows a b) :
    total (unpack e X) = total X := by
  have h := e.sum_comp (fun p => (X p.1 p.2)^2)
  rw [Fintype.sum_prod_type,Fintype.sum_prod_type] at h
  exact h

lemma mix_contract (B : Bank q a b) (x : Vec q)
    (e : Fin n × Fin d ≃ Fin a × Fin b) (Q : Rows r d) :
    combine (fun k => contract Q (unpack e (B k))) x =
      contract Q (unpack e (combine B x)) := by
  funext i j
  simp only [combine,contract,unpack,act,Pi.smul_apply,smul_eq_mul,
    mul_assoc,Finset.sum_mul,Finset.mul_sum]
  rw [Finset.sum_comm]

lemma initial_sq (B : Rows q N) (hb : orthRows B) (x : Vec q) :
    total (combine (d := 1) (fun k i _ => B k i) x) = mass x := by
  let D : Rows N q := fun i k => B k i
  have he : gram D = axis := by
    funext k l
    exact hb k l
  have ht : total (combine (d := 1) (fun k i _ => B k i) x) = mass (act D x) := by
    simp only [total,mass,Fin.sum_univ_one]
    rfl
  rw [ht,← gram_quad,he]
  simp [quad,axis,ite_mul,mass,sq]

structure Block (q n d : ℕ) (L : Shape) where
  Ω : Type
  [meas : MeasurableSpace Ω]
  μ : Measure Ω
  [prob : IsProbabilityMeasure μ]
  basis : Ω → Bank q n d
  mb : Measurable basis
  sweep : ∀ x : Vec q, GaussianSweep μ (mass x) L (fun w => total (combine (basis w) x))

attribute [instance] Block.meas Block.prob

def initial (B : Rows q N) (hb : orthRows B) : Block q N 1 [] where
  Ω := Unit
  μ := Measure.dirac ()
  basis := fun _ k i _ => B k i
  mb := measurable_const
  sweep := fun x => .input (fun _ => initial_sq B hb x)

def Block.grow (S : Block q a b L) (e : Fin n × Fin d ≃ Fin a × Fin b)
    (hr : 0 < r) (hrd : r ≤ d) : Block q n r ((d,r)::L) := by
  let c := normalization r d
  let ν := gauss r d c
  letI : IsProbabilityMeasure ν := standard_gauss r d
  let F := fun (p : S.Ω × Sample r d) (k : Fin q) =>
    contract (choiceQ hrd p.2) (unpack e (S.basis p.1 k))
  refine { Ω := S.Ω × Sample r d, μ := S.μ.prod ν, basis := F, mb := ?_, sweep := ?_ }
  · have hm := S.mb
    have hq := choiceQ_meas hrd
    unfold F contract unpack act
    fun_prop
  intro x
  let X (w : S.Ω) := unpack e (combine (S.basis w) x)
  have hm : Measurable X := by
    have hb := S.mb
    unfold X unpack combine
    fun_prop
  have ht : GaussianSweep S.μ (mass x) L (fun w => total (X w)) := by
    simp only [X,unpack_sq]
    exact S.sweep x
  refine GaussianSweep.next (Z := Prod.snd) (X := X ∘ Prod.fst) (hr.trans_le hrd) hr
    measurable_snd (measurePreserving_snd (μ := S.μ) (ν := ν)).map_eq
    (choiceQ_thin c hrd) (hm.comp measurable_fst) (indepFun_prod hm measurable_id)
    (ht.pull measurePreserving_fst) ?_
  intro p
  exact congrArg total (mix_contract (S.basis p.1) x e (choiceQ hrd p.2))

end TTsDGMRES.BTTS
