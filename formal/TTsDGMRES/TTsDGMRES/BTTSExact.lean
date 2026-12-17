import TTsDGMRES.BTTSProbability
import Mathlib.LinearAlgebra.Matrix.SemiringInverse

/-! The no-reduction case is pointwise, including all nonrandom inputs. -/
noncomputable section
open MeasureTheory
namespace TTsDGMRES.BTTS
variable {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} {d n : ℕ}

lemma square_frame {Q : Rows d d} (h : orthRows Q) : gram Q = axis := by
  let M : Matrix (Fin d) (Fin d) ℝ := Matrix.of Q
  have e : M * M.transpose = 1 := by
    ext i j
    rw [Matrix.mul_apply,Matrix.one_apply]
    simpa only [M,Matrix.transpose_apply,Matrix.of_apply,eq_comm] using h i j
  have b := Matrix.mul_eq_one_comm.mp e
  funext i j
  have t := congrArg (fun L : Matrix (Fin d) (Fin d) ℝ => L i j) b
  simpa only [Matrix.mul_apply, Matrix.transpose_apply, M,Matrix.of_apply,Matrix.one_apply,
    gram,axis,eq_comm] using t

lemma square_step {A : Ω → Form d} (C : Core μ A d) (X : Rows n d) (w : Ω) :
    step d X (A w) = total X := by
  obtain ⟨Q,h,e⟩ := C.frame w
  have hd : 0 < (d:ℝ) := by exact_mod_cast C.hd
  rw [e,square_frame h]
  simp [step,energy,quad,total,axis,mass,div_self hd.ne',ite_mul,sq]

def noReduction (L : Shape) : Prop := ∀ p ∈ L, p.1 = p.2

theorem Sweep.exact {L : Shape} {Y : Ω → ℝ} {m : ℝ} (s : Sweep μ m L Y)
    (h : noReduction L) (w : Ω) : Y w = m := by
  induction s with
  | input e => exact e w
  | @next d n r A X L Y core mx ind _ eq ih =>
    have e : d = r := h (d,r) (by simp)
    subst r
    rw [eq,square_step core]
    exact ih fun p hp => h p (List.mem_cons_of_mem _ hp)

theorem exact_embedding {q P R : ℕ} {L : Shape} (T : Fin P → Ω → Rows R q)
    (hp : 0 < P) (path : ∀ x b, Sweep μ (mass x) L (blockEnergy T x b))
    (h : noReduction L) (x : Vec q) (w : Ω) :
    stacked (blockEnergy T x) w = mass x := by
  have e (b : Fin P) := (path x b).exact h w
  have hpp : 0 < (P:ℝ) := by exact_mod_cast hp
  simp only [stacked,e,Finset.sum_const, Finset.card_univ, Fintype.card_fin,nsmul_eq_mul]
  field_simp

end TTsDGMRES.BTTS
