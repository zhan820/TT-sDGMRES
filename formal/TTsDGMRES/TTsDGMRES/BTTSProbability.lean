import TTsDGMRES.BTTSBlock
import TTsDGMRES.BTTSEmbed

/-! BTTS on a fixed q-dimensional subspace in orthonormal coordinates.
T b w is the restriction T_b Q, not the ambient sketch matrix. -/
noncomputable section
open MeasureTheory ProbabilityTheory
namespace TTsDGMRES.BTTS
variable {Ω : Type*}
variable {q R P : ℕ} {L : Shape}

def blockEnergy (T : Fin P → Ω → Rows R q) (x : Vec q) (b : Fin P) (w : Ω) : ℝ :=
  mass (act (T b w) x)
def defect (T : Fin P → Ω → Rows R q) (w : Ω) : Form q :=
  fun i j => ((∑ b, gram (T b w) i j) / P) - axis i j
def isometry (T : Fin P → Ω → Rows R q) (δ : ℝ) (w : Ω) : Prop :=
  ∀ x, (1-δ) * mass x ≤ stacked (blockEnergy T x) w ∧
    stacked (blockEnergy T x) w ≤ (1+δ) * mass x

lemma defect_symmetric (T : Fin P → Ω → Rows R q) (w : Ω) : symm (defect T w) := by
  intro i j
  have h (b : Fin P) := gram_symm (T b w) i j
  simp [defect,axis,h,eq_comm]

lemma defect_quad (T : Fin P → Ω → Rows R q) (w : Ω) (x : Vec q) :
    quad (defect T w) x = stacked (blockEnergy T x) w - mass x := by
  have hi : (∑ i, ∑ j, axis i j * x i * x j) = mass x := by
    simp [axis,ite_mul,mass,sq]
  unfold quad defect stacked blockEnergy
  simp only [sub_mul, Finset.sum_sub_distrib,hi,← gram_quad]
  congr 1
  simp only [div_mul_eq_mul_div,Finset.sum_mul,← Finset.sum_div]
  congr 1
  conv_lhs =>
    arg 2; ext i
    rw [Finset.sum_comm]
  rw [Finset.sum_comm]
  rfl

lemma good_event (T : Fin P → Ω → Rows R q) (δ : ℝ) :
    {w | isometry T δ w} = (failure (defect T) δ)ᶜ := by
  ext w
  simp only [Set.mem_setOf_eq,Set.mem_compl_iff,isometry,failure,not_exists,not_lt,
    defect_quad,abs_le]
  exact forall_congr' fun x => and_congr (by constructor <;> intro <;> linarith)
    (by constructor <;> intro <;> linarith)

variable [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]

/-- Theorem 3.1, arbitrary rank alternative. The hypothesis on each block is
an independent orthogonal-core contraction, not a bound on any moment. -/
theorem eq37a (T : Fin P → Ω → Rows R q)
    (hp : 0 < P) (path : ∀ x b, Sweep μ (mass x) L (blockEnergy T x b))
    (ind : ∀ x i j, i ≠ j → IndepFun (blockEnergy T x i) (blockEnergy T x j) μ)
    {δ η : ℝ} (hd : 0 < δ) (he : 0 < η)
    (hsize : q * ((q:ℝ)+1) / (2*η*δ^2) * (inflation L - 1) ≤ P) :
    1 - η ≤ μ.real {w | isometry T δ w} := by
  have hdir (x : Vec q) := stack_variance hp (path x) (ind x)
  have hi (x : Vec q) : Integrable (fun w => quad (defect T w) x ^ 2) μ := by
    simp only [defect_quad]
    exact (hdir x).1
  have hm (x : Vec q) : (∫ w, quad (defect T w) x ^ 2 ∂μ) ≤
      mass x ^ 2 * ((inflation L - 1) / P) := by
    simp only [defect_quad]
    exact (hdir x).2
  have hpp : 0 < (P:ℝ) := by exact_mod_cast hp
  have hsz : q * ((q:ℝ)+1) * ((inflation L - 1) / P) ≤ 2*η*δ^2 := by
    rw [div_mul_eq_mul_div,div_le_iff₀ (by positivity)] at hsize
    rw [← mul_div_assoc,div_le_iff₀ hpp]
    linarith only [hsize]
  have hf := uniform_embedding _ (defect_symmetric T) hd hi hm hsz
  rw [good_event]
  have hu := measureReal_union_le (μ := μ) (failure (defect T) δ) (failure (defect T) δ)ᶜ
  rw [Set.union_compl_self,probReal_univ] at hu
  linarith only [hu,hf]

end TTsDGMRES.BTTS
