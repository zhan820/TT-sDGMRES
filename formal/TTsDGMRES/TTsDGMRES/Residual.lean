import Mathlib.Analysis.InnerProductSpace.Projection.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Module

/-! Direct construction. E represents a real tensor space with the Frobenius
inner product. No property of the algorithm that generated the stored vectors
is imposed. S is linear; the contractions that form its inputs are exact. -/
noncomputable section
open scoped InnerProductSpace
namespace TTsDGMRES
variable {E F C : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
  [NormedAddCommGroup F] [InnerProductSpace ℝ F] [AddCommGroup C] [Module ℝ C]

def trRes (A : E →L[ℝ] E) (a : ℕ) (b x : E) : E :=
  (A ^ a) (b - A x)

def imageMap (A : E →L[ℝ] E) (a : ℕ) (V : C →ₗ[ℝ] E) : C →ₗ[ℝ] E :=
  (A ^ (a+1)).toLinearMap.comp V

/-- A best coefficient, without an assumption of full rank or uniqueness. -/
def Best (g : E) (B : C →ₗ[ℝ] E) (y : C) : Prop :=
  ∀ z : C, ‖g - B y‖ ≤ ‖g - B z‖

/-- Squared-norm convention of (4.9) on a fixed subspace U. -/
def Embeds (S : E →ₗ[ℝ] F) (U : Submodule ℝ E) (δ : ℝ) : Prop :=
  ∀ u ∈ U, (1 - δ) * ‖u‖ ^ 2 ≤ ‖S u‖ ^ 2 ∧ ‖S u‖ ^ 2 ≤ (1 + δ) * ‖u‖ ^ 2

variable (A : E →L[ℝ] E) (a : ℕ) (b x d : E)

theorem shift :
    trRes A a b (x + d) = trRes A a b x - (A ^ (a+1)) d := by
  simp only [trRes, map_add, map_sub, pow_succ, ContinuousLinearMap.mul_apply]
  abel

/-- (4.3) with W = S ∘ A^(a+1) ∘ V. -/
theorem direct (V : C →ₗ[ℝ] E) (S : E →ₗ[ℝ] F) (y : C) :
    S (trRes A a b x) - (S.comp (imageMap A a V)) y =
      S (trRes A a b (x + V y)) := by
  rw [shift, map_sub]
  rfl

/-- (4.5) for the actual displacement, including a rank-cap violation. -/
theorem gap (xhat : E) :
    trRes A a b xhat - trRes A a b x = -(A ^ (a+1)) (xhat - x) := by
  have h := shift A a b x (xhat - x)
  rw [add_sub_cancel] at h
  rw [h]
  abel

theorem gap_norm (xhat : E) :
    ‖trRes A a b xhat - trRes A a b x‖ = ‖(A ^ (a+1)) (xhat - x)‖ := by
  rw [gap, norm_neg]

theorem sketched_gap (V : C →ₗ[ℝ] E) (S : E →ₗ[ℝ] F) (y : C) (xhat : E) :
    S (trRes A a b xhat) - (S (trRes A a b x) - (S.comp (imageMap A a V)) y) =
      -S ((A ^ (a+1)) (xhat - (x + V y))) := by
  rw [direct, ← map_sub, gap, map_neg]

theorem gap_sq :
    ‖trRes A a b (x + d)‖ ^ 2 - ‖trRes A a b x‖ ^ 2 =
      ‖(A ^ (a+1)) d‖ ^ 2 - 2 * ⟪trRes A a b x, (A ^ (a+1)) d⟫_ℝ := by
  rw [shift, norm_sub_sq_real]
  ring

theorem gap_scalar (xhat : E) :
    |‖trRes A a b xhat‖ - ‖trRes A a b x‖| ≤ ‖(A ^ (a+1)) (xhat - x)‖ := by
  rw [← gap_norm]
  exact abs_norm_sub_norm_le _ _

theorem truncation_bound {ε : ℝ} (hd : ‖d‖ ≤ ε * ‖x‖) :
    ‖(A ^ (a+1)) d‖ ≤ ε * ‖A ^ (a+1)‖ * ‖x‖ := by
  calc
    _ ≤ ‖A ^ (a+1)‖ * ‖d‖ := ContinuousLinearMap.le_opNorm _ _
    _ ≤ ‖A ^ (a+1)‖ * (ε * ‖x‖) := mul_le_mul_of_nonneg_left hd (norm_nonneg _)
    _ = _ := by ring

theorem sequential (m : ℕ) (xseq term : ℕ → E) :
    ‖(A ^ (a+1)) (xseq m - xseq 0 - ∑ i ∈ Finset.range m, term i)‖ ≤
      ∑ i ∈ Finset.range m, ‖(A ^ (a+1)) (xseq (i+1) - xseq i - term i)‖ := by
  have h : ∑ i ∈ Finset.range m, (xseq (i+1) - xseq i - term i) =
      xseq m - xseq 0 - ∑ i ∈ Finset.range m, term i := by
    rw [Finset.sum_sub_distrib, Finset.sum_range_sub]
  rw [← h, map_sum]
  exact norm_sum_le _ _

/-- When the trial spaces are nested and the right-hand side is unchanged. -/
theorem nested_minima {D : Type*} [AddCommGroup D] [Module ℝ D]
    {g : E} {B : C →ₗ[ℝ] E} {B' : D →ₗ[ℝ] E} {y : C} {z : D}
    (inc : LinearMap.range B ≤ LinearMap.range B') (hz : Best g B' z) :
    ‖g - B' z‖ ≤ ‖g - B y‖ := by
  obtain ⟨w, hw⟩ := inc (LinearMap.mem_range_self B y)
  rw [← hw]
  exact hz w

/-- Optimality implies the normal equations, even for a dependent family. -/
theorem normal {g : E} {B : C →ₗ[ℝ] E} {y : C} (hy : Best g B y) (z : C) :
    ⟪g - B y, B z⟫_ℝ = 0 := by
  let K := LinearMap.range B
  have hK : B y ∈ K := ⟨y, rfl⟩
  refine ((K.norm_eq_iInf_iff_real_inner_eq_zero (u := g) hK).mp ?_) (B z) ⟨z, rfl⟩
  letI : Nonempty (↑K : Set E) := ⟨⟨B y, hK⟩⟩
  apply le_antisymm
  · apply le_ciInf
    rintro ⟨w, hw⟩
    obtain ⟨c, rfl⟩ := hw
    exact hy c
  · refine ciInf_le (f := fun w : (↑K : Set E) => ‖g - w.val‖) ?_ ⟨B y, hK⟩
    exact ⟨(0 : ℝ), by rintro _ ⟨w, rfl⟩; exact norm_nonneg _⟩

end TTsDGMRES
