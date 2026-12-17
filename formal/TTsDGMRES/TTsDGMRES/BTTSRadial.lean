import TTsDGMRES.BTTSJet
import Mathlib.Tactic.LinearCombination
import TTsDGMRES.BTTSRaw

/-! All scalar moments by the radial Laplacian identity for an orthoprojector.
This gives the Beta moments without using a Beta distribution library. -/
noncomputable section
open MeasureTheory
namespace TTsDGMRES.BTTS
variable {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω}
variable {d r : ℕ} {A : Ω → Form d}

def slice (H : Form d) (i j : Fin d) : Jet := (H i i,H i j,H j j)
def probe (i j : Fin d) (t : ℝ) : Vec d := fun k => axis i k + t * axis j k

lemma probe_eval (H : Form d) (hs : symm H) (i j : Fin d) (t : ℝ) :
    quad H (probe i j t) = lineQ t (slice H i j) := by
  simp only [quad,probe,axis, mul_add, add_mul, mul_ite, ite_mul,mul_zero,zero_mul,
    mul_one,Finset.sum_add_distrib,Finset.sum_ite_eq',Finset.mem_univ,if_true]
  rw [hs j i]
  unfold lineQ slice
  ring

lemma probe_mass (i j : Fin d) (t : ℝ) : mass (probe i j t) = lineQ t (slice axis i j) := by
  rw [← probe_eval axis (by intro a b; simp [axis,eq_comm])]
  simp [quad,axis,ite_mul,mass,sq]

lemma lap_sum (H : Form d) (i : Fin d) (n : ℕ)
    (hp : ∑ j, H i j * H i j = H i i) :
    ∑ j, lap n (slice H i j) = (tr H + 2*((n:ℝ)+1)) * H i i ^ (n+1) := by
  have h : ∑ j, H i j ^ 2 = H i i := by simp only [sq,hp]
  simp only [lap,slice,Finset.sum_add_distrib,← Finset.mul_sum,h]
  unfold tr
  ring

lemma Core.row (C : Core μ A r) (w : Ω) (i : Fin d) :
    ∑ j, A w i j * A w i j = A w i i := by
  obtain ⟨Q,h,e⟩ := C.frame w
  rw [e,gram_projection h]

lemma Core.entry (C : Core μ A r) (w : Ω) (i j : Fin d) : ‖A w i j‖ ≤ 1 := by
  have hi (k : Fin d) := Finset.single_le_sum (s := Finset.univ)
    (f := fun j => A w i j * A w i j) (fun _ _ => mul_self_nonneg _) (Finset.mem_univ k)
  have h1 := hi i
  have h2 := hi j
  rw [C.row] at h1 h2
  rw [Real.norm_eq_abs, abs_le]
  have e : A w i i ≤ 1 := by linarith only [h1,sq_nonneg (A w i i - 1)]
  constructor <;> nlinarith only [h2,e]

lemma Core.slice_bound (C : Core μ A r) (i j : Fin d) (w : Ω) :
    ‖slice (A w) i j‖ ≤ 1 := by
  simp only [slice, Prod.norm_def,max_le_iff]
  exact ⟨C.entry _ _ _,C.entry _ _ _,C.entry _ _ _⟩

lemma Core.slice_meas (C : Core μ A r) (i j : Fin d) :
    Measurable (fun w => slice (A w) i j) := by
  have h := C.meas
  unfold slice
  fun_prop

variable [IsProbabilityMeasure μ]

theorem Core.recurrence (C : Core μ A r) (n : ℕ) :
    let i : Fin d := ⟨0,C.hd⟩
    ((d:ℝ)+2*n) * (∫ w, (A w i i)^(n+1) ∂μ) =
      ((r:ℝ)+2*n) * (∫ w, (A w i i)^n ∂μ) := by
  let i : Fin d := ⟨0,C.hd⟩
  cases n with
  | zero =>
    have h := C.first (axis i)
    simp only [energy,quad_axis,mass_axis,integral_const_mul] at h
    have hr : 0 < (r:ℝ) := by exact_mod_cast C.hr
    field_simp at h
    simpa [i] using h
  | succ n =>
    let c := ∫ w, (A w i i)^(n+2) ∂μ
    have hj (j : Fin d) (t : ℝ) :
        (∫ w, lineQ t (slice (A w) i j)^(n+2) ∂μ) = lineQ t (slice axis i j)^(n+2) * c := by
      have e (w : Ω) := probe_eval (A w) (C.sym w) i j t
      simpa only [e,probe_mass,quad_axis,c,i] using C.radial (probe i j t) (n+2)
    have hd (j : Fin d) :=
      lap_mean (μ := μ) (C.slice_meas i j) (C.slice_bound i j) n (slice axis i j) c (hj j)
    have hi (j : Fin d) : Integrable (fun w => lap n (slice (A w) i j)) μ :=
      compact_integrable (C.slice_meas i j) (C.slice_bound i j) (f := lap n)
        (by unfold lap; fun_prop)
    have he := Finset.sum_congr (s₁ := Finset.univ) rfl (fun j _ => hd j)
    rw [← sum_int hi,← Finset.sum_mul,
      lap_sum axis i n (by simp [axis])] at he
    have ee (w : Ω) := lap_sum (A w) i n (C.row w i)
    have ht : tr (axis (d := d)) = d := by simp [tr,axis]
    simp only [ee,C.trace,integral_const_mul,ht,show axis i i = 1 by simp [axis],one_pow,
      mul_one] at he
    simpa only [Nat.cast_succ,i] using he.symm

def beta (A : Ω → Form d) (r : ℕ) (i : Fin d) (w : Ω) := energy r (A w) (axis i)

/-- The scalar core moment times the moment of the radial multiplier gives
the normalized chi-square moment; the dimension D cancels exactly. -/
theorem Core.beta_lift (C : Core μ A r) (n : ℕ) :
    (∫ w, beta A r ⟨0,C.hd⟩ w ^ n ∂μ) * rising (2/d) n = rising (2/r) n := by
  have hd : 0 < (d:ℝ) := by exact_mod_cast C.hd
  have hr : 0 < (r:ℝ) := by exact_mod_cast C.hr
  let i : Fin d := ⟨0,C.hd⟩
  simp only [beta,energy,quad_axis,mul_pow,integral_const_mul]
  unfold rising
  induction n with
  | zero => simp
  | succ n ih =>
    rw [Finset.prod_range_succ, Finset.prod_range_succ, ← ih, pow_succ]
    have e : ((d:ℝ)/r) * (∫ w, (A w i i)^(n+1) ∂μ) * (1 + n*(2/d)) =
        (∫ w, (A w i i)^n ∂μ) * (1 + n*(2/r)) := by
      have t := C.recurrence n
      dsimp only at t
      unfold i
      field_simp
      linarith only [t]
    unfold i at e
    linear_combination ((d:ℝ)/r)^n * (∏ j ∈ Finset.range n, (1 + j * (2/(d:ℝ)))) * e

end TTsDGMRES.BTTS
