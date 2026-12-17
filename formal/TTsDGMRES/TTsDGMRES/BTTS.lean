import TTsDGMRES.Residual
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Analysis.SpecialFunctions.Log.Basic

/-! Auxiliary angular and probability estimates for Theorem 3.1.
BTTSTheorem and BTTSHigh establish the two alternatives for Gaussian QR
contractions. The high-moment proof uses the tail estimate in this file. -/
noncomputable section
open MeasureTheory Filter
open scoped InnerProductSpace
namespace TTsDGMRES.BTTS

/-- q=n+1, x is the extreme eigenvalue, y lists the remaining eigenvalues. -/
theorem angular {n : ℕ} (x : ℝ) (y : Fin n → ℝ) :
    2*((n:ℝ)+3)*x^2 ≤ ((n:ℝ)+2)*
      (2*(x^2 + ∑ i, y i^2) + (x + ∑ i, y i)^2) := by
  let c := (n:ℝ)+2
  have htail : 0 ≤ c^2 * (∑ i, y i ^ 2) + 2*c*x * (∑ i, y i) + (n:ℝ)*x^2 := by
    have ht : 0 ≤ ∑ i : Fin n, (c*y i + x)^2 :=
      Finset.sum_nonneg (fun i _ => sq_nonneg _)
    have hi : ∀ i, (c*y i + x)^2 = c^2 * y i^2 + 2*c*x*y i + x^2 := fun i => by ring
    simp only [hi, Finset.sum_add_distrib, ← Finset.mul_sum, Finset.sum_const,
      Finset.card_univ, Fintype.card_fin, nsmul_eq_mul] at ht
    exact ht
  apply le_of_mul_le_mul_left _ (show 0 < (n:ℝ)+2 by positivity)
  unfold c at htail
  linarith only [htail, sq_nonneg (((n:ℝ)+2)*(x + ∑ i, y i)-2*x)]

variable {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ]

/-- (3.7a) from the sphere average and block variance. V is the bracketed
product minus 1, v is the directional error squared averaged on the sphere. -/
theorem second_moment {n : ℕ} (x : Ω → ℝ) (y : Ω → Fin n → ℝ) (v : Ω → ℝ)
    {δ η P V : ℝ} (hd : 0 < δ) (hη : 0 < η) (hp : 0 < P)
    (hint : Integrable v μ) (hn : ∀ w, 0 ≤ v w)
    (hsphere : ∀ w, ((n:ℝ)+1)*((n:ℝ)+3)*v w =
      2*((x w)^2 + ∑ i, y w i^2) + (x w + ∑ i, y w i)^2)
    (hvar : (∫ w, v w ∂μ) ≤ V / P)
    (hsize : (((n:ℝ)+1)*((n:ℝ)+2))/(2*η*δ^2)*V ≤ P) :
    μ.real {w | δ < |x w|} ≤ η := by
  let c := (n:ℝ)+1
  let t := 2*δ^2/(c*(c+1))
  have hc : 0 < c := by unfold c; positivity
  have ht : 0 < t := by unfold t; positivity
  have subset : {w | δ < |x w|} ⊆ {w | t ≤ v w} := by
    intro w hw
    change δ < |x w| at hw
    have hs := pow_le_pow_left₀ hd.le hw.le 2
    rw [sq_abs] at hs
    have ha := angular (x w) (y w)
    rw [← hsphere w] at ha
    change t ≤ v w
    apply (div_le_iff₀ (by positivity : 0 < c*(c+1))).mpr
    apply le_of_mul_le_mul_left _ (by positivity : 0 < (n:ℝ)+3)
    unfold c
    linarith only [ha,mul_le_mul_of_nonneg_left hs (by positivity : 0 ≤ 2*((n:ℝ)+3))]
  refine (measureReal_mono subset).trans ?_
  apply le_of_mul_le_mul_left _ ht
  have hmark := mul_meas_ge_le_integral_of_nonneg (μ := μ) (f := v)
    (Eventually.of_forall hn) hint t
  refine (hmark.trans hvar).trans ?_
  rw [div_mul_eq_mul_div, div_le_iff₀ (by positivity)] at hsize
  unfold t c
  field_simp
  linarith only [hsize]

/-- The deterministic 1/4-net step. A vector attaining the extreme absolute
Rayleigh quotient and a covering point suffice. -/
theorem net_point {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (H : E →L[ℝ] E) {z w : E} (hz : ‖z‖ = 1) (hw : ‖w‖ = 1)
    (he : |⟪z,H z⟫_ℝ| = ‖H‖) (hd : ‖z-w‖ ≤ 1/4) :
    ‖H‖ ≤ 2 * |⟪w,H w⟫_ℝ| := by
  have ha := (abs_real_inner_le_norm (z-w) (H z)).trans
    (mul_le_mul_of_nonneg_left (H.le_opNorm z) (norm_nonneg _))
  have hb := (abs_real_inner_le_norm w (H (z-w))).trans
    (mul_le_mul_of_nonneg_left (H.le_opNorm _) (norm_nonneg _))
  rw [hz,mul_one] at ha
  rw [hw,one_mul] at hb
  have hsum : ⟪z,H z⟫_ℝ = (⟪z-w,H z⟫_ℝ + ⟪w,H (z-w)⟫_ℝ) + ⟪w,H w⟫_ℝ := by
    rw [map_sub,inner_sub_left,inner_sub_right]
    ring
  have ht := (abs_add_le (⟪z-w,H z⟫_ℝ + ⟪w,H (z-w)⟫_ℝ) ⟪w,H w⟫_ℝ)
  rw [← hsum, he] at ht
  linarith only [ha,hb,ht,abs_add_le ⟪z-w,H z⟫_ℝ ⟪w,H (z-w)⟫_ℝ,
    mul_le_mul_of_nonneg_left hd (norm_nonneg H)]

/-- p = 2k. From a uniform even-moment bound for each point of a finite net
to the failure probability. The cardinality and the moment are hypotheses. -/
theorem high_moment {ι : Type*} [Fintype ι] {q k : ℕ}
    (X : Ω → ℝ) (Y : ι → Ω → ℝ) {δ η P R h : ℝ}
    (hd : 0 < δ) (hη : 0 < η) (hp : 0 < P) (hr : 0 < R)
    (hh : 0 ≤ h) (hk : 1 ≤ k) (hcard : Fintype.card ι ≤ 9^q)
    (hnet : ∀ w, ∃ i, X w ≤ 2*|Y i w|)
    (hint : ∀ i, Integrable (fun w => (Y i w ^ 2)^k) μ)
    (hmom : ∀ i, (∫ w, (Y i w ^ 2)^k ∂μ) ≤
      (2 * Real.exp 1 * h * (2*k-1) / (P*R))^k)
    (hrows : 8 * (Real.exp 1)^2 * h * (2*k-1) / δ^2 ≤ P*R)
    (horder : q * Real.log 9 + Real.log (1/η) ≤ k) :
    μ.real {w | δ < X w} ≤ η := by
  let t := (δ/2)^2
  let Z := fun i w => (Y i w ^ 2)^k
  have ht : 0 < t := by unfold t; positivity
  have hsub : {w | δ < X w} ⊆ ⋃ i, {w | t^k ≤ Z i w} := by
    intro w hw
    change δ < X w at hw
    obtain ⟨i,hi⟩ := hnet w
    refine Set.mem_iUnion.mpr ⟨i, ?_⟩
    have hs := pow_le_pow_left₀ (by positivity : 0 ≤ δ/2)
      (show δ/2 ≤ |Y i w| by linarith only [hw,hi]) 2
    rw [sq_abs] at hs
    exact pow_le_pow_left₀ ht.le hs k
  have hk' : 0 ≤ 2*(k:ℝ)-1 := by
    have h1 : 1 ≤ (k : ℝ) := by exact_mod_cast hk
    linarith
  have he := Real.exp_pos 1
  have hfac : 2 * Real.exp 1 * h * (2*k-1) / (P*R) ≤ t * Real.exp (-1) := by
    rw [Real.exp_neg]
    unfold t
    rw [div_le_iff₀ (sq_pos_of_pos hd)] at hrows
    field_simp
    linarith only [hrows]
  have hpoint (i : ι) : μ.real {w | t^k ≤ Z i w} ≤ Real.exp (-1)^k := by
    apply le_of_mul_le_mul_left _ (pow_pos ht k)
    rw [← mul_pow]
    refine (mul_meas_ge_le_integral_of_nonneg (μ := μ) (f := Z i)
      (Eventually.of_forall (fun w => pow_nonneg (sq_nonneg _) k)) (hint i) _).trans ?_
    exact (hmom i).trans (pow_le_pow_left₀ (by positivity) hfac k)
  refine (measureReal_mono hsub).trans ((measureReal_iUnion_fintype_le _).trans ?_)
  refine (Finset.sum_le_sum (fun i _ => hpoint i)).trans ?_
  rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
  have hc : (Fintype.card ι : ℝ) ≤ (9:ℝ)^q := by exact_mod_cast hcard
  refine (mul_le_mul_of_nonneg_right hc (by positivity)).trans ?_
  rw [← Real.exp_nat_mul, ← Real.exp_log (show 0 < (9:ℝ)^q by positivity),
      Real.log_pow, ← Real.exp_add, ← Real.exp_log hη, Real.exp_le_exp]
  rw [Real.log_div one_ne_zero hη.ne', Real.log_one] at horder
  linarith only [horder]

end TTsDGMRES.BTTS
