import TTsDGMRES.BTTSDesign

/-! From the moment of each fixed direction to the simultaneous event.
The witness for failure may depend on the random outcome. -/
noncomputable section
open MeasureTheory Filter
namespace TTsDGMRES.BTTS
variable {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]
variable {d : ℕ}

/-- A fixed-coordinate quadratic sketch error. -/
def failure (H : Ω → Form d) (δ : ℝ) : Set Ω :=
  {w | ∃ x, δ * mass x < |quad (H w) x|}

omit [IsProbabilityMeasure μ] in
theorem mean_stat (H : Ω → Form d) (h : ∀ w, symm (H w)) {v : ℝ}
    (hi : ∀ x, Integrable (fun w => quad (H w) x ^ 2) μ)
    (hm : ∀ x, (∫ w, quad (H w) x ^ 2 ∂μ) ≤ mass x ^ 2 * v) :
    (∫ w, stat (H w) ∂μ) ≤ d * ((d:ℝ)+2) * v := by
  have hh := (mean_design H h hi).2
  have a := Finset.sum_le_sum (s := Finset.univ) (fun i _ => hm (axis i))
  have b := Finset.sum_le_sum (s := Finset.univ) (fun i _ => hm (sign i))
  simp only [mass_axis,one_pow,one_mul, Finset.sum_const,Finset.card_univ,Fintype.card_fin,
    nsmul_eq_mul] at a
  simp only [mass_sign, Finset.sum_const,Finset.card_univ,nsmul_eq_mul] at b
  apply le_of_mul_le_mul_left _ (count_pos d)
  rw [hh]
  refine (add_le_add b (mul_le_mul_of_nonneg_left a
    (mul_nonneg (by norm_num) (count_pos d).le))).trans ?_
  unfold countSign
  exact le_of_eq (by ring)

theorem uniform_embedding (H : Ω → Form d) (h : ∀ w, symm (H w)) {v δ η : ℝ}
    (hd : 0 < δ)
    (hi : ∀ x, Integrable (fun w => quad (H w) x ^ 2) μ)
    (hm : ∀ x, (∫ w, quad (H w) x ^ 2 ∂μ) ≤ mass x ^ 2 * v)
    (hsz : d * ((d:ℝ)+1) * v ≤ 2*η*δ^2) :
    μ.real (failure H δ) ≤ η := by
  let t := 2*((d:ℝ)+2)*δ^2 / ((d:ℝ)+1)
  have ht : 0 < t := by unfold t; positivity
  have sub : failure H δ ⊆ {w | t ≤ stat (H w)} := by
    rintro w ⟨x,hx⟩
    have h0 := mass_nonneg x
    have hp : 0 < mass x := by
      by_contra! he
      have h1 := all_directions (H w) x
      rw [le_antisymm he h0] at hx h1
      have hn := sq_pos_of_ne_zero (show quad (H w) x ≠ 0 by simpa using hx)
      nlinarith only [h1,mul_pos (show 0 < 2*((d:ℝ)+2) by positivity) hn]
    have ha := pow_le_pow_left₀ (mul_nonneg hd.le h0) hx.le 2
    rw [sq_abs] at ha
    change t ≤ stat (H w)
    unfold t
    rw [div_le_iff₀ (by positivity)]
    apply le_of_mul_le_mul_left _ (pow_pos hp 2)
    linarith only [all_directions (H w) x,
      mul_le_mul_of_nonneg_left ha (show 0 ≤ 2*((d:ℝ)+2) by positivity)]
  refine (measureReal_mono sub).trans ?_
  apply le_of_mul_le_mul_left _ ht
  refine (mul_meas_ge_le_integral_of_nonneg (μ := μ) (f := fun w => stat (H w))
    (Eventually.of_forall fun _ => stat_nonneg _) (mean_design H h hi).1 t).trans ?_
  refine (mean_stat H h hi hm).trans ?_
  unfold t
  rw [div_mul_eq_mul_div,le_div_iff₀ (by positivity)]
  linarith only [mul_le_mul_of_nonneg_left hsz (show 0 ≤ (d:ℝ)+2 by positivity)]

end TTsDGMRES.BTTS
