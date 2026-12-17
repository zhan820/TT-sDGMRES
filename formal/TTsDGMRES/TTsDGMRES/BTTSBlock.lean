import TTsDGMRES.BTTSFibre

/-! Right-to-left TT sweeps and independent stacking. The next reshaping
must preserve the preceding squared norm, even when it is zero. -/
noncomputable section
open MeasureTheory ProbabilityTheory
namespace TTsDGMRES.BTTS
variable {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]

abbrev Shape := List (ℕ × ℕ)
def inflation (L : Shape) : ℝ := (L.map fun a => factor a.1 a.2).prod

/-- A certificate of the energy path of a contraction. The head of the list
is the last core applied. No moment bounds occur in this definition. -/
inductive Sweep (μ : Measure Ω) (m : ℝ) : Shape → (Ω → ℝ) → Prop
  | input {Y} (eq : ∀ w, Y w = m) : Sweep μ m [] Y
  | next {d n r : ℕ} {A : Ω → Form d} {X : Ω → Rows n d} {L Y}
      (core : Core μ A r) (mx : Measurable X) (ind : IndepFun X A μ)
      (tail : Sweep μ m L (fun w => total (X w)))
      (eq : ∀ w, Y w = step r (X w) (A w)) :
      Sweep μ m ((d,r)::L) Y

theorem Sweep.moments {L : Shape} {m : ℝ} {Y : Ω → ℝ} (s : Sweep μ m L Y) :
    Integrable Y μ ∧ Integrable (fun w => Y w ^ 2) μ ∧
    (∫ w, Y w ∂μ) = m ∧ (∫ w, Y w ^ 2 ∂μ) ≤ inflation L * m^2 := by
  induction s with
  | input eq =>
    rw [show _ = (fun _ : Ω => m) from funext eq]
    simp [inflation]
  | @next d n r A X L Y core mx ind _ eq ih =>
    rw [funext eq]
    obtain ⟨i1,i2,e1,e2⟩ := core.independent_step mx ind ih.1 ih.2.1
    refine ⟨i1,i2,e1.trans ih.2.2.1, e2.trans ?_⟩
    rw [show inflation ((d,r)::L) = factor d r * inflation L by simp [inflation],mul_assoc]
    exact mul_le_mul_of_nonneg_left ih.2.2.2 (by unfold factor; positivity)

lemma Sweep.centered {L : Shape} {m : ℝ} {Y : Ω → ℝ} (s : Sweep μ m L Y) :
    Integrable (fun w => Y w - m) μ ∧
    Integrable (fun w => (Y w - m)^2) μ ∧
    (∫ w, Y w - m ∂μ) = 0 ∧
    (∫ w, (Y w - m)^2 ∂μ) ≤ (inflation L - 1) * m^2 := by
  obtain ⟨i1,i2,e1,e2⟩ := s.moments
  have he : (fun w => (Y w - m)^2) = fun w => Y w^2 - 2*m*Y w + m^2 :=
    funext fun w => by ring
  rw [he]
  refine ⟨i1.sub (integrable_const _),(i2.sub (i1.const_mul _)).add (integrable_const _),?_,?_⟩
  · rw [integral_sub i1 (integrable_const _),e1]; simp
  · have ii : Integrable (fun w => Y w^2 - 2*m*Y w) μ := i2.sub (i1.const_mul (2*m))
    rw [integral_add ii (integrable_const _),
      integral_sub i2 (i1.const_mul (2*m)),integral_const_mul,e1]
    simp only [integral_const,probReal_univ,one_smul]
    linarith only [e2]

variable {P : ℕ}

omit [IsProbabilityMeasure μ] in
lemma sum_variance (Z : Fin P → Ω → ℝ)
    (ind : ∀ i j, i ≠ j → IndepFun (Z i) (Z j) μ)
    (hi : ∀ i, Integrable (Z i) μ) (hi2 : ∀ i, Integrable (fun w => Z i w^2) μ)
    (hz : ∀ i, (∫ w, Z i w ∂μ) = 0) :
    Integrable (fun w => (∑ i, Z i w)^2) μ ∧
    (∫ w, (∑ i, Z i w)^2 ∂μ) = ∑ i, ∫ w, Z i w^2 ∂μ := by
  have hf (i j : Fin P) : Integrable (fun w => Z i w * Z j w) μ := by
    by_cases h : i = j
    · subst j
      simpa only [sq] using hi2 i
    · exact (ind i j h).integrable_mul (hi i) (hi j)
  have he (i j : Fin P) : (∫ w, Z i w * Z j w ∂μ) =
      if j = i then ∫ w, Z i w ^ 2 ∂μ else 0 := by
    split
    · subst j; simp only [sq]
    · rename_i h
      rw [(ind i j (Ne.symm h)).integral_fun_mul_eq_mul_integral
        (hi i).aestronglyMeasurable (hi j).aestronglyMeasurable, hz, zero_mul]
  have expan (w : Ω) : (∑ i, Z i w)^2 = ∑ i, ∑ j, Z i w * Z j w := by
    rw [sq, Finset.sum_mul_sum]
  simp only [expan]
  refine ⟨int_sum fun i => int_sum (hf i),?_⟩
  rw [sum_int (fun i => int_sum (hf i))]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [sum_int (hf i)]
  simp [he]

def stacked (Y : Fin P → Ω → ℝ) (w : Ω) : ℝ := (∑ b, Y b w) / P

theorem stack_variance {m : ℝ} {L : Shape} {Y : Fin P → Ω → ℝ} (hp : 0 < P)
    (hs : ∀ i, Sweep μ m L (Y i)) (ind : ∀ i j, i ≠ j → IndepFun (Y i) (Y j) μ) :
    Integrable (fun w => (stacked Y w - m)^2) μ ∧
    (∫ w, (stacked Y w - m)^2 ∂μ) ≤ m^2 * ((inflation L - 1) / P) := by
  let Z := fun i w => Y i w - m
  have hi (i j : Fin P) (h : i ≠ j) : IndepFun (Z i) (Z j) μ :=
    (ind i j h).comp (φ := fun t => t - m) (ψ := fun t => t - m) (by fun_prop) (by fun_prop)
  have hv := sum_variance Z hi (fun i => (hs i).centered.1)
    (fun i => (hs i).centered.2.1) (fun i => (hs i).centered.2.2.1)
  have hp' : 0 < (P:ℝ) := by exact_mod_cast hp
  have he (w : Ω) : (stacked Y w - m)^2 = (∑ i, Z i w)^2/(P:ℝ)^2 := by
    simp only [stacked,Z,Finset.sum_sub_distrib,Finset.sum_const,Finset.card_univ,
      Fintype.card_fin,nsmul_eq_mul]
    field_simp
  simp only [he]
  refine ⟨hv.1.div_const _, ?_⟩
  rw [integral_div,hv.2]
  refine (div_le_div_of_nonneg_right (Finset.sum_le_sum
    (fun i _ => (hs i).centered.2.2.2)) (sq_nonneg (P:ℝ))).trans ?_
  rw [Finset.sum_const,Finset.card_univ,Fintype.card_fin,nsmul_eq_mul]
  exact le_of_eq (by field_simp)

end TTsDGMRES.BTTS
