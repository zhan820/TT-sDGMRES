import TTsDGMRES.BTTSOrder

/-! Independent replacement of one argument at a time. The one-dimensional
tests need only shifted even powers. -/
noncomputable section
open MeasureTheory ProbabilityTheory Filter
namespace TTsDGMRES.BTTS
variable {Ω Λ : Type*} [MeasurableSpace Ω] [MeasurableSpace Λ]
    {μ : Measure Ω} {ν : Measure Λ} {X Y : Ω → ℝ} {W Z : Λ → ℝ}

lemma through_product {F : Ω → ℝ} {G : Ω × Λ → ℝ} {H : Λ → ℝ}
    [IsProbabilityMeasure μ] [IsProbabilityMeasure ν]
    (fi : Integrable F μ) (gi : Integrable G (μ.prod ν)) (hi : Integrable H ν)
    (left : ∀ w, F w ≤ ∫ z, G (w,z) ∂ν)
    (right : ∀ z, (∫ w, G (w,z) ∂μ) ≤ H z) :
    (∫ w, F w ∂μ) ≤ ∫ z, H z ∂ν := by
  refine (integral_mono fi gi.integral_prod_left left).trans ?_
  rw [← integral_prod G gi,integral_prod_symm G gi]
  exact integral_mono gi.integral_prod_right hi right

variable [IsProbabilityMeasure μ] [IsProbabilityMeasure ν]

lemma Below.sum (hx : Mild μ X) (hy : Mild μ Y) (hw : Mild ν W) (hz : Mild ν Z)
    (ix : IndepFun X Y μ) (iw : IndepFun W Z ν)
    (bx : Below μ X ν W) (by' : Below μ Y ν Z) :
    Below μ (fun u => X u + Y u) ν (fun v => W v + Z v) := by
  intro k a b
  have hm : Measurable (fun p : ℝ × ℝ => test k a b (p.1 + p.2)) := by unfold test; fun_prop
  have l := decouple hx.meas hy.meas ix hm ((hx.add hy).test_int k a b)
  have r := decouple hz.meas hw.meas iw.symm hm ((hz.add hw).test_int k a b)
  have e (v : Λ) : W v + Z v = Z v + W v := add_comm _ _
  simp only [e]
  rw [l.2,r.2]
  refine through_product l.1 ((hx.sum_pair hz).test_int k a b) r.1 ?_ ?_
  · intro u
    have t (y : ℝ) : test k a b (X u + y) = test k a (a*X u + b) y := by
      unfold test; ring
    simp only [t]
    exact by' k a _
  · intro v
    have t (y : ℝ) : test k a b (y + Z v) = test k a (a*Z v + b) y := by
      unfold test; ring
    have s (y : ℝ) : test k a b (Z v + y) = test k a (a*Z v + b) y := by
      rw [add_comm (Z v),t]
    simp only [s,t]
    exact bx k a _

lemma Below.sum_all {P : ℕ} {U : Fin P → Ω → ℝ} {V : Fin P → Λ → ℝ}
    (hu : ∀ i, Mild μ (U i)) (hv : ∀ i, Mild ν (V i))
    (iu : iIndepFun U μ) (iv : iIndepFun V ν) (b : ∀ i, Below μ (U i) ν (V i))
    (s : Finset (Fin P)) :
    Mild μ (∑ i ∈ s, U i) ∧ Mild ν (∑ i ∈ s, V i) ∧
    Below μ (∑ i ∈ s, U i) ν (∑ i ∈ s, V i) := by
  induction s using Finset.induction_on with
  | empty =>
    rw [Finset.sum_empty,Finset.sum_empty]
    refine ⟨constant_mild _,constant_mild _,?_⟩
    intro k a c
    simp
  | @insert i s hn ih =>
    have il := iu.indepFun_finset_sum_of_notMem (fun j => (hu j).meas) hn
    have ir := iv.indepFun_finset_sum_of_notMem (fun j => (hv j).meas) hn
    rw [Finset.sum_insert hn,Finset.sum_insert hn,add_comm (U i),add_comm (V i)]
    exact ⟨ih.1.add (hu i),ih.2.1.add (hv i),
      Below.sum ih.1 (hu i) ih.2.1 (hv i) il ir ih.2.2 (b i)⟩

lemma stack_order {P : ℕ} {U : Fin P → Ω → ℝ} {V : Fin P → Λ → ℝ}
    (hu : ∀ i, Mild μ (U i)) (hv : ∀ i, Mild ν (V i))
    (iu : iIndepFun U μ) (iv : iIndepFun V ν) (b : ∀ i, Below μ (U i) ν (V i)) (k : ℕ) :
    Integrable (fun w => ((stacked U w - 1)^2)^k) μ ∧
    (∫ w, ((stacked U w - 1)^2)^k ∂μ) ≤ ∫ v, ((stacked V v - 1)^2)^k ∂ν := by
  have a := Below.sum_all hu hv iu iv b Finset.univ
  have l := a.1.test_int k (P:ℝ)⁻¹ (-1)
  have t := a.2.2 k (P:ℝ)⁻¹ (-1)
  simp only [test,Finset.sum_apply,← div_eq_inv_mul,← sub_eq_add_neg,pow_mul] at l t
  exact ⟨l,t⟩

end TTsDGMRES.BTTS
