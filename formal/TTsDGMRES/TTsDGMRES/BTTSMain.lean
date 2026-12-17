import TTsDGMRES.BTTSHigh

/-! Theorem 3.1. A single event for every vector in a fixed subspace.
Here x is the coordinate vector in an orthonormal basis, and T b w is the
restricted block. Neither the net nor a selected maximizer occurs in the
statement. -/
noncomputable section
open MeasureTheory ProbabilityTheory
namespace TTsDGMRES.BTTS
variable {Ω : Type*} {q P R : ℕ} {L : Shape}

/-- The PR coordinates of (3.4), grouped by block. -/
def sketch (T : Fin P → Ω → Rows R q) (w : Ω) (x : Vec q) : Rows P R :=
  fun i => (Real.sqrt (P:ℝ))⁻¹ • act (T i w) x

theorem sketch_sq (T : Fin P → Ω → Rows R q) (w : Ω) (x : Vec q) :
    total (sketch T w x) = stacked (blockEnergy T x) w := by
  simp only [total,sketch,stacked,blockEnergy,mass,Pi.smul_apply,smul_eq_mul,
    mul_pow,inv_pow,Real.sq_sqrt (by positivity : 0 ≤ (P:ℝ)),← Finset.mul_sum,
    div_eq_inv_mul]

lemma recover (M : Rows R q) (i j : Fin q) :
    gram M i j = (mass (act M (axis i + axis j)) - mass (act M (axis i)) -
      mass (act M (axis j))) / 2 := by
  have e (k : Fin R) : act M (axis i + axis j) k = M k i + M k j := by
    simp [act,axis,mul_add,mul_ite,Finset.sum_add_distrib]
  have f (k : Fin R) (l : Fin q) : act M (axis l) k = M k l := by
    simp [act,axis,mul_ite]
  simp only [gram,mass,e,f,← Finset.sum_sub_distrib,Finset.sum_div]
  exact Finset.sum_congr rfl fun k _ => by ring

variable [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]

/-- Measurability of the simultaneous event follows from finitely many
directions by polarization and closedness in the space of Gram matrices. -/
theorem measurable_isometry (T : Fin P → Ω → Rows R q)
    (paths : ∀ x b, Sweep μ (mass x) L (blockEnergy T x b)) (δ : ℝ) :
    MeasurableSet {w | isometry T δ w} := by
  have h (b : Fin P) (x : Vec q) : Measurable (fun w => mass (act (T b w) x)) :=
    (paths x b).mild.meas
  have hm : Measurable (defect T) := by
    refine measurable_pi_lambda _ (fun i => measurable_pi_lambda _ (fun j => ?_))
    have hg (b : Fin P) : Measurable (fun w => gram (T b w) i j) := by
      simp only [recover]
      exact (((h b _).sub (h b _)).sub (h b _)).div_const _
    unfold defect
    fun_prop
  let F (x : Vec q) := {H : Form q | |quad H x| ≤ δ * mass x}
  have hc (x : Vec q) : IsClosed (F x) := by
    apply isClosed_le _ continuous_const
    unfold quad
    fun_prop
  have he : {w | isometry T δ w} = defect T ⁻¹' (⋂ x, F x) := by
    rw [good_event]
    ext w
    simp [failure,F]
  rw [he]
  exact (isClosed_iInter hc).measurableSet.preimage hm

/-- The half-order k, so the even exponent in (3.7b) is p = 2k. -/
def halfOrder (q : ℕ) (η : ℝ) : ℕ := ⌈(q:ℝ) * Real.log 9 + Real.log (1/η)⌉₊

/-- Exact preservation, the second-moment condition, and the high-moment
condition, in the order in which they appear in Theorem 3.1. -/
def sufficient (q P R : ℕ) (L : Shape) (δ η : ℝ) : Prop :=
  cuts L = 0 ∨
  q * ((q:ℝ)+1) / (2*η*δ^2) * (inflation L - 1) ≤ P ∨
  (2 * (cuts L:ℝ) * (2*(halfOrder q η:ℝ)-1) ≤ R ∧
    8 * (Real.exp 1)^2 * cuts L * (2*(halfOrder q η:ℝ)-1) / δ^2 ≤ (P:ℝ)*R)

theorem theorem31 (T : Fin P → Ω → Rows R q)
    (hp : 0 < P) (hR : 0 < R) (hq : 0 < q)
    (paths : ∀ x b, GaussianSweep μ (mass x) L (blockEnergy T x b))
    (ind : iIndepFun T μ) (cap : capped R L)
    {δ η : ℝ} (hd : 0 < δ) (he : 0 < η) (he1 : η < 1)
    (hs : sufficient q P R L δ η) :
    let E := {w | ∀ x, (1-δ) * mass x ≤ total (sketch T w x) ∧
      total (sketch T w x) ≤ (1+δ) * mass x}
    MeasurableSet E ∧ 1 - η ≤ μ.real E := by
  simp only [sketch_sq]
  refine ⟨measurable_isometry T (fun x b => (paths x b).toSweep) δ,?_⟩
  change 1 - η ≤ μ.real {w | isometry T δ w}
  by_cases hz : cuts L = 0
  · have e : {w | isometry T δ w} = Set.univ := by
      refine Set.eq_univ_of_forall fun w x => ?_
      rw [gaussian_exact T hp paths (zero_cuts cap hz)]
      constructor <;> nlinarith [mul_nonneg hd.le (mass_nonneg x)]
    rw [e,probReal_univ]
    linarith
  rcases hs with h|h|⟨hr,hs⟩
  · exact (hz h).elim
  · exact gaussian_eq37a T hp paths (fun _ _ hij => ind.indepFun hij) hd he h
  · have hk : 1 ≤ halfOrder q η := by
      apply Nat.ceil_pos.mpr
      exact add_pos (mul_pos (by exact_mod_cast hq) (Real.log_pos (by norm_num)))
        (Real.log_pos ((lt_div_iff₀ he).2 (by simpa using he1)))
    exact gaussian_eq37b T hp hR hq paths ind cap (Nat.pos_of_ne_zero hz)
      hd he hk (Nat.le_ceil _) hr hs

end TTsDGMRES.BTTS
