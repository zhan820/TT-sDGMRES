import TTsDGMRES.BTTSConvex
import TTsDGMRES.BTTSReplace
import TTsDGMRES.BTTSExact

/-! From one scaled orthogonal core to the product comparison for a whole
block. Square cores are eliminated before the moment comparison. -/
noncomputable section
open MeasureTheory ProbabilityTheory
namespace TTsDGMRES.BTTS

def cuts : Shape → ℕ
  | [] => 0
  | (d,r)::L => if r < d then cuts L + 1 else cuts L

def capped (R : ℕ) (L : Shape) : Prop := ∀ p ∈ L, p.2 = min R p.1

lemma cuts_le (L : Shape) : cuts L ≤ L.length := by
  induction L with
  | nil => simp [cuts]
  | cons p l ih =>
    obtain ⟨d,r⟩ := p
    simp only [cuts,List.length_cons]
    split <;> omega

lemma zero_cuts {R : ℕ} {L : Shape} (cap : capped R L) :
    cuts L = 0 → noReduction L := by
  induction L with
  | nil => simp [noReduction]
  | cons p l ih =>
    obtain ⟨d,r⟩ := p
    have hr : r = min R d := cap (d,r) (by simp)
    have hl : capped R l := fun p h => cap p (List.mem_cons_of_mem _ h)
    simp only [cuts,noReduction,List.forall_mem_cons]
    split
    · omega
    · exact fun h => ⟨by omega,ih hl h⟩

variable {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]
variable {d n r R : ℕ} {A : Ω → Form d} {X : Ω → Rows n d}

lemma Core.replace_step (C : Core μ A r) (hx : Measurable X) (ind : IndepFun X A μ)
    (hi : Mild μ (fun w => total (X w)))
    {ν ξ : Measure ℝ} {f g : ℕ → ℝ}
    (old : Major μ (fun w => total (X w)) ν f)
    (new : Major μ (beta A r ⟨0,C.hd⟩) ξ g) :
    ∃ ζ, Major μ (fun w => step r (X w) (A w)) ζ (fun j => f j * g j) := by
  letI := old.prob
  letI := new.prob
  have pair := old.mild.product new.mild
  refine ⟨_,major_map pair ?_ ?_⟩
  · intro j
    simp only [id_eq,mul_pow]
    rw [integral_prod_mul (f := fun y : ℝ => y ^ j) (g := fun z : ℝ => z ^ j),
      old.raw,new.raw]
  intro k a b
  have hm : Measurable (fun p : Rows n d × Form d => test k a b (step r p.1 p.2)) := by
    have h := step_meas (d := d) (n := n) r
    unfold test
    exact (Measurable.add (measurable_const.mul h) measurable_const).pow_const _
  have hdec := decouple hx C.meas ind hm ((C.mild_step hx hi).test_int k a b)
  have hp := pair.test_int k a b
  rw [hdec.2,integral_prod_symm _ hp]
  refine through_product hdec.1 ((hi.product new.mild).test_int k a b)
    hp.integral_prod_right ?_ ?_
  · intro w
    refine (C.fibre_test (X w) k a b).trans ?_
    simpa only [test,mul_assoc] using new.order k (a * total (X w)) b
  · intro z
    have e (u : ℝ) : test k a b (u*z) = test k (a*z) b u := by unfold test; ring
    simp only [id_eq,e]
    exact old.order k _ b

theorem Sweep.dominate {m : ℝ} {L : Shape} {Y : Ω → ℝ}
    (s : Sweep μ m L Y) (cap : capped R L) :
    ∃ ν, Major μ Y ν (fun j => m^j * rising (2/R) j ^ cuts L) := by
  induction s with
  | input eq =>
    rw [show _ = (fun _ : Ω => m) from funext eq]
    refine ⟨_,major_map (constant_mild m) (fun j => ?_) (fun _ _ _ => le_rfl)⟩
    simp [cuts]
  | @next d n r A X L Y core mx ind tail eq ih =>
    have hr : r = min R d := cap (d,r) (by simp)
    have hl : capped R L := fun p h => cap p (List.mem_cons_of_mem _ h)
    obtain ⟨ν,hν⟩ := ih hl
    rw [funext eq,cuts]
    split
    · have er : r = R := by omega
      clear hr
      subst r
      obtain ⟨ξ,hξ⟩ := core.major
      simpa only [pow_succ,mul_assoc] using core.replace_step mx ind tail.mild hν hξ
    · have er : r = d := by omega
      clear hr
      subst r
      simp only [square_step core]
      exact ⟨ν,hν⟩

end TTsDGMRES.BTTS
