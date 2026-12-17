import TTsDGMRES.BTTSNet
import TTsDGMRES.BTTSProbability

/-! The only probabilistic input to the quarter-net argument is now the
fixed-vector even moment. The net does not depend on the random outcome. -/
noncomputable section
open MeasureTheory
namespace TTsDGMRES.BTTS
variable {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]
variable {q P R h k : ℕ}

theorem net_embedding (T : Fin P → Ω → Rows R q)
    (hp : 0 < P) (hr : 0 < R) (hq : 0 < q) {δ η : ℝ} (hd : 0 < δ) (he : 0 < η)
    (hk : 1 ≤ k) (ho : q * Real.log 9 + Real.log (1/η) ≤ k)
    (hs : 8 * (Real.exp 1)^2 * h * (2*k-1) / δ^2 ≤ (P:ℝ)*R)
    (mom : ∀ x : Vec q, mass x = 1 →
      Integrable (fun w => ((stacked (blockEnergy T x) w - 1)^2)^k) μ ∧
      (∫ w, ((stacked (blockEnergy T x) w - 1)^2)^k ∂μ) ≤
        (2 * Real.exp 1 * h * (2*k-1) / ((P:ℝ)*R))^k) :
    1 - η ≤ μ.real {w | isometry T δ w} := by
  classical
  obtain ⟨s,hsz,hsu,hsc⟩ := quarter_net q
  choose z hz hm using fun w => ray_max (defect T w) hq
  let X := fun w => |ray (defect T w) (z w)|
  let Y := fun (i : ↥s) w => stacked (blockEnergy T i.val.ofLp) w - 1
  have unit (i : ↥s) : mass i.val.ofLp = 1 := by
    rw [← vec_norm]
    change ‖i.val‖^2 = 1
    rw [hsu _ i.property,one_pow]
  have cover (w : Ω) : ∃ i : ↥s, X w ≤ 2*|Y i w| := by
    obtain ⟨v,hv,hdv⟩ := hsc _ (hz w)
    have ht := ray_net_point (defect T w) (z w) v (hz w) (hsu v hv) (hm w) hdv
    refine ⟨⟨v,hv⟩,?_⟩
    have hu : mass v.ofLp = 1 := unit ⟨v,hv⟩
    simpa only [ray,defect_quad,hu,X,Y] using ht
  have bound := high_moment (μ := μ) (q := q) (P := P) (R := R) (h := h) X Y hd he
    (by exact_mod_cast hp) (by exact_mod_cast hr) (by positivity) hk
    (by simpa using hsz) cover (fun i => (mom _ (unit i)).1) (fun i => (mom _ (unit i)).2) hs ho
  have sub : failure (defect T) δ ⊆ {w | δ < X w} := by
    rintro w ⟨x,hx⟩
    have hc := ray_control (defect T w) (z w) (hm w) (vec x)
    rw [vec_norm] at hc
    change |quad (defect T w) x| ≤ X w * mass x at hc
    exact lt_of_mul_lt_mul_right (hx.trans_le hc) (mass_nonneg x)
  have hf := (measureReal_mono sub).trans bound
  rw [good_event]
  have hu := measureReal_union_le (μ := μ) (failure (defect T) δ) (failure (defect T) δ)ᶜ
  rw [Set.union_compl_self,probReal_univ] at hu
  linarith only [hu,hf]

end TTsDGMRES.BTTS
