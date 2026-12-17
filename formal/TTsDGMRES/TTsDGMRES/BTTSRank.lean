import TTsDGMRES.BTTSGaussian
import Mathlib.Analysis.InnerProductSpace.GramSchmidtOrtho

/-! Full column rank and a measurable thin orthogonal factor. -/
noncomputable section
open MeasureTheory Filter InnerProductSpace
open scoped InnerProductSpace Classical
namespace TTsDGMRES.BTTS
variable {d r : ℕ}

lemma fresh_column (z : Sample r d) (h : r < d) :
    ∀ᵐ x ∂(volume : Measure (Space d)), x ∉ colSpace z := by
  have hp : colSpace z ≠ ⊤ := by
    have he : Module.finrank ℝ (colSpace z) ≤ Fintype.card (Fin r) :=
      finrank_range_le_card z
    intro e
    rw [e] at he
    simp [Space] at he
    omega
  exact ae_iff.mpr (by simpa using Measure.addHaar_submodule volume (colSpace z) hp)

theorem volume_full_rank (h : r ≤ d) :
    ∀ᵐ z ∂Measure.pi (fun _ : Fin r => (volume : Measure (Space d))),
      LinearIndependent ℝ z := by
  induction r with
  | zero => exact Eventually.of_forall (fun _ => linearIndependent_empty_type)
  | succ r ih =>
    let ν := fun _ : Fin (r+1) => (volume : Measure (Space d))
    let e := (MeasurableEquiv.piFinSuccAbove (fun _ : Fin (r+1) => Space d) 0).symm
    have hp := (measurePreserving_piFinSuccAbove ν 0).symm
    have hm : MeasurableSet {z : Sample (r+1) d | LinearIndependent ℝ z} :=
      isOpen_setOf_linearIndependent.measurableSet
    change ∀ᵐ z ∂Measure.pi ν, LinearIndependent ℝ z
    rw [← hp.map_eq,ae_map_iff hp.measurable.aemeasurable hm]
    have hm' : MeasurableSet {p : Space d × Sample r d | LinearIndependent ℝ (e p)} :=
      hm.preimage e.measurable
    rw [Measure.ae_prod_iff_ae_ae hm',Measure.ae_ae_comm (p := fun x z =>
      LinearIndependent ℝ (e (x,z))) hm']
    filter_upwards [ih (by omega)] with z hz
    filter_upwards [fresh_column z (by omega)] with x hx
    simpa [e,MeasurableEquiv.piFinSuccAbove_symm_apply,Fin.insertNthEquiv,
      Fin.insertNth_zero] using (hz.fin_cons hx)

theorem gaussian_full_rank (c : ℝ) (h : r ≤ d) :
    ∀ᵐ z ∂gauss r d c, LinearIndependent ℝ z :=
  (withDensity_absolutelyContinuous _ _).ae_le (volume_full_rank h)

end TTsDGMRES.BTTS
