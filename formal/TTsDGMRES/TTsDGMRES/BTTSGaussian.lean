import TTsDGMRES.BTTSCore
import Mathlib.MeasureTheory.Measure.Haar.InnerProductSpace
import Mathlib.MeasureTheory.Measure.WithDensity
import Mathlib.Analysis.InnerProductSpace.Projection.FiniteDimensional

/-! The QR law. Work with an unnormalised radial joint density and specify
thin QR by its two geometric properties. The sign convention for Q cancels. -/
noncomputable section
open MeasureTheory Filter
open scoped InnerProductSpace ENNReal
namespace TTsDGMRES.BTTS

abbrev Space (d : ℕ) := EuclideanSpace ℝ (Fin d)
abbrev Sample (r d : ℕ) := Fin r → Space d
variable {d r : ℕ}

def vec (x : Vec d) : Space d := WithLp.toLp 2 x
def colSpace (z : Sample r d) := Submodule.span ℝ (Set.range z)
def liftRows (Q : Rows r d) : Sample r d := fun k => vec (Q k)

lemma vec_norm (x : Vec d) : ‖vec x‖^2 = mass x := by
  simp [vec,EuclideanSpace.norm_sq_eq,mass,sq_abs,Real.norm_eq_abs]

lemma vec_inner (x y : Vec d) : ⟪vec x,vec y⟫_ℝ = ∑ i, y i * x i := by
  simp [vec,PiLp.inner_apply]

lemma frame_projection {Q : Rows r d} (ho : orthRows Q) (x : Vec d) :
    (colSpace (liftRows Q)).starProjection (vec x) =
      ∑ k, (act Q x k) • vec (Q k) := by
  apply Submodule.eq_starProjection_of_mem_of_inner_eq_zero
  · exact Submodule.sum_mem _ fun k _ => Submodule.smul_mem _ _ (Submodule.subset_span
      (show vec (Q k) ∈ Set.range (liftRows Q) from ⟨k,rfl⟩))
  · intro w hw
    unfold colSpace at hw
    induction hw using Submodule.span_induction with
    | mem y hy =>
      obtain ⟨l,rfl⟩ := hy
      rw [inner_sub_left, sum_inner]
      have e (k : Fin r) : ⟪vec (Q k), liftRows Q l⟫_ℝ = if k = l then 1 else 0 :=
        (vec_inner _ _).trans (ho l k)
      simp only [real_inner_smul_left,e]
      simp [mul_ite,liftRows,vec_inner,act]
    | zero => simp
    | add y z _ _ hy hz => rw [inner_add_right,hy,hz,add_zero]
    | smul a y _ hy => rw [inner_smul_right,hy,mul_zero]

theorem qr_energy {Q : Rows r d} {z : Sample r d}
    (ho : orthRows Q) (hq : colSpace (liftRows Q) = colSpace z) (x : Vec d) :
    quad (gram Q) x = ‖(colSpace z).starProjection (vec x)‖^2 := by
  rw [← hq,gram_quad]
  have hi : ⟪(colSpace (liftRows Q)).starProjection (vec x),vec x⟫_ℝ =
      ‖(colSpace (liftRows Q)).starProjection (vec x)‖^2 :=
    Submodule.re_inner_starProjection_eq_normSq (colSpace (liftRows Q)) (vec x)
  rw [← hi,frame_projection ho,sum_inner]
  refine Finset.sum_congr rfl fun k _ => ?_
  rw [real_inner_smul_left,real_inner_comm,vec_inner,sq]
  rfl

def spin (U : Space d ≃ₗᵢ[ℝ] Space d) (z : Sample r d) : Sample r d := fun k => U (z k)

lemma colSpace_spin (U : Space d ≃ₗᵢ[ℝ] Space d) (z : Sample r d) :
    colSpace (spin U z) = (colSpace z).map (U.toLinearEquiv : Space d →ₗ[ℝ] Space d) := by
  unfold colSpace
  rw [Submodule.map_span, ← Set.range_comp]
  rfl

lemma orthogonal_move (x : Vec d) (i : Fin d) :
    ∃ U : Space d ≃ₗᵢ[ℝ] Space d, U (vec x) = ‖vec x‖ • vec (axis i) := by
  have h : ‖vec (axis i)‖ = 1 := by
    have e := vec_norm (axis i)
    rw [mass_axis] at e
    nlinarith [norm_nonneg (vec (axis i))]
  have he : ‖vec x‖ = ‖‖vec x‖ • vec (axis i)‖ := by
    rw [norm_smul,Real.norm_eq_abs,abs_of_nonneg (norm_nonneg _),h,mul_one]
  exact ⟨_,Submodule.reflection_sub he⟩

lemma moved_energy (U : Space d ≃ₗᵢ[ℝ] Space d) (z : Sample r d)
    {x : Vec d} {i : Fin d} (hu : U (vec x) = ‖vec x‖ • vec (axis i)) :
    ‖(colSpace z).starProjection (vec x)‖^2 =
      mass x * ‖(colSpace (spin U z)).starProjection (vec (axis i))‖^2 := by
  have h := Submodule.starProjection_map_apply U (colSpace z) (U (vec x))
  rw [U.symm_apply_apply,hu,map_smul] at h
  simp only [colSpace_spin]
  have e := congrArg (fun y => ‖y‖^2) h
  simp only [norm_smul,Real.norm_eq_abs,abs_of_nonneg (norm_nonneg _),U.norm_map,
    mul_pow,vec_norm] at e
  exact e.symm

def gaussianWeight (c : ℝ) (z : Sample r d) : ℝ≥0∞ :=
  ENNReal.ofReal (c * Real.exp (-(∑ k, ‖z k‖^2) / 2))

def gauss (r d : ℕ) (c : ℝ) : Measure (Sample r d) :=
  (Measure.pi fun _ : Fin r => (volume : Measure (Space d))).withDensity (gaussianWeight c)

/-- Change variables in the full Gaussian matrix density, all columns at once. -/
theorem gaussian_spin (U : Space d ≃ₗᵢ[ℝ] Space d) (c : ℝ) :
    MeasurePreserving (spin U) (gauss r d c) (gauss r d c) := by
  let ν := fun _ : Fin r => (volume : Measure (Space d))
  have h : MeasurePreserving (spin U) (Measure.pi ν) (Measure.pi ν) :=
    measurePreserving_pi ν ν (f := fun _ => U) fun _ => U.measurePreserving
  refine ⟨h.measurable,?_⟩
  have hm : Measurable (gaussianWeight (r := r) (d := d) c) := by
    unfold gaussianWeight
    fun_prop
  ext s hs
  rw [Measure.map_apply h.measurable hs, gauss, withDensity_apply _ (h.measurable hs),
    withDensity_apply _ hs]
  have hi := setLIntegral_map (μ := Measure.pi ν) hs hm h.measurable
  rw [h.map_eq] at hi
  have he (z : Sample r d) : gaussianWeight c (spin U z) = gaussianWeight c z := by
    simp [gaussianWeight,spin]
  simp only [he] at hi
  exact hi.symm

/-- A measurable thin QR selector. Only its Gram projector must be measurable.
On the null set where thin QR fails it may return any orthonormal frame. -/
structure ThinQR (Q : Sample r d → Rows r d) (c : ℝ) : Prop where
  measured : Measurable (fun z => gram (Q z))
  orth : ∀ z, orthRows (Q z)
  span : ∀ᵐ z ∂gauss r d c, colSpace (liftRows (Q z)) = colSpace z

theorem ThinQR.invariant {Q : Sample r d → Rows r d} {c : ℝ} (h : ThinQR Q c)
    (x : Vec d) (i : Fin d) :
    (gauss r d c).map (fun z => quad (gram (Q z)) x) =
      (gauss r d c).map (fun z => mass x * quad (gram (Q z)) (axis i)) := by
  obtain ⟨U,hU⟩ := orthogonal_move x i
  have hm := gaussian_spin (r := r) U c
  let f := fun z => mass x * quad (gram (Q z)) (axis i)
  have hf : Measurable f := measurable_const.mul ((quad_measurable _).comp h.measured)
  have eq : (gauss r d c).map (f ∘ spin U) = (gauss r d c).map f := by
    rw [← Measure.map_map hf hm.measurable,hm.map_eq]
  refine Eq.trans (Measure.map_congr ?_) eq
  filter_upwards [h.span,hm.quasiMeasurePreserving.ae h.span] with z hz hw
  change quad (gram (Q z)) x = mass x * quad (gram (Q (spin U z))) (axis i)
  rw [qr_energy (h.orth _) hz,qr_energy (h.orth _) hw]
  exact moved_energy U z hU

theorem ThinQR.core {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω}
    {Q : Sample r d → Rows r d} {c : ℝ} (h : ThinQR Q c)
    (hd : 0 < d) (hr : 0 < r) {Z : Ω → Sample r d}
    (hZ : Measurable Z) (law : μ.map Z = gauss r d c) :
    Core μ (fun w => gram (Q (Z w))) r := by
  refine ⟨hd,hr,h.measured.comp hZ,fun w => ⟨_,h.orth (Z w),rfl⟩,fun x => ?_⟩
  let i : Fin d := ⟨0,hd⟩
  have hm : Measurable (fun z => quad (gram (Q z)) x) := (quad_measurable x).comp h.measured
  have hn : Measurable (fun z => mass x * quad (gram (Q z)) (axis i)) :=
    measurable_const.mul ((quad_measurable _).comp h.measured)
  have he := h.invariant x i
  rw [← law,Measure.map_map hm hZ,Measure.map_map hn hZ] at he
  exact he

end TTsDGMRES.BTTS
