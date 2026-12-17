import TTsDGMRES.BTTSDesign

/-! First two exact moments of an orthogonal random core. Only rotation
invariance is used. The d coordinates here are the D entries of one fibre. -/
noncomputable section
open MeasureTheory Filter
namespace TTsDGMRES.BTTS
variable {d r : ℕ}

abbrev Rows (r d : ℕ) := Fin r → Vec d
def gram (Q : Rows r d) : Form d := fun i j => ∑ k, Q k i * Q k j
def orthRows (Q : Rows r d) : Prop :=
  ∀ k l, (∑ i, Q k i * Q l i) = if l = k then 1 else 0
def act (Q : Rows r d) (x : Vec d) : Vec r := fun k => ∑ i, Q k i * x i

lemma gram_symm (Q : Rows r d) : symm (gram Q) := by
  intro i j
  simp [gram,mul_comm]

lemma gram_quad (Q : Rows r d) (x : Vec d) : quad (gram Q) x = mass (act Q x) := by
  unfold mass act quad gram
  simp only [sq,Finset.sum_mul_sum]
  simp only [Finset.sum_mul]
  rw [Finset.sum_comm (f := fun k i => ∑ j, Q k i * x i * (Q k j * x j))]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun k _ => Finset.sum_congr rfl fun j _ => ?_
  ring

lemma gram_trace {Q : Rows r d} (h : orthRows Q) : tr (gram Q) = r := by
  unfold orthRows at h
  unfold tr gram
  rw [Finset.sum_comm]
  simp [h]

lemma gram_projection {Q : Rows r d} (h : orthRows Q) (i j : Fin d) :
    ∑ k, gram Q i k * gram Q j k = gram Q i j := by
  unfold orthRows at h
  unfold gram
  simp only [Finset.sum_mul_sum]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun k _ => ?_
  rw [Finset.sum_comm]
  have e (l : Fin r) (t : Fin d) : Q k i * Q k t * (Q l j * Q l t) =
      Q k i * Q l j * (Q k t * Q l t) := by ring
  simp only [e, ← Finset.mul_sum,h]
  simp [mul_ite]

lemma gram_hs {Q : Rows r d} (h : orthRows Q) : hs (gram Q) = r := by
  simp only [hs, sq, gram_projection h]
  exact gram_trace h

lemma gram_bound {Q : Rows r d} (h : orthRows Q) (x : Vec d) :
    |quad (gram Q) x| ≤ r * mass x := by
  rw [gram_quad, abs_of_nonneg (mass_nonneg _)]
  have e (k : Fin r) : (act Q x k)^2 ≤ mass x := by
    have hc := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (Q k) x
    have hn : ∑ i, (Q k i)^2 = 1 := by simp only [sq,h k k,if_true]
    rw [hn, one_mul] at hc
    exact hc
  simpa [Finset.sum_const,nsmul_eq_mul] using (Finset.sum_le_sum (s := Finset.univ)
    (fun k _ => e k))

lemma quad_measurable (x : Vec d) : Measurable (fun H : Form d => quad H x) := by
  unfold quad
  fun_prop

variable {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω}

/-- A core is specified by the unscaled orthoprojector. The law need only be
invariant when moving one fixed input to a coordinate direction. -/
structure Core (μ : Measure Ω) (A : Ω → Form d) (r : ℕ) : Prop where
  hd : 0 < d
  hr : 0 < r
  meas : Measurable A
  frame : ∀ w, ∃ Q : Rows r d, orthRows Q ∧ A w = gram Q
  rotate : ∀ x : Vec d, μ.map (fun w => quad (A w) x) =
    μ.map (fun w => mass x * quad (A w) (axis ⟨0,hd⟩))

variable {A : Ω → Form d}

lemma Core.sym (C : Core μ A r) (w : Ω) : symm (A w) := by
  obtain ⟨Q,_,e⟩ := C.frame w
  rw [e]; exact gram_symm Q

lemma Core.trace (C : Core μ A r) (w : Ω) : tr (A w) = r := by
  obtain ⟨Q,h,e⟩ := C.frame w
  rw [e]; exact gram_trace h

lemma Core.norm_sq (C : Core μ A r) (w : Ω) : hs (A w) = r := by
  obtain ⟨Q,h,e⟩ := C.frame w
  rw [e]; exact gram_hs h

variable [IsProbabilityMeasure μ]

lemma Core.finite_moment (C : Core μ A r) (x : Vec d) (p : ℕ) :
    Integrable (fun w => quad (A w) x ^ p) μ := by
  apply Integrable.of_bound (C := (r * mass x)^p)
  · exact (((quad_measurable x).comp C.meas).pow_const p).aestronglyMeasurable
  · refine Eventually.of_forall fun w => ?_
    obtain ⟨Q,h,e⟩ := C.frame w
    rw [e,Real.norm_eq_abs,abs_pow]
    exact pow_le_pow_left₀ (abs_nonneg _) (gram_bound h x) p

omit [IsProbabilityMeasure μ] in
lemma Core.radial (C : Core μ A r) (x : Vec d) (p : ℕ) :
    (∫ w, quad (A w) x ^ p ∂μ) =
      mass x ^ p * ∫ w, quad (A w) (axis ⟨0,C.hd⟩) ^ p ∂μ := by
  have h1 : Measurable (fun w => quad (A w) x) := (quad_measurable x).comp C.meas
  have h2 : Measurable (fun w => mass x * quad (A w) (axis ⟨0,C.hd⟩)) :=
    measurable_const.mul ((quad_measurable _).comp C.meas)
  have hp : Measurable (fun z : ℝ => z ^ p) := by fun_prop
  rw [← integral_map h1.aemeasurable hp.aestronglyMeasurable, C.rotate x,
      integral_map h2.aemeasurable hp.aestronglyMeasurable]
  simp only [mul_pow,integral_const_mul]

def factor (d r : ℕ) : ℝ := d * ((r:ℝ)+2) / (r * ((d:ℝ)+2))
def energy (r : ℕ) (H : Form d) (x : Vec d) := ((d:ℝ)/r) * quad H x

lemma Core.int_quad (C : Core μ A r) (x : Vec d) :
    Integrable (fun w => quad (A w) x) μ := by simpa using C.finite_moment x 1

theorem Core.first (C : Core μ A r) (x : Vec d) :
    (∫ w, energy r (A w) x ∂μ) = mass x := by
  let u := axis (d := d) ⟨0,C.hd⟩
  have hn (z : Vec d) : (∫ w, quad (A w) z ∂μ) =
      mass z * ∫ w, quad (A w) u ∂μ := by simpa [u] using C.radial z 1
  have ht : (∫ w, ∑ i, quad (A w) (axis i) ∂μ) = r := by
    simp only [quad_axis]
    change (∫ w, tr (A w) ∂μ) = r
    simp [C.trace]
  rw [sum_int (fun i => C.int_quad (axis i))] at ht
  have e (i : Fin d) : (∫ w, quad (A w) (axis i) ∂μ) = ∫ w, quad (A w) u ∂μ := by
    simpa only [mass_axis,one_mul] using hn (axis i)
  simp only [e, Finset.sum_const,Finset.card_univ,
    Fintype.card_fin,nsmul_eq_mul] at ht
  unfold energy
  rw [integral_const_mul,hn]
  have hr : 0 < (r:ℝ) := by exact_mod_cast C.hr
  field_simp
  linarith only [congrArg (fun t : ℝ => t * mass x) ht]

theorem Core.second (C : Core μ A r) (x : Vec d) :
    (∫ w, energy r (A w) x ^ 2 ∂μ) = factor d r * mass x ^ 2 := by
  have ht := (mean_design A C.sym (fun z => C.finite_moment z 2)).2
  have st (w : Ω) : stat (A w) = 2*r + (r:ℝ)^2 := by rw [stat,C.norm_sq,C.trace]
  have es (b : Signs d) := C.radial (sign b) 2
  have ea (i : Fin d) : (∫ w, quad (A w) (axis i)^2 ∂μ) = (∫ w, quad (A w) (axis ⟨0,C.hd⟩)^2 ∂μ) := by
    simpa only [mass_axis,one_pow,one_mul] using C.radial (axis i) 2
  simp only [st,integral_const,probReal_univ,one_smul,es,ea,mass_sign,
    Finset.sum_const, Finset.card_univ, Fintype.card_fin,nsmul_eq_mul] at ht
  let u := axis (d := d) ⟨0,C.hd⟩
  have hm : r * ((r:ℝ)+2) = d * ((d:ℝ)+2) * ∫ w, quad (A w) u ^ 2 ∂μ := by
    apply mul_left_cancel₀ (count_pos d).ne'
    unfold countSign u
    unfold countSign at ht
    linarith only [ht]
  simp only [energy, mul_pow, integral_const_mul, C.radial (x := x) 2, factor]
  have hr : 0 < (r:ℝ) := by exact_mod_cast C.hr
  have hd : 0 < (d:ℝ) := by exact_mod_cast C.hd
  unfold u at hm
  field_simp
  linarith only [congrArg (fun t : ℝ => t * mass x ^ 2) hm]

end TTsDGMRES.BTTS
