import TTsDGMRES.BTTSCore
import Mathlib.Analysis.Calculus.ParametricIntegral
import Mathlib.Analysis.Calculus.Deriv.Pow

/-! Differentiation restricted to bounded families of quadratic coefficients. -/
noncomputable section
open MeasureTheory Filter Metric
namespace TTsDGMRES.BTTS
variable {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]
variable {E : Type*} [NormedAddCommGroup E] [ProperSpace E]
    [MeasurableSpace E] [BorelSpace E]
lemma compact_integrable {Z : Ω → E} (hz : Measurable Z)
    {M : ℝ} (hb : ∀ w, ‖Z w‖ ≤ M) {f : E → ℝ} (hf : Continuous f) :
    Integrable (fun w => f (Z w)) μ := by
  obtain ⟨c,hc⟩ := (isCompact_closedBall (0 : E) M).exists_bound_of_continuousOn hf.continuousOn
  exact Integrable.of_bound (hf.measurable.comp hz).aestronglyMeasurable c
    (Eventually.of_forall fun w => hc _ (by simpa using hb w))

lemma compact_deriv {Z : Ω → E} (hz : Measurable Z)
    {M : ℝ} (hb : ∀ w, ‖Z w‖ ≤ M) (f g : ℝ → E → ℝ)
    (hc : Continuous (Function.uncurry f)) (hg : Continuous (Function.uncurry g))
    (hd : ∀ t z, HasDerivAt (fun s => f s z) (g t z) t) (x : ℝ) :
    HasDerivAt (fun t => ∫ w, f t (Z w) ∂μ) (∫ w, g x (Z w) ∂μ) x := by
  obtain ⟨c,hb'⟩ := ((isCompact_closedBall x 1).prod
    (isCompact_closedBall (0 : E) M)).exists_bound_of_continuousOn hg.continuousOn
  have hf (t : ℝ) : Continuous (f t) := hc.comp (continuous_const.prodMk continuous_id)
  have hi : Continuous (g x) := hg.comp (continuous_const.prodMk continuous_id)
  refine (hasDerivAt_integral_of_dominated_loc_of_deriv_le (F := fun t w => f t (Z w))
    (F' := fun t w => g t (Z w)) (bound := fun _ => c) (x₀ := x) zero_lt_one
    (Eventually.of_forall fun t => ((hf t).measurable.comp hz).aestronglyMeasurable)
    (compact_integrable hz hb (hf x)) (hi.measurable.comp hz).aestronglyMeasurable ?_
    (integrable_const _) (Eventually.of_forall fun w t _ => hd t (Z w))).2
  exact Eventually.of_forall fun w t ht => hb' (t,Z w)
    ⟨ball_subset_closedBall ht,by simpa using hb w⟩

abbrev Jet := ℝ × ℝ × ℝ
def lineQ (t : ℝ) (a : Jet) := a.1 + 2*a.2.1*t + a.2.2*t^2
def slopeQ (t : ℝ) (a : Jet) := 2*a.2.1 + 2*a.2.2*t
def lap (n : ℕ) (a : Jet) := 2*((n:ℝ)+1)*a.1^n*a.2.1^2 + a.1^(n+1)*a.2.2

lemma line_deriv (t : ℝ) (a : Jet) :
    HasDerivAt (fun s => lineQ s a) (slopeQ t a) t := by
  have h := ((hasDerivAt_const t a.1).add ((hasDerivAt_id' t).const_mul (2*a.2.1))).add
    (((hasDerivAt_id' t).fun_pow 2).const_mul a.2.2)
  convert h using 1
  unfold slopeQ
  norm_num
  ring

lemma power_deriv (n : ℕ) (t : ℝ) (a : Jet) :
    HasDerivAt (fun s => lineQ s a ^ (n+1))
      ((n+1:ℝ) * (lineQ t a ^ n * slopeQ t a)) t := by
  simpa [mul_assoc] using (line_deriv t a).fun_pow (n+1)

lemma lap_deriv (n : ℕ) (a : Jet) :
    HasDerivAt (fun s => lineQ s a ^ (n+1) * slopeQ s a) (2 * lap n a) 0 := by
  have h : HasDerivAt (fun s => slopeQ s a) (2*a.2.2) 0 := by
    simpa only [zero_add,mul_one] using (hasDerivAt_const (0:ℝ) (2*a.2.1)).add
      ((hasDerivAt_id' (0:ℝ)).const_mul (2*a.2.2))
  convert (power_deriv n 0 a).mul h using 1
  simp [lineQ,slopeQ,lap]
  ring

/-- If all univariate evaluations have proportional expectations, so do
the t² coefficients. No differentiation under the integral is assumed. -/
theorem lap_mean {Z : Ω → Jet} (hz : Measurable Z) {M : ℝ} (hb : ∀ w, ‖Z w‖ ≤ M)
    (n : ℕ) (a : Jet) (c : ℝ)
    (he : ∀ t, (∫ w, lineQ t (Z w)^(n+2) ∂μ) = lineQ t a^(n+2) * c) :
    (∫ w, lap n (Z w) ∂μ) = lap n a * c := by
  have h1 (t : ℝ) :
      (∫ w, lineQ t (Z w)^(n+1)*slopeQ t (Z w) ∂μ) =
        (lineQ t a^(n+1)*slopeQ t a) * c := by
    have h := compact_deriv (μ := μ) hz hb (fun t z => lineQ t z^(n+2))
      (fun t z => ((↑(n+1):ℝ)+1)*(lineQ t z^(n+1)*slopeQ t z))
      (by unfold Function.uncurry lineQ; fun_prop)
      (by unfold Function.uncurry lineQ slopeQ; fun_prop)
      (power_deriv (n+1)) t
    rw [integral_const_mul,funext he] at h
    have hh := h.unique ((power_deriv (n+1) t a).mul_const c)
    rw [mul_assoc] at hh
    exact mul_left_cancel₀ (by positivity : (↑(n+1):ℝ)+1 ≠ 0) hh
  let g := fun t z => ((n+1:ℝ) * (lineQ t z ^ n * slopeQ t z)) * slopeQ t z +
      lineQ t z ^ (n+1) * (2*z.2.2)
  have hd (t : ℝ) (z : Jet) : HasDerivAt (fun s => lineQ s z^(n+1)*slopeQ s z) (g t z) t := by
    have ht : HasDerivAt (fun s => slopeQ s z) (2*z.2.2) t := by
      simpa only [zero_add,mul_one] using (hasDerivAt_const t (2*z.2.1)).add
        ((hasDerivAt_id' t).const_mul (2*z.2.2))
    exact (power_deriv n t z).mul ht
  have h := compact_deriv (μ := μ) hz hb (fun t z => lineQ t z^(n+1)*slopeQ t z) g
    (by unfold Function.uncurry lineQ slopeQ; fun_prop)
    (by unfold Function.uncurry g lineQ slopeQ; fun_prop) hd 0
  have h0 (z : Jet) : g 0 z = 2 * lap n z := (hd 0 z).unique (lap_deriv n z)
  rw [funext h1] at h
  have hh := h.unique ((lap_deriv n a).mul_const c)
  simp only [h0,integral_const_mul] at hh
  linarith only [hh]

end TTsDGMRES.BTTS
