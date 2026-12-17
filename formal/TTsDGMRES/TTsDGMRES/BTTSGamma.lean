import TTsDGMRES.BTTSRaw
import Mathlib.Analysis.SpecialFunctions.Gamma.Basic

/-! An independent mean-one radial multiplier with the normalized chi-square
moments. Its law is constructed directly on the positive half-line. -/
noncomputable section
open MeasureTheory Filter
open scoped ENNReal
namespace TTsDGMRES.BTTS

def gammaMass (a : ℝ) (n : ℕ) := (1/a)^(a+n) * Real.Gamma (a+n)
def gammaDensity (a t : ℝ) : ℝ≥0∞ :=
  ENNReal.ofReal ((gammaMass a 0)⁻¹ * (t^(a-1) * Real.exp (-(a*t))))
def multiplier (a : ℝ) := (volume.restrict (Set.Ioi 0)).withDensity (gammaDensity a)

lemma gammaMass_pos {a : ℝ} (ha : 0 < a) (n : ℕ) : 0 < gammaMass a n := by
  unfold gammaMass
  positivity

lemma gammaMass_next {a : ℝ} (ha : 0 < a) (n : ℕ) :
    gammaMass a (n+1) = gammaMass a n * (1 + n*(1/a)) := by
  unfold gammaMass
  rw [Nat.cast_succ,← add_assoc, Real.rpow_add_one (by positivity : 1/a ≠ 0),
    Real.Gamma_add_one (by positivity : a+n ≠ 0)]
  field_simp

theorem multiplier_moment {a : ℝ} (ha : 0 < a) (n : ℕ) :
    (∫ t, t^n ∂multiplier a) = rising (1/a) n := by
  have hm : Measurable (gammaDensity a) := by unfold gammaDensity; fun_prop
  have hn : ∀ᵐ t ∂volume.restrict (Set.Ioi (0:ℝ)), gammaDensity a t < ⊤ :=
    Eventually.of_forall fun _ => ENNReal.ofReal_lt_top
  have h0 := gammaMass_pos ha 0
  rw [multiplier,integral_withDensity_eq_integral_toReal_smul hm hn]
  calc
    _ = ∫ t : ℝ in Set.Ioi 0, (gammaMass a 0)⁻¹ *
        (t^(a+n-1) * Real.exp (-(a*t))) := by
      apply setIntegral_congr_fun measurableSet_Ioi
      intro t ht
      have ht' : 0 < t := ht
      change (gammaDensity a t).toReal • t^n = (gammaMass a 0)⁻¹ *
        (t^(a+n-1) * Real.exp (-(a*t)))
      rw [gammaDensity,ENNReal.toReal_ofReal (by positivity),smul_eq_mul,
        show a+(n:ℝ)-1 = a-1+n by ring,Real.rpow_add ht',Real.rpow_natCast]
      ring
    _ = (gammaMass a 0)⁻¹ * gammaMass a n := by
      rw [integral_const_mul,Real.integral_rpow_mul_exp_neg_mul_Ioi (show 0 < a+n by positivity) ha]
      rfl
    _ = rising (1/a) n := by
      induction n with
      | zero => simp [rising,h0.ne']
      | succ n ih =>
        rw [gammaMass_next ha,← mul_assoc,ih]
        exact (Finset.prod_range_succ _ _).symm

lemma multiplier_probability {a : ℝ} (ha : 0 < a) : IsProbabilityMeasure (multiplier a) := by
  constructor
  apply (ENNReal.toReal_eq_one_iff _).mp
  have he := multiplier_moment ha 0
  simpa [rising,integral_const,measureReal_def] using he

lemma multiplier_mean {a : ℝ} (ha : 0 < a) : (∫ t, t ∂multiplier a) = 1 := by
  simpa [rising] using multiplier_moment ha 1

lemma multiplier_integrable {a : ℝ} (ha : 0 < a) (n : ℕ) :
    Integrable (fun t => t ^ n) (multiplier a) := by
  by_contra he
  have h := multiplier_moment ha n
  rw [integral_undef he] at h
  exact (rising_pos n (show 0 ≤ 1/a by positivity)).ne h

end TTsDGMRES.BTTS
