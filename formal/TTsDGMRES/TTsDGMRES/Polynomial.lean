import TTsDGMRES.Decay

/-! The binomial polynomial in (4.27). The identity holds over a commutative ring,
so it can be instantiated in the polynomial ring itself. No differentiation or
division by a power of x is needed. -/
noncomputable section
namespace TTsDGMRES
variable {R : Type*} [CommRing R]

def truncSeries (m a : ℕ) (x : R) :=
  ∑ i ∈ Finset.range (a+1), ((m+i-1).choose i : R) * x^i

theorem series_step (m a : ℕ) (x : R) :
    (1-x) * truncSeries (m+1) a x =
    truncSeries m a x - ((m+a).choose a : R) * x^(a+1) := by
  induction a with
  | zero => simp [truncSeries]
  | succ a ih =>
    unfold truncSeries at ih ⊢
    rw [Finset.sum_range_succ _ (a+1), Finset.sum_range_succ _ (a+1),
        mul_add, ih, show m+1+(a+1)-1 = (m+a)+1 by omega,
        show m+(a+1)-1 = m+a by omega, ← Nat.add_assoc m a 1,
        Nat.choose_succ_succ, Nat.cast_add, pow_succ x (a+1)]
    ring

theorem series_zero (a : ℕ) (x : R) : truncSeries 0 a x = 1 := by
  induction a with
  | zero => simp [truncSeries]
  | succ a ih =>
    unfold truncSeries at ih ⊢
    rw [Finset.sum_range_succ, ih, show 0+(a+1)-1 = a by omega,
      Nat.choose_eq_zero_of_lt (by omega : a < a+1)]
    simp

/-- 1-p is divisible by x^(a+1). The factor sums m powers of degree ≤ m-1. -/
theorem eq427 (m a : ℕ) (x : R) :
    (1-x)^m * truncSeries m a x =
    1 - x^(a+1) * ∑ k ∈ Finset.range m, ((k+a).choose a : R) * (1-x)^k := by
  induction m with
  | zero => simp [series_zero]
  | succ m ih =>
    rw [pow_succ, mul_assoc, series_step, mul_sub, ih, Finset.sum_range_succ]
    ring

theorem neumann_factor (m : ℕ) (x : R) :
    truncSeries m 1 x = 1 + (m : R)*x := by
  unfold truncSeries
  rw [Finset.sum_range_succ]
  simp

end TTsDGMRES
