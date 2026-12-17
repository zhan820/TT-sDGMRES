import TTsDGMRES.Restart

/-! The comparison estimate and the conditional decay result. The term p(A)g
is represented by the full sum in (4.28), with no spectral assumption. -/
noncomputable section
open Filter Topology
namespace TTsDGMRES
variable {E F C : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
  [NormedAddCommGroup F] [InnerProductSpace ℝ F] [AddCommGroup C] [Module ℝ C]
  {A : E →L[ℝ] E} {a : ℕ} {b x₀ : E} {V : C →ₗ[ℝ] E} {S : E →ₗ[ℝ] F}
  {U : Submodule ℝ E} {δ : ℝ} {y z : C}

theorem comparison {g : E} {B : C →ₗ[ℝ] E} (hz : Best g B z)
    [(LinearMap.range B).HasOrthogonalProjection] (p : E) :
    ‖g - B z‖ ≤ ‖p‖ + ‖(g - p) - (LinearMap.range B).starProjection (g - p)‖ := by
  obtain ⟨w,hw⟩ := (LinearMap.range B).starProjection_apply_mem (g - p)
  refine (hz w).trans ?_
  rw [hw]
  simpa only [show p + ((g - p) - (LinearMap.range B).starProjection (g - p)) =
      g - (LinearMap.range B).starProjection (g - p) by abel] using
    norm_add_le p ((g - p) - (LinearMap.range B).starProjection (g - p))

theorem Cycle.eq421 (h : Cycle A a b x₀ V S U δ y z)
    [(LinearMap.range (imageMap A a V)).HasOrthogonalProjection] (p xhat : E) :
    let w := trRes A a b x₀ - p
    ‖trRes A a b xhat‖ ≤
      (‖p‖ + ‖w - (LinearMap.range (imageMap A a V)).starProjection w‖) /
      Real.sqrt (1 - δ^2) + ‖(A^(a+1)) (xhat - (x₀ + V y))‖ := by
  have hmin := comparison h.true_best p
  have hb := h.pair.simple
  rw [shift A a b x₀ (V z)] at hb
  have hc := hb.trans (div_le_div_of_nonneg_right hmin (Real.sqrt_nonneg _))
  have ht := (abs_le.mp (gap_scalar A a b (x₀ + V y) xhat)).2
  dsimp only
  linarith only [hc,ht]

def polyVec (A : E →L[ℝ] E) (a m : ℕ) (ω : ℝ) (r₀ : E) : E :=
  ∑ j ∈ Finset.range (a+1), (((m+j-1).choose j : ℝ) * ω^j) •
    (((1 : E →L[ℝ] E) - ω • A)^m) ((A^(a+j)) r₀)

def weight (a m : ℕ) (w : ℕ → ℝ) : ℝ :=
  ∑ j ∈ Finset.range (a+1), ((m+j-1).choose j : ℝ) * w j

theorem iterated_contraction {ω q : ℝ} (hq : 0 ≤ q)
    (hc : ∀ x ∈ stable A a, ‖x - ω • A x‖ ≤ q * ‖x‖)
    (m : ℕ) {x : E} (hx : x ∈ stable A a) :
    ‖(((1 : E →L[ℝ] E) - ω • A)^m) x‖ ≤ q^m * ‖x‖ := by
  induction m generalizing x with
  | zero => simp
  | succ m ih =>
    have hmem : x - ω • A x ∈ stable A a := by
      apply (stable A a).sub_mem hx
      apply (stable A a).smul_mem
      obtain ⟨v,hv⟩ := hx
      change (A ^ a) v = x at hv
      refine ⟨A v, ?_⟩
      change (A ^ a) (A v) = A x
      rw [← hv, ← ContinuousLinearMap.mul_apply, ← pow_succ,
        pow_succ', ContinuousLinearMap.mul_apply]
    rw [pow_succ, ContinuousLinearMap.mul_apply, ContinuousLinearMap.sub_apply,
        ContinuousLinearMap.one_apply, ContinuousLinearMap.smul_apply, pow_succ, mul_assoc]
    exact (ih hmem).trans (mul_le_mul_of_nonneg_left (hc x hx) (pow_nonneg hq _))

theorem eq428 {ω q : ℝ} (hq : 0 ≤ q)
    (hc : ∀ x ∈ stable A a, ‖x - ω • A x‖ ≤ q * ‖x‖) (m : ℕ) (r₀ : E) :
    ‖polyVec A a m ω r₀‖ ≤ q^m * weight a m (fun j => |ω|^j * ‖(A^(a+j)) r₀‖) := by
  unfold polyVec weight
  rw [Finset.mul_sum]
  refine (norm_sum_le _ _).trans (Finset.sum_le_sum ?_)
  intro j _
  have hx : (A^(a+j)) r₀ ∈ stable A a := by
    rw [pow_add]
    exact ⟨(A^j) r₀, rfl⟩
  rw [norm_smul, Real.norm_eq_abs, abs_mul, abs_pow, abs_of_nonneg (Nat.cast_nonneg _)]
  refine (mul_le_mul_of_nonneg_left (iterated_contraction hq hc m hx) (by positivity)).trans_eq ?_
  ring

/-- (4.29) with q an upper bound for the norm restricted to range(A^a).
The estimate itself holds also for q ≥ 1. Only decay requires q < 1. -/
theorem Cycle.eq429 (h : Cycle A a b x₀ V S U δ y z)
    [(LinearMap.range (imageMap A a V)).HasOrthogonalProjection]
    {ω q : ℝ} (hq : 0 ≤ q) (hc : ∀ x ∈ stable A a, ‖x - ω • A x‖ ≤ q * ‖x‖)
    (m : ℕ) (xhat : E) :
    let r₀ := b - A x₀
    let w := trRes A a b x₀ - polyVec A a m ω r₀
    ‖trRes A a b xhat‖ ≤
      q^m / Real.sqrt (1-δ^2) * weight a m (fun j => |ω|^j * ‖(A^(a+j)) r₀‖) +
      ‖w - (LinearMap.range (imageMap A a V)).starProjection w‖ / Real.sqrt (1-δ^2) +
      ‖(A^(a+1)) (xhat - (x₀ + V y))‖ := by
  dsimp only
  refine (h.eq421 (polyVec A a m ω (b - A x₀)) xhat).trans ?_
  rw [add_div, div_mul_eq_mul_div]
  exact add_le_add (add_le_add
    (div_le_div_of_nonneg_right (eq428 hq hc m (b - A x₀)) (Real.sqrt_nonneg _)) le_rfl) le_rfl

theorem choose_bound {m : ℕ} (hm : 1 ≤ m) (j : ℕ) :
    (m+j-1).choose j ≤ m^j := by
  induction j with
  | zero => simp
  | succ j ih =>
    have he := Nat.add_one_mul_choose_eq (m+j-1) j
    rw [show m+j-1+1 = m+j by omega] at he
    rw [show m+j.succ-1 = m+j by omega, pow_succ]
    apply Nat.le_of_mul_le_mul_right _ (Nat.succ_pos j)
    rw [← he]
    calc
      _ ≤ (m*j.succ) * (m+j-1).choose j := Nat.mul_le_mul_right _ (by
        rw [Nat.mul_succ]
        have hh := Nat.mul_le_mul_right j hm
        omega)
      _ ≤ (m*j.succ)*m^j := Nat.mul_le_mul_left _ ih
      _ = _ := by ring

theorem weight_bound (a : ℕ) {m : ℕ} (hm : 1 ≤ m) {w : ℕ → ℝ} (hw : ∀ j, 0 ≤ w j) :
    weight a m w ≤ (m : ℝ)^a * ∑ j ∈ Finset.range (a+1), w j := by
  unfold weight
  rw [Finset.mul_sum]
  refine Finset.sum_le_sum fun j hj => mul_le_mul_of_nonneg_right ?_ (hw j)
  have hj' := Finset.mem_range.mp hj
  have hh := (choose_bound hm j).trans (Nat.pow_le_pow_right hm (show j ≤ a by omega))
  exact_mod_cast hh

theorem weighted_decay (a : ℕ) {w : ℕ → ℝ} (hw : ∀ j, 0 ≤ w j)
    {q : ℝ} (hq : 0 ≤ q) (hq1 : q < 1) :
    Tendsto (fun m : ℕ => q^m * weight a m w) atTop (𝓝 0) := by
  let c := ∑ j ∈ Finset.range (a+1), w j
  have hl : Tendsto (fun m : ℕ => (m : ℝ)^a * q^m * c) atTop (𝓝 0) := by
    simpa using (tendsto_pow_const_mul_const_pow_of_lt_one a hq hq1).mul_const c
  refine squeeze_zero' (Eventually.of_forall (fun m =>
    mul_nonneg (pow_nonneg hq m) (Finset.sum_nonneg (fun j _ =>
    mul_nonneg (Nat.cast_nonneg _) (hw j))))) ?_ hl
  filter_upwards [eventually_ge_atTop 1] with m hm
  refine (mul_le_mul_of_nonneg_left (weight_bound a hm hw) (pow_nonneg hq m)).trans_eq ?_
  dsimp [c]
  ring

/-- The last two defects must also disappear. -/
theorem conditional_decay (a : ℕ) {w : ℕ → ℝ} (hw : ∀ j, 0 ≤ w j)
    {q : ℝ} (hq : 0 ≤ q) (hq1 : q < 1) {r dist gap : ℕ → ℝ}
    (hn : ∀ m, 0 ≤ r m)
    (hb : ∀ m, r m ≤ q^m / Real.sqrt (1-δ^2) * weight a m w +
      dist m / Real.sqrt (1-δ^2) + gap m)
    (hd : Tendsto dist atTop (𝓝 0)) (hg : Tendsto gap atTop (𝓝 0)) :
    Tendsto r atTop (𝓝 0) := by
  apply squeeze_zero hn hb
  have ht := (((weighted_decay a hw hq hq1).div_const (Real.sqrt (1-δ^2))).add
    (hd.div_const (Real.sqrt (1-δ^2)))).add hg
  simpa only [zero_div,add_zero,div_mul_eq_mul_div] using ht
end TTsDGMRES
