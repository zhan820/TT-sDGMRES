import TTsDGMRES.Projection
import Mathlib.Analysis.SpecificLimits.Normed

noncomputable section
open Filter Topology
open scoped InnerProductSpace
namespace TTsDGMRES
variable {E F C : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
  [NormedAddCommGroup F] [InnerProductSpace ℝ F] [AddCommGroup C] [Module ℝ C]
  {S : E →ₗ[ℝ] F} {U : Submodule ℝ E} {δ α : ℝ} {g : E} {B : C →ₗ[ℝ] E} {z : C}

theorem best_projection (hz : Best g B z) [K : (LinearMap.range B).HasOrthogonalProjection] :
    (LinearMap.range B).starProjection g = B z := by
  apply Submodule.eq_starProjection_of_mem_of_inner_eq_zero (LinearMap.mem_range_self B z)
  rintro w ⟨c,rfl⟩
  exact normal hz c

theorem pythagoras (hz : Best g B z) :
    ‖g - B z‖ ^ 2 = ‖g‖ ^ 2 - ‖B z‖ ^ 2 := by
  have he := norm_add_sq_real (g - B z) (B z)
  rw [sub_add_cancel, normal hz, mul_zero, add_zero] at he
  linarith only [he]

/-- (4.41), evaluating the comparison in the first direction. -/
theorem first_direction (hz : Best g B z) {w : E}
    (hw : w ∈ LinearMap.range B) (hne : w ≠ 0) :
    ‖g - B z‖ ^ 2 ≤ ‖g‖ ^ 2 - ⟪g,w⟫_ℝ^2 / ‖w‖ ^ 2 := by
  let t := ⟪g,w⟫_ℝ / ‖w‖ ^ 2
  obtain ⟨c,hc⟩ := (LinearMap.range B).smul_mem t hw
  have hc' := hz c
  rw [hc] at hc'
  refine (pow_le_pow_left₀ (norm_nonneg _) hc' 2).trans_eq ?_
  rw [norm_sub_sq_real, real_inner_smul_right, norm_smul, Real.norm_eq_abs,
    mul_pow, sq_abs]
  have hpos := norm_pos_iff.mpr hne
  unfold t
  field_simp
  ring

def factor (α δ : ℝ) : ℝ := Real.sqrt ((1-α^2)/(1-δ^2))

theorem factor_range (hd : 0 ≤ δ) (ha : δ < α) (ho : α < 1) :
    0 ≤ factor α δ ∧ factor α δ < 1 := by
  have h1 := denom_pos hd (ha.trans ho)
  have h2 := denom_pos (hd.trans ha.le) ho
  refine ⟨Real.sqrt_nonneg _, ?_⟩
  have hs : (1-α^2)/(1-δ^2) < 1 := by
    apply (div_lt_iff₀ h1).mpr
    nlinarith [mul_pos (sub_pos.mpr ha) (show 0 < α + δ by linarith)]
  unfold factor
  nlinarith [Real.sq_sqrt (div_nonneg h2.le h1.le)]

/-- (4.42) in the original variables for an arbitrary accepted cycle. -/
theorem Cycle.eq442 {A : E →L[ℝ] E} {a : ℕ} {b x₀ : E} {V : C →ₗ[ℝ] E} {y : C}
    (h : Cycle A a b x₀ V S U δ y z) (xhat : E)
    (ha : δ < α) (ho : α < 1)
    (capture : α * ‖trRes A a b x₀‖ ≤ ‖imageMap A a V z‖) :
    ‖trRes A a b xhat‖ ≤ factor α δ * ‖trRes A a b x₀‖ +
      ‖(A ^ (a+1)) (xhat - (x₀ + V y))‖ := by
  have h1 := denom_pos h.nonneg h.lt_one
  have h2 := denom_pos (h.nonneg.trans ha.le) ho
  have hun : ‖trRes A a b (x₀ + V z)‖ ≤ Real.sqrt (1-α^2) * ‖trRes A a b x₀‖ := by
    have he := pythagoras h.true_best
    have hs := pow_le_pow_left₀ (mul_nonneg (h.nonneg.trans ha.le) (norm_nonneg _)) capture 2
    rw [shift]
    change ‖trRes A a b x₀ - imageMap A a V z‖ ≤ _
    have hi : ‖trRes A a b x₀ - imageMap A a V z‖^2 ≤
        (1-α^2) * ‖trRes A a b x₀‖^2 := by linarith only [he,hs]
    have hh := Real.sqrt_le_sqrt hi
    rw [Real.sqrt_sq (norm_nonneg _), Real.sqrt_mul h2.le, Real.sqrt_sq (norm_nonneg _)] at hh
    exact hh
  have ht := le_trans h.pair.simple (div_le_div_of_nonneg_right hun (Real.sqrt_nonneg _))
  rw [mul_div_right_comm, ← Real.sqrt_div h2.le] at ht
  have hk := (abs_le.mp (gap_scalar A a b (x₀ + V y) xhat)).2
  unfold factor
  linarith only [ht,hk]

/-- The finite sum in (4.43) with the youngest error weighted by one. -/
theorem unroll {r e : ℕ → ℝ} {θ : ℝ} (h0 : 0 ≤ θ)
    (step : ∀ j, r (j+1) ≤ θ*r j + e j) (p : ℕ) :
    r p ≤ θ^p*r 0 + ∑ j ∈ Finset.range p, θ^(p-1-j)*e j := by
  induction p with
  | zero => simp
  | succ p ih =>
    rw [Finset.sum_range_succ, Nat.add_sub_cancel, Nat.sub_self, pow_zero, one_mul]
    have hsum : ∑ j ∈ Finset.range p, θ^(p-j)*e j =
        θ * ∑ j ∈ Finset.range p, θ^(p-1-j)*e j := by
      rw [Finset.mul_sum]
      apply Finset.sum_congr rfl
      intro j hj
      have hj' := Finset.mem_range.mp hj
      rw [show p-j = p-1-j+1 by omega, pow_succ', mul_assoc]
    rw [hsum, pow_succ']
    exact (step p).trans (by linarith only [mul_le_mul_of_nonneg_left ih h0])

theorem Drazin.eq443 {A D : E →L[ℝ] E} {a : ℕ} {l L θ : ℝ} (h : Drazin A D a)
    (s : Restricted A a l L) (b : E) (x out : ℕ → E) (e : ℕ → ℝ)
    (h0 : 0 ≤ θ) (step : ∀ j, ‖trRes A a b (x (j+1))‖ ≤ θ * ‖trRes A a b (x j)‖ + e j)
    (p : ℕ) :
    ‖out p - D b‖ ≤ (θ^p*‖trRes A a b (x 0)‖ +
      ∑ j ∈ Finset.range p, θ^(p-1-j)*e j) / l + ‖out p - (A*D) (x p)‖ := by
  have hr := unroll (r := fun j => ‖trRes A a b (x j)‖) h0 step p
  exact (h.eq437 s b (x p) (out p)).2.trans
    (add_le_add (div_le_div_of_nonneg_right hr s.pos.le) le_rfl)

theorem relative_restart {r e : ℕ → ℝ} {θ ε : ℝ} (h0 : 0 ≤ θ + ε)
    (step : ∀ j, r (j+1) ≤ θ*r j + e j) (rel : ∀ j, e j ≤ ε * r j)
    (p : ℕ) : r p ≤ (θ + ε)^p * r 0 := by
  induction p with
  | zero => simp
  | succ p ih =>
    rw [pow_succ']
    linarith only [step p, rel p, mul_le_mul_of_nonneg_left ih h0]

/-- An error bound valid only from N onwards still gives a geometric tail. -/
theorem restart_tail {r e : ℕ → ℝ} {θ M : ℝ} (h0 : 0 ≤ θ)
    (step : ∀ j, r (j+1) ≤ θ*r j + e j) (N : ℕ)
    (err : ∀ j ≥ N, e j ≤ (1-θ)*M) (k : ℕ) :
    r (N+k) ≤ θ^k * (r N - M) + M := by
  induction k with
  | zero => simp
  | succ k ih =>
    rw [← Nat.add_assoc, pow_succ']
    linarith only [step (N+k),err (N+k) (by omega),mul_le_mul_of_nonneg_left ih h0]

theorem restart_converges {r e : ℕ → ℝ} {θ : ℝ}
    (h0 : 0 ≤ θ) (h1 : θ < 1) (hr : ∀ j, 0 ≤ r j)
    (step : ∀ j, r (j+1) ≤ θ*r j + e j) (he : Tendsto e atTop (𝓝 0)) :
    Tendsto r atTop (𝓝 0) := by
  refine Metric.tendsto_nhds.mpr ?_
  intro ε hε
  have hp : 0 < (1-θ)*(ε/2) := mul_pos (sub_pos.mpr h1) (half_pos hε)
  obtain ⟨N,hN⟩ := eventually_atTop.1 (he.eventually (gt_mem_nhds hp))
  have ht : Tendsto (fun k : ℕ => θ^k * (r N - ε/2)) atTop (𝓝 0) := by
    simpa only [zero_mul] using
      (tendsto_pow_atTop_nhds_zero_of_lt_one h0 h1).mul_const (r N - ε/2)
  obtain ⟨K,hK⟩ := eventually_atTop.1 (ht.eventually (gt_mem_nhds (half_pos hε)))
  refine eventually_atTop.2 ⟨N+K, fun n hn => ?_⟩
  rw [Real.dist_eq, sub_zero, abs_of_nonneg (hr n)]
  have hk : θ^(n-N) * (r N - ε/2) < ε/2 := hK (n-N) (by omega)
  have hb := restart_tail (M := ε/2) h0 step N (fun j hj => le_of_lt (hN j hj)) (n-N)
  rw [Nat.add_sub_of_le (show N ≤ n by omega)] at hb
  linarith only [hk,hb]

end TTsDGMRES
