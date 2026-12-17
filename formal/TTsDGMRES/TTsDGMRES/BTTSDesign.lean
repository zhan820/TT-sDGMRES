import TTsDGMRES.BTTS

/-! A finite fourth-moment test for real quadratic forms. The sign cube,
together with twice the coordinate axes, replaces the auxiliary sphere.
No eigenbasis may be chosen after observing the random sketch. -/
noncomputable section
open MeasureTheory
namespace TTsDGMRES.BTTS

abbrev Vec (d : ℕ) := Fin d → ℝ
abbrev Form (d : ℕ) := Fin d → Vec d
abbrev Signs (d : ℕ) := Fin d → Bool
variable {d : ℕ}

def mass (x : Vec d) : ℝ := ∑ i, x i ^ 2
def quad (H : Form d) (x : Vec d) : ℝ := ∑ i, ∑ j, H i j * x i * x j
def tr (H : Form d) : ℝ := ∑ i, H i i
def hs (H : Form d) : ℝ := ∑ i, ∑ j, H i j ^ 2
def symm (H : Form d) : Prop := ∀ i j, H i j = H j i
def axis (i : Fin d) : Vec d := fun j => if j = i then 1 else 0
def sign (b : Signs d) : Vec d := fun i => if b i then -1 else 1
def flip (i : Fin d) (b : Signs d) : Signs d := fun j => if j = i then !(b j) else b j
def countSign (d : ℕ) : ℝ := Fintype.card (Signs d)

lemma count_pos (d : ℕ) : 0 < countSign d := by
  unfold countSign
  exact_mod_cast Fintype.card_pos

lemma mass_nonneg (x : Vec d) : 0 ≤ mass x :=
  Finset.sum_nonneg fun _ _ => sq_nonneg _

lemma mass_sign (b : Signs d) : mass (sign b) = d := by
  have e (i : Fin d) : (sign b i)^2 = 1 := by simp [sign, apply_ite (fun t : ℝ => t^2)]
  simp [mass,e]

lemma mass_axis (i : Fin d) : mass (axis i) = 1 := by
  simp [mass, axis, apply_ite (fun t : ℝ => t^2)]

lemma quad_axis (H : Form d) (i : Fin d) : quad H (axis i) = H i i := by
  simp [quad, axis, mul_ite]

lemma sign_cancel (b : Signs d) (i : Fin d) : sign b i * sign b i = 1 := by
  unfold sign
  split <;> norm_num

lemma sign_flip (i : Fin d) (b : Signs d) :
    sign (flip i b) i = -sign b i := by
  cases h : b i <;> simp [sign, flip, h]

lemma sign_fixed {i j : Fin d} (h : j ≠ i) (b : Signs d) :
    sign (flip i b) j = sign b j := by simp [sign, flip, h]

lemma odd_vanish (i : Fin d) (f : Signs d → ℝ) (hf : ∀ b, f (flip i b) = -f b) :
    ∑ b, f b = 0 := by
  have hi : Function.Involutive (flip i) := by
    intro b
    funext j
    by_cases h : j = i <;> simp [flip,h]
  have he : ∑ b, f (flip i b) = ∑ b, f b := Equiv.sum_comp hi.toPerm f
  simp only [hf, Finset.sum_neg_distrib] at he
  linarith

lemma sign_pair (i j : Fin d) : (∑ b : Signs d, sign b i * sign b j) =
    if j = i then countSign d else 0 := by
  split
  · subst j
    simp [sign_cancel, countSign]
  · rename_i h
    exact odd_vanish i _ fun b => by rw [sign_flip,sign_fixed h,neg_mul]

lemma sign_four (i j k l : Fin d) :
    (∑ b : Signs d, sign b i * sign b j * sign b k * sign b l) =
    if j = i then (if l = k then countSign d else 0)
    else (if k = i then (if l = j then countSign d else 0) else 0) +
         (if l = i then (if k = j then countSign d else 0) else 0) := by
  by_cases h : j = i
  · subst j
    simp [sign_cancel, sign_pair]
  rw [if_neg h]
  by_cases g : k = i
  · subst k
    have e (b : Signs d) : sign b i * sign b j * sign b i * sign b l =
        sign b j * sign b l := by
      rw [mul_right_comm (sign b i), sign_cancel, one_mul]
    simp [e,sign_pair,Ne.symm h]
  rw [if_neg g,zero_add]
  by_cases t : l = i
  · subst l
    have e (b : Signs d) : sign b i * sign b j * sign b k * sign b i =
        sign b j * sign b k := by
      rw [mul_right_comm _ _ (sign b i), mul_right_comm (sign b i), sign_cancel, one_mul]
    simp [e,sign_pair]
  rw [if_neg t]
  exact odd_vanish i _ fun b => by
    rw [sign_flip,sign_fixed h,sign_fixed g,sign_fixed t,neg_mul,neg_mul,neg_mul]

lemma sign_coeff (H : Form d) (h : symm H) (i j : Fin d) :
    (∑ b : Signs d, sign b i * sign b j * quad H (sign b)) =
    (if j = i then countSign d * tr H else 2 * countSign d * H i j) := by
  have eqn (b : Signs d) (k l : Fin d) :
      sign b i * sign b j * (H k l * sign b k * sign b l) =
      H k l * (sign b i * sign b j * sign b k * sign b l) := by ring
  simp only [quad,Finset.mul_sum,eqn]
  rw [Finset.sum_comm]
  conv_lhs =>
    arg 2; ext k
    rw [Finset.sum_comm]
    arg 2; ext l
    rw [← Finset.mul_sum,sign_four]
  by_cases t : j = i
  · simp [t, tr, mul_ite, ← Finset.sum_mul, mul_comm]
  · simp [t, mul_add, Finset.sum_add_distrib, mul_ite, h j i]
    ring

/-- Unnormalised finite fourth-moment identity, also valid for d = 1. -/
theorem fourth_design (H : Form d) (h : symm H) :
    (∑ b : Signs d, quad H (sign b) ^ 2) +
    2 * countSign d * (∑ i, quad H (axis i) ^ 2) =
      countSign d * (2 * hs H + tr H ^ 2) := by
  have e (b : Signs d) : quad H (sign b)^2 =
      ∑ i, ∑ j, H i j * (sign b i * sign b j * quad H (sign b)) := by
    rw [sq]
    conv_lhs => lhs; unfold quad
    simp only [Finset.sum_mul, mul_assoc]
  simp only [e,quad_axis]
  rw [Finset.sum_comm]
  conv_lhs =>
    lhs; arg 2; ext i
    rw [Finset.sum_comm]
    arg 2; ext j
    rw [← Finset.mul_sum, sign_coeff H h]
  have f (i j : Fin d) :
      H i j * (if j = i then countSign d * tr H else 2 * countSign d * H i j) =
      (2 * countSign d) * (H i j)^2 +
        (if j = i then H i i * (countSign d * tr H) - 2 * countSign d * H i i ^ 2 else 0) := by
    split
    · subst j; ring
    · ring
  simp only [f, Finset.sum_add_distrib, Finset.sum_ite_eq', Finset.mem_univ,
    if_true, Finset.sum_sub_distrib, ← Finset.mul_sum, ← Finset.sum_mul]
  unfold hs tr
  ring

def stat (H : Form d) : ℝ := 2 * hs H + tr H ^ 2

lemma stat_nonneg (H : Form d) : 0 ≤ stat H := by
  have h : 0 ≤ hs H := Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _
  unfold stat
  positivity

lemma complete_squares (H : Form d) (x : Vec d) (a b c : ℝ) :
    0 ≤ c^2 * hs H + a^2 * (mass x)^2 - 2*c*a * quad H x +
      (2*b*c * tr H - 2*b*a * mass x + d*b^2) := by
  have pos : 0 ≤ ∑ i, ∑ j, (c*H i j - a*x i*x j + (if j = i then b else 0))^2 :=
    Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _
  have e (i j : Fin d) :
      (c*H i j - a*x i*x j + (if j = i then b else 0))^2 =
      c^2 * H i j ^ 2 + a^2 * x i^2 * x j^2 - (2*c*a) * (H i j * x i * x j) +
      (if j = i then 2*b*c * H i i - 2*b*a * x i ^ 2 + b^2 else 0) := by
    split
    · subst j; ring
    · ring
  simp only [e, Finset.sum_add_distrib, Finset.sum_sub_distrib, Finset.sum_ite_eq',
    Finset.mem_univ,if_true, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
    nsmul_eq_mul, ← Finset.mul_sum, ← Finset.sum_mul] at pos
  unfold hs mass quad tr
  linarith only [pos]

/-- Same constant as angular averaging. No spectral decomposition or measurable
choice of maximizer is required. -/
theorem all_directions (H : Form d) (x : Vec d) :
    2*((d:ℝ)+2)*quad H x ^ 2 ≤ ((d:ℝ)+1)*mass x ^ 2*stat H := by
  have m := mass_nonneg x
  rcases m.eq_or_lt with he|hp
  · have hx (i : Fin d) : x i = 0 := by
      have h := Finset.single_le_sum (f := fun i => (x i)^2)
        (fun i _ => sq_nonneg _) (Finset.mem_univ i)
      unfold mass at he
      nlinarith
    simp [quad,mass,hx]
  have t := complete_squares H x (((d:ℝ)+2)*quad H x) (mass x*quad H x)
    (((d:ℝ)+1)*mass x^2)
  apply le_of_mul_le_mul_left _ (show 0 < ((d:ℝ)+1)*mass x ^ 2 by positivity)
  unfold stat
  linarith only [t, sq_nonneg (((d:ℝ)+1)*mass x^2*tr H - 2*mass x*quad H x)]

variable {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω}

lemma int_sum {ι : Type*} [Fintype ι] {f : ι → Ω → ℝ}
    (hf : ∀ i, Integrable (f i) μ) :
    Integrable (fun w => ∑ i, f i w) μ :=
  integrable_finset_sum _ (fun i _ => hf i)

lemma sum_int {ι : Type*} [Fintype ι] {f : ι → Ω → ℝ}
    (hf : ∀ i, Integrable (f i) μ) :
    (∫ w, ∑ i, f i w ∂μ) = ∑ i, ∫ w, f i w ∂μ :=
  integral_finset_sum _ (fun i _ => hf i)

/-- The testing identity after expectation. -/
theorem mean_design (H : Ω → Form d) (h : ∀ w, symm (H w))
    (hi : ∀ x, Integrable (fun w => quad (H w) x ^ 2) μ) :
    Integrable (fun w => stat (H w)) μ ∧
    countSign d * (∫ w, stat (H w) ∂μ) =
      (∑ b : Signs d, ∫ w, quad (H w) (sign b) ^ 2 ∂μ) +
      2*countSign d * (∑ i, ∫ w, quad (H w) (axis i) ^ 2 ∂μ) := by
  have hs' := int_sum (fun b => hi (sign b))
  have ha := int_sum (fun i => hi (axis i))
  have he : (fun w => countSign d * stat (H w)) =
      fun w => (∑ b : Signs d, quad (H w) (sign b)^2) +
        2*countSign d * (∑ i, quad (H w) (axis i)^2) :=
    funext fun w => (fourth_design (H w) (h w)).symm
  constructor
  · have hn : Integrable (fun w => countSign d * stat (H w)) μ := by
      rw [he]
      exact hs'.add (ha.const_mul _)
    have ht := hn.const_mul (countSign d)⁻¹
    simpa only [← mul_assoc,inv_mul_cancel₀ (count_pos d).ne',one_mul] using ht
  · rw [← integral_const_mul,he, integral_add hs' (ha.const_mul _),
      integral_const_mul, sum_int (fun b => hi (sign b)), sum_int (fun i => hi (axis i))]

end TTsDGMRES.BTTS
