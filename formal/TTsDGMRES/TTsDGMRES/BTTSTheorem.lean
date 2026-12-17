import TTsDGMRES.BTTSGaussian
import TTsDGMRES.BTTSExact

/-! Theorem 3.1 for the Gaussian QR model. The shape list records the actual
(D,r) at each site. No relation between d and r beyond thin QR is needed for
(3.7a). Indexed dimensions allow square cores at the right boundary. -/
noncomputable section
open MeasureTheory ProbabilityTheory
namespace TTsDGMRES.BTTS
variable {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω}
variable {d n r : ℕ}

/-- Squared norm after applying the scaled transposed Q to every column. -/
def contract (Q : Rows r d) (X : Rows n d) : Rows n r :=
  fun j => Real.sqrt ((d:ℝ)/r) • act Q (X j)

lemma contract_sq (Q : Rows r d) (X : Rows n d) :
    total (contract Q X) = step r X (gram Q) := by
  unfold total step
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [energy,gram_quad]
  simp only [contract,mass, Pi.smul_apply,smul_eq_mul,mul_pow,
    Real.sq_sqrt (by positivity : 0 ≤ (d:ℝ)/r), Finset.mul_sum]

/-- Each level uses a Gaussian matrix independent of its input. Reshaping
can be arbitrary as long as squared Frobenius norm is preserved. -/
inductive GaussianSweep (μ : Measure Ω) (m : ℝ) : Shape → (Ω → ℝ) → Prop
  | input {Y} (eq : ∀ w, Y w = m) : GaussianSweep μ m [] Y
  | next {d n r : ℕ} {Z : Ω → Sample r d} {Q : Sample r d → Rows r d}
      {c : ℝ} {X : Ω → Rows n d} {L Y}
      (hd : 0 < d) (hr : 0 < r) (mz : Measurable Z) (law : μ.map Z = gauss r d c)
      (qr : ThinQR Q c) (mx : Measurable X) (ind : IndepFun X Z μ)
      (tail : GaussianSweep μ m L (fun w => total (X w)))
      (eq : ∀ w, Y w = total (contract (Q (Z w)) (X w))) :
      GaussianSweep μ m ((d,r)::L) Y

theorem GaussianSweep.toSweep {L : Shape} {Y : Ω → ℝ} {m : ℝ} (g : GaussianSweep μ m L Y) :
    Sweep μ m L Y := by
  induction g with
  | input eq => exact .input eq
  | next hd hr mz law qr mx ind _ eq ih =>
    refine Sweep.next (qr.core hd hr mz law) mx (ind.comp measurable_id qr.measured) ih ?_
    intro w
    rw [eq,contract_sq]

variable {q R P : ℕ} {L : Shape}

theorem gaussian_exact (T : Fin P → Ω → Rows R q) (hp : 0 < P)
    (paths : ∀ x b, GaussianSweep μ (mass x) L (blockEnergy T x b))
    (h : noReduction L) (x : Vec q) (w : Ω) :
    stacked (blockEnergy T x) w = mass x :=
  exact_embedding T hp (fun y b => (paths y b).toSweep) h x w

variable [IsProbabilityMeasure μ]

/-- Simultaneous, two-sided, squared-norm embedding with the exact constant
q(q+1)/2 of (3.7a). Only pairwise independence of block outputs is needed. -/
theorem gaussian_eq37a (T : Fin P → Ω → Rows R q)
    (hp : 0 < P) (paths : ∀ x b, GaussianSweep μ (mass x) L (blockEnergy T x b))
    (ind : ∀ i j, i ≠ j → IndepFun (T i) (T j) μ)
    {δ η : ℝ} (hd : 0 < δ) (he : 0 < η)
    (hsize : q * ((q:ℝ)+1) / (2*η*δ^2) * (inflation L - 1) ≤ P) :
    1 - η ≤ μ.real {w | isometry T δ w} := by
  refine eq37a T hp (fun x b => (paths x b).toSweep) ?_ hd he hsize
  intro x i j hij
  have hm : Measurable (fun M : Rows R q => mass (act M x)) := by
    unfold mass act
    fun_prop
  exact (ind i j hij).comp hm hm

end TTsDGMRES.BTTS
