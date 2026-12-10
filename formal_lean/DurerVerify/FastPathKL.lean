-- formal_lean/DurerVerify/FastPathKL.lean
-- Fast-path softmax log-partition Hessian KL bound and lossless rejection sampling identity.

import LeanCert.Tactic
import FloatLib

namespace DurerVerify.FastPathKL

/-- Quadratic KL bound from softmax log-partition Hessian (Lemma 2, arXiv:2604.06738). -/
def SoftmaxShiftBounded (maxLogitShift klBudget : ℝ) : Prop :=
  0 ≤ maxLogitShift ∧ (1 / 2 : ℝ) * (maxLogitShift ^ 2) ≤ klBudget

/-- Exact lossless speculative rejection sampling identity over R. -/
def LosslessRejectionIdentity {V : Type*} [Fintype V]
    (p q : V → ℝ) (h r : V → ℝ) : Prop :=
  (∀ x, h x = min 1 (p x / q x)) ∧
  (∀ x, q x * h x + (1 - Finset.univ.sum (fun v => q v * h v)) * r x = p x)

end DurerVerify.FastPathKL
