-- formal_lean/DurerVerify/MuonOGD.lean
-- Zero-sorry formalization of primal-dual Muon-OGD subspace orthogonality and weak duality.

import Mathlib.Basic.Real.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace DurerVerify.MuonOGD

/-- Frobenius inner product <A, B> over (Fin m -> Fin n -> R). -/
def matDot {m n : ℕ} (A B : Fin m → Fin n → ℝ) : ℝ :=
  ∑ i : Fin m, ∑ j : Fin n, A i j * B i j

/-- Low-rank dual correction matrix U * Lambda * V^T. -/
def bilinearFactor {m n k : ℕ}
    (U : Fin m → Fin k → ℝ) (Λ : Fin k → Fin k → ℝ) (V : Fin n → Fin k → ℝ)
    (i : Fin m) (j : Fin n) : ℝ :=
  ∑ a : Fin k, ∑ b : Fin k, U i a * Λ a b * V j b

/-- Exact subspace orthogonality constraint U^T * Delta * V = 0. -/
def OrthogonalToSubspace {m n k : ℕ}
    (U : Fin m → Fin k → ℝ) (V : Fin n → Fin k → ℝ) (Δ : Fin m → Fin n → ℝ) : Prop :=
  ∀ a b : Fin k, ∑ i : Fin m, ∑ j : Fin n, U i a * Δ i j * V j b = 0

/-- Any dual multiplier U * Lambda * V^T has zero inner product with any orthogonal step Delta. -/
theorem dual_term_vanishes_on_orthogonal {m n k : ℕ}
    (U : Fin m → Fin k → ℝ) (Λ : Fin k → Fin k → ℝ) (V : Fin n → Fin k → ℝ)
    (Δ : Fin m → Fin n → ℝ) (horth : OrthogonalToSubspace U V Δ) :
    matDot (bilinearFactor U Λ V) Δ = 0 := by
  unfold matDot bilinearFactor
  have hsplit :
      (∑ i : Fin m, ∑ j : Fin n, (∑ a : Fin k, ∑ b : Fin k, U i a * Λ a b * V j b) * Δ i j) =
        ∑ a : Fin k, ∑ b : Fin k, Λ a b * (∑ i : Fin m, ∑ j : Fin n, U i a * Δ i j * V j b) := by
    simp_rw [Finset.sum_mul]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun a _ => ?_
    rw [Finset.sum_comm]
    simp_rw [Finset.sum_comm (s := (Finset.univ : Finset (Fin m))) (t := (Finset.univ : Finset (Fin k)))]
    refine Finset.sum_congr rfl fun b _ => ?_
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun j _ => ?_
    ring
  rw [hsplit]
  refine Finset.sum_eq_zero fun a _ => Finset.sum_eq_zero fun b _ => ?_
  rw [horth a b, mul_zero]

/-- Primal objective <G, Delta> equals dual-modified objective <G + U Lambda V^T, Delta> on feasible Delta. -/
theorem primal_dual_objective_invariance {m n k : ℕ}
    (G : Fin m → Fin n → ℝ) (U : Fin m → Fin k → ℝ) (Λ : Fin k → Fin k → ℝ)
    (V : Fin n → Fin k → ℝ) (Δ : Fin m → Fin n → ℝ) (horth : OrthogonalToSubspace U V Δ) :
    matDot G Δ = matDot (fun i j => G i j + bilinearFactor U Λ V i j) Δ := by
  unfold matDot
  have hadd :
      (∑ i : Fin m, ∑ j : Fin n, (G i j + bilinearFactor U Λ V i j) * Δ i j) =
        (∑ i : Fin m, ∑ j : Fin n, G i j * Δ i j) +
          (∑ i : Fin m, ∑ j : Fin n, bilinearFactor U Λ V i j * Δ i j) := by
    have hterm :
        ∀ i : Fin m, ∀ j : Fin n,
          (G i j + bilinearFactor U Λ V i j) * Δ i j =
            G i j * Δ i j + bilinearFactor U Λ V i j * Δ i j := fun i j => by ring
    simp_rw [hterm, Finset.sum_add_distrib]
  have hzero : (∑ i : Fin m, ∑ j : Fin n, bilinearFactor U Λ V i j * Δ i j) = 0 :=
    dual_term_vanishes_on_orthogonal U Λ V Δ horth
  linarith

/-- Weak duality: dual nuclear-norm bound bounds the orthogonalized primal objective below. -/
theorem muon_ogd_weak_duality {m n k : ℕ}
    (G : Fin m → Fin n → ℝ) (U : Fin m → Fin k → ℝ) (Λ : Fin k → Fin k → ℝ)
    (V : Fin n → Fin k → ℝ) (Δ : Fin m → Fin n → ℝ) (bound : ℝ)
    (horth : OrthogonalToSubspace U V Δ)
    (hdual : |matDot (fun i j => G i j + bilinearFactor U Λ V i j) Δ| ≤ bound) :
    -bound ≤ matDot G Δ ∧ matDot G Δ ≤ bound := by
  rw [primal_dual_objective_invariance G U Λ V Δ horth]
  exact abs_le.mp hdual

/-- Positive modular RMS-to-RMS spectral step scaling preserves strictly positive step caps. -/
theorem spectral_rms_step_pos (eta dOut dIn : ℝ)
    (heta : 0 < eta) (hout : 0 < dOut) (hin : 0 < dIn) :
    0 < eta * (dOut / dIn) :=
  mul_pos heta (div_pos hout hin)

end DurerVerify.MuonOGD
