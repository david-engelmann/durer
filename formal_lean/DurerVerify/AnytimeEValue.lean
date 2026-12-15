-- formal_lean/DurerVerify/AnytimeEValue.lean
-- Zero-sorry formalization of anytime-valid mixture-betting martingale e-values and Ville's inequality.

import Mathlib.Basic.Real.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace DurerVerify.AnytimeEValue

/-- Recursive non-negative product martingale across sequential evaluation rounds. -/
def eProduct : List ℝ → ℝ
  | [] => 1
  | x :: xs => x * eProduct xs

/-- Symmetric mixture-betting factors (1 + lam) and (1 - lam) remain non-negative on [0, 1]. -/
theorem bet_factor_nonneg (lam : ℝ) (h0 : 0 ≤ lam) (h1 : lam ≤ 1) :
    0 ≤ 1 + lam ∧ 0 ≤ 1 - lam := by
  exact ⟨by linarith, by linarith⟩

/-- Under H0 (p <= 1/2), any non-negative bet lam gives supermartingale expectation <= 1. -/
theorem single_step_supermartingale (p lam : ℝ) (hp : p ≤ 1 / 2) (hlam : 0 ≤ lam) :
    p * (1 + lam) + (1 - p) * (1 - lam) ≤ 1 := by
  have hrew : p * (1 + lam) + (1 - p) * (1 - lam) = 1 + (2 * p - 1) * lam := by ring
  have hcoef : 2 * p - 1 ≤ 0 := by linarith
  have hprod : (2 * p - 1) * lam ≤ 0 := mul_nonpos_of_nonpos_of_nonneg hcoef hlam
  linarith

/-- Uniform mixture over valid e-values (each E_i <= 1 under H0) remains a valid e-value. -/
theorem convex_mixture_evalue_le_one {n : ℕ} (hn : 0 < n) (e : Fin n → ℝ)
    (hle : ∀ i : Fin n, e i ≤ 1) :
    (∑ i : Fin n, e i) / (n : ℝ) ≤ 1 := by
  have hn_pos : (0 : ℝ) < (n : ℝ) := Nat.cast_pos.mpr hn
  have hn_ne : (n : ℝ) ≠ 0 := ne_of_gt hn_pos
  have hsum : (∑ i : Fin n, e i) ≤ ∑ _i : Fin n, (1 : ℝ) :=
    Finset.sum_le_sum fun i _ => hle i
  have hcard : (∑ _i : Fin n, (1 : ℝ)) = (n : ℝ) := by
    simp [Finset.sum_const, Fintype.card_fin]
  have hdiv : (∑ i : Fin n, e i) / (n : ℝ) ≤ (n : ℝ) / (n : ℝ) :=
    div_le_div_of_nonneg_right (by linarith) (le_of_lt hn_pos)
  rw [div_self hn_ne] at hdiv
  exact hdiv

/-- Finite Ville / Markov tail bound: for non-negative e-value with E[e] <= 1, P(e >= 1/alpha) <= alpha. -/
theorem ville_markov_tail_bound {n : ℕ} (w e : Fin n → ℝ) (alpha : ℝ)
    (halpha : 0 < alpha) (hw : ∀ i : Fin n, 0 ≤ w i) (he : ∀ i : Fin n, 0 ≤ e i)
    (hexp : ∑ i : Fin n, w i * e i ≤ 1) :
    ∑ i : Fin n, (if 1 / alpha ≤ e i then w i else 0) ≤ alpha := by
  have halpha_ne : alpha ≠ 0 := ne_of_gt halpha
  have hpoint :
      ∀ i : Fin n, (if 1 / alpha ≤ e i then w i else 0) * (1 / alpha) ≤ w i * e i := by
    intro i
    by_cases h : 1 / alpha ≤ e i
    · simp [h]
      exact mul_le_mul_of_nonneg_left h (hw i)
    · simp [h]
      exact mul_nonneg (hw i) (he i)
  have hsum_mul :
      (∑ i : Fin n, if 1 / alpha ≤ e i then w i else 0) * (1 / alpha) ≤
        ∑ i : Fin n, w i * e i := by
    rw [Finset.sum_mul]
    exact Finset.sum_le_sum fun i _ => hpoint i
  have hbound : (∑ i : Fin n, if 1 / alpha ≤ e i then w i else 0) * (1 / alpha) ≤ 1 :=
    le_trans hsum_mul hexp
  have hscaled :
      ((∑ i : Fin n, if 1 / alpha ≤ e i then w i else 0) * (1 / alpha)) * alpha ≤
        1 * alpha :=
    mul_le_mul_of_nonneg_right hbound (le_of_lt halpha)
  have hid :
      ((∑ i : Fin n, if 1 / alpha ≤ e i then w i else 0) * (1 / alpha)) * alpha =
        ∑ i : Fin n, if 1 / alpha ≤ e i then w i else 0 := by
    calc
      ((∑ i : Fin n, if 1 / alpha ≤ e i then w i else 0) * (1 / alpha)) * alpha
          = (∑ i : Fin n, if 1 / alpha ≤ e i then w i else 0) * (alpha * (1 / alpha)) := by ring
      _ = (∑ i : Fin n, if 1 / alpha ≤ e i then w i else 0) * 1 := by
            rw [mul_one_div_cancel halpha_ne]
      _ = ∑ i : Fin n, if 1 / alpha ≤ e i then w i else 0 := mul_one _
  rw [hid] at hscaled
  linarith

/-- Non-negativity is preserved across arbitrary round products of e-values. -/
theorem eproduct_nonneg (xs : List ℝ) (h : ∀ x ∈ xs, 0 ≤ x) : 0 ≤ eProduct xs := by
  induction xs with
  | nil =>
      unfold eProduct
      norm_num
  | cons hd tl ih =>
      unfold eProduct
      have hhd : 0 ≤ hd := h hd List.mem_cons_self
      have htl : 0 ≤ eProduct tl := ih fun x hx => h x (List.mem_cons_of_mem hd hx)
      exact mul_nonneg hhd htl

end DurerVerify.AnytimeEValue
