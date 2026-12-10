"""Position-debiased Meta-Rewarding Battle Matrix Elo and saturation/calibration veto."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CalibrationCheckResult:
    """Outcome of score saturation and Expected Calibration Error (ECE) check."""

    passed: bool
    mean_score: float
    ece: float
    reason: str | None = None


class DebiasedBattleMatrix:
    """Position-debiased pairwise judgment matrix B_{mn} = w1*I[r_mn=1] + w2*I[r_nm=-1]."""

    def __init__(self, num_judgments: int, *, w1: float = 1.0, w2: float = 1.0) -> None:
        if num_judgments <= 1:
            raise ValueError("num_judgments must be >= 2")
        self.n = num_judgments
        self.w1 = w1
        self.w2 = w2
        self.matrix = np.zeros((num_judgments, num_judgments), dtype=np.float64)

    def record_dual_order(self, m: int, n: int, r_mn: int, r_nm: int) -> None:
        """Record forward (`m` vs `n`) and swapped (`n` vs `m`) outcomes (`1` win, `-1` loss)."""
        if m == n:
            return
        if r_mn == 1 and r_nm == -1:
            self.matrix[m, n] += self.w1 + self.w2
        elif r_mn == -1 and r_nm == 1:
            self.matrix[n, m] += self.w1 + self.w2
        elif r_mn == 1:
            self.matrix[m, n] += self.w1
        elif r_nm == -1:
            self.matrix[m, n] += self.w2

    def solve_bradley_terry(self, *, iters: int = 100) -> np.ndarray:
        """Solve positive Bradley-Terry latent strengths via MM iteration."""
        strengths = np.ones(self.n, dtype=np.float64)
        wins = np.sum(self.matrix, axis=1)
        total_games = self.matrix + self.matrix.T

        for _ in range(iters):
            denom = np.zeros(self.n, dtype=np.float64)
            for i in range(self.n):
                pair_sum = strengths[i] + strengths
                mask = np.arange(self.n) != i
                denom[i] = float(np.sum(total_games[i, mask] / (pair_sum[mask] + 1e-12)))
            next_s = np.where(denom > 0.0, np.maximum(wins, 1e-6) / denom, strengths)
            next_s = next_s / float(np.mean(next_s))
            strengths = next_s
        return np.log(strengths + 1e-12).astype(np.float32)


def check_calibration_and_saturation(
    rubric_scores: np.ndarray,
    execution_outcomes: np.ndarray,
    *,
    max_mean_score: float = 4.6,
    max_ece: float = 0.12,
    num_bins: int = 5,
) -> CalibrationCheckResult:
    """Veto critic updates suffering score saturation (>4.6/5) or poor execution ECE."""
    scores = np.asarray(rubric_scores, dtype=np.float64)
    outcomes = np.asarray(execution_outcomes, dtype=np.float64)
    if scores.shape != outcomes.shape or scores.ndim != 1 or len(scores) == 0:
        raise ValueError("rubric_scores and execution_outcomes must be non-empty 1D arrays")

    mean_score = float(np.mean(scores))
    probs = np.clip((scores - 1.0) / 4.0, 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, num_bins + 1)
    ece = 0.0
    for b in range(num_bins):
        lo, hi = edges[b], edges[b + 1]
        in_bin = (probs >= lo) & (probs <= hi if b == num_bins - 1 else probs < hi)
        if np.any(in_bin):
            acc = float(np.mean(outcomes[in_bin]))
            conf = float(np.mean(probs[in_bin]))
            ece += (float(np.sum(in_bin)) / len(scores)) * abs(acc - conf)

    if mean_score > max_mean_score:
        return CalibrationCheckResult(
            passed=False,
            mean_score=mean_score,
            ece=ece,
            reason=f"score_saturation:{mean_score:.3f}>{max_mean_score:.3f}",
        )
    if ece > max_ece:
        return CalibrationCheckResult(
            passed=False,
            mean_score=mean_score,
            ece=ece,
            reason=f"ece_exceeded:{ece:.3f}>{max_ece:.3f}",
        )
    return CalibrationCheckResult(passed=True, mean_score=mean_score, ece=ece)
