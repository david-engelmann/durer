"""Brier-score calibration & Platt scaling for self-verification (`PR-069`, `PR-090`)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np


def brier_reward(prob: float, correct: bool | float) -> float:
    """Bounded proper scoring reward `1 - (p - y)^2` in `[0, 1]`."""
    p = min(1.0, max(0.0, float(prob)))
    y = 1.0 if bool(correct) else 0.0
    return 1.0 - (p - y) ** 2


def brier_score(probs: list[float] | np.ndarray, labels: list[bool | float] | np.ndarray) -> float:
    """Mean squared probability error `mean((p - y)^2)`."""
    p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    y = np.asarray(labels, dtype=np.float64)
    if p.size == 0 or p.shape != y.shape:
        raise ValueError("probs and labels must be non-empty arrays with identical shape")
    return float(np.mean((p - y) ** 2))


def compute_ece(
    probs: list[float] | np.ndarray,
    labels: list[bool | float] | np.ndarray,
    *,
    n_bins: int = 10,
) -> float:
    """Expected Calibration Error across equal-width probability bins."""
    p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    y = np.asarray(labels, dtype=np.float64)
    if p.size == 0 or p.shape != y.shape:
        raise ValueError("probs and labels must be non-empty arrays with identical shape")
    if n_bins < 1:
        raise ValueError(f"n_bins must be >= 1, got {n_bins}")
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n_total = float(p.size)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        if not np.any(mask):
            continue
        ece += (float(np.sum(mask)) / n_total) * abs(float(np.mean(p[mask]) - np.mean(y[mask])))
    return float(ece)


def _sigmoid(z: float) -> float:
    if z >= 0.0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


@dataclass(frozen=True)
class PlattCalibrator:
    """Lightweight logistic calibrator mapping raw confidence scores to calibrated probabilities."""

    coef: float = 1.0
    intercept: float = 0.0

    def predict(self, score: float) -> float:
        return _sigmoid(self.coef * float(score) + self.intercept)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "durer-platt-calibrator-v1",
            "coef": round(float(self.coef), 8),
            "intercept": round(float(self.intercept), 8),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PlattCalibrator:
        return cls(coef=float(data["coef"]), intercept=float(data["intercept"]))

    @classmethod
    def fit(
        cls,
        scores: list[float] | np.ndarray,
        labels: list[bool | float] | np.ndarray,
        *,
        l2: float = 1e-2,
        max_iter: int = 200,
        lr: float = 0.25,
    ) -> PlattCalibrator:
        """Fit L2-regularized logistic calibration using pure-NumPy gradient descent."""
        x = np.asarray(scores, dtype=np.float64)
        y = np.asarray(labels, dtype=np.float64)
        if x.size == 0 or x.shape != y.shape:
            raise ValueError("scores and labels must be non-empty arrays with identical shape")
        a = 1.0
        b = 0.0
        n = float(x.size)
        for _ in range(int(max_iter)):
            z = np.clip(a * x + b, -30.0, 30.0)
            p = 1.0 / (1.0 + np.exp(-z))
            err = p - y
            grad_a = float(np.sum(err * x) / n) + l2 * a
            grad_b = float(np.sum(err) / n)
            a -= lr * grad_a
            b -= lr * grad_b
            if abs(grad_a) < 1e-6 and abs(grad_b) < 1e-6:
                break
        return cls(coef=float(a), intercept=float(b))
