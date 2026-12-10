"""Verifiable AZR execution self-play, STP Wasserstein filter, and 25% anchor mix floor."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

MIN_ANCHOR_RATIO = 0.25


class AnchorFloorViolation(ValueError):
    """Raised if synthetic accumulation violates the 25% immutable human/anchor floor."""


def azr_proposer_reward(solve_rate: float) -> float:
    """Frontier learnability reward: 1 - r_bar for 0 < r_bar < 1, else 0.0."""
    if solve_rate <= 0.0 or solve_rate >= 1.0:
        return 0.0
    return 1.0 - float(solve_rate)


def trr_plus_plus_advantage(rewards: np.ndarray) -> np.ndarray:
    """Task-Relative REINFORCE++ (`TRR++`) advantage normalization."""
    r = np.asarray(rewards, dtype=np.float64)
    std = float(np.std(r))
    if std < 1e-8:
        return np.zeros_like(r, dtype=np.float32)
    return ((r - float(np.mean(r))) / std).astype(np.float32)


def stp_wasserstein_select(
    cost_matrix: np.ndarray,
    target_weights: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Closed-form 1-Wasserstein optimal transport plan mu*(x, y) = Q(y) 1[x = argmin d(x', y)]."""
    d = np.asarray(cost_matrix, dtype=np.float64)
    q = np.asarray(target_weights, dtype=np.float64)
    if d.ndim != 2 or q.shape != (d.shape[1],):
        raise ValueError("cost_matrix (M, N) must match target_weights (N,)")
    q_norm = q / (float(np.sum(q)) + 1e-12)

    best_sources = np.argmin(d, axis=0)
    plan = np.zeros_like(d, dtype=np.float64)
    for y_idx, x_idx in enumerate(best_sources):
        plan[x_idx, y_idx] = q_norm[y_idx]
    w1_dist = float(np.sum(plan * d))
    return plan.astype(np.float32), w1_dist


@dataclass(frozen=True)
class ProvenanceSample:
    """Accumulated training sample tagged with provenance (`human_anchor` or `synthetic`)."""

    sample_id: str
    provenance: str
    payload: str


class AnchorMixBuffer:
    """Accumulate-not-replace self-play buffer enforcing >= 25% human/golden anchor share."""

    def __init__(self, min_anchor_ratio: float = MIN_ANCHOR_RATIO) -> None:
        self.min_anchor_ratio = min_anchor_ratio
        self._items: list[ProvenanceSample] = []

    def add_samples(self, samples: list[ProvenanceSample]) -> None:
        """Append samples without replacing history and fail closed if anchor share < 25%."""
        candidate = self._items + samples
        total = len(candidate)
        if total == 0:
            return
        anchors = sum(1 for item in candidate if item.provenance == "human_anchor")
        ratio = anchors / total
        if ratio < self.min_anchor_ratio:
            raise AnchorFloorViolation(
                f"Anchor ratio {ratio:.3f} fell below mandatory floor {self.min_anchor_ratio:.2f}"
            )
        self._items = candidate

    @property
    def anchor_ratio(self) -> float:
        if not self._items:
            return 1.0
        anchors = sum(1 for item in self._items if item.provenance == "human_anchor")
        return anchors / len(self._items)

    def __len__(self) -> int:
        return len(self._items)
