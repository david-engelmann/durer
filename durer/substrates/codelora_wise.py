"""Timescale 3 (`tau_3`): CoDe-LoRA harmonic null-space memory, Arrow router, and WISE shards."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


class CoDeLoRAMemory:
    """Continual dual parametric memory merging orthogonal residuals with 1/sqrt(t) norm bound."""

    def __init__(self, d_out: int, d_in: int, *, svd_rank: int = 8) -> None:
        self.d_out = d_out
        self.d_in = d_in
        self.svd_rank = svd_rank
        self.w_acc = np.zeros((d_out, d_in), dtype=np.float32)
        self.task_count = 0
        self.max_shared_frob_sq = 0.0

    def merge_task(self, delta_shared: np.ndarray) -> float:
        """Project out past left singular subspace U_{t-1} and apply harmonic 1/sqrt(t) merge."""
        shared = np.asarray(delta_shared, dtype=np.float64)
        if shared.shape != (self.d_out, self.d_in):
            raise ValueError(f"Expected ({self.d_out}, {self.d_in}), got {shared.shape}")

        self.max_shared_frob_sq = max(self.max_shared_frob_sq, float(np.sum(shared**2)))
        t = self.task_count + 1

        if self.task_count == 0 or float(np.linalg.norm(self.w_acc)) == 0.0:
            delta_null = shared
        else:
            u_prev, _, _ = np.linalg.svd(self.w_acc.astype(np.float64), full_matrices=False)
            u_top = u_prev[:, : min(self.svd_rank, u_prev.shape[1])]
            delta_null = shared - u_top @ (u_top.T @ shared)

        w_prev = self.w_acc.astype(np.float64)
        w_next = np.sqrt((t - 1.0) / float(t)) * w_prev + (1.0 / np.sqrt(float(t))) * delta_null
        self.w_acc = w_next.astype(np.float32)
        self.task_count = t
        return float(np.sum(self.w_acc.astype(np.float64) ** 2))


@dataclass(frozen=True)
class ArrowExpert:
    """Decoupled LoRA expert (B_e, A_e) routed zero-shot via its top right singular vector."""

    expert_id: str
    a_mat: np.ndarray
    b_mat: np.ndarray
    gate_vec: np.ndarray


class ArrowRouter:
    """Zero-shot top-k per-token mixture router over decoupled LoRA experts."""

    def __init__(self, experts: list[tuple[str, np.ndarray, np.ndarray]]) -> None:
        self.experts: list[ArrowExpert] = []
        for expert_id, b_mat, a_mat in experts:
            b64 = np.asarray(b_mat, dtype=np.float64)
            a64 = np.asarray(a_mat, dtype=np.float64)
            _, _, vt = np.linalg.svd(b64 @ a64, full_matrices=False)
            gate = vt[0]
            gate = gate / (float(np.linalg.norm(gate)) + 1e-12)
            self.experts.append(
                ArrowExpert(
                    expert_id=expert_id,
                    a_mat=a64.astype(np.float32),
                    b_mat=b64.astype(np.float32),
                    gate_vec=gate.astype(np.float32),
                )
            )

    def route_token(self, hidden: np.ndarray, *, top_k: int = 2) -> list[tuple[str, float]]:
        """Return normalized top-k `(expert_id, weight)` scores for a single token activation."""
        h = np.asarray(hidden, dtype=np.float64)
        scores = np.array(
            [abs(float(np.dot(h, exp.gate_vec.astype(np.float64)))) for exp in self.experts]
        )
        k = min(top_k, len(self.experts))
        top_idx = np.argsort(-scores)[:k]
        top_scores = scores[top_idx]
        shifted = top_scores - np.max(top_scores)
        probs = np.exp(shifted)
        probs = probs / np.sum(probs)
        return [
            (self.experts[int(i)].expert_id, float(p)) for i, p in zip(top_idx, probs, strict=True)
        ]


class WISEShardStore:
    """Side FFN down-projection shard pool capped for bounded lifelong memory overhead."""

    def __init__(self, max_shards: int = 6) -> None:
        self.max_shards = max_shards
        self._shards: dict[str, np.ndarray] = {}

    def add_shard(self, shard_id: str, delta_ffn: np.ndarray) -> None:
        if shard_id not in self._shards and len(self._shards) >= self.max_shards:
            raise OverflowError(
                f"WISE shard pool full ({self.max_shards}); trigger tau_4 sleep consolidation"
            )
        self._shards[shard_id] = np.asarray(delta_ffn, dtype=np.float32)

    @property
    def shard_count(self) -> int:
        return len(self._shards)

    def clear_after_sleep(self) -> None:
        self._shards.clear()
