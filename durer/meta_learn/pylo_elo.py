"""BiMuon implicit Neumann hypergradients and PES + ELO resume-buffer meta-optimization."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from durer.meta_learn.manifold_optim import ns5_polar


def bi_muon_neumann_hvp(
    hvp_fn: Callable[[np.ndarray], np.ndarray],
    v_grad: np.ndarray,
    *,
    alpha_n: float = 0.1,
    q_steps: int = 5,
    apply_ns5: bool = True,
) -> np.ndarray:
    """Approximate H^{-1} v via Q-step Neumann series and apply NS5 polar orthogonalization."""
    v = np.asarray(v_grad, dtype=np.float64)
    p = v.copy()
    acc = v.copy()
    for _ in range(q_steps):
        hv = np.asarray(hvp_fn(p), dtype=np.float64)
        p = p - alpha_n * hv
        acc = acc + p
    ihvp = alpha_n * acc
    if apply_ns5 and ihvp.ndim == 2:
        return ns5_polar(ihvp)
    return ihvp.astype(np.float32)


@dataclass
class ELOState:
    """Resumable inner-task trajectory state stored in the ELO progress buffer."""

    params: np.ndarray
    step: int
    progress_score: float


class ELOResumeBuffer:
    """Resume buffer popping high-progress particle states with probability p_b (default 0.8)."""

    def __init__(self, *, resume_prob: float = 0.8, capacity: int = 256, seed: int = 0) -> None:
        if not (0.0 <= resume_prob <= 1.0):
            raise ValueError("resume_prob must lie in [0, 1]")
        self.resume_prob = resume_prob
        self.capacity = capacity
        self._rng = np.random.default_rng(seed)
        self._items: list[ELOState] = []

    def push(self, state: ELOState) -> None:
        self._items.append(state)
        if len(self._items) > self.capacity:
            self._items.sort(key=lambda s: s.progress_score, reverse=True)
            self._items = self._items[: self.capacity]

    def sample_or_reset(self, fresh_init: np.ndarray) -> ELOState:
        """Resume a buffered high-progress state with prob `resume_prob`, else reset."""
        if not self._items or float(self._rng.random()) > self.resume_prob:
            return ELOState(params=np.array(fresh_init, copy=True), step=0, progress_score=0.0)
        weights = np.array([max(s.progress_score, 1e-6) for s in self._items], dtype=np.float64)
        probs = weights / float(np.sum(weights))
        idx = int(self._rng.choice(len(self._items), p=probs))
        return self._items[idx]

    def __len__(self) -> int:
        return len(self._items)


class PESParticleEstimator:
    """Unbiased truncated Persistent Evolution Strategies (`PES`) gradient estimator."""

    def __init__(self, num_particles: int, dim: int, *, sigma: float = 0.05, seed: int = 0) -> None:
        self.num_particles = num_particles
        self.dim = dim
        self.sigma = sigma
        self._rng = np.random.default_rng(seed)
        self.xi = np.zeros((num_particles, dim), dtype=np.float64)

    def reset_accumulators(self) -> None:
        self.xi.fill(0.0)

    def step(
        self,
        phi: np.ndarray,
        loss_fn: Callable[[np.ndarray], float],
    ) -> np.ndarray:
        """Run one antithetic truncated PES gradient estimate across persistent particles."""
        phi_arr = np.asarray(phi, dtype=np.float64)
        if phi_arr.shape != (self.dim,):
            raise ValueError(f"Expected phi shape ({self.dim},), got {phi_arr.shape}")

        eps = self._rng.normal(0.0, self.sigma, size=(self.num_particles, self.dim))
        self.xi += eps

        grad = np.zeros(self.dim, dtype=np.float64)
        for i in range(self.num_particles):
            l_pos = float(loss_fn(phi_arr + eps[i]))
            l_neg = float(loss_fn(phi_arr - eps[i]))
            grad += self.xi[i] * (l_pos - l_neg)

        grad /= 2.0 * (self.sigma**2) * float(self.num_particles)
        return grad.astype(np.float32)
