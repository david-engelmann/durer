"""Timescale 1 (`tau_1`): TinyLoRA (2-26 B BF16) and Transformer^2 Singular Value Fine-Tuning."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

MAX_TINYLORA_U = 13


class SubstrateRoutingError(ValueError):
    """Raised when a substrate is routed to an empirically invalid training regime."""


def validate_tinylora_regime(regime: str) -> None:
    """Enforce empirical constraint #1: TinyLoRA (`u=1..13`) is strictly verifiable-RL-only."""
    if regime != "verifiable_rl":
        raise SubstrateRoutingError(
            f"TinyLoRA is restricted to 'verifiable_rl' (got {regime!r}); "
            "SFT and noisy open-ended reward models require larger parameter budgets."
        )


@dataclass
class TinyLoRAAdapter:
    """Spectral RL preference dial: W' = W + U_r * Sigma_r * (sum_i v_i P_i) * V_r^T."""

    u_dim: int
    rank: int
    u_r: np.ndarray
    s_r: np.ndarray
    vt_r: np.ndarray
    projections: np.ndarray

    @classmethod
    def from_weight(
        cls,
        weight: np.ndarray,
        *,
        rank: int = 8,
        u_dim: int = 13,
        seed: int = 0,
        regime: str = "verifiable_rl",
    ) -> TinyLoRAAdapter:
        validate_tinylora_regime(regime)
        if not (1 <= u_dim <= MAX_TINYLORA_U):
            raise ValueError(f"u_dim must be in [1, {MAX_TINYLORA_U}], got {u_dim}")
        w = np.asarray(weight, dtype=np.float32)
        if w.ndim != 2:
            raise ValueError("weight must be a 2D matrix")

        u_full, s_full, vt_full = np.linalg.svd(w.astype(np.float64), full_matrices=False)
        eff_rank = min(rank, len(s_full))
        u_r = u_full[:, :eff_rank].astype(np.float32)
        s_r = s_full[:eff_rank].astype(np.float32)
        vt_r = vt_full[:eff_rank, :].astype(np.float32)

        rng = np.random.default_rng(seed)
        projections = (rng.standard_normal((u_dim, eff_rank, eff_rank)) / np.sqrt(eff_rank)).astype(
            np.float32
        )
        return cls(
            u_dim=u_dim,
            rank=eff_rank,
            u_r=u_r,
            s_r=s_r,
            vt_r=vt_r,
            projections=projections,
        )

    def payload_bytes_bf16(self) -> int:
        """Return exact BF16 scalar payload size (2 bytes per scalar in `v`)."""
        return 2 * self.u_dim

    def materialize_delta(self, v: np.ndarray, regime: str = "verifiable_rl") -> np.ndarray:
        """Compute delta W(v) for scalar vector `v` in R^u."""
        validate_tinylora_regime(regime)
        v_arr = np.asarray(v, dtype=np.float32)
        if v_arr.shape != (self.u_dim,):
            raise ValueError(f"Expected vector shape ({self.u_dim},), got {v_arr.shape}")
        core = np.tensordot(v_arr, self.projections, axes=(0, 0))
        scaled = self.u_r * self.s_r[None, :]
        return (scaled @ core @ self.vt_r).astype(np.float32)


@dataclass
class SVFAdapter:
    """Transformer^2 Singular Value Fine-Tuning over frozen orthogonal SVD factors."""

    u: np.ndarray
    s: np.ndarray
    vt: np.ndarray

    @classmethod
    def from_weight(cls, weight: np.ndarray) -> SVFAdapter:
        w = np.asarray(weight, dtype=np.float32)
        if w.ndim != 2:
            raise ValueError("weight must be a 2D matrix")
        u_full, s_full, vt_full = np.linalg.svd(w.astype(np.float64), full_matrices=False)
        return cls(
            u=u_full.astype(np.float32),
            s=s_full.astype(np.float32),
            vt=vt_full.astype(np.float32),
        )

    def materialize_delta(self, z_scale: np.ndarray) -> np.ndarray:
        """Compute delta W(z) = U diag(S * (z - 1)) V^T."""
        z = np.asarray(z_scale, dtype=np.float32)
        if z.shape != self.s.shape:
            raise ValueError(f"Expected z shape {self.s.shape}, got {z.shape}")
        delta_s = self.s * (z - 1.0)
        return ((self.u * delta_s[None, :]) @ self.vt).astype(np.float32)
