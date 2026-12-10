"""Timescale 0 (`tau_0`): Perceiver Doc-to-LoRA (`D2L`/`T2L`) and episodic SRWM fast weights."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = x - np.max(x, axis=axis, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=axis, keepdims=True)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


@dataclass
class GeneratedLoRA:
    """Concatenated rank-(r * K) LoRA factors generated in a single sub-second pass."""

    a_mat: np.ndarray
    b_mat: np.ndarray
    chunk_count: int

    @property
    def effective_rank(self) -> int:
        return int(self.a_mat.shape[0])

    def delta_weight(self, alpha: float = 1.0) -> np.ndarray:
        return (alpha * (self.b_mat @ self.a_mat)).astype(np.float32)


class PerceiverD2LHypernetwork:
    """Layer-shared Perceiver cross-attention hypernetwork (`D2L` / `T2L`) with chunk concat."""

    def __init__(
        self,
        d_model: int,
        d_in: int,
        d_out: int,
        *,
        rank: int = 8,
        d_latent: int = 64,
        seed: int = 0,
    ) -> None:
        self.d_model = d_model
        self.d_in = d_in
        self.d_out = d_out
        self.rank = rank
        self.d_latent = d_latent

        rng = np.random.default_rng(seed)
        scale_u = 1.0 / np.sqrt(d_latent)
        scale_m = 1.0 / np.sqrt(d_model)
        self.q_latents = (rng.standard_normal((rank, d_latent)) * scale_u).astype(np.float32)
        self.w_k = (rng.standard_normal((d_model, d_latent)) * scale_m).astype(np.float32)
        self.w_v = (rng.standard_normal((d_model, d_latent)) * scale_m).astype(np.float32)
        self.w_a = (rng.standard_normal((d_latent, d_in)) * scale_u).astype(np.float32)
        self.w_b = (rng.standard_normal((d_latent, d_out)) * scale_u).astype(np.float32)

    def _encode_chunk(self, z_chunk: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        k = z_chunk.astype(np.float64) @ self.w_k.astype(np.float64)
        v = z_chunk.astype(np.float64) @ self.w_v.astype(np.float64)
        attn_logits = (self.q_latents.astype(np.float64) @ k.T) / np.sqrt(float(self.d_latent))
        attn_probs = _softmax(attn_logits, axis=-1)
        u_l = attn_probs @ v
        a_chunk = (u_l @ self.w_a.astype(np.float64)).astype(np.float32)
        b_chunk = (u_l @ self.w_b.astype(np.float64)).T.astype(np.float32)
        return a_chunk, b_chunk

    def generate_lora(
        self,
        activations: np.ndarray,
        *,
        chunk_size: int = 8192,
    ) -> GeneratedLoRA:
        """Internalize variable-length activations into rank-(r * K) LoRA without backprop."""
        z = np.asarray(activations, dtype=np.float32)
        if z.ndim != 2 or z.shape[1] != self.d_model or z.shape[0] == 0:
            raise ValueError(f"Expected non-empty (N, {self.d_model}) activations, got {z.shape}")
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")

        a_parts: list[np.ndarray] = []
        b_parts: list[np.ndarray] = []
        for start in range(0, z.shape[0], chunk_size):
            a_c, b_c = self._encode_chunk(z[start : start + chunk_size])
            a_parts.append(a_c)
            b_parts.append(b_c)

        return GeneratedLoRA(
            a_mat=np.concatenate(a_parts, axis=0),
            b_mat=np.concatenate(b_parts, axis=1),
            chunk_count=len(a_parts),
        )


class SRWMFastWeight:
    """Episode-scoped Self-Referential Weight Matrix (`SRWM`) with delta-rule updates."""

    def __init__(self, dim: int, *, seed: int = 0) -> None:
        self.dim = dim
        rng = np.random.default_rng(seed)
        self._w_init = (rng.standard_normal((dim, dim)) / np.sqrt(dim)).astype(np.float32)
        self.w_fast = self._w_init.copy()

    def step(self, phi_x: np.ndarray, beta_logit: float = 0.0) -> np.ndarray:
        """Emit output `y = W_{t-1} phi(x)` and apply episode delta-rule update."""
        phi = np.asarray(phi_x, dtype=np.float64)
        if phi.shape != (self.dim,):
            raise ValueError(f"Expected vector shape ({self.dim},), got {phi.shape}")
        norm = float(np.linalg.norm(phi))
        k_hat = phi / (norm + 1e-8)

        w = self.w_fast.astype(np.float64)
        y = w @ k_hat
        beta = float(_sigmoid(np.array([beta_logit], dtype=np.float64))[0])
        error = y - (w @ k_hat)
        w_next = w + beta * np.outer(error, k_hat)
        self.w_fast = w_next.astype(np.float32)
        return y.astype(np.float32)

    def write_association(
        self, key: np.ndarray, value: np.ndarray, beta_logit: float = 2.0
    ) -> None:
        """Apply associative delta-rule write: W_t = W_{t-1} + beta (v - W_{t-1} k) x k^T."""
        k = np.asarray(key, dtype=np.float64)
        v = np.asarray(value, dtype=np.float64)
        k_hat = k / (float(np.linalg.norm(k)) + 1e-8)
        w = self.w_fast.astype(np.float64)
        beta = float(_sigmoid(np.array([beta_logit], dtype=np.float64))[0])
        self.w_fast = (w + beta * np.outer(v - w @ k_hat, k_hat)).astype(np.float32)

    def reset_episode(self) -> None:
        """Reset episodic fast weights back to pre-episode initialization."""
        self.w_fast = self._w_init.copy()
