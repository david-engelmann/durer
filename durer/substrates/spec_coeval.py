"""Timescale 5 (`tau_5`): MTP / EAGLE-3.1 speculative co-evolution and batch-32 shutoff."""

from __future__ import annotations

import math

import numpy as np


class SpeculativeGovernor:
    """Caps draft depth to k in {2, 3} and disables speculation above batch concurrency 32."""

    def __init__(self, *, max_batch_concurrency: int = 32, default_depth: int = 3) -> None:
        if default_depth not in (2, 3):
            raise ValueError("default_depth must be 2 or 3")
        self.max_batch_concurrency = max_batch_concurrency
        self.default_depth = default_depth

    def draft_depth(self, active_batch_size: int) -> int:
        if active_batch_size > self.max_batch_concurrency:
            return 0
        return self.default_depth


def layerskip_dropout_prob(layer_idx: int, num_layers: int, *, p_max: float = 0.2) -> float:
    """LayerSkip exponential per-layer dropout: p_max * (exp(ln(2) * l / (L - 1)) - 1)."""
    if num_layers <= 1:
        return 0.0
    if not (0 <= layer_idx < num_layers):
        raise ValueError(f"layer_idx {layer_idx} out of [0, {num_layers})")
    return float(p_max * (math.exp(math.log(2.0) * (layer_idx / (num_layers - 1))) - 1.0))


def layerskip_train_scale(dropout_prob: float) -> float:
    """Depth-stabilizing residual scaling factor r_train = (1 - p_{l,t})^{-1}."""
    if not (0.0 <= dropout_prob < 1.0):
        raise ValueError("dropout_prob must lie in [0, 1)")
    return 1.0 / (1.0 - dropout_prob)


def eagle3_feature_fuse(
    h_low: np.ndarray,
    h_mid: np.ndarray,
    h_high: np.ndarray,
    w_fc: np.ndarray,
) -> np.ndarray:
    """Fuse multi-layer features g = FC(Norm(concat(h_low, h_mid, h_high))) for EAGLE-3.1."""
    concat = np.concatenate(
        [
            np.asarray(h_low, dtype=np.float64),
            np.asarray(h_mid, dtype=np.float64),
            np.asarray(h_high, dtype=np.float64),
        ],
        axis=-1,
    )
    rms = np.sqrt(np.mean(concat**2, axis=-1, keepdims=True) + 1e-6)
    normed = concat / rms
    return (normed @ np.asarray(w_fc, dtype=np.float64)).astype(np.float32)
