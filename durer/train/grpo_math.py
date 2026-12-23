"""Pure-NumPy GRPO and DAPO advantage and token-level policy-gradient weighting."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from durer import _native


def group_advantages(rewards: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Compute zero-mean unit-std group-relative advantages; all-equal groups yield zeros."""
    r = np.asarray(rewards, dtype=np.float64)
    if r.ndim != 1:
        raise ValueError(f"Expected 1D rewards array, got shape {r.shape}")
    if r.size == 0 or float(np.max(r) - np.min(r)) == 0.0:
        return np.zeros_like(r, dtype=np.float64)
    return ((r - np.mean(r)) / (np.std(r) + eps)).astype(np.float64)


def dr_grpo_advantages(rewards: np.ndarray) -> np.ndarray:
    """Compute Dr. GRPO zero-mean advantages without per-group std division (PR-083)."""
    r = np.asarray(rewards, dtype=np.float64)
    if r.ndim != 1:
        raise ValueError(f"Expected 1D rewards array, got shape {r.shape}")
    if r.size == 0 or float(np.max(r) - np.min(r)) == 0.0:
        return np.zeros_like(r, dtype=np.float64)
    return (r - np.mean(r)).astype(np.float64)


def cispo_clipped_ratio(
    logp_new: np.ndarray,
    logp_old: np.ndarray,
    *,
    clip_low: float = 0.8,
    clip_high: float = 1.28,
) -> np.ndarray:
    """Compute CISPO detached clipped token-level importance weights (PR-083)."""
    lp_new = np.asarray(logp_new, dtype=np.float64)
    lp_old = np.asarray(logp_old, dtype=np.float64)
    if lp_new.shape != lp_old.shape:
        raise ValueError(f"Expected matching shapes, got {lp_new.shape} and {lp_old.shape}")
    ratio = np.exp(np.clip(lp_new - lp_old, -20.0, 20.0))
    return np.clip(ratio, float(clip_low), float(clip_high)).astype(np.float64)


def gspo_sequence_clipped_ratio(
    seq_logp_new: np.ndarray,
    seq_logp_old: np.ndarray,
    seq_lengths: np.ndarray,
    *,
    clip_low: float = 0.8,
    clip_high: float = 1.28,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute GSPO length-normalized sequence ratios and clipped bounds (PR-083)."""
    lp_new = np.asarray(seq_logp_new, dtype=np.float64)
    lp_old = np.asarray(seq_logp_old, dtype=np.float64)
    lengths = np.maximum(np.asarray(seq_lengths, dtype=np.float64), 1.0)
    if not (lp_new.shape == lp_old.shape == lengths.shape):
        raise ValueError("seq_logp_new, seq_logp_old, and seq_lengths must share shape")
    raw_ratio = np.exp(np.clip((lp_new - lp_old) / lengths, -20.0, 20.0))
    clipped = np.clip(raw_ratio, float(clip_low), float(clip_high))
    return raw_ratio.astype(np.float64), clipped.astype(np.float64)


def filter_zero_signal_groups(rewards_by_group: Sequence[np.ndarray]) -> list[int]:
    """Return group indices whose rollout rewards are not all equal (DAPO dynamic sampling)."""
    kept: list[int] = []
    for idx, grp in enumerate(rewards_by_group):
        arr = np.asarray(grp, dtype=np.float64)
        if arr.size > 0 and float(np.max(arr) - np.min(arr)) > 0.0:
            kept.append(idx)
    return kept


def pass_at_k_weights(passed: Sequence[bool], k: int) -> np.ndarray:
    """Return each rollout's marginal contribution to the group's pass@k (PR-057).

    A correct rollout adds to pass@k only when the other `k - 1` draws all fail, which has
    probability `C(f, k-1) / C(n-1, k-1)` with `f` failures among the other `n - 1`. This is
    the unbiased leave-one-out estimate. `k = 1` gives weight 1 to every correct rollout, so
    it reduces to plain `rft`. Larger `k` moves weight to prompts that are rarely solved.
    """
    ok = np.asarray(passed, dtype=bool)
    n = int(ok.size)
    if not 1 <= k <= max(n, 1):
        raise ValueError(f"pass@k needs 1 <= k <= group size, got k={k}, n={n}")
    failures = n - int(ok.sum())
    weight = math.comb(failures, k - 1) / math.comb(n - 1, k - 1) if n else 0.0
    return np.where(ok, weight, 0.0).astype(np.float64)


def token_level_pg_loss_weights(
    advantages_per_seq: np.ndarray,
    completion_lengths: np.ndarray,
) -> np.ndarray:
    """Compute DAPO global token-level PG sequence weights: w_i = A_i / sum_j L_j.

    Because each token t in sequence i is weighted identically by w_i in
    loss = -sum_i w_i * sum_{t=1}^{L_i} log p_theta(y_{i,t} | x_i, y_{i,<t}),
    all completion tokens across the batch share the same denominator sum_j L_j
    instead of normalizing per sequence (avoiding length bias).
    """
    adv = np.asarray(advantages_per_seq, dtype=np.float64)
    lengths = np.asarray(completion_lengths, dtype=np.int64)
    if adv.shape != lengths.shape or adv.ndim != 1:
        raise ValueError(f"Expected matching 1D arrays, got {adv.shape} and {lengths.shape}")
    total_tokens = int(np.sum(lengths))
    if total_tokens <= 0:
        return np.zeros_like(adv, dtype=np.float64)
    return (adv / float(total_tokens)).astype(np.float64)


def k3_kl(logp_policy: np.ndarray, logp_ref: np.ndarray) -> np.ndarray:
    """Compute Schulman's unbiased, non-negative per-token k3 KL(policy || ref) estimator.

    With r = logp_ref - logp_policy, k3(r) = exp(r) - r - 1 >= 0 everywhere and
    E_{y ~ policy}[k3(r)] = KL(policy || ref).
    """
    lp_pol = np.asarray(logp_policy, dtype=np.float64)
    lp_ref = np.asarray(logp_ref, dtype=np.float64)
    if lp_pol.shape != lp_ref.shape:
        raise ValueError(f"Expected matching shapes, got {lp_pol.shape} and {lp_ref.shape}")
    r = lp_ref - lp_pol
    return (np.exp(r) - r - 1.0).astype(np.float64)


def off_policy_sequence_mask(
    logp_policy: Sequence[Sequence[float]],
    logp_rollout: Sequence[Sequence[float]],
    *,
    max_seq_kl: float = 0.5,
    clip_low: float = 0.8,
    clip_high: float = 1.28,
) -> dict[str, Any]:
    """Compute sequence-level k3 KL masking and DAPO clipped IS weights via Rust `_native`."""
    pol_list = [[float(v) for v in seq] for seq in logp_policy]
    roll_list = [[float(v) for v in seq] for seq in logp_rollout]
    return dict(
        json.loads(
            _native.compute_off_policy_kl_mask_json(
                pol_list,
                roll_list,
                float(max_seq_kl),
                float(clip_low),
                float(clip_high),
            )
        )
    )
