"""Pre-RL latent headroom diagnostics (`pass@k - pass@1` and token entropy)."""

from __future__ import annotations

import math
from typing import Any


def estimate_pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased Codex estimator `1 - C(n - c, k) / C(n, k)`."""
    if n <= 0 or k <= 0:
        return 0.0
    if k > n:
        return 1.0 if c > 0 else 0.0
    if n - c < k:
        return 1.0
    return 1.0 - (math.comb(n - c, k) / math.comb(n, k))


def compute_pre_rl_headroom(
    correct_matrix: list[list[bool]],
    *,
    k: int = 8,
    mean_token_entropy: float | None = None,
) -> dict[str, Any]:
    """Compute the canonical `trialproof-run-v1` `pre_rl_headroom` dict.

    `correct_matrix` has shape `[n_prompts][n_samples_per_prompt]`.
    """
    if not correct_matrix:
        raise ValueError("correct_matrix must be non-empty")
    if k < 2:
        raise ValueError(f"k must be >= 2, got {k}")
    p1_vals: list[float] = []
    pk_vals: list[float] = []
    for row in correct_matrix:
        n_s = len(row)
        if n_s == 0:
            raise ValueError("each prompt row must contain at least one sample")
        c = sum(1 for ok in row if ok)
        p1_vals.append(c / n_s)
        pk_vals.append(estimate_pass_at_k(n_s, c, k))

    pass_at_1 = sum(p1_vals) / len(p1_vals)
    pass_at_k = sum(pk_vals) / len(pk_vals)
    gap_pts = (pass_at_k - pass_at_1) * 100.0
    out: dict[str, Any] = {
        "pass_at_1": round(pass_at_1, 6),
        "pass_at_k": round(pass_at_k, 6),
        "k": int(k),
        "headroom_gap_pts": round(gap_pts, 4),
        "n": len(correct_matrix),
    }
    if mean_token_entropy is not None:
        if not math.isfinite(mean_token_entropy) or mean_token_entropy < 0.0:
            raise ValueError(f"mean_token_entropy must be finite >= 0, got {mean_token_entropy}")
        out["mean_token_entropy"] = round(float(mean_token_entropy), 6)
    return out
