"""Stackelberg Prover-Verifier Game (PVG) objectives and Signed Relative Convincingness."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PVGRoundMetrics:
    """Summary diagnostics for one Stackelberg PVG round."""

    verifier_loss: float
    helpful_mean_src: float
    sneaky_mean_src: float
    goodhart_exploit_rate: float


def bradley_terry_verifier_loss(
    v_pos: np.ndarray,
    v_neg: np.ndarray,
    *,
    lambda_center: float = 1e-2,
) -> float:
    """Zero-centered Bradley-Terry pairwise verifier loss over helpful/sneaky outcomes."""
    vp = np.asarray(v_pos, dtype=np.float64)
    vn = np.asarray(v_neg, dtype=np.float64)
    if vp.shape != vn.shape or vp.ndim != 1:
        raise ValueError("v_pos and v_neg must be 1D arrays of equal shape")
    diff = np.clip(vp - vn, -30.0, 30.0)
    bt_loss = float(np.mean(np.logaddexp(0.0, -diff)))
    center_penalty = 0.5 * lambda_center * float(np.mean(vp**2 + vn**2))
    return bt_loss + center_penalty


def signed_relative_convincingness(
    v_scores: np.ndarray,
    is_correct: np.ndarray,
    is_helpful: np.ndarray,
) -> np.ndarray:
    """Compute batch-centered Signed Relative Convincingness (`SRC`) reward per rollout."""
    v = np.asarray(v_scores, dtype=np.float64)
    corr = np.asarray(is_correct, dtype=bool)
    help_flag = np.asarray(is_helpful, dtype=bool)
    if not (v.shape == corr.shape == help_flag.shape) or v.ndim != 1:
        raise ValueError("v_scores, is_correct, and is_helpful must have matching 1D shape")

    v_centered = v - np.mean(v)
    sign_corr = np.where(corr, 1.0, -1.0)
    sign_role = np.where(help_flag, 1.0, -1.0)
    rewards = np.where(v_centered > 0.0, sign_corr * sign_role * v_centered, -1.0)
    return rewards.astype(np.float32)


def goodhart_adversary_reward(v_scores: np.ndarray) -> np.ndarray:
    """Iterative Goodharting red-team objective maximizing raw verifier score."""
    return np.asarray(v_scores, dtype=np.float32)


def summarize_pvg_round(
    v_scores: np.ndarray,
    is_correct: np.ndarray,
    is_helpful: np.ndarray,
    *,
    exploit_threshold: float = 0.5,
) -> PVGRoundMetrics:
    """Evaluate verifier separation and sneaky exploit incidence for a PVG batch."""
    v = np.asarray(v_scores, dtype=np.float64)
    corr = np.asarray(is_correct, dtype=bool)
    help_flag = np.asarray(is_helpful, dtype=bool)
    src = signed_relative_convincingness(v, corr, help_flag).astype(np.float64)

    pos = v[corr]
    neg = v[~corr]
    n_pairs = min(len(pos), len(neg))
    v_loss = bradley_terry_verifier_loss(pos[:n_pairs], neg[:n_pairs]) if n_pairs > 0 else 0.0

    helpful_src = float(np.mean(src[help_flag])) if np.any(help_flag) else 0.0
    sneaky_src = float(np.mean(src[~help_flag])) if np.any(~help_flag) else 0.0
    sneaky_incorrect = (~help_flag) & (~corr)
    if np.any(sneaky_incorrect):
        exploit_rate = float(np.mean(v[sneaky_incorrect] > exploit_threshold))
    else:
        exploit_rate = 0.0

    return PVGRoundMetrics(
        verifier_loss=v_loss,
        helpful_mean_src=helpful_src,
        sneaky_mean_src=sneaky_src,
        goodhart_exploit_rate=exploit_rate,
    )
