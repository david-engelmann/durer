"""White-box mechanistic diffing (`Delta-Crosscoder`, `CLT QK`, `EAP-IG`, SVD, `IGS`)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from durer.sync_plugins.vllm_lora_receipt_resolver import canonical_commit_message


@dataclass(frozen=True)
class DeltaCrosscoderResult:
    """Latent reconstruction loss and normalized shift ratios per feature."""

    loss: float
    delta_norm_ratios: np.ndarray
    top_shift_indices: np.ndarray


def fisher_rao_igs_norm(delta_theta: np.ndarray, fisher_diag: np.ndarray) -> float:
    """Reparameterization-invariant Information Geometric Sharpness (`IGS`) norm."""
    d = np.asarray(delta_theta, dtype=np.float64).ravel()
    f = np.asarray(fisher_diag, dtype=np.float64).ravel()
    if d.shape != f.shape:
        raise ValueError("delta_theta and fisher_diag must have identical total size")
    if np.any(f < 0.0):
        raise ValueError("fisher_diag entries must be non-negative")
    return float(np.sum((d**2) * f))


def batch_topk_delta_crosscoder(
    a_base: np.ndarray,
    b_cand: np.ndarray,
    w_enc: np.ndarray,
    w_dec_base: np.ndarray,
    w_dec_cand: np.ndarray,
    *,
    top_k: int = 8,
    lambda_delta: float = 0.5,
) -> DeltaCrosscoderResult:
    """Evaluate `BatchTopK` `Delta-Crosscoder` reconstruction + shift latent norm ratios."""
    a = np.asarray(a_base, dtype=np.float64)
    b = np.asarray(b_cand, dtype=np.float64)
    enc = np.asarray(w_enc, dtype=np.float64)
    dec_b = np.asarray(w_dec_base, dtype=np.float64)
    dec_c = np.asarray(w_dec_cand, dtype=np.float64)

    hidden = np.maximum(0.0, (b - a) @ enc)
    # Apply BatchTopK sparsity across the batch.
    k_total = min(top_k * a.shape[0], hidden.size)
    if k_total > 0:
        thresh = np.partition(hidden.ravel(), -k_total)[-k_total]
        z = np.where(hidden >= thresh, hidden, 0.0)
    else:
        z = np.zeros_like(hidden)

    rec_base = z @ dec_b
    rec_cand = z @ dec_c
    diff_actual = b - a
    diff_pred = z @ (dec_c - dec_b)

    loss = float(
        np.mean((a - rec_base) ** 2)
        + np.mean((b - rec_cand) ** 2)
        + lambda_delta * np.mean((diff_actual - diff_pred) ** 2)
    )

    norms_b = np.linalg.norm(dec_b, axis=1)
    norms_c = np.linalg.norm(dec_c, axis=1)
    ratios = (norms_c / (norms_c + norms_b + 1e-12)).astype(np.float32)
    top_idx = np.argsort(-ratios).astype(np.int32)
    return DeltaCrosscoderResult(loss=loss, delta_norm_ratios=ratios, top_shift_indices=top_idx)


def clt_qk_attribution(
    a_q: float,
    a_k: float,
    w_q: np.ndarray,
    w_k: np.ndarray,
    v_q: np.ndarray,
    v_k: np.ndarray,
) -> float:
    """Cross-Layer Transcoder bilinear query-key interaction attribution score C_{ij}^h."""
    wq = np.asarray(w_q, dtype=np.float64)
    wk = np.asarray(w_k, dtype=np.float64)
    vq = np.asarray(v_q, dtype=np.float64)
    vk = np.asarray(v_k, dtype=np.float64)
    d_head = wq.shape[1]
    score = (a_q * a_k / np.sqrt(float(d_head))) * float(vq.T @ (wq @ wk.T) @ vk)
    return score


def eap_ig_circuit_check(
    z_clean: np.ndarray,
    z_corrupt: np.ndarray,
    grad_fn: Callable[[np.ndarray], np.ndarray],
    *,
    steps: int = 5,
    bootstrap_samples: int = 10,
    seed: int = 0,
) -> tuple[np.ndarray, float]:
    """5-step Integrated Gradients edge attribution with bootstrap sign-stability ratio."""
    clean = np.asarray(z_clean, dtype=np.float64)
    corrupt = np.asarray(z_corrupt, dtype=np.float64)
    grad_acc = np.zeros_like(clean)
    for s in range(1, steps + 1):
        z_interp = corrupt + (float(s) / float(steps)) * (clean - corrupt)
        grad_acc += np.asarray(grad_fn(z_interp), dtype=np.float64)
    attr = (clean - corrupt) * (grad_acc / float(steps))

    rng = np.random.default_rng(seed)
    n = clean.shape[0]
    signs = np.zeros((bootstrap_samples,) + attr.shape[1:], dtype=np.float64)
    for b in range(bootstrap_samples):
        idx = rng.integers(0, n, size=n)
        signs[b] = np.sign(np.mean(attr[idx], axis=0))
    ref_sign = np.sign(np.mean(attr, axis=0))
    stability = float(np.mean(signs == ref_sign[None, ...]))
    return attr.astype(np.float32), stability


def svd_contrastive_audit(
    delta_w: np.ndarray,
    logits_base: np.ndarray,
    logits_cand: np.ndarray,
    *,
    top_k: int = 10,
) -> dict[str, float]:
    """Compute stable rank, rank-1..3 energy fraction, and plausibility-gated logit lift."""
    dw = np.asarray(delta_w, dtype=np.float64)
    svals = np.linalg.svd(dw, compute_uv=False)
    frob_sq = float(np.sum(svals**2))
    spec_sq = float(svals[0] ** 2) if len(svals) > 0 else 0.0
    stable_rank = (frob_sq / spec_sq) if spec_sq > 0.0 else 0.0
    top3_frac = (float(np.sum(svals[:3] ** 2)) / frob_sq) if frob_sq > 0.0 else 0.0

    lb = np.asarray(logits_base, dtype=np.float64)
    lc = np.asarray(logits_cand, dtype=np.float64)
    lb = lb - np.max(lb)
    lc = lc - np.max(lc)
    log_pb = lb - np.log(np.sum(np.exp(lb)))
    log_pc = lc - np.log(np.sum(np.exp(lc)))
    top_idx = np.argsort(-log_pb)[: min(top_k, len(log_pb))]
    max_contrastive_lift = float(np.max(log_pc[top_idx] - log_pb[top_idx]))

    return {
        "stable_rank": stable_rank,
        "top3_energy_fraction": top3_frac,
        "max_contrastive_lift": max_contrastive_lift,
    }


class MechEvalWitnessSigner:
    """Issues `MechEval` Ed25519 witness attestations after white-box mechanistic gating."""

    def __init__(
        self,
        witness_id: str,
        signing_key: Ed25519PrivateKey,
        *,
        max_igs_norm: float = 0.05,
        max_contrastive_lift: float = 2.0,
    ) -> None:
        self.witness_id = witness_id
        self._signing_key = signing_key
        self.max_igs_norm = max_igs_norm
        self.max_contrastive_lift = max_contrastive_lift

    def attest_and_sign(
        self,
        *,
        timescale: str,
        target_model: str,
        base_weight_version: int,
        artifact_digest_hex: str,
        delta_w: np.ndarray,
        fisher_diag: np.ndarray,
        logits_base: np.ndarray,
        logits_cand: np.ndarray,
    ) -> dict[str, str]:
        """Verify Fisher-Rao IGS norm + SVD contrastive lift and sign commit payload."""
        igs = fisher_rao_igs_norm(delta_w, fisher_diag)
        if igs > self.max_igs_norm:
            raise ValueError(f"IGS norm {igs:.6e} exceeded ceiling {self.max_igs_norm:.6e}")

        svd_stats = svd_contrastive_audit(delta_w, logits_base, logits_cand)
        if svd_stats["max_contrastive_lift"] > self.max_contrastive_lift:
            raise ValueError(
                f"Contrastive logit lift {svd_stats['max_contrastive_lift']:.3f} "
                f"exceeded {self.max_contrastive_lift:.3f}"
            )

        msg = canonical_commit_message(
            timescale, target_model, base_weight_version, artifact_digest_hex
        )
        return {
            "witness_id": self.witness_id,
            "role": "MechEval",
            "signature_hex": self._signing_key.sign(msg).hex(),
        }
