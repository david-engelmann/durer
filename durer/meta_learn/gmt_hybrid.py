"""Weight-space symmetry-equivariant Graph Metanetwork (`GMT-Hybrid` / `GL-net`) gadgets."""

from __future__ import annotations

import numpy as np


def gl_lora_invariant(a_mat: np.ndarray, b_mat: np.ndarray) -> np.ndarray:
    """Exact GL(r) gauge invariant A B^T under (A M, B M^{-T}) for rank-r LoRA factors."""
    a = np.asarray(a_mat, dtype=np.float64)
    b = np.asarray(b_mat, dtype=np.float64)
    return (a @ b.T).astype(np.float32)


def deltanet_orthogonal_gram(
    w_q: np.ndarray,
    w_k: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact O(d_k) Gram gadgets (W_q W_q^T, W_q W_k^T, W_k W_k^T) for GatedDeltaNet."""
    wq = np.asarray(w_q, dtype=np.float64)
    wk = np.asarray(w_k, dtype=np.float64)
    if wq.shape[1] != wk.shape[1]:
        raise ValueError("w_q and w_k must share key dimension d_k")
    return (
        (wq @ wq.T).astype(np.float32),
        (wq @ wk.T).astype(np.float32),
        (wk @ wk.T).astype(np.float32),
    )


def gemma_k_eq_v_perm_invariant(
    w_q: np.ndarray,
    w_k: np.ndarray,
    w_o: np.ndarray,
    gamma_q: np.ndarray,
    gamma_k: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact S_{d_k} head-permutation invariants for Gemma 4 `attention_k_eq_v` global layers.

    Under P in S_{d_k}: W_q -> W_q P, W_k -> W_k P, W_o -> P^T W_o, gamma -> gamma P.
    """
    wq = np.asarray(w_q, dtype=np.float64)
    wk = np.asarray(w_k, dtype=np.float64)
    wo = np.asarray(w_o, dtype=np.float64)
    gq = np.asarray(gamma_q, dtype=np.float64)
    gk = np.asarray(gamma_k, dtype=np.float64)

    qk_bilinear = (wq @ wk.T).astype(np.float32)
    ko_bilinear = (wk @ wo).astype(np.float32)
    k_norm_o_bilinear = ((wk * gk[None, :]) @ wo).astype(np.float32)
    sorted_gammas = np.stack([np.sort(gq), np.sort(gk)], axis=0).astype(np.float32)
    return qk_bilinear, ko_bilinear, k_norm_o_bilinear, sorted_gammas
