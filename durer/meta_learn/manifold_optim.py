"""Spectral and Riemannian manifold optimizers: NS5 polar, Muon-OGD, and Stiefel landing."""

from __future__ import annotations

import numpy as np

# Quintic Newton-Schulz polynomial coefficients for polar orthogonalization.
_NS5_A = 3.4445
_NS5_B = -4.7750
_NS5_C = 2.0315


def ns5_polar(matrix: np.ndarray, steps: int = 5) -> np.ndarray:
    """Apply 5-step quintic Newton-Schulz orthogonalization (approximating UV^T)."""
    x = np.asarray(matrix, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError("matrix must be 2D")
    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.T

    frob = float(np.linalg.norm(x, ord="fro"))
    if frob == 0.0:
        return np.zeros_like(matrix, dtype=np.float32)

    x = x / (frob + 1e-12)
    for _ in range(steps):
        a = x @ x.T
        b = _NS5_B * a + _NS5_C * (a @ a)
        x = _NS5_A * x + b @ x

    if transposed:
        x = x.T
    return x.astype(np.float32)


def muon_ogd_step(
    weight: np.ndarray,
    grad_momentum: np.ndarray,
    u_prot: np.ndarray,
    v_prot: np.ndarray,
    *,
    eta: float,
    dual_steps: int = 5,
    dual_lr: float = 0.5,
    weight_decay: float = 0.0,
    lambda_init: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Primal-dual spectral-norm orthogonal gradient descent (`Muon-OGD`).

    Minimizes <G_t, Delta> s.t. ||Delta||_2 <= eta * sqrt(d_out / d_in) and U^T Delta V = 0.
    Returns `(weight_next, delta, lambda_next)`.
    """
    w = np.asarray(weight, dtype=np.float64)
    g = np.asarray(grad_momentum, dtype=np.float64)
    u = np.asarray(u_prot, dtype=np.float64)
    v = np.asarray(v_prot, dtype=np.float64)

    d_out, d_in = w.shape
    k = u.shape[1]
    if u.shape != (d_out, k) or v.shape != (d_in, k):
        raise ValueError("Incompatible U/V protected subspace shapes")

    lam = (
        np.zeros((k, k), dtype=np.float64)
        if lambda_init is None
        else np.array(lambda_init, dtype=np.float64, copy=True)
    )

    for _ in range(dual_steps):
        dual_grad_mat = g + u @ lam @ v.T
        polar = ns5_polar(dual_grad_mat).astype(np.float64)
        lam = lam - dual_lr * (u.T @ polar @ v)

    final_polar = ns5_polar(g + u @ lam @ v.T).astype(np.float64)
    rms_scale = np.sqrt(float(d_out) / float(d_in))
    delta = (-eta * rms_scale * final_polar).astype(np.float32)
    w_next = ((1.0 - eta * weight_decay) * w + delta.astype(np.float64)).astype(np.float32)
    return w_next, delta, lam.astype(np.float32)


def stiefel_landing_step(
    b_factor: np.ndarray,
    grad_b: np.ndarray,
    *,
    eta: float,
    gamma: float = 1.0 / 3.0,
) -> np.ndarray:
    """Retraction-free BLAS3 Stiefel manifold landing update (`Plados`, universal gamma = 1/3)."""
    b = np.asarray(b_factor, dtype=np.float64)
    g = np.asarray(grad_b, dtype=np.float64)
    if b.ndim != 2 or b.shape != g.shape or b.shape[0] < b.shape[1]:
        raise ValueError("b_factor and grad_b must have matching shape (d_out, r) with d_out >= r")

    r = b.shape[1]
    bt_g = b.T @ g
    sym_bt_g = 0.5 * (bt_g + bt_g.T)
    riemann_grad = g - b @ sym_bt_g
    feasibility_pull = gamma * b @ (b.T @ b - np.eye(r, dtype=np.float64))
    return (b - eta * (riemann_grad + feasibility_pull)).astype(np.float32)
