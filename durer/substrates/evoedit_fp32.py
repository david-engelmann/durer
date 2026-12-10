"""Timescale 2 (`tau_2`): EvoEdit FP32 null-space surgical side-branch (ADR-0003)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _round_to_bf16_as_f32(arr: np.ndarray) -> np.ndarray:
    """Emulate IEEE/Google BFloat16 7-bit mantissa truncation stored back as float32."""
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32).copy()
    # Round-to-nearest-even on top 16 bits of IEEE-754 binary32.
    lsb = (u32 >> 16) & 1
    u32 = u32 + np.uint32(0x7FFF) + lsb
    u32 = u32 & np.uint32(0xFFFF0000)
    return u32.view(np.float32)


def simulate_bf16_inplace_merge(w_base_f32: np.ndarray, delta_f32: np.ndarray) -> np.ndarray:
    """Simulate prohibited BF16 in-place merge: fl_bf16(fl_bf16(W) + delta) - fl_bf16(W)."""
    w_bf16 = _round_to_bf16_as_f32(w_base_f32)
    merged_bf16 = _round_to_bf16_as_f32(w_bf16 + delta_f32.astype(np.float32))
    return (merged_bf16 - w_bf16).astype(np.float32)


@dataclass
class SurgicalEditStats:
    """Diagnostics emitted after applying a rank-bounded FP32 null-space surgical edit."""

    step: int
    protected_dims: int
    deflation_ratio: float
    delta_frobenius: float
    needs_sleep_consolidation: bool


class EvoEditFP32Branch:
    """Unmerged IEEE-754 FP32 surgical side-branch with recursive thin-SVD null-space deflation."""

    def __init__(
        self,
        base_weight: np.ndarray,
        anchor_keys: np.ndarray,
        *,
        eigen_threshold: float = 1e-2,
        sleep_deflation_threshold: float = 0.60,
    ) -> None:
        w32 = np.asarray(base_weight, dtype=np.float32)
        k32 = np.asarray(anchor_keys, dtype=np.float32)
        if w32.ndim != 2 or k32.ndim != 2 or w32.shape[1] != k32.shape[0]:
            raise ValueError("Incompatible shapes for base_weight (d_out, d_in) and anchor_keys")

        self.base_weight_fp32 = w32
        self.delta_fp32 = np.zeros_like(w32, dtype=np.float32)
        self.d_out, self.d_in = w32.shape
        self.sleep_deflation_threshold = sleep_deflation_threshold
        self.step_count = 0

        # Initialize Q_0 from uncentered anchor covariance C_0 = K_0 K_0^T.
        cov = k32.astype(np.float64) @ k32.astype(np.float64).T
        eigvals, eigvecs = np.linalg.eigh(cov)
        keep = eigvals > eigen_threshold
        if not np.any(keep):
            # Always protect at least the top singular direction when anchor keys are non-zero.
            top_idx = int(np.argmax(eigvals))
            q0 = eigvecs[:, top_idx : top_idx + 1]
        else:
            q0 = eigvecs[:, keep]
        self.q_basis = q0.astype(np.float64)

    @property
    def protected_dims(self) -> int:
        return int(self.q_basis.shape[1])

    @property
    def deflation_ratio(self) -> float:
        return float(self.protected_dims) / float(self.d_in)

    @property
    def needs_sleep_consolidation(self) -> bool:
        return self.deflation_ratio >= self.sleep_deflation_threshold

    def effective_weight(self) -> np.ndarray:
        """Return W_base + delta_fp32 in IEEE-754 FP32."""
        return (self.base_weight_fp32 + self.delta_fp32).astype(np.float32)

    def apply_surgical_edit(
        self,
        keys_t: np.ndarray,
        target_values_t: np.ndarray,
        *,
        ridge_gamma: float = 1e-2,
        svd_tol: float = 1e-3,
    ) -> SurgicalEditStats:
        """Apply one Woodbury null-space surgical edit strictly into the FP32 side-branch."""
        k_t = np.asarray(keys_t, dtype=np.float64)
        v_t = np.asarray(target_values_t, dtype=np.float64)
        if k_t.ndim != 2 or k_t.shape[0] != self.d_in:
            raise ValueError(f"Expected keys_t shape ({self.d_in}, n_t), got {k_t.shape}")
        if v_t.shape != (self.d_out, k_t.shape[1]):
            raise ValueError(f"Expected target_values_t shape ({self.d_out}, {k_t.shape[1]})")

        n_t = k_t.shape[1]
        # P_{t-1} K_t = K_t - Q (Q^T K_t)
        pk = k_t - self.q_basis @ (self.q_basis.T @ k_t)
        # Residual R_t = V_t - W_eff K_t
        w_eff = self.base_weight_fp32.astype(np.float64) + self.delta_fp32.astype(np.float64)
        residual = v_t - (w_eff @ k_t)

        # Solve (K_t^T P_{t-1} K_t + gamma I) X = K_t^T P_{t-1} without full matrix inversion.
        gram = (k_t.T @ pk) + ridge_gamma * np.eye(n_t, dtype=np.float64)
        solved = np.linalg.solve(gram, pk.T)
        delta_t = (residual @ solved).astype(np.float32)

        # Accumulate strictly in unmerged FP32 side-branch.
        self.delta_fp32 = (self.delta_fp32 + delta_t).astype(np.float32)
        self.step_count += 1

        # Deflate protected subspace recursively via thin SVD of P_{t-1} K_t.
        if self.protected_dims < self.d_in:
            u_new, s_new, _ = np.linalg.svd(pk, full_matrices=False)
            keep_cols = s_new > svd_tol
            if np.any(keep_cols):
                cand = u_new[:, keep_cols]
                # Re-orthogonalize against Q_<=t-1 to prevent floating-point drift.
                cand = cand - self.q_basis @ (self.q_basis.T @ cand)
                q_cand, r_cand = np.linalg.qr(cand, mode="reduced")
                diag_mask = np.abs(np.diag(r_cand)) > 1e-8
                if np.any(diag_mask):
                    room = self.d_in - self.protected_dims
                    to_add = q_cand[:, diag_mask][:, :room]
                    self.q_basis = np.concatenate([self.q_basis, to_add], axis=1)

        return SurgicalEditStats(
            step=self.step_count,
            protected_dims=self.protected_dims,
            deflation_ratio=self.deflation_ratio,
            delta_frobenius=float(np.linalg.norm(delta_t.astype(np.float64), ord="fro")),
            needs_sleep_consolidation=self.needs_sleep_consolidation,
        )
