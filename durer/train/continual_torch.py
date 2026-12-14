"""PyTorch continual memory substrates: `CoDe-LoRA` harmonic merge & `EvoEdit` FP32 side-branch."""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from durer.train.certificate import _lora_scale


def codelora_merge_peft_adapters(
    prev_adapter_dir: str | Path,
    new_adapter_dir: str | Path,
    out_adapter_dir: str | Path,
    *,
    round_index: int,
    svd_rank: int | None = None,
) -> dict[str, Any]:
    """Merge two PEFT LoRA adapters via orthogonal null-space projection and 1/sqrt(t) scaling."""
    from safetensors.numpy import load_file, save_file

    prev_dir = Path(prev_adapter_dir)
    new_dir = Path(new_adapter_dir)
    out_dir = Path(out_adapter_dir)
    prev_st = prev_dir / "adapter_model.safetensors"
    new_st = new_dir / "adapter_model.safetensors"
    if not prev_st.is_file() or not new_st.is_file():
        raise FileNotFoundError(
            f"Both prev ({prev_st}) and new ({new_st}) safetensors files are required"
        )

    prev_tensors = load_file(str(prev_st))
    new_tensors = load_file(str(new_st))
    scale_prev = _lora_scale(prev_dir)
    scale_new = _lora_scale(new_dir)
    t = max(int(round_index), 2)
    alpha_prev = math.sqrt((t - 1.0) / float(t))
    alpha_new = 1.0 / math.sqrt(float(t))

    prev_a: dict[str, str] = {}
    prev_b: dict[str, str] = {}
    for k in prev_tensors:
        if ".lora_A." in k:
            prev_a[k.replace(".lora_A.", ".")] = k
        elif ".lora_B." in k:
            prev_b[k.replace(".lora_B.", ".")] = k

    new_a: dict[str, str] = {}
    new_b: dict[str, str] = {}
    merged_tensors: dict[str, np.ndarray] = {}
    for k, arr in new_tensors.items():
        if ".lora_A." in k:
            new_a[k.replace(".lora_A.", ".")] = k
        elif ".lora_B." in k:
            new_b[k.replace(".lora_B.", ".")] = k
        else:
            merged_tensors[k] = np.array(arr, copy=True)

    prefixes = sorted(set(new_a) & set(new_b))
    total_prev_sq = 0.0
    total_new_sq = 0.0
    total_null_sq = 0.0
    total_merged_sq = 0.0

    for prefix in prefixes:
        ka_new = new_a[prefix]
        kb_new = new_b[prefix]
        a_new = np.asarray(new_tensors[ka_new], dtype=np.float64)
        b_new = np.asarray(new_tensors[kb_new], dtype=np.float64)
        w_new = (b_new @ a_new) * scale_new
        r_out = int(b_new.shape[1])

        if prefix in prev_a and prefix in prev_b:
            a_prev = np.asarray(prev_tensors[prev_a[prefix]], dtype=np.float64)
            b_prev = np.asarray(prev_tensors[prev_b[prefix]], dtype=np.float64)
            w_prev = (b_prev @ a_prev) * scale_prev
            r_proj = int(svd_rank or b_prev.shape[1])
            if float(np.linalg.norm(w_prev)) > 0.0:
                u_p, _, _ = np.linalg.svd(w_prev, full_matrices=False)
                u_top = u_p[:, : min(r_proj, u_p.shape[1])]
                w_null = w_new - u_top @ (u_top.T @ w_new)
            else:
                w_null = w_new
        else:
            w_prev = np.zeros_like(w_new)
            w_null = w_new

        w_merged = alpha_prev * w_prev + alpha_new * w_null

        total_prev_sq += float(np.sum(w_prev**2))
        total_new_sq += float(np.sum(w_new**2))
        total_null_sq += float(np.sum(w_null**2))
        total_merged_sq += float(np.sum(w_merged**2))

        u_m, s_m, vt_m = np.linalg.svd(w_merged / max(scale_new, 1e-12), full_matrices=False)
        keep = min(r_out, s_m.shape[0])
        s_root = np.sqrt(np.maximum(s_m[:keep], 0.0))
        b_out = np.zeros((b_new.shape[0], r_out), dtype=np.float32)
        a_out = np.zeros((r_out, a_new.shape[1]), dtype=np.float32)
        b_out[:, :keep] = (u_m[:, :keep] * s_root[None, :]).astype(np.float32)
        a_out[:keep, :] = (s_root[:, None] * vt_m[:keep, :]).astype(np.float32)
        merged_tensors[ka_new] = a_out
        merged_tensors[kb_new] = b_out

    out_dir.mkdir(parents=True, exist_ok=True)
    save_file(merged_tensors, str(out_dir / "adapter_model.safetensors"))
    cfg_src = new_dir / "adapter_config.json"
    if cfg_src.is_file():
        shutil.copy2(cfg_src, out_dir / "adapter_config.json")

    collision_reduction = 1.0 - (total_null_sq / total_new_sq) if total_new_sq > 1e-12 else 0.0
    report = {
        "schema": "durer-codelora-merge-v1",
        "round_index": int(round_index),
        "t": t,
        "alpha_prev": alpha_prev,
        "alpha_new": alpha_new,
        "module_count": len(prefixes),
        "prev_frob_sq": round(total_prev_sq, 8),
        "new_frob_sq": round(total_new_sq, 8),
        "null_frob_sq": round(total_null_sq, 8),
        "merged_frob_sq": round(total_merged_sq, 8),
        "collision_reduction": round(collision_reduction, 6),
        "norm_bound_satisfied": bool(total_merged_sq <= max(total_prev_sq, total_new_sq) + 1e-6),
    }
    (out_dir / "codelora_merge_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report


class EvoEditFP32SideBranch(torch.nn.Module):
    """Unmerged IEEE-754 FP32 side-branch wrapper over a frozen BF16/FP16 `nn.Linear` layer."""

    def __init__(self, base_linear: torch.nn.Linear) -> None:
        super().__init__()
        self.base_linear = base_linear
        for p in self.base_linear.parameters():
            p.requires_grad_(False)

        d_out = int(base_linear.out_features)
        d_in = int(base_linear.in_features)
        dev = base_linear.weight.device
        self.delta_fp32 = torch.nn.Parameter(
            torch.zeros((d_out, d_in), dtype=torch.float32, device=dev),
            requires_grad=False,
        )
        self.register_buffer(
            "q_basis",
            torch.zeros((d_in, 0), dtype=torch.float64, device=dev),
        )

    @property
    def protected_rank(self) -> int:
        return int(self.q_basis.shape[1])

    @property
    def deflation_ratio(self) -> float:
        return float(self.q_basis.shape[1]) / float(max(int(self.base_linear.in_features), 1))

    @torch.no_grad()
    def fit_anchor_subspace(
        self,
        anchor_keys: torch.Tensor,
        *,
        energy_coverage: float = 0.9999,
        tol: float = 1e-4,
    ) -> int:
        """Fit orthonormal anchor basis `Q_0` over `anchor_keys` of shape `(d_in, n_anchor)`."""
        k64 = anchor_keys.detach().to(device=self.delta_fp32.device, dtype=torch.float64)
        u, s, _ = torch.linalg.svd(k64, full_matrices=False)
        sig_mask = s > tol
        n_sig = int(sig_mask.sum().item())
        if n_sig == 0:
            self.q_basis = torch.zeros(
                (int(self.base_linear.in_features), 0),
                dtype=torch.float64,
                device=self.delta_fp32.device,
            )
            return 0
        s_sq = s[:n_sig] ** 2
        total_e = float(s_sq.sum().item())
        cum = torch.cumsum(s_sq, dim=0) / max(total_e, 1e-18)
        if energy_coverage >= 1.0:
            keep = n_sig
        else:
            hits = torch.nonzero(cum >= energy_coverage, as_tuple=False)
            keep = int(hits[0].item()) + 1 if hits.numel() > 0 else n_sig
        self.q_basis = u[:, :keep].contiguous()
        return keep

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base_linear(x)
        branch_out = F.linear(x.to(torch.float32), self.delta_fp32)
        return base_out + branch_out.to(base_out.dtype)

    @torch.no_grad()
    def apply_surgical_edit(
        self,
        edit_keys: torch.Tensor,
        target_values: torch.Tensor,
        *,
        gamma_reg: float = 1e-4,
        svd_tol: float = 1e-3,
    ) -> dict[str, float]:
        """Solve Woodbury null-space ridge step in FP64, accumulate in FP32, and deflate `Q`."""
        dev = self.delta_fp32.device
        k64 = edit_keys.detach().to(device=dev, dtype=torch.float64)
        v64 = target_values.detach().to(device=dev, dtype=torch.float64)
        q = self.q_basis

        pk = k64 - q @ (q.T @ k64) if q.shape[1] > 0 else k64
        w_cur = self.base_linear.weight.detach().to(
            device=dev, dtype=torch.float64
        ) + self.delta_fp32.detach().to(torch.float64)
        residual = v64 - w_cur @ k64
        n_edit = int(k64.shape[1])
        gram = k64.T @ pk + gamma_reg * torch.eye(n_edit, dtype=torch.float64, device=dev)
        solved_t = torch.linalg.solve(gram, pk.T)
        delta_step = residual @ solved_t

        self.delta_fp32.add_(delta_step.to(torch.float32))

        u_pk, s_pk, _ = torch.linalg.svd(pk, full_matrices=False)
        keep_new = int((s_pk > svd_tol).sum().item())
        if keep_new > 0:
            q_cat = (
                torch.cat([q, u_pk[:, :keep_new]], dim=1) if q.shape[1] > 0 else u_pk[:, :keep_new]
            )
            q_orth, _ = torch.linalg.qr(q_cat)
            self.q_basis = q_orth[:, : min(q_cat.shape[1], int(k64.shape[0]))].contiguous()

        post_err = float(torch.linalg.norm((v64 - (w_cur + delta_step) @ k64), ord="fro").item())
        return {
            "post_edit_residual_fro": post_err,
            "protected_rank": float(self.protected_rank),
            "deflation_ratio": self.deflation_ratio,
        }
