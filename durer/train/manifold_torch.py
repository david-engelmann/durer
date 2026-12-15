"""PyTorch spectral and Riemannian manifold optimizers: NS5 polar, MuonOGD, Stiefel landing."""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any

import torch
from torch.optim import Optimizer

_NS5_A = 3.4445
_NS5_B = -4.7750
_NS5_C = 2.0315


def ns5_polar_torch(matrix: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Apply quintic Newton-Schulz orthogonalization in float32 (approximating U V^T)."""
    if matrix.ndim != 2:
        raise ValueError(f"Expected 2D matrix for ns5_polar_torch, got shape {tuple(matrix.shape)}")

    x = matrix.detach().to(torch.float32)
    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.T

    frob = float(torch.linalg.norm(x, ord="fro").item())
    if frob == 0.0 or not math.isfinite(frob):
        return torch.zeros_like(matrix, dtype=torch.float32)

    x = x / (frob + 1e-12)
    for _ in range(steps):
        a = x @ x.T
        b = _NS5_B * a + _NS5_C * (a @ a)
        x = _NS5_A * x + b @ x

    if transposed:
        x = x.T
    return x


class MuonOGD(Optimizer):
    """Primal-dual spectral-norm orthogonal gradient descent + Stiefel landing in PyTorch.

    2D parameters default to quintic Newton-Schulz spectral-ball steps with optional primal-dual
    orthogonality against `(U_prot, V_prot)` subspaces (`protected_subspaces[id(param)]`), or
    retraction-free Stiefel landing (`stiefel=True`) when `d_out >= d_in`. Non-2D tensors fall back
    to Adam-style decoupled updates so mixed models optimize uniformly.
    """

    def __init__(
        self,
        params: Any,
        *,
        lr: float = 1e-4,
        momentum: float = 0.9,
        nesterov: bool = True,
        weight_decay: float = 0.0,
        ns_steps: int = 5,
        dual_steps: int = 3,
        dual_lr: float = 0.5,
        stiefel: bool = False,
        stiefel_gamma: float = 1.0 / 3.0,
        eps: float = 1e-8,
        protected_subspaces: dict[int, tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> None:
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        defaults = {
            "lr": float(lr),
            "momentum": float(momentum),
            "nesterov": bool(nesterov),
            "weight_decay": float(weight_decay),
            "ns_steps": int(ns_steps),
            "dual_steps": int(dual_steps),
            "dual_lr": float(dual_lr),
            "stiefel": bool(stiefel),
            "stiefel_gamma": float(stiefel_gamma),
            "eps": float(eps),
        }
        super().__init__(params, defaults)
        self.protected_subspaces = dict(protected_subspaces or {})

    @torch.no_grad()
    def step(self, closure: Any = None) -> torch.Tensor | None:
        loss: torch.Tensor | None = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = float(group["lr"])
            mom = float(group["momentum"])
            nesterov = bool(group["nesterov"])
            wd = float(group["weight_decay"])
            ns_steps = int(group["ns_steps"])
            dual_steps = int(group["dual_steps"])
            dual_lr = float(group["dual_lr"])
            stiefel = bool(group["stiefel"])
            gamma = float(group["stiefel_gamma"])
            eps = float(group["eps"])

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad.detach().to(torch.float32)

                if p.ndim == 2:
                    d_out, d_in = p.shape
                    if stiefel and d_out >= d_in:
                        b = p.detach().to(torch.float32)
                        bt_g = b.T @ grad
                        sym_bt_g = 0.5 * (bt_g + bt_g.T)
                        riem_grad = grad - b @ sym_bt_g
                        eye_r = torch.eye(d_in, dtype=torch.float32, device=b.device)
                        feasibility_pull = gamma * b @ (b.T @ b - eye_r)
                        b_next = b - lr * (riem_grad + feasibility_pull)
                        p.copy_(b_next.to(p.dtype))
                        continue

                    state = self.state[p]
                    buf = state.get("momentum_buffer")
                    if buf is None:
                        buf = torch.zeros_like(grad)
                        state["momentum_buffer"] = buf
                    buf.mul_(mom).add_(grad)
                    g_eff = grad + mom * buf if nesterov else buf

                    prot = self.protected_subspaces.get(id(p))
                    if prot is not None:
                        u_raw, v_raw = prot
                        u = u_raw.detach().to(device=p.device, dtype=torch.float32)
                        v = v_raw.detach().to(device=p.device, dtype=torch.float32)
                        k = u.shape[1]
                        lam = state.get("dual_lambda")
                        if lam is None or lam.shape != (k, k):
                            lam = -(u.T @ g_eff @ v)
                        for s_idx in range(dual_steps):
                            dual_mat = g_eff + u @ lam @ v.T
                            pol = ns5_polar_torch(dual_mat, steps=ns_steps)
                            step_lr = dual_lr / math.sqrt(float(s_idx + 1))
                            lam = lam - step_lr * (u.T @ pol @ v)
                        state["dual_lambda"] = lam
                        polar = ns5_polar_torch(g_eff + u @ lam @ v.T, steps=ns_steps)
                    else:
                        polar = ns5_polar_torch(g_eff, steps=ns_steps)

                    rms_scale = math.sqrt(float(d_out) / float(d_in))
                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(polar.to(p.dtype), alpha=-lr * rms_scale)
                else:
                    # 1D fallback (e.g. TinyLoRA scalar vector v) using Adam-style update.
                    state = self.state[p]
                    step_n = int(state.get("step", 0)) + 1
                    state["step"] = step_n
                    exp_avg = state.get("exp_avg")
                    exp_avg_sq = state.get("exp_avg_sq")
                    if exp_avg is None or exp_avg_sq is None:
                        exp_avg = torch.zeros_like(grad)
                        exp_avg_sq = torch.zeros_like(grad)
                        state["exp_avg"] = exp_avg
                        state["exp_avg_sq"] = exp_avg_sq
                    exp_avg.mul_(0.9).add_(grad, alpha=0.1)
                    exp_avg_sq.mul_(0.999).addcmul_(grad, grad, value=0.001)
                    m_hat = exp_avg / (1.0 - 0.9**step_n)
                    v_hat = exp_avg_sq / (1.0 - 0.999**step_n)
                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    update = m_hat / (v_hat.sqrt() + eps)
                    p.add_(update.to(p.dtype), alpha=-lr)

        return loss


def build_manifold_optimizer(
    named_params: Iterable[tuple[str, torch.nn.Parameter]],
    *,
    optimizer_type: str = "adam",
    lr: float = 1e-3,
    weight_decay: float = 0.0,
    protected_subspaces: dict[int, tuple[torch.Tensor, torch.Tensor]] | None = None,
) -> Optimizer:
    """Construct `adam`, `muon_ogd`, `manifold_lora` (Stiefel `lora_B` + `MuonOGD`), or `soap`."""
    named_list = [(name, p) for name, p in named_params if p.requires_grad]
    params_only = [p for _, p in named_list]

    if optimizer_type == "adam":
        return torch.optim.Adam(params_only, lr=lr)
    if optimizer_type == "soap":
        from durer.train.sleep_torch import SOAPOptimizer

        return SOAPOptimizer(params_only, lr=lr, weight_decay=weight_decay)
    if optimizer_type == "muon_ogd":
        return MuonOGD(
            params_only,
            lr=lr,
            weight_decay=weight_decay,
            stiefel=False,
            protected_subspaces=protected_subspaces,
        )
    if optimizer_type == "manifold_lora":
        stiefel_params: list[torch.nn.Parameter] = []
        other_params: list[torch.nn.Parameter] = []
        for name, p in named_list:
            if "lora_B" in name and p.ndim == 2 and p.shape[0] >= p.shape[1]:
                stiefel_params.append(p)
            else:
                other_params.append(p)
        groups: list[dict[str, Any]] = []
        if stiefel_params:
            groups.append({"params": stiefel_params, "stiefel": True})
        if other_params:
            groups.append({"params": other_params, "stiefel": False})
        if not groups:
            groups.append({"params": [], "stiefel": False})
        return MuonOGD(
            groups,
            lr=lr,
            weight_decay=weight_decay,
            protected_subspaces=protected_subspaces,
        )
    raise ValueError(f"Unsupported optimizer_type: {optimizer_type!r}")
