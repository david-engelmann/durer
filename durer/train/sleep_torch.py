"""Timescale 4 (`τ₄`) SOAP Kronecker-eigenbasis sleep consolidation and ADR-0005 routing."""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from typing import Any

import torch
import torch.nn.functional as F

from durer import _native


def evaluate_sleep_trigger(
    *,
    protected_rank: int,
    total_ffn_dim: int,
    wise_shards_used: int = 0,
    max_wise_shards: int = 6,
    steps_since_sleep: int = 0,
    max_cycle_steps: int = 200,
    deflation_threshold: float = 0.60,
) -> dict[str, Any]:
    """Evaluate `τ₄` sleep consolidation trigger via compiled Rust `durer._native`."""
    raw = _native.evaluate_sleep_trigger_json(
        int(protected_rank),
        int(total_ffn_dim),
        int(wise_shards_used),
        int(max_wise_shards),
        int(steps_since_sleep),
        int(max_cycle_steps),
        float(deflation_threshold),
    )
    return json.loads(raw)


def route_memory_payload(payload_kind: str) -> dict[str, Any]:
    """Enforce `ADR-0005` retrieval split via compiled Rust `durer._native`."""
    raw = _native.route_memory_payload_json(str(payload_kind))
    return json.loads(raw)


def compute_ipo_preference_loss(
    *,
    logp_win: float,
    logp_lose: float,
    ref_logp_win: float,
    ref_logp_lose: float,
    beta: float = 0.1,
) -> dict[str, Any]:
    """Compute IPO pairwise preference loss via compiled Rust `durer._native`."""
    raw = _native.compute_ipo_preference_loss_json(
        float(logp_win),
        float(logp_lose),
        float(ref_logp_win),
        float(ref_logp_lose),
        float(beta),
    )
    return json.loads(raw)


def _refresh_qr_eigenbasis(acc: torch.Tensor, prev_q: torch.Tensor) -> torch.Tensor:
    """One subspace-iteration QR refresh step (`SOAP`, arXiv:2409.11321) in float32."""
    sym = 0.5 * (acc + acc.T)
    prod = sym @ prev_q
    q_new, _ = torch.linalg.qr(prod.float())
    return q_new.to(dtype=acc.dtype)


class SOAPOptimizer(torch.optim.Optimizer):
    """Shampoo with Adam in the Preconditioner's Eigenbasis (`SOAP`, arXiv:2409.11321).

    Maintains Kronecker second-moment accumulators `(L_t, R_t)` for 2D weight matrices,
    refreshes eigenbases via subspace QR iteration every `precondition_frequency` steps,
    and runs bias-corrected AdamW in the whitened eigenbasis `Q_L^T G_t Q_R`. Non-2D
    parameters (biases, norms) use decoupled AdamW on parameter coordinates.
    """

    def __init__(
        self,
        params: Any,
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.95, 0.999),
        shampoo_beta: float = 0.95,
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        precondition_frequency: int = 10,
    ) -> None:
        if lr <= 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if precondition_frequency <= 0:
            raise ValueError("precondition_frequency must be positive")
        defaults = {
            "lr": float(lr),
            "betas": betas,
            "shampoo_beta": float(shampoo_beta),
            "eps": float(eps),
            "weight_decay": float(weight_decay),
            "precondition_frequency": int(precondition_frequency),
        }
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure: Callable[[], torch.Tensor] | None = None) -> torch.Tensor | None:
        """Perform one SOAP optimization step across all parameter groups."""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            shampoo_beta = group["shampoo_beta"]
            eps = group["eps"]
            wd = group["weight_decay"]
            freq = group["precondition_frequency"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad.detach()
                state = self.state[p]

                if p.ndim == 2:
                    m, n = grad.shape
                    if not state:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(grad)
                        state["exp_avg_sq"] = torch.zeros_like(grad)
                        state["L"] = eps * torch.eye(m, dtype=grad.dtype, device=grad.device)
                        state["R"] = eps * torch.eye(n, dtype=grad.dtype, device=grad.device)
                        state["Q_L"] = torch.eye(m, dtype=grad.dtype, device=grad.device)
                        state["Q_R"] = torch.eye(n, dtype=grad.dtype, device=grad.device)

                    state["step"] += 1
                    step_idx = state["step"]
                    L = state["L"]
                    R = state["R"]
                    L.mul_(shampoo_beta).add_(grad @ grad.T, alpha=1.0 - shampoo_beta)
                    R.mul_(shampoo_beta).add_(grad.T @ grad, alpha=1.0 - shampoo_beta)

                    if step_idx == 1 or step_idx % freq == 0:
                        state["Q_L"] = _refresh_qr_eigenbasis(L, state["Q_L"])
                        state["Q_R"] = _refresh_qr_eigenbasis(R, state["Q_R"])

                    Q_L = state["Q_L"]
                    Q_R = state["Q_R"]
                    grad_rot = Q_L.T @ grad @ Q_R

                    exp_avg = state["exp_avg"]
                    exp_avg_sq = state["exp_avg_sq"]
                    exp_avg.mul_(beta1).add_(grad_rot, alpha=1.0 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(grad_rot, grad_rot, value=1.0 - beta2)

                    bc1 = 1.0 - beta1**step_idx
                    bc2 = 1.0 - beta2**step_idx
                    step_size = lr * math.sqrt(bc2) / bc1
                    denom = exp_avg_sq.sqrt().add_(eps * math.sqrt(bc2))
                    upd_rot = exp_avg / denom
                    upd = Q_L @ upd_rot @ Q_R.T

                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(upd, alpha=-step_size)
                else:
                    if not state:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(grad)
                        state["exp_avg_sq"] = torch.zeros_like(grad)
                    state["step"] += 1
                    step_idx = state["step"]
                    exp_avg = state["exp_avg"]
                    exp_avg_sq = state["exp_avg_sq"]
                    exp_avg.mul_(beta1).add_(grad, alpha=1.0 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
                    bc1 = 1.0 - beta1**step_idx
                    bc2 = 1.0 - beta2**step_idx
                    step_size = lr * math.sqrt(bc2) / bc1
                    denom = exp_avg_sq.sqrt().add_(eps * math.sqrt(bc2))
                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.addcdiv_(exp_avg, denom, value=-step_size)

        return loss


def run_prompt_pursuit_step(
    student_logits_fn: Callable[[], torch.Tensor],
    teacher_logits: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    *,
    kl_budget: float = 0.003362,
) -> dict[str, float | bool]:
    """Execute one Prompt Pursuit forward-KL distillation step (`D_KL(P_teacher || P_student)`)."""
    teacher_probs = F.softmax(teacher_logits.detach().float(), dim=-1)
    optimizer.zero_grad(set_to_none=True)

    student_logits = student_logits_fn().float()
    student_log_probs = F.log_softmax(student_logits, dim=-1)
    loss = F.kl_div(student_log_probs, teacher_probs, reduction="batchmean")
    kl_before = float(loss.detach().item())
    loss.backward()
    optimizer.step()

    with torch.no_grad():
        after_log_probs = F.log_softmax(student_logits_fn().float(), dim=-1)
        kl_after = float(
            F.kl_div(after_log_probs, teacher_probs, reduction="batchmean").detach().item()
        )

    return {
        "kl_before": kl_before,
        "kl_after": kl_after,
        "within_kl_budget": kl_after <= float(kl_budget),
    }
