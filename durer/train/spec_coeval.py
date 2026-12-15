"""Tau-5 speculative decoding governor and EAGLE-3.1 Training-Time Test (TTT) co-evolution."""

from __future__ import annotations

import json
from typing import Any

from durer import _native


def evaluate_speculative_governor(
    model_id: str,
    *,
    active_batch_size: int,
    acceptance_rate: float,
    min_acceptance_rate: float = 0.25,
) -> dict[str, Any]:
    """Evaluate tau_5 speculative draft depth and batch-32 shutoff via Rust `_native`."""
    return dict(
        json.loads(
            _native.evaluate_speculative_governor_json(
                model_id,
                int(active_batch_size),
                float(acceptance_rate),
                float(min_acceptance_rate),
            )
        )
    )


def build_eagle31_draft_head(hidden_size: int, vocab_size: int) -> Any:
    """Construct a multi-layer-fusing `EAGLE-3.1` speculative draft head in PyTorch."""
    import torch
    import torch.nn as nn

    class Eagle31DraftHead(nn.Module):
        """Fuses `(h_low, h_mid, h_high)` features and predicts next-token logits under TTT."""

        def __init__(self, d_model: int, n_vocab: int) -> None:
            super().__init__()
            self.fuse_norm = nn.LayerNorm(d_model * 3)
            self.fuse_proj = nn.Linear(d_model * 3, d_model, bias=False)
            self.token_embed = nn.Embedding(n_vocab, d_model)
            self.step_proj = nn.Linear(d_model * 2, d_model, bias=False)
            self.out_norm = nn.LayerNorm(d_model)
            self.lm_head = nn.Linear(d_model, n_vocab, bias=False)

        def forward(
            self,
            h_low: torch.Tensor,
            h_mid: torch.Tensor,
            h_high: torch.Tensor,
            prev_tokens: torch.Tensor,
        ) -> torch.Tensor:
            fused = self.fuse_proj(self.fuse_norm(torch.cat([h_low, h_mid, h_high], dim=-1)))
            tok_emb = self.token_embed(prev_tokens)
            state = self.step_proj(torch.cat([fused, tok_emb], dim=-1))
            return self.lm_head(self.out_norm(state))

    return Eagle31DraftHead(hidden_size, vocab_size)


def run_eagle31_ttt_coevolution_step(
    draft_head: Any,
    *,
    h_low: Any,
    h_mid: Any,
    h_high: Any,
    target_probs: Any,
    seed_tokens: Any,
    steps: int = 8,
    ttt_horizon: int = 2,
    lr: float = 1e-2,
) -> dict[str, float]:
    """Run multi-step self-fed TTT cross-entropy alignment for an `EAGLE-3.1` drafter."""
    import torch
    import torch.nn.functional as F

    if steps <= 0 or ttt_horizon <= 0:
        raise ValueError("steps and ttt_horizon must be >= 1")

    opt = torch.optim.AdamW(draft_head.parameters(), lr=lr)
    initial_loss: float | None = None
    final_loss = 0.0
    final_accept = 0.0

    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        total_loss = torch.zeros((), dtype=h_low.dtype, device=h_low.device)
        cur_tokens = seed_tokens
        agrees: list[float] = []

        for hop in range(ttt_horizon):
            logits = draft_head(h_low, h_mid, h_high, cur_tokens)
            logp = F.log_softmax(logits, dim=-1)
            probs_t = target_probs[:, hop]
            hop_loss = -(probs_t * logp).sum(dim=-1).mean()
            total_loss = total_loss + hop_loss / float(ttt_horizon)
            cur_tokens = logits.detach().argmax(dim=-1)
            target_top = probs_t.argmax(dim=-1)
            agrees.append(float((cur_tokens == target_top).float().mean().item()))

        total_loss.backward()
        opt.step()
        loss_val = float(total_loss.detach().item())
        if initial_loss is None:
            initial_loss = loss_val
        final_loss = loss_val
        final_accept = sum(agrees) / float(len(agrees))

    return {
        "steps": float(steps),
        "ttt_horizon": float(ttt_horizon),
        "initial_loss": float(initial_loss if initial_loss is not None else 0.0),
        "final_loss": final_loss,
        "estimated_acceptance_rate": final_accept,
    }
