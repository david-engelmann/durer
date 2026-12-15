"""PyTorch tests for EAGLE-3.1 Training-Time Test (TTT) draft co-evolution (`PR-037`)."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from durer.train.spec_coeval import (  # noqa: E402
    build_eagle31_draft_head,
    run_eagle31_ttt_coevolution_step,
)


def test_eagle31_ttt_coevolution_reduces_cross_entropy_loss() -> None:
    torch.manual_seed(0)
    batch_size = 4
    d_model = 16
    vocab_size = 12
    horizon = 2

    head = build_eagle31_draft_head(d_model, vocab_size)
    h_low = torch.randn(batch_size, d_model)
    h_mid = torch.randn(batch_size, d_model)
    h_high = torch.randn(batch_size, d_model)
    seed_tokens = torch.randint(0, vocab_size, (batch_size,))
    target_probs = torch.softmax(torch.randn(batch_size, horizon, vocab_size), dim=-1)

    metrics = run_eagle31_ttt_coevolution_step(
        head,
        h_low=h_low,
        h_mid=h_mid,
        h_high=h_high,
        target_probs=target_probs,
        seed_tokens=seed_tokens,
        steps=10,
        ttt_horizon=horizon,
        lr=2e-2,
    )
    assert metrics["final_loss"] < metrics["initial_loss"]
    assert 0.0 <= metrics["estimated_acceptance_rate"] <= 1.0
