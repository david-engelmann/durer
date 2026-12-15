"""PyTorch tests for v0.9.0 SOAP Kronecker-eigenbasis optimizer and Prompt Pursuit."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from durer.train.sleep_torch import (  # noqa: E402
    SOAPOptimizer,
    compute_ipo_preference_loss,
    evaluate_sleep_trigger,
    route_memory_payload,
    run_prompt_pursuit_step,
)


def test_soap_optimizer_optimizes_2d_and_1d_parameters() -> None:
    torch.manual_seed(7)
    x = torch.randn(32, 8)
    true_w = torch.randn(8, 4)
    y = x @ true_w + 0.25

    layer = torch.nn.Linear(8, 4)
    opt = SOAPOptimizer(
        layer.parameters(),
        lr=5e-2,
        weight_decay=1e-4,
        precondition_frequency=3,
    )

    init_loss = float(torch.nn.functional.mse_loss(layer(x), y).item())
    for _ in range(45):
        opt.zero_grad(set_to_none=True)
        loss = torch.nn.functional.mse_loss(layer(x), y)
        loss.backward()
        opt.step()

    final_loss = float(torch.nn.functional.mse_loss(layer(x), y).item())
    assert final_loss < init_loss * 0.10
    assert torch.isfinite(layer.weight).all()
    assert torch.isfinite(layer.bias).all()


def test_prompt_pursuit_step_reduces_kl_under_soap() -> None:
    torch.manual_seed(11)
    student = torch.nn.Linear(6, 5, bias=False)
    prompts = torch.randn(16, 6)
    with torch.no_grad():
        teacher_logits = prompts @ torch.randn(6, 5)

    opt = SOAPOptimizer(student.parameters(), lr=5e-2, precondition_frequency=2)
    stats = run_prompt_pursuit_step(lambda: student(prompts), teacher_logits, opt, kl_budget=5.0)
    assert stats["kl_after"] < stats["kl_before"]
    assert stats["within_kl_budget"] is True

    # Confirm Rust-backed helpers exported by sleep_torch roundtrip cleanly too.
    assert route_memory_payload("biographical")["route"] == "cas_retrieval"
    sleep_stat = evaluate_sleep_trigger(protected_rank=10, total_ffn_dim=100)
    assert sleep_stat["should_trigger_sleep"] is False
    assert compute_ipo_preference_loss(
        logp_win=-1.0,
        logp_lose=-6.0,
        ref_logp_win=-2.0,
        ref_logp_lose=-2.0,
        beta=0.1,
    )["loss"] == pytest.approx(0.0, abs=1e-12)


def test_build_manifold_optimizer_supports_soap() -> None:
    from durer.train.manifold_torch import build_manifold_optimizer

    lin = torch.nn.Linear(4, 3)
    opt = build_manifold_optimizer(lin.named_parameters(), optimizer_type="soap", lr=1e-2)
    assert isinstance(opt, SOAPOptimizer)
