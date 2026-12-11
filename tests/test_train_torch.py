"""CPU unit tests for `durer.train.tinylora_torch` (skipped automatically if torch missing)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn  # noqa: E402

from durer.substrates.tinylora_svf import TinyLoRAAdapter  # noqa: E402
from durer.train.device import pick_device_and_dtype, sync_and_free  # noqa: E402
from durer.train.tinylora_torch import TinyLoRAModel  # noqa: E402


class _TinyBlock(nn.Module):
    def __init__(self, in_features: int = 32, out_features: int = 48) -> None:
        super().__init__()
        self.proj_stack = nn.Module()
        self.proj_stack.q_proj = nn.Linear(in_features, out_features, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj_stack.q_proj(x)


def test_tinylora_torch_matches_numpy_and_roundtrips(tmp_path: Path) -> None:
    torch.manual_seed(42)
    u = 13
    rank = 8
    seed = 7
    block = _TinyBlock(in_features=32, out_features=48)
    w_orig = block.proj_stack.q_proj.weight.detach().clone()
    b_orig = block.proj_stack.q_proj.bias.detach().clone()

    x = torch.randn(4, 5, 32, dtype=torch.float32)
    with torch.no_grad():
        base_out = block(x)

    cache_dir = tmp_path / "svd_cache"
    adapter = TinyLoRAModel.attach(
        block,
        u=u,
        rank=rank,
        seed=seed,
        targets=("q_proj",),
        svd_cache_dir=cache_dir,
        model_id="unit/tiny-block",
    )

    trainable = sum(p.numel() for p in block.parameters() if p.requires_grad)
    assert trainable == u

    # Zero-initialized v leaves forward output identical to the base layer.
    with torch.no_grad():
        zero_out = block(x)
    assert torch.allclose(zero_out, base_out, atol=1e-6)

    mod = adapter.modules["proj_stack.q_proj"]
    expected_proj0 = (
        np.random.default_rng(seed + 0).standard_normal((u, rank, rank)) / np.sqrt(rank)
    ).astype(np.float32)
    assert np.allclose(mod.proj.detach().cpu().numpy(), expected_proj0, atol=1e-6)

    # Set random v and verify delta_weight matches the NumPy reference formula.
    rng = np.random.default_rng(123)
    v_np = rng.normal(scale=0.1, size=(u,)).astype(np.float32)
    with torch.no_grad():
        adapter.v.copy_(torch.from_numpy(v_np))

    us_np = mod.us.detach().cpu().numpy()
    vt_np = mod.vt.detach().cpu().numpy()
    np_ref = TinyLoRAAdapter(
        u_dim=u,
        rank=rank,
        u_r=us_np,
        s_r=np.ones(rank, dtype=np.float32),
        vt_r=vt_np,
        projections=mod.proj.detach().cpu().numpy(),
    )
    expected_delta = np_ref.materialize_delta(v_np)
    actual_delta = mod.delta_weight().detach().cpu().numpy()
    assert np.allclose(actual_delta, expected_delta, atol=1e-4)

    # Forward output with v != 0 equals x @ (W + delta).T + b.
    w_eff = w_orig + torch.from_numpy(actual_delta)
    expected_y = x @ w_eff.t() + b_orig
    with torch.no_grad():
        actual_y = block(x)
    assert torch.allclose(actual_y, expected_y, atol=1e-4)

    # Save & load round-trip reproduces identical outputs and v vector.
    save_dir = tmp_path / "saved_adapter"
    adapter.save(save_dir)

    block2 = _TinyBlock(in_features=32, out_features=48)
    with torch.no_grad():
        block2.proj_stack.q_proj.weight.copy_(w_orig)
        block2.proj_stack.q_proj.bias.copy_(b_orig)
    reloaded = TinyLoRAModel.load(block2, save_dir, svd_cache_dir=cache_dir)
    assert torch.allclose(reloaded.v.detach().cpu(), adapter.v.detach().cpu(), atol=1e-7)
    with torch.no_grad():
        assert torch.allclose(block2(x), actual_y, atol=1e-6)


def test_pick_device_and_sync_and_free() -> None:
    dev, dtype = pick_device_and_dtype()
    assert isinstance(dev, torch.device)
    assert isinstance(dtype, torch.dtype)
    assert dev.type in {"cuda", "mps", "cpu"}
    sync_and_free(torch.device("cpu"))
