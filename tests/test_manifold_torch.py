"""Tests for PyTorch `ns5_polar_torch`, `MuonOGD`, and Stiefel `ManifoldLoRA` (`PR-026`)."""

from __future__ import annotations

import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from durer.train.manifold_torch import (  # noqa: E402
    MuonOGD,
    build_manifold_optimizer,
    ns5_polar_torch,
)


def _np_ns5_polar(grad: np.ndarray, steps: int = 5) -> np.ndarray:
    x = np.asarray(grad, dtype=np.float32).copy()
    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.T
    norm = float(np.linalg.norm(x))
    if norm == 0.0:
        return grad.copy()
    x = x / norm
    for _ in range(steps):
        gram = x @ x.T
        x = (3.4445 * x) - (4.7750 * (gram @ x)) + (2.0315 * (gram @ gram @ x))
    return (x.T if transposed else x).astype(grad.dtype, copy=False)


def test_ns5_polar_torch_matches_numpy_reference() -> None:
    rng = np.random.default_rng(7)
    for shape in ((12, 24), (24, 12)):
        arr = rng.normal(size=shape).astype(np.float32)
        np_out = _np_ns5_polar(arr)
        th_out = ns5_polar_torch(torch.from_numpy(arr)).cpu().numpy()
        assert np.max(np.abs(np_out - th_out)) < 1e-4

    zeros = torch.zeros((8, 8), dtype=torch.float32)
    assert float(torch.linalg.norm(ns5_polar_torch(zeros)).item()) == 0.0


def test_muon_ogd_spectral_bound_and_subspace_protection() -> None:
    torch.manual_seed(0)
    d_out, d_in, k = 16, 32, 4
    q_u, _ = torch.linalg.qr(torch.randn(d_out, k))
    q_v, _ = torch.linalg.qr(torch.randn(d_in, k))

    # Gradient aligned heavily inside the protected (U, V) subspace + small orthogonal signal.
    g_base = q_u @ q_v.T + 0.1 * torch.randn(d_out, d_in)
    lr = 1e-2

    w_free = torch.nn.Parameter(torch.zeros((d_out, d_in), dtype=torch.float32))
    opt_free = MuonOGD([w_free], lr=lr, momentum=0.0, nesterov=False, dual_steps=5, dual_lr=0.8)
    w_free.grad = g_base.clone()
    opt_free.step()
    delta_free = w_free.detach()
    leak_free = float(torch.linalg.norm(q_u.T @ delta_free @ q_v).item())

    w_prot = torch.nn.Parameter(torch.zeros((d_out, d_in), dtype=torch.float32))
    opt_prot = MuonOGD(
        [w_prot],
        lr=lr,
        momentum=0.0,
        nesterov=False,
        dual_steps=20,
        dual_lr=1.0,
        protected_subspaces={id(w_prot): (q_u, q_v)},
    )
    w_prot.grad = g_base.clone()
    opt_prot.step()
    delta_prot = w_prot.detach()
    leak_prot = float(torch.linalg.norm(q_u.T @ delta_prot @ q_v).item())

    spec_norm = float(torch.linalg.svdvals(delta_prot)[0].item())
    assert spec_norm <= lr * math.sqrt(d_out / d_in) * 1.15
    assert leak_prot * 5.0 < leak_free
    assert "dual_lambda" in opt_prot.state[w_prot]


def test_stiefel_landing_reduces_orthogonality_error_and_handles_zero_init() -> None:
    torch.manual_seed(1)
    # Perturbed (32, 4) Stiefel factor converges toward B^T B = I_4 without SVD retractions.
    b_init, _ = torch.linalg.qr(torch.randn(32, 4))
    b_param = torch.nn.Parameter((b_init + 0.25 * torch.randn(32, 4)).contiguous())
    eye4 = torch.eye(4)
    err_before = float(torch.linalg.norm(b_param.detach().T @ b_param.detach() - eye4).item())

    opt = MuonOGD([b_param], lr=0.1, stiefel=True, stiefel_gamma=1.0 / 3.0)
    for _ in range(12):
        opt.zero_grad()
        loss = 0.05 * (b_param.sum())
        loss.backward()
        opt.step()

    err_after = float(torch.linalg.norm(b_param.detach().T @ b_param.detach() - eye4).item())
    assert math.isfinite(err_after)
    assert err_after < err_before * 0.5

    # LoRA initializes B=0; ensure Stiefel step remains finite from exact zero.
    b_zero = torch.nn.Parameter(torch.zeros(16, 4))
    opt_z = MuonOGD([b_zero], lr=0.05, stiefel=True)
    b_zero.grad = torch.ones_like(b_zero)
    opt_z.step()
    assert torch.all(torch.isfinite(b_zero))
    assert float(torch.linalg.norm(b_zero).item()) > 0.0


def test_build_manifold_optimizer_routes_lora_b_to_stiefel() -> None:
    torch.manual_seed(2)
    lora_a = torch.nn.Parameter(torch.randn(4, 16) * 0.02)
    lora_b = torch.nn.Parameter(torch.zeros(16, 4))
    tiny_v = torch.nn.Parameter(torch.zeros(8))

    opt = build_manifold_optimizer(
        [
            ("model.layers.0.lora_A.default.weight", lora_a),
            ("model.layers.0.lora_B.default.weight", lora_b),
            ("tinylora.v", tiny_v),
        ],
        optimizer_type="manifold_lora",
        lr=1e-2,
    )
    assert isinstance(opt, MuonOGD)
    assert len(opt.param_groups) == 2
    assert opt.param_groups[0]["stiefel"] is True
    assert opt.param_groups[0]["params"] == [lora_b]
    assert opt.param_groups[1]["stiefel"] is False

    x = torch.randn(6, 16)
    for _ in range(2):
        opt.zero_grad()
        y = x @ lora_a.T @ lora_b.T
        loss = (y**2).mean() + (tiny_v**2).sum()
        loss.backward()
        opt.step()

    assert torch.all(torch.isfinite(lora_a))
    assert torch.all(torch.isfinite(lora_b))
    assert torch.all(torch.isfinite(tiny_v))

    with pytest.raises(ValueError, match="Unsupported optimizer_type"):
        build_manifold_optimizer([], optimizer_type="bogus")
