"""Phase 3 verification: TinyLoRA/SVF routing, FP32 side-branch vs BF16, Muon-OGD, Stiefel."""

from __future__ import annotations

import numpy as np
import pytest

from durer.meta_learn import muon_ogd_step, ns5_polar, stiefel_landing_step
from durer.substrates import (
    EvoEditFP32Branch,
    SubstrateRoutingError,
    SVFAdapter,
    TinyLoRAAdapter,
    simulate_bf16_inplace_merge,
    validate_tinylora_regime,
)


# TST-016: TinyLoRA payload scaling & verifiable-RL routing guard
def test_tinylora_payload_and_rl_only_routing_guard() -> None:
    rng = np.random.default_rng(11)
    w = rng.standard_normal((32, 32)).astype(np.float32)

    tiny_1 = TinyLoRAAdapter.from_weight(w, rank=8, u_dim=1, seed=123)
    tiny_13 = TinyLoRAAdapter.from_weight(w, rank=8, u_dim=13, seed=123)
    assert tiny_1.payload_bytes_bf16() == 2
    assert tiny_13.payload_bytes_bf16() == 26

    v = np.linspace(-0.05, 0.05, 13, dtype=np.float32)
    delta_a = tiny_13.materialize_delta(v)
    delta_b = TinyLoRAAdapter.from_weight(w, rank=8, u_dim=13, seed=123).materialize_delta(v)
    assert np.allclose(delta_a, delta_b)

    for forbidden in ("sft", "noisy_open_reward", "unverified_preference"):
        with pytest.raises(SubstrateRoutingError):
            validate_tinylora_regime(forbidden)
        with pytest.raises(SubstrateRoutingError):
            TinyLoRAAdapter.from_weight(w, regime=forbidden)
        with pytest.raises(SubstrateRoutingError):
            tiny_13.materialize_delta(v, regime=forbidden)

    svf = SVFAdapter.from_weight(w)
    z = np.ones_like(svf.s) * 1.1
    svf_delta = svf.materialize_delta(z)
    assert np.allclose((w + svf_delta), w * 1.1, atol=1e-4)


# TST-017: FP32 side-branch null-space non-interference vs BF16 leakage
def test_evoedit_fp32_side_branch_beats_bf16_inplace_merge() -> None:
    rng = np.random.default_rng(2026)
    d_out, d_in = 32, 96
    w_base = rng.standard_normal((d_out, d_in)).astype(np.float32)
    k_anchor = rng.standard_normal((d_in, 8)).astype(np.float32)

    branch = EvoEditFP32Branch(w_base, k_anchor, sleep_deflation_threshold=0.60)
    assert branch.protected_dims >= 8

    # Apply 20 sequential rank-2 surgical edits in FP32 side-branch.
    for _ in range(20):
        k_t = rng.standard_normal((d_in, 2)).astype(np.float32)
        v_t = rng.standard_normal((d_out, 2)).astype(np.float32) * 0.25
        stats = branch.apply_surgical_edit(k_t, v_t)

    anchor_base = w_base @ k_anchor
    anchor_fp32 = branch.effective_weight() @ k_anchor
    fp32_err = float(np.linalg.norm(anchor_fp32 - anchor_base, ord="fro"))
    assert fp32_err < 1e-4, f"FP32 anchor drift too high: {fp32_err}"

    # Emulate prohibited BF16 in-place merge and verify massive null-space leakage.
    bf16_delta = simulate_bf16_inplace_merge(w_base, branch.delta_fp32)
    anchor_bf16 = ((w_base + bf16_delta) @ k_anchor) - anchor_base
    bf16_err = float(np.linalg.norm(anchor_bf16, ord="fro"))
    assert bf16_err > 100.0 * max(fp32_err, 1e-7)

    # Continuing edits until >=60% deflation triggers sleep consolidation flag.
    while not branch.needs_sleep_consolidation:
        k_t = rng.standard_normal((d_in, 8)).astype(np.float32)
        v_t = rng.standard_normal((d_out, 8)).astype(np.float32) * 0.1
        stats = branch.apply_surgical_edit(k_t, v_t)
    assert stats.deflation_ratio >= 0.60
    assert stats.needs_sleep_consolidation is True


# TST-018: Muon-OGD orthogonal spectral descent & Stiefel landing convergence
def test_ns5_muon_ogd_and_stiefel_landing_convergence() -> None:
    rng = np.random.default_rng(99)
    m = rng.standard_normal((24, 16)).astype(np.float32)
    polar = ns5_polar(m, steps=5)
    svals = np.linalg.svd(polar.astype(np.float64), compute_uv=False)
    assert np.all(svals > 0.65) and np.all(svals < 1.25)

    # Muon-OGD suppresses U^T Delta V on protected subspace while bounding spectral norm.
    w = rng.standard_normal((24, 16)).astype(np.float32)
    g = rng.standard_normal((24, 16)).astype(np.float32)
    u_prot, _ = np.linalg.qr(rng.standard_normal((24, 4)))
    v_prot, _ = np.linalg.qr(rng.standard_normal((16, 4)))

    _, delta_unconstrained, _ = muon_ogd_step(w, g, u_prot, v_prot, eta=0.01, dual_steps=0)
    _, delta_ogd, _ = muon_ogd_step(w, g, u_prot, v_prot, eta=0.01, dual_steps=30, dual_lr=1.5)
    leak_unconstrained = float(
        np.linalg.norm(u_prot.T @ delta_unconstrained.astype(np.float64) @ v_prot, ord="fro")
    )
    leak_ogd = float(np.linalg.norm(u_prot.T @ delta_ogd.astype(np.float64) @ v_prot, ord="fro"))
    assert leak_ogd < 0.25 * leak_unconstrained
    spec_norm = float(np.linalg.norm(delta_ogd.astype(np.float64), ord=2))
    assert spec_norm <= 0.01 * np.sqrt(24.0 / 16.0) * 1.25

    # Stiefel landing converges Q-linearly onto B^T B = I_r.
    b = (rng.standard_normal((32, 6)) * 0.5).astype(np.float32)
    grad_b = np.zeros_like(b)
    for _ in range(120):
        b = stiefel_landing_step(b, grad_b, eta=0.2, gamma=1.0 / 3.0)
    orth_err = float(np.linalg.norm(b.T @ b - np.eye(6), ord="fro"))
    assert orth_err < 1e-5
