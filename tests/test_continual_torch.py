"""Tests for PyTorch `CoDe-LoRA` continual merge and `EvoEditFP32SideBranch` (`PR-027`)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from durer.loop import LoopLedger, run_loop


def _write_peft_dir(path: Path, seed: int, *, rank: int = 4, alpha: int = 8) -> None:
    safetensors_np = pytest.importorskip("safetensors.numpy")
    rng = np.random.default_rng(seed)
    path.mkdir(parents=True, exist_ok=True)
    (path / "adapter_config.json").write_text(
        json.dumps({"r": rank, "lora_alpha": alpha, "peft_type": "LORA"}),
        encoding="utf-8",
    )
    tensors = {
        "base_model.model.layers.0.self_attn.q_proj.lora_A.weight": (
            rng.standard_normal((rank, 32)) * 0.05
        ).astype(np.float32),
        "base_model.model.layers.0.self_attn.q_proj.lora_B.weight": (
            rng.standard_normal((24, rank)) * 0.05
        ).astype(np.float32),
        "base_model.model.layers.0.mlp.down_proj.lora_A.weight": (
            rng.standard_normal((rank, 64)) * 0.05
        ).astype(np.float32),
        "base_model.model.layers.0.mlp.down_proj.lora_B.weight": (
            rng.standard_normal((32, rank)) * 0.05
        ).astype(np.float32),
    }
    safetensors_np.save_file(tensors, str(path / "adapter_model.safetensors"))


def test_codelora_merge_peft_adapters_respects_harmonic_norm_bound(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    safetensors_np = pytest.importorskip("safetensors.numpy")
    from durer.train.continual_torch import codelora_merge_peft_adapters

    a0 = tmp_path / "r1"
    a1 = tmp_path / "r2"
    a2 = tmp_path / "r3"
    m12 = tmp_path / "m12"
    m123 = tmp_path / "m123"

    _write_peft_dir(a0, seed=10, rank=4, alpha=8)
    _write_peft_dir(a1, seed=20, rank=4, alpha=8)
    _write_peft_dir(a2, seed=30, rank=4, alpha=8)

    rep2 = codelora_merge_peft_adapters(a0, a1, m12, round_index=2)
    assert rep2["norm_bound_satisfied"] is True
    assert rep2["merged_frob_sq"] <= max(rep2["prev_frob_sq"], rep2["new_frob_sq"]) + 1e-5
    assert (m12 / "adapter_config.json").is_file()
    assert (m12 / "codelora_merge_report.json").is_file()

    rep3 = codelora_merge_peft_adapters(m12, a2, m123, round_index=3)
    assert rep3["norm_bound_satisfied"] is True
    assert rep3["merged_frob_sq"] <= max(rep3["prev_frob_sq"], rep3["new_frob_sq"]) + 1e-5

    merged = safetensors_np.load_file(str(m123 / "adapter_model.safetensors"))
    assert merged["base_model.model.layers.0.self_attn.q_proj.lora_A.weight"].shape == (4, 32)
    assert merged["base_model.model.layers.0.self_attn.q_proj.lora_B.weight"].shape == (24, 4)
    for arr in merged.values():
        assert np.all(np.isfinite(arr))


def test_evoedit_fp32_side_branch_beats_bf16_inplace_merge() -> None:
    torch = pytest.importorskip("torch")
    from durer.train.continual_torch import EvoEditFP32SideBranch

    torch.manual_seed(42)
    d_out, d_in = 128, 256
    base_linear = torch.nn.Linear(d_in, d_out, bias=False).to(torch.bfloat16)
    branch = EvoEditFP32SideBranch(base_linear)

    anchor_keys = torch.randn(d_in, 24, dtype=torch.bfloat16)
    k_rank = branch.fit_anchor_subspace(anchor_keys, energy_coverage=1.0, tol=1e-4)
    assert k_rank == 24

    with torch.no_grad():
        anchor_base = base_linear(anchor_keys.T).to(torch.float32)

    # Apply 3 surgical edits.
    for _step in range(3):
        edit_k = torch.randn(d_in, 2, dtype=torch.float32)
        target_v = torch.randn(d_out, 2, dtype=torch.float32) * 0.2
        stats = branch.apply_surgical_edit(edit_k, target_v, gamma_reg=1e-4)
        assert stats["post_edit_residual_fro"] < 1e-2

    with torch.no_grad():
        anchor_fp32 = branch(anchor_keys.T).to(torch.float32)
    fp32_rel_err = float(
        torch.linalg.norm(anchor_fp32 - anchor_base)
        / max(float(torch.linalg.norm(anchor_base)), 1e-12)
    )
    assert fp32_rel_err < 1e-5

    # Contrast with prohibited BF16 in-place merge: massive quantization null-space leakage.
    w_bf16_merged = (base_linear.weight.detach().to(torch.float32) + branch.delta_fp32).to(
        torch.bfloat16
    )
    anchor_bf16 = (anchor_keys.T @ w_bf16_merged.T).to(torch.float32)
    bf16_rel_err = float(
        torch.linalg.norm(anchor_bf16 - anchor_base)
        / max(float(torch.linalg.norm(anchor_base)), 1e-12)
    )
    assert bf16_rel_err > 100.0 * max(fp32_rel_err, 1e-8)


def test_loop_logs_codelora_merge_on_round_2_dry_run(tmp_path: Path) -> None:
    cfg = {
        "run_id": "codelora_dry",
        "out_root": str(tmp_path / "runs"),
        "model": "Qwen/Qwen3-0.6B",
        "task": "arithmetic",
        "adapter_type": "lora",
        "rounds": 2,
        "seed": 0,
        "dev_limit": 30,
        "test_limit": 40,
        "anchor_size": 8,
        "certificate": "none",
        "continual": {"merge_mode": "codelora"},
        "train": {"steps": 2, "rank": 4, "optimizer": "manifold_lora"},
        "gate": {"z_threshold": 2.0, "kl_budget": 0.003362, "min_n": 30},
        "dry_run_base_acc": 0.40,
        "dry_run_dev_gain": 0.25,
        "dry_run_test_gain": 0.35,
        "dry_run_kl": 0.001,
    }
    cfg_path = tmp_path / "loop_codelora.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    summary = run_loop(cfg_path, dry_run=True)
    assert len(summary["rounds"]) == 2
    assert summary["rounds"][1]["promoted"] is True

    entries = LoopLedger(summary["ledger_path"]).load_entries()
    merges = [e for e in entries if e["stage"] == "codelora_merge"]
    assert len(merges) == 1
    assert merges[0]["round"] == 2
    assert merges[0]["metrics"]["norm_bound_satisfied"] is True
    assert Path(
        merges[0]["artifacts"]["merged_adapter_dir"], "codelora_merge_report.json"
    ).is_file()
