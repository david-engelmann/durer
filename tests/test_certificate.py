"""Unit tests for flagged `--certificate {none,lean}` metrics and `Solution.lean` generation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from durer import cli
from durer.prover_agent.static_gate import audit_solution_source
from durer.train.certificate import generate_solution_lean, measure_certificate_metrics


def test_measure_certificate_metrics_and_generate_solution_lean(tmp_path: Path) -> None:
    ad_dir = tmp_path / "adapter"
    ad_dir.mkdir()
    (ad_dir / "tinylora.json").write_text(
        json.dumps({"u": 4, "rank": 2, "v": [0.003, -0.004, 0.0, 0.0]}),
        encoding="utf-8",
    )

    metrics = measure_certificate_metrics(
        ad_dir,
        anchor_kl=0.0012,
        max_logit_shift=0.04,
        kl_budget=0.003362,
    )
    assert metrics["measured_spectral_bound"] == pytest.approx(0.005, abs=1e-7)
    assert metrics["measured_anchor_kl"] == pytest.approx(0.0012)
    assert metrics["kl_upper_from_logit_shift"] == pytest.approx(0.0008)
    assert metrics["envelope_pass"] is True
    assert "tinylora.json" in metrics["adapter_files_blake3"]

    sol_path = tmp_path / "Solution.lean"
    sol_src = generate_solution_lean(metrics, out_path=sol_path)
    assert sol_path.is_file()
    assert "DurerVerify.Challenge" in sol_src
    assert "candidate_commit_safe" in sol_src
    assert "candidate_rejects_bad_canary" in sol_src
    assert "sorry" not in sol_src
    assert "Nat.sub" not in sol_src
    assert "∸" not in sol_src
    assert "(3 : ℚ) / (2500 : ℚ)" in sol_src  # 0.00120000 exact fraction

    audit = audit_solution_source(sol_src)
    assert audit.passed, audit.violations


def test_measure_certificate_metrics_pairs_lora_a_and_b_delta(tmp_path: Path) -> None:
    from safetensors.numpy import save_file

    ad_dir = tmp_path / "lora_adapter"
    ad_dir.mkdir()
    (ad_dir / "adapter_config.json").write_text(
        json.dumps({"r": 4, "lora_alpha": 8}), encoding="utf-8"
    )
    # Kaiming-init A with zero B gives delta = 0.0 (not ||A||_2).
    save_file(
        {
            "base_model.model.layers.0.q_proj.lora_A.weight": np.eye(4, 8, dtype=np.float32),
            "base_model.model.layers.0.q_proj.lora_B.weight": np.zeros((8, 4), dtype=np.float32),
        },
        str(ad_dir / "adapter_model.safetensors"),
    )
    zero_metrics = measure_certificate_metrics(ad_dir, anchor_kl=0.0, max_logit_shift=0.0)
    assert zero_metrics["measured_spectral_bound"] == pytest.approx(0.0)
    assert zero_metrics["envelope_pass"] is True

    # Non-zero B yields exact scaled spectral norm ||(alpha / r) * (B @ A)||_2 = 2 * 0.01 = 0.02.
    b = np.zeros((8, 4), dtype=np.float32)
    b[0, 0] = 0.01
    save_file(
        {
            "base_model.model.layers.0.q_proj.lora_A.weight": np.eye(4, 8, dtype=np.float32),
            "base_model.model.layers.0.q_proj.lora_B.weight": b,
        },
        str(ad_dir / "adapter_model.safetensors"),
    )
    scaled_metrics = measure_certificate_metrics(ad_dir, anchor_kl=0.001, max_logit_shift=0.02)
    assert scaled_metrics["measured_spectral_bound"] == pytest.approx(0.02, abs=1e-6)
    assert scaled_metrics["envelope_pass"] is True


def test_cli_loop_certificate_flag_none_vs_lean(tmp_path: Path) -> None:
    for mode in ("none", "lean"):
        cfg_path = tmp_path / f"loop_{mode}.yaml"
        cfg = {
            "run_id": f"cert_{mode}",
            "out_root": str(tmp_path / "loop_runs"),
            "model": "Qwen/Qwen3-0.6B",
            "task": "arithmetic",
            "adapter_type": "tinylora",
            "rounds": 1,
            "seed": 0,
            "dev_limit": 30,
            "test_limit": 40,
            "anchor_size": 8,
            "train": {"steps": 2, "u": 13, "rank": 4},
            "gate": {"z_threshold": 2.0, "kl_budget": 0.003362, "min_n": 30},
            "dry_run_base_acc": 0.40,
            "dry_run_dev_gain": 0.25,
            "dry_run_test_gain": 0.35,
            "dry_run_kl": 0.001,
        }
        cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        rc = cli.main(["loop", "--config", str(cfg_path), "--dry-run", "--certificate", mode])
        assert rc == 0

        rdir = tmp_path / "loop_runs" / f"cert_{mode}" / "round_01"
        assert (rdir / "certificate_metrics.json").is_file()
        cert = json.loads((rdir / "certificate.json").read_text(encoding="utf-8"))
        assert cert["mode"] == mode
        if mode == "lean":
            assert (rdir / "Solution.lean").is_file()
            assert cert["static_gate_passed"] is True
        else:
            assert not (rdir / "Solution.lean").exists()
