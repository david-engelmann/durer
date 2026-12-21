"""Unit tests for flagged `--certificate {none,lean}` metrics and `Solution.lean` generation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from durer import cli
from durer.prover_agent.static_gate import audit_solution_source
from durer.train.certificate import (
    generate_solution_lean,
    measure_certificate_metrics,
    paired_lora_spectral_norm,
)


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


def test_paired_lora_spectral_norm_uses_b_matmul_a() -> None:
    a = np.eye(4, 8, dtype=np.float32)
    b_zero = np.zeros((8, 4), dtype=np.float32)
    assert paired_lora_spectral_norm(
        {
            "base_model.model.layers.0.q_proj.lora_A.weight": a,
            "base_model.model.layers.0.q_proj.lora_B.weight": b_zero,
        },
        scale=2.0,
    ) == pytest.approx(0.0)

    b_nz = np.zeros((8, 4), dtype=np.float32)
    b_nz[0, 0] = 0.01
    assert paired_lora_spectral_norm(
        {
            "base_model.model.layers.0.q_proj.lora_A.weight": a,
            "base_model.model.layers.0.q_proj.lora_B.weight": b_nz,
        },
        scale=2.0,
    ) == pytest.approx(0.02, abs=1e-6)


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


def test_archived_promoted_text2sql_artifacts_and_lean_static_gate() -> None:
    run_dir = (
        Path(__file__).resolve().parents[1]
        / "docs"
        / "fleet"
        / "artifacts"
        / "d1_rft_kl_v2_qwen3_0_6b_text2sql_lora_r8"
    )
    summary = json.loads((run_dir / "multiseed_summary.json").read_text(encoding="utf-8"))
    assert summary["promote"] is True
    assert summary["n_seeds"] == 3
    assert summary["all_positive_direction"] is True
    assert summary["all_kl_pass"] is True
    assert summary["stouffer_z"] >= 2.0
    assert summary["pooled_z"] >= 2.0

    for seed in (0, 1, 2):
        sdir = run_dir / f"seed_{seed}"
        promo = json.loads((sdir / "promotion.json").read_text(encoding="utf-8"))
        assert promo["promote"] is True
        assert promo["n"] >= 500
        assert promo["z"] >= 2.0
        assert promo["kl_pass"] is True

        cert_metrics = json.loads((sdir / "certificate_metrics.json").read_text(encoding="utf-8"))
        assert cert_metrics["envelope_pass"] is True

        sol_src = (sdir / "Solution.lean").read_text(encoding="utf-8")
        audit = audit_solution_source(sol_src)
        assert audit.passed, audit.violations
        assert sol_src == generate_solution_lean(cert_metrics)


def test_measured_tv_certificate_binds_digests_and_chain(tmp_path: Path) -> None:
    """PR-046: measured-TV certificates bind adapter/cone digests and cite MultiRoundEnvelope."""
    ad_dir = tmp_path / "adapter"
    ad_dir.mkdir()
    (ad_dir / "tinylora.json").write_text(
        json.dumps({"u": 4, "rank": 2, "v": [0.003, -0.004, 0.0, 0.0]}),
        encoding="utf-8",
    )
    cone_hex = "c" * 64
    metrics = measure_certificate_metrics(
        ad_dir,
        anchor_kl=0.045,
        max_logit_shift=0.3,
        kl_budget=0.107584,
        extra={
            "drift_envelope": "total_tv_le_measured_chain",
            "per_round_tv": 0.045,
            "per_round_tv_cap": 0.068,
            "total_drift_tv_cap": 0.205,
            "tv_vs_base": 0.074,
            "rounds_completed": 3,
            "max_rounds": 3,
            "n_anchors": 512,
            "min_anchors": 512,
            "eval_cone_blake3": cone_hex,
        },
    )
    assert len(metrics["adapter_blake3"]) == 64
    sol_src = generate_solution_lean(metrics, out_path=tmp_path / "Solution.lean")
    assert "SafeMeasuredTVCommit" in sol_src
    assert "total_tv_le_measured_chain" in sol_src
    assert metrics["adapter_blake3"] in sol_src
    assert cone_hex in sol_src
    audit = audit_solution_source(sol_src)
    assert audit.passed, audit.violations

    metrics_path = tmp_path / "certificate_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    promo_path = tmp_path / "promotion.json"
    promo_path.write_text(json.dumps({"eval_cone_blake3": cone_hex}) + "\n", encoding="utf-8")
    sol_path = tmp_path / "Solution.lean"
    verify_args = [
        "verify-certificate",
        "--metrics",
        str(metrics_path),
        "--solution",
        str(sol_path),
        "--adapter-dir",
        str(ad_dir),
        "--promotion",
        str(promo_path),
    ]
    assert cli.main(verify_args) == 0

    # Tampered eval cone must fail closed.
    bad_promo = tmp_path / "bad_promo.json"
    bad_promo.write_text(json.dumps({"eval_cone_blake3": "f" * 64}) + "\n", encoding="utf-8")
    assert (
        cli.main(
            [
                "verify-certificate",
                "--metrics",
                str(metrics_path),
                "--promotion",
                str(bad_promo),
            ]
        )
        == 1
    )

    # Tampered adapter weight file must fail closed.
    (ad_dir / "tinylora.json").write_text("{}", encoding="utf-8")
    assert cli.main(verify_args) == 1
