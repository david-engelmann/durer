"""Tests for `durer loop` orchestration, ledger persistence, test isolation, and `--resume`."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from durer import cli
from durer.loop import LoopLedger, run_loop


def _write_loop_cfg(path: Path, tmp_path: Path, **overrides: object) -> Path:
    cfg = {
        "run_id": "test_loop_run",
        "out_root": str(tmp_path / "loop_runs"),
        "model": "Qwen/Qwen3-0.6B",
        "task": "arithmetic",
        "adapter_type": "tinylora",
        "rounds": 2,
        "seed": 0,
        "dev_limit": 30,
        "test_limit": 40,
        "anchor_size": 8,
        "certificate": "none",
        "train": {"steps": 2, "u": 13, "rank": 4},
        "gate": {"z_threshold": 2.0, "kl_budget": 0.003362, "min_n": 30},
        "dry_run_base_acc": 0.40,
        "dry_run_dev_gain": 0.25,
        "dry_run_test_gain": 0.35,
        "dry_run_kl": 0.001,
    }
    cfg.update(overrides)
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return path


def test_loop_dry_run_promotes_and_chains_rounds(tmp_path: Path) -> None:
    cfg_path = _write_loop_cfg(tmp_path / "loop.yaml", tmp_path)
    summary = run_loop(cfg_path, dry_run=True)

    assert summary["rounds_completed"] == 2
    assert summary["active_adapter_path"] is not None
    assert summary["rounds"][0]["promoted"] is True
    assert summary["rounds"][0]["test_evaluated"] is True
    assert summary["rounds"][1]["promoted"] is True

    ledger = LoopLedger(summary["ledger_path"])
    entries = ledger.load_entries()
    round1_stages = [e["stage"] for e in entries if e["round"] == 1]
    assert round1_stages == [
        "split_manifest",
        "base_dev_eval",
        "train",
        "select_checkpoint",
        "cand_dev_eval",
        "base_test_eval",
        "cand_test_eval",
        "gate",
        "certificate",
        "receipt",
        "promote_base",
    ]


def test_loop_never_touches_test_split_when_dev_does_not_improve(tmp_path: Path) -> None:
    cfg_path = _write_loop_cfg(
        tmp_path / "no_dev_gain.yaml",
        tmp_path,
        run_id="no_dev_gain",
        rounds=1,
        dry_run_dev_gain=0.0,
    )
    summary = run_loop(cfg_path, dry_run=True)
    assert summary["rounds"][0]["promoted"] is False
    assert summary["rounds"][0]["test_evaluated"] is False
    assert summary["active_adapter_path"] is None

    round_dir = Path(summary["out_dir"]) / "round_01"
    assert not (round_dir / "base_test").exists()
    assert not (round_dir / "cand_test").exists()
    stages = {e["stage"] for e in LoopLedger(summary["ledger_path"]).load_entries()}
    assert "base_test_eval" not in stages
    assert "cand_test_eval" not in stages
    assert "gate" not in stages


def test_loop_resume_after_crash_skips_completed_stages(tmp_path: Path) -> None:
    cfg_path = _write_loop_cfg(
        tmp_path / "crash_resume.yaml",
        tmp_path,
        run_id="crash_resume",
        rounds=1,
    )
    with pytest.raises(RuntimeError, match="Simulated crash after stage 'train'"):
        run_loop(cfg_path, dry_run=True, fail_after_stage="train")

    ledger_path = tmp_path / "loop_runs" / "crash_resume" / "ledger.jsonl"
    before = LoopLedger(ledger_path).load_entries()
    assert [e["stage"] for e in before] == ["split_manifest", "base_dev_eval", "train"]

    resumed = run_loop(cfg_path, resume=True, dry_run=True)
    assert resumed["rounds"][0]["promoted"] is True

    after = LoopLedger(ledger_path).load_entries()
    stages = [e["stage"] for e in after]
    # Completed stages must appear exactly once each (skipped on resume, never duplicated).
    assert stages == [
        "split_manifest",
        "base_dev_eval",
        "train",
        "select_checkpoint",
        "cand_dev_eval",
        "base_test_eval",
        "cand_test_eval",
        "gate",
        "certificate",
        "receipt",
        "promote_base",
    ]


def test_cli_loop_dry_run_command(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cfg_path = _write_loop_cfg(
        tmp_path / "cli_loop.yaml",
        tmp_path,
        run_id="cli_loop",
        rounds=1,
    )
    rc = cli.main(["loop", "--config", str(cfg_path), "--dry-run"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["run_id"] == "cli_loop"
    assert out["rounds"][0]["promoted"] is True


def test_cli_loop_all_seeds_aggregates_multiseed_summary(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg_path = _write_loop_cfg(
        tmp_path / "multiseed_loop.yaml",
        tmp_path,
        run_id="multiseed_loop",
        rounds=1,
        seeds=[0, 1, 2],
    )
    rc = cli.main(
        ["loop", "--config", str(cfg_path), "--dry-run", "--all-seeds", "--certificate", "lean"]
    )
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["n_seeds"] == 3
    assert out["all_positive_direction"] is True
    assert out["all_kl_pass"] is True
    assert out["promote"] is True
    summary_file = tmp_path / "loop_runs" / "multiseed_loop" / "multiseed_summary.json"
    assert summary_file.is_file()
    sol = tmp_path / "loop_runs" / "multiseed_loop" / "seed_2" / "round_01" / "Solution.lean"
    assert sol.is_file()


def test_cli_loop_out_root_override_single_and_multiseed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg_path = _write_loop_cfg(
        tmp_path / "override_loop.yaml",
        tmp_path,
        run_id="override_run",
        rounds=1,
        seeds=[0, 1],
    )
    custom_single = tmp_path / "custom_single"
    rc_single = cli.main(
        ["loop", "--config", str(cfg_path), "--dry-run", "--out-root", str(custom_single)]
    )
    assert rc_single == 0
    out_single = json.loads(capsys.readouterr().out)
    assert Path(out_single["out_dir"]) == custom_single / "override_run"
    assert (custom_single / "override_run" / "loop_summary.json").is_file()

    custom_multi = tmp_path / "custom_multi"
    rc_multi = cli.main(
        [
            "loop",
            "--config",
            str(cfg_path),
            "--dry-run",
            "--all-seeds",
            "--out-root",
            str(custom_multi),
        ]
    )
    assert rc_multi == 0
    out_multi = json.loads(capsys.readouterr().out)
    assert Path(out_multi["out_dir"]) == custom_multi / "override_run"
    assert (custom_multi / "override_run" / "multiseed_summary.json").is_file()
    assert (custom_multi / "override_run" / "seed_1" / "loop_summary.json").is_file()
