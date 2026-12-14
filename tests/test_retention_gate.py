"""Tests for cross-task retention anchor gate and `v0.3` multi-round config (`PR-028`)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from durer import cli
from durer.loop import LoopLedger, run_loop

REPO_ROOT = Path(__file__).resolve().parents[1]


def _write_retention_cfg(tmp_path: Path, **overrides: Any) -> Path:
    cfg = {
        "run_id": "ret_test",
        "out_root": str(tmp_path / "runs"),
        "model": "Qwen/Qwen3-0.6B",
        "task": "arithmetic",
        "adapter_type": "lora",
        "rounds": 1,
        "seed": 0,
        "dev_limit": 30,
        "test_limit": 40,
        "anchor_size": 8,
        "certificate": "lean",
        "train": {"steps": 2, "rank": 4, "optimizer": "muon_ogd"},
        "retention": {"task": "code_pytest", "split": "test", "limit": 20, "max_drop": 0.02},
        "gate": {"z_threshold": 2.0, "kl_budget": 0.003362, "min_n": 30},
        "dry_run_base_acc": 0.40,
        "dry_run_dev_gain": 0.25,
        "dry_run_test_gain": 0.35,
        "dry_run_kl": 0.001,
        "dry_run_retention_base_acc": 0.70,
        **overrides,
    }
    cfg_path = tmp_path / "loop_ret.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return cfg_path


def test_retention_gate_blocks_forgetting_regression(tmp_path: Path) -> None:
    cfg_path = _write_retention_cfg(tmp_path, dry_run_retention_delta=-0.10)
    summary = run_loop(cfg_path, dry_run=True)

    assert summary["rounds"][0]["promoted"] is False
    assert summary["active_adapter_path"] is None

    promo = json.loads(
        (Path(summary["out_dir"]) / "round_01" / "cand_test" / "promotion.json").read_text(
            encoding="utf-8"
        )
    )
    assert promo["retention_task"] == "code_pytest"
    assert promo["retention_pass"] is False
    assert promo["promote"] is False

    entries = LoopLedger(summary["ledger_path"]).load_entries()
    stages = [e["stage"] for e in entries]
    assert "retention_eval" in stages
    assert "promote_base" not in stages
    assert entries[-1]["status"] == "rejected_by_retention_gate"


def test_retention_gate_allows_within_budget_drop(tmp_path: Path) -> None:
    cfg_path = _write_retention_cfg(tmp_path, dry_run_retention_delta=-0.01)
    summary = run_loop(cfg_path, dry_run=True)

    assert summary["rounds"][0]["promoted"] is True
    promo = json.loads(
        (Path(summary["out_dir"]) / "round_01" / "cand_test" / "promotion.json").read_text(
            encoding="utf-8"
        )
    )
    assert promo["retention_pass"] is True
    assert promo["promote"] is True


def test_multiround_v03_config_parses_and_runs_dry_run(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cfg_path = REPO_ROOT / "configs" / "loop_multiround_v03_0_6b.yaml"
    assert cfg_path.is_file()
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    assert raw["rounds"] == 2
    assert raw["train"]["optimizer"] == "muon_ogd"
    assert raw["continual"]["merge_mode"] == "codelora"
    assert raw["retention"]["task"] == "code_pytest"

    capsys.readouterr()
    rc = cli.main(
        [
            "loop",
            "--config",
            str(cfg_path),
            "--dry-run",
            "--out-root",
            str(tmp_path / "loop_out"),
        ]
    )
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["rounds_completed"] == 2
    assert out["rounds"][0]["promoted"] is True
    assert out["rounds"][1]["promoted"] is True
    stages = [e["stage"] for e in LoopLedger(out["ledger_path"]).load_entries()]
    assert "codelora_merge" in stages
    assert "retention_eval" in stages
