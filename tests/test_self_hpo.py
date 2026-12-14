"""Tests for live `Self-HPO` + `GSME` controller and `round_lr_decay` (`PR-029`)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import yaml

from durer.loop import LoopLedger, SelfHPOController, run_loop
from durer.loop.self_hpo import default_candidate_patches


def test_self_hpo_controller_failure_gate_gsme_and_ratification(tmp_path: Path) -> None:
    # Bug rate 40% (>= 15%) activates failure memory; genuinely improving patch ratifies at z >= 2.0
    ctrl = SelfHPOController(seed=0, z_threshold=2.0)
    rng = np.random.default_rng(123)
    base_scores = np.array([0.0 if i < 12 else 1.0 for i in range(30)], dtype=np.float64)
    patches = default_candidate_patches(base_temperature=1.0, base_max_new_tokens=256)

    def _eval_improving(patch) -> np.ndarray:
        if patch.patch_id == "patch_verify_wrapper":
            return base_scores + 0.35 + rng.normal(0.0, 0.05, size=len(base_scores))
        return base_scores.copy()

    res = ctrl.run_h_step(
        base_scores=base_scores,
        evaluator=_eval_improving,
        candidates=patches,
        out_path=tmp_path / "h_step_summary.json",
    )
    assert res["failure_memory_active"] is True
    assert len(res["active_signatures"]) == 3
    assert res["gsme_cells"] == 3
    assert res["ratified"] is True
    assert res["z_score"] >= 2.0
    assert ctrl.incumbent is not None
    assert (tmp_path / "h_step_summary.json").is_file()

    # Low bug rate (0%) keeps failure memory dormant, and zero-gain patches fail ratification.
    ctrl_quiet = SelfHPOController(seed=1, z_threshold=2.0)
    quiet_base = np.ones(20, dtype=np.float64)
    res_quiet = ctrl_quiet.run_h_step(
        base_scores=quiet_base,
        evaluator=lambda _p: quiet_base.copy(),
        candidates=patches,
    )
    assert res_quiet["failure_memory_active"] is False
    assert res_quiet["active_signatures"] == []
    assert res_quiet["ratified"] is False
    assert ctrl_quiet.incumbent is None


def test_loop_runs_h_step_and_decays_lr_across_rounds(tmp_path: Path) -> None:
    cfg = {
        "run_id": "self_hpo_dry",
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
        "self_hpo": {"enabled": True, "eval_limit": 24, "z_threshold": 2.0},
        "train": {"steps": 2, "rank": 4, "lr": 1e-4, "round_lr_decay": 0.5, "temperature": 1.0},
        "gate": {"z_threshold": 2.0, "kl_budget": 0.003362, "min_n": 30},
        "dry_run_base_acc": 0.40,
        "dry_run_dev_gain": 0.25,
        "dry_run_test_gain": 0.35,
        "dry_run_hpo_gain": 0.20,
        "dry_run_kl": 0.001,
    }
    cfg_path = tmp_path / "loop_hpo.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    summary = run_loop(cfg_path, dry_run=True)
    assert summary["rounds_completed"] == 2

    entries = LoopLedger(summary["ledger_path"]).load_entries()
    h_entries = [e for e in entries if e["stage"] == "h_step"]
    train_entries = [e for e in entries if e["stage"] == "train"]
    assert len(h_entries) == 2
    assert h_entries[0]["metrics"]["ratified"] is True
    assert h_entries[0]["metrics"]["gsme_cells"] == 3
    assert Path(h_entries[0]["artifacts"]["h_step_summary"]).is_file()

    assert train_entries[0]["metrics"]["effective_lr"] == 1e-4
    assert train_entries[1]["metrics"]["effective_lr"] == 5e-5
    h_sum = json.loads(
        Path(h_entries[0]["artifacts"]["h_step_summary"]).read_text(encoding="utf-8")
    )
    assert h_sum["schema"] == "durer-self-hpo-v1"
