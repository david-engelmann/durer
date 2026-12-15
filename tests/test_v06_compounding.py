"""Tests for v0.6.0 anytime-valid martingale e-values, Lean module, and AZR curriculum."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
import yaml

from durer.loop.runner import run_loop
from durer.prover_agent.static_gate import audit_solution_source
from durer.tasks import CodePytestTask, Text2SQLTask
from durer.tasks.azr_synth import (
    azr_proposer_reward,
    build_frontier_curriculum,
    evaluate_frontier_stats,
    synthesize_azr_code_examples,
    synthesize_azr_sql_examples,
)
from durer.train.gate import paired_e_value, promotion_decision, sequential_e_process

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_paired_and_sequential_evalues_pool_moderate_rounds() -> None:
    equal = paired_e_value(20, 20, alpha=0.01)
    assert equal["e_value"] <= 1.0
    assert equal["reject_null"] is False

    strong = paired_e_value(39, 6, alpha=0.01)
    assert strong["e_value"] > 100.0
    assert strong["reject_null"] is True
    assert strong["anytime_p_value"] < 0.01

    # Individual sub-threshold rounds (each z = 1.91 < 2.0, e = 3.21 < 100) pool into significance.
    rounds = [(22, 11)] * 5
    for b, c in rounds:
        assert paired_e_value(b, c, alpha=0.01)["reject_null"] is False
    seq = sequential_e_process(rounds, alpha=0.01)
    assert len(seq["rounds"]) == 5
    assert seq["cumulative_e"] >= 100.0
    assert seq["reject_null"] is True


def test_promotion_decision_attaches_evalue_fields(tmp_path: Path) -> None:
    base_p = tmp_path / "base.jsonl"
    cand_p = tmp_path / "cand.jsonl"
    base_p.write_text(
        "\n".join(json.dumps({"idx": i, "correct": i >= 14}) for i in range(40)) + "\n",
        encoding="utf-8",
    )
    cand_p.write_text(
        "\n".join(json.dumps({"idx": i, "correct": True}) for i in range(40)) + "\n",
        encoding="utf-8",
    )
    dec = promotion_decision(base_p, cand_p, anchor_kl=0.0012, max_logit_shift=0.03)
    assert dec["promote"] is True
    assert dec["e_value"] > 100.0
    assert dec["e_pass"] is True
    assert dec["anytime_p_value"] < 0.01


def test_anytime_evalue_lean_passes_static_gate_and_ci_wiring() -> None:
    lean_file = REPO_ROOT / "formal_lean" / "DurerVerify" / "AnytimeEValue.lean"
    src = lean_file.read_text(encoding="utf-8")
    code_lines = [line for line in src.splitlines() if not line.lstrip().startswith("--")]
    assert not re.search(r"\bsorry\b", "\n".join(code_lines))
    audit = audit_solution_source(src)
    assert audit.passed, f"Static gate failed: {audit.violations}"

    root_src = (REPO_ROOT / "formal_lean" / "DurerVerify.lean").read_text(encoding="utf-8")
    assert "import DurerVerify.AnytimeEValue" in root_src

    ci_src = (REPO_ROOT / "scripts" / "ci" / "check_lean_axioms.py").read_text(encoding="utf-8")
    assert "DurerVerify.AnytimeEValue.ville_markov_tail_bound" in ci_src
    assert "DurerVerify.AnytimeEValue.single_step_supermartingale" in ci_src


def test_azr_proposer_frontier_and_provenance_floor() -> None:
    assert azr_proposer_reward(0.0) == 0.0
    assert azr_proposer_reward(1.0) == 0.0
    assert azr_proposer_reward(0.25) == pytest.approx(0.75)

    stats = evaluate_frontier_stats([0.0, 0.0, 1.0, 1.0, 1.0, 0.5], zero_signal_threshold=0.65)
    assert stats["should_synthesize"] is True
    assert stats["zero_signal_frac"] > 0.8

    humans = [{"id": f"h:{i}", "question": f"q{i}"} for i in range(10)]
    synthetics = [{"id": f"s:{i}", "question": f"sq{i}"} for i in range(100)]

    with pytest.raises(ValueError):
        build_frontier_curriculum(humans, synthetics, target_n=40, min_human_fraction=0.10, seed=0)

    mixed, mix = build_frontier_curriculum(
        humans, synthetics, target_n=80, min_human_fraction=0.25, seed=7
    )
    assert mix["human_count"] == 10
    assert mix["synthetic_count"] == 30
    assert mix["total_count"] == 40
    assert len(mixed) == 40
    assert mix["human_fraction"] >= 0.25
    assert all("provenance" in item for item in mixed)


def test_azr_sql_and_code_synthesis_pass_verifiers() -> None:
    sql_examples = synthesize_azr_sql_examples(count=4, seed=11, difficulty=2)
    assert len(sql_examples) == 4
    sql_task = Text2SQLTask.from_rows(sql_examples, sql_examples, dev_size=1, anchor_size=1)
    for ex in sql_examples:
        assert ex["provenance"] == "azr_synthetic"
        assert sql_task.is_correct(ex, ex["answer"])

    code_examples = synthesize_azr_code_examples(count=3, seed=13)
    assert len(code_examples) == 3
    code_task = CodePytestTask()
    for ex in code_examples:
        assert ex["provenance"] == "azr_synthetic"
        assert code_task.is_correct(ex, ex["answer"])


def test_run_loop_dry_run_v06_hybrid_and_azr_curriculum(tmp_path: Path) -> None:
    cfg = {
        "run_id": "v06-dry-test",
        "out_root": str(tmp_path / "runs"),
        "model": "Qwen/Qwen3-0.6B",
        "task": "text2sql",
        "adapter_type": "lora",
        "rounds": 3,
        "seed": 5,
        "dev_limit": 20,
        "test_limit": 30,
        "anchor_size": 8,
        "dry_run_base_acc": 0.50,
        "dry_run_dev_gain": 0.20,
        "dry_run_test_gain": 0.20,
        "dry_run_kl": 0.001,
        "dry_run_solve_rates": [0.0, 1.0, 1.0, 0.0],
        "certificate": "lean",
        "gate": {
            "mode": "hybrid",
            "evalue_alpha": 0.01,
            "z_threshold": 2.0,
            "min_n": 30,
        },
        "curriculum": {
            "azr_enabled": True,
            "zero_signal_threshold": 0.65,
            "min_human_fraction": 0.25,
            "azr_budget": 4,
        },
        "train": {"steps": 2},
    }
    cfg_path = tmp_path / "v06.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    summary = run_loop(cfg_path, dry_run=True)
    assert summary["gate_mode"] == "hybrid"
    assert summary["rounds_completed"] == 3
    assert summary["sequential_e_process"]["cumulative_e"] > 100.0
    assert (tmp_path / "runs" / "v06-dry-test" / "round_01" / "azr_curriculum.json").is_file()
    azr_r1 = json.loads(
        (tmp_path / "runs" / "v06-dry-test" / "round_01" / "azr_curriculum.json").read_text(
            encoding="utf-8"
        )
    )
    assert azr_r1["mix_summary"]["human_fraction"] >= 0.25
    entries = [
        json.loads(line)
        for line in Path(summary["ledger_path"]).read_text("utf-8").splitlines()
        if line.strip()
    ]
    stages = {row["stage"] for row in entries}
    assert "azr_curriculum" in stages
    gate_entries = [row for row in entries if row["stage"] == "gate"]
    assert gate_entries and "cumulative_e_value" in gate_entries[-1]["metrics"]
