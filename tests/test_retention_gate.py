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


def _write_eval(path: Path, rows: list[tuple[str, bool]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(
            json.dumps({"id": f"test:{i}", "question": q, "correct": c}) + "\n"
            for i, (q, c) in enumerate(rows)
        )
    )
    return path


def test_retention_counts_a_repeated_question_once(tmp_path: Path) -> None:
    """2026-12-18: three `code_pytest` rows are one problem; flipping it vetoed promotions."""
    from durer.train.gate import retention_decision

    questions = [f"q{i % 27}" for i in range(40)]  # 40 rows, 27 distinct problems
    base = _write_eval(tmp_path / "b.jsonl", [(q, q in {"q7", "q8"}) for q in questions])
    cand = _write_eval(tmp_path / "c.jsonl", [(q, q == "q8") for q in questions])
    res = retention_decision(base, cand, max_drop=0.05)
    assert (res["n_unique"], res["losses"], res["wins"]) == (27, 1, 0)
    assert res["delta"] == pytest.approx(-1 / 27) and res["pass"]


def test_retention_fails_only_on_a_large_significant_loss(tmp_path: Path) -> None:
    from durer.train.gate import retention_decision

    questions = [f"q{i}" for i in range(500)]
    base = _write_eval(tmp_path / "b.jsonl", [(q, i < 300) for i, q in enumerate(questions)])
    # 40 losses, 10 wins: -6 points, z = -30 / sqrt(50) = -4.2.
    cand_rows = [(q, (i < 300 and i >= 40) or 300 <= i < 310) for i, q in enumerate(questions)]
    res = retention_decision(base, _write_eval(tmp_path / "c.jsonl", cand_rows), max_drop=0.05)
    assert res["delta"] == pytest.approx(-0.06) and not res["pass"]
    # The same loss on 20 rows is not significant, so it does not veto.
    small = retention_decision(
        _write_eval(tmp_path / "b2.jsonl", [(f"s{i}", i < 2) for i in range(20)]),
        _write_eval(tmp_path / "c2.jsonl", [(f"s{i}", False) for i in range(20)]),
        max_drop=0.05,
    )
    assert small["delta"] == pytest.approx(-0.1) and small["pass"]


def test_retention_uses_an_exact_test_on_few_changed_questions(tmp_path: Path) -> None:
    """2026-12-20: 3 losses and no wins of 27 problems vetoed a +3.8-point round (p = 1/8)."""
    from durer.train.gate import retention_decision, sign_test_p_loss

    assert sign_test_p_loss(0, 3) == pytest.approx(0.125)
    assert sign_test_p_loss(0, 5) == pytest.approx(1 / 32)
    assert sign_test_p_loss(4, 0) == 1.0 and sign_test_p_loss(0, 0) == 1.0

    def run(n_lost: int) -> dict[str, Any]:
        base = [(f"p{i}", i < 8) for i in range(27)]
        cand = [(q, ok and i >= n_lost) for i, (q, ok) in enumerate(base)]
        return retention_decision(
            _write_eval(tmp_path / f"b{n_lost}.jsonl", base),
            _write_eval(tmp_path / f"c{n_lost}.jsonl", cand),
            max_drop=0.05,
        )

    three, five = run(3), run(5)
    assert three["z"] < -1.645 and three["pass"]  # the normal approximation used to veto this
    assert five["p_loss"] < five["alpha"] and not five["pass"]


def test_retention_tasks_accepts_a_list_or_the_single_form() -> None:
    from durer.loop.runner import _retention_tasks

    assert _retention_tasks({"task": "code_pytest", "limit": 40})[0]["limit"] == 40
    multi = _retention_tasks(
        {"tasks": [{"task": "gsm8k", "limit": 500}, {"task": "code_pytest"}], "limit": 40}
    )
    assert [(t["task"], t["limit"]) for t in multi] == [("gsm8k", 500), ("code_pytest", 40)]
    assert _retention_tasks(None) == [] and _retention_tasks({"max_drop": 0.05}) == []


def test_measure_retention_evaluates_base_once_and_candidate_each_round(tmp_path: Path) -> None:
    from durer.loop.runner import measure_retention

    calls: list[tuple[str, str]] = []

    def fake_evaluate(**kw: Any) -> None:
        calls.append((kw["task_name"], str(kw["out_dir"])))
        good = kw["adapter_path"] is None  # the candidate fails every other question
        _write_eval(
            Path(kw["out_dir"]) / "eval.jsonl",
            [(f"{kw['task_name']}{i}", good or i % 2 == 0) for i in range(kw["limit"])],
        )
        (Path(kw["out_dir"]) / "summary.json").write_text("{}")

    def run(round_dir: str) -> dict[str, Any]:
        return measure_retention(
            {"task": "gsm8k", "split": "test", "limit": 200, "max_new_tokens": None},
            several=True,
            base_dir=tmp_path / "retention_base",
            cand_dir=tmp_path / round_dir / "retention_cand",
            base_adapter=("none", None),
            cand_adapter=("lora", "adapter"),
            eval_kwargs={"model_id": "m", "seed": 0, "batch_size": 8, "resume": True},
            default_max_new_tokens=256,
            max_drop=0.05,
            z_loss=1.645,
            evaluate=fake_evaluate,
        )

    first, second = run("round_01"), run("round_02")
    assert [Path(out).relative_to(tmp_path).parts for _, out in calls] == [
        ("retention_base", "gsm8k"),
        ("round_01", "retention_cand", "gsm8k"),
        ("round_02", "retention_cand", "gsm8k"),
    ]
    assert first["losses"] == 100 and not first["pass"] and second == first
