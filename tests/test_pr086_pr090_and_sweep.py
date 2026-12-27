"""Tests for PR-086 teacher repair, PR-090/PR-069 Brier calibration, configs, & sweep planner."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from durer.adapters.edge_rail import AdaptiveExecutionRouter
from durer.train.brier_cal import PlattCalibrator, brier_reward, brier_score, compute_ece
from durer.train.sweep_runner import plan_trialproof_sweep
from durer.train.teacher_repair import build_hindsight_example, propose_verified_minimal_repair

REPO_ROOT = Path(__file__).resolve().parents[1]


class _FakeTeacher:
    def __init__(self, reply: str) -> None:
        self._reply = reply

    def generate_batch(self, prompts: list[str], **kwargs: Any) -> list[list[str]]:
        _ = prompts, kwargs
        return [[self._reply]]


class _FakeTask:
    name = "fake_sql"
    SYSTEM_INSTRUCTION = "Return SQL."

    def render_prompt(self, example: dict[str, Any], tokenizer: Any) -> str:
        _ = tokenizer
        return str(example["question"])

    def score(self, example: dict[str, Any], completion: str) -> bool:
        return completion.strip() == example["answer"]

    def execution_error(self, example: dict[str, Any], completion: str) -> str | None:
        _ = example
        return None if completion.strip().startswith("SELECT ") else "syntax error"

    def execution_key(self, example: dict[str, Any], completion: str) -> str | None:
        _ = example
        return completion.strip() if completion.strip().startswith("SELECT ") else None


def test_pr086_reward_gated_minimal_repair_and_hindsight() -> None:
    task = _FakeTask()
    ex = {"id": "ex1", "question": "Count rows", "answer": "SELECT COUNT(*) FROM t"}

    ok = propose_verified_minimal_repair(
        _FakeTeacher("SELECT COUNT(*) FROM t"),
        task,
        ex,
        failed_completion="SELECT nope",
        feedback_text="no such column",
        teacher_model="Qwen/Qwen3-8B",
    )
    assert ok == "SELECT COUNT(*) FROM t"

    bad = propose_verified_minimal_repair(
        _FakeTeacher("SELECT wrong"),
        task,
        ex,
        failed_completion="SELECT nope",
        feedback_text="no such column",
        teacher_model="Qwen/Qwen3-8B",
    )
    assert bad is None

    hs = build_hindsight_example(task, ex, "SELECT 42")
    assert hs is not None and hs["hindsight_key"] == "SELECT 42"
    assert build_hindsight_example(task, ex, "not sql") is None


def test_pr090_brier_calibration_and_edge_router() -> None:
    assert brier_reward(1.0, True) == 1.0
    assert brier_reward(0.0, True) == 0.0
    assert abs(brier_score([0.8, 0.2], [1, 0]) - 0.04) < 1e-9
    assert compute_ece([0.9, 0.9, 0.1, 0.1], [1, 1, 0, 0], n_bins=5) < 0.11

    cal = PlattCalibrator.fit([0.1, 0.2, 0.3, 0.8, 0.9, 1.0], [0, 0, 0, 1, 1, 1])
    assert cal.predict(0.95) > cal.predict(0.15)
    roundtrip = PlattCalibrator.from_dict(cal.to_dict())
    assert abs(roundtrip.coef - cal.coef) < 1e-6

    class _SeqBackend:
        def __init__(self) -> None:
            self.calls = 0

        def generate_batch(self, prompts: list[str], n: int = 1, **kwargs: Any) -> list[list[str]]:
            _ = prompts, kwargs
            self.calls += 1
            if self.calls == 1:
                return [["bad"]]
            if n == 1:
                return [["SELECT 1"]]
            return [["SELECT 1"] * n]

    router = AdaptiveExecutionRouter(backend=_SeqBackend(), task=_FakeTask())
    res = router.infer(
        {"question": "q"},
        model="m",
        repair_turns=1,
        vote_n=3,
        calibrator=cal,
        confidence_threshold=0.95,
    )
    assert res["execution_ok"] is True
    assert res["voted"] is True
    assert "calibrated_confidence" in res


def test_v2_configs_dry_run(tmp_path: Path) -> None:
    for cfg_name in [
        "loop_text2sql_1_7b_5round_codelora.yaml",
        "loop_tpl1_1_7b_sft_rlvr.yaml",
        "loop_spider_1_7b_v2.yaml",
    ]:
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "durer.cli",
                "loop",
                "--config",
                str(REPO_ROOT / "configs" / cfg_name),
                "--dry-run",
                "--out-root",
                str(tmp_path / cfg_name),
            ],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"{cfg_name}: {proc.stderr or proc.stdout}"


def test_trialproof_sweep_planner_generates_16_model_plan(tmp_path: Path) -> None:
    suite_path = Path("/Users/david/personal/trialproof/suites/suite-v1-launch.json")
    if not suite_path.is_file():
        return
    suite_data = json.loads(suite_path.read_text(encoding="utf-8"))
    plan = plan_trialproof_sweep(suite_path, out_dir=tmp_path / "sweep")
    assert plan["model_count"] == len(suite_data["models"])
    assert plan["model_count"] >= 16
    assert (tmp_path / "sweep" / "sweep_plan.json").is_file()
    assert (tmp_path / "sweep" / "run_sweep.sh").is_file()
    regions = {j["region"] for j in plan["jobs"]}
    assert regions == {"CN", "US", "EU"}

    eu_plan = plan_trialproof_sweep(
        suite_path, out_dir=tmp_path / "sweep_eu", region="EU", tier="tier1_edge_1_4b"
    )
    assert eu_plan["model_count"] == 1
    assert eu_plan["jobs"][0]["model"] == "mistralai/Ministral-3-3B-Instruct-2512"
    raw = json.loads((tmp_path / "sweep_eu" / "sweep_plan.json").read_text(encoding="utf-8"))
    assert raw["track"] == "standard-v1"
