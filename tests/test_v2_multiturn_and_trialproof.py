"""Tests for PR-085 (multi-turn repair), PR-087 (auto_codelora), PR-090 (router), trialproof."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import httpx

from durer.adapters.edge_rail import AdaptiveExecutionRouter
from durer.tasks.code_mbpp import CodeMBPPTask
from durer.tasks.code_pytest import CodePytestTask
from durer.tasks.spider import SpiderText2SQLTask
from durer.tasks.text2sql import Text2SQLTask
from durer.train.multiturn import apply_eval_repair_turns, format_repair_prompt
from durer.train.rollout_backend import AsyncOpenAIRolloutClient
from durer.trialproof import build_trialproof_record

REPO_ROOT = Path(__file__).resolve().parents[1]
LAUNCH_ARTIFACTS = REPO_ROOT / "docs" / "fleet" / "artifacts" / "campaign_2026-12-22_launch"


class _DummyTok:
    def apply_chat_template(
        self,
        msgs: list[dict[str, str]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        enable_thinking: bool = False,
    ) -> str:
        _ = tokenize, add_generation_prompt, enable_thinking
        return "\n".join(f"{m['role']}: {m['content']}" for m in msgs)


def test_execution_error_no_reference_leakage() -> None:
    sql_task = Text2SQLTask.from_rows(
        train_rows=[
            {
                "sql_context": "CREATE TABLE items (id INT); INSERT INTO items VALUES (1), (2);",
                "sql_prompt": "Count items",
                "sql": "SELECT COUNT(*) FROM items",
            }
        ],
        test_rows=[],
        dev_size=0,
        anchor_size=0,
    )
    ex = sql_task.splits()["train"][0]
    # Wrong answer that still executes cleanly MUST return None from execution_error (no leak).
    assert sql_task.execution_error(ex, "```sql\nSELECT 99\n```") is None
    err = sql_task.execution_error(ex, "```sql\nSELECT * FROM missing_tbl\n```")
    assert err is not None and "SQLite error" in err

    spider = SpiderText2SQLTask.from_rows(
        train_rows=[
            {
                "sql_context": "CREATE TABLE items (id INT); INSERT INTO items VALUES (1);",
                "question": "List ids",
                "query": "SELECT id FROM items",
                "db_id": "demo",
            }
        ],
        test_rows=[],
        dev_size=0,
        anchor_size=0,
    )
    sp_ex = spider.splits()["train"][0]
    assert spider.execution_error(sp_ex, "```sql\nSELECT 42\n```") is None
    assert "Wrong query result" in (spider.feedback(sp_ex, "```sql\nSELECT 42\n```") or "")
    assert "SQLite error" in (spider.execution_error(sp_ex, "```sql\nSELECT * FROM z\n```") or "")

    py_task = CodePytestTask(train_size=2, dev_size=1, anchor_size=1, test_size=1)
    py_ex = py_task.splits()["train"][0]
    assert py_task.execution_error(py_ex, "```python\ndef wrong():\n    return 0\n```") is None
    assert "SyntaxError" in (py_task.execution_error(py_ex, "```python\ndef bad(:\n```") or "")

    mbpp = CodeMBPPTask.from_rows(
        train_rows=[
            {
                "task_id": 1,
                "text": "Add one",
                "code": "def inc(x): return x + 1",
                "test_list": ["assert inc(1) == 2"],
            }
        ],
        test_rows=[],
        dev_size=0,
        anchor_size=0,
    )
    mb_ex = mbpp.splits()["train"][0]
    assert mbpp.execution_error(mb_ex, "```python\ndef inc(x): return x - 1\n```") is None
    assert "No Python" in (mbpp.execution_error(mb_ex, "just text") or "")


def test_apply_eval_repair_turns_repairs_only_broken_rows() -> None:
    sql_task = Text2SQLTask.from_rows(
        train_rows=[
            {
                "sql_context": "CREATE TABLE t (id INT); INSERT INTO t VALUES (1), (2);",
                "sql_prompt": "Count rows",
                "sql": "SELECT COUNT(*) FROM t",
            },
            {
                "sql_context": "CREATE TABLE t (id INT); INSERT INTO t VALUES (1), (2);",
                "sql_prompt": "Max id",
                "sql": "SELECT MAX(id) FROM t",
            },
        ],
        test_rows=[],
        dev_size=0,
        anchor_size=0,
    )
    examples = sql_task.splits()["train"]
    tok = _DummyTok()
    rp = format_repair_prompt(
        tok, sql_task, examples[0], prev_completion="SELECT nope", error_text="no such column"
    )
    assert "Execution error:" in rp and "no such column" in rp

    seen_calls: list[list[str]] = []

    def gen_fn(prompts: list[str]) -> list[tuple[str, int, bool]]:
        seen_calls.append(prompts)
        return [("```sql\nSELECT MAX(id) FROM t\n```", 10, False)]

    texts, repaired, toks, truncs = apply_eval_repair_turns(
        task=sql_task,
        examples=examples,
        completions=[
            "```sql\nSELECT COUNT(*) FROM t\n```",
            "```sql\nSELECT * FROM nonexistent\n```",
        ],
        repair_turns=1,
        generate_fn=gen_fn,
        tok=tok,
        token_counts=[8, 9],
        truncated_flags=[False, False],
    )
    assert repaired == 1
    assert len(seen_calls) == 1 and len(seen_calls[0]) == 1
    assert sql_task.is_correct(examples[0], texts[0])
    assert sql_task.is_correct(examples[1], texts[1])
    assert toks == [8, 19]
    assert truncs == [False, False]


def test_adaptive_execution_router_repairs_and_votes() -> None:
    sql_task = Text2SQLTask.from_rows(
        train_rows=[
            {
                "sql_context": "CREATE TABLE u (id INT); INSERT INTO u VALUES (1), (2), (3);",
                "sql_prompt": "Count u",
                "sql": "SELECT COUNT(*) FROM u",
            }
        ],
        test_rows=[],
        dev_size=0,
        anchor_size=0,
    )
    ex = sql_task.splits()["train"][0]
    call_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        body = json.loads(request.content.decode("utf-8"))
        call_count += 1
        if body.get("n", 1) > 1:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {"message": {"content": "```sql\nSELECT COUNT(*) FROM u\n```"}},
                        {"message": {"content": "```sql\nSELECT COUNT(*) FROM u\n```"}},
                        {"message": {"content": "```sql\nSELECT 99\n```"}},
                    ]
                },
            )
        if call_count == 1:
            return httpx.Response(
                200, json={"choices": [{"message": {"content": "```sql\nSELECT * FROM bad\n```"}}]}
            )
        return httpx.Response(
            200, json={"choices": [{"message": {"content": "```sql\nSELECT COUNT(*) FROM u\n```"}}]}
        )

    backend = AsyncOpenAIRolloutClient(
        "http://127.0.0.1:8000", transport=httpx.MockTransport(handler)
    )
    router = AdaptiveExecutionRouter(backend, sql_task)
    res = router.infer(ex, model="durer_1_7b", repair_turns=1, vote_n=3)
    assert res["execution_ok"] is True
    assert res["voted"] is True
    assert res["turns_used"] == 3
    assert res["agreement"] == round(2 / 3, 4)
    assert sql_task.is_correct(ex, str(res["completion"]))


def test_trialproof_export_from_archived_final_exam(tmp_path: Path) -> None:
    out_file = tmp_path / "tp_record.json"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "durer.cli",
            "trialproof-export",
            "--base-summary",
            str(LAUNCH_ARTIFACTS / "final_exam_qwen3_1_7b_base.json"),
            "--cand-summary",
            str(LAUNCH_ARTIFACTS / "final_exam_qwen3_1_7b_winner.json"),
            "--promotion",
            str(LAUNCH_ARTIFACTS / "promotion.json"),
            "--drift",
            str(LAUNCH_ARTIFACTS / "drift_winner_vs_base.json"),
            "--ref-summary",
            str(LAUNCH_ARTIFACTS / "final_exam_qwen3_8b_base.json"),
            "--out",
            str(out_file),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
    rec = json.loads(out_file.read_text(encoding="utf-8"))
    assert rec["schema"] == "trialproof-run-v1"
    assert rec["delta_pts"] == 5.4077
    assert rec["paired_stats"]["promote"] is True
    assert rec["reference_model"]["gap_closed_frac"] > 0.71
    assert rec["malleability_per_tv"] > 100.0
    assert rec["pinsker_looseness_x"] > 7.9

    # Direct library helper smoke check.
    direct = build_trialproof_record(
        base_summary={"accuracy": 0.5, "n": 100},
        cand_summary={"accuracy": 0.75, "n": 100},
        drift={"tv_vs_base": 0.05, "kl_vs_base": 0.2},
    )
    assert direct["error_reduction_ratio"] == 0.5
    assert direct["malleability_per_tv"] == 500.0


def test_default_spider_loader_skips_non_test_splits_for_hf_validation_only() -> None:
    from durer.tasks.spider import _default_spider_loader

    assert list(_default_spider_loader("train")) == []
    assert list(_default_spider_loader("dev")) == []


def test_spider_grades_empty_ddl_with_8_non_vacuous_worlds() -> None:
    task = SpiderText2SQLTask.from_rows(
        train_rows=[],
        test_rows=[
            {
                "question": "How many heads of the departments are older than 56 ?",
                "context": "CREATE TABLE head (age INTEGER)",
                "answer": "SELECT COUNT(*) FROM head WHERE age > 56",
            }
        ],
        worlds=8,
    )
    rows = task.splits(seed=0)["test"]
    assert len(rows) == 1
    ex = rows[0]
    assert task.is_correct(ex, "```sql\nSELECT COUNT(*) FROM head WHERE age > 56\n```")
    assert not task.is_correct(ex, "```sql\nSELECT COUNT(*) FROM head\n```")
