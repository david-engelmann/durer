"""Offline unit tests for PR-078b: high-power MBPP retention battery (`code_mbpp`)."""

from __future__ import annotations

import json
from pathlib import Path

from durer.tasks import get_task
from durer.tasks.code_mbpp import CodeMBPPTask
from durer.train.gate import retention_decision


def _mbpp_rows() -> list[dict[str, object]]:
    return [
        {
            "task_id": 1,
            "text": "Write a function to add two numbers.",
            "code": "def add(a, b): return a + b",
            "test_setup_code": "",
            "test_list": ["assert add(1, 2) == 3", "assert add(-1, 1) == 0"],
        },
        {
            "task_id": 2,
            "text": "Write a function to square a number.",
            "code": "def sq(x): return x * x",
            "test_setup_code": "",
            "test_list": ["assert sq(3) == 9", "assert sq(0) == 0"],
        },
        {
            "task_id": 3,
            "text": "Write a function returning list length.",
            "code": "def length(xs): return len(xs)",
            "test_setup_code": "",
            "test_list": ["assert length([1, 2]) == 2"],
        },
    ]


def test_code_mbpp_offline_grading_and_ast_block() -> None:
    rows = _mbpp_rows()
    task = CodeMBPPTask.from_rows(rows, rows, dev_size=1, anchor_size=1)
    splits = task.splits(seed=0)
    assert len(splits["test"]) == 3
    add_ex = splits["test"][0]
    assert "assert add(1, 2) == 3" in add_ex["question"]
    assert task.is_correct(add_ex, "```python\ndef add(a, b):\n    return a + b\n```")
    assert not task.is_correct(add_ex, "```python\ndef add(a, b):\n    return a - b\n```")
    assert not task.is_correct(
        add_ex, "```python\nimport os\ndef add(a, b):\n    return a + b\n```"
    )
    assert task.reward(add_ex, "```python\ndef add(a, b):\n    return a + b\n```") == 1.0
    assert get_task("code_mbpp").name == "code_mbpp"


def test_code_mbpp_pairs_distinct_problems_in_retention(tmp_path: Path) -> None:
    base = tmp_path / "base.jsonl"
    cand = tmp_path / "cand.jsonl"
    base_rows = [{"id": f"mbpp:{i}", "question": f"prob {i}", "correct": True} for i in range(100)]
    cand_rows = [
        {"id": f"mbpp:{i}", "question": f"prob {i}", "correct": i >= 12} for i in range(100)
    ]
    base.write_text("\n".join(json.dumps(r) for r in base_rows) + "\n", encoding="utf-8")
    cand.write_text("\n".join(json.dumps(r) for r in cand_rows) + "\n", encoding="utf-8")
    res = retention_decision(base, cand, max_drop=0.05)
    assert res["n_unique"] == 100
    assert res["losses"] == 12
    assert res["wins"] == 0
    assert res["pass"] is False
