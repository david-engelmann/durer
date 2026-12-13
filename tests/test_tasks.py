"""Unit tests for the pluggable Task protocol, registry, GSM8K, arithmetic, and JSONL tasks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from durer.tasks import (
    GSM8KTask,
    JsonlTask,
    SyntheticArithmeticTask,
    Task,
    get_task,
    list_tasks,
)


class _DummyTokenizer:
    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        enable_thinking: bool = False,
    ) -> str:
        _ = tokenize, add_generation_prompt, enable_thinking
        return "\n".join(f"{m['role']}: {m['content']}" for m in messages)


def test_task_registry_contains_gsm8k_and_arithmetic() -> None:
    names = list_tasks()
    assert "gsm8k" in names
    assert "arithmetic" in names
    assert isinstance(get_task("gsm8k"), GSM8KTask)
    assert isinstance(get_task("arithmetic"), SyntheticArithmeticTask)
    assert isinstance(get_task("gsm8k"), Task)
    assert isinstance(get_task("arithmetic"), Task)
    with pytest.raises(KeyError, match="Unknown task"):
        get_task("does-not-exist")


def test_gsm8k_task_plugin_prompt_and_reward() -> None:
    task = get_task("gsm8k")
    tok = _DummyTokenizer()
    ex = {"idx": 0, "question": "What is 6 * 7?", "answer": "6 * 7 = 42\n#### 42"}
    prompt = task.render_prompt(ex, tok)
    assert "What is 6 * 7?" in prompt
    assert task.extract_reference(ex) == "42"
    assert task.is_correct(ex, "Thinking...\n#### 42.0") is True
    assert task.reward(ex, "42", truncated=True) == 0.0
    assert task.reward(ex, "Work\n#### 42", truncated=True) == 1.0


def test_synthetic_arithmetic_task_is_deterministic_and_disjoint() -> None:
    task = SyntheticArithmeticTask(train_size=40, dev_size=20, anchor_size=10, test_size=30)
    s1 = task.splits(seed=3)
    s2 = task.splits(seed=3)
    assert s1 == s2
    assert len(s1["train"]) == 40
    assert len(s1["dev"]) == 20
    assert len(s1["anchor"]) == 10
    assert len(s1["test"]) == 30

    seen: set[str] = set()
    for name in ("train", "dev", "anchor", "test"):
        ids = {row["id"] for row in s1[name]}
        assert not (seen & ids), f"Overlap detected in split {name}"
        seen |= ids

    sample = s1["test"][0]
    ref = task.extract_reference(sample)
    assert task.is_correct(sample, f"Reasoning\n#### {ref}") is True
    assert task.reward(sample, f"Reasoning\n#### {ref}", truncated=False) == 1.0
    assert task.reward(sample, f"{ref}", truncated=True) == 0.0
    assert task.is_correct(sample, "#### 999999999") is False


def test_jsonl_task_with_custom_python_verifier(tmp_path: Path) -> None:
    train_p = tmp_path / "train.jsonl"
    test_p = tmp_path / "test.jsonl"
    train_rows = [{"question": f"Return JSON key val={i}", "expected": i} for i in range(12)]
    test_rows = [
        {"question": f"Return JSON key val={100 + i}", "expected": 100 + i} for i in range(4)
    ]
    train_p.write_text("\n".join(json.dumps(r) for r in train_rows) + "\n", encoding="utf-8")
    test_p.write_text("\n".join(json.dumps(r) for r in test_rows) + "\n", encoding="utf-8")

    def _verify(ex: dict[str, Any], completion: str) -> bool:
        try:
            parsed = json.loads(completion)
        except json.JSONDecodeError:
            return False
        return parsed.get("val") == ex["meta"]["expected"]

    task = JsonlTask(
        name="custom-json",
        train_path=train_p,
        test_path=test_p,
        verifier=_verify,
        dev_size=4,
        anchor_size=2,
    )
    assert isinstance(task, Task)
    sp = task.splits(seed=0)
    assert len(sp["train"]) == 6
    assert len(sp["dev"]) == 4
    assert len(sp["anchor"]) == 2
    assert len(sp["test"]) == 4
    assert task.is_correct(sp["test"][0], '{"val": 100}') is True
    assert task.is_correct(sp["test"][0], '{"val": 101}') is False


def test_openai_gsm8k_literal_confined_to_task_plugin() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    offenders: list[str] = []
    for path in sorted((repo_root / "durer").rglob("*.py")):
        rel = path.relative_to(repo_root).as_posix()
        if rel == "durer/tasks/gsm8k.py":
            continue
        if "openai/gsm8k" in path.read_text(encoding="utf-8"):
            offenders.append(rel)
    assert not offenders, f"'openai/gsm8k' found outside durer/tasks/gsm8k.py: {offenders}"
