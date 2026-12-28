"""Pure-Python unit tests for Harmony/reasoning TPL-1 extraction & KL/TV early-stop guards."""

from __future__ import annotations

import inspect

import pytest

from durer.tasks.tpl1_dsl import TrialproofDSLTask, eval_tpl1_program
from durer.train import grpo


def _sample_task_and_example() -> tuple[TrialproofDSLTask, dict]:
    task = TrialproofDSLTask()
    ref = "WHEN score >= 80 AND tier == gold => MUL 3; ELSE => CLAMP 10 200"
    test_cases = [
        {
            "input": {
                "score": 85,
                "age": 30,
                "amount": 100,
                "tier": "gold",
                "region": "eu",
                "flagged": False,
            },
            "expected": eval_tpl1_program(
                ref,
                {
                    "score": 85,
                    "age": 30,
                    "amount": 100,
                    "tier": "gold",
                    "region": "eu",
                    "flagged": False,
                },
            ),
        },
        {
            "input": {
                "score": 40,
                "age": 22,
                "amount": 5,
                "tier": "silver",
                "region": "us",
                "flagged": False,
            },
            "expected": eval_tpl1_program(
                ref,
                {
                    "score": 40,
                    "age": 22,
                    "amount": 5,
                    "tier": "silver",
                    "region": "us",
                    "flagged": False,
                },
            ),
        },
    ]
    return task, {"reference_program": ref, "test_cases": test_cases}


def test_tpl1_extract_clean_and_reasoning_tags() -> None:
    task, ex = _sample_task_and_example()
    ref = ex["reference_program"]

    assert task._extract_program(ref) == ref
    assert task.is_correct(ex, ref)

    think_wrapped = f"<think>Let me analyze the policy rules carefully.</think>\n{ref}"
    assert task._extract_program(think_wrapped) == ref
    assert task.is_correct(ex, think_wrapped)

    thought_wrapped = f"<thought>Checking CLAMP order and predicates.</thought>\n{ref}"
    assert task._extract_program(thought_wrapped) == ref
    assert task.is_correct(ex, thought_wrapped)

    delim_wrapped = f"<|thought|>scratch<|/thought|>\n{ref}<|eot_id|>"
    assert task._extract_program(delim_wrapped) == ref
    assert task.is_correct(ex, delim_wrapped)


def test_tpl1_extract_harmony_final_channel() -> None:
    task, ex = _sample_task_and_example()
    ref = ex["reference_program"]

    harmony = (
        "<|channel|>analysis<|message|>Drafting rules... "
        "WHEN score >= 1 => SET 0; ELSE => SET 0<|end|>"
        "<|start|>assistant<|channel|>final<|message|>"
        f"{ref}<|return|>"
    )
    assert task._extract_program(harmony) == ref
    assert task.is_correct(ex, harmony)
    assert task.reward(ex, harmony) == 1.0


def test_tpl1_extract_fenced_block_and_trailing_prose() -> None:
    task, ex = _sample_task_and_example()
    ref = ex["reference_program"]

    fenced = f"Here is the policy:\n```tpl1\n{ref}\n```\nThis satisfies all cases."
    assert task._extract_program(fenced) == ref
    assert task.is_correct(ex, fenced)

    noisy_line = f"Answer:\n{ref}\nExplanation: gold scores multiply by 3."
    assert task._extract_program(noisy_line) == ref
    assert task.is_correct(ex, noisy_line)

    inline_noise = f"Policy is {ref} because of tier priority."
    assert task._extract_program(inline_noise) == ref
    assert task.is_correct(ex, inline_noise)


def test_tpl1_extract_rejects_malformed_completions() -> None:
    task, ex = _sample_task_and_example()
    for bad in (
        "",
        "Sorry, I cannot write a TPL-1 program.",
        "WHEN score >= 80 => SET 1",  # missing mandatory ELSE
        "<|channel|>final<|message|>WHEN badfield == 1 => SET 2; ELSE => SET 0<|return|>",
    ):
        assert not task.is_correct(ex, bad)
        assert task.reward(ex, bad) == 0.0


def test_should_stop_on_drift_caps() -> None:
    # Neither cap set
    assert grpo.should_stop_on_drift_caps(0.9, 0.5, None, None) == (True, False, False)
    # Within both KL and TV caps
    assert grpo.should_stop_on_drift_caps(0.35, 0.055, 0.430336, 0.068) == (True, False, False)
    # Exceeding KL cap only (gemma-4-E4B-it case: 0.4861 > 0.430336)
    assert grpo.should_stop_on_drift_caps(0.4861, 0.0548, 0.430336, 0.068) == (False, False, True)
    # Exceeding TV cap only
    assert grpo.should_stop_on_drift_caps(0.30, 0.082, 0.430336, 0.068) == (False, True, False)
    # Exceeding both caps
    assert grpo.should_stop_on_drift_caps(0.464, 0.1087, 0.430336, 0.068) == (False, True, True)
    # Missing measurements never falsely trigger
    assert grpo.should_stop_on_drift_caps(None, None, 0.430336, 0.068) == (True, False, False)


def test_grpo_exposes_stop_on_kl_cap_parameter_and_flag() -> None:
    sig = inspect.signature(grpo.run_grpo)
    assert "stop_on_kl_cap" in sig.parameters
    assert sig.parameters["stop_on_kl_cap"].default is None

    # Exercise argparse registration without running training
    captured: dict = {}

    def _fake_run_grpo(**kwargs):
        captured.update(kwargs)
        return {}

    monkeypatch = pytest.MonkeyPatch()
    try:
        monkeypatch.setattr(grpo, "run_grpo", _fake_run_grpo)
        rc = grpo.main(["--stop-on-kl-cap", "0.430336"])
    finally:
        monkeypatch.undo()
    assert rc == 0
    assert captured["stop_on_kl_cap"] == pytest.approx(0.430336)
