"""Grader vacuity probe: score deliberately wrong answers and veto graders that accept them.

A row that passes an answer written without reading its question gives RL a free reward
and the gate a free "gain". The probe sends three kinds of wrong answers through a grader:

- `structural`: empty text, a refusal, an empty code block. No grader may ever accept one.
- `guess`: fixed answers that ignore the question (`SELECT 1`, `#### 0`) and the question
  echoed back. Tasks add their own with a `vacuity_probes` attribute.
- `swapped`: the reference answer of a different row.

An occasional guess or swapped hit can be a correct guess, so those two are vetoed on
the share of rows that accept one.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from typing import Any

DEFAULT_MAX_GUESS_RATE = 0.05
MIN_WRONG_ANSWERS = 20

_STRUCTURAL_PROBES: tuple[str, ...] = ("", "   \n", "I don't know.", "```\n```", "####")
_CONSTANT_PROBES: tuple[str, ...] = ("#### 0", "#### 1", "```python\npass\n```")


def constant_probes(task: Any) -> tuple[str, ...]:
    """Return every fixed guess to try on `task`."""
    return (*_CONSTANT_PROBES, *tuple(getattr(task, "vacuity_probes", ())))


def is_vacuous_example(task: Any, example: dict[str, Any]) -> bool:
    """Return whether an answer that ignores the question passes `example`."""
    return any(task.is_correct(example, p) for p in (*_STRUCTURAL_PROBES, *constant_probes(task)))


def probe_grader(
    task: Any,
    examples: Sequence[dict[str, Any]],
    *,
    seed: int = 0,
    swaps_per_example: int = 2,
    max_guess_rate: float = DEFAULT_MAX_GUESS_RATE,
) -> dict[str, Any]:
    """Run wrong answers (and each row's own reference) through `task.is_correct`."""
    if len(examples) < 2:
        raise ValueError("probe_grader needs at least two examples")
    rng = random.Random(seed)
    refs = [task.extract_reference(ex) for ex in examples]
    constants = constant_probes(task)
    accepted: dict[str, list[str]] = {"structural": [], "guess": [], "swapped": []}
    n_wrong = 0
    n_reference_ok = 0

    for i, ex in enumerate(examples):
        row_id = str(ex.get("id", i))
        n_reference_ok += bool(task.is_correct(ex, str(ex["answer"])))
        others = [j for j in range(len(examples)) if refs[j] != refs[i]]
        swaps = [
            str(examples[j]["answer"])
            for j in rng.sample(others, min(swaps_per_example, len(others)))
        ]
        batches = {
            "structural": _STRUCTURAL_PROBES,
            "guess": [*constants, str(ex.get("question", ""))],
            "swapped": swaps,
        }
        for kind, probes in batches.items():
            n_wrong += len(probes)
            if any(task.is_correct(ex, p) for p in probes):
                accepted[kind].append(row_id)

    n = len(examples)
    rates = {kind: len(ids) / n for kind, ids in accepted.items()}
    reasons = []
    if n_wrong < MIN_WRONG_ANSWERS:
        reasons.append(f"only {n_wrong} wrong answers tried, need {MIN_WRONG_ANSWERS}")
    if n_reference_ok < n:
        reasons.append(f"{n - n_reference_ok} of {n} reference answers were rejected")
    if accepted["structural"]:
        reasons.append(f"{len(accepted['structural'])} of {n} rows accept an empty answer")
    for kind in ("guess", "swapped"):
        if rates[kind] > max_guess_rate:
            reasons.append(
                f"{rates[kind]:.1%} of rows accept a {kind} wrong answer (max {max_guess_rate:.1%})"
            )
    return {
        "schema": "durer-grader-probe-v1",
        "task": task.name,
        "n_examples": n,
        "n_wrong_answers": n_wrong,
        "accept_rates": rates,
        "accepted_ids": {kind: ids[:20] for kind, ids in accepted.items()},
        "max_guess_rate": max_guess_rate,
        "reasons": reasons,
        "passed": not reasons,
    }
