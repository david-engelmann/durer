"""Reward-gated minimal-repair teacher distillation & hindsight relabeling (`PR-086`, `PR-059`).

On `0/G` dead prompts (where every student rollout fails), an open-weight Apache-2.0
teacher proposes a minimal repair guided by execution feedback; the repair is accepted
ONLY when deterministic `task.score(example, candidate)` passes.
"""

from __future__ import annotations

from typing import Any


def propose_verified_minimal_repair(
    teacher_client: Any,
    task: Any,
    example: dict[str, Any],
    *,
    failed_completion: str,
    feedback_text: str | None = None,
    teacher_model: str,
    max_tokens: int = 256,
    temperature: float = 0.2,
    max_feedback_chars: int = 600,
) -> str | None:
    """Ask `teacher_client` for a minimal repair and return it ONLY if `task.score` passes."""
    q_text = str(example.get("question", "")).strip()
    hints: list[str] = [f"Task:\n{q_text}"]
    if failed_completion.strip():
        hints.append(f"Failed attempt:\n{failed_completion.strip()[:max_feedback_chars]}")
    if feedback_text and feedback_text.strip():
        hints.append(f"Execution error/feedback:\n{feedback_text.strip()[:max_feedback_chars]}")
    hints.append(
        "Return ONLY a minimally repaired final answer that fixes the failure above. "
        "No explanation or extra prose."
    )
    prompt = "\n\n".join(hints)

    sys_prompt = getattr(task, "system_instruction", None)
    if sys_prompt is None and "SYSTEM_INSTRUCTION" in type(task).__dict__:
        sys_prompt = str(type(task).__dict__["SYSTEM_INSTRUCTION"])

    batches = teacher_client.generate_batch(
        [prompt],
        model=teacher_model,
        n=1,
        max_tokens=int(max_tokens),
        temperature=float(temperature),
        system_prompt=sys_prompt,
    )
    if not batches or not batches[0]:
        return None
    candidate = str(batches[0][0]).strip()
    if not candidate:
        return None
    is_correct_fn = getattr(task, "is_correct", None)
    if callable(is_correct_fn):
        passed = bool(is_correct_fn(example, candidate))
    else:
        try:
            passed = bool(task.score(example, candidate))
        except TypeError:
            passed = bool(task.score(candidate, example))
    return candidate if passed else None


def build_hindsight_example(
    task: Any,
    example: dict[str, Any],
    completion: str,
) -> dict[str, Any] | None:
    """Deterministically relabel a cleanly executing completion as a hindsight example (`PR-059`).

    Requires `task.execution_key(example, completion)` to return a non-empty key
    representing a valid execution outcome distinct from syntax/runtime failures.
    """
    exec_key_fn = getattr(task, "execution_key", None)
    if not callable(exec_key_fn):
        return None
    key = exec_key_fn(example, completion)
    if key is None or (isinstance(key, str) and not key.strip()):
        return None
    return {
        "source_id": example.get("id"),
        "task": getattr(task, "name", "unknown"),
        "question": example.get("question"),
        "answer": completion.strip(),
        "hindsight_key": str(key),
        "origin": "hindsight_relabel",
    }
