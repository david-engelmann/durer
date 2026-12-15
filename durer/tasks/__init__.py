"""Task plugin registry for Durer evaluation, RL training, and gating."""

from __future__ import annotations

from durer.tasks.arithmetic import SyntheticArithmeticTask
from durer.tasks.azr_synth import (
    azr_proposer_reward,
    build_frontier_curriculum,
    evaluate_frontier_stats,
    synthesize_azr_code_examples,
    synthesize_azr_sql_examples,
)
from durer.tasks.base import JsonlTask, Task, apply_chat_prompt, count_generated_tokens
from durer.tasks.code_pytest import CodePytestTask
from durer.tasks.gsm8k import GSM8KTask
from durer.tasks.text2sql import Text2SQLTask

TASK_REGISTRY: dict[str, Task] = {}


def register_task(task: Task) -> Task:
    """Register a `Task` implementation under `task.name`."""
    TASK_REGISTRY[task.name] = task
    return task


def get_task(name: str) -> Task:
    """Fetch a registered `Task` plugin by name."""
    if name not in TASK_REGISTRY:
        available = ", ".join(sorted(TASK_REGISTRY))
        raise KeyError(f"Unknown task {name!r}; registered tasks: {available}")
    return TASK_REGISTRY[name]


def list_tasks() -> list[str]:
    """Return sorted names of all registered tasks."""
    return sorted(TASK_REGISTRY)


register_task(GSM8KTask())
register_task(SyntheticArithmeticTask())
register_task(Text2SQLTask())
register_task(CodePytestTask())

__all__ = [
    "CodePytestTask",
    "GSM8KTask",
    "JsonlTask",
    "SyntheticArithmeticTask",
    "TASK_REGISTRY",
    "Task",
    "Text2SQLTask",
    "apply_chat_prompt",
    "azr_proposer_reward",
    "build_frontier_curriculum",
    "count_generated_tokens",
    "evaluate_frontier_stats",
    "get_task",
    "list_tasks",
    "register_task",
    "synthesize_azr_code_examples",
    "synthesize_azr_sql_examples",
]
