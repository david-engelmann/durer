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
from durer.tasks.base import (
    JsonlTask,
    Task,
    apply_chat_prompt,
    count_generated_tokens,
    decode_final_completion,
)
from durer.tasks.code_mbpp import CodeMBPPTask
from durer.tasks.code_pytest import CodePytestTask
from durer.tasks.gsm8k import GSM8KTask
from durer.tasks.spider import SpiderText2SQLTask
from durer.tasks.text2sql import Text2SQLTask
from durer.tasks.tpl1_dsl import TrialproofDSLTask, TrialproofDSLV2Task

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
# Task for new runs (PR-047). Against `text2sql` it has 2k dev rows, a 35k held-out pool cut
# into single-use test slices, no rows that a query ignoring the question would pass (27%
# upstream), no rows whose reference query failed the audit (15% of the rest), and grading on
# 8 extra databases (one database passes 55% of broken queries).
register_task(
    Text2SQLTask(
        name="text2sql_heldout",
        dev_size=2000,
        anchor_size=512,
        heldout_size=35_000,
        drop_vacuous=True,
        drop_wrong_references=True,
        worlds=8,
    )
)
# Sealed final exam (PR-079): the ~2,330 clean rows no prior run has read
# (478 leftover train-pool rows + 1,852 upstream test rows past the first 1,000).
register_task(
    Text2SQLTask(
        name="text2sql_final_exam",
        dev_size=2000,
        anchor_size=512,
        heldout_size=35_000,
        test_size=0,
        drop_vacuous=True,
        drop_wrong_references=True,
        worlds=8,
        final_exam=True,
        skip_upstream_test=1000,
        sealed=True,
    )
)
register_task(SpiderText2SQLTask())
register_task(CodePytestTask())
register_task(CodeMBPPTask())
register_task(TrialproofDSLTask())
register_task(TrialproofDSLV2Task())

__all__ = [
    "CodeMBPPTask",
    "CodePytestTask",
    "GSM8KTask",
    "JsonlTask",
    "SpiderText2SQLTask",
    "SyntheticArithmeticTask",
    "TASK_REGISTRY",
    "Task",
    "Text2SQLTask",
    "TrialproofDSLTask",
    "TrialproofDSLV2Task",
    "apply_chat_prompt",
    "azr_proposer_reward",
    "build_frontier_curriculum",
    "count_generated_tokens",
    "decode_final_completion",
    "evaluate_frontier_stats",
    "get_task",
    "list_tasks",
    "register_task",
    "synthesize_azr_code_examples",
    "synthesize_azr_sql_examples",
]
