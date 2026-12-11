"""Pure-Python exports for `durer.train` (torch/transformers remain lazily imported)."""

from durer.train.gate import DEFAULT_KL_BUDGET, KL_BUDGET_SOURCE, promotion_decision
from durer.train.grpo_math import (
    filter_zero_signal_groups,
    group_advantages,
    k3_kl,
    token_level_pg_loss_weights,
)
from durer.train.gsm8k import (
    SYSTEM_INSTRUCTION,
    build_messages,
    extract_completion_answer,
    extract_reference_answer,
    is_correct,
    normalize_number,
)
from durer.train.select_checkpoint import final_info, select_checkpoint

__all__ = [
    "DEFAULT_KL_BUDGET",
    "KL_BUDGET_SOURCE",
    "SYSTEM_INSTRUCTION",
    "build_messages",
    "extract_completion_answer",
    "extract_reference_answer",
    "filter_zero_signal_groups",
    "final_info",
    "group_advantages",
    "is_correct",
    "k3_kl",
    "normalize_number",
    "promotion_decision",
    "select_checkpoint",
    "token_level_pg_loss_weights",
]
