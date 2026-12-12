"""Training/eval package `durer.train` with lazy exports.

Submodules are imported on first attribute access (PEP 562) so that running
`python -m durer.train.<module>` never triggers runpy double-import warnings and
importing `durer.train` never pulls in torch/transformers.
"""

from __future__ import annotations

import importlib
from typing import Any

_EXPORTS: dict[str, str] = {
    "DEFAULT_KL_BUDGET": "durer.train.gate",
    "KL_BUDGET_SOURCE": "durer.train.gate",
    "promotion_decision": "durer.train.gate",
    "filter_zero_signal_groups": "durer.train.grpo_math",
    "group_advantages": "durer.train.grpo_math",
    "k3_kl": "durer.train.grpo_math",
    "token_level_pg_loss_weights": "durer.train.grpo_math",
    "SYSTEM_INSTRUCTION": "durer.train.gsm8k",
    "build_messages": "durer.train.gsm8k",
    "extract_completion_answer": "durer.train.gsm8k",
    "extract_reference_answer": "durer.train.gsm8k",
    "is_correct": "durer.train.gsm8k",
    "normalize_number": "durer.train.gsm8k",
    "final_info": "durer.train.select_checkpoint",
    "select_checkpoint": "durer.train.select_checkpoint",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    module_name = _EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module 'durer.train' has no attribute {name!r}")
    value = getattr(importlib.import_module(module_name), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_EXPORTS))
