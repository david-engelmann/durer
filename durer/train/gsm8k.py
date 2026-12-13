"""Backward-compatible re-exports from `durer.tasks.gsm8k`."""

from __future__ import annotations

from durer.tasks.gsm8k import (
    SYSTEM_INSTRUCTION,
    build_messages,
    count_generated_tokens,
    extract_completion_answer,
    extract_reference_answer,
    is_correct,
    load_split,
    normalize_number,
    render_prompt,
)

__all__ = [
    "SYSTEM_INSTRUCTION",
    "build_messages",
    "count_generated_tokens",
    "extract_completion_answer",
    "extract_reference_answer",
    "is_correct",
    "load_split",
    "normalize_number",
    "render_prompt",
]
