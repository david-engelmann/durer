"""GSM8K task plugin backed by Rust `durer._native` numeric normalization and scoring."""

from __future__ import annotations

import random
from typing import Any

from durer import _native
from durer.tasks.base import apply_chat_prompt, count_generated_tokens
from durer.train.splits import apply_split_manifest, build_split_manifest

SYSTEM_INSTRUCTION = (
    "Solve the math problem step by step. "
    "On the last line write the final answer as '#### <number>'."
)


def normalize_number(s: str) -> str | None:
    """Normalize a numeric string (`18.50` -> `18.5`, `$1,234.0` -> `1234`) via Rust."""
    res: str | None = _native.normalize_number(s)
    return res


def extract_reference_answer(answer_text: str) -> str:
    """Extract and normalize the ground-truth numeric answer after `####` via Rust."""
    return str(_native.extract_reference_answer(answer_text))


def extract_completion_answer(text: str) -> str | None:
    """Extract normalized final number, stripping `</think>` reasoning tags if present, via Rust."""
    res: str | None = _native.extract_completion_answer(text)
    return res


def is_correct(completion: str, reference_answer_text: str) -> bool:
    """Check whether a model completion matches the GSM8K reference answer via Rust."""
    return bool(_native.is_gsm8k_correct(completion, reference_answer_text))


def build_messages(question: str) -> list[dict[str, str]]:
    """Format a GSM8K question into system + user chat messages."""
    return [
        {"role": "system", "content": SYSTEM_INSTRUCTION},
        {"role": "user", "content": question},
    ]


def render_prompt(tokenizer: Any, question: str) -> str:
    """Apply chat template with `enable_thinking=False` fallback for older templates."""
    return apply_chat_prompt(tokenizer, SYSTEM_INSTRUCTION, question)


def load_split(
    split: str,
    limit: int | None = None,
    seed: int = 0,
    exclude_tail: int = 0,
) -> list[dict[str, Any]]:
    """Load `openai/gsm8k` (`main`) lazily with optional seeded subsampling and tail exclusion."""
    from datasets import load_dataset

    ds = load_dataset("openai/gsm8k", "main", split=split)
    available = len(ds) - exclude_tail
    if available < 0:
        raise ValueError(f"exclude_tail={exclude_tail} exceeds split size {len(ds)}")
    if limit is not None:
        if limit > available:
            raise ValueError(f"limit={limit} exceeds available examples {available}")
        indices = sorted(random.Random(seed).sample(range(available), limit))
    else:
        indices = list(range(available))

    return [
        {
            "idx": i,
            "id": f"{split}:{i}",
            "question": str(ds[i]["question"]),
            "answer": str(ds[i]["answer"]),
        }
        for i in indices
    ]


class GSM8KTask:
    """GSM8K verifiable math-reasoning Task plugin."""

    name: str = "gsm8k"
    max_new_tokens: int = 384
    grader_version: str = "v1"

    def split_manifest_and_splits(
        self,
        *,
        seed: int = 0,
        dev_size: int = 500,
        anchor_size: int = 32,
        exclude_tail: int = 0,
    ) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
        """Load GSM8K splits with deterministic manifest and isolated `test`."""
        train_all = load_split("train")
        test_all = load_split("test")
        manifest = build_split_manifest(
            self.name,
            train_all,
            test_all,
            seed=seed,
            dev_size=dev_size,
            anchor_size=anchor_size,
            exclude_tail=exclude_tail,
        )
        return manifest, apply_split_manifest(manifest, train_all, test_all)

    def split_manifest(
        self,
        *,
        seed: int = 0,
        dev_size: int = 500,
        anchor_size: int = 32,
        exclude_tail: int = 0,
    ) -> dict[str, Any]:
        manifest, _ = self.split_manifest_and_splits(
            seed=seed,
            dev_size=dev_size,
            anchor_size=anchor_size,
            exclude_tail=exclude_tail,
        )
        return manifest

    def splits(
        self,
        *,
        seed: int = 0,
        dev_size: int = 500,
        anchor_size: int = 32,
        exclude_tail: int = 0,
    ) -> dict[str, list[dict[str, Any]]]:
        """Load GSM8K splits with anchor/dev carved from `train` and isolated `test`."""
        _, splits_map = self.split_manifest_and_splits(
            seed=seed,
            dev_size=dev_size,
            anchor_size=anchor_size,
            exclude_tail=exclude_tail,
        )
        return splits_map

    def render_prompt(self, example: dict[str, Any], tokenizer: Any) -> str:
        return render_prompt(tokenizer, str(example["question"]))

    def extract_reference(self, example: dict[str, Any]) -> str:
        return extract_reference_answer(str(example["answer"]))

    def extract_prediction(self, completion: str) -> str | None:
        return extract_completion_answer(completion)

    def is_correct(self, example: dict[str, Any], completion: str) -> bool:
        return is_correct(completion, str(example["answer"]))

    def reward(
        self,
        example: dict[str, Any],
        completion: str,
        *,
        truncated: bool = False,
    ) -> float:
        think_end = completion.rfind("</think>")
        tail_text = completion[think_end + len("</think>") :] if think_end != -1 else completion
        if truncated and "####" not in tail_text:
            return 0.0
        return 1.0 if self.is_correct(example, completion) else 0.0


__all__ = [
    "GSM8KTask",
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
