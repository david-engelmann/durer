"""Deterministic synthetic multi-step integer arithmetic Task plugin (zero downloads)."""

from __future__ import annotations

import random
from typing import Any

from durer.tasks.base import apply_chat_prompt
from durer.tasks.gsm8k import (
    SYSTEM_INSTRUCTION,
    extract_completion_answer,
    extract_reference_answer,
)
from durer.tasks.gsm8k import is_correct as gsm8k_is_correct
from durer.train.splits import apply_split_manifest, build_split_manifest


def _generate_examples(
    *,
    count: int,
    rng: random.Random,
    prefix: str,
) -> list[dict[str, Any]]:
    examples: list[dict[str, Any]] = []
    for i in range(count):
        a = rng.randint(11, 99)
        b = rng.randint(3, 19)
        c = rng.randint(10, 99)
        d = rng.randint(1, 50)
        prod = a * b
        total = prod + c - d
        examples.append(
            {
                "idx": i,
                "id": f"{prefix}:{i}",
                "question": f"Compute ({a} * {b}) + {c} - {d}.",
                "answer": f"{a} * {b} = {prod}; {prod} + {c} - {d} = {total}.\n#### {total}",
            }
        )
    return examples


class SyntheticArithmeticTask:
    """Offline synthetic integer arithmetic Task plugin for zero-network tests and dry runs."""

    name: str = "arithmetic"
    max_new_tokens: int = 128
    grader_version: str = "v1"

    def __init__(
        self,
        *,
        train_size: int = 200,
        dev_size: int = 60,
        anchor_size: int = 16,
        test_size: int = 100,
    ) -> None:
        self.train_size = train_size
        self.dev_size = dev_size
        self.anchor_size = anchor_size
        self.test_size = test_size

    def split_manifest_and_splits(
        self, *, seed: int = 0
    ) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
        rng = random.Random(0xA171C + seed)
        train_all = _generate_examples(
            count=self.train_size + self.dev_size + self.anchor_size,
            rng=rng,
            prefix="train",
        )
        test_all = _generate_examples(count=self.test_size, rng=rng, prefix="test")
        manifest = build_split_manifest(
            self.name,
            train_all,
            test_all,
            seed=seed,
            dev_size=self.dev_size,
            anchor_size=self.anchor_size,
        )
        return manifest, apply_split_manifest(manifest, train_all, test_all)

    def split_manifest(self, *, seed: int = 0) -> dict[str, Any]:
        manifest, _ = self.split_manifest_and_splits(seed=seed)
        return manifest

    def splits(self, *, seed: int = 0) -> dict[str, list[dict[str, Any]]]:
        _, splits_map = self.split_manifest_and_splits(seed=seed)
        return splits_map

    def render_prompt(self, example: dict[str, Any], tokenizer: Any) -> str:
        return apply_chat_prompt(tokenizer, SYSTEM_INSTRUCTION, str(example["question"]))

    def extract_reference(self, example: dict[str, Any]) -> str:
        return extract_reference_answer(str(example["answer"]))

    def extract_prediction(self, completion: str) -> str | None:
        return extract_completion_answer(completion)

    def is_correct(self, example: dict[str, Any], completion: str) -> bool:
        return gsm8k_is_correct(completion, str(example["answer"]))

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
