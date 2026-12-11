"""GSM8K prompt formatting, canonical numeric answer extraction, and dataset loading."""

from __future__ import annotations

import random
import re
from decimal import Decimal, InvalidOperation
from typing import Any

SYSTEM_INSTRUCTION = (
    "Solve the math problem step by step. "
    "On the last line write the final answer as '#### <number>'."
)

_NUMBER_RE = re.compile(r"-?\$?\d[\d,]*(?:\.\d+)?")


def normalize_number(s: str) -> str | None:
    """Normalize a numeric string via Decimal (`18.50` -> `18.5`, `$1,234.0` -> `1234`)."""
    cleaned = s.strip().replace(",", "").replace("$", "").replace(" ", "")
    if not cleaned:
        return None
    try:
        dec = Decimal(cleaned)
    except InvalidOperation:
        return None
    if not dec.is_finite():
        return None
    if dec == 0:
        return "0"
    normalized = dec.normalize()
    text = f"{normalized:f}"
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return "0" if text == "-0" else text


def extract_reference_answer(answer_text: str) -> str:
    """Extract and normalize the ground-truth numeric answer after `####`."""
    if "####" not in answer_text:
        raise ValueError("Reference answer missing '####' marker")
    tail = answer_text.rsplit("####", 1)[1]
    match = _NUMBER_RE.search(tail)
    if match is None:
        raise ValueError(f"No numeric answer found after '####' in {tail!r}")
    norm = normalize_number(match.group(0))
    if norm is None:
        raise ValueError(f"Unparsable reference answer {match.group(0)!r}")
    return norm


def extract_completion_answer(text: str) -> str | None:
    """Extract normalized final number, stripping `</think>` reasoning tags if present."""
    think_end = text.rfind("</think>")
    if think_end != -1:
        text = text[think_end + len("</think>") :]

    if "####" in text:
        tail = text.rsplit("####", 1)[1]
        match = _NUMBER_RE.search(tail)
        return normalize_number(match.group(0)) if match is not None else None

    matches = _NUMBER_RE.findall(text)
    if not matches:
        return None
    return normalize_number(matches[-1])


def is_correct(completion: str, reference_answer_text: str) -> bool:
    """Check whether a model completion matches the GSM8K reference answer."""
    pred = extract_completion_answer(completion)
    if pred is None:
        return False
    return pred == extract_reference_answer(reference_answer_text)


def build_messages(question: str) -> list[dict[str, str]]:
    """Format a GSM8K question into system + user chat messages."""
    return [
        {"role": "system", "content": SYSTEM_INSTRUCTION},
        {"role": "user", "content": question},
    ]


def render_prompt(tokenizer: Any, question: str) -> str:
    """Apply chat template with `enable_thinking=False` fallback for older templates."""
    msgs = build_messages(question)
    try:
        return str(
            tokenizer.apply_chat_template(
                msgs,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        )
    except TypeError:
        return str(
            tokenizer.apply_chat_template(
                msgs,
                tokenize=False,
                add_generation_prompt=True,
            )
        )


def count_generated_tokens(
    comp_ids: list[int],
    eos_id: int | None,
    pad_id: int | None,
) -> tuple[int, bool]:
    """Count generated tokens up to EOS/pad and detect max-new-tokens truncation."""
    if not comp_ids:
        return 0, False
    for idx, tok_id in enumerate(comp_ids):
        if eos_id is not None and tok_id == eos_id:
            return idx + 1, False
        if pad_id is not None and tok_id == pad_id and pad_id != eos_id:
            return idx, False
    return len(comp_ids), True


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
            "question": str(ds[i]["question"]),
            "answer": str(ds[i]["answer"]),
        }
        for i in indices
    ]
