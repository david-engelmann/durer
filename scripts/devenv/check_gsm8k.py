#!/usr/bin/env python3
"""GSM8K (openai/gsm8k, main) dataset check and answer extraction helper."""

from __future__ import annotations

import re
import sys

_NUM = r"-?\$?\d[\d,]*(?:\.\d+)?"


def _clean(num: str) -> str:
    s = num.replace(",", "").replace("$", "").strip()
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return s


def extract_final_answer(text: str) -> str | None:
    """Reference answers: the number after '####'. Completions: the last number."""
    if text is None:
        return None
    if "####" in text:
        m = re.search(_NUM, text.split("####")[-1])
        if m:
            return _clean(m.group(0))
    nums = re.findall(_NUM, text)
    return _clean(nums[-1]) if nums else None


def _self_test() -> None:
    assert extract_final_answer("so 48 + 24 = 72\n#### 72") == "72"
    assert extract_final_answer("#### 1,234") == "1234"
    assert extract_final_answer("She pays $18.00 in total, then 3 more.") == "3"
    assert extract_final_answer("The answer is -5.") == "-5"
    assert extract_final_answer("costs $18.50") == "18.5"
    assert extract_final_answer("no numbers here") is None


def main() -> int:
    from datasets import load_dataset

    _self_test()
    ds = load_dataset("openai/gsm8k", "main")
    for split in ds:
        print(f"[split] {split}: {len(ds[split])}")
    ex = ds["train"][0]
    print("[example] question:", ex["question"])
    print("[example] answer:", ex["answer"])
    print("[example] extracted:", extract_final_answer(ex["answer"]))
    bad = sum(extract_final_answer(r["answer"]) is None for r in ds["test"])
    print(f"[check] test references without extractable answer: {bad}")
    if bad:
        return 1
    print("GSM8K_OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
