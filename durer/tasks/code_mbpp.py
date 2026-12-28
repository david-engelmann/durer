"""High-power sandboxed Python retention battery (`code_mbpp`, PR-078b).

Loads `google-research-datasets/mbpp` (`full` config: 500 distinct test problems) and
grades each candidate with the same AST allowlist and isolated `-I` subprocess runner
used by `code_pytest`.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

from durer.tasks.base import apply_chat_prompt
from durer.tasks.code_pytest import (
    SYSTEM_INSTRUCTION,
    VACUOUS_PYTHON_PROBES,
    audit_python_ast,
    extract_python_code,
    is_python_correct,
    run_sandboxed_python_tests,
)
from durer.train.splits import apply_split_manifest, build_split_manifest


def _build_mbpp_example(raw: dict[str, Any], idx: int, prefix: str) -> dict[str, Any]:
    task_id = raw.get("task_id", idx)
    prompt_text = str(raw["text"]).strip()
    tests = [str(t).strip() for t in raw.get("test_list", []) if str(t).strip()]
    setup = str(raw.get("test_setup_code", "") or "").strip()
    example_assert = f"\n\nExample test:\n```python\n{tests[0]}\n```" if tests else ""
    question = f"{prompt_text}{example_assert}"
    test_parts = [setup] if setup else []
    test_parts.extend(tests)
    test_code = "\n".join(test_parts) + "\n"
    return {
        "idx": idx,
        "id": f"{prefix}:mbpp:{task_id}",
        "task_id": int(task_id)
        if isinstance(task_id, int | str) and str(task_id).isdigit()
        else idx,
        "question": question,
        "answer": f"```python\n{str(raw.get('code', '')).strip()}\n```",
        "entry_point": str(raw.get("entry_point", "")),
        "test_code": test_code,
    }


def _default_mbpp_loader(split: str) -> Iterable[dict[str, Any]]:
    from datasets import load_dataset

    if split == "test":
        return load_dataset("google-research-datasets/mbpp", "full", split="test")
    rows: list[dict[str, Any]] = []
    for part in ("train", "validation", "prompt"):
        rows.extend(load_dataset("google-research-datasets/mbpp", "full", split=part))
    return rows


class CodeMBPPTask:
    """500-problem MBPP coding retention battery backed by sandboxed Python execution."""

    name: str = "code_mbpp"
    max_new_tokens: int = 256
    grader_version: str = "v1"
    vacuity_probes: tuple[str, ...] = VACUOUS_PYTHON_PROBES

    def __init__(
        self,
        *,
        train_size: int = 374,
        dev_size: int = 90,
        anchor_size: int = 10,
        test_size: int = 500,
        timeout_s: float = 2.0,
        name: str = "code_mbpp",
        rows_loader: Callable[[str], Iterable[dict[str, Any]]] | None = None,
    ) -> None:
        self.name = name
        self.train_size = train_size
        self.dev_size = dev_size
        self.anchor_size = anchor_size
        self.test_size = test_size
        self.timeout_s = timeout_s
        self._rows_loader = rows_loader or _default_mbpp_loader
        self._cache: dict[tuple[int, int, int, int], tuple[dict[str, Any], dict[str, Any]]] = {}

    @classmethod
    def from_rows(
        cls,
        train_rows: Iterable[dict[str, Any]],
        test_rows: Iterable[dict[str, Any]],
        *,
        dev_size: int = 1,
        anchor_size: int = 1,
        timeout_s: float = 2.0,
    ) -> CodeMBPPTask:
        """Construct an offline MBPP task from in-memory rows for testing."""
        tr_list = list(train_rows)
        te_list = list(test_rows)

        def _loader(split: str) -> Iterable[dict[str, Any]]:
            return tr_list if split == "train" else te_list

        return cls(
            train_size=max(len(tr_list) - dev_size - anchor_size, 1),
            dev_size=dev_size,
            anchor_size=anchor_size,
            test_size=len(te_list),
            timeout_s=timeout_s,
            rows_loader=_loader,
        )

    def _collect(self, split: str, limit: int) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        seen_questions: set[str] = set()
        for raw in self._rows_loader(split):
            if not raw.get("test_list"):
                continue
            ex = _build_mbpp_example(raw, len(out), split)
            if ex["question"] in seen_questions:
                continue
            seen_questions.add(ex["question"])
            out.append(ex)
            if len(out) >= limit:
                break
        return out

    def split_manifest_and_splits(
        self,
        *,
        seed: int = 0,
        dev_size: int | None = None,
        anchor_size: int | None = None,
    ) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
        effective_dev = self.dev_size if dev_size is None else int(dev_size)
        effective_anchor = self.anchor_size if anchor_size is None else int(anchor_size)
        cache_key = (seed, self.train_size, effective_dev, effective_anchor)
        if cache_key in self._cache:
            return self._cache[cache_key]

        train_all = self._collect("train", self.train_size + effective_dev + effective_anchor)
        test_all = self._collect("test", self.test_size)
        manifest = build_split_manifest(
            self.name,
            train_all,
            test_all,
            seed=seed,
            dev_size=min(effective_dev, max(len(train_all) - effective_anchor - 1, 1)),
            anchor_size=min(effective_anchor, max(len(train_all) - 2, 1)),
        )
        splits_map = apply_split_manifest(manifest, train_all, test_all)
        self._cache[cache_key] = (manifest, splits_map)
        return manifest, splits_map

    def split_manifest(self, *, seed: int = 0) -> dict[str, Any]:
        manifest, _ = self.split_manifest_and_splits(seed=seed)
        return manifest

    def splits(self, *, seed: int = 0) -> dict[str, list[dict[str, Any]]]:
        _, splits_map = self.split_manifest_and_splits(seed=seed)
        return splits_map

    def render_prompt(self, example: dict[str, Any], tokenizer: Any) -> str:
        return apply_chat_prompt(tokenizer, SYSTEM_INSTRUCTION, str(example["question"]))

    def extract_reference(self, example: dict[str, Any]) -> str:
        return str(example["answer"])

    def extract_prediction(self, completion: str) -> str | None:
        return extract_python_code(completion)

    def is_correct(self, example: dict[str, Any], completion: str) -> bool:
        return is_python_correct(example, completion, timeout_s=self.timeout_s)

    def execution_error(self, example: dict[str, Any], completion: str) -> str | None:
        """Return runtime-only extraction or AST/Syntax error (no hidden test leakage)."""
        _ = example
        code = extract_python_code(completion)
        if not code:
            return "No Python solution found inside a ```python ... ``` block."
        ok, err = audit_python_ast(code)
        return None if ok else (err or "SyntaxError")[:240]

    def feedback(self, example: dict[str, Any], completion: str) -> str | None:
        """Return concise sandbox failure diagnostics for `SDPO` (`PR-084`)."""
        code = extract_python_code(completion)
        if not code:
            return "No Python solution found inside a ```python ... ``` block."
        ok, err = run_sandboxed_python_tests(
            code, str(example["test_code"]), timeout_s=self.timeout_s
        )
        if ok:
            return None
        lines = [ln.strip() for ln in (err or "Tests failed").splitlines() if ln.strip()]
        summary = " | ".join(lines[-2:]) if lines else "Tests failed"
        return summary[:300]

    def reward(
        self,
        example: dict[str, Any],
        completion: str,
        *,
        truncated: bool = False,
    ) -> float:
        _ = truncated
        return 1.0 if self.is_correct(example, completion) else 0.0


__all__ = ["CodeMBPPTask"]
