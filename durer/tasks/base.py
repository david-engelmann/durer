"""Task protocol and local JSONL task adapter for Durer training and evaluation."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from durer.train.splits import (
    apply_split_manifest,
    build_split_manifest,
    load_split_manifest,
)


@runtime_checkable
class Task(Protocol):
    """Protocol implemented by all verifiable evaluation/training task plugins."""

    name: str
    max_new_tokens: int
    grader_version: str = "v1"

    def splits(self, *, seed: int = 0) -> dict[str, list[dict[str, Any]]]:
        """Return deterministic `train`, `dev`, `test`, and `anchor` example lists."""

    def render_prompt(self, example: dict[str, Any], tokenizer: Any) -> str:
        """Render a single task example into a prompt string for `tokenizer`."""

    def extract_reference(self, example: dict[str, Any]) -> str:
        """Return canonical ground-truth reference string for `example`."""

    def extract_prediction(self, completion: str) -> str | None:
        """Parse normalized prediction from a model completion, or `None`."""

    def is_correct(self, example: dict[str, Any], completion: str) -> bool:
        """Return whether `completion` solves `example` accurately."""

    def reward(
        self,
        example: dict[str, Any],
        completion: str,
        *,
        truncated: bool = False,
    ) -> float:
        """Return deterministic scalar RL reward for `completion`."""


def apply_chat_prompt(
    tokenizer: Any,
    system_instruction: str,
    user_content: str,
) -> str:
    """Format system + user messages safely across base, instruct, and no-system-role models."""
    sys_text = system_instruction.strip()
    user_text = user_content.strip()
    fallback = f"{sys_text}\n\n{user_text}\n\nAnswer:\n"
    if hasattr(tokenizer, "chat_template") and not tokenizer.chat_template:
        return fallback

    msgs = [
        {"role": "system", "content": system_instruction},
        {"role": "user", "content": user_content},
    ]
    merged = [{"role": "user", "content": f"{sys_text}\n\n{user_text}"}]

    def _try_render(messages: list[dict[str, str]]) -> str:
        try:
            return str(
                tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            )
        except TypeError:
            return str(
                tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )

    try:
        return _try_render(msgs)
    except Exception:
        try:
            return _try_render(merged)
        except Exception:
            return fallback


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


_STOP_SPECIAL_TOKENS: tuple[str, ...] = (
    "<|return|>",
    "<|end|>",
    "<|endoftext|>",
    "<|im_end|>",
    "<|eot_id|>",
    "<|end_of_text|>",
    "<|end_of_turn|>",
    "<end_of_turn>",
    "</s>",
)
_REASONING_DELIMITERS: frozenset[str] = frozenset(
    {
        "<think>",
        "</think>",
        "<thought>",
        "</thought>",
        "<|thought|>",
        "<|/thought|>",
        "<|thinking|>",
        "<|/thinking|>",
    }
)


def _strip_special_markers(text: str, tok: Any = None) -> str:
    """Truncate at the first end-of-message special token and strip remaining specials."""
    cut = len(text)
    for stop_tok in _STOP_SPECIAL_TOKENS:
        idx = text.find(stop_tok)
        if idx != -1 and idx < cut:
            cut = idx
    out = text[:cut]
    all_specials = getattr(tok, "all_special_tokens", ()) if tok is not None else ()
    for sp in all_specials:
        if sp and sp not in _REASONING_DELIMITERS and sp in out:
            out = out.replace(sp, "")
    return out.strip()


def decode_final_completion(tok: Any, comp_ids: list[int]) -> str:
    """Decode generated token IDs while preserving final-channel markers before stripping.

    Handles OpenAI Harmony (`<|channel|>final<|message|>` vs truncated
    `<|channel|>analysis<|message|>`) and Inkling (`<|content_text|>` vs unclosed
    `<|thought|>` / `<|thinking|>`). Falls back to `skip_special_tokens=True` otherwise.
    """
    raw = str(tok.decode(comp_ids, skip_special_tokens=False))
    harmony_final = "<|channel|>final<|message|>"
    if harmony_final in raw:
        tail = raw[raw.rfind(harmony_final) + len(harmony_final) :]
        return _strip_special_markers(tail, tok)
    if "<|channel|>analysis<|message|>" in raw:
        return ""
    inkling_marker = "<|content_text|>"
    if inkling_marker in raw:
        tail = raw[raw.rfind(inkling_marker) + len(inkling_marker) :]
        return _strip_special_markers(tail, tok)
    has_open_thought = "<|thought|>" in raw or "<|thinking|>" in raw
    has_close_thought = "<|/thought|>" in raw or "<|/thinking|>" in raw
    if has_open_thought and not has_close_thought:
        return ""
    if has_close_thought:
        last_close = max(
            (raw.rfind(tag) + len(tag) for tag in ("<|/thought|>", "<|/thinking|>") if tag in raw),
            default=0,
        )
        return _strip_special_markers(raw[last_close:], tok)
    return str(tok.decode(comp_ids, skip_special_tokens=True))


def _load_jsonl(path: Path, prompt_key: str, answer_key: str, prefix: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            line = line.strip()
            if not line:
                continue
            raw = json.loads(line)
            rows.append(
                {
                    "idx": i,
                    "id": f"{prefix}:{i}",
                    "question": str(raw[prompt_key]),
                    "answer": str(raw.get(answer_key, "")),
                    "meta": {k: v for k, v in raw.items() if k not in {prompt_key, answer_key}},
                }
            )
    return rows


class JsonlTask:
    """Reusable Task implementation backed by local JSONL files and a Python verifier."""

    grader_version: str = "v1"

    def __init__(
        self,
        *,
        name: str,
        train_path: str | Path,
        test_path: str | Path,
        verifier: Callable[[dict[str, Any], str], bool],
        extractor: Callable[[str], str | None] | None = None,
        system_instruction: str = (
            "Solve the task accurately and concisely. Follow the requested output format."
        ),
        prompt_key: str = "question",
        answer_key: str = "answer",
        max_new_tokens: int = 256,
        dev_size: int = 100,
        anchor_size: int = 32,
        manifest_path: str | Path | None = None,
        test_slices_path: str | Path | None = None,
    ) -> None:
        self.name = name
        self.train_path = Path(train_path)
        self.test_path = Path(test_path)
        self._verifier = verifier
        self._extractor = extractor
        self.system_instruction = system_instruction
        self.prompt_key = prompt_key
        self.answer_key = answer_key
        self.max_new_tokens = max_new_tokens
        self.dev_size = dev_size
        self.anchor_size = anchor_size
        self.manifest_path = Path(manifest_path) if manifest_path is not None else None
        self.test_slices_path = Path(test_slices_path) if test_slices_path is not None else None

    @classmethod
    def from_hardground_export(
        cls,
        export_dir: str | Path,
        *,
        verifier: Callable[[dict[str, Any], str], bool],
        extractor: Callable[[str], str | None] | None = None,
        system_instruction: str = (
            "Solve the task accurately and concisely. Follow the requested output format."
        ),
        prompt_key: str = "prompt",
        answer_key: str = "answer",
        max_new_tokens: int = 256,
    ) -> JsonlTask:
        """Load a `hardground export --format durer` directory with verified split manifest.

        Reads `split_manifest.json`, `train_pool.jsonl`, and `test_pool.jsonl`, failing closed
        if any split IDs overlap (`assert_no_split_leakage`).
        """
        root = Path(export_dir)
        manifest_path = root / "split_manifest.json"
        train_path = root / "train_pool.jsonl"
        test_path = root / "test_pool.jsonl"
        for req in (manifest_path, train_path, test_path):
            if not req.is_file():
                raise FileNotFoundError(f"hardground durer export missing {req}")
        manifest = load_split_manifest(manifest_path)
        slices_path = root / "test_slices.json"
        idx_map = manifest["splits_indices"]
        return cls(
            name=str(manifest.get("task", root.name)),
            train_path=train_path,
            test_path=test_path,
            verifier=verifier,
            extractor=extractor,
            system_instruction=system_instruction,
            prompt_key=prompt_key,
            answer_key=answer_key,
            max_new_tokens=max_new_tokens,
            dev_size=len(idx_map.get("dev", [])),
            anchor_size=len(idx_map.get("anchor", [])),
            manifest_path=manifest_path,
            test_slices_path=slices_path if slices_path.is_file() else None,
        )

    def split_manifest(self, *, seed: int = 0) -> dict[str, Any]:
        if self.manifest_path is not None:
            return load_split_manifest(self.manifest_path)
        train_all = _load_jsonl(self.train_path, self.prompt_key, self.answer_key, "train")
        test_all = _load_jsonl(self.test_path, self.prompt_key, self.answer_key, "test")
        return build_split_manifest(
            self.name,
            train_all,
            test_all,
            seed=seed,
            dev_size=self.dev_size,
            anchor_size=self.anchor_size,
        )

    def splits(self, *, seed: int = 0) -> dict[str, list[dict[str, Any]]]:
        train_all = _load_jsonl(self.train_path, self.prompt_key, self.answer_key, "train")
        test_all = _load_jsonl(self.test_path, self.prompt_key, self.answer_key, "test")
        manifest = self.split_manifest(seed=seed)
        return apply_split_manifest(manifest, train_all, test_all)

    def render_prompt(self, example: dict[str, Any], tokenizer: Any) -> str:
        return apply_chat_prompt(tokenizer, self.system_instruction, str(example["question"]))

    def extract_reference(self, example: dict[str, Any]) -> str:
        return str(example.get("answer", ""))

    def extract_prediction(self, completion: str) -> str | None:
        if self._extractor is not None:
            return self._extractor(completion)
        stripped = completion.strip()
        return stripped if stripped else None

    def is_correct(self, example: dict[str, Any], completion: str) -> bool:
        return bool(self._verifier(example, completion))

    def reward(
        self,
        example: dict[str, Any],
        completion: str,
        *,
        truncated: bool = False,
    ) -> float:
        _ = truncated
        return 1.0 if self.is_correct(example, completion) else 0.0
