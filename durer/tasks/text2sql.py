"""Executable SQLite Text-to-SQL Task plugin (Apache-2.0 `gretelai/synthetic_text_to_sql`)."""

from __future__ import annotations

import re
import sqlite3
from collections import Counter
from collections.abc import Callable, Iterable
from typing import Any

from durer.tasks.base import apply_chat_prompt
from durer.train.splits import apply_split_manifest, build_split_manifest

SYSTEM_INSTRUCTION = (
    "Write a single valid read-only SQLite SELECT query that answers the user's request "
    "for the given SQL schema. Wrap only the SQL query inside a ```sql ... ``` code block."
)

_SQL_FENCE_RE = re.compile(r"```(?:sql|sqlite)?\s*(.*?)```", re.IGNORECASE | re.DOTALL)
_SELECT_FALLBACK_RE = re.compile(
    r"((?:WITH|SELECT)\b.*?)(?:;|$)",
    re.IGNORECASE | re.DOTALL,
)

_ALLOWED_SQLITE_ACTIONS: frozenset[int] = frozenset(
    getattr(sqlite3, name)
    for name in ("SQLITE_SELECT", "SQLITE_READ", "SQLITE_FUNCTION", "SQLITE_RECURSIVE")
    if hasattr(sqlite3, name)
)


def extract_sql_query(completion: str) -> str | None:
    """Extract the candidate SQL query from `completion`, stripping `</think>` prefixes."""
    think_end = completion.rfind("</think>")
    if think_end != -1:
        completion = completion[think_end + len("</think>") :]

    fences = _SQL_FENCE_RE.findall(completion)
    if fences:
        cand = fences[-1].strip().rstrip(";").strip()
        return cand if cand else None

    matches = _SELECT_FALLBACK_RE.findall(completion)
    if matches:
        cand = matches[-1].strip().rstrip(";").strip()
        return cand if cand else None
    return None


def _readonly_authorizer(
    action: int,
    arg1: str | None,
    arg2: str | None,
    db_name: str | None,
    trigger: str | None,
) -> int:
    _ = arg1, arg2, db_name, trigger
    return sqlite3.SQLITE_OK if action in _ALLOWED_SQLITE_ACTIONS else sqlite3.SQLITE_DENY


def execute_sqlite_query(
    sql_context: str,
    sql_query: str,
    *,
    max_vm_steps: int = 200_000,
    max_rows: int = 1000,
) -> tuple[bool, list[tuple[Any, ...]] | None, str | None]:
    """Execute a read-only SQLite query against an ephemeral `:memory:` schema/seed context."""
    conn = sqlite3.connect(":memory:")
    try:
        conn.executescript(sql_context)
        conn.set_authorizer(_readonly_authorizer)

        steps = 0

        def _progress() -> int:
            nonlocal steps
            steps += 1000
            return 1 if steps > max_vm_steps else 0

        conn.set_progress_handler(_progress, 1000)
        cursor = conn.cursor()
        cursor.execute(sql_query)
        rows = cursor.fetchmany(max_rows)
        return True, [tuple(r) for r in rows], None
    except (sqlite3.Error, ValueError, RuntimeError) as exc:
        return False, None, str(exc)
    finally:
        conn.close()


def _normalize_cell(val: Any) -> Any:
    if val is None or isinstance(val, bool):
        return val
    if isinstance(val, int):
        return val
    if isinstance(val, float):
        if val.is_integer():
            return int(val)
        return round(val, 6)
    if isinstance(val, bytes):
        return val.hex()
    return str(val)


def normalize_result_rows(
    rows: list[tuple[Any, ...]],
    *,
    ordered: bool,
) -> list[tuple[Any, ...]] | Counter[tuple[Any, ...]]:
    """Normalize SQLite result tuples for exact ordered or multiset comparison."""
    normed = [tuple(_normalize_cell(cell) for cell in row) for row in rows]
    return normed if ordered else Counter(normed)


def is_sql_correct(sql_context: str, reference_sql: str, completion: str) -> bool:
    """Return True iff the extracted query executes cleanly and matches reference result rows."""
    pred_sql = extract_sql_query(completion)
    if pred_sql is None:
        return False

    ref_ok, ref_rows, _ = execute_sqlite_query(sql_context, reference_sql)
    if not ref_ok or ref_rows is None:
        return False

    pred_ok, pred_rows, _ = execute_sqlite_query(sql_context, pred_sql)
    if not pred_ok or pred_rows is None:
        return False

    ordered = "order by" in reference_sql.lower()
    return normalize_result_rows(pred_rows, ordered=ordered) == normalize_result_rows(
        ref_rows, ordered=ordered
    )


def sql_reward(
    sql_context: str,
    reference_sql: str,
    completion: str,
    *,
    truncated: bool = False,
) -> float:
    """Compute bounded RLVR reward (`1.0` exact result, `0.1` valid executable SQL, `0.0` err)."""
    pred_sql = extract_sql_query(completion)
    if pred_sql is None:
        return 0.0
    if truncated and "```" not in completion:
        return 0.0

    ref_ok, ref_rows, _ = execute_sqlite_query(sql_context, reference_sql)
    if not ref_ok or ref_rows is None:
        return 0.0

    pred_ok, pred_rows, _ = execute_sqlite_query(sql_context, pred_sql)
    if not pred_ok or pred_rows is None:
        return 0.0

    ordered = "order by" in reference_sql.lower()
    if normalize_result_rows(pred_rows, ordered=ordered) == normalize_result_rows(
        ref_rows, ordered=ordered
    ):
        return 1.0
    return 0.1


def _row_to_example(raw: dict[str, Any], idx: int, prefix: str) -> dict[str, Any]:
    prompt_text = str(raw["sql_prompt"]).strip()
    sql_ctx = str(raw["sql_context"]).strip()
    ref_sql = str(raw["sql"]).strip().rstrip(";")
    question = (
        f"SQLite schema and seed statements:\n```sql\n{sql_ctx}\n```\n\nRequest: {prompt_text}"
    )
    return {
        "idx": idx,
        "id": f"{prefix}:{raw.get('id', idx)}",
        "question": question,
        "answer": f"```sql\n{ref_sql}\n```",
        "sql_context": sql_ctx,
        "reference_sql": ref_sql,
        "meta": {
            "domain": raw.get("domain"),
            "complexity": raw.get("sql_complexity"),
        },
    }


def _collect_executable_rows(
    raw_rows: Iterable[dict[str, Any]],
    *,
    limit: int,
    prefix: str,
) -> list[dict[str, Any]]:
    examples: list[dict[str, Any]] = []
    for raw in raw_rows:
        if len(examples) >= limit:
            break
        sql_ctx = str(raw.get("sql_context", ""))
        ref_sql = str(raw.get("sql", "")).strip().rstrip(";")
        if not sql_ctx or not ref_sql:
            continue
        ok, rows, _ = execute_sqlite_query(sql_ctx, ref_sql)
        if ok and rows is not None:
            examples.append(_row_to_example(raw, len(examples), prefix))
    return examples


def _default_hf_rows(split: str) -> Iterable[dict[str, Any]]:
    from datasets import load_dataset

    return load_dataset("gretelai/synthetic_text_to_sql", split=split)


class Text2SQLTask:
    """Executable SQLite Text-to-SQL Task plugin (`gretelai/synthetic_text_to_sql`)."""

    name: str = "text2sql"
    max_new_tokens: int = 256

    def __init__(
        self,
        *,
        train_size: int = 4000,
        dev_size: int = 200,
        anchor_size: int = 32,
        test_size: int = 1000,
        rows_loader: Callable[[str], Iterable[dict[str, Any]]] | None = None,
    ) -> None:
        self.train_size = train_size
        self.dev_size = dev_size
        self.anchor_size = anchor_size
        self.test_size = test_size
        self._rows_loader = rows_loader or _default_hf_rows
        self._cache: dict[tuple[int, int, int, int], tuple[dict[str, Any], dict[str, Any]]] = {}

    @classmethod
    def from_rows(
        cls,
        train_rows: Iterable[dict[str, Any]],
        test_rows: Iterable[dict[str, Any]],
        *,
        dev_size: int = 20,
        anchor_size: int = 8,
    ) -> Text2SQLTask:
        """Construct an offline instance from in-memory row collections for testing."""
        train_list = list(train_rows)
        test_list = list(test_rows)

        def _loader(split: str) -> Iterable[dict[str, Any]]:
            return train_list if split == "train" else test_list

        return cls(
            train_size=max(len(train_list) - dev_size - anchor_size, 1),
            dev_size=dev_size,
            anchor_size=anchor_size,
            test_size=len(test_list),
            rows_loader=_loader,
        )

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

        train_target = self.train_size + effective_dev + effective_anchor
        train_all = _collect_executable_rows(
            self._rows_loader("train"),
            limit=train_target,
            prefix="train",
        )
        test_all = _collect_executable_rows(
            self._rows_loader("test"),
            limit=self.test_size,
            prefix="test",
        )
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
        return str(example["reference_sql"])

    def extract_prediction(self, completion: str) -> str | None:
        return extract_sql_query(completion)

    def is_correct(self, example: dict[str, Any], completion: str) -> bool:
        return is_sql_correct(
            str(example["sql_context"]),
            str(example["reference_sql"]),
            completion,
        )

    def reward(
        self,
        example: dict[str, Any],
        completion: str,
        *,
        truncated: bool = False,
    ) -> float:
        return sql_reward(
            str(example["sql_context"]),
            str(example["reference_sql"]),
            completion,
            truncated=truncated,
        )


__all__ = [
    "SYSTEM_INSTRUCTION",
    "Text2SQLTask",
    "execute_sqlite_query",
    "extract_sql_query",
    "is_sql_correct",
    "normalize_result_rows",
    "sql_reward",
]
