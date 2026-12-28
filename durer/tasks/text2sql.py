"""Executable SQLite Text-to-SQL Task plugin (Apache-2.0 `gretelai/synthetic_text_to_sql`)."""

from __future__ import annotations

import gzip
import hashlib
import json
import re
import sqlite3
from collections import Counter
from collections.abc import Callable, Iterable
from functools import partial
from pathlib import Path
from typing import Any

from durer.tasks.base import apply_chat_prompt
from durer.tasks.sql_worlds import world_cache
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
        return _query_readonly(conn, sql_query, max_vm_steps=max_vm_steps, max_rows=max_rows)
    except (sqlite3.Error, ValueError, RuntimeError) as exc:
        return False, None, str(exc)
    finally:
        conn.close()


def _query_readonly(
    conn: sqlite3.Connection,
    sql_query: str,
    *,
    max_vm_steps: int = 200_000,
    max_rows: int = 1000,
) -> tuple[bool, list[tuple[Any, ...]] | None, str | None]:
    """Run one query on an open database; the connection stays read-only afterwards."""
    try:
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


# Queries that ignore the question; each passes any row whose reference result is empty,
# all-NULL, or a lone 0 or 1. About 27% of upstream executable rows are like that.
VACUOUS_SQL_PROBES: tuple[str, ...] = tuple(
    f"```sql\n{q}\n```" for q in ("SELECT NULL WHERE 0", "SELECT NULL", "SELECT 0", "SELECT 1")
)


def is_vacuous_result(rows: list[tuple[Any, ...]]) -> bool:
    """Return whether a query that ignores the question would likely reproduce `rows`."""
    if all(cell is None for row in rows for cell in row):
        return True
    return len(rows) == 1 and len(rows[0]) == 1 and rows[0][0] in (0, 1)


_worlds = world_cache(
    run=lambda conn, sql: _query_readonly(conn, sql)[1],
    normalize_for=lambda ref: partial(normalize_result_rows, ordered="order by" in ref.lower()),
    is_vacuous=is_vacuous_result,
)


def worlds_matched(
    sql_context: str, reference_sql: str, pred_sql: str, *, k: int, strict: bool = False
) -> float:
    """Return the share of databases (the original plus up to `k` worlds) `pred_sql` gets right.

    `strict` stops at the first miss, so only `1.0` is meaningful then.
    """
    worlds = _worlds(sql_context, reference_sql, k)
    if len(worlds) == 0:
        return 0.0
    return worlds.matches(pred_sql, stop_at_first_miss=strict) / len(worlds)


def right_besides_columns(sql_context: str, reference_sql: str, pred_sql: str, *, k: int) -> bool:
    """Return whether `pred_sql` is right once extra or reordered columns are forgiven.

    Only for reports. It separates better SQL from a better guess of which columns the
    dataset's author chose to show; training and gates use `worlds_matched`.
    """
    worlds = _worlds(sql_context, reference_sql, k)
    return len(worlds) > 0 and worlds.matches_besides_columns(pred_sql)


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


_SCHEMA_HEAD = "SQLite schema and seed statements:\n```sql\n"
_REQUEST_HEAD = "\n```\n\nRequest: "


def saved_row_besides_columns(row: dict[str, Any]) -> bool | None:
    """Regrade one saved `eval.jsonl` row with `right_besides_columns` (None: not SQL)."""
    question = str(row.get("question", ""))
    if not question.startswith(_SCHEMA_HEAD):
        return None
    sql = extract_sql_query(str(row["completion"]))
    if row["correct"] or sql is None:
        return bool(row["correct"])
    context = question.removeprefix(_SCHEMA_HEAD).rsplit(_REQUEST_HEAD, 1)[0]
    return right_besides_columns(context, str(row["reference"]), sql, k=8)


def _row_to_example(raw: dict[str, Any], idx: int, prefix: str) -> dict[str, Any]:
    prompt_text = str(raw["sql_prompt"]).strip()
    sql_ctx = str(raw["sql_context"]).strip()
    ref_sql = str(raw["sql"]).strip().rstrip(";")
    question = f"{_SCHEMA_HEAD}{sql_ctx}{_REQUEST_HEAD}{prompt_text}"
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


# Rows whose reference query does not answer the question, found once by
# `scripts/jev/audit_references.py` and frozen here.
REFERENCE_AUDIT_PATH = Path(__file__).parent / "text2sql_reference_audit.json.gz"


def row_key(example: dict[str, Any]) -> str:
    """Content key of a row, so the frozen audit survives reordering of the dataset."""
    text = f"{example['question']}\x00{example['reference_sql']}"
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def load_reference_audit() -> tuple[frozenset[str], str]:
    """Return the keys of rejected rows and the digest of the audit file."""
    raw = REFERENCE_AUDIT_PATH.read_bytes()
    rejected = json.loads(gzip.decompress(raw))["rejected"]
    return frozenset(rejected), hashlib.sha256(raw).hexdigest()


def _collect_executable_rows(
    raw_rows: Iterable[dict[str, Any]],
    *,
    limit: int,
    prefix: str,
    drop_vacuous: bool = False,
    rejected: frozenset[str] = frozenset(),
) -> list[dict[str, Any]]:
    examples: list[dict[str, Any]] = []
    if limit <= 0:
        return examples
    # Stop right after the last accepted row so a shared iterator loses no rows.
    for raw in raw_rows:
        sql_ctx = str(raw.get("sql_context", ""))
        ref_sql = str(raw.get("sql", "")).strip().rstrip(";")
        if not sql_ctx or not ref_sql:
            continue
        ok, rows, _ = execute_sqlite_query(sql_ctx, ref_sql)
        if ok and rows is not None and not (drop_vacuous and is_vacuous_result(rows)):
            example = _row_to_example(raw, len(examples), prefix)
            if rejected and row_key(example) in rejected:
                continue
            examples.append(example)
            if len(examples) >= limit:
                break
    return examples


def _default_hf_rows(split: str) -> Iterable[dict[str, Any]]:
    from datasets import load_dataset

    return load_dataset("gretelai/synthetic_text_to_sql", split=split)


class Text2SQLTask:
    """Executable SQLite Text-to-SQL Task plugin (`gretelai/synthetic_text_to_sql`)."""

    name: str = "text2sql"
    max_new_tokens: int = 256
    grader_version: str = "v1"
    vacuity_probes: tuple[str, ...] = VACUOUS_SQL_PROBES

    def __init__(
        self,
        *,
        train_size: int = 4000,
        dev_size: int = 200,
        anchor_size: int = 32,
        test_size: int = 1000,
        heldout_size: int = 0,
        drop_vacuous: bool = False,
        drop_wrong_references: bool = False,
        worlds: int = 0,
        final_exam: bool = False,
        skip_upstream_test: int = 0,
        sealed: bool = False,
        name: str = "text2sql",
        rows_loader: Callable[[str], Iterable[dict[str, Any]]] | None = None,
    ) -> None:
        """`heldout_size > 0` replaces the upstream test split with a held-out pool.

        The pool is carved from upstream `train` rows after the train/dev/anchor rows,
        with any question that also appears in train/dev/anchor removed. It is large
        enough to cut into single-use test slices (`select_split_slice`).

        `drop_vacuous` removes rows that a query ignoring the question would pass.

        `drop_wrong_references` removes rows the frozen reference audit rejected.

        `worlds = K` also grades on K refilled databases: a query is correct only if it
        matches on all of them, and its reward is `0.1 + 0.9 * share matched`.

        `final_exam = True` (PR-079) builds the sealed exam from rows no prior run has
        read: clean `train` rows left over after the `heldout_size` pool, plus clean
        `test` rows after skipping the first `skip_upstream_test` executable rows read
        by the original `text2sql` task.
        """
        self.name = name
        self.heldout_size = heldout_size
        self.drop_vacuous = drop_vacuous
        self.worlds = worlds
        self.final_exam = final_exam
        self.skip_upstream_test = skip_upstream_test
        self.sealed = sealed
        self._rejected: frozenset[str] = frozenset()
        self.reference_audit = "none"  # recorded in the eval cone
        if drop_wrong_references:
            self._rejected, self.reference_audit = load_reference_audit()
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
        train_iter = iter(self._rows_loader("train"))
        train_all = _collect_executable_rows(
            train_iter,
            limit=train_target,
            prefix="train",
            drop_vacuous=self.drop_vacuous,
            rejected=self._rejected,
        )
        if self.final_exam:
            # Consume the exact same train/dev/anchor and held-out pool as `text2sql_heldout`,
            # then collect only unread leftover rows from upstream `train` and `test`.
            seen = {str(ex["question"]) for ex in train_all}
            pool = _collect_executable_rows(
                train_iter,
                limit=self.heldout_size + self.heldout_size // 20 + 64,
                prefix="heldout",
                drop_vacuous=self.drop_vacuous,
                rejected=self._rejected,
            )
            pool_dedup = [ex for ex in pool if str(ex["question"]) not in seen]
            consumed_pool = pool_dedup[: self.heldout_size]
            seen.update(str(ex["question"]) for ex in consumed_pool)
            leftover_train = [
                ex for ex in pool_dedup[self.heldout_size :] if str(ex["question"]) not in seen
            ]
            seen.update(str(ex["question"]) for ex in leftover_train)
            tail_train = _collect_executable_rows(
                train_iter,
                limit=100_000,
                prefix="exam_train_tail",
                drop_vacuous=self.drop_vacuous,
                rejected=self._rejected,
            )
            tail_train = [ex for ex in tail_train if str(ex["question"]) not in seen]
            seen.update(str(ex["question"]) for ex in tail_train)

            # Skip the first `skip_upstream_test` executable rows read by legacy `text2sql`.
            test_iter = iter(self._rows_loader("test"))
            legacy_test = _collect_executable_rows(
                test_iter,
                limit=self.skip_upstream_test,
                prefix="legacy_test",
                drop_vacuous=False,
                rejected=frozenset(),
            )
            seen.update(str(ex["question"]) for ex in legacy_test)
            tail_test = _collect_executable_rows(
                test_iter,
                limit=100_000,
                prefix="exam_test_tail",
                drop_vacuous=self.drop_vacuous,
                rejected=self._rejected,
            )
            tail_test = [ex for ex in tail_test if str(ex["question"]) not in seen]
            test_all = leftover_train + tail_train + tail_test
            if self.test_size > 0:
                test_all = test_all[: self.test_size]
        elif self.heldout_size > 0:
            # Continue the same upstream iterator so pool rows never overlap train rows.
            seen = {str(ex["question"]) for ex in train_all}
            pool = _collect_executable_rows(
                train_iter,
                limit=self.heldout_size + self.heldout_size // 20 + 64,
                prefix="heldout",
                drop_vacuous=self.drop_vacuous,
                rejected=self._rejected,
            )
            test_all = [ex for ex in pool if str(ex["question"]) not in seen]
            test_all = test_all[: self.heldout_size]
        else:
            test_all = _collect_executable_rows(
                self._rows_loader("test"),
                limit=self.test_size,
                prefix="test",
                drop_vacuous=self.drop_vacuous,
                rejected=self._rejected,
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

    def execution_key(self, example: dict[str, Any], completion: str) -> Any:
        """Return a hashable query result for voting, or `None` if the query does not run.

        Uses only the database the question came with, never the reference answer.
        """
        pred_sql = extract_sql_query(completion)
        if pred_sql is None:
            return None
        ok, rows, _ = execute_sqlite_query(str(example["sql_context"]), pred_sql)
        if not ok or rows is None:
            return None
        return tuple(sorted(normalize_result_rows(rows, ordered=False).items(), key=repr))

    def is_correct(self, example: dict[str, Any], completion: str) -> bool:
        if self.worlds > 0:
            pred_sql = extract_sql_query(completion)
            return pred_sql is not None and (
                worlds_matched(
                    str(example["sql_context"]),
                    str(example["reference_sql"]),
                    pred_sql,
                    k=self.worlds,
                    strict=True,
                )
                == 1.0
            )
        return is_sql_correct(
            str(example["sql_context"]),
            str(example["reference_sql"]),
            completion,
        )

    def execution_error(self, example: dict[str, Any], completion: str) -> str | None:
        """Return runtime-only extraction or SQLite error without reading `reference_sql`."""
        pred_sql = extract_sql_query(completion)
        if pred_sql is None:
            return "No valid SQL query found inside a ```sql ... ``` block."
        ok, _, err = execute_sqlite_query(str(example["sql_context"]), pred_sql)
        if not ok:
            return f"SQLite error: {(err or 'execution failed')[:240]}"
        return None

    def feedback(self, example: dict[str, Any], completion: str) -> str | None:
        """Return concise execution feedback for failed SQL rollouts (`SDPO`, `PR-084`)."""
        pred_sql = extract_sql_query(completion)
        if pred_sql is None:
            return "No valid SQL query found inside a ```sql ... ``` block."
        sql_ctx = str(example["sql_context"])
        ref_sql = str(example["reference_sql"])
        ok, pred_rows, err = execute_sqlite_query(sql_ctx, pred_sql)
        if not ok or pred_rows is None:
            return f"SQLite error: {(err or 'execution failed')[:240]}"
        ordered = "order by" in ref_sql.lower()
        ref_ok, ref_rows, ref_err = execute_sqlite_query(sql_ctx, ref_sql)
        if not ref_ok or ref_rows is None:
            return f"Reference check failed: {(ref_err or 'error')[:120]}"
        if normalize_result_rows(pred_rows, ordered=ordered) == normalize_result_rows(
            ref_rows, ordered=ordered
        ):
            if (
                self.worlds > 0
                and worlds_matched(sql_ctx, ref_sql, pred_sql, k=self.worlds, strict=True) != 1.0
            ):
                return "Query matched the sample DB but failed on randomized schema worlds."
            return None
        return (
            f"Wrong query result: got {len(pred_rows)} row(s) {pred_rows[:3]!r}; "
            f"expected {len(ref_rows)} row(s) {ref_rows[:3]!r}."
        )[:300]

    def reward(
        self,
        example: dict[str, Any],
        completion: str,
        *,
        truncated: bool = False,
    ) -> float:
        if self.worlds > 0:
            base = sql_reward(
                str(example["sql_context"]),
                str(example["reference_sql"]),
                completion,
                truncated=truncated,
            )
            pred_sql = extract_sql_query(completion)
            if base == 0.0 or pred_sql is None:
                return 0.0
            return 0.1 + 0.9 * worlds_matched(
                str(example["sql_context"]),
                str(example["reference_sql"]),
                pred_sql,
                k=self.worlds,
            )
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
