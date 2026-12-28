"""External real-database SQLite Text-to-SQL exam (`text2sql_spider`, PR-079)."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from durer.tasks.base import apply_chat_prompt
from durer.tasks.text2sql import (
    SYSTEM_INSTRUCTION,
    _query_readonly,
    _worlds,
    execute_sqlite_query,
    extract_sql_query,
    is_sql_correct,
    normalize_result_rows,
    sql_reward,
    worlds_matched,
)
from durer.train.splits import apply_split_manifest, build_split_manifest


def _dump_sqlite_schema(db_path: Path) -> str:
    """Return CREATE TABLE / view DDL statements for a Spider SQLite database."""
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        rows = conn.execute(
            "SELECT sql FROM sqlite_master "
            "WHERE type IN ('table', 'view') AND sql IS NOT NULL AND name NOT LIKE 'sqlite_%' "
            "ORDER BY rowid"
        ).fetchall()
        return "\n".join(str(r[0]).rstrip(";") + ";" for r in rows if r[0])
    finally:
        conn.close()


def _execute_on_sqlite_file(
    db_path: Path,
    sql_query: str,
    *,
    max_vm_steps: int = 200_000,
    max_rows: int = 1000,
) -> tuple[bool, list[tuple[Any, ...]] | None, str | None]:
    """Execute a read-only SQLite query against a real Spider `.sqlite` database file."""
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        return _query_readonly(conn, sql_query, max_vm_steps=max_vm_steps, max_rows=max_rows)
    finally:
        conn.close()


def _load_spider_local_dir(db_dir: Path, json_path: Path, prefix: str) -> list[dict[str, Any]]:
    """Load Spider examples paired with local `<db_dir>/<db_id>/<db_id>.sqlite` databases."""
    records = json.loads(json_path.read_text(encoding="utf-8"))
    schema_cache: dict[str, str] = {}
    out: list[dict[str, Any]] = []
    for i, rec in enumerate(records):
        db_id = str(rec.get("db_id", "")).strip()
        question_text = str(rec.get("question", "")).strip()
        ref_sql = str(rec.get("query", "")).strip().rstrip(";")
        if not db_id or not question_text or not ref_sql:
            continue
        db_path = db_dir / db_id / f"{db_id}.sqlite"
        if not db_path.is_file():
            continue
        if db_id not in schema_cache:
            schema_cache[db_id] = _dump_sqlite_schema(db_path)
        schema_sql = schema_cache[db_id]
        question = (
            f"SQLite schema and seed statements:\n```sql\n{schema_sql}\n```\n\n"
            f"Request: {question_text}"
        )
        out.append(
            {
                "idx": len(out),
                "id": f"{prefix}:{db_id}:{i}",
                "question": question,
                "answer": f"```sql\n{ref_sql}\n```",
                "db_id": db_id,
                "db_path": str(db_path),
                "sql_context": schema_sql,
                "reference_sql": ref_sql,
            }
        )
    return out


def _normalize_hf_row(raw: dict[str, Any], idx: int, prefix: str) -> dict[str, Any] | None:
    sql_ctx = str(raw.get("sql_context") or raw.get("context") or "").strip()
    prompt_text = str(raw.get("sql_prompt") or raw.get("question") or "").strip()
    ref_sql = str(raw.get("sql") or raw.get("query") or raw.get("answer") or "").strip().rstrip(";")
    if not sql_ctx or not prompt_text or not ref_sql:
        return None
    question = (
        f"SQLite schema and seed statements:\n```sql\n{sql_ctx}\n```\n\nRequest: {prompt_text}"
    )
    return {
        "idx": idx,
        "id": f"{prefix}:{raw.get('db_id', raw.get('id', idx))}:{idx}",
        "question": question,
        "answer": f"```sql\n{ref_sql}\n```",
        "sql_context": sql_ctx,
        "reference_sql": ref_sql,
        "db_id": str(raw.get("db_id", "")),
    }


def _default_spider_loader(split: str) -> Iterable[dict[str, Any]]:
    """Load Spider from `DURER_SPIDER_DB_DIR` if configured, else Hugging Face context dataset."""
    db_dir_env = os.environ.get("DURER_SPIDER_DB_DIR")
    if db_dir_env:
        root = Path(db_dir_env)
        json_name = "dev.json" if split == "test" else "train_spider.json"
        return _load_spider_local_dir(root / "database", root / json_name, prefix=split)

    if split != "test":
        return []
    from datasets import load_dataset

    return load_dataset("b-mc2/sql-create-context", split="train")


class SpiderText2SQLTask:
    """External real-database SQL exam (`text2sql_spider`, PR-079).

    Supports two backends:
    - Real Spider `.sqlite` databases via `db_dir` / `DURER_SPIDER_DB_DIR` (`dev.json` +
      `database/<db_id>/<db_id>.sqlite`, `worlds=0`).
    - Self-contained executable `CREATE TABLE` DDL rows via Hugging Face
      (`b-mc2/sql-create-context`, graded across `worlds=8` synthetic non-vacuous databases)
      or offline `from_rows(...)`.
    """

    name: str = "text2sql_spider"
    max_new_tokens: int = 256
    grader_version: str = "v1"
    sealed: bool = False

    def __init__(
        self,
        *,
        db_dir: str | Path | None = None,
        train_size: int = 1000,
        dev_size: int = 200,
        anchor_size: int = 64,
        test_size: int = 1034,
        worlds: int = 8,
        name: str = "text2sql_spider",
        rows_loader: Callable[[str], Iterable[dict[str, Any]]] | None = None,
    ) -> None:
        self.name = name
        self.db_dir = Path(db_dir) if db_dir is not None else None
        self.train_size = train_size
        self.dev_size = dev_size
        self.anchor_size = anchor_size
        self.test_size = test_size
        self.worlds = worlds
        self._rows_loader = rows_loader or _default_spider_loader
        self._cache: dict[tuple[int, int, int, int], tuple[dict[str, Any], dict[str, Any]]] = {}

    @classmethod
    def from_rows(
        cls,
        train_rows: Iterable[dict[str, Any]],
        test_rows: Iterable[dict[str, Any]],
        *,
        dev_size: int = 2,
        anchor_size: int = 1,
        worlds: int = 0,
    ) -> SpiderText2SQLTask:
        """Construct an offline instance from in-memory Spider-shaped rows for testing."""
        tr_list = list(train_rows)
        te_list = list(test_rows)

        def _loader(split: str) -> Iterable[dict[str, Any]]:
            return tr_list if split == "train" else te_list

        return cls(
            train_size=max(len(tr_list) - dev_size - anchor_size, 1),
            dev_size=dev_size,
            anchor_size=anchor_size,
            test_size=len(te_list),
            worlds=worlds,
            rows_loader=_loader,
        )

    @classmethod
    def from_local_dir(
        cls,
        db_dir: str | Path,
        *,
        train_json: str = "train_spider.json",
        dev_json: str = "dev.json",
        dev_size: int = 200,
        anchor_size: int = 64,
    ) -> SpiderText2SQLTask:
        """Load Spider directly from a local folder containing `database/` and JSON splits."""
        root = Path(db_dir)

        def _loader(split: str) -> Iterable[dict[str, Any]]:
            target = root / (dev_json if split == "test" else train_json)
            if not target.is_file():
                return []
            return _load_spider_local_dir(root / "database", target, prefix=split)

        return cls(
            db_dir=root,
            dev_size=dev_size,
            anchor_size=anchor_size,
            worlds=0,
            rows_loader=_loader,
        )

    def _collect(self, split: str, limit: int) -> list[dict[str, Any]]:
        examples: list[dict[str, Any]] = []
        if limit <= 0:
            return examples
        for raw in self._rows_loader(split):
            if "db_path" in raw and "question" in raw and "reference_sql" in raw:
                ex = dict(raw)
                ex["idx"] = len(examples)
                examples.append(ex)
            else:
                norm = _normalize_hf_row(raw, len(examples), split)
                if norm is None:
                    continue
                ok, rows, _ = execute_sqlite_query(norm["sql_context"], norm["reference_sql"])
                if not ok or rows is None:
                    continue
                if (
                    self.worlds > 0
                    and len(_worlds(norm["sql_context"], norm["reference_sql"], self.worlds)) < 2
                ):
                    continue
                examples.append(norm)
            if len(examples) >= limit:
                break
        return examples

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
        if not train_all:
            # Test-only external exam directory without train_spider.json.
            splits_ids = {
                "train": [],
                "dev": [],
                "anchor": [],
                "test": [r["id"] for r in test_all],
            }
            manifest_sha256: str | None = None
            if test_all:
                canonical = json.dumps(
                    {"task": self.name, "seed": seed, "splits_ids": splits_ids},
                    sort_keys=True,
                    separators=(",", ":"),
                ).encode("utf-8")
                manifest_sha256 = hashlib.sha256(canonical).hexdigest()
            manifest = {
                "task": self.name,
                "seed": seed,
                "manifest_sha256": manifest_sha256,
                "splits_indices": {
                    "train": [],
                    "dev": [],
                    "anchor": [],
                    "test": list(range(len(test_all))),
                },
                "splits_ids": splits_ids,
            }
            splits_map = {"train": [], "dev": [], "anchor": [], "test": test_all}
            self._cache[cache_key] = (manifest, splits_map)
            return manifest, splits_map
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
        pred_sql = extract_sql_query(completion)
        if pred_sql is None:
            return None
        db_path = example.get("db_path")
        if db_path:
            ok, rows, _ = _execute_on_sqlite_file(Path(str(db_path)), pred_sql)
        else:
            ok, rows, _ = execute_sqlite_query(str(example["sql_context"]), pred_sql)
        if not ok or rows is None:
            return None
        return tuple(sorted(normalize_result_rows(rows, ordered=False).items(), key=repr))

    def is_correct(self, example: dict[str, Any], completion: str) -> bool:
        pred_sql = extract_sql_query(completion)
        if pred_sql is None:
            return False
        ref_sql = str(example["reference_sql"])
        db_path = example.get("db_path")
        if db_path:
            p = Path(str(db_path))
            ref_ok, ref_rows, _ = _execute_on_sqlite_file(p, ref_sql)
            if not ref_ok or ref_rows is None:
                return False
            pred_ok, pred_rows, _ = _execute_on_sqlite_file(p, pred_sql)
            if not pred_ok or pred_rows is None:
                return False
            ordered = "order by" in ref_sql.lower()
            return normalize_result_rows(pred_rows, ordered=ordered) == normalize_result_rows(
                ref_rows, ordered=ordered
            )
        if self.worlds > 0:
            return (
                worlds_matched(
                    str(example["sql_context"]),
                    ref_sql,
                    pred_sql,
                    k=self.worlds,
                    strict=True,
                )
                == 1.0
            )
        return is_sql_correct(str(example["sql_context"]), ref_sql, completion)

    def execution_error(self, example: dict[str, Any], completion: str) -> str | None:
        """Return runtime-only extraction or SQLite error without reading `reference_sql`."""
        pred_sql = extract_sql_query(completion)
        if pred_sql is None:
            return "No valid SQL query found inside a ```sql ... ``` block."
        db_path = example.get("db_path")
        if db_path:
            ok, _, err = _execute_on_sqlite_file(Path(str(db_path)), pred_sql)
        else:
            ok, _, err = execute_sqlite_query(str(example["sql_context"]), pred_sql)
        if not ok:
            return f"SQLite error: {(err or 'execution failed')[:240]}"
        return None

    def feedback(self, example: dict[str, Any], completion: str) -> str | None:
        """Return concise execution feedback for failed Spider SQL rollouts (`SDPO`, `PR-084`)."""
        pred_sql = extract_sql_query(completion)
        if pred_sql is None:
            return "No valid SQL query found inside a ```sql ... ``` block."
        ref_sql = str(example["reference_sql"])
        db_path = example.get("db_path")
        if db_path:
            p = Path(str(db_path))
            pred_ok, pred_rows, err = _execute_on_sqlite_file(p, pred_sql)
            if not pred_ok or pred_rows is None:
                return f"SQLite error: {(err or 'execution failed')[:240]}"
            ref_ok, ref_rows, ref_err = _execute_on_sqlite_file(p, ref_sql)
        else:
            sql_ctx = str(example["sql_context"])
            pred_ok, pred_rows, err = execute_sqlite_query(sql_ctx, pred_sql)
            if not pred_ok or pred_rows is None:
                return f"SQLite error: {(err or 'execution failed')[:240]}"
            ref_ok, ref_rows, ref_err = execute_sqlite_query(sql_ctx, ref_sql)
        if not ref_ok or ref_rows is None:
            return f"Reference check failed: {(ref_err or 'error')[:120]}"
        ordered = "order by" in ref_sql.lower()
        if normalize_result_rows(pred_rows, ordered=ordered) == normalize_result_rows(
            ref_rows, ordered=ordered
        ):
            if (
                not db_path
                and self.worlds > 0
                and worlds_matched(
                    str(example["sql_context"]), ref_sql, pred_sql, k=self.worlds, strict=True
                )
                != 1.0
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
        _ = truncated
        if example.get("db_path"):
            pred_sql = extract_sql_query(completion)
            if pred_sql is None:
                return 0.0
            p = Path(str(example["db_path"]))
            pred_ok, pred_rows, _ = _execute_on_sqlite_file(p, pred_sql)
            if not pred_ok or pred_rows is None:
                return 0.0
            return 1.0 if self.is_correct(example, completion) else 0.1
        return sql_reward(
            str(example["sql_context"]),
            str(example["reference_sql"]),
            completion,
            truncated=truncated,
        )


__all__ = ["SpiderText2SQLTask"]
