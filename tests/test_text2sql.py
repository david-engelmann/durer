"""Offline unit tests for the executable SQLite `text2sql` Task plugin."""

from __future__ import annotations

from typing import Any

from durer.tasks import Text2SQLTask, get_task, list_tasks
from durer.tasks.text2sql import (
    execute_sqlite_query,
    extract_sql_query,
    is_sql_correct,
    sql_reward,
)

SAMPLE_CTX = (
    "CREATE TABLE items (id INTEGER, name TEXT, qty INTEGER);"
    "INSERT INTO items VALUES (1, 'alpha', 10), (2, 'beta', 25), (3, 'gamma', 10);"
)


def test_text2sql_registered() -> None:
    assert "text2sql" in list_tasks()
    assert get_task("text2sql").name == "text2sql"


def test_extract_sql_query_strips_think_and_fences() -> None:
    raw = "<think>Compute sum</think>\n```sql\nSELECT SUM(qty) FROM items;\n```"
    assert extract_sql_query(raw) == "SELECT SUM(qty) FROM items"
    assert extract_sql_query("SELECT name FROM items;") == "SELECT name FROM items"
    assert extract_sql_query("no query here") is None


def test_sqlite_sandbox_execution_ordering_writes_and_infinite_cte() -> None:
    # Unordered multiset equality passes even if row order differs.
    assert is_sql_correct(
        SAMPLE_CTX,
        "SELECT name FROM items WHERE qty = 10",
        "```sql\nSELECT name FROM items WHERE qty = 10 ORDER BY id DESC\n```",
    )
    # Ordered query requires exact ordering.
    assert not is_sql_correct(
        SAMPLE_CTX,
        "SELECT name FROM items WHERE qty = 10 ORDER BY id ASC",
        "```sql\nSELECT name FROM items WHERE qty = 10 ORDER BY id DESC\n```",
    )

    # Read-only authorizer blocks DDL / writes.
    ok_drop, _, err_drop = execute_sqlite_query(SAMPLE_CTX, "DROP TABLE items")
    assert ok_drop is False
    assert err_drop is not None

    ok_insert, _, _ = execute_sqlite_query(SAMPLE_CTX, "INSERT INTO items VALUES (4, 'd', 1)")
    assert ok_insert is False

    # Progress handler aborts runaway recursive CTE.
    ok_inf, _, err_inf = execute_sqlite_query(
        SAMPLE_CTX,
        "WITH RECURSIVE cnt(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM cnt) SELECT x FROM cnt",
        max_vm_steps=5_000,
    )
    assert ok_inf is False
    assert err_inf is not None


def test_sql_reward_distinguishes_exact_valid_and_broken() -> None:
    ref = "SELECT COUNT(*) FROM items WHERE qty >= 10"
    assert sql_reward(SAMPLE_CTX, ref, "```sql\nSELECT COUNT(*) FROM items\n```") == 1.0
    assert sql_reward(SAMPLE_CTX, ref, "```sql\nSELECT MAX(qty) FROM items\n```") == 0.1
    assert sql_reward(SAMPLE_CTX, ref, "```sql\nSELECT * FROM missing_tbl\n```") == 0.0
    assert sql_reward(SAMPLE_CTX, ref, "```sql\nDROP TABLE items\n```") == 0.0


def test_text2sql_task_splits_filter_invalid_and_stay_disjoint() -> None:
    def _row(idx: int, *, valid: bool = True) -> dict[str, Any]:
        return {
            "id": idx,
            "sql_prompt": f"Count items >= {idx}",
            "sql_context": SAMPLE_CTX,
            "sql": "SELECT COUNT(*) FROM items" if valid else "SELECT * FROM nonexistent_table",
            "domain": "inventory",
            "sql_complexity": "basic",
        }

    train_rows = [_row(0, valid=False)] + [_row(i) for i in range(1, 25)]
    test_rows = [_row(100 + i) for i in range(12)]
    task = Text2SQLTask.from_rows(train_rows, test_rows, dev_size=5, anchor_size=4)

    splits_a = task.splits(seed=0)
    splits_b = task.splits(seed=0)
    assert len(splits_a["dev"]) == 5
    assert len(splits_a["anchor"]) == 4
    assert len(splits_a["test"]) == 12
    assert len(splits_a["train"]) == 15  # 24 valid train rows - 5 dev - 4 anchor

    train_ids = {r["id"] for r in splits_a["train"]}
    dev_ids = {r["id"] for r in splits_a["dev"]}
    anchor_ids = {r["id"] for r in splits_a["anchor"]}
    test_ids = {r["id"] for r in splits_a["test"]}
    assert train_ids.isdisjoint(dev_ids)
    assert train_ids.isdisjoint(anchor_ids)
    assert dev_ids.isdisjoint(anchor_ids)
    assert test_ids.isdisjoint(train_ids | dev_ids | anchor_ids)
    assert [r["id"] for r in splits_a["dev"]] == [r["id"] for r in splits_b["dev"]]
    assert task.is_correct(splits_a["test"][0], "```sql\nSELECT COUNT(*) FROM items\n```")
