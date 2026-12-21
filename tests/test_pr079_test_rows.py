"""Offline unit tests for PR-079: sealed final exam, dev-gated rounds, and Spider task."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest
import yaml

from durer.loop import LoopLedger, run_loop, run_multiseed_loop
from durer.tasks import get_task
from durer.tasks.spider import SpiderText2SQLTask
from durer.tasks.text2sql import Text2SQLTask


def _sql_row(idx: int, val: int) -> dict[str, object]:
    return {
        "id": idx,
        "sql_prompt": f"List item {idx} with value above {val}",
        "sql_context": (
            f"CREATE TABLE items_{idx} (id INT, val INT);"
            f"INSERT INTO items_{idx} VALUES (1, {val + 1}), (2, {val + 2});"
        ),
        "sql": f"SELECT id FROM items_{idx} WHERE val > {val}",
    }


def test_final_exam_excludes_train_heldout_and_legacy_test() -> None:
    # 12 train rows: 2 dev + 1 anchor + 3 train + 4 heldout + 2 leftover exam rows.
    # 6 test rows: 3 skipped legacy rows + 3 unread exam rows.
    train_rows = [_sql_row(i, i) for i in range(12)]
    test_rows = [_sql_row(100 + i, i) for i in range(6)]

    def loader(split: str) -> list[dict[str, object]]:
        return train_rows if split == "train" else test_rows

    heldout = Text2SQLTask(
        name="t_heldout",
        train_size=3,
        dev_size=2,
        anchor_size=1,
        heldout_size=4,
        drop_vacuous=True,
        rows_loader=loader,
    )
    exam = Text2SQLTask(
        name="t_exam",
        train_size=3,
        dev_size=2,
        anchor_size=1,
        heldout_size=4,
        test_size=0,
        drop_vacuous=True,
        final_exam=True,
        skip_upstream_test=3,
        sealed=True,
        rows_loader=loader,
    )
    hs = heldout.splits(seed=0)
    es = exam.splits(seed=0)

    seen_questions = {
        r["question"] for split in ("train", "dev", "anchor", "test") for r in hs[split]
    }
    seen_questions.update(
        "SQLite schema and seed statements:\n"
        f"```sql\n{r['sql_context']}\n```\n\nRequest: {r['sql_prompt']}"
        for r in test_rows[:3]
    )
    exam_questions = {r["question"] for r in es["test"]}
    err_msg = f"final exam leaked seen rows: {exam_questions & seen_questions}"
    assert not (exam_questions & seen_questions), err_msg
    assert len(es["test"]) == 5  # 2 train tail + 3 test tail
    assert get_task("text2sql_final_exam").sealed is True


def test_dev_gated_rounds_spend_only_one_final_test_cert(tmp_path: Path) -> None:
    cfg_path = tmp_path / "loop_dev_gate.yaml"
    cfg = {
        "run_id": "pr079_dev_gate",
        "out_root": str(tmp_path / "runs"),
        "model": "Qwen/Qwen3-0.6B",
        "task": "arithmetic",
        "adapter_type": "lora",
        "rounds": 3,
        "seeds": [0, 1],
        "dev_limit": 30,
        "test_limit": 40,
        "anchor_size": 8,
        "test_slicing": {"enabled": True, "offset": 0},
        "gate": {
            "drift_policy": "per_round",
            "per_round_tv_cap": 0.068,
            "round_eval_split": "dev",
            "select_by": "tv",
        },
        "dry_run_base_acc": 0.40,
        "dry_run_dev_gain": 0.25,
        "dry_run_test_gain": 0.30,
        "dry_run_kl": 0.002,
    }
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    summary = run_loop(cfg_path, dry_run=True)
    assert summary["round_eval_split"] == "dev"
    assert all(r["test_evaluated"] is False for r in summary["rounds"])
    assert all(r["promoted"] is True for r in summary["rounds"])
    assert summary["final_test_cert"] is not None
    assert summary["final_test_cert"]["promote"] is True
    assert summary["final_test_cert"]["test_slice_index"] == 0

    entries = LoopLedger(summary["ledger_path"]).load_entries()
    assert not any(e["stage"] == "base_test_eval" for e in entries)
    assert any(e["stage"] == "final_test_cert" for e in entries)

    ms = run_multiseed_loop(cfg_path, dry_run=True, out_root_base=tmp_path / "ms")
    assert ms["promote"] is True
    assert ms["n_seeds"] == 2
    assert [r["final_test_cert"]["test_slice_index"] for r in ms["runs"]] == [0, 1]


def test_spider_task_offline_and_local_sqlite(tmp_path: Path) -> None:
    task = SpiderText2SQLTask.from_rows(
        train_rows=[_sql_row(i, 1) for i in range(5)],
        test_rows=[_sql_row(10 + i, 2) for i in range(3)],
        dev_size=1,
        anchor_size=1,
    )
    splits = task.splits(seed=0)
    assert len(splits["test"]) == 3
    ex = splits["test"][0]
    assert task.is_correct(ex, f"```sql\n{ex['reference_sql']}\n```")
    assert not task.is_correct(ex, "```sql\nSELECT 999\n```")

    # Local Spider directory layout with real SQLite file.
    db_file = tmp_path / "database" / "shop" / "shop.sqlite"
    db_file.parent.mkdir(parents=True)
    conn = sqlite3.connect(db_file)
    conn.execute("CREATE TABLE products (id INTEGER PRIMARY KEY, price INTEGER)")
    conn.executemany("INSERT INTO products VALUES (?, ?)", [(1, 10), (2, 25), (3, 40)])
    conn.commit()
    conn.close()
    (tmp_path / "dev.json").write_text(
        json.dumps(
            [
                {
                    "db_id": "shop",
                    "question": "Which product ids cost more than 20?",
                    "query": "SELECT id FROM products WHERE price > 20 ORDER BY id",
                }
            ]
        ),
        encoding="utf-8",
    )
    local_task = SpiderText2SQLTask.from_local_dir(tmp_path, dev_size=1, anchor_size=1)
    local_splits = local_task.splits(seed=0)
    lex = local_splits["test"][0]
    assert local_task.is_correct(
        lex, "```sql\nSELECT id FROM products WHERE price >= 25 ORDER BY id\n```"
    )
    assert local_task.reward(lex, "```sql\nSELECT id FROM products\n```") == pytest.approx(0.1)
    assert local_task.reward(lex, "```sql\nSELECT bad_col FROM products\n```") == pytest.approx(0.0)
    assert "text2sql_spider" in get_task("text2sql_spider").name
