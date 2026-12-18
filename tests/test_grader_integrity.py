"""Grader vacuity probe (PR-052) and frozen eval cone (PR-051)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from durer.loop import run_loop
from durer.sync_plugins import build_adapter_attestation
from durer.tasks import SyntheticArithmeticTask
from durer.tasks import eval_cone as cone_mod
from durer.tasks.eval_cone import EvalConeMismatchError, build_eval_cone, pin_eval_cone
from durer.tasks.jev_rubric import BLIND_RUBRIC, REFERENCE_RUBRIC, rubric_state
from durer.tasks.text2sql import (
    Text2SQLTask,
    load_reference_audit,
    right_besides_columns,
    row_key,
    saved_row_besides_columns,
)
from durer.tasks.vacuity import is_vacuous_example, probe_grader

CTX = "CREATE TABLE t (x INTEGER); INSERT INTO t VALUES (7), (8);"
SQL = {
    "good": "SELECT x FROM t",
    "empty": "SELECT x FROM t WHERE x > 99",
    "null": "SELECT MAX(x) FROM t WHERE x > 99",
    "count_one": "SELECT COUNT(*) FROM t WHERE x = 7",
}


def _sql_task(kinds: list[str], *, drop_vacuous: bool) -> Text2SQLTask:
    rows = [
        {"id": i, "sql_context": CTX, "sql": SQL[k], "sql_prompt": f"{k} {i}"}
        for i, k in enumerate(kinds)
    ]
    return Text2SQLTask(
        train_size=10,
        dev_size=8,
        anchor_size=2,
        drop_vacuous=drop_vacuous,
        rows_loader=lambda split: rows if split == "train" else rows[:1],
    )


def test_probe_vetoes_question_blind_rows_and_filter_removes_them() -> None:
    kinds = ["good", "empty", "null", "count_one"] * 25
    raw = _sql_task(kinds, drop_vacuous=False).splits(seed=0)["dev"]
    report = probe_grader(_sql_task(kinds, drop_vacuous=False), raw)
    assert report["passed"] is False
    assert report["n_wrong_answers"] >= 20
    assert report["accept_rates"]["guess"] > 0.05

    clean_task = _sql_task(kinds, drop_vacuous=True)
    clean = clean_task.splits(seed=0)
    assert all(" WHERE " not in ex["reference_sql"] for ex in clean["train"] + clean["dev"])
    assert probe_grader(clean_task, clean["dev"])["passed"] is True


def test_probe_rejects_broken_graders() -> None:
    task = SyntheticArithmeticTask(train_size=20, dev_size=10, anchor_size=4, test_size=10)
    dev = task.splits(seed=0)["dev"]
    assert probe_grader(task, dev)["passed"] is True
    assert not any(is_vacuous_example(task, ex) for ex in dev)

    class AcceptsAll(SyntheticArithmeticTask):
        def is_correct(self, example: dict[str, Any], completion: str) -> bool:
            return True

    class RejectsAll(SyntheticArithmeticTask):
        def is_correct(self, example: dict[str, Any], completion: str) -> bool:
            return False

    sizes = {"train_size": 20, "dev_size": 10, "anchor_size": 4, "test_size": 10}
    assert "accept an empty answer" in " ".join(probe_grader(AcceptsAll(**sizes), dev)["reasons"])
    assert "reference answers" in " ".join(probe_grader(RejectsAll(**sizes), dev)["reasons"])


def test_eval_cone_changes_with_grader_rows_and_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    task = SyntheticArithmeticTask(train_size=20, dev_size=10, anchor_size=4, test_size=10)
    rows = task.splits(seed=0)["test"]

    def cone(**kw: Any) -> dict[str, Any]:
        base: dict[str, Any] = {
            "manifest_sha256": "m",
            "test_rows": rows,
            "eval_config": {"limit": 10},
        }
        return build_eval_cone(task, **{**base, **kw})

    first = cone()
    # Arithmetic scores with the gsm8k grader, so that module is part of its cone.
    assert "durer.tasks.gsm8k" in first["grader_sources"]
    assert "durer.tasks.code_pytest" not in first["grader_sources"]
    assert "source_unavailable" not in first["grader_sources"].values()
    assert cone()["blake3"] == first["blake3"]
    assert pin_eval_cone(tmp_path, first) == pin_eval_cone(tmp_path, cone())

    changed = [
        cone(manifest_sha256="other"),
        cone(test_rows=[{**rows[0], "answer": "#### 0"}, *rows[1:]]),
        cone(eval_config={"limit": 11}),
    ]
    real = cone_mod._module_path
    edited = tmp_path / "gsm8k.py"
    edited.write_text(real("durer.tasks.gsm8k").read_text() + "\n# weaker\n")  # type: ignore[union-attr]
    monkeypatch.setattr(
        cone_mod, "_module_path", lambda n: edited if n == "durer.tasks.gsm8k" else real(n)
    )
    changed.append(cone())
    assert len({first["blake3"], *(c["blake3"] for c in changed)}) == 5
    with pytest.raises(EvalConeMismatchError, match="grader_sources"):
        pin_eval_cone(tmp_path, changed[-1])


def _loop_cfg(tmp_path: Path, **overrides: Any) -> Path:
    cfg: dict[str, Any] = {
        "run_id": "cone",
        "out_root": str(tmp_path / "runs"),
        "task": "arithmetic",
        "adapter_type": "lora",
        "rounds": 1,
        "dev_limit": 30,
        "test_limit": 40,
        "anchor_size": 8,
        "certificate": "none",
        "train": {"steps": 2, "rank": 4},
        "dry_run_base_acc": 0.40,
        "dry_run_dev_gain": 0.25,
        "dry_run_test_gain": 0.35,
        **overrides,
    }
    path = tmp_path / "loop.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return path


def _promotion(summary: dict[str, Any]) -> Path:
    return Path(summary["ledger_path"]).parent / "round_01" / "cand_test" / "promotion.json"


def test_grader_change_between_arms_blocks_promotion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _loop_cfg(tmp_path)
    with pytest.raises(RuntimeError, match="Simulated crash"):
        run_loop(cfg, dry_run=True, fail_after_stage="base_test_eval")
    real = cone_mod.grader_source_digests
    monkeypatch.setattr(
        cone_mod, "grader_source_digests", lambda task: {**real(task), "durer.tasks.gsm8k": "x"}
    )
    summary = run_loop(cfg, dry_run=True, resume=True)
    promo = json.loads(_promotion(summary).read_text())
    assert promo["z_pass"] is True
    assert promo["eval_cone_pass"] is False
    assert summary["rounds"][0]["promoted"] is False


def test_loop_probes_grader_and_attestation_carries_cone(tmp_path: Path) -> None:
    summary = run_loop(_loop_cfg(tmp_path, vacuity_probe={"enabled": True}), dry_run=True)
    assert summary["rounds"][0]["promoted"] is True
    promo_path = _promotion(summary)
    promo = json.loads(promo_path.read_text())
    assert (promo_path.parents[1] / "grader_probe.json").is_file()

    def attest(path: Path) -> dict[str, Any]:
        return build_adapter_attestation(
            summary["active_adapter_path"],
            adapter_id="a",
            adapter_type="lora",
            base_model_id="b",
            task_id="arithmetic",
            eval_manifest_sha256=None,
            promotion_path=path,
        )[2]

    assert attest(promo_path)["eval_cone_blake3"] == promo["eval_cone_blake3"]
    # Promotions from before the cone existed keep the old attestation shape.
    old = tmp_path / "old.json"
    old.write_text(json.dumps({k: v for k, v in promo.items() if not k.startswith("eval_cone")}))
    assert "eval_cone_blake3" not in attest(old)


def test_loop_stops_before_training_when_the_probe_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(SyntheticArithmeticTask, "is_correct", lambda self, ex, c: True)
    with pytest.raises(ValueError, match="failed the vacuity probe"):
        run_loop(_loop_cfg(tmp_path, vacuity_probe={"enabled": True}), dry_run=True)
    assert not list((tmp_path / "runs").rglob("train"))


def test_reference_audit_removes_the_rows_it_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    rows = [
        {"id": i, "sql_context": CTX, "sql": f"SELECT x + {i} FROM t", "sql_prompt": f"p {i}"}
        for i in range(12)
    ]
    sizes = {"train_size": 4, "dev_size": 3, "anchor_size": 2}

    def task(**kwargs: Any) -> Text2SQLTask:
        loader = {"rows_loader": lambda split: rows if split == "train" else rows[:1]}
        return Text2SQLTask(**sizes, **loader, **kwargs)

    everything = [ex for part in task().splits(seed=0).values() for ex in part]
    bad = next(ex for ex in everything if ex["id"].startswith("train"))
    monkeypatch.setattr(
        "durer.tasks.text2sql.load_reference_audit", lambda: (frozenset({row_key(bad)}), "digest")
    )
    audited = task(drop_wrong_references=True)
    kept = [ex["question"] for part in audited.splits(seed=0).values() for ex in part]
    assert bad["question"] not in kept and audited.reference_audit == "digest"


def test_frozen_reference_audit_still_matches_the_row_format() -> None:
    """A new prompt template would change every key and silently switch the filter off."""
    rejected, digest = load_reference_audit()
    assert len(rejected) == 8102 and len(digest) == 64
    raw = {"id": 1, "sql_context": CTX, "sql": "SELECT x FROM t", "sql_prompt": "List x"}
    task = Text2SQLTask(
        train_size=1, dev_size=0, anchor_size=0, rows_loader=lambda split: [raw] if split else []
    )
    assert row_key(task.splits(seed=0)["train"][0]) == "2e7f7a5913a4154c"


@pytest.mark.parametrize(
    ("sql", "forgiven"),
    [
        ("SELECT name, n FROM p WHERE n > 1", True),
        ("SELECT n, name, id FROM p WHERE n > 1", True),  # extra column, other order
        ("SELECT * FROM p WHERE n > 1", True),
        ("SELECT name FROM p WHERE n > 1", False),  # a column is missing
        ("SELECT name, id FROM p WHERE n > 1", False),  # a different column
        ("SELECT name, n FROM p WHERE n >= 1", False),  # different rows
        ("SELECT nope FROM p", False),
    ],
)
def test_extra_columns_are_forgiven_but_wrong_rows_are_not(sql: str, forgiven: bool) -> None:
    ctx = (
        "CREATE TABLE p (id INTEGER, name TEXT, n INTEGER);"
        "INSERT INTO p VALUES (1, 'a', 1), (2, 'b', 2), (3, 'c', 5), (4, 'd', 9);"
    )
    reference = "SELECT name, n FROM p WHERE n > 1"
    assert right_besides_columns(ctx, reference, sql, k=8) is forgiven
    row = {
        "question": f"SQLite schema and seed statements:\n```sql\n{ctx}\n```\n\nRequest: List",
        "reference": reference,
        "completion": f"```sql\n{sql}\n```",
        "correct": False,
    }
    assert saved_row_besides_columns(row) is forgiven
    assert saved_row_besides_columns({**row, "question": "2 + 2?"}) is None


def test_jev_rubric_shows_the_reference_only_when_asked() -> None:
    example = {"question": "Request: List x", "sql_context": CTX, "reference_sql": "SELECT 1"}
    assert "correct_query" not in rubric_state(example, "SELECT x", reference=False)
    assert rubric_state(example, "SELECT x", reference=True)["correct_query"] == "SELECT 1"
    for question in BLIND_RUBRIC.values():
        assert "correct_query" not in question["instructions"]
    for question in REFERENCE_RUBRIC.values():
        assert "`correct_query`" in question["instructions"]
