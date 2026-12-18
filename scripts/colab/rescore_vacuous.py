"""Re-score saved `text2sql` gate runs the way new runs are graded.

Three corrections: drop the rows a question-blind query passes (PR-052), drop the rows whose
reference query failed the frozen audit (PR-053), and regrade every saved completion on 8
refilled databases as well as the original one (PR-054). `besides_columns` also forgives
extra columns. Needs only the saved `eval.jsonl` pairs, so no GPU or weights:

    python scripts/colab/rescore_vacuous.py /content/drive/MyDrive/durer-runs/loop
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from durer.tasks import get_task
from durer.tasks.text2sql import (
    execute_sqlite_query,
    extract_sql_query,
    is_vacuous_result,
    load_reference_audit,
    right_besides_columns,
    row_key,
    worlds_matched,
)

WORLDS = 8


def _load(path: Path) -> dict[int, dict[str, Any]]:
    rows = (json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line)
    return {int(r["idx"]): r for r in rows}


def _saved(rows: dict[int, dict[str, Any]]) -> dict[int, bool]:
    return {i: bool(r["correct"]) for i, r in rows.items()}


def _strict(
    rows: dict[int, dict[str, Any]], examples: dict[int, Any], *, besides_columns: bool = False
) -> dict[int, bool]:
    """Regrade saved completions on the original and every refilled database."""
    graded = {}
    for i, row in rows.items():
        sql = extract_sql_query(row["completion"])
        ex = examples[i]
        if row["question"] != ex["question"]:
            raise ValueError(f"row {i} of the saved eval is not row {i} of the task")
        if sql is None:
            graded[i] = False
        elif besides_columns:
            graded[i] = right_besides_columns(ex["sql_context"], ex["reference_sql"], sql, k=WORLDS)
        else:
            args = ex["sql_context"], ex["reference_sql"], sql
            graded[i] = row["correct"] and worlds_matched(*args, k=WORLDS, strict=True) == 1.0
    return graded


def _compare(base: dict[int, bool], cand: dict[int, bool], idxs: set[int]) -> dict[str, Any]:
    n = len(idxs)
    gain = sum(cand[i] and not base[i] for i in idxs)
    loss = sum(base[i] and not cand[i] for i in idxs)
    if n == 0:
        return {"n": 0}
    delta = (gain - loss) / n
    var = (gain + loss) / n - delta**2
    return {
        "n": n,
        "base_acc": round(sum(base[i] for i in idxs) / n, 4),
        "cand_acc": round(sum(cand[i] for i in idxs) / n, 4),
        "delta_pts": round(100 * delta, 2),
        "wins": gain,
        "losses": loss,
        "z": round(delta / (var / n) ** 0.5, 2) if var > 0 else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()

    vacuous = set()
    examples = {int(ex["idx"]): ex for ex in get_task("text2sql").splits(seed=0)["test"]}
    for ex in examples.values():
        ok, rows, _ = execute_sqlite_query(ex["sql_context"], ex["reference_sql"])
        if ok and rows is not None and is_vacuous_result(rows):
            vacuous.add(int(ex["idx"]))

    rejected, _ = load_reference_audit()
    wrong = {i for i, ex in examples.items() if row_key(ex) in rejected} - vacuous

    found = 0
    for cand_path in sorted(args.root.rglob("cand_test/eval.jsonl")):
        base_path = cand_path.parents[1] / "base_test" / "eval.jsonl"
        promo_path = cand_path.with_name("promotion.json")
        if not base_path.is_file() or not promo_path.is_file():
            continue
        if json.loads(promo_path.read_text(encoding="utf-8")).get("task") != "text2sql":
            continue
        base_rows, cand_rows = _load(base_path), _load(cand_path)
        base, cand = _saved(base_rows), _saved(cand_rows)
        shared = base.keys() & cand.keys()
        found += 1
        strict = _strict(base_rows, examples), _strict(cand_rows, examples)
        report = {
            "run": str(cand_path.parents[1].relative_to(args.root)),
            "all_rows": _compare(base, cand, shared),
            "meaningful_rows": _compare(base, cand, shared - vacuous),
            "vacuous_rows": _compare(base, cand, shared & vacuous),
            "meaningful_rows_strict": _compare(*strict, shared - vacuous),
            "clean_rows_strict": _compare(*strict, shared - vacuous - wrong),
            "clean_rows_besides_columns": _compare(
                _strict(base_rows, examples, besides_columns=True),
                _strict(cand_rows, examples, besides_columns=True),
                shared - vacuous - wrong,
            ),
        }
        print(json.dumps(report, indent=2))
    print(f"RESCORE_OK runs={found} vacuous_test_rows={len(vacuous)} wrong_references={len(wrong)}")


if __name__ == "__main__":
    main()
