"""Measure Jev against executed SQL results (PR-053).

    python scripts/jev/calibrate.py build  --out runs/jev
    durer-cli jev-ask --requests runs/jev/requests.jsonl --out runs/jev/answers.jsonl ...
    python scripts/jev/calibrate.py report --out runs/jev

Uses training rows only. Correct means right on the original database and on 8 refilled ones.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from durer.tasks import get_task
from durer.tasks.jev_rubric import (
    BLIND_RUBRIC,
    REFERENCE_RUBRIC,
    failure_question,
    rubric_state,
)
from durer.tasks.text2sql import execute_sqlite_query, extract_sql_query, worlds_matched

_END = r"(?=\sGROUP BY|\sORDER BY|\sHAVING|\sLIMIT|\)|$)"
Rewrite = Callable[[str], str]


def _sub(pattern: str, new: str) -> Rewrite:
    return lambda q: re.sub(pattern, new, q, count=1, flags=re.I | re.S)


# Each rewrite plants one known mistake: name -> (failure kind, rewrite).
MISTAKES: dict[str, tuple[str, Rewrite]] = {
    "drop_where": ("missing_filter", _sub(rf"\sWHERE\s.*?{_END}", "")),
    "drop_and": ("missing_filter", _sub(r"\sAND\s[^()]*?(?=\sAND|\sGROUP BY|\sORDER BY|\)|$)", "")),
    "and_or": ("wrong_filter_logic", _sub(r"\bAND\b", "OR")),
    "gt_ge": ("wrong_boundary", _sub(r">(?!=)", ">=")),
    "ge_gt": ("wrong_boundary", _sub(r">=", ">")),
    "lt_le": ("wrong_boundary", _sub(r"<(?![=>])", "<=")),
    "sum_avg": ("wrong_aggregate", _sub(r"\bSUM\(", "AVG(")),
    "avg_max": ("wrong_aggregate", _sub(r"\bAVG\(", "MAX(")),
    "max_min": ("wrong_aggregate", _sub(r"\bMAX\(", "MIN(")),
    "inner_left": ("wrong_join", _sub(r"\b(INNER )?JOIN\b", "LEFT JOIN")),
    "count_distinct": ("missing_distinct", _sub(r"COUNT\(DISTINCT ", "COUNT(")),
    "drop_desc": ("wrong_order_or_limit", _sub(r"\sDESC", "")),
}


def _right(ex: dict[str, Any], sql: str) -> bool:
    ctx, ref = str(ex["sql_context"]), str(ex["reference_sql"])
    return worlds_matched(ctx, ref, sql, k=8, strict=True) == 1.0


def build(out: Path, *, per_mistake: int, references: int) -> None:
    train = get_task("text2sql_heldout").splits(seed=0)["train"]
    by_id = {ex["id"]: ex for ex in train}
    rng = random.Random(0)
    items: list[dict[str, Any]] = []

    rollouts = out / "rollouts" / "eval.jsonl"
    rows = [json.loads(line) for line in rollouts.read_text().splitlines() if line]
    for row in rows:
        sql = extract_sql_query(row["completion"])
        if sql is not None and execute_sqlite_query(by_id[row["id"]]["sql_context"], sql)[0]:
            items.append({"source": "rollout", "ex": by_id[row["id"]], "sql": sql})

    used = {row["id"] for row in rows}
    pool = [ex for ex in train if ex["id"] not in used]
    rng.shuffle(pool)
    items += [
        {"source": "reference", "ex": ex, "sql": ex["reference_sql"]} for ex in pool[:references]
    ]
    count: Counter[str] = Counter()
    for ex in pool[references:]:
        options = [(n, k, f(ex["reference_sql"])) for n, (k, f) in MISTAKES.items()]
        rng.shuffle(options)
        for name, kind, sql in options:
            full = count[name] >= per_mistake or sql == ex["reference_sql"]
            if full or not execute_sqlite_query(ex["sql_context"], sql)[0] or _right(ex, sql):
                continue
            count[name] += 1
            items.append({"source": "planted", "ex": ex, "sql": sql, "name": name, "kind": kind})
            break

    with (
        (out / "requests.jsonl").open("w", encoding="utf-8") as req,
        (out / "labels.jsonl").open("w", encoding="utf-8") as lab,
    ):
        for i, item in enumerate(items):
            ex, sql = item.pop("ex"), item.pop("sql")
            label = {**item, "row": ex["id"], "sql": sql, "correct": _right(ex, sql)}
            lab.write(json.dumps({"id": i, **label}) + "\n")
            ref_questions = {**REFERENCE_RUBRIC, "failure": failure_question()}
            for mode, questions in (("blind", BLIND_RUBRIC), ("ref", ref_questions)):
                state = rubric_state(ex, sql, reference=mode == "ref")
                req.write(
                    json.dumps({"id": f"{i}:{mode}", "state": state, "questions": questions}) + "\n"
                )
    print(f"BUILD_OK items={len(items)} planted={dict(count)}")


def auc(scores: Iterable[float], labels: Iterable[bool]) -> float | None:
    """Chance that a random correct query scores above a random wrong one."""
    pairs = list(zip(scores, labels, strict=True))
    good, bad = [s for s, ok in pairs if ok], [s for s, ok in pairs if not ok]
    if not good or not bad:
        return None
    wins = sum((g > b) + 0.5 * (g == b) for g in good for b in bad)
    return round(wins / (len(good) * len(bad)), 3)


def report(out: Path) -> dict[str, Any]:
    labels = [json.loads(x) for x in (out / "labels.jsonl").read_text().splitlines()]
    raw = [json.loads(x) for x in (out / "answers.jsonl").read_text().splitlines()]
    answers: dict[int, dict[str, Any]] = defaultdict(dict)
    for row in raw:
        answers[int(row["id"].split(":")[0])].update(row["answers"])
    groups = {
        "rollouts": [x for x in labels if x["source"] == "rollout"],
        "planted_vs_reference": [x for x in labels if x["source"] != "rollout"],
    }
    result: dict[str, Any] = {"input_tokens": sum(r["input_tokens"] for r in raw)}
    for group, items in groups.items():
        ok = [x["correct"] for x in items]
        table = {
            q: auc((answers[x["id"]][q]["noul"] for x in items), ok)
            for q in (*BLIND_RUBRIC, *REFERENCE_RUBRIC)
        }
        for name, rubric in (("blind", BLIND_RUBRIC), ("ref", REFERENCE_RUBRIC)):
            table[f"{name}_min"] = auc(
                (min(answers[x["id"]][q]["noul"] for q in rubric) for x in items), ok
            )
        result[group] = {"n": len(items), "correct": sum(ok), "auc": table}
        for q in ("overall", "ref_overall"):
            bins: dict[int, list[bool]] = defaultdict(list)
            for x in items:
                bins[min(int(answers[x["id"]][q]["noul"] * 5), 4)].append(x["correct"])
            result[group][f"{q}_calibration"] = {
                f"{b / 5:.1f}-{(b + 1) / 5:.1f}": [len(v), round(sum(v) / len(v), 2)]
                for b, v in sorted(bins.items())
            }
    planted = [x for x in labels if x["source"] == "planted"]
    by_kind: dict[str, list[bool]] = defaultdict(list)
    flagged: dict[str, list[bool]] = defaultdict(list)
    for x in planted:
        by_kind[x["kind"]].append(answers[x["id"]]["failure"]["choice"] == x["kind"])
        flagged[x["name"]].append(answers[x["id"]]["overall"]["noul"] < 0.5)
    result["failure_kind_accuracy"] = {
        k: [len(v), round(sum(v) / len(v), 2)] for k, v in sorted(by_kind.items())
    }
    result["blind_overall_catches"] = {
        k: [len(v), round(sum(v) / len(v), 2)] for k, v in sorted(flagged.items())
    }
    (out / "report.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("build", "report"))
    parser.add_argument("--out", type=Path, default=Path("runs/jev"))
    parser.add_argument("--per-mistake", type=int, default=40)
    parser.add_argument("--references", type=int, default=300)
    args = parser.parse_args()
    if args.command == "build":
        build(args.out, per_mistake=args.per_mistake, references=args.references)
    else:
        print(json.dumps(report(args.out), indent=2))


if __name__ == "__main__":
    main()
