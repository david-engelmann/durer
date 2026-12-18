"""Find upstream `text2sql` rows whose reference query does not answer the question.

    python scripts/jev/audit_references.py requests --out runs/jev/audit
    durer-cli jev-ask --requests runs/jev/audit/requests.jsonl ...
    python scripts/jev/audit_references.py freeze --out runs/jev/audit

`freeze` writes the rejected rows to `durer/tasks/`, so nobody needs the API to load
the task. The audit sees only the dataset, never a model's answers, so it cannot favor a
candidate over its baseline.
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

from durer.tasks.jev_rubric import BLIND_RUBRIC, rubric_state
from durer.tasks.text2sql import (
    REFERENCE_AUDIT_PATH,
    _collect_executable_rows,
    _default_hf_rows,
    row_key,
)

JEV_MODEL = "jev-1.16.0"
THRESHOLD = 0.5


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("requests", "freeze"))
    parser.add_argument("--out", type=Path, default=Path("runs/jev/audit"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    if args.command == "requests":
        # The upstream test rows are only used to re-score older `text2sql` runs.
        rows = [
            ex
            for split in ("train", "test")
            for ex in _collect_executable_rows(
                _default_hf_rows(split), limit=10**9, prefix=split, drop_vacuous=True
            )
        ]
        question = {"overall": BLIND_RUBRIC["overall"]}
        with (args.out / "requests.jsonl").open("w", encoding="utf-8") as fh:
            for ex in rows:
                state = rubric_state(ex, str(ex["reference_sql"]), reference=False)
                fh.write(
                    json.dumps({"id": row_key(ex), "state": state, "questions": question}) + "\n"
                )
        print(f"REQUESTS_OK rows={len(rows)}")
        return

    scores = {}
    for line in (args.out / "answers.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        scores[row["id"]] = row["answers"]["overall"]["noul"]
    rejected = sorted(k for k, p in scores.items() if p < THRESHOLD)
    payload = {
        "dataset": "gretelai/synthetic_text_to_sql",
        "judge": JEV_MODEL,
        "question": BLIND_RUBRIC["overall"],
        "threshold": THRESHOLD,
        "audited": len(scores),
        "rejected": rejected,
    }
    raw = json.dumps(payload, sort_keys=True).encode("utf-8")
    REFERENCE_AUDIT_PATH.write_bytes(gzip.compress(raw, mtime=0))
    print(f"FREEZE_OK audited={len(scores)} rejected={len(rejected)}")


if __name__ == "__main__":
    main()
