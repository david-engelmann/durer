"""Append-only JSONL loop ledger for crash-safe resumption of `durer loop`."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


class LoopLedger:
    """Persists per-stage completion records in `<run_dir>/ledger.jsonl`."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def load_entries(self) -> list[dict[str, Any]]:
        """Read all valid JSONL entries currently stored in `ledger.jsonl`."""
        if not self.path.exists():
            return []
        entries: list[dict[str, Any]] = []
        for raw in self.path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line:
                continue
            entries.append(json.loads(line))
        return entries

    def completed_map(self) -> dict[tuple[int, str], dict[str, Any]]:
        """Return mapping `(round_idx, stage) -> entry` for all completed stages."""
        completed: dict[tuple[int, str], dict[str, Any]] = {}
        for entry in self.load_entries():
            if entry.get("status") != "failed":
                completed[(int(entry["round"]), str(entry["stage"]))] = entry
        return completed

    def record(
        self,
        round_idx: int,
        stage: str,
        *,
        status: str = "ok",
        metrics: dict[str, Any] | None = None,
        artifacts: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Append one atomic JSONL record and flush immediately."""
        entry: dict[str, Any] = {
            "round": int(round_idx),
            "stage": str(stage),
            "status": status,
            "timestamp": datetime.now(UTC).isoformat(),
            "metrics": metrics or {},
            "artifacts": artifacts or {},
        }
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, sort_keys=True) + "\n")
            fh.flush()
        return entry
