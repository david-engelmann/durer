"""Append-only JSONL loop ledger backed by compiled Rust `durer._native.PyLoopLedger`."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from durer._native import PyLoopLedger


class LoopLedger:
    """Persists per-stage completion records in `<run_dir>/ledger.jsonl` via Rust."""

    def __init__(self, path: str | Path) -> None:
        self._inner = PyLoopLedger(str(path))
        self.path = Path(self._inner.path_str)

    def load_entries(self) -> list[dict[str, Any]]:
        """Read all valid JSONL entries currently stored in `ledger.jsonl`."""
        return list(json.loads(self._inner.load_entries_json()))

    def completed_map(self) -> dict[tuple[int, str], dict[str, Any]]:
        """Return mapping `(round_idx, stage) -> entry` for all completed stages."""
        rows = json.loads(self._inner.completed_map_json())
        return {(int(r), str(s)): dict(entry) for r, s, entry in rows}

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
        return dict(
            json.loads(
                self._inner.record_json(
                    int(round_idx),
                    stage,
                    status,
                    json.dumps(metrics) if metrics is not None else None,
                    json.dumps(artifacts) if artifacts is not None else None,
                )
            )
        )
