"""Frontier sampling (PR-055): spend rollouts on prompts the policy solves some of the time.

A group where every rollout passes or every rollout fails teaches nothing. Expected signal
is `p (1 - p)` for pass rate `p`. Few prompts are seen twice in a short round, so each
prompt's estimate starts from its bucket (the task's own complexity label) and moves to the
prompt's own record as evidence arrives.
"""

from __future__ import annotations

import json
import random
from collections.abc import Sequence
from pathlib import Path
from typing import Any

BUCKET_PRIOR_WEIGHT = 4.0
UNIFORM_SHARE = 0.2


def _bucket(example: dict[str, Any]) -> str:
    meta = example.get("meta")
    return str(meta.get("complexity")) if isinstance(meta, dict) else "all"


class FrontierSampler:
    """Online pass-rate tracker with `p (1 - p)` sampling, saturation floor, and stats."""

    def __init__(
        self,
        examples: Sequence[dict[str, Any]],
        *,
        low_band: float = 0.10,
        high_band: float = 0.90,
        saturated_min_trials: int = 8,
        saturated_floor: float = 0.05,
    ) -> None:
        self._examples = list(examples)
        self._prompt: dict[str, list[float]] = {}
        self._bucket: dict[str, list[float]] = {}
        self.low_band = float(low_band)
        self.high_band = float(high_band)
        self.saturated_min_trials = int(saturated_min_trials)
        self.saturated_floor = float(saturated_floor)

    @staticmethod
    def _rate(counts: list[float] | None, prior: float, weight: float) -> float:
        passed, total = counts or (0.0, 0.0)
        return (passed + weight * prior) / (total + weight)

    def pass_rate(self, example: dict[str, Any]) -> float:
        bucket = self._rate(self._bucket.get(_bucket(example)), 0.5, BUCKET_PRIOR_WEIGHT)
        return self._rate(self._prompt.get(str(example["id"])), bucket, BUCKET_PRIOR_WEIGHT)

    def _is_saturated(self, example: dict[str, Any]) -> bool:
        counts = self._prompt.get(str(example["id"]))
        if counts is None or counts[1] < self.saturated_min_trials:
            return False
        emp_rate = counts[0] / counts[1]
        return emp_rate < self.low_band or emp_rate > self.high_band

    def stats(self) -> dict[str, int]:
        """Classify tracked examples into frontier, solved, dead, and unseen counts."""
        frontier = solved = dead = unseen = 0
        for ex in self._examples:
            counts = self._prompt.get(str(ex["id"]))
            if counts is None or counts[1] <= 0:
                unseen += 1
            elif counts[1] >= self.saturated_min_trials:
                emp_rate = counts[0] / counts[1]
                if emp_rate < self.low_band:
                    dead += 1
                elif emp_rate > self.high_band:
                    solved += 1
                else:
                    frontier += 1
            else:
                frontier += 1
        return {
            "frontier_count": frontier,
            "solved_count": solved,
            "dead_count": dead,
            "unseen_count": unseen,
        }

    def record(self, example: dict[str, Any], *, passed: int, total: int) -> None:
        for table, key in ((self._prompt, str(example["id"])), (self._bucket, _bucket(example))):
            counts = table.setdefault(key, [0.0, 0.0])
            counts[0] += passed
            counts[1] += total

    def sample(self, rng: random.Random, n: int) -> list[dict[str, Any]]:
        """Draw `n` distinct examples (weighted reservoir: Efraimidis-Spirakis keys)."""
        signal = [p * (1.0 - p) for p in map(self.pass_rate, self._examples)]
        mean = sum(signal) / max(len(signal), 1)
        weights = []
        for ex, s in zip(self._examples, signal, strict=True):
            w = (1.0 - UNIFORM_SHARE) * s + UNIFORM_SHARE * mean + 1e-9
            if self._is_saturated(ex):
                w *= self.saturated_floor
            weights.append(max(w, 1e-12))
        keyed = [(rng.random() ** (1.0 / w), i) for i, w in enumerate(weights)]
        keyed.sort(reverse=True)
        return [self._examples[i] for _, i in keyed[: min(n, len(keyed))]]

    def save(self, path: str | Path) -> None:
        payload = {"prompt": self._prompt, "bucket": self._bucket}
        Path(path).write_text(json.dumps(payload) + "\n", encoding="utf-8")

    def load(self, path: str | Path) -> None:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        self._prompt = payload["prompt"]
        self._bucket = payload["bucket"]
