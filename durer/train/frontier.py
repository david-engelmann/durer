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
    """Online pass-rate tracker with `p (1 - p)` sampling and a uniform floor."""

    def __init__(self, examples: Sequence[dict[str, Any]]) -> None:
        self._examples = list(examples)
        self._prompt: dict[str, list[float]] = {}
        self._bucket: dict[str, list[float]] = {}

    @staticmethod
    def _rate(counts: list[float] | None, prior: float, weight: float) -> float:
        passed, total = counts or (0.0, 0.0)
        return (passed + weight * prior) / (total + weight)

    def pass_rate(self, example: dict[str, Any]) -> float:
        bucket = self._rate(self._bucket.get(_bucket(example)), 0.5, BUCKET_PRIOR_WEIGHT)
        return self._rate(self._prompt.get(str(example["id"])), bucket, BUCKET_PRIOR_WEIGHT)

    def record(self, example: dict[str, Any], *, passed: int, total: int) -> None:
        for table, key in ((self._prompt, str(example["id"])), (self._bucket, _bucket(example))):
            counts = table.setdefault(key, [0.0, 0.0])
            counts[0] += passed
            counts[1] += total

    def sample(self, rng: random.Random, n: int) -> list[dict[str, Any]]:
        """Draw `n` distinct examples (weighted reservoir: Efraimidis-Spirakis keys)."""
        signal = [p * (1.0 - p) for p in map(self.pass_rate, self._examples)]
        mean = sum(signal) / max(len(signal), 1)
        keyed = [
            (rng.random() ** (1.0 / ((1.0 - UNIFORM_SHARE) * s + UNIFORM_SHARE * mean + 1e-9)), i)
            for i, s in enumerate(signal)
        ]
        keyed.sort(reverse=True)
        return [self._examples[i] for _, i in keyed[: min(n, len(keyed))]]

    def save(self, path: str | Path) -> None:
        payload = {"prompt": self._prompt, "bucket": self._bucket}
        Path(path).write_text(json.dumps(payload) + "\n", encoding="utf-8")

    def load(self, path: str | Path) -> None:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        self._prompt = payload["prompt"]
        self._bucket = payload["bucket"]
