"""Deterministic split manifest creation & zero-leakage guard backed by Rust `durer._native`."""

from __future__ import annotations

import json
import random
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from durer import _native

SPLIT_NAMES: tuple[str, ...] = ("train", "dev", "anchor", "test")


def _canonical_id(prefix: str, idx: int) -> str:
    return f"{prefix}:{idx}"


def build_split_manifest(
    task_name: str,
    train_examples: Sequence[dict[str, Any]],
    test_examples: Sequence[dict[str, Any]],
    *,
    seed: int = 0,
    dev_size: int = 500,
    anchor_size: int = 32,
    exclude_tail: int = 0,
) -> dict[str, Any]:
    """Partition `train_examples` into disjoint `anchor`, `dev`, and `train`; isolate `test`."""
    if dev_size < 0 or anchor_size < 0 or exclude_tail < 0:
        raise ValueError("dev_size, anchor_size, and exclude_tail must be non-negative")
    raw = _native.build_split_manifest_json(
        task_name,
        len(train_examples),
        len(test_examples),
        seed,
        dev_size,
        anchor_size,
        exclude_tail,
    )
    return json.loads(raw)


def assert_no_split_leakage(splits_ids: dict[str, Sequence[str]]) -> None:
    """Verify every pair of splits has strictly disjoint canonical IDs via compiled Rust."""
    serializable = {k: list(v) for k, v in splits_ids.items()}
    _native.assert_no_split_leakage_json(json.dumps(serializable))


def write_split_manifest(manifest: dict[str, Any], path: str | Path) -> Path:
    """Write canonical split manifest JSON to disk."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return out


def load_split_manifest(path: str | Path) -> dict[str, Any]:
    """Read and validate a split manifest JSON from disk."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    assert_no_split_leakage(data["splits_ids"])
    return data


def apply_split_manifest(
    manifest: dict[str, Any],
    train_examples: Sequence[dict[str, Any]],
    test_examples: Sequence[dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    """Materialize disjoint `train`, `dev`, `anchor`, and `test` lists from a manifest."""
    idx_map = manifest["splits_indices"]
    out: dict[str, list[dict[str, Any]]] = {}
    for name in ("train", "dev", "anchor"):
        rows: list[dict[str, Any]] = []
        for idx in idx_map[name]:
            row = dict(train_examples[idx])
            row["idx"] = idx
            row["id"] = _canonical_id("train", idx)
            rows.append(row)
        out[name] = rows

    test_rows: list[dict[str, Any]] = []
    for idx in idx_map["test"]:
        row = dict(test_examples[idx])
        row["idx"] = idx
        row["id"] = _canonical_id("test", idx)
        test_rows.append(row)
    out["test"] = test_rows
    return out


def select_split_examples(
    split_rows: Sequence[dict[str, Any]],
    *,
    limit: int | None = None,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Deterministically subsample `limit` rows from a materialized split."""
    if limit is None:
        return list(split_rows)
    if limit < 0 or limit > len(split_rows):
        raise ValueError(f"limit={limit} out of range for split of size {len(split_rows)}")
    indices = sorted(random.Random(seed).sample(range(len(split_rows)), limit))
    return [split_rows[i] for i in indices]
