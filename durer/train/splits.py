"""Deterministic split manifest creation, zero-leakage verification, and selection."""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Sequence
from pathlib import Path
from typing import Any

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
    """Partition `train_examples` into disjoint `anchor`, `dev`, and `train`; isolate `test`.

    The `anchor` and `dev` splits are carved strictly from `train_examples` so the
    `test` split is never touched for checkpoint selection or KL anchoring.
    """
    n_train = len(train_examples)
    n_test = len(test_examples)
    if exclude_tail < 0 or exclude_tail > n_test:
        raise ValueError(f"exclude_tail={exclude_tail} out of bounds for test size {n_test}")
    if dev_size < 0 or anchor_size < 0:
        raise ValueError("dev_size and anchor_size must be non-negative")
    if n_train <= dev_size + anchor_size:
        raise ValueError(
            f"Train pool size ({n_train}) must exceed dev_size ({dev_size}) + "
            f"anchor_size ({anchor_size})"
        )

    shuffled = list(range(n_train))
    random.Random(seed).shuffle(shuffled)
    anchor_indices = sorted(shuffled[:anchor_size])
    dev_indices = sorted(shuffled[anchor_size : anchor_size + dev_size])
    train_indices = sorted(shuffled[anchor_size + dev_size :])
    test_indices = list(range(n_test - exclude_tail))

    splits_indices = {
        "train": train_indices,
        "dev": dev_indices,
        "anchor": anchor_indices,
        "test": test_indices,
    }
    splits_ids = {
        "train": [_canonical_id("train", i) for i in train_indices],
        "dev": [_canonical_id("train", i) for i in dev_indices],
        "anchor": [_canonical_id("train", i) for i in anchor_indices],
        "test": [_canonical_id("test", i) for i in test_indices],
    }

    assert_no_split_leakage(splits_ids)

    hash_payload = {
        "task": task_name,
        "seed": seed,
        "dev_size": dev_size,
        "anchor_size": anchor_size,
        "exclude_tail": exclude_tail,
        "n_train_pool": n_train,
        "n_test_pool": n_test,
        "splits_ids": splits_ids,
    }
    encoded = json.dumps(hash_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    manifest_sha256 = hashlib.sha256(encoded).hexdigest()

    return {
        **hash_payload,
        "counts": {name: len(ids) for name, ids in splits_ids.items()},
        "splits_indices": splits_indices,
        "manifest_sha256": manifest_sha256,
    }


def assert_no_split_leakage(splits_ids: dict[str, Sequence[str]]) -> None:
    """Verify every pair of splits has strictly disjoint canonical IDs."""
    seen: dict[str, str] = {}
    for split_name in SPLIT_NAMES:
        for item_id in splits_ids.get(split_name, ()):
            prev = seen.get(item_id)
            if prev is not None:
                raise ValueError(
                    f"Split leakage detected: {item_id!r} present in both "
                    f"{prev!r} and {split_name!r}"
                )
            seen[item_id] = split_name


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
