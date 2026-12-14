"""Shard-local FSDP2 `delta_sharded` diffing backed by compiled Rust `durer._native`."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from durer import _native


@dataclass(frozen=True)
class SparseShardDelta:
    """Disjoint coordinate triples `(counts, idx_concat, val_concat)` for one FSDP2 shard."""

    shard_id: str
    shape: tuple[int, ...]
    dtype_str: str
    counts: np.ndarray
    idx_concat: np.ndarray
    val_concat: np.ndarray
    total_elements: int
    changed_elements: int
    blake3_hex: str


def compute_shard_delta(
    shard_id: str,
    base_arr: np.ndarray,
    new_arr: np.ndarray,
) -> SparseShardDelta:
    """Compute a bit-exact sparse shard delta below FSDP2 all-gather via Rust."""
    if base_arr.shape != new_arr.shape:
        raise ValueError(f"Shape mismatch: {base_arr.shape} vs {new_arr.shape}")
    if base_arr.dtype != new_arr.dtype:
        raise ValueError(f"Dtype mismatch: {base_arr.dtype} vs {new_arr.dtype}")

    contig_base = np.ascontiguousarray(base_arr)
    contig_new = np.ascontiguousarray(new_arr)
    dtype_str = str(contig_new.dtype)
    counts_raw, idx_raw, val_bytes, total_elements, changed_elements, digest_hex = (
        _native.compute_shard_delta_raw(
            shard_id,
            list(contig_new.shape),
            dtype_str,
            int(contig_new.dtype.itemsize),
            contig_base.tobytes(order="C"),
            contig_new.tobytes(order="C"),
        )
    )
    return SparseShardDelta(
        shard_id=shard_id,
        shape=tuple(contig_new.shape),
        dtype_str=dtype_str,
        counts=np.asarray(counts_raw, dtype=np.int64),
        idx_concat=np.asarray(idx_raw, dtype=np.int32),
        val_concat=np.frombuffer(val_bytes, dtype=contig_new.dtype).copy(),
        total_elements=int(total_elements),
        changed_elements=int(changed_elements),
        blake3_hex=str(digest_hex),
    )


def apply_shard_delta(base_arr: np.ndarray, delta: SparseShardDelta) -> np.ndarray:
    """Verify BLAKE3 shard digest fail-closed and reconstruct exact updated shard via Rust."""
    if tuple(base_arr.shape) != delta.shape:
        raise ValueError(f"Shape mismatch: expected {delta.shape}, got {base_arr.shape}")
    if str(base_arr.dtype) != delta.dtype_str:
        raise ValueError(f"Dtype mismatch: expected {delta.dtype_str}, got {base_arr.dtype}")

    contig_base = np.ascontiguousarray(base_arr)
    contig_val = np.ascontiguousarray(delta.val_concat)
    idx_list = [int(i) for i in np.ascontiguousarray(delta.idx_concat, dtype=np.int32).tolist()]
    out_bytes = _native.apply_shard_delta_raw(
        delta.shard_id,
        list(delta.shape),
        delta.dtype_str,
        int(contig_base.dtype.itemsize),
        contig_base.tobytes(order="C"),
        idx_list,
        contig_val.tobytes(order="C"),
        delta.blake3_hex,
    )
    return np.frombuffer(out_bytes, dtype=base_arr.dtype).reshape(delta.shape).copy()


def two_bucket_pack(
    deltas: list[SparseShardDelta],
    max_bucket_bytes: int,
) -> list[list[SparseShardDelta]]:
    """Partition shard deltas into bounded-memory streaming buckets via Rust."""
    sizes = [int(d.idx_concat.nbytes + d.val_concat.nbytes) for d in deltas]
    index_buckets = _native.two_bucket_pack_sizes(sizes, int(max_bucket_bytes))
    return [[deltas[i] for i in bucket] for bucket in index_buckets]
