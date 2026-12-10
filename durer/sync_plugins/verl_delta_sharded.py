"""Shard-local FSDP2 `delta_sharded` diffing using bit-exact unsigned integer views."""

from __future__ import annotations

import struct
from dataclasses import dataclass

import numpy as np

from durer.sync_plugins._blake3 import blake3_hex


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


def _unsigned_bit_view(arr: np.ndarray) -> np.ndarray:
    """Reinterpret array elements as unsigned integers for bit-exact NaN/signed-zero diffing."""
    contiguous = np.ascontiguousarray(arr)
    itemsize = contiguous.dtype.itemsize
    if itemsize == 2:
        return contiguous.view(np.uint16).ravel()
    if itemsize == 4:
        return contiguous.view(np.uint32).ravel()
    if itemsize == 8:
        return contiguous.view(np.uint64).ravel()
    if itemsize == 1:
        return contiguous.view(np.uint8).ravel()
    raise ValueError(f"Unsupported element width {itemsize} bytes for dtype {contiguous.dtype}")


def _serialize_delta_bytes(
    shard_id: str,
    shape: tuple[int, ...],
    dtype_str: str,
    idx_concat: np.ndarray,
    val_bits: np.ndarray,
) -> bytes:
    header = (
        shard_id.encode("utf-8")
        + b"\x00"
        + dtype_str.encode("utf-8")
        + b"\x00"
        + struct.pack(f"<{len(shape) + 1}I", len(shape), *shape)
    )
    return header + idx_concat.tobytes(order="C") + val_bits.tobytes(order="C")


def compute_shard_delta(
    shard_id: str,
    base_arr: np.ndarray,
    new_arr: np.ndarray,
) -> SparseShardDelta:
    """Compute a bit-exact sparse shard delta below FSDP2 all-gather."""
    if base_arr.shape != new_arr.shape:
        raise ValueError(f"Shape mismatch: {base_arr.shape} vs {new_arr.shape}")
    if base_arr.dtype != new_arr.dtype:
        raise ValueError(f"Dtype mismatch: {base_arr.dtype} vs {new_arr.dtype}")

    base_bits = _unsigned_bit_view(base_arr)
    new_bits = _unsigned_bit_view(new_arr)
    changed_mask = base_bits != new_bits
    idx_concat = np.flatnonzero(changed_mask).astype(np.int32)
    val_bits = new_bits[idx_concat]
    val_concat = np.ascontiguousarray(new_arr).ravel()[idx_concat]
    counts = np.array([int(idx_concat.size)], dtype=np.int64)
    dtype_str = str(new_arr.dtype)

    payload_bytes = _serialize_delta_bytes(shard_id, new_arr.shape, dtype_str, idx_concat, val_bits)
    return SparseShardDelta(
        shard_id=shard_id,
        shape=tuple(new_arr.shape),
        dtype_str=dtype_str,
        counts=counts,
        idx_concat=idx_concat,
        val_concat=val_concat,
        total_elements=int(base_bits.size),
        changed_elements=int(idx_concat.size),
        blake3_hex=blake3_hex(payload_bytes),
    )


def apply_shard_delta(base_arr: np.ndarray, delta: SparseShardDelta) -> np.ndarray:
    """Verify BLAKE3 shard digest fail-closed and reconstruct exact updated shard."""
    if tuple(base_arr.shape) != delta.shape:
        raise ValueError(f"Shape mismatch: expected {delta.shape}, got {base_arr.shape}")
    if str(base_arr.dtype) != delta.dtype_str:
        raise ValueError(f"Dtype mismatch: expected {delta.dtype_str}, got {base_arr.dtype}")

    val_bits = _unsigned_bit_view(delta.val_concat)
    payload_bytes = _serialize_delta_bytes(
        delta.shard_id, delta.shape, delta.dtype_str, delta.idx_concat, val_bits
    )
    computed = blake3_hex(payload_bytes)
    if computed != delta.blake3_hex:
        raise ValueError(
            f"Shard '{delta.shard_id}' BLAKE3 mismatch: expected {delta.blake3_hex}, got {computed}"
        )

    out = np.array(base_arr, copy=True, order="C")
    out_bits = _unsigned_bit_view(out)
    out_bits[delta.idx_concat] = val_bits
    return out


def two_bucket_pack(
    deltas: list[SparseShardDelta],
    max_bucket_bytes: int,
) -> list[list[SparseShardDelta]]:
    """Partition shard deltas into bounded-memory streaming buckets."""
    if max_bucket_bytes <= 0:
        raise ValueError("max_bucket_bytes must be positive")
    buckets: list[list[SparseShardDelta]] = []
    current: list[SparseShardDelta] = []
    current_bytes = 0

    for delta in deltas:
        delta_bytes = int(delta.idx_concat.nbytes + delta.val_concat.nbytes)
        if current and current_bytes + delta_bytes > max_bucket_bytes:
            buckets.append(current)
            current = []
            current_bytes = 0
        current.append(delta)
        current_bytes += delta_bytes

    if current:
        buckets.append(current)
    return buckets
