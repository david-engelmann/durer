"""Verify BLAKE3 vectors, verl FSDP2 integer-view sparse diff, and LoRA receipt checks."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from durer.sync_plugins import (
    DurerLoRAReceiptResolver,
    ReceiptVerificationError,
    apply_shard_delta,
    blake3_hex,
    compute_shard_delta,
    two_bucket_pack,
)
from durer.sync_plugins.vllm_lora_receipt_resolver import canonical_receipt_message


def test_pure_python_blake3_official_vectors() -> None:
    # Official BLAKE3 test vectors for empty input, "abc", and multi-chunk 1025-byte sequence.
    assert blake3_hex(b"") == "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262"
    assert blake3_hex(b"abc") == "6437b3ac38465133ffb63b75273a8db548c558465d79db03fd359c6cd5bd9d85"

    # Official BLAKE3 test vector for input length 1025 (0..250 repeating mod 251).
    seq_1025 = bytes(i % 251 for i in range(1025))
    assert (
        blake3_hex(seq_1025) == "d00278ae47eb27b34faecf67b4fe263f82d5412916c1ffd97c8cb7fb814b8444"
    )


# TST-012: Bit-exact sparse FSDP2 diff & Ed25519 LoRA receipt resolver
def test_verl_delta_sharded_bit_exact_and_tamper_rejected() -> None:
    rng = np.random.default_rng(42)
    base_f32 = rng.standard_normal((64, 64), dtype=np.float32)
    new_f32 = base_f32.copy()
    # Sparse 2% change including NaN and signed negative zero.
    new_f32[0, 0] = np.float32(-0.0) if base_f32[0, 0] != 0.0 else np.float32(1.0)
    new_f32[3, 17] = np.nan
    new_f32[10:12, 0:20] += 0.25

    delta_f32 = compute_shard_delta("layer.0.down_proj", base_f32, new_f32)
    assert 0 < delta_f32.changed_elements < delta_f32.total_elements
    recon_f32 = apply_shard_delta(base_f32, delta_f32)
    err_msg = "Reconstruction must be bit-exact including NaNs"
    assert np.array_equal(recon_f32.view(np.uint32), new_f32.view(np.uint32)), err_msg

    # Emulated BF16 / float16 2-byte uint16 view test.
    base_u16 = rng.integers(0, 65535, size=(32, 32), dtype=np.uint16)
    new_u16 = base_u16.copy()
    new_u16[5, 5] ^= 0x0001
    delta_u16 = compute_shard_delta("layer.1.q_proj", base_u16, new_u16)
    assert np.array_equal(apply_shard_delta(base_u16, delta_u16), new_u16)

    # Two-bucket bounded packing
    buckets = two_bucket_pack(
        [delta_f32, delta_u16], max_bucket_bytes=max(64, delta_f32.idx_concat.nbytes)
    )
    assert sum(len(b) for b in buckets) == 2

    # Tamper detection
    bad_delta = type(delta_u16)(**{**delta_u16.__dict__, "blake3_hex": "0" * 64})
    with pytest.raises(ValueError, match="BLAKE3 mismatch"):
        apply_shard_delta(base_u16, bad_delta)


def test_lora_receipt_resolver_valid_and_tampered_cases(tmp_path: Path) -> None:
    ring0_sk = Ed25519PrivateKey.generate()
    ring0_pk_hex = ring0_sk.public_key().public_bytes_raw().hex()
    cas_dir = tmp_path / "cas"

    adapter_bytes = b"durer-tau1-tinylora-weights-v1"
    digest_hex = blake3_hex(adapter_bytes)
    entry_dir = cas_dir / digest_hex
    entry_dir.mkdir(parents=True)
    adapter_file = entry_dir / "tiny_1.safetensors"
    adapter_file.write_bytes(adapter_bytes)

    merkle_root = "a" * 64
    sig_hex = ring0_sk.sign(canonical_receipt_message(1, digest_hex, merkle_root, 0)).hex()
    receipt_file = entry_dir / "tiny_1.receipt.sig"
    receipt_file.write_text(
        json.dumps(
            {
                "adapter_id": "tiny_1",
                "artifact_digest_hex": digest_hex,
                "committed_version": 1,
                "merkle_root_hex": merkle_root,
                "leaf_index": 0,
                "ring0_signature_hex": sig_hex,
                "ring0_pubkey_hex": ring0_pk_hex,
            }
        ),
        encoding="utf-8",
    )

    resolver = DurerLoRAReceiptResolver(ring0_pk_hex, cas_dir)
    resolved = resolver.resolve_lora("tiny_1", "Qwen/Qwen3-8B", artifact_digest_hex=digest_hex)
    assert resolved.committed_version == 1
    assert resolved.adapter_path == adapter_file

    # Wrong Ring-0 key rejected
    wrong_resolver = DurerLoRAReceiptResolver(
        Ed25519PrivateKey.generate().public_key().public_bytes_raw().hex(), cas_dir
    )
    with pytest.raises(ReceiptVerificationError, match="signature verification failed"):
        wrong_resolver.resolve_lora("tiny_1", "Qwen/Qwen3-8B")

    # Tampered payload bytes rejected
    adapter_file.write_bytes(b"corrupted-adapter-bytes")
    with pytest.raises(ReceiptVerificationError, match="BLAKE3 mismatch"):
        resolver.resolve_lora("tiny_1", "Qwen/Qwen3-8B")
