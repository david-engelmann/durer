"""Ed25519 receipt-verifying vLLM LoRA resolver and RFC-6962 BLAKE3 Merkle verifier."""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from pathlib import Path

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from durer._native import blake3_hex


def blake3_digest(data: bytes) -> bytes:
    """Return raw 32-byte BLAKE3 digest via compiled Rust `durer._native`."""
    return bytes.fromhex(blake3_hex(data))


COMMIT_DOMAIN_SEP = b"DURER-COMMIT-V1\x00"
RECEIPT_DOMAIN_SEP = b"DURER-RECEIPT-V1\x00"


class ReceiptVerificationError(ValueError):
    """Raised when a LoRA receipt, signature, or BLAKE3 payload check fails."""


@dataclass(frozen=True)
class ResolvedLoRA:
    """Verified runtime LoRA adapter ready for vLLM hot-swap."""

    lora_name: str
    adapter_path: Path
    artifact_digest_hex: str
    committed_version: int
    merkle_root_hex: str
    leaf_index: int


def canonical_commit_message(
    timescale: str,
    target_model: str,
    base_weight_version: int,
    artifact_digest_hex: str,
) -> bytes:
    """Build exact canonical commit payload signed by Ring-1 witnesses."""
    return (
        COMMIT_DOMAIN_SEP
        + timescale.encode("utf-8")
        + b"\x00"
        + target_model.encode("utf-8")
        + b"\x00"
        + struct.pack(">Q", base_weight_version)
        + artifact_digest_hex.encode("utf-8")
    )


def canonical_receipt_message(
    committed_version: int,
    artifact_digest_hex: str,
    merkle_root_hex: str,
    leaf_index: int,
) -> bytes:
    """Build exact canonical receipt payload signed by Ring 0."""
    return (
        RECEIPT_DOMAIN_SEP
        + struct.pack(">Q", committed_version)
        + artifact_digest_hex.encode("utf-8")
        + b"\x00"
        + merkle_root_hex.encode("utf-8")
        + b"\x00"
        + struct.pack(">Q", leaf_index)
    )


def _largest_power_of_two_less_than(n: int) -> int:
    k = 1
    while (k << 1) < n:
        k <<= 1
    return k


def verify_merkle_inclusion_proof(
    leaf_bytes: bytes,
    leaf_index: int,
    tree_size: int,
    audit_path_hex: list[str],
    expected_root_hex: str,
) -> bool:
    """Verify an RFC-6962 BLAKE3 inclusion proof produced by `durer-commitd`."""
    if tree_size <= 0 or leaf_index < 0 or leaf_index >= tree_size:
        return False

    audit_path = [bytes.fromhex(h) for h in audit_path_hex]
    expected_root = bytes.fromhex(expected_root_hex)
    leaf_hash = blake3_digest(b"\x00" + leaf_bytes)

    def eval_node(m: int, n: int) -> tuple[bytes, int] | None:
        if n == 1:
            return leaf_hash, 0
        k = _largest_power_of_two_less_than(n)
        if m < k:
            res = eval_node(m, k)
            if res is None:
                return None
            left, used = res
            if used >= len(audit_path):
                return None
            right = audit_path[used]
            return blake3_digest(b"\x01" + left + right), used + 1
        res = eval_node(m - k, n - k)
        if res is None:
            return None
        right, used = res
        if used >= len(audit_path):
            return None
        left = audit_path[used]
        return blake3_digest(b"\x01" + left + right), used + 1

    evaluated = eval_node(leaf_index, tree_size)
    if evaluated is None:
        return False
    root, used = evaluated
    return used == len(audit_path) and root == expected_root


class DurerLoRAReceiptResolver:
    """Fail-closed vLLM runtime LoRA resolver verifying Ring-0 Ed25519 receipts."""

    def __init__(self, ring0_pubkey_hex: str, cas_dir: str | Path) -> None:
        pubkey_bytes = bytes.fromhex(ring0_pubkey_hex.strip())
        if len(pubkey_bytes) != 32:
            raise ValueError("ring0_pubkey_hex must decode to 32 Ed25519 public key bytes")
        self._ring0_pubkey = Ed25519PublicKey.from_public_bytes(pubkey_bytes)
        self._ring0_pubkey_hex = pubkey_bytes.hex()
        self.cas_dir = Path(cas_dir)

    def resolve_lora(
        self,
        lora_name: str,
        base_model_name: str,
        artifact_digest_hex: str | None = None,
    ) -> ResolvedLoRA:
        """Locate and cryptographically verify `<cas_dir>/<digest>/<lora_name>.receipt.sig`."""
        _ = base_model_name
        if artifact_digest_hex is not None:
            candidate_dirs = [self.cas_dir / artifact_digest_hex]
        else:
            candidate_dirs = (
                sorted(
                    (p for p in self.cas_dir.iterdir() if p.is_dir()),
                    reverse=True,
                )
                if self.cas_dir.exists()
                else []
            )

        receipt_path: Path | None = None
        for d in candidate_dirs:
            cand = d / f"{lora_name}.receipt.sig"
            if cand.is_file():
                receipt_path = cand
                break

        if receipt_path is None:
            raise ReceiptVerificationError(
                f"Missing Ring-0 receipt for adapter {lora_name!r} under {self.cas_dir}"
            )

        try:
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ReceiptVerificationError(f"Unreadable receipt {receipt_path}: {exc}") from exc

        if receipt.get("adapter_id") != lora_name:
            raise ReceiptVerificationError(
                f"Receipt adapter_id {receipt.get('adapter_id')!r} != {lora_name!r}"
            )

        digest_hex = str(receipt.get("artifact_digest_hex", ""))
        if artifact_digest_hex is not None and digest_hex != artifact_digest_hex:
            raise ReceiptVerificationError("Receipt artifact_digest_hex mismatch")

        adapter_path = receipt_path.parent / f"{lora_name}.safetensors"
        if not adapter_path.is_file():
            raise ReceiptVerificationError(f"Missing staged adapter binary: {adapter_path}")

        actual_digest = blake3_hex(adapter_path.read_bytes())
        if actual_digest != digest_hex:
            raise ReceiptVerificationError(
                f"Adapter BLAKE3 mismatch: expected {digest_hex}, got {actual_digest}"
            )

        committed_version = int(receipt["committed_version"])
        merkle_root_hex = str(receipt["merkle_root_hex"])
        leaf_index = int(receipt["leaf_index"])
        sig_hex = str(receipt["ring0_signature_hex"])

        msg = canonical_receipt_message(committed_version, digest_hex, merkle_root_hex, leaf_index)
        try:
            self._ring0_pubkey.verify(bytes.fromhex(sig_hex), msg)
        except (InvalidSignature, ValueError) as exc:
            raise ReceiptVerificationError(
                f"Ring-0 Ed25519 signature verification failed for {lora_name!r}: {exc}"
            ) from exc

        return ResolvedLoRA(
            lora_name=lora_name,
            adapter_path=adapter_path,
            artifact_digest_hex=digest_hex,
            committed_version=committed_version,
            merkle_root_hex=merkle_root_hex,
            leaf_index=leaf_index,
        )


# Compatibility alias matching blueprint specification terminology.
AegisLoRAReceiptResolver = DurerLoRAReceiptResolver
