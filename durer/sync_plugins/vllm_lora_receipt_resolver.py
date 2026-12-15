"""Ed25519 receipt-verifying vLLM LoRA resolver and RFC-6962 BLAKE3 Merkle verifier."""

from __future__ import annotations

import importlib.util
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from durer import _native


def blake3_digest(data: bytes) -> bytes:
    """Return raw 32-byte BLAKE3 digest via compiled Rust `durer._native`."""
    return bytes.fromhex(_native.blake3_hex(data))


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
    """Build exact canonical commit payload signed by Ring-1 witnesses via Rust."""
    return bytes(
        _native.canonical_commit_message(
            timescale,
            target_model,
            int(base_weight_version),
            artifact_digest_hex,
        )
    )


def canonical_receipt_message(
    committed_version: int,
    artifact_digest_hex: str,
    merkle_root_hex: str,
    leaf_index: int,
) -> bytes:
    """Build exact canonical receipt payload signed by Ring 0 via Rust."""
    return bytes(
        _native.canonical_receipt_message(
            int(committed_version),
            artifact_digest_hex,
            merkle_root_hex,
            int(leaf_index),
        )
    )


def verify_merkle_inclusion_proof(
    leaf_bytes: bytes,
    leaf_index: int,
    tree_size: int,
    audit_path_hex: list[str],
    expected_root_hex: str,
) -> bool:
    """Verify an RFC-6962 BLAKE3 inclusion proof produced by `durer-commitd` via Rust."""
    return bool(
        _native.verify_merkle_inclusion_proof(
            leaf_bytes,
            int(leaf_index),
            int(tree_size),
            list(audit_path_hex),
            expected_root_hex,
        )
    )


class DurerLoRAReceiptResolver:
    """Fail-closed vLLM runtime LoRA resolver verifying Ring-0 Ed25519 receipts."""

    def __init__(self, ring0_pubkey_hex: str, cas_dir: str | Path) -> None:
        pubkey_bytes = bytes.fromhex(ring0_pubkey_hex.strip())
        if len(pubkey_bytes) != 32:
            raise ValueError("ring0_pubkey_hex must decode to 32 Ed25519 public key bytes")
        self._ring0_pubkey_hex = pubkey_bytes.hex()
        self.cas_dir = Path(cas_dir)

    def resolve_lora(
        self,
        lora_name: str,
        base_model_name: str,
        artifact_digest_hex: str | None = None,
    ) -> ResolvedLoRA:
        """Locate and verify `<cas_dir>/<digest>/<lora_name>.receipt.sig` via compiled Rust."""
        _ = base_model_name
        try:
            payload = json.loads(
                _native.resolve_cas_lora_receipt_json(
                    self._ring0_pubkey_hex,
                    str(self.cas_dir),
                    lora_name,
                    artifact_digest_hex,
                )
            )
        except (ValueError, OSError) as exc:
            raise ReceiptVerificationError(str(exc)) from exc

        return ResolvedLoRA(
            lora_name=str(payload["lora_name"]),
            adapter_path=Path(str(payload["adapter_path"])),
            artifact_digest_hex=str(payload["artifact_digest_hex"]),
            committed_version=int(payload["committed_version"]),
            merkle_root_hex=str(payload["merkle_root_hex"]),
            leaf_index=int(payload["leaf_index"]),
        )


# Compatibility alias matching blueprint specification terminology.
AegisLoRAReceiptResolver = DurerLoRAReceiptResolver


def register_durer_lora_resolver(
    ring0_pubkey_hex: str | None = None,
    cas_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Register `DurerLoRAReceiptResolver` with vLLM when installed (`vllm.general_plugins`)."""
    pubkey = (ring0_pubkey_hex or os.environ.get("DURER_RING0_PUBKEY_HEX", "")).strip()
    cas_raw = cas_dir if cas_dir is not None else os.environ.get("DURER_CAS_DIR", "")
    cas_str = str(cas_raw).strip()

    configured = bool(pubkey and cas_str)
    resolver: DurerLoRAReceiptResolver | None = None
    if configured:
        resolver = DurerLoRAReceiptResolver(pubkey, cas_str)

    vllm_spec = (
        importlib.util.find_spec("vllm.lora.resolver_plugins")
        if importlib.util.find_spec("vllm") is not None
        else None
    )
    registered = False
    if vllm_spec is not None and resolver is not None:
        from vllm.lora.resolver_plugins import LoRAResolverRegistry

        LoRAResolverRegistry.register_resolver("durer_lora_receipt_resolver", resolver)
        registered = True

    return {
        "plugin_name": "durer_lora_receipt_resolver",
        "configured": configured,
        "vllm_available": vllm_spec is not None,
        "registered": registered,
        "cas_dir": cas_str or None,
    }
