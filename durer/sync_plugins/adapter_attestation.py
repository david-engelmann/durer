"""Trained adapter directory attestation, commitd RPC client, and Ring-0 receipt verifier."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from durer import _native
from durer.sync_plugins.vllm_lora_receipt_resolver import (
    ReceiptVerificationError,
    canonical_commit_message,
)

ATTESTATION_SCHEMA = "durer-adapter-attestation-v1"
ATTESTATION_FILENAME = "attestation.json"
DIR_RECEIPT_FILENAME = "durer.receipt.sig"


def _hash_adapter_directory(adapter_dir: Path) -> dict[str, str]:
    return dict(_native.hash_adapter_directory(str(adapter_dir)))


def build_adapter_attestation(
    adapter_dir: str | Path,
    *,
    adapter_id: str,
    adapter_type: str,
    base_model_id: str,
    base_model_revision: str = "unspecified",
    task_id: str,
    eval_manifest_sha256: str | None,
    promotion_path: str | Path,
    certificate_path: str | Path | None = None,
    certificate_mode: str = "none",
) -> tuple[Path, str, dict[str, Any]]:
    """Hash adapter files + evaluation evidence and write canonical `attestation.json` via Rust."""
    att_path_str, digest_hex, payload_json = _native.build_adapter_attestation_json(
        str(adapter_dir),
        adapter_id,
        adapter_type,
        base_model_id,
        base_model_revision,
        task_id,
        eval_manifest_sha256,
        str(promotion_path),
        str(certificate_path) if certificate_path is not None else None,
        certificate_mode,
    )
    return Path(att_path_str), digest_hex, json.loads(payload_json)


def sign_adapter_witness(
    *,
    witness_id: str,
    role: str,
    signing_key: Ed25519PrivateKey,
    timescale: str,
    target_model: str,
    base_weight_version: int,
    artifact_digest_hex: str,
) -> dict[str, str]:
    """Create a Ring-1 Ed25519 witness attestation over canonical commit framing."""
    msg = canonical_commit_message(
        timescale, target_model, base_weight_version, artifact_digest_hex
    )
    return {
        "witness_id": witness_id,
        "role": role,
        "signature_hex": signing_key.sign(msg).hex(),
    }


def _unix_rpc_call(socket_path: str | Path, payload: dict[str, Any]) -> dict[str, Any]:
    """Send one framed JSON RPC request to `durer-commitd` via compiled Rust."""
    try:
        return dict(json.loads(_native.unix_rpc_call_json(str(socket_path), json.dumps(payload))))
    except (ValueError, OSError) as exc:
        raise ReceiptVerificationError(str(exc)) from exc


def query_commitd_head(socket_path: str | Path) -> dict[str, Any]:
    """Fetch current committed `weight_version` and Merkle head from `durer-commitd` via Rust."""
    try:
        return json.loads(_native.query_commitd_head_json(str(socket_path)))
    except (ValueError, OSError) as exc:
        raise ReceiptVerificationError(str(exc)) from exc


def commit_adapter_to_commitd(
    socket_path: str | Path,
    *,
    request_id: str,
    adapter_id: str,
    attestation_path: str | Path,
    artifact_digest_hex: str,
    target_model: str,
    witnesses: Sequence[dict[str, str]],
    timescale: str = "Tau1",
    base_weight_version: int | None = None,
    ring0_pubkey_hex: str | None = None,
) -> tuple[dict[str, Any], Path]:
    """Submit dual-witnessed adapter attestation to `durer-commitd` and save receipt via Rust."""
    try:
        rec_json, rcpt_path = _native.commit_adapter_to_commitd_json(
            str(socket_path),
            request_id,
            adapter_id,
            str(attestation_path),
            artifact_digest_hex,
            target_model,
            json.dumps(list(witnesses)),
            timescale,
            base_weight_version,
            ring0_pubkey_hex,
        )
    except (ValueError, OSError) as exc:
        raise ReceiptVerificationError(str(exc)) from exc
    return json.loads(rec_json), Path(rcpt_path)


def verify_adapter_directory_receipt(
    ring0_pubkey_hex: str,
    adapter_dir: str | Path,
    *,
    promotion_path: str | Path | None = None,
    certificate_path: str | Path | None = None,
) -> dict[str, Any]:
    """Fail-closed verification of adapter directory receipt via compiled Rust `durer._native`."""
    try:
        verified_json = _native.verify_adapter_directory_receipt_json(
            ring0_pubkey_hex,
            str(adapter_dir),
            str(promotion_path) if promotion_path is not None else None,
            str(certificate_path) if certificate_path is not None else None,
        )
    except (ValueError, FileNotFoundError) as exc:
        raise ReceiptVerificationError(str(exc)) from exc
    return json.loads(verified_json)
