"""Trained adapter directory attestation, commitd RPC client, and Ring-0 receipt verifier."""

from __future__ import annotations

import json
import socket
import struct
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


def _unix_rpc_call(socket_path: Path, payload: dict[str, Any]) -> dict[str, Any]:
    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.connect(str(socket_path))
        sock.sendall(struct.pack(">I", len(raw)) + raw)

        hdr = b""
        while len(hdr) < 4:
            chunk = sock.recv(4 - len(hdr))
            if not chunk:
                raise ReceiptVerificationError("Unexpected EOF reading commitd frame header")
            hdr += chunk
        (resp_len,) = struct.unpack(">I", hdr)
        body = b""
        while len(body) < resp_len:
            chunk = sock.recv(resp_len - len(body))
            if not chunk:
                raise ReceiptVerificationError("Unexpected EOF reading commitd frame body")
            body += chunk
    return json.loads(body.decode("utf-8"))


def query_commitd_head(socket_path: str | Path) -> dict[str, Any]:
    """Fetch current committed `weight_version` and Merkle head from `durer-commitd`."""
    resp = _unix_rpc_call(Path(socket_path), {"op": "GetHead"})
    if resp.get("status") != "Head":
        raise ReceiptVerificationError(f"commitd GetHead failed: {resp}")
    return resp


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
    """Submit dual-witnessed adapter attestation to `durer-commitd` and save receipt."""
    sock_p = Path(socket_path)
    att_p = Path(attestation_path)
    if base_weight_version is None:
        head = query_commitd_head(sock_p)
        base_weight_version = int(head["weight_version"])

    req = {
        "op": "Commit",
        "request_id": request_id,
        "timescale": timescale,
        "target_model": target_model,
        "base_weight_version": base_weight_version,
        "artifact_digest_hex": artifact_digest_hex,
        "payload": {
            "kind": "LoraAdapter",
            "adapter_id": adapter_id,
            "source_path": str(att_p),
        },
        "witnesses": list(witnesses),
    }
    resp = _unix_rpc_call(sock_p, req)
    if resp.get("status") != "Committed":
        raise ReceiptVerificationError(f"commitd rejected adapter commit: {resp}")

    receipt_record: dict[str, Any] = {
        "adapter_id": adapter_id,
        "artifact_digest_hex": resp["artifact_digest_hex"],
        "committed_version": resp["committed_version"],
        "base_weight_version": resp["base_weight_version"],
        "timescale": resp["timescale"],
        "target_model": resp["target_model"],
        "merkle_root_hex": resp["merkle_root_hex"],
        "leaf_index": resp["leaf_index"],
        "inclusion_proof": resp["inclusion_proof"],
        "ring0_signature_hex": resp["ring0_signature_hex"],
        "sync_mode": resp["sync_mode"],
        "elapsed_ms": resp["elapsed_ms"],
    }
    if ring0_pubkey_hex is not None:
        receipt_record["ring0_pubkey_hex"] = ring0_pubkey_hex

    receipt_path = att_p.parent / DIR_RECEIPT_FILENAME
    receipt_path.write_text(
        json.dumps(receipt_record, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return receipt_record, receipt_path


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
