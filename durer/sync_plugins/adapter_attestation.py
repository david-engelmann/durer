"""Trained adapter directory attestation, commitd RPC client, and Ring-0 receipt verifier."""

from __future__ import annotations

import json
import socket
import struct
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

from durer.sync_plugins._blake3 import blake3_hex
from durer.sync_plugins.vllm_lora_receipt_resolver import (
    ReceiptVerificationError,
    canonical_commit_message,
    canonical_receipt_message,
)

ATTESTATION_SCHEMA = "durer-adapter-attestation-v1"
ATTESTATION_FILENAME = "attestation.json"
DIR_RECEIPT_FILENAME = "durer.receipt.sig"


def _hash_adapter_directory(adapter_dir: Path) -> dict[str, str]:
    excluded = {ATTESTATION_FILENAME, DIR_RECEIPT_FILENAME}
    files: dict[str, str] = {}
    for path in sorted(adapter_dir.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(adapter_dir).as_posix()
        if rel in excluded:
            continue
        files[rel] = blake3_hex(path.read_bytes())
    if not files:
        raise ValueError(f"Adapter directory contains no adapter payload files: {adapter_dir}")
    return files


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
    """Hash adapter files + evaluation evidence and write canonical `attestation.json`."""
    ad_dir = Path(adapter_dir)
    if not ad_dir.is_dir():
        raise FileNotFoundError(f"Adapter directory not found: {ad_dir}")
    promo_p = Path(promotion_path)
    if not promo_p.is_file():
        raise FileNotFoundError(f"promotion.json not found: {promo_p}")

    promo_bytes = promo_p.read_bytes()
    promo_data = json.loads(promo_bytes.decode("utf-8"))
    if not promo_data.get("promote"):
        raise ValueError(f"Cannot attest unpromoted adapter ({promo_p} has promote=False)")

    cert_blake3: str | None = None
    if certificate_path is not None and Path(certificate_path).is_file():
        cert_p = Path(certificate_path)
        cert_blake3 = blake3_hex(cert_p.read_bytes())

    payload: dict[str, Any] = {
        "schema": ATTESTATION_SCHEMA,
        "adapter_id": adapter_id,
        "adapter_type": adapter_type,
        "base_model_id": base_model_id,
        "base_model_revision": base_model_revision,
        "task_id": task_id,
        "adapter_files": _hash_adapter_directory(ad_dir),
        "eval_manifest_sha256": eval_manifest_sha256,
        "promotion_json_blake3": blake3_hex(promo_bytes),
        "measured_anchor_kl": promo_data.get("anchor_kl"),
        "max_logit_shift": promo_data.get("max_logit_shift"),
        "anchor_kl_source": promo_data.get("anchor_kl_source"),
        "certificate_mode": certificate_mode,
        "certificate_blake3": cert_blake3,
    }
    attestation_path = ad_dir / ATTESTATION_FILENAME
    attestation_bytes = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    attestation_path.write_bytes(attestation_bytes)
    return attestation_path, blake3_hex(attestation_bytes), payload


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
    """Fail-closed verification of a trained adapter directory receipt and all attested digests."""
    pubkey_bytes = bytes.fromhex(ring0_pubkey_hex.strip())
    if len(pubkey_bytes) != 32:
        raise ValueError("ring0_pubkey_hex must decode to 32 Ed25519 public key bytes")
    pubkey = Ed25519PublicKey.from_public_bytes(pubkey_bytes)

    ad_dir = Path(adapter_dir)
    receipt_path = ad_dir / DIR_RECEIPT_FILENAME
    att_path = ad_dir / ATTESTATION_FILENAME
    if not receipt_path.is_file():
        raise ReceiptVerificationError(f"Missing directory receipt: {receipt_path}")
    if not att_path.is_file():
        raise ReceiptVerificationError(f"Missing adapter attestation: {att_path}")

    try:
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        att = json.loads(att_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ReceiptVerificationError(f"Unreadable adapter receipt or attestation: {exc}") from exc

    digest_hex = str(receipt.get("artifact_digest_hex", ""))
    actual_att_digest = blake3_hex(att_path.read_bytes())
    if actual_att_digest != digest_hex:
        raise ReceiptVerificationError(
            f"Attestation BLAKE3 mismatch: expected {digest_hex}, got {actual_att_digest}"
        )

    committed_version = int(receipt["committed_version"])
    merkle_root_hex = str(receipt["merkle_root_hex"])
    leaf_index = int(receipt["leaf_index"])
    sig_hex = str(receipt["ring0_signature_hex"])

    msg = canonical_receipt_message(committed_version, digest_hex, merkle_root_hex, leaf_index)
    try:
        pubkey.verify(bytes.fromhex(sig_hex), msg)
    except (InvalidSignature, ValueError) as exc:
        raise ReceiptVerificationError(
            f"Ring-0 Ed25519 signature verification failed: {exc}"
        ) from exc

    if att.get("schema") != ATTESTATION_SCHEMA:
        raise ReceiptVerificationError(f"Unexpected attestation schema: {att.get('schema')!r}")
    if att.get("adapter_id") != receipt.get("adapter_id"):
        raise ReceiptVerificationError("Attestation adapter_id does not match receipt adapter_id")

    actual_files = _hash_adapter_directory(ad_dir)
    expected_files = dict(att.get("adapter_files", {}))
    if actual_files != expected_files:
        raise ReceiptVerificationError(
            "Adapter directory files do not match attested BLAKE3 digests "
            f"(expected {sorted(expected_files)}, got {sorted(actual_files)})"
        )

    promo_p = Path(promotion_path) if promotion_path is not None else (ad_dir / "promotion.json")
    if not promo_p.is_file():
        raise ReceiptVerificationError(f"Missing promotion.json for verification: {promo_p}")
    actual_promo_digest = blake3_hex(promo_p.read_bytes())
    if actual_promo_digest != att.get("promotion_json_blake3"):
        raise ReceiptVerificationError("promotion.json BLAKE3 digest mismatch")

    expected_cert_digest = att.get("certificate_blake3")
    if expected_cert_digest is not None:
        cert_p = (
            Path(certificate_path)
            if certificate_path is not None
            else (ad_dir / "certificate.json")
        )
        if not cert_p.is_file():
            raise ReceiptVerificationError(f"Missing attested certificate file: {cert_p}")
        if blake3_hex(cert_p.read_bytes()) != expected_cert_digest:
            raise ReceiptVerificationError("Certificate BLAKE3 digest mismatch")

    return {
        "adapter_id": receipt["adapter_id"],
        "committed_version": committed_version,
        "artifact_digest_hex": digest_hex,
        "merkle_root_hex": merkle_root_hex,
        "leaf_index": leaf_index,
        "verified_files": sorted(actual_files.keys()),
    }
