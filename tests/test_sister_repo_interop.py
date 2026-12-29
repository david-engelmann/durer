"""Cross-repo interop tests for hardground v1.0.0, schlieren v0.5.0, and drypoint v0.3.0."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

from durer import _native
from durer.tasks.base import JsonlTask
from durer.train.splits import build_split_manifest, write_split_manifest


def _raw_pubkey_hex(sk: Ed25519PrivateKey) -> str:
    return sk.public_key().public_bytes(encoding=Encoding.Raw, format=PublicFormat.Raw).hex()


def test_jsonl_task_from_hardground_durer_export(tmp_path: Path) -> None:
    export_dir = tmp_path / "hardground_durer_export"
    export_dir.mkdir()
    train_rows = [{"prompt": f"Q{i}", "answer": f"A{i}"} for i in range(12)]
    test_rows = [{"prompt": f"TQ{i}", "answer": f"TA{i}"} for i in range(6)]
    (export_dir / "train_pool.jsonl").write_text(
        "\n".join(json.dumps(r) for r in train_rows) + "\n", encoding="utf-8"
    )
    (export_dir / "test_pool.jsonl").write_text(
        "\n".join(json.dumps(r) for r in test_rows) + "\n", encoding="utf-8"
    )
    manifest = build_split_manifest(
        "custom_hg", train_rows, test_rows, seed=7, dev_size=3, anchor_size=2
    )
    write_split_manifest(manifest, export_dir / "split_manifest.json")
    (export_dir / "test_slices.json").write_text("[]\n", encoding="utf-8")

    task = JsonlTask.from_hardground_export(
        export_dir,
        verifier=lambda ex, comp: comp.strip() == ex["answer"].strip(),
    )
    assert task.name == "custom_hg"
    assert task.test_slices_path == export_dir / "test_slices.json"
    splits = task.splits(seed=7)
    assert len(splits["train"]) == 7
    assert len(splits["dev"]) == 3
    assert len(splits["anchor"]) == 2
    assert len(splits["test"]) == 6
    assert task.is_correct(splits["test"][0], splits["test"][0]["answer"])


def test_schlieren_durer_mech_eval_v1_roundtrip() -> None:
    sk = Ed25519PrivateKey.generate()
    art_digest = "a" * 64
    canonical_payload = {
        "artifact_digest_hex": art_digest,
        "base_model_id": "Qwen/Qwen3-0.6B",
        "cpr": f"{0.991:.9f}",
        "igs_value": f"{0.012:.9f}",
        "max_genuine_delta_norm": f"{0.41:.9f}",
        "overall_pass": True,
        "schema": "durer-mech-eval-v1",
        "sneaky_exploits": 0,
        "verifier_id": "schlieren-v0.5.0",
        "verifier_pubkey_hex": _raw_pubkey_hex(sk),
    }
    digest = _native.blake3_hex(
        json.dumps(canonical_payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    )
    sig_hex = sk.sign(b"DURER-MECH-EVAL-V1\x00" + digest.encode("ascii")).hex()
    att = {
        **canonical_payload,
        "cpr": 0.991,
        "igs_value": 0.012,
        "max_genuine_delta_norm": 0.41,
        "signature_hex": sig_hex,
    }
    raw_json = json.dumps(att)
    pk_hex = _raw_pubkey_hex(sk)
    # Issue #25: calling without trusted_pubkeys MUST fail closed.
    with pytest.raises(ValueError):
        _native.verify_external_mech_attestation_json(raw_json)
    with pytest.raises(ValueError):
        _native.verify_external_mech_attestation_json(raw_json, [])
    other_pk_hex = _raw_pubkey_hex(Ed25519PrivateKey.generate())
    with pytest.raises(ValueError):
        _native.verify_external_mech_attestation_json(raw_json, [other_pk_hex])

    verified = json.loads(_native.verify_external_mech_attestation_json(raw_json, [pk_hex]))
    assert verified["artifact_digest_hex"] == art_digest
    assert verified["overall_pass"] is True

    tampered = {**att, "igs_value": 0.013}
    with pytest.raises(ValueError):
        _native.verify_external_mech_attestation_json(json.dumps(tampered), [pk_hex])


def test_drypoint_durer_lean_paranoid_v1_roundtrip() -> None:
    sk = Ed25519PrivateKey.generate()
    pk_hex = _raw_pubkey_hex(sk)
    art_digest = "c" * 64
    sol_digest = "d" * 64
    all_five = ["lean4_official", "nanoda", "lean4lean", "con-leche", "con-ron"]
    payload = {
        "artifact_digest_hex": art_digest,
        "axioms_used": ["propext", "Quot.sound", "Classical.choice"],
        "kernels_passed": all_five,
        "lean_toolchain": "leanprover/lean4:v4.36.0",
        "negative_canary_rejected": True,
        "overall_pass": True,
        "schema": "durer-lean-paranoid-v1",
        "solution_blake3_hex": sol_digest,
        "verifier_id": "drypoint-v0.3.0",
        "verifier_pubkey_hex": pk_hex,
    }
    digest = _native.blake3_hex(
        json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    )
    sig_hex = sk.sign(b"durer-lean-paranoid-v1:" + digest.encode("ascii")).hex()
    att = {**payload, "signature_hex": sig_hex}
    att_json = json.dumps(att)

    # Issue #25 exact reproducer: without trusted_pubkeys or with untrusted key MUST fail closed.
    with pytest.raises(ValueError):
        _native.verify_external_lean_attestation_json(att_json)
    other_pk_hex = _raw_pubkey_hex(Ed25519PrivateKey.generate())
    with pytest.raises(ValueError):
        _native.verify_external_lean_attestation_json(att_json, [other_pk_hex])

    # Studio demo schema MUST fail closed even with a trusted key.
    demo_payload = {**payload, "schema": "drypoint-studio-demo-v1"}
    demo_digest = _native.blake3_hex(
        json.dumps(demo_payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    )
    demo_att = {
        **demo_payload,
        "signature_hex": sk.sign(b"durer-lean-paranoid-v1:" + demo_digest.encode("ascii")).hex(),
    }
    with pytest.raises(ValueError):
        _native.verify_external_lean_attestation_json(json.dumps(demo_att), [pk_hex])

    # Fewer than 5 kernels MUST fail closed even with a trusted key.
    few_payload = {**payload, "kernels_passed": ["lean4_official", "nanoda", "lean4lean"]}
    few_digest = _native.blake3_hex(
        json.dumps(few_payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    )
    few_att = {
        **few_payload,
        "signature_hex": sk.sign(b"durer-lean-paranoid-v1:" + few_digest.encode("ascii")).hex(),
    }
    with pytest.raises(ValueError):
        _native.verify_external_lean_attestation_json(json.dumps(few_att), [pk_hex])

    # Trusted key + all 5 kernels succeeds.
    verified = json.loads(_native.verify_external_lean_attestation_json(att_json, [pk_hex]))
    assert verified["artifact_digest_hex"] == art_digest
    assert verified["solution_blake3_hex"] == sol_digest
    assert verified["overall_pass"] is True

    tampered = {**att, "negative_canary_rejected": False}
    with pytest.raises(ValueError):
        _native.verify_external_lean_attestation_json(json.dumps(tampered), [pk_hex])
