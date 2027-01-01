"""Offline certificate audit and frozen sister-repo wire-contract verification.

Runs with zero GPU and zero network access using archived fixtures in
docs/fleet/artifacts/ and the compiled Rust extension `durer._native`.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

from durer import _native
from durer.cli import main as durer_cli
from durer.tasks.base import JsonlTask
from durer.train.splits import build_split_manifest, write_split_manifest

REPO_ROOT = Path(__file__).resolve().parent.parent


def _raw_pubkey_hex(sk: Ed25519PrivateKey) -> str:
    return sk.public_key().public_bytes(encoding=Encoding.Raw, format=PublicFormat.Raw).hex()


def verify_archived_certificates() -> None:
    print("==> [1/4] Verifying archived v1 Solution.lean + certificate_metrics.json offline")
    v1_dir = (
        REPO_ROOT
        / "docs/fleet/artifacts/d1_rft_kl_v2_qwen3_0_6b_text2sql_lora_r8/seed_0"
    )
    rc = durer_cli(
        [
            "verify-certificate",
            "--metrics",
            str(v1_dir / "certificate_metrics.json"),
            "--solution",
            str(v1_dir / "Solution.lean"),
            "--promotion",
            str(v1_dir / "promotion.json"),
        ]
    )
    assert rc == 0, f"v1 verify-certificate failed with exit {rc}"

    print("\n==> [2/4] Verifying archived measured-TV v2 certificate offline")
    v2_metrics = (
        REPO_ROOT
        / "docs/fleet/artifacts/campaign_2026-12-23_v2_turbo_r2/tpl1_1_7b_certificate.json"
    )
    rc = durer_cli(["verify-certificate", "--metrics", str(v2_metrics)])
    assert rc == 0, f"v2 verify-certificate failed with exit {rc}"


def verify_hardground_export_contract() -> None:
    print("\n==> [3/4] Checking hardground export contract (JsonlTask.from_hardground_export)")
    with tempfile.TemporaryDirectory() as tmp:
        export_dir = Path(tmp) / "hardground_durer_export"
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
            "demo_hg", train_rows, test_rows, seed=7, dev_size=3, anchor_size=2
        )
        write_split_manifest(manifest, export_dir / "split_manifest.json")
        (export_dir / "test_slices.json").write_text("[]\n", encoding="utf-8")

        task = JsonlTask.from_hardground_export(
            export_dir,
            verifier=lambda ex, comp: comp.strip() == ex["answer"].strip(),
        )
        splits = task.splits(seed=7)
        assert len(splits["train"]) == 7 and len(splits["test"]) == 6
        assert task.is_correct(splits["test"][0], splits["test"][0]["answer"])
        print(
            f"  OK: loaded {task.name} (train={len(splits['train'])}, "
            f"dev={len(splits['dev'])}, anchor={len(splits['anchor'])}, test={len(splits['test'])})"
        )


def verify_witness_attestation_contracts() -> None:
    print("\n==> [4/4] Checking schlieren & drypoint witness contracts (fail-closed)")
    # schlieren DURER-MECH-EVAL-V1\x00
    mech_sk = Ed25519PrivateKey.generate()
    mech_pk = _raw_pubkey_hex(mech_sk)
    mech_canon = {
        "artifact_digest_hex": "a" * 64,
        "base_model_id": "Qwen/Qwen3-0.6B",
        "cpr": f"{0.991:.9f}",
        "igs_value": f"{0.012:.9f}",
        "max_genuine_delta_norm": f"{0.41:.9f}",
        "overall_pass": True,
        "schema": "durer-mech-eval-v1",
        "sneaky_exploits": 0,
        "verifier_id": "schlieren-v0.5.1",
        "verifier_pubkey_hex": mech_pk,
    }
    mech_digest = _native.blake3_hex(
        json.dumps(mech_canon, separators=(",", ":"), sort_keys=True).encode("utf-8")
    )
    mech_att = {
        **mech_canon,
        "cpr": 0.991,
        "igs_value": 0.012,
        "max_genuine_delta_norm": 0.41,
        "signature_hex": mech_sk.sign(b"DURER-MECH-EVAL-V1\x00" + mech_digest.encode("ascii")).hex(),
    }
    mech_verified = json.loads(
        _native.verify_external_mech_attestation_json(json.dumps(mech_att), [mech_pk])
    )
    assert mech_verified["overall_pass"] is True
    print(f"  OK: schlieren MechEval witness verified (digest={mech_digest[:12]}...)")

    # drypoint durer-lean-paranoid-v1: (requires all 5 kernels + trusted key)
    lean_sk = Ed25519PrivateKey.generate()
    lean_pk = _raw_pubkey_hex(lean_sk)
    lean_payload = {
        "artifact_digest_hex": "c" * 64,
        "axioms_used": ["propext", "Quot.sound", "Classical.choice"],
        "kernels_passed": ["lean4_official", "nanoda", "lean4lean", "con-leche", "con-ron"],
        "lean_toolchain": "leanprover/lean4:v4.36.0",
        "negative_canary_rejected": True,
        "overall_pass": True,
        "schema": "durer-lean-paranoid-v1",
        "solution_blake3_hex": "d" * 64,
        "verifier_id": "drypoint-v0.4.0",
        "verifier_pubkey_hex": lean_pk,
    }
    lean_digest = _native.blake3_hex(
        json.dumps(lean_payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    )
    lean_att = {
        **lean_payload,
        "signature_hex": lean_sk.sign(
            b"durer-lean-paranoid-v1:" + lean_digest.encode("ascii")
        ).hex(),
    }
    lean_verified = json.loads(
        _native.verify_external_lean_attestation_json(json.dumps(lean_att), [lean_pk])
    )
    assert lean_verified["overall_pass"] is True

    # Confirm untrusted / missing key fails closed
    try:
        _native.verify_external_lean_attestation_json(json.dumps(lean_att), [])
    except ValueError:
        pass
    else:
        raise AssertionError("Expected empty trusted_pubkeys to fail closed")
    print(f"  OK: drypoint 5-kernel LeanParanoid witness verified & fail-closed (digest={lean_digest[:12]}...)")


def main() -> int:
    verify_archived_certificates()
    verify_hardground_export_contract()
    verify_witness_attestation_contracts()
    print("\nALL_OFFLINE_CHECKS_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
