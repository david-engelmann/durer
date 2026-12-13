"""E2E tests for trained adapter directory attestation, commitd signing, and tamper rejection."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import pytest
import yaml
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from durer import cli
from durer.loop import LoopLedger, run_loop
from durer.sync_plugins import sign_adapter_witness

REPO_ROOT = Path(__file__).resolve().parents[1]


def _cargo_env() -> dict[str, str]:
    env = os.environ.copy()
    cargo_bin = str(Path.home() / ".cargo" / "bin")
    env["PATH"] = f"{cargo_bin}:{env.get('PATH', '')}"
    return env


def _find_durer_commitd_bin() -> Path:
    bin_path = REPO_ROOT / "target" / "debug" / "durer-commitd"
    if not bin_path.exists():
        subprocess.run(
            ["cargo", "build", "--package", "durer-commitd", "--offline"],
            cwd=REPO_ROOT,
            env=_cargo_env(),
            check=True,
        )
    assert bin_path.exists()
    return bin_path


def _free_tcp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_e2e_loop_promotes_commits_and_verifies_adapter_receipt_with_tamper_checks(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    bin_path = _find_durer_commitd_bin()
    keys_dir = tmp_path / "keys"
    cas_dir = tmp_path / "cas"
    ledger_path = tmp_path / "commits.ledger.ndjson"

    subprocess.run([str(bin_path), "keygen", "--out-dir", str(keys_dir)], check=True)
    pub_manifest = json.loads((keys_dir / "keyring.pub.json").read_text(encoding="utf-8"))
    ring0_pk_hex = pub_manifest["ring0_pubkey_hex"]

    lean_sk = Ed25519PrivateKey.from_private_bytes(
        bytes.fromhex((keys_dir / "lean_witness_1.sk").read_text(encoding="utf-8").strip())
    )
    mech_sk = Ed25519PrivateKey.from_private_bytes(
        bytes.fromhex((keys_dir / "mech_witness_1.sk").read_text(encoding="utf-8").strip())
    )

    with tempfile.TemporaryDirectory(prefix="durer-rcpt-", dir="/tmp") as short_sock_dir:
        sock_path = Path(short_sock_dir) / "c.sock"
        vllm_port = _free_tcp_port()
        vllm_proc = subprocess.Popen(
            [str(bin_path), "mock-vllm", "--listen", f"127.0.0.1:{vllm_port}"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        commitd_proc = None
        try:
            for _ in range(50):
                try:
                    with socket.create_connection(("127.0.0.1", vllm_port), timeout=0.1):
                        break
                except OSError:
                    time.sleep(0.05)

            commitd_proc = subprocess.Popen(
                [
                    str(bin_path),
                    "serve",
                    "--socket",
                    str(sock_path),
                    "--vllm-url",
                    f"http://127.0.0.1:{vllm_port}",
                    "--cas-dir",
                    str(cas_dir),
                    "--ledger",
                    str(ledger_path),
                    "--keyring-dir",
                    str(keys_dir),
                    "--allowed-uids",
                    str(os.geteuid()),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            for _ in range(50):
                if sock_path.exists():
                    break
                time.sleep(0.05)
            assert sock_path.exists()

            cfg_path = tmp_path / "loop_receipt.yaml"
            cfg = {
                "run_id": "receipt_e2e",
                "out_root": str(tmp_path / "loop_runs"),
                "model": "Qwen/Qwen3-0.6B",
                "task": "arithmetic",
                "adapter_type": "tinylora",
                "rounds": 1,
                "seed": 0,
                "dev_limit": 30,
                "test_limit": 40,
                "anchor_size": 8,
                "certificate": "none",
                "train": {"steps": 2, "u": 13, "rank": 4},
                "gate": {"z_threshold": 2.0, "kl_budget": 0.003362, "min_n": 30},
                "receipt": {
                    "commitd_socket": str(sock_path),
                    "ring0_pubkey_hex": ring0_pk_hex,
                    "timescale": "Tau1",
                },
                "dry_run_base_acc": 0.40,
                "dry_run_dev_gain": 0.25,
                "dry_run_test_gain": 0.35,
                "dry_run_kl": 0.001,
            }
            cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

            def _ring1_sign(ctx: dict[str, Any]) -> list[dict[str, str]]:
                return [
                    sign_adapter_witness(
                        witness_id="lean_witness_1",
                        role="LeanParanoid",
                        signing_key=lean_sk,
                        timescale=ctx["timescale"],
                        target_model=ctx["target_model"],
                        base_weight_version=0,
                        artifact_digest_hex=ctx["artifact_digest_hex"],
                    ),
                    sign_adapter_witness(
                        witness_id="mech_witness_1",
                        role="MechEval",
                        signing_key=mech_sk,
                        timescale=ctx["timescale"],
                        target_model=ctx["target_model"],
                        base_weight_version=0,
                        artifact_digest_hex=ctx["artifact_digest_hex"],
                    ),
                ]

            summary = run_loop(cfg_path, dry_run=True, witness_provider=_ring1_sign)
            adapter_dir = Path(summary["active_adapter_path"])
            promo_path = Path(summary["out_dir"]) / "round_01" / "cand_test" / "promotion.json"
            cert_path = Path(summary["out_dir"]) / "round_01" / "certificate.json"

            entries = LoopLedger(summary["ledger_path"]).load_entries()
            receipt_entry = next(e for e in entries if e["stage"] == "receipt")
            assert receipt_entry["status"] == "ok"
            assert receipt_entry["metrics"]["committed_version"] == 1

            # CLI `durer verify-receipt --adapter-dir ...` succeeds when unmodified.
            capsys.readouterr()
            rc_ok = cli.main(
                [
                    "verify-receipt",
                    "--pubkey",
                    ring0_pk_hex,
                    "--adapter-dir",
                    str(adapter_dir),
                    "--promotion",
                    str(promo_path),
                    "--certificate",
                    str(cert_path),
                ]
            )
            assert rc_ok == 0
            out = json.loads(capsys.readouterr().out)
            assert out["status"] == "verified"
            assert out["committed_version"] == 1
            assert "tinylora.json" in out["verified_files"]

            # Flip 1 byte in adapter payload -> verification MUST fail.
            tiny_path = adapter_dir / "tinylora.json"
            orig_tiny = tiny_path.read_bytes()
            tampered_tiny = bytearray(orig_tiny)
            tampered_tiny[0] ^= 0x20
            tiny_path.write_bytes(bytes(tampered_tiny))
            assert (
                cli.main(
                    [
                        "verify-receipt",
                        "--pubkey",
                        ring0_pk_hex,
                        "--adapter-dir",
                        str(adapter_dir),
                        "--promotion",
                        str(promo_path),
                        "--certificate",
                        str(cert_path),
                    ]
                )
                == 1
            )
            tiny_path.write_bytes(orig_tiny)

            # Flip 1 byte in promotion.json -> verification MUST fail.
            orig_promo = promo_path.read_bytes()
            tampered_promo = bytearray(orig_promo)
            tampered_promo[2] ^= 0x01
            promo_path.write_bytes(bytes(tampered_promo))
            assert (
                cli.main(
                    [
                        "verify-receipt",
                        "--pubkey",
                        ring0_pk_hex,
                        "--adapter-dir",
                        str(adapter_dir),
                        "--promotion",
                        str(promo_path),
                        "--certificate",
                        str(cert_path),
                    ]
                )
                == 1
            )
        finally:
            if commitd_proc is not None:
                commitd_proc.terminate()
                commitd_proc.wait(timeout=5)
            vllm_proc.terminate()
            vllm_proc.wait(timeout=5)
