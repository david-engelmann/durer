"""End-to-end cross-language test: Python client <-> compiled Rust durer-commitd <-> mock-vllm."""

from __future__ import annotations

import json
import os
import socket
import struct
import subprocess
import tempfile
import time
from pathlib import Path

from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)

from durer.sync_plugins import DurerLoRAReceiptResolver, blake3_hex, verify_merkle_inclusion_proof
from durer.sync_plugins.vllm_lora_receipt_resolver import (
    canonical_commit_message,
    canonical_receipt_message,
)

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


def _rpc_call(sock: socket.socket, payload: dict) -> dict:
    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    sock.sendall(struct.pack(">I", len(raw)) + raw)

    hdr = b""
    while len(hdr) < 4:
        chunk = sock.recv(4 - len(hdr))
        assert chunk, "EOF reading response frame header"
        hdr += chunk
    (resp_len,) = struct.unpack(">I", hdr)
    body = b""
    while len(body) < resp_len:
        chunk = sock.recv(resp_len - len(body))
        assert chunk, "EOF reading response frame body"
        body += chunk
    return json.loads(body.decode("utf-8"))


def test_e2e_python_to_rust_commitd_and_lora_resolver(tmp_path: Path) -> None:
    bin_path = _find_durer_commitd_bin()
    keys_dir = tmp_path / "keys"
    cas_dir = tmp_path / "cas"
    ledger_path = tmp_path / "commits.ledger.ndjson"
    src_dir = tmp_path / "src"
    src_dir.mkdir()

    # Use a short /tmp dir for AF_UNIX socket to stay under macOS's 104-byte sun_path limit.
    with tempfile.TemporaryDirectory(prefix="durer-", dir="/tmp") as short_sock_dir:
        sock_path = Path(short_sock_dir) / "c.sock"

        # 1. Generate Ed25519 mode-0600 keyring via `durer-commitd keygen`.
        subprocess.run(
            [str(bin_path), "keygen", "--out-dir", str(keys_dir)],
            check=True,
        )
        pub_manifest = json.loads((keys_dir / "keyring.pub.json").read_text(encoding="utf-8"))
        ring0_pk_hex = pub_manifest["ring0_pubkey_hex"]

        lean_sk = Ed25519PrivateKey.from_private_bytes(
            bytes.fromhex((keys_dir / "lean_witness_1.sk").read_text(encoding="utf-8").strip())
        )
        mech_sk = Ed25519PrivateKey.from_private_bytes(
            bytes.fromhex((keys_dir / "mech_witness_1.sk").read_text(encoding="utf-8").strip())
        )

        vllm_port = _free_tcp_port()
        vllm_proc = subprocess.Popen(
            [str(bin_path), "mock-vllm", "--listen", f"127.0.0.1:{vllm_port}"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        commitd_proc = None
        try:
            # Wait for mock-vllm TCP listener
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
            if not sock_path.exists():
                commitd_proc.terminate()
                stderr_txt = commitd_proc.stderr.read().decode() if commitd_proc.stderr else ""
                raise AssertionError(
                    f"durer-commitd did not create Unix socket; stderr={stderr_txt}"
                )

            adapter_bytes = b"e2e-tau1-adapter-payload"
            adapter_path = src_dir / "adapter_model.safetensors"
            adapter_path.write_bytes(adapter_bytes)
            promo_path = src_dir / "promotion.json"
            promo_path.write_text(
                json.dumps({"promote": True, "anchor_kl": 0.001}), encoding="utf-8"
            )
            cert_path = src_dir / "certificate.json"
            cert_path.write_text(json.dumps({"envelope_pass": True}), encoding="utf-8")
            from durer.sync_plugins import build_adapter_attestation

            att_path_str, digest_hex, _ = build_adapter_attestation(
                src_dir,
                adapter_id="e2e_lora",
                adapter_type="lora",
                base_model_id="Qwen/Qwen3-8B",
                task_id="text2sql",
                eval_manifest_sha256=None,
                promotion_path=promo_path,
                certificate_path=cert_path,
                certificate_mode="lean",
            )
            adapter_path = Path(att_path_str)

            commit_msg = canonical_commit_message("Tau1", "Qwen/Qwen3-8B", 0, digest_hex)
            commit_req = {
                "request_id": "py-e2e-1",
                "timescale": "Tau1",
                "target_model": "Qwen/Qwen3-8B",
                "base_weight_version": 0,
                "artifact_digest_hex": digest_hex,
                "payload": {
                    "kind": "LoraAdapter",
                    "adapter_id": "e2e_lora",
                    "source_path": str(adapter_path),
                },
                "witnesses": [
                    {
                        "witness_id": "lean_witness_1",
                        "role": "LeanParanoid",
                        "signature_hex": lean_sk.sign(commit_msg).hex(),
                    },
                    {
                        "witness_id": "mech_witness_1",
                        "role": "MechEval",
                        "signature_hex": mech_sk.sign(commit_msg).hex(),
                    },
                ],
            }
            leaf_bytes = json.dumps(commit_req, separators=(",", ":")).encode("utf-8")

            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
                client.connect(str(sock_path))
                resp = _rpc_call(client, {"op": "Commit", **commit_req})

            assert resp["status"] == "Committed", f"Unexpected commit response: {resp}"
            assert resp["committed_version"] == 1
            assert resp["sync_mode"] == "lora_receipt_resolver"

            # Verify Ring-0 Ed25519 signature in Python.
            ring0_vk = Ed25519PublicKey.from_public_bytes(bytes.fromhex(ring0_pk_hex))
            receipt_msg = canonical_receipt_message(
                resp["committed_version"],
                resp["artifact_digest_hex"],
                resp["merkle_root_hex"],
                resp["leaf_index"],
            )
            ring0_vk.verify(bytes.fromhex(resp["ring0_signature_hex"]), receipt_msg)

            # Verify RFC-6962 BLAKE3 Merkle inclusion proof in Python.
            assert verify_merkle_inclusion_proof(
                leaf_bytes,
                resp["leaf_index"],
                resp["committed_version"],
                resp["inclusion_proof"],
                resp["merkle_root_hex"],
            )

            # Verify DurerLoRAReceiptResolver resolves the staged adapter & .receipt.sig.
            resolver = DurerLoRAReceiptResolver(ring0_pk_hex, cas_dir)
            resolved = resolver.resolve_lora(
                "e2e_lora", "Qwen/Qwen3-8B", artifact_digest_hex=digest_hex
            )
            assert resolved.committed_version == 1
            assert resolved.adapter_path.read_bytes() == adapter_path.read_bytes()

            # Verify persistent ledger passes `durer-commitd verify-ledger`.
            subprocess.run(
                [str(bin_path), "verify-ledger", "--ledger", str(ledger_path)],
                check=True,
            )
        finally:
            if commitd_proc is not None:
                commitd_proc.terminate()
                commitd_proc.wait(timeout=5)
            vllm_proc.terminate()
            vllm_proc.wait(timeout=5)
