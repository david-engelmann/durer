"""HTTP contract test: compiled `durer-commitd` vs simulated vLLM `/pause`, LoRA load, `/resume`."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from durer.sync_plugins import (
    DurerLoRAReceiptResolver,
    blake3_hex,
    query_commitd_head,
    sign_adapter_witness,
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


class _ContractState:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any] | None]] = []
        self.fail_next_lora_load = False


def _make_vllm_handler(state: _ContractState) -> type[BaseHTTPRequestHandler]:
    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            _ = format, args

        def _read_json(self) -> dict[str, Any] | None:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0:
                return None
            return json.loads(self.rfile.read(length).decode("utf-8"))

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_POST(self) -> None:  # noqa: N802
            body = self._read_json()
            path_only = self.path.split("?", 1)[0]
            state.calls.append((path_only, body))
            if path_only == "/pause":
                assert body == {"mode": "keep"}
                self._send_json(200, {"status": "paused"})
                return
            if path_only == "/v1/load_lora_adapter":
                assert body is not None
                assert {"lora_name", "lora_path", "artifact_digest_hex"} <= set(body.keys())
                if state.fail_next_lora_load:
                    state.fail_next_lora_load = False
                    self._send_json(500, {"error": "simulated LoRA load failure"})
                    return
                self._send_json(200, {"status": "loaded", "lora_name": body["lora_name"]})
                return
            if path_only == "/rollback_weights":
                assert body is not None
                self._send_json(
                    200,
                    {
                        "weight_version": body["target_version"],
                        "active_digest_hex": body["target_digest_hex"],
                    },
                )
                return
            if path_only == "/resume":
                self._send_json(200, {"status": "resumed"})
                return
            self._send_json(404, {"error": f"unexpected path {self.path}"})

    return _Handler


def test_commitd_vllm_http_contract_clean_commit_and_fail_closed_rollback(tmp_path: Path) -> None:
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

    state = _ContractState()
    httpd = HTTPServer(("127.0.0.1", 0), _make_vllm_handler(state))
    port = httpd.server_address[1]
    srv_thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    srv_thread.start()

    commitd_proc = None
    try:
        with tempfile.TemporaryDirectory(prefix="durer-vc-", dir="/tmp") as short_sock_dir:
            sock_path = Path(short_sock_dir) / "c.sock"
            commitd_proc = subprocess.Popen(
                [
                    str(bin_path),
                    "serve",
                    "--socket",
                    str(sock_path),
                    "--vllm-url",
                    f"http://127.0.0.1:{port}",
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

            from durer.sync_plugins import build_adapter_attestation

            contract_dir = tmp_path / "contract_src"
            contract_dir.mkdir()
            (contract_dir / "adapter_model.safetensors").write_bytes(b"vllm-contract-adapter-v1")
            promo_path = tmp_path / "promotion.json"
            promo_path.write_text(
                json.dumps({"promote": True, "anchor_kl": 0.001}), encoding="utf-8"
            )
            c_cert = contract_dir / "certificate.json"
            c_cert.write_text(json.dumps({"envelope_pass": True}), encoding="utf-8")
            att_path_str, digest, _ = build_adapter_attestation(
                contract_dir,
                adapter_id="contract_lora",
                adapter_type="lora",
                base_model_id="Qwen/Qwen3-0.6B",
                task_id="text2sql",
                eval_manifest_sha256=None,
                promotion_path=promo_path,
                certificate_path=c_cert,
                certificate_mode="lean",
            )
            adapter_src = Path(att_path_str)

            # 1. Inject /v1/load_lora_adapter HTTP 500 -> commitd MUST roll back & keep version 0.
            state.fail_next_lora_load = True
            witnesses = [
                sign_adapter_witness(
                    witness_id="lean_witness_1",
                    role="LeanParanoid",
                    signing_key=lean_sk,
                    timescale="Tau1",
                    target_model="Qwen/Qwen3-0.6B",
                    base_weight_version=0,
                    artifact_digest_hex=digest,
                ),
                sign_adapter_witness(
                    witness_id="mech_witness_1",
                    role="MechEval",
                    signing_key=mech_sk,
                    timescale="Tau1",
                    target_model="Qwen/Qwen3-0.6B",
                    base_weight_version=0,
                    artifact_digest_hex=digest,
                ),
            ]
            from durer.sync_plugins.adapter_attestation import _unix_rpc_call

            fail_resp = _unix_rpc_call(
                sock_path,
                {
                    "op": "Commit",
                    "request_id": "contract-fail-1",
                    "timescale": "Tau1",
                    "target_model": "Qwen/Qwen3-0.6B",
                    "base_weight_version": 0,
                    "artifact_digest_hex": digest,
                    "payload": {
                        "kind": "LoraAdapter",
                        "adapter_id": "contract_lora",
                        "source_path": str(adapter_src),
                    },
                    "witnesses": witnesses,
                },
            )
            assert fail_resp["status"] == "Error"
            assert fail_resp["code"] == "SYNC_FAILED_ROLLED_BACK"
            assert [p for p, _ in state.calls] == [
                "/pause",
                "/v1/load_lora_adapter",
                "/rollback_weights",
                "/resume",
            ]
            assert query_commitd_head(sock_path)["weight_version"] == 0

            # 2. Clean cycle -> pause -> load_lora_adapter -> resume -> receipt resolves in CAS.
            state.calls.clear()
            ok_resp = _unix_rpc_call(
                sock_path,
                {
                    "op": "Commit",
                    "request_id": "contract-ok-1",
                    "timescale": "Tau1",
                    "target_model": "Qwen/Qwen3-0.6B",
                    "base_weight_version": 0,
                    "artifact_digest_hex": digest,
                    "payload": {
                        "kind": "LoraAdapter",
                        "adapter_id": "contract_lora",
                        "source_path": str(adapter_src),
                    },
                    "witnesses": witnesses,
                },
            )
            assert ok_resp["status"] == "Committed"
            assert ok_resp["committed_version"] == 1
            assert [p for p, _ in state.calls] == [
                "/pause",
                "/v1/load_lora_adapter",
                "/resume",
            ]
            load_body = state.calls[1][1]
            assert load_body is not None and Path(load_body["lora_path"]).is_file()

            resolved = DurerLoRAReceiptResolver(ring0_pk_hex, cas_dir).resolve_lora(
                "contract_lora", "Qwen/Qwen3-0.6B"
            )
            assert resolved.committed_version == 1

            # 3. PEFT directory layout: when adapter_config.json sits beside
            # adapter_model.safetensors, commitd stages both and passes the directory path.
            peft_dir = tmp_path / "peft_src"
            peft_dir.mkdir()
            (peft_dir / "adapter_config.json").write_text('{"r": 8}\n', encoding="utf-8")
            (peft_dir / "adapter_model.safetensors").write_bytes(b"vllm-contract-peft-v1")
            p_cert = peft_dir / "certificate.json"
            p_cert.write_text(json.dumps({"envelope_pass": True}), encoding="utf-8")
            peft_att_str, peft_digest, _ = build_adapter_attestation(
                peft_dir,
                adapter_id="peft_lora",
                adapter_type="lora",
                base_model_id="Qwen/Qwen3-0.6B",
                task_id="text2sql",
                eval_manifest_sha256=None,
                promotion_path=promo_path,
                certificate_path=p_cert,
                certificate_mode="lean",
            )
            peft_src = Path(peft_att_str)
            peft_witnesses = [
                sign_adapter_witness(
                    witness_id="lean_witness_1",
                    role="LeanParanoid",
                    signing_key=lean_sk,
                    timescale="Tau1",
                    target_model="Qwen/Qwen3-0.6B",
                    base_weight_version=1,
                    artifact_digest_hex=peft_digest,
                ),
                sign_adapter_witness(
                    witness_id="mech_witness_1",
                    role="MechEval",
                    signing_key=mech_sk,
                    timescale="Tau1",
                    target_model="Qwen/Qwen3-0.6B",
                    base_weight_version=1,
                    artifact_digest_hex=peft_digest,
                ),
            ]
            state.calls.clear()
            peft_resp = _unix_rpc_call(
                sock_path,
                {
                    "op": "Commit",
                    "request_id": "contract-peft-2",
                    "timescale": "Tau1",
                    "target_model": "Qwen/Qwen3-0.6B",
                    "base_weight_version": 1,
                    "artifact_digest_hex": peft_digest,
                    "payload": {
                        "kind": "LoraAdapter",
                        "adapter_id": "peft_lora",
                        "source_path": str(peft_src),
                    },
                    "witnesses": peft_witnesses,
                },
            )
            assert peft_resp["status"] == "Committed"
            assert peft_resp["committed_version"] == 2
            peft_load_body = state.calls[1][1]
            assert peft_load_body is not None
            staged_dir = Path(peft_load_body["lora_path"])
            assert staged_dir.is_dir()
            assert (staged_dir / "adapter_config.json").is_file()
            assert (staged_dir / "adapter_model.safetensors").is_file()
            peft_resolved = DurerLoRAReceiptResolver(ring0_pk_hex, cas_dir).resolve_lora(
                "peft_lora", "Qwen/Qwen3-0.6B"
            )
            assert peft_resolved.committed_version == 2
    finally:
        if commitd_proc is not None:
            commitd_proc.terminate()
            commitd_proc.wait(timeout=5)
        httpd.shutdown()
        httpd.server_close()
