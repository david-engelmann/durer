"""Tests for v0.7.0 SparseDeltaBundle, vLLM plugin registration, tau_5 governor, and Lean module."""

from __future__ import annotations

import json
import os
import re
import socket
import subprocess
import tempfile
import time
import tomllib
from pathlib import Path

import numpy as np
import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from durer.prover_agent.static_gate import audit_solution_source
from durer.sync_plugins import sign_adapter_witness
from durer.sync_plugins.verl_delta_sharded import (
    commit_sparse_delta_to_commitd,
    compute_shard_delta,
    verify_sparse_delta_bundle,
    write_sparse_delta_bundle,
)
from durer.sync_plugins.vllm_lora_receipt_resolver import register_durer_lora_resolver
from durer.train.grpo_math import off_policy_sequence_mask
from durer.train.spec_coeval import evaluate_speculative_governor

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


def test_sparse_delta_bundle_roundtrip_and_tamper_checks(tmp_path: Path) -> None:
    base = np.zeros((4, 8), dtype=np.float32)
    upd = base.copy()
    upd[1, 3] = 2.5
    upd[3, 7] = -1.25

    delta = compute_shard_delta("model.layers.0.mlp.down_proj", base, upd)
    bundle_path = tmp_path / "sparse_bundle.json"
    written = write_sparse_delta_bundle([delta], bundle_path, max_bucket_bytes=1024)
    assert written["schema"] == "durer-sparse-delta-bundle-v1"
    assert written["total_changed_bytes"] == 8

    verified = verify_sparse_delta_bundle(bundle_path)
    assert verified["bundle_digest_hex"] == written["bundle_digest_hex"]

    tampered = json.loads(bundle_path.read_text(encoding="utf-8"))
    tampered["bundle_digest_hex"] = "0" * 64
    bundle_path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ValueError, match="BLAKE3 mismatch"):
        verify_sparse_delta_bundle(bundle_path)


def test_commit_sparse_delta_to_commitd_e2e(tmp_path: Path) -> None:
    bin_path = _find_durer_commitd_bin()
    keys_dir = tmp_path / "keys"
    cas_dir = tmp_path / "cas"
    ledger_path = tmp_path / "ledger.ndjson"
    subprocess.run([str(bin_path), "keygen", "--out-dir", str(keys_dir)], check=True)

    lean_sk = Ed25519PrivateKey.from_private_bytes(
        bytes.fromhex((keys_dir / "lean_witness_1.sk").read_text(encoding="utf-8").strip())
    )
    mech_sk = Ed25519PrivateKey.from_private_bytes(
        bytes.fromhex((keys_dir / "mech_witness_1.sk").read_text(encoding="utf-8").strip())
    )

    base = np.zeros((4, 4), dtype=np.float32)
    upd = base.copy()
    upd[0, 1] = 3.0
    delta = compute_shard_delta("layer.0", base, upd)
    bundle_path = tmp_path / "delta_bundle.json"
    bundle = write_sparse_delta_bundle([delta], bundle_path)
    digest = str(bundle["bundle_digest_hex"])

    with tempfile.TemporaryDirectory(prefix="durer-sd-", dir="/tmp") as short_dir:
        sock_path = Path(short_dir) / "c.sock"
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

            witnesses = [
                sign_adapter_witness(
                    witness_id="lean_witness_1",
                    role="LeanParanoid",
                    signing_key=lean_sk,
                    timescale="Tau2",
                    target_model="Qwen/Qwen3-8B",
                    base_weight_version=0,
                    artifact_digest_hex=digest,
                ),
                sign_adapter_witness(
                    witness_id="mech_witness_1",
                    role="MechEval",
                    signing_key=mech_sk,
                    timescale="Tau2",
                    target_model="Qwen/Qwen3-8B",
                    base_weight_version=0,
                    artifact_digest_hex=digest,
                ),
            ]
            receipt = commit_sparse_delta_to_commitd(
                sock_path,
                request_id="sd-e2e-1",
                bundle_path=bundle_path,
                target_model="Qwen/Qwen3-8B",
                witnesses=witnesses,
                timescale="Tau2",
            )
            assert receipt["committed_version"] == 1
            assert receipt["sync_mode"] == "verl_delta_sharded"
            assert receipt["artifact_digest_hex"] == digest
        finally:
            if commitd_proc is not None:
                commitd_proc.terminate()
                commitd_proc.wait(timeout=5)
            vllm_proc.terminate()
            vllm_proc.wait(timeout=5)


def test_vllm_plugin_entrypoint_declared_and_register_status(tmp_path: Path) -> None:
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    ep = pyproject["project"]["entry-points"]["vllm.general_plugins"]
    assert ep["durer_lora_receipt_resolver"] == (
        "durer.sync_plugins.vllm_lora_receipt_resolver:register_durer_lora_resolver"
    )
    status = register_durer_lora_resolver(ring0_pubkey_hex="ab" * 32, cas_dir=tmp_path)
    assert status["plugin_name"] == "durer_lora_receipt_resolver"
    assert status["configured"] is True


def test_speculative_governor_and_off_policy_masking() -> None:
    small = evaluate_speculative_governor("Qwen/Qwen3-8B", active_batch_size=4, acceptance_rate=0.7)
    assert small["enabled"] is True
    assert small["draft_depth"] == 3
    assert small["draft_architecture"] == "eagle3_ttt"

    med = evaluate_speculative_governor(
        "Qwen/Qwen3.8-27B", active_batch_size=16, acceptance_rate=0.6
    )
    assert med["enabled"] is True
    assert med["draft_depth"] == 2
    assert med["draft_architecture"] == "native_mtp"

    shutoff = evaluate_speculative_governor(
        "Qwen/Qwen3.8-27B", active_batch_size=33, acceptance_rate=0.8
    )
    assert shutoff["enabled"] is False
    assert shutoff["draft_depth"] == 0
    assert shutoff["reason"] == "batch_concurrency_gt_32"

    mask = off_policy_sequence_mask(
        [[-1.0, -1.0, -1.0], [-4.0, -4.0, -4.0]],
        [[-1.0, -1.0, -1.0], [-1.0, -1.0, -1.0]],
        max_seq_kl=0.5,
        clip_low=0.8,
        clip_high=1.28,
    )
    assert mask["kept_sequences"] == 1
    assert mask["masked_sequences"] == 1
    assert mask["sequences"][0]["kept"] is True
    assert mask["sequences"][0]["weight_scale"] == pytest.approx(1.0)
    assert mask["sequences"][1]["kept"] is False
    assert mask["sequences"][1]["weight_scale"] == 0.0


def test_off_policy_masking_lean_passes_static_gate_and_ci_wiring() -> None:
    lean_file = REPO_ROOT / "formal_lean" / "DurerVerify" / "OffPolicyMasking.lean"
    src = lean_file.read_text(encoding="utf-8")
    code_lines = [line for line in src.splitlines() if not line.lstrip().startswith("--")]
    assert not re.search(r"\bsorry\b", "\n".join(code_lines))
    audit = audit_solution_source(src)
    assert audit.passed, f"Static gate failed: {audit.violations}"

    root_src = (REPO_ROOT / "formal_lean" / "DurerVerify.lean").read_text(encoding="utf-8")
    assert "import DurerVerify.OffPolicyMasking" in root_src

    ci_src = (REPO_ROOT / "scripts" / "ci" / "check_lean_axioms.py").read_text(encoding="utf-8")
    assert "DurerVerify.OffPolicyMasking.batch_concurrency_shutoff" in ci_src
    assert "DurerVerify.OffPolicyMasking.clipped_dapo_positive" in ci_src
