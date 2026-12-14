"""Tests for CLI Ring-1 witness auto-wiring and live `--lean-verify` gate in `durer loop`."""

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
from durer.loop import LoopLedger, Ring1AdapterAuditor, inspect_adapter_mech_audit, run_loop

REPO_ROOT = Path(__file__).resolve().parents[1]


class _StubLeanEnv:
    def __init__(self, *, pass_check: bool, error: str | None = None) -> None:
        self.pass_check = pass_check
        self.error = error
        self.calls: list[tuple[str, str]] = []

    def check_proof(self, theorem_name: str, proof_script: str) -> tuple[bool, str | None]:
        self.calls.append((theorem_name, proof_script))
        return self.pass_check, self.error


def _write_dry_run_cfg(tmp_path: Path, **extra: Any) -> Path:
    cfg = {
        "run_id": "ring1_wiring",
        "out_root": str(tmp_path / "loop_runs"),
        "model": "Qwen/Qwen3-0.6B",
        "task": "arithmetic",
        "adapter_type": "tinylora",
        "rounds": 1,
        "seed": 0,
        "dev_limit": 30,
        "test_limit": 40,
        "anchor_size": 8,
        "certificate": "lean",
        "train": {"steps": 2, "u": 4, "rank": 2},
        "gate": {"z_threshold": 2.0, "kl_budget": 0.003362, "min_n": 30},
        "dry_run_base_acc": 0.40,
        "dry_run_dev_gain": 0.25,
        "dry_run_test_gain": 0.35,
        "dry_run_kl": 0.001,
        **extra,
    }
    cfg_path = tmp_path / "loop.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return cfg_path


def test_lean_verify_blocks_promotion_on_compile_failure(tmp_path: Path) -> None:
    cfg_path = _write_dry_run_cfg(tmp_path)
    failing_env = _StubLeanEnv(pass_check=False, error="unknown tactic 'bogus'")

    summary = run_loop(
        cfg_path,
        dry_run=True,
        certificate="lean",
        lean_verify=True,
        lean_env=failing_env,
    )
    assert len(failing_env.calls) == 1
    assert summary["rounds"][0]["promoted"] is False
    assert summary["active_adapter_path"] is None

    round_dir = Path(summary["out_dir"]) / "round_01"
    cert = json.loads((round_dir / "certificate.json").read_text(encoding="utf-8"))
    assert cert["status"] == "lean_compile_failed"
    assert cert["lean_verified"] is False
    assert "bogus" in (cert["lean_error"] or "")

    stages = [e["stage"] for e in LoopLedger(summary["ledger_path"]).load_entries()]
    assert "promote_base" not in stages
    assert "receipt" not in stages
    last_entry = LoopLedger(summary["ledger_path"]).load_entries()[-1]
    assert last_entry["status"] == "rejected_by_lean_gate"


def test_lean_verify_promotes_when_kernel_succeeds(tmp_path: Path) -> None:
    cfg_path = _write_dry_run_cfg(tmp_path)
    passing_env = _StubLeanEnv(pass_check=True)

    summary = run_loop(
        cfg_path,
        dry_run=True,
        certificate="lean",
        lean_verify=True,
        lean_env=passing_env,
    )
    assert len(passing_env.calls) == 1
    assert summary["rounds"][0]["promoted"] is True
    cert = json.loads(
        (Path(summary["out_dir"]) / "round_01" / "certificate.json").read_text(encoding="utf-8")
    )
    assert cert["status"] == "lean_kernel_verified"
    assert cert["lean_verified"] is True


def test_mech_audit_rejects_nan_and_excessive_spectral_norm(tmp_path: Path) -> None:
    ad_dir = tmp_path / "adapter"
    ad_dir.mkdir()
    promo_path = tmp_path / "promotion.json"
    promo_path.write_text(
        json.dumps({"promote": True, "z_pass": True, "kl_pass": True, "anchor_kl": 0.001}),
        encoding="utf-8",
    )

    (ad_dir / "tinylora.json").write_text(
        json.dumps({"v": [0.5, 0.5]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="exceeds Ring-1 ceiling"):
        inspect_adapter_mech_audit(ad_dir, promo_path, max_spectral_norm=0.05)

    (ad_dir / "tinylora.json").write_text(
        json.dumps({"v": [None, 0.0]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Non-finite"):
        inspect_adapter_mech_audit(ad_dir, promo_path, max_spectral_norm=0.05)

    (ad_dir / "tinylora.json").write_text(json.dumps({"v": [0.01, -0.01]}), encoding="utf-8")
    stats = inspect_adapter_mech_audit(ad_dir, promo_path, max_spectral_norm=0.05)
    assert stats["substrate"] == "tinylora"
    assert stats["spectral_norm"] < 0.05

    auditor = Ring1AdapterAuditor(
        lean_signing_key=Ed25519PrivateKey.generate(),
        mech_signing_key=Ed25519PrivateKey.generate(),
        lean_verify=True,
    )
    with pytest.raises(ValueError, match="requires a generated Solution.lean"):
        auditor.sign_adapter_commit(
            {
                "adapter_dir": str(ad_dir),
                "promotion_path": str(promo_path),
                "timescale": "Tau1",
                "target_model": "Qwen/Qwen3-0.6B",
                "artifact_digest_hex": "0" * 64,
            }
        )


def _find_durer_commitd_bin() -> Path:
    bin_path = REPO_ROOT / "target" / "debug" / "durer-commitd"
    if not bin_path.exists():
        env = os.environ.copy()
        cargo_bin = str(Path.home() / ".cargo" / "bin")
        env["PATH"] = f"{cargo_bin}:{env.get('PATH', '')}"
        subprocess.run(
            ["cargo", "build", "--package", "durer-commitd", "--offline"],
            cwd=REPO_ROOT,
            env=env,
            check=True,
        )
    return bin_path


def _free_tcp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_cli_loop_auto_wires_ring1_witnesses_to_commitd(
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

    with tempfile.TemporaryDirectory(prefix="durer-r1-", dir="/tmp") as short_sock_dir:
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

            cfg_path = _write_dry_run_cfg(
                tmp_path,
                receipt={"ring0_pubkey_hex": ring0_pk_hex, "timescale": "Tau1"},
            )
            capsys.readouterr()
            rc_loop = cli.main(
                [
                    "loop",
                    "--config",
                    str(cfg_path),
                    "--dry-run",
                    "--certificate",
                    "lean",
                    "--commitd-socket",
                    str(sock_path),
                    "--lean-witness-key",
                    str(keys_dir / "lean_witness_1.sk"),
                    "--mech-witness-key",
                    str(keys_dir / "mech_witness_1.sk"),
                ]
            )
            assert rc_loop == 0
            loop_out = json.loads(capsys.readouterr().out)
            adapter_dir = Path(loop_out["active_adapter_path"])
            promo_path = Path(loop_out["out_dir"]) / "round_01" / "cand_test" / "promotion.json"
            cert_path = Path(loop_out["out_dir"]) / "round_01" / "certificate.json"

            rc_verify = cli.main(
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
            assert rc_verify == 0
            verify_out = json.loads(capsys.readouterr().out)
            assert verify_out["status"] == "verified"
            assert verify_out["committed_version"] == 1
        finally:
            if commitd_proc is not None:
                commitd_proc.terminate()
                commitd_proc.wait(timeout=5)
            vllm_proc.terminate()
            vllm_proc.wait(timeout=5)
