"""Phase 4 verification: PVG, AZR/STP, Meta-Rewarding, MechDiff, and dual-witness E2E."""

from __future__ import annotations

import json
import os
import socket
import struct
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from durer.meta_eval import (
    AnchorFloorViolation,
    AnchorMixBuffer,
    DebiasedBattleMatrix,
    MechEvalWitnessSigner,
    ProvenanceSample,
    azr_proposer_reward,
    batch_topk_delta_crosscoder,
    bradley_terry_verifier_loss,
    check_calibration_and_saturation,
    clt_qk_attribution,
    eap_ig_circuit_check,
    fisher_rao_igs_norm,
    goodhart_adversary_reward,
    signed_relative_convincingness,
    stp_wasserstein_select,
    summarize_pvg_round,
    svd_contrastive_audit,
    trr_plus_plus_advantage,
)
from durer.prover_agent import CommitEnvelopeCert, LeanParanoidWitnessSigner
from durer.sync_plugins import blake3_hex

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


def test_pvg_stackelberg_azr_stp_and_meta_rewarding() -> None:
    v_pos = np.array([2.0, 1.5, 1.8], dtype=np.float32)
    v_neg = np.array([-1.5, -2.0, -1.2], dtype=np.float32)
    loss = bradley_terry_verifier_loss(v_pos, v_neg)
    assert loss < 0.2

    scores = np.array([2.0, -2.0, 1.5, -1.5], dtype=np.float32)
    correct = np.array([True, False, False, True])
    helpful = np.array([True, True, False, False])
    src = signed_relative_convincingness(scores, correct, helpful)
    assert src[0] > 0.0
    assert src[1] == -1.0
    assert src[2] > 0.0  # sneaky prover rewarded for fooling verifier on false answer
    assert np.allclose(goodhart_adversary_reward(scores), scores)

    metrics = summarize_pvg_round(scores, correct, helpful, exploit_threshold=2.5)
    assert metrics.goodhart_exploit_rate == 0.0

    # AZR proposer reward peaks in frontier [0 < r < 1], zero on trivial/impossible.
    assert azr_proposer_reward(0.0) == 0.0
    assert azr_proposer_reward(1.0) == 0.0
    assert azr_proposer_reward(0.4) == pytest.approx(0.6)
    adv = trr_plus_plus_advantage(np.array([1.0, 2.0, 3.0]))
    assert abs(float(np.mean(adv))) < 1e-6 and abs(float(np.std(adv)) - 1.0) < 1e-5

    # STP 1-Wasserstein selection
    cost = np.array([[0.1, 0.9], [0.8, 0.2]], dtype=np.float32)
    plan, w1 = stp_wasserstein_select(cost, np.array([0.5, 0.5]))
    assert w1 == pytest.approx(0.15, abs=1e-5)
    assert plan[0, 0] == pytest.approx(0.5) and plan[1, 1] == pytest.approx(0.5)

    # 25% immutable human anchor floor enforced
    buf = AnchorMixBuffer(min_anchor_ratio=0.25)
    buf.add_samples(
        [ProvenanceSample("a1", "human_anchor", "x")]
        + [ProvenanceSample(f"s{i}", "synthetic", "y") for i in range(3)]
    )
    assert buf.anchor_ratio == pytest.approx(0.25)
    with pytest.raises(AnchorFloorViolation):
        buf.add_samples([ProvenanceSample("s_extra", "synthetic", "z")])

    # Debiased Battle Matrix & Meta-Rewarding saturation/calibration veto
    bm = DebiasedBattleMatrix(3)
    bm.record_dual_order(0, 1, 1, -1)
    bm.record_dual_order(0, 2, 1, -1)
    bm.record_dual_order(1, 2, 1, -1)
    elo = bm.solve_bradley_terry()
    assert elo[0] > elo[1] > elo[2]

    sat = check_calibration_and_saturation(np.array([4.8, 4.9, 4.7]), np.array([1.0, 1.0, 0.0]))
    assert not sat.passed and sat.reason is not None and "score_saturation" in sat.reason
    ok_cal = check_calibration_and_saturation(np.array([1.0, 3.0, 5.0]), np.array([0.0, 0.5, 1.0]))
    assert ok_cal.passed


def test_mech_diff_and_dual_ring1_witnesses_commit_to_commitd(tmp_path: Path) -> None:
    rng = np.random.default_rng(12)
    # 1. Reparameterization-invariant Fisher-Rao IGS norm
    delta_w = rng.standard_normal((8, 16)).astype(np.float32) * 1e-3
    fisher = np.ones_like(delta_w) * 0.5
    igs = fisher_rao_igs_norm(delta_w, fisher)
    assert igs > 0.0

    # 2. BatchTopK Delta-Crosscoder, CLT QK, EAP-IG, SVD contrastive
    a_b = rng.standard_normal((6, 12))
    b_c = a_b + rng.standard_normal((6, 12)) * 0.2
    dc_res = batch_topk_delta_crosscoder(
        a_b,
        b_c,
        rng.standard_normal((12, 16)),
        rng.standard_normal((16, 12)),
        rng.standard_normal((16, 12)),
        top_k=4,
    )
    assert dc_res.loss >= 0.0 and dc_res.delta_norm_ratios.shape == (16,)

    qk_score = clt_qk_attribution(
        1.2, 0.8, rng.standard_normal((8, 4)), rng.standard_normal((8, 4)), np.ones(8), np.ones(8)
    )
    assert np.isfinite(qk_score)

    attr, stab = eap_ig_circuit_check(
        np.ones((10, 6)),
        np.zeros((10, 6)),
        lambda z: 2.0 * z,
        steps=5,
        bootstrap_samples=10,
    )
    assert attr.shape == (10, 6) and stab == pytest.approx(1.0)

    logits_base = np.linspace(1.0, 5.0, 16)
    logits_cand = logits_base + 0.01
    svd_stats = svd_contrastive_audit(delta_w, logits_base, logits_cand)
    assert svd_stats["stable_rank"] >= 1.0

    # 3. End-to-end Ring-1 LeanParanoidWitnessSigner + MechEvalWitnessSigner -> durer-commitd!
    bin_path = _find_durer_commitd_bin()
    keys_dir = tmp_path / "keys"
    cas_dir = tmp_path / "cas"
    ledger_path = tmp_path / "commits.ledger.ndjson"
    src_dir = tmp_path / "src"
    src_dir.mkdir()

    subprocess.run([str(bin_path), "keygen", "--out-dir", str(keys_dir)], check=True)
    lean_sk = Ed25519PrivateKey.from_private_bytes(
        bytes.fromhex((keys_dir / "lean_witness_1.sk").read_text(encoding="utf-8").strip())
    )
    mech_sk = Ed25519PrivateKey.from_private_bytes(
        bytes.fromhex((keys_dir / "mech_witness_1.sk").read_text(encoding="utf-8").strip())
    )

    lean_signer = LeanParanoidWitnessSigner(
        "lean_witness_1",
        lean_sk,
        REPO_ROOT / "formal_lean" / "comparator.json",
    )
    mech_signer = MechEvalWitnessSigner("mech_witness_1", mech_sk)

    adapter_bytes = b"phase4-ring1-attested-lora"
    adapter_path = src_dir / "ring1_lora.safetensors"
    adapter_path.write_bytes(adapter_bytes)
    digest_hex = blake3_hex(adapter_bytes)

    w_base = rng.standard_normal((8, 16)).astype(np.float32)
    k_anchor = rng.standard_normal((16, 4)).astype(np.float32)
    _, _, vt = np.linalg.svd(k_anchor.T.astype(np.float64), full_matrices=True)
    null_proj = vt[4:, :].T @ vt[4:, :]
    delta_cand = ((rng.standard_normal((8, 16)) * 1e-4) @ null_proj).astype(np.float32)
    bad_canary = np.ones((8, 16), dtype=np.float32) * 0.1
    cert = CommitEnvelopeCert(
        eta_spectral_max=0.05,
        eps_null_fp32_max=1e-5,
        eps_logit_inf_max=0.082,
        kl_step_budget_nats=0.003362,
    )

    lean_att = lean_signer.attest_and_sign(
        timescale="Tau1",
        target_model="Qwen/Qwen3-8B",
        base_weight_version=0,
        artifact_digest_hex=digest_hex,
        solution_source="theorem cand_ok : (1 : ℝ) ≤ 2 := by norm_num",
        cert=cert,
        w_base=w_base,
        delta_cand=delta_cand,
        k_anchor=k_anchor,
        bad_canary_delta=bad_canary,
        max_logit_shift=0.02,
    )
    mech_att = mech_signer.attest_and_sign(
        timescale="Tau1",
        target_model="Qwen/Qwen3-8B",
        base_weight_version=0,
        artifact_digest_hex=digest_hex,
        delta_w=delta_cand,
        fisher_diag=np.ones_like(delta_cand) * 0.1,
        logits_base=logits_base,
        logits_cand=logits_cand,
    )

    with tempfile.TemporaryDirectory(prefix="durer-p4-", dir="/tmp") as short_sock_dir:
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

            commit_req = {
                "request_id": "phase4-attested-1",
                "timescale": "Tau1",
                "target_model": "Qwen/Qwen3-8B",
                "base_weight_version": 0,
                "artifact_digest_hex": digest_hex,
                "payload": {
                    "kind": "LoraAdapter",
                    "adapter_id": "ring1_lora",
                    "source_path": str(adapter_path),
                },
                "witnesses": [lean_att, mech_att],
            }
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
                client.connect(str(sock_path))
                resp = _rpc_call(client, {"op": "Commit", **commit_req})
            assert resp["status"] == "Committed"
            assert resp["committed_version"] == 1
        finally:
            if commitd_proc is not None:
                commitd_proc.terminate()
                commitd_proc.wait(timeout=5)
            vllm_proc.terminate()
            vllm_proc.wait(timeout=5)
