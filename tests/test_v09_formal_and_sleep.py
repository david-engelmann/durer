"""Tests for v0.9.0 paranoid replay, Goedel-Prover-V2 hooks, sleep triggers, and ADR-0005."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

from durer import _native
from durer.loop import Ring1AdapterAuditor
from durer.prover_agent.lsp_mcp_loogle import LooglePremiseIndex
from durer.prover_agent.pantograph_mcts import (
    GoedelProverV2OpenAIBackend,
    PantographMCTS,
    extract_lean_code_block,
    strip_think_tags,
)
from durer.prover_agent.static_gate import (
    PARANOID_MULTI_KERNELS,
    audit_solution_source,
    evaluate_paranoid_replay,
    verify_external_lean_attestation,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _sign_external_lean_attestation(
    signing_key: Ed25519PrivateKey,
    *,
    artifact_digest_hex: str,
    solution_blake3_hex: str,
    kernels_passed: list[str] | None = None,
    axioms_used: list[str] | None = None,
    negative_canary_rejected: bool = True,
    overall_pass: bool = True,
) -> dict[str, Any]:
    pubkey_hex = (
        signing_key.public_key().public_bytes(encoding=Encoding.Raw, format=PublicFormat.Raw).hex()
    )
    payload: dict[str, Any] = {
        "schema": "durer-lean-paranoid-v1",
        "verifier_id": "paraproof-v0.1",
        "verifier_pubkey_hex": pubkey_hex,
        "lean_toolchain": "leanprover/lean4:v4.36.0",
        "artifact_digest_hex": artifact_digest_hex,
        "solution_blake3_hex": solution_blake3_hex,
        "kernels_passed": kernels_passed or list(PARANOID_MULTI_KERNELS),
        "axioms_used": axioms_used or ["propext", "Classical.choice"],
        "negative_canary_rejected": negative_canary_rejected,
        "overall_pass": overall_pass,
    }
    canonical = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    digest_hex = _native.blake3_hex(canonical)
    sig_hex = signing_key.sign(b"durer-lean-paranoid-v1:" + digest_hex.encode("ascii")).hex()
    payload["signature_hex"] = sig_hex
    return payload


def test_evaluate_paranoid_replay_enforces_kernels_axioms_and_canary() -> None:
    outcomes = [
        {"kernel": "lean4_official", "accepted": True, "elapsed_ms": 120},
        {"kernel": "nanoda", "accepted": True, "elapsed_ms": 40},
        {"kernel": "lean4lean", "accepted": True, "elapsed_ms": 55},
    ]
    ok = evaluate_paranoid_replay(
        outcomes,
        required_kernels=PARANOID_MULTI_KERNELS,
        axioms_used=["propext", "Classical.choice"],
        negative_canary_rejected=True,
    )
    assert ok["passed"] is True
    assert ok["missing_kernels"] == []
    assert ok["rejected_kernels"] == []
    assert ok["disallowed_axioms"] == []

    missing = evaluate_paranoid_replay(outcomes[:2], required_kernels=PARANOID_MULTI_KERNELS)
    assert missing["passed"] is False
    assert missing["missing_kernels"] == ["lean4lean"]

    rejected = evaluate_paranoid_replay(
        [
            {"kernel": "lean4_official", "accepted": True, "elapsed_ms": 100},
            {"kernel": "nanoda", "accepted": False, "elapsed_ms": 20, "detail": "mismatch"},
            {"kernel": "lean4lean", "accepted": True, "elapsed_ms": 50},
        ],
        required_kernels=PARANOID_MULTI_KERNELS,
    )
    assert rejected["passed"] is False
    assert rejected["rejected_kernels"] == ["nanoda"]

    bad_ax = evaluate_paranoid_replay(
        outcomes,
        required_kernels=PARANOID_MULTI_KERNELS,
        axioms_used=["propext", "sorryAx"],
    )
    assert bad_ax["passed"] is False
    assert bad_ax["disallowed_axioms"] == ["sorryAx"]

    vacuous = evaluate_paranoid_replay(
        outcomes,
        required_kernels=PARANOID_MULTI_KERNELS,
        negative_canary_rejected=False,
    )
    assert vacuous["passed"] is False


def test_external_lean_attestation_and_ring1_witness_wiring(tmp_path: Path) -> None:
    ad_dir = tmp_path / "adapter"
    ad_dir.mkdir()
    (ad_dir / "tinylora.json").write_text(json.dumps({"v": [0.01, -0.01]}), encoding="utf-8")
    promo_path = tmp_path / "promotion.json"
    promo_path.write_text(
        json.dumps({"promote": True, "z_pass": True, "kl_pass": True, "anchor_kl": 0.001}),
        encoding="utf-8",
    )

    ext_sk = Ed25519PrivateKey.generate()
    ext_pk_hex = ext_sk.public_key().public_bytes_raw().hex()
    all_five = ["lean4_official", "nanoda", "lean4lean", "con-leche", "con-ron"]
    digest = "d" * 64
    sol_digest = "e" * 64
    att = _sign_external_lean_attestation(
        ext_sk,
        artifact_digest_hex=digest,
        solution_blake3_hex=sol_digest,
        kernels_passed=all_five,
    )
    att_path = tmp_path / "lean_paranoid.attestation.json"
    att_path.write_text(json.dumps(att), encoding="utf-8")

    # Fails closed without trusted_pubkeys.
    with pytest.raises(ValueError):
        verify_external_lean_attestation(att_path)

    verified = verify_external_lean_attestation(att_path, trusted_pubkeys=[ext_pk_hex])
    assert verified["artifact_digest_hex"] == digest
    assert verified["kernels_passed"] == all_five

    # Tampering fails closed
    tampered = dict(att)
    tampered["axioms_used"] = ["propext", "Lean.trustCompiler"]
    with pytest.raises(ValueError):
        verify_external_lean_attestation(json.dumps(tampered), trusted_pubkeys=[ext_pk_hex])

    auditor = Ring1AdapterAuditor(
        lean_signing_key=Ed25519PrivateKey.generate(),
        mech_signing_key=Ed25519PrivateKey.generate(),
        lean_verify=False,
        trusted_external_lean_pubkeys=[ext_pk_hex],
    )
    witnesses = auditor.sign_adapter_commit(
        {
            "adapter_dir": str(ad_dir),
            "promotion_path": str(promo_path),
            "timescale": "Tau1",
            "target_model": "Qwen/Qwen3-0.6B",
            "artifact_digest_hex": digest,
            "external_lean_attestation_path": str(att_path),
        }
    )
    assert len(witnesses) == 2

    with pytest.raises(ValueError, match="artifact_digest_hex mismatch"):
        auditor.sign_adapter_commit(
            {
                "adapter_dir": str(ad_dir),
                "promotion_path": str(promo_path),
                "timescale": "Tau1",
                "target_model": "Qwen/Qwen3-0.6B",
                "artifact_digest_hex": "f" * 64,
                "external_lean_attestation_path": str(att_path),
            }
        )


def test_goedel_prover_v2_openai_backend_and_pantograph_mcts_repair() -> None:
    raw_reply = (
        "<think>Plan step 1\nStep 2</think>\n```lean\nby exact Real.exp_le_one_of_nonpos hx\n```"
    )
    assert strip_think_tags(raw_reply).startswith("```lean")
    assert extract_lean_code_block(raw_reply) == "by exact Real.exp_le_one_of_nonpos hx"

    calls: list[str] = []

    def fake_post(
        url: str,
        payload: dict[str, Any],
        headers: dict[str, str],
        timeout_s: float,
    ) -> dict[str, Any]:
        del headers, timeout_s
        assert url.endswith("/chat/completions")
        prompt = payload["messages"][0]["content"]
        calls.append(prompt)
        if len(calls) == 1:
            content = "<think>try sorry first</think>\n```lean\ntheorem g : True := by sorry\n```"
        else:
            content = (
                "<think>repair using feedback</think>\n"
                "```lean\ntheorem g (hx : x ≤ 0) : Real.exp x ≤ 1 := "
                "by exact Real.exp_le_one_of_nonpos hx\n```"
            )
        return {"choices": [{"message": {"content": content}}]}

    class _MockLeanEnv:
        def check_proof(self, theorem_name: str, proof_script: str) -> tuple[bool, str | None]:
            del theorem_name
            if "Real.exp_le_one_iff.mpr" in proof_script:
                return True, None
            return False, "unknown constant"

    backend = GoedelProverV2OpenAIBackend(post_fn=fake_post)
    mcts = PantographMCTS(backend, _MockLeanEnv(), LooglePremiseIndex(), max_repair_rounds=3)
    res = mcts.search("g", "lyapunov convergence exp_le_one")
    assert res.proved is True
    assert res.rounds_used == 2
    assert res.proof_script is not None
    assert "Real.exp_le_one_iff.mpr" in res.proof_script
    assert "static_gate_rejected" in calls[1]


def test_rust_sleep_trigger_adr0005_routing_and_ipo_loss() -> None:
    healthy = json.loads(_native.evaluate_sleep_trigger_json(2211, 12288, 2, 6, 40, 200, 0.60))
    assert healthy["should_trigger_sleep"] is False

    triggered = json.loads(_native.evaluate_sleep_trigger_json(7373, 12288, 2, 6, 40, 200, 0.60))
    assert triggered["should_trigger_sleep"] is True
    assert "null_space_deflation_limit" in triggered["reasons"]

    for kind in ("exact_fact", "commit_hash", "timestamp", "biographical", "receipt_id"):
        route = json.loads(_native.route_memory_payload_json(kind))
        assert route["route"] == "cas_retrieval"
        assert route["allow_parametric_bake"] is False
        assert route["allow_cartridge_kv"] is False
        assert route["requires_cas_retrieval"] is True

    proc = json.loads(_native.route_memory_payload_json("cot_trace"))
    assert proc["route"] == "parametric_bake"
    assert proc["allow_parametric_bake"] is True

    cart = json.loads(_native.route_memory_payload_json("theorem_index"))
    assert cart["route"] == "cartridge_kv"
    assert cart["allow_cartridge_kv"] is True

    with pytest.raises(ValueError, match="unsupported memory payload_kind"):
        _native.route_memory_payload_json("unclassified_kind")

    ipo_opt = json.loads(_native.compute_ipo_preference_loss_json(-1.0, -6.0, -2.0, -2.0, 0.1))
    assert ipo_opt["prefers_winner"] is True
    assert ipo_opt["loss"] == pytest.approx(0.0, abs=1e-12)


def test_sleep_consolidation_lean_passes_static_gate_and_ci_wiring() -> None:
    lean_file = REPO_ROOT / "formal_lean" / "DurerVerify" / "SleepConsolidation.lean"
    src = lean_file.read_text(encoding="utf-8")
    code_lines = [line for line in src.splitlines() if not line.lstrip().startswith("--")]
    assert not re.search(r"\bsorry\b", "\n".join(code_lines))
    audit = audit_solution_source(src)
    assert audit.passed, f"Static gate failed: {audit.violations}"

    root_src = (REPO_ROOT / "formal_lean" / "DurerVerify.lean").read_text(encoding="utf-8")
    assert "import DurerVerify.SleepConsolidation" in root_src

    ci_src = (REPO_ROOT / "scripts" / "ci" / "check_lean_axioms.py").read_text(encoding="utf-8")
    for thm in (
        "DurerVerify.SleepConsolidation.sleep_reset_restores_cycle_budget",
        "DurerVerify.SleepConsolidation.ipo_loss_nonneg",
        "DurerVerify.SleepConsolidation.ipo_zero_at_optimal_margin",
        "DurerVerify.SleepConsolidation.episodic_never_baked_parametrically",
        "DurerVerify.SleepConsolidation.deflation_ratio_monotone",
    ):
        assert thm in ci_src
