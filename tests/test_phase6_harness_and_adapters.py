"""Phase 6 verification: Ring-3 Self-HPO/GSME micro-harness and Edge Adapter Rail."""

from __future__ import annotations

import asyncio
import math

import httpx
import numpy as np
import pytest

from durer.adapters import create_edge_app, export_portable_skill_md
from durer.harness import (
    ALL_EDIT_SURFACE_NAMES,
    DRAFTING_ARMS,
    AIDE85Bandit,
    FailureMemoryGate,
    GSMEArchive,
    GSMECell,
    ZeroVarianceError,
    exact_mcnemar_pvalue,
    paired_z_score,
    ratify_harness_promotion,
    ratify_meta_editor_ignition,
    validate_evolve_blocks,
)


def test_ring3_micro_harness_aide85_failure_gate_and_gsme() -> None:
    assert len(ALL_EDIT_SURFACE_NAMES) == 13
    assert len(DRAFTING_ARMS) == 5

    ok_src = "# EVOLVE-BLOCK-START\ndef step():\n    return 1\n# EVOLVE-BLOCK-END\n"
    valid, count = validate_evolve_blocks(ok_src)
    assert valid and count == 1
    bad_valid, _ = validate_evolve_blocks("# EVOLVE-BLOCK-START\n")
    assert not bad_valid

    # AIDE_85 5-arm UCB1/softmax + 5-step global-best fork
    bandit = AIDE85Bandit(seed=42)
    for idx, arm in enumerate(DRAFTING_ARMS):
        chosen, should_fork = bandit.select_arm()
        assert chosen == arm
        assert should_fork is (idx > 0 and idx % 5 == 0)
        bandit.record(arm, 0.5 + 0.05 * idx)
    _, fork_5 = bandit.select_arm()
    assert fork_5 is True

    # Failure memory stays dormant < 15%, activates >= 15% with max 3 deduplicated signatures
    fgate = FailureMemoryGate(threshold=0.15, max_signatures=3)
    for _ in range(19):
        fgate.record_outcome(passed=True)
    fgate.record_outcome(passed=False, error_signature="SyntaxError: line 10")
    assert fgate.rolling_bug_rate < 0.15
    assert fgate.active_signatures() == []

    for err in ("KeyError: 'x'", "KeyError: 'x'", "TypeError: int", "ValueError: shape"):
        fgate.record_outcome(passed=False, error_signature=err)
    assert fgate.rolling_bug_rate >= 0.15
    sigs = fgate.active_signatures()
    assert sigs == ["KeyError: 'x'", "TypeError: int", "ValueError: shape"]

    # GSME (where x why) archive + paired 2-sigma gate + 5-seed 2.5-sigma ignition gate
    archive = GSMEArchive()
    assert archive.submit(
        GSMECell("system_prompt_template", "thinking-runaway", "p1", 0.72, {"prompt": "concise"})
    )
    assert archive.submit(
        GSMECell("hook_new", "careless-verification", "p2", 0.78, {"hook": "pytest_check"})
    )
    recombined = archive.recombine(
        ("system_prompt_template", "thinking-runaway"),
        ("hook_new", "careless-verification"),
    )
    assert recombined == {"prompt": "concise", "hook": "pytest_check"}

    prom_ok, z_prom = ratify_harness_promotion(np.array([0.04, 0.05, 0.03, 0.06, 0.05]))
    assert prom_ok and z_prom >= 2.0
    prom_no, _ = ratify_harness_promotion(np.array([0.05, -0.04, 0.01, -0.02]))
    assert not prom_no

    ign_no, _ = ratify_meta_editor_ignition(np.array([0.05, 0.05, 0.05]), min_seeds=5)
    assert not ign_no
    ign_ok, z_ign = ratify_meta_editor_ignition(np.array([0.05, 0.06, 0.05, 0.055, 0.05]))
    assert ign_ok and z_ign >= 2.5

    assert paired_z_score(np.array([0.0, 0.0, 0.0])) == 0.0
    with pytest.raises(ZeroVarianceError):
        paired_z_score(np.array([1.0, 1.0, 1.0]))
    prom_eq, z_eq = ratify_harness_promotion(np.array([0.05, 0.05, 0.05]))
    assert not prom_eq and math.isfinite(z_eq) and z_eq == 0.0

    # Exact McNemar two-sided p-value checks: b=10, c=0 -> 2 * (0.5^10) = 2/1024.
    assert exact_mcnemar_pvalue(0, 0) == 1.0
    assert exact_mcnemar_pvalue(5, 5) == 1.0
    assert exact_mcnemar_pvalue(10, 0) == pytest.approx(2.0 / 1024.0)
    assert exact_mcnemar_pvalue(1200, 1100) < 0.05


def test_edge_adapter_rail_mcp_origin_403_openai_and_shim_exporter() -> None:
    app = create_edge_app(get_weight_version=lambda: 7)

    async def _exercise() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
            health = await client.get("/health")
            assert health.status_code == 200
            assert health.json()["weight_version"] == 7

            # DNS rebinding / external origin MUST be rejected with HTTP 403 Forbidden.
            evil = await client.post(
                "/mcp",
                headers={"Origin": "https://evil.example.com"},
                json={"jsonrpc": "2.0", "id": 1, "method": "initialize"},
            )
            assert evil.status_code == 403

            # Loopback origin allowed with Mcp-Method / Mcp-Name header mirroring.
            init_resp = await client.post(
                "/mcp",
                headers={"Origin": "http://127.0.0.1:3000"},
                json={"jsonrpc": "2.0", "id": 1, "method": "initialize"},
            )
            assert init_resp.status_code == 200
            assert init_resp.headers["mcp-method"] == "initialize"
            assert init_resp.json()["result"]["protocolVersion"] == "2026-07-28"

            call_resp = await client.post(
                "/mcp",
                headers={"Origin": "http://localhost:5173"},
                json={
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "tools/call",
                    "params": {"name": "durer.head"},
                },
            )
            assert call_resp.status_code == 200
            assert call_resp.headers["mcp-name"] == "durer.head"
            assert "weight_version=7" in call_resp.json()["result"]["content"][0]["text"]

            chat_resp = await client.post(
                "/v1/chat/completions",
                json={"model": "Qwen/Qwen3-8B", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert chat_resp.status_code == 200
            assert chat_resp.json()["durer_weight_version"] == 7

    asyncio.run(_exercise())

    skill_md = export_portable_skill_md("durer-status", "Query Dürer head", "Call durer.head.")
    assert "disable-model-invocation: true" in skill_md
