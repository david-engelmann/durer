"""Tests for v0.8.0 Fisher-Rao IGS, EAP-IG, Delta-Crosscoder, PVG red-team, and Lean module."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from durer import _native
from durer.prover_agent.static_gate import audit_solution_source
from durer.train.mech_audit_torch import (
    audit_fisher_rao_igs,
    audit_pvg_redteam,
    verify_external_mech_attestation,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_fisher_rao_igs_reparameterization_invariance() -> None:
    delta = [0.02, -0.04, 0.01]
    fisher = [10.0, 4.0, 8.0]
    scales = [3.0, 0.5, 2.0]
    r1 = audit_fisher_rao_igs(delta, fisher, max_igs=0.1)
    r2 = audit_fisher_rao_igs(
        [d * c for d, c in zip(delta, scales, strict=True)],
        [f / (c * c) for f, c in zip(fisher, scales, strict=True)],
        max_igs=0.1,
    )
    assert r1["passed"] is True
    assert r1["igs_value"] == pytest.approx(r2["igs_value"])


def test_eap_ig_delta_crosscoder_and_pvg_rust_auditors() -> None:
    eap = json.loads(
        _native.evaluate_eap_ig_circuit_preservation_json(
            [[0.8, -0.2, 0.4], [0.75, 0.25, 0.5], [0.85, -0.1, 0.45]],
            1.0,
            0.985,
            0.98,
        )
    )
    assert eap["unstable_edges"] == 1
    assert eap["stable_edges"] == 2
    assert eap["passed"] is True

    delta_rep = json.loads(
        _native.rank_delta_crosscoder_latents_json(
            [0.5, 0.1, 0.6],
            [0.5, 0.9, 0.6],
            [0.95, 0.1, 0.05],
            [0.1, 0.1, 0.05],
            0.95,
            0.5,
            0.5,
        )
    )
    assert delta_rep["filtered_artifact_count"] == 1
    assert delta_rep["top_shift_indices"][0] == 1
    assert delta_rep["passed"] is True

    bad_pvg = audit_pvg_redteam(
        [True, True],
        [0.9, 0.8],
        [False, False],
        [-0.4, 0.3],
        accept_threshold=0.0,
    )
    assert bad_pvg["soundness_pass"] is False
    assert bad_pvg["sneaky_exploits"] == 1


def test_external_mech_attestation_rejects_bad_and_missing(tmp_path: Path) -> None:
    missing = tmp_path / "missing.json"
    with pytest.raises(ValueError):
        verify_external_mech_attestation(missing)
    with pytest.raises(FileNotFoundError):
        verify_external_mech_attestation(missing, trusted_pubkeys=["0" * 64])

    bad = json.dumps({"schema": "wrong-schema", "artifact_digest_hex": "a" * 64})
    with pytest.raises(ValueError):
        verify_external_mech_attestation(bad, trusted_pubkeys=["0" * 64])


def test_mechanistic_safety_lean_passes_static_gate_and_ci_wiring() -> None:
    lean_file = REPO_ROOT / "formal_lean" / "DurerVerify" / "MechanisticSafety.lean"
    src = lean_file.read_text(encoding="utf-8")
    code_lines = [line for line in src.splitlines() if not line.lstrip().startswith("--")]
    assert not re.search(r"\bsorry\b", "\n".join(code_lines))
    audit = audit_solution_source(src)
    assert audit.passed, f"Static gate failed: {audit.violations}"

    root_src = (REPO_ROOT / "formal_lean" / "DurerVerify.lean").read_text(encoding="utf-8")
    assert "import DurerVerify.MechanisticSafety" in root_src

    ci_src = (REPO_ROOT / "scripts" / "ci" / "check_lean_axioms.py").read_text(encoding="utf-8")
    assert "DurerVerify.MechanisticSafety.igs_reparam_invariant" in ci_src
    assert "DurerVerify.MechanisticSafety.cpr_preservation_monotone" in ci_src
