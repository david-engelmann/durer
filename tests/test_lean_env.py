"""Unit and live-toolchain integration tests for LeanTacticEnv backends (`P1-10`)."""

from __future__ import annotations

import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from durer.prover_agent.lean_env import (
    PantographLeanTacticEnv,
    SubprocessComparatorRunner,
    SubprocessLeanTacticEnv,
)
from durer.train.certificate import generate_solution_lean

REPO_ROOT = Path(__file__).resolve().parents[1]
FORMAL_DIR = REPO_ROOT / "formal_lean"


def test_subprocess_lean_env_rejects_static_gate_before_spawning(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def _boom(*args: object, **kwargs: object) -> object:
        raise AssertionError("subprocess.run must not be called on static-gate violations")

    monkeypatch.setattr(subprocess, "run", _boom)
    lake_fake = tmp_path / "lake"
    lake_fake.write_text("#!/bin/sh\n", encoding="utf-8")
    env = SubprocessLeanTacticEnv(project_dir=tmp_path, lake_bin=lake_fake)

    ok, err = env.check_proof("hole", "theorem hole : True := by sorry")
    assert ok is False
    assert err is not None
    assert "static_gate_rejected" in err


def test_subprocess_lean_env_handles_success_and_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    lake_fake = tmp_path / "lake"
    lake_fake.write_text("#!/bin/sh\n", encoding="utf-8")
    env = SubprocessLeanTacticEnv(project_dir=tmp_path, lake_bin=lake_fake)

    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **kw: SimpleNamespace(returncode=0, stdout="", stderr=""),
    )
    ok, err = env.check_proof("ok", "theorem ok : (1 : Nat) + 1 = 2 := rfl")
    assert ok is True
    assert err is None

    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **kw: SimpleNamespace(returncode=1, stdout="", stderr="type mismatch"),
    )
    ok_bad, err_bad = env.check_proof("bad", "theorem bad : (1 : Nat) = 2 := rfl")
    assert ok_bad is False
    assert err_bad == "type mismatch"


def test_pantograph_env_gives_helpful_error_when_uninstalled() -> None:
    env = PantographLeanTacticEnv(project_dir=FORMAL_DIR)
    with pytest.raises(RuntimeError, match="PyPantograph"):
        env.check_proof("ok", "theorem ok : (1 : Nat) + 1 = 2 := rfl")


@pytest.mark.lean_live
def test_subprocess_lean_env_verifies_real_theorem_and_rejects_bad_proof() -> None:
    env = SubprocessLeanTacticEnv(project_dir=FORMAL_DIR)
    assert env.is_available(), "lake binary and formal_lean/lean-toolchain must exist"

    sol_src = generate_solution_lean(
        {
            "measured_spectral_bound": 0.005,
            "eta_spectral_max": 0.05,
            "measured_anchor_kl": 0.0012,
            "kl_budget": 0.003362,
            "max_logit_shift": 0.04,
            "null_space_residual": 0.0,
            "eps_null_max": 1e-5,
        }
    )
    ok, err = env.check_proof("candidate_commit_safe", sol_src)
    assert ok is True, err

    comp = SubprocessComparatorRunner(project_dir=FORMAL_DIR)
    comp_ok, comp_msg = comp.verify_solution(FORMAL_DIR / "comparator.json", sol_src)
    assert comp_ok is True, comp_msg

    bad_ok, bad_err = env.check_proof(
        "bad_thm",
        "import DurerVerify.Challenge\ntheorem bad_thm : (1 : Nat) = 2 := rfl\n",
    )
    assert bad_ok is False
    assert bad_err is not None
