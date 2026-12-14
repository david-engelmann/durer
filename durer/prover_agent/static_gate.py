"""Out-of-process static Lean 4 gate, comparator audit, and Binary32 checks via `durer._native`."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from durer import _native

MAX_LEAN_TOKENS = 5_000_000
BINARY32_UNIT_ROUNDOFF = 2.0**-24
PERMITTED_AXIOMS = frozenset({"propext", "Quot.sound", "Classical.choice"})
REQUIRED_KERNELS = ("lean4_official",)


@dataclass(frozen=True)
class StaticAuditResult:
    """Result of static AST/token/comparator gating on a Lean 4 artifact."""

    passed: bool
    violations: tuple[str, ...]
    token_count: int


@dataclass(frozen=True)
class CommitEnvelopeCert:
    """Numerical certificate matching `DurerVerify.Gate.CommitEnvelope` in IEEE Binary32."""

    eta_spectral_max: float
    eps_null_fp32_max: float
    eps_logit_inf_max: float
    kl_step_budget_nats: float
    eps_0: float = 1.2e-3
    gamma_decay: float = 0.985
    delta_reset: float = 2.0e-3


def audit_solution_source(
    source: str,
    *,
    max_tokens: int = MAX_LEAN_TOKENS,
    allow_axioms_decl: bool = False,
) -> StaticAuditResult:
    """Audit a candidate `Solution.lean` via compiled Rust `durer._native`."""
    passed, violations, token_count = _native.audit_solution_source(
        source, max_tokens, allow_axioms_decl
    )
    return StaticAuditResult(
        passed=bool(passed),
        violations=tuple(violations),
        token_count=int(token_count),
    )


def audit_comparator_config(config_path: Path) -> StaticAuditResult:
    """Verify `comparator.json` pins the 3 standard axioms and required kernels via Rust."""
    passed, violations, token_count = _native.audit_comparator_config(str(config_path))
    return StaticAuditResult(
        passed=bool(passed),
        violations=tuple(violations),
        token_count=int(token_count),
    )


def verify_lossless_rejection_sampling(
    p: np.ndarray,
    q: np.ndarray,
    atol: float | None = None,
) -> tuple[bool, float]:
    """Verify exact lossless speculative rejection sampling TV residual <= |V| * u_32 via Rust."""
    p32 = np.asarray(p, dtype=np.float32)
    q32 = np.asarray(q, dtype=np.float32)
    if p32.shape != q32.shape or p32.ndim != 1:
        raise ValueError("p and q must be 1D probability vectors of equal shape")
    ok, tv_val = _native.verify_lossless_rejection_sampling(p32.tolist(), q32.tolist(), atol)
    return bool(ok), float(tv_val)


def verify_commit_envelope_numerics(
    cert: CommitEnvelopeCert,
    *,
    w_base: np.ndarray,
    delta_cand: np.ndarray,
    k_anchor: np.ndarray,
    bad_canary_delta: np.ndarray,
    max_logit_shift: float,
    p_target: np.ndarray | None = None,
    q_draft: np.ndarray | None = None,
) -> StaticAuditResult:
    """Verify all 4 CommitEnvelope invariants in Binary32 + negative canary via Rust."""
    w32 = np.asarray(w_base, dtype=np.float32)
    d32 = np.asarray(delta_cand, dtype=np.float32)
    k32 = np.asarray(k_anchor, dtype=np.float32)
    canary32 = np.asarray(bad_canary_delta, dtype=np.float32)
    p_list = np.asarray(p_target, dtype=np.float32).tolist() if p_target is not None else None
    q_list = np.asarray(q_draft, dtype=np.float32).tolist() if q_draft is not None else None

    passed, violations, count = _native.verify_commit_envelope_numerics(
        float(cert.eta_spectral_max),
        float(cert.eps_null_fp32_max),
        float(cert.eps_logit_inf_max),
        float(cert.kl_step_budget_nats),
        float(cert.eps_0),
        float(cert.gamma_decay),
        float(cert.delta_reset),
        w32.ravel().tolist(),
        d32.ravel().tolist(),
        (int(w32.shape[0]), int(w32.shape[1])),
        k32.ravel().tolist(),
        (int(k32.shape[0]), int(k32.shape[1])),
        canary32.ravel().tolist(),
        float(max_logit_shift),
        p_list,
        q_list,
    )
    return StaticAuditResult(
        passed=bool(passed),
        violations=tuple(violations),
        token_count=int(count),
    )
