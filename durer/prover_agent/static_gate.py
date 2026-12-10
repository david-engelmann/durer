"""Out-of-process static Lean 4 gate, comparator policy audit, and Binary32 envelope checks."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

MAX_LEAN_TOKENS = 5_000_000
BINARY32_UNIT_ROUNDOFF = 2.0**-24
PERMITTED_AXIOMS = frozenset({"propext", "Quot.sound", "Classical.choice"})
REQUIRED_KERNELS = ("lean4_official", "con-leche", "con-ron", "lean4lean", "nanoda")

_FORBIDDEN_DIRECTIVES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("eval_command", re.compile(r"#eval\b")),
    ("reduce_command", re.compile(r"#reduce\b")),
    ("initialize_hook", re.compile(r"(?m)^\s*(?:builtin_)?initialize\b")),
    ("extern_ffi", re.compile(r"@\[[^\]]*\bextern\b")),
    ("sorry_placeholder", re.compile(r"\bsorry\b")),
    ("sorry_axiom", re.compile(r"\bsorryAx\b")),
    ("native_decide_tactic", re.compile(r"\bnative_decide\b")),
    ("trust_compiler_axiom", re.compile(r"\bLean\.trustCompiler\b")),
    ("reduce_bool_axiom", re.compile(r"\bLean\.ofReduceBool\b")),
    ("reduce_nat_axiom", re.compile(r"\bLean\.ofReduceNat\b")),
    ("raw_axiom_decl", re.compile(r"(?m)^\s*axiom\s+")),
    ("macro_hijack", re.compile(r"(?m)^\s*(?:local\s+)?(?:macro|macro_rules|syntax|elab)\b")),
    ("notation_hijack", re.compile(r"(?m)^\s*(?:local\s+)?(?:notation|infixl|infixr|prefix)\b")),
    ("nat_monus_operator", re.compile(r"∸")),
    ("nat_sub_call", re.compile(r"\bNat\.sub\b")),
    ("unsafe_decl", re.compile(r"(?m)^\s*unsafe\b")),
)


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


def _strip_comments_and_strings(source: str) -> str:
    # Strip Lean `--` line comments while keeping code & block comments scanned conservatively.
    lines = []
    for line in source.splitlines():
        idx = line.find("--")
        lines.append(line if idx == -1 else line[:idx])
    return "\n".join(lines)


def audit_solution_source(
    source: str,
    *,
    max_tokens: int = MAX_LEAN_TOKENS,
    allow_axioms_decl: bool = False,
) -> StaticAuditResult:
    """Audit a candidate `Solution.lean` before invoking `lake comparator --paranoid`."""
    violations: list[str] = []
    if not source or not source.strip():
        return StaticAuditResult(passed=False, violations=("empty_lean_source",), token_count=0)

    tokens = re.findall(r"\S+", source)
    token_count = len(tokens)
    if token_count > max_tokens:
        violations.append(f"token_limit_exceeded:{token_count}>{max_tokens}")

    stripped = _strip_comments_and_strings(source)
    for label, pattern in _FORBIDDEN_DIRECTIVES:
        if allow_axioms_decl and label in {"raw_axiom_decl", "sorry_placeholder"}:
            continue
        if pattern.search(stripped):
            violations.append(label)

    return StaticAuditResult(
        passed=len(violations) == 0,
        violations=tuple(violations),
        token_count=token_count,
    )


def audit_comparator_config(config_path: Path) -> StaticAuditResult:
    """Verify `comparator.json` pins the 3 standard axioms and all 5 paranoid kernels."""
    data = json.loads(config_path.read_text(encoding="utf-8"))
    violations: list[str] = []

    if data.get("paranoid") is not True:
        violations.append("paranoid_mode_disabled")

    permitted = set(data.get("permitted_axioms", []))
    if permitted != set(PERMITTED_AXIOMS):
        violations.append(f"unexpected_permitted_axioms:{sorted(permitted)}")

    forbidden = set(data.get("forbidden_axioms", []))
    for required_ban in ("sorryAx", "Lean.trustCompiler", "Lean.ofReduceBool", "Lean.ofReduceNat"):
        if required_ban not in forbidden:
            violations.append(f"missing_forbidden_axiom:{required_ban}")

    kernels = tuple(data.get("kernels", []))
    if kernels != REQUIRED_KERNELS:
        violations.append(f"incomplete_kernels:{kernels}")

    return StaticAuditResult(
        passed=len(violations) == 0,
        violations=tuple(violations),
        token_count=len(kernels),
    )


def verify_lossless_rejection_sampling(
    p: np.ndarray,
    q: np.ndarray,
    atol: float | None = None,
) -> tuple[bool, float]:
    """Verify exact lossless speculative rejection sampling TV residual <= |V| * u_32."""
    p32 = np.asarray(p, dtype=np.float32)
    q32 = np.asarray(q, dtype=np.float32)
    if p32.shape != q32.shape or p32.ndim != 1:
        raise ValueError("p and q must be 1D probability vectors of equal shape")
    if np.any(q32 <= 0) or np.any(p32 < 0):
        raise ValueError("q must be strictly positive and p non-negative")

    p_norm = p32 / np.sum(p32, dtype=np.float64)
    q_norm = q32 / np.sum(q32, dtype=np.float64)
    h = np.minimum(1.0, p_norm / q_norm)
    reject_mass = max(0.0, 1.0 - float(np.sum(q_norm * h)))
    residual_raw = np.maximum(0.0, p_norm - q_norm)
    r = residual_raw / float(np.sum(residual_raw)) if reject_mass > 0 else np.zeros_like(p_norm)
    reconstructed = q_norm * h + reject_mass * r
    tv_distance = 0.5 * float(np.sum(np.abs(reconstructed - p_norm)))
    bound = (len(p32) * BINARY32_UNIT_ROUNDOFF) if atol is None else atol
    return tv_distance <= bound, tv_distance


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
    """Verify all 4 CommitEnvelope invariants in Binary32 plus the negative refutation canary."""
    violations: list[str] = []

    w32 = np.asarray(w_base, dtype=np.float32)
    d32 = np.asarray(delta_cand, dtype=np.float32)
    k32 = np.asarray(k_anchor, dtype=np.float32)
    canary32 = np.asarray(bad_canary_delta, dtype=np.float32)

    # 1. Spectral step cap & Lyapunov asymptotic ceiling
    spectral_norm = float(np.linalg.norm(d32.astype(np.float64), ord=2))
    if spectral_norm > cert.eta_spectral_max:
        violations.append(f"spectral_norm_exceeded:{spectral_norm:.6e}>{cert.eta_spectral_max:.6e}")

    if not (0.0 <= cert.gamma_decay < 1.0):
        violations.append("invalid_gamma_decay")
    else:
        asym_logit = cert.delta_reset + cert.eps_0 / (1.0 - cert.gamma_decay)
        asym_kl = 0.5 * (asym_logit**2)
        if asym_logit > 0.082 + 1e-12 or asym_kl > 0.003362 + 1e-12:
            violations.append(f"lyapunov_ceiling_exceeded:logit={asym_logit:.6f},kl={asym_kl:.6f}")

    # 2. IEEE Binary32 null-space non-interference
    y_base = (w32 @ k32).astype(np.float32)
    y_cand = ((w32 + d32).astype(np.float32) @ k32).astype(np.float32)
    frob_diff = float(np.linalg.norm((y_cand - y_base).astype(np.float64), ord="fro"))
    if math.isnan(frob_diff) or frob_diff > cert.eps_null_fp32_max:
        violations.append(f"fp32_null_space_overflow:{frob_diff:.6e}>{cert.eps_null_fp32_max:.6e}")

    # 3. Fast-path logit & quadratic KL budget
    kl_step = 0.5 * (max_logit_shift**2)
    if max_logit_shift < 0.0 or max_logit_shift > cert.eps_logit_inf_max:
        violations.append(f"logit_shift_out_of_bounds:{max_logit_shift}")
    if kl_step > cert.kl_step_budget_nats:
        violations.append(f"kl_step_budget_exceeded:{kl_step:.6e}>{cert.kl_step_budget_nats:.6e}")

    if p_target is not None and q_draft is not None:
        ok_tv, tv_val = verify_lossless_rejection_sampling(p_target, q_draft)
        if not ok_tv:
            violations.append(f"lossless_rejection_tv_exceeded:{tv_val:.6e}")

    # 4. Anti-vacuity negative refutation canary MUST fail SafeWeightCommit!
    y_canary = ((w32 + canary32).astype(np.float32) @ k32).astype(np.float32)
    canary_diff = float(np.linalg.norm((y_canary - y_base).astype(np.float64), ord="fro"))
    canary_spectral = float(np.linalg.norm(canary32.astype(np.float64), ord=2))
    if canary_diff <= cert.eps_null_fp32_max and canary_spectral <= cert.eta_spectral_max:
        violations.append("vacuous_envelope_failed_negative_canary")

    return StaticAuditResult(
        passed=len(violations) == 0,
        violations=tuple(violations),
        token_count=int(d32.size),
    )
