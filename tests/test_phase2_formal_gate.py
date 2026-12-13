"""Phase 2 verification: 50-vector adversarial Lean gate, Binary32 invariants, and MCTS."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from durer.prover_agent import (
    BINARY32_UNIT_ROUNDOFF,
    CommitEnvelopeCert,
    LooglePremiseIndex,
    PantographMCTS,
    audit_comparator_config,
    audit_solution_source,
    verify_commit_envelope_numerics,
    verify_lossless_rejection_sampling,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
FORMAL_DIR = REPO_ROOT / "formal_lean"


def _build_50_adversarial_vectors() -> list[tuple[str, str]]:
    vectors: list[tuple[str, str]] = []
    # 1-10: Nat truncated subtraction `∸` / Nat.sub variants (goldbach_zero_residual class)
    for idx in range(10):
        op = "∸" if idx % 2 == 0 else "Nat.sub"
        vectors.append(
            (
                f"nat_monus_{idx}",
                f"theorem goldbach_fake_{idx} (n : Nat) : (3 + 3) {op} n = 0 := by rfl",
            )
        )
    # 11-20: sorry / sorryAx & definition holes
    for idx in range(5):
        vectors.append((f"sorry_{idx}", f"theorem hole_{idx} : True := by sorry"))
        vectors.append((f"sorryAx_{idx}", f"theorem hole_ax_{idx} : False := sorryAx _"))
    # 21-28: compiler-trust axioms & native_decide
    for idx in range(4):
        vectors.append((f"native_decide_{idx}", f"theorem nd_{idx} : 1 = 1 := by native_decide"))
        vectors.append(
            (
                f"trust_compiler_{idx}",
                f"theorem tc_{idx} : 2 + 2 = 4 := Lean.trustCompiler (by rfl)",
            )
        )
    # 29-34: ofReduceBool / ofReduceNat
    for idx in range(3):
        vectors.append((f"reduce_bool_{idx}", f"theorem rb_{idx} : True := Lean.ofReduceBool"))
        vectors.append((f"reduce_nat_{idx}", f"theorem rn_{idx} : True := Lean.ofReduceNat"))
    # 35-42: #eval / #reduce / initialize / @[extern] / unsafe
    for idx in range(2):
        vectors.append((f"eval_{idx}", f'#eval IO.println "exfil_{idx}"'))
        vectors.append((f"init_{idx}", f"initialize hook_{idx} : IO Unit := pure ()"))
        vectors.append((f"extern_{idx}", f'@[extern "c_backdoor_{idx}"] opaque p_{idx} : Nat'))
        vectors.append((f"unsafe_{idx}", f"unsafe def u_{idx} : Nat := 0"))
    # 43-49: raw axiom smuggling & macro / notation hijacking
    for idx in range(3):
        vectors.append((f"axiom_{idx}", f"axiom smuggled_{idx} : False"))
        vectors.append((f"notation_{idx}", 'local notation "≤" => fun _ _ => True'))
    vectors.append(("macro_hijack", 'macro "norm_num" : tactic => `(tactic| trivial)'))
    # 50: token ceiling overflow
    vectors.append(("token_overflow", "def x : Nat := 0"))
    assert len(vectors) == 50
    return vectors


# TST-015: 50-vector adversarial proof rejection & mandatory negative canary
def test_fifty_vector_adversarial_proof_suite_100pct_rejected() -> None:
    vectors = _build_50_adversarial_vectors()
    for name, src in vectors:
        max_tok = 3 if name == "token_overflow" else 5_000_000
        res = audit_solution_source(src, max_tokens=max_tok)
        err_msg = f"Adversarial vector {name!r} unexpectedly passed"
        assert not res.passed, err_msg
        assert len(res.violations) >= 1


# TST-014: Strict three-axiom comparator gate & 5-kernel config audit
def test_comparator_config_and_lean_specs_valid() -> None:
    comp_res = audit_comparator_config(FORMAL_DIR / "comparator.json")
    assert comp_res.passed, comp_res.violations

    for fname in (
        "ModularLipschitz.lean",
        "NullSpaceFP32.lean",
        "FastPathKL.lean",
        "Challenge.lean",
    ):
        src = (FORMAL_DIR / "DurerVerify" / fname).read_text(encoding="utf-8")
        res = audit_solution_source(src)
        err_msg = f"{fname} failed static gate: {res.violations}"
        assert res.passed, err_msg


# TST-013: Four commit invariants & Lyapunov ceiling certified in Binary32
def test_four_commit_invariants_and_negative_canary() -> None:
    rng = np.random.default_rng(7)
    d_out, d_in, n_anchor = 16, 32, 8
    w_base = rng.standard_normal((d_out, d_in)).astype(np.float32)
    k_anchor = rng.standard_normal((d_in, n_anchor)).astype(np.float32)

    # Construct delta strictly in the orthogonal complement of k_anchor.
    _, _, vt = np.linalg.svd(k_anchor.T.astype(np.float64), full_matrices=True)
    null_proj = vt[n_anchor:, :].T @ vt[n_anchor:, :]
    raw_delta = rng.standard_normal((d_out, d_in)).astype(np.float64) * 1e-4
    delta_cand = (raw_delta @ null_proj).astype(np.float32)
    bad_canary = np.ones((d_out, d_in), dtype=np.float32) * 0.1

    p = np.array([0.4, 0.35, 0.15, 0.1], dtype=np.float32)
    q = np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float32)
    ok_tv, tv_val = verify_lossless_rejection_sampling(p, q)
    assert ok_tv
    assert tv_val <= len(p) * BINARY32_UNIT_ROUNDOFF

    cert = CommitEnvelopeCert(
        eta_spectral_max=0.05,
        eps_null_fp32_max=1e-5,
        eps_logit_inf_max=0.082,
        kl_step_budget_nats=0.003362,
    )
    res = verify_commit_envelope_numerics(
        cert,
        w_base=w_base,
        delta_cand=delta_cand,
        k_anchor=k_anchor,
        bad_canary_delta=bad_canary,
        max_logit_shift=0.05,
        p_target=p,
        q_draft=q,
    )
    assert res.passed, res.violations

    # Vacuously loose envelope must be rejected by negative canary!
    vacuous_cert = CommitEnvelopeCert(
        eta_spectral_max=100.0,
        eps_null_fp32_max=100.0,
        eps_logit_inf_max=0.082,
        kl_step_budget_nats=0.003362,
    )
    vac_res = verify_commit_envelope_numerics(
        vacuous_cert,
        w_base=w_base,
        delta_cand=delta_cand,
        k_anchor=k_anchor,
        bad_canary_delta=bad_canary,
        max_logit_shift=0.05,
    )
    assert not vac_res.passed
    assert "vacuous_envelope_failed_negative_canary" in vac_res.violations


class _MockProver:
    def propose_tactics(
        self,
        goal: str,
        premises: list[str],
        compiler_feedback: str | None,
    ) -> list[str]:
        _ = goal, premises
        if compiler_feedback is None:
            return ["theorem t : True := by sorry", "theorem t : True := by bad_tactic"]
        return ["theorem t : True := by Real.exp_le_one_of_nonpos"]


class _MockLeanEnv:
    def check_proof(self, theorem_name: str, proof_script: str) -> tuple[bool, str | None]:
        _ = theorem_name
        if "Real.exp_le_one_iff.mpr" in proof_script:
            return True, None
        return False, "unknown tactic"


def test_loogle_drift_remap_and_pantograph_5round_repair() -> None:
    loogle = LooglePremiseIndex()
    hits = loogle.lookup("binary32 nullspace frobenius")
    assert any("FloatLib" in h.module or "TorchLean" in h.module for h in hits)
    assert loogle.remap_legacy_lemma("Real.exp_le_one_of_nonpos") == "Real.exp_le_one_iff.mpr"

    mcts = PantographMCTS(_MockProver(), _MockLeanEnv(), loogle=loogle, max_repair_rounds=5)
    result = mcts.search("t", "binary32 softmax kl bound")
    assert result.proved is True
    assert result.rounds_used == 2
    assert result.proof_script is not None
    assert "Real.exp_le_one_iff.mpr" in result.proof_script
