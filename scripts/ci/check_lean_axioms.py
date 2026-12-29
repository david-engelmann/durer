#!/usr/bin/env python3
"""Verify `formal_lean` zero-sorry status, permitted axioms, and candidate Solution.lean build."""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from durer.prover_agent.static_gate import audit_comparator_config, audit_solution_source
from durer.train.certificate import generate_solution_lean

REPO_ROOT = Path(__file__).resolve().parents[2]
FORMAL_DIR = REPO_ROOT / "formal_lean"

THEOREMS = (
    "DurerVerify.ModularLipschitz.finite_step_le_asymptotic",
    "DurerVerify.ModularLipschitz.default_asymptotic_logit_bound",
    "DurerVerify.ModularLipschitz.default_asymptotic_kl_bound",
    "DurerVerify.NullSpaceFP32.unitRoundoff32_pos",
    "DurerVerify.NullSpaceFP32.fp32_within_null_eps",
    "DurerVerify.NullSpaceFP32.bf16_violates_null_eps",
    "DurerVerify.NullSpaceFP32.gammaFactor32_pos",
    "DurerVerify.FastPathKL.softmax_shift_monotone",
    "DurerVerify.FastPathKL.lossless_rejection_sampling_exact",
    "DurerVerify.Gate.reference_candidate_safe",
    "DurerVerify.Gate.reference_candidate_strict",
    "DurerVerify.Gate.specification_rejects_bad_canary",
    "DurerVerify.Gate.reference_measured_tv_safe",
    "DurerVerify.Gate.specification_rejects_bad_tv_canary",
    "DurerVerify.CoDeLoRA.pythagorean_orthogonal",
    "DurerVerify.CoDeLoRA.harmonic_weighted_step_le_max",
    "DurerVerify.CoDeLoRA.harmonic_accumulation_bounded",
    "DurerVerify.CoDeLoRA.unprojected_positive_overlap_exceeds_orthogonal",
    "DurerVerify.MuonOGD.dual_term_vanishes_on_orthogonal",
    "DurerVerify.MuonOGD.primal_dual_objective_invariance",
    "DurerVerify.MuonOGD.muon_ogd_weak_duality",
    "DurerVerify.MuonOGD.spectral_rms_step_pos",
    "DurerVerify.StiefelLanding.landing_fixed_point",
    "DurerVerify.StiefelLanding.landing_contraction_above_one",
    "DurerVerify.StiefelLanding.landing_contraction_below_one",
    "DurerVerify.StiefelLanding.landing_strictly_reduces_defect",
    "DurerVerify.PVGStackelberg.stackelberg_sound_complete_iff_equilibrium",
    "DurerVerify.PVGStackelberg.sneaky_exploit_refutes_soundness",
    "DurerVerify.PVGStackelberg.src_reward_sign_flip",
    "DurerVerify.MultiLayerLipschitz.residual_product_ge_one",
    "DurerVerify.MultiLayerLipschitz.residual_product_monotone",
    "DurerVerify.MultiLayerLipschitz.equal_models_never_promoted",
    "DurerVerify.MultiLayerLipschitz.retention_regression_blocks_promotion",
    "DurerVerify.TinyLoRASubspace.sumSq_nonneg",
    "DurerVerify.TinyLoRASubspace.tinylora_zero_v",
    "DurerVerify.TinyLoRASubspace.tinylora_scale",
    "DurerVerify.TinyLoRASubspace.tinylora_cauchy_schwarz",
    "DurerVerify.AnytimeEValue.bet_factor_nonneg",
    "DurerVerify.AnytimeEValue.single_step_supermartingale",
    "DurerVerify.AnytimeEValue.convex_mixture_evalue_le_one",
    "DurerVerify.AnytimeEValue.ville_markov_tail_bound",
    "DurerVerify.AnytimeEValue.eproduct_nonneg",
    "DurerVerify.OffPolicyMasking.batch_concurrency_shutoff",
    "DurerVerify.OffPolicyMasking.spec_draft_depth_le_three",
    "DurerVerify.OffPolicyMasking.clipped_is_ratio_bounded",
    "DurerVerify.OffPolicyMasking.off_policy_mask_zeros_stale",
    "DurerVerify.OffPolicyMasking.clipped_dapo_positive",
    "DurerVerify.MechanisticSafety.igs_nonneg",
    "DurerVerify.MechanisticSafety.igs_zero_delta",
    "DurerVerify.MechanisticSafety.igs_reparam_invariant",
    "DurerVerify.MechanisticSafety.delta_norm_in_unit_interval",
    "DurerVerify.MechanisticSafety.cpr_preservation_monotone",
    "DurerVerify.SleepConsolidation.sleep_reset_restores_cycle_budget",
    "DurerVerify.SleepConsolidation.ipo_loss_nonneg",
    "DurerVerify.SleepConsolidation.ipo_zero_at_optimal_margin",
    "DurerVerify.SleepConsolidation.episodic_never_baked_parametrically",
    "DurerVerify.SleepConsolidation.deflation_ratio_monotone",
    "DurerVerify.MultiRoundEnvelope.round_tv_le",
    "DurerVerify.MultiRoundEnvelope.sum_range_le",
    "DurerVerify.MultiRoundEnvelope.multi_round_tv_envelope",
    "DurerVerify.MultiRoundEnvelope.default_budget_rho",
    "DurerVerify.MultiRoundEnvelope.default_total_drift_cap",
    "DurerVerify.MultiRoundEnvelope.total_tv_le_measured_chain",
    "DurerVerify.MultiRoundEnvelope.measured_total_drift_cap",
    "DurerVerify.MultiRoundEnvelope.measured_three_round_cap",
    "DurerVerify.MultiRoundEnvelope.amendment_budget_exceeds_pinsker_cap",
)

SOLUTION_THEOREMS = (
    "DurerVerify.Solution.candidate_commit_safe",
    "DurerVerify.Solution.candidate_rejects_bad_canary",
)

_DEPENDS_RE = re.compile(r"^'([^']+)' depends on axioms:\s*\[([^\]]*)\]", re.MULTILINE)
_NO_AXIOMS_RE = re.compile(r"^'([^']+)' does not depend on any axioms\s*$", re.MULTILINE)


def _parse_axioms_output(stdout: str, expected: tuple[str, ...]) -> dict[str, list[str]]:
    found: dict[str, list[str]] = {}
    for m_no in _NO_AXIOMS_RE.finditer(stdout):
        found[m_no.group(1)] = []
    for m_dep in _DEPENDS_RE.finditer(stdout):
        axioms = [tok.strip() for tok in m_dep.group(2).split(",") if tok.strip()]
        found[m_dep.group(1)] = axioms

    missing = [thm for thm in expected if thm not in found]
    if missing:
        raise RuntimeError(f"Missing #print axioms output for theorems: {missing}\n{stdout}")
    return found


def _assert_axioms_allowed(
    axioms_by_thm: dict[str, list[str]],
    permitted: set[str],
    forbidden: set[str],
) -> None:
    for thm, axioms in axioms_by_thm.items():
        bad = [ax for ax in axioms if ax in forbidden or ax not in permitted]
        if bad:
            raise RuntimeError(f"Theorem {thm} uses disallowed axiom(s): {bad}")


def _check_solution_lean(
    sol_src: str,
    *,
    label: str,
    permitted: set[str],
    forbidden: set[str],
    theorems: tuple[str, ...] = SOLUTION_THEOREMS,
) -> dict[str, list[str]]:
    sol_audit = audit_solution_source(sol_src)
    if not sol_audit.passed:
        raise SystemExit(f"{label} failed static gate: {sol_audit.violations}")

    sol_check = sol_src + "\n" + "\n".join(f"#print axioms {thm}" for thm in theorems)
    with tempfile.NamedTemporaryFile(
        mode="w",
        suffix=".lean",
        dir=FORMAL_DIR,
        encoding="utf-8",
        delete=True,
    ) as tmp_sol:
        tmp_sol.write(sol_check + "\n")
        tmp_sol.flush()
        sol_proc = subprocess.run(
            ["lake", "env", "lean", tmp_sol.name],
            cwd=FORMAL_DIR,
            text=True,
            capture_output=True,
            check=False,
        )
    if sol_proc.returncode != 0 or "sorry" in sol_proc.stdout or "sorry" in sol_proc.stderr:
        print(sol_proc.stdout)
        print(sol_proc.stderr, file=sys.stderr)
        raise SystemExit(f"{label} failed Lean check (rc={sol_proc.returncode})")

    sol_parsed = _parse_axioms_output(sol_proc.stdout, theorems)
    _assert_axioms_allowed(sol_parsed, permitted, forbidden)
    return sol_parsed


def main() -> int:
    comp_path = FORMAL_DIR / "comparator.json"
    comp_audit = audit_comparator_config(comp_path)
    if not comp_audit.passed:
        raise SystemExit(f"comparator.json failed audit: {comp_audit.violations}")

    comp_cfg = json.loads(comp_path.read_text(encoding="utf-8"))
    permitted = set(comp_cfg["permitted_axioms"])
    forbidden = set(comp_cfg["forbidden_axioms"])

    for lean_file in sorted((FORMAL_DIR / "DurerVerify").glob("*.lean")):
        res = audit_solution_source(lean_file.read_text(encoding="utf-8"))
        if not res.passed:
            raise SystemExit(f"{lean_file.name} failed static gate: {res.violations}")

    check_body = "import DurerVerify\n\n" + "\n".join(f"#print axioms {thm}" for thm in THEOREMS)
    with tempfile.NamedTemporaryFile(
        mode="w",
        suffix=".lean",
        dir=FORMAL_DIR,
        encoding="utf-8",
        delete=True,
    ) as tmp:
        tmp.write(check_body + "\n")
        tmp.flush()
        proc = subprocess.run(
            ["lake", "env", "lean", tmp.name],
            cwd=FORMAL_DIR,
            text=True,
            capture_output=True,
            check=False,
        )
    if proc.returncode != 0 or "sorry" in proc.stdout or "sorry" in proc.stderr:
        print(proc.stdout)
        print(proc.stderr, file=sys.stderr)
        raise SystemExit(f"lake env lean failed on axiom check (rc={proc.returncode})")

    parsed = _parse_axioms_output(proc.stdout, THEOREMS)
    _assert_axioms_allowed(parsed, permitted, forbidden)

    # Also generate and kernel-check a live per-candidate Solution.lean.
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
    sol_parsed = _check_solution_lean(
        sol_src,
        label="synthetic Solution.lean",
        permitted=permitted,
        forbidden=forbidden,
    )

    tv_sol_src = generate_solution_lean(
        {
            "drift_envelope": "total_tv_le_measured_chain",
            "measured_spectral_bound": 0.01,
            "eta_spectral_max": 0.05,
            "null_space_residual": 0.0,
            "eps_null_max": 1e-5,
            "per_round_tv": 0.045,
            "per_round_tv_cap": 0.068,
            "tv_vs_base": 0.074,
            "total_drift_tv_cap": 0.205,
            "rounds_completed": 3,
            "n_anchors": 512,
            "adapter_blake3": "a" * 64,
            "eval_cone_blake3": "b" * 64,
        }
    )
    tv_sol_parsed = _check_solution_lean(
        tv_sol_src,
        label="measured-TV Solution.lean",
        permitted=permitted,
        forbidden=forbidden,
        theorems=(
            *SOLUTION_THEOREMS,
            "DurerVerify.Solution.candidate_chain_bounded",
        ),
    )

    artifacts_dir = REPO_ROOT / "docs" / "fleet" / "artifacts"
    # Pre-fix Dec 22 archive where spectral_pass is false (0.418 > 0.05); preserved honestly.
    excluded_solutions = {
        "docs/fleet/artifacts/campaign_2026-12-22_launch/final_exam_Solution.lean"
    }
    artifact_solutions: dict[str, dict[str, list[str]]] = {}
    if artifacts_dir.is_dir():
        for sol_path in sorted(artifacts_dir.rglob("*Solution.lean")):
            rel = sol_path.relative_to(REPO_ROOT).as_posix()
            if rel in excluded_solutions:
                continue
            artifact_solutions[rel] = _check_solution_lean(
                sol_path.read_text(encoding="utf-8"),
                label=rel,
                permitted=permitted,
                forbidden=forbidden,
            )
    if len(artifact_solutions) < 3:
        msg = f"Expected >= 3 archived Solution.lean certificates, got {len(artifact_solutions)}"
        raise SystemExit(msg)

    print(
        json.dumps(
            {
                "status": "LEAN_AXIOMS_OK",
                "permitted_axioms": sorted(permitted),
                "theorems": parsed,
                "solution_theorems": sol_parsed,
                "measured_tv_solution_theorems": tv_sol_parsed,
                "artifact_solutions": artifact_solutions,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
