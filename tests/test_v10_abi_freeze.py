"""ABI & release-readiness freeze tests for Durer v1.0.0."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

import durer
from durer import _native
from durer.tasks import list_tasks

REPO_ROOT = Path(__file__).resolve().parents[1]

FROZEN_NATIVE_FUNCTIONS = (
    "blake3_hex",
    "sha256_hex",
    "hash_adapter_directory",
    "build_adapter_attestation_json",
    "verify_adapter_directory_receipt_json",
    "exact_mcnemar_pvalue",
    "paired_z_score",
    "paired_e_value_json",
    "sequential_e_process_json",
    "promotion_decision_from_jsonl_json",
    "promotion_decision_from_pairs_json",
    "power_report_json",
    "combine_multiseed_decisions_json",
    "ratify_harness_promotion",
    "ratify_meta_editor_ignition",
    "build_split_manifest_json",
    "assert_no_split_leakage_json",
    "audit_solution_source",
    "audit_comparator_config",
    "verify_lossless_rejection_sampling",
    "verify_commit_envelope_numerics",
    "evaluate_paranoid_replay_json",
    "verify_external_lean_attestation_json",
    "all_model_specs_json",
    "get_model_spec_json",
    "validate_apache2_license",
    "validate_evolve_blocks",
    "default_candidate_patches_json",
    "generate_html_report",
    "canonical_commit_message",
    "canonical_receipt_message",
    "verify_merkle_inclusion_proof",
    "resolve_cas_lora_receipt_json",
    "compute_shard_delta_raw",
    "apply_shard_delta_raw",
    "two_bucket_pack_sizes",
    "write_sparse_delta_bundle_json",
    "read_and_verify_sparse_delta_bundle_json",
    "evaluate_speculative_governor_json",
    "compute_off_policy_kl_mask_json",
    "compute_fisher_rao_igs_json",
    "evaluate_eap_ig_circuit_preservation_json",
    "rank_delta_crosscoder_latents_json",
    "evaluate_pvg_redteam_json",
    "verify_external_mech_attestation_json",
    "evaluate_sleep_trigger_json",
    "route_memory_payload_json",
    "compute_ipo_preference_loss_json",
    "azr_proposer_reward",
    "evaluate_frontier_stats_json",
    "mix_curriculum_provenance_json",
    "unix_rpc_call_json",
    "query_commitd_head_json",
    "commit_adapter_to_commitd_json",
    "select_checkpoint_json",
    "final_info_json",
    "generate_solution_lean",
    "evaluate_certificate_envelope_json",
    "is_loopback_host",
    "is_origin_allowed",
    "handle_mcp_jsonrpc_json",
    "export_portable_skill_md",
    "normalize_number",
    "extract_reference_answer",
    "extract_completion_answer",
    "is_gsm8k_correct",
)

FROZEN_NATIVE_CLASSES = (
    "PyAIDE85Bandit",
    "PyFailureMemoryGate",
    "PyGSMEArchive",
    "PyLoopLedger",
    "ZeroVarianceError",
)


def test_v10_version_parity_across_manifests_and_package() -> None:
    root_cargo = tomllib.loads((REPO_ROOT / "Cargo.toml").read_text(encoding="utf-8"))
    py_cargo = tomllib.loads(
        (REPO_ROOT / "daemon" / "durer-py" / "Cargo.toml").read_text(encoding="utf-8")
    )
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))

    ws_version = root_cargo["workspace"]["package"]["version"]
    assert ws_version == "1.0.0"
    assert py_cargo["package"]["version"] == ws_version
    assert pyproject["project"]["version"] == ws_version
    assert durer.__version__ == ws_version

    eps = pyproject["project"]["entry-points"]["vllm.general_plugins"]
    assert "durer_lora_receipt_resolver" in eps


def test_v10_native_and_task_abi_surface_is_complete() -> None:
    for fn_name in FROZEN_NATIVE_FUNCTIONS:
        assert callable(getattr(_native, fn_name)), f"Missing _native.{fn_name}"
    for cls_name in FROZEN_NATIVE_CLASSES:
        assert hasattr(_native, cls_name), f"Missing _native.{cls_name}"

    registered = set(list_tasks())
    assert {"gsm8k", "text2sql", "code_pytest", "arithmetic"}.issubset(registered)


def test_github_workflows_pin_sha_actions_and_slsa_provenance() -> None:
    uses_re = re.compile(r"^\s*-?\s*uses:\s*([^\s#]+)")
    pinned_re = re.compile(r"^[^@]+@[0-9a-f]{40}$")

    workflows = ("ci.yml", "lean.yml", "release.yml")
    for wf in workflows:
        text = (REPO_ROOT / ".github" / "workflows" / wf).read_text(encoding="utf-8")
        for line in text.splitlines():
            m = uses_re.match(line)
            if m:
                ref = m.group(1)
                assert pinned_re.match(ref), f"Unpinned GitHub Action in {wf}: {ref}"

    release_text = (REPO_ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    assert "actions/attest-build-provenance@" in release_text
