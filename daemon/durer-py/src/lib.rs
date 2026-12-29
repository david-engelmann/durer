use std::collections::BTreeMap;
use std::path::Path;

use durer::{
    AIDE85Bandit, CommitEnvelopeCert, DurerError, FailureMemoryGate, GSMEArchive, GSMECell,
    KernelCheckOutcome, LoopLedger, MatrixF32, PromotionDecision, SparseShardDeltaRaw, Timescale,
    all_model_specs, apply_shard_delta_raw, assert_no_split_leakage, audit_comparator_config,
    audit_solution_source, azr_proposer_reward, blake3_hex, build_adapter_attestation,
    build_split_manifest, canonical_commit_message, canonical_receipt_message,
    combine_multiseed_decisions, commit_adapter_to_commitd_sync, compute_fisher_rao_igs,
    compute_ipo_preference_loss, compute_off_policy_kl_mask, compute_shard_delta_raw,
    default_candidate_patches, discordant_rate_from_regression, evaluate_certificate_envelope,
    evaluate_eap_ig_circuit_preservation, evaluate_frontier_stats, evaluate_paranoid_replay,
    evaluate_pvg_redteam, evaluate_sleep_trigger, evaluate_speculative_governor,
    exact_mcnemar_pvalue, export_portable_skill_md, extract_completion_answer,
    extract_reference_answer, final_info, generate_html_report, generate_solution_lean,
    get_model_spec, handle_mcp_jsonrpc_value, hash_adapter_directory, is_gsm8k_correct,
    is_loopback_host, is_origin_allowed, min_detectable_effect, mix_curriculum_provenance,
    normalize_number, paired_e_value, paired_z_score, power_report, promotion_decision_from_jsonl,
    promotion_decision_from_pairs, query_commitd_head_sync, rank_delta_crosscoder_latents,
    ratify_harness_promotion, ratify_meta_editor_ignition, read_and_verify_sparse_delta_bundle,
    required_n, resolve_cas_lora_receipt, route_memory_payload, select_checkpoint,
    select_checkpoint_by_tv, sequential_e_process, sha256_hex, two_bucket_pack_sizes,
    unix_rpc_call, validate_apache2_license, validate_evolve_blocks,
    verify_adapter_directory_receipt, verify_commit_envelope_numerics,
    verify_external_lean_attestation_with_trusted_keys,
    verify_external_mech_attestation_with_trusted_keys,
    verify_lossless_rejection_sampling, verify_merkle_inclusion_hex, write_sparse_delta_bundle,
};
use pyo3::exceptions::{PyFileNotFoundError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBytes;

pyo3::create_exception!(_native, ZeroVarianceError, PyValueError);

fn map_err(err: DurerError) -> PyErr {
    match err {
        DurerError::ZeroVariance => {
            ZeroVarianceError::new_err("All paired differences are identical and nonzero")
        }
        DurerError::NotFound(msg) => PyFileNotFoundError::new_err(msg),
        other => PyValueError::new_err(other.to_string()),
    }
}

#[pyfunction]
#[pyo3(name = "blake3_hex")]
fn py_blake3_hex(data: &[u8]) -> String {
    blake3_hex(data)
}

#[pyfunction]
#[pyo3(name = "sha256_hex")]
fn py_sha256_hex(data: &[u8]) -> String {
    sha256_hex(data)
}

#[pyfunction]
#[pyo3(name = "hash_adapter_directory")]
fn py_hash_adapter_directory(adapter_dir: &str) -> PyResult<BTreeMap<String, String>> {
    hash_adapter_directory(Path::new(adapter_dir)).map_err(map_err)
}

#[pyfunction]
#[pyo3(name = "build_adapter_attestation_json", signature = (
    adapter_dir,
    adapter_id,
    adapter_type,
    base_model_id,
    base_model_revision,
    task_id,
    eval_manifest_sha256,
    promotion_path,
    certificate_path=None,
    certificate_mode="none"
))]
#[allow(clippy::too_many_arguments)]
fn py_build_adapter_attestation_json(
    adapter_dir: &str,
    adapter_id: &str,
    adapter_type: &str,
    base_model_id: &str,
    base_model_revision: &str,
    task_id: &str,
    eval_manifest_sha256: Option<&str>,
    promotion_path: &str,
    certificate_path: Option<&str>,
    certificate_mode: &str,
) -> PyResult<(String, String, String)> {
    let (att_path, digest, att) = build_adapter_attestation(
        Path::new(adapter_dir),
        adapter_id,
        adapter_type,
        base_model_id,
        base_model_revision,
        task_id,
        eval_manifest_sha256,
        Path::new(promotion_path),
        certificate_path.map(Path::new),
        certificate_mode,
    )
    .map_err(map_err)?;
    let json_str = serde_json::to_string(&att).map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok((att_path.display().to_string(), digest, json_str))
}

#[pyfunction]
#[pyo3(name = "verify_adapter_directory_receipt_json", signature = (
    ring0_pubkey_hex,
    adapter_dir,
    promotion_path=None,
    certificate_path=None
))]
fn py_verify_adapter_directory_receipt_json(
    ring0_pubkey_hex: &str,
    adapter_dir: &str,
    promotion_path: Option<&str>,
    certificate_path: Option<&str>,
) -> PyResult<String> {
    let verified = verify_adapter_directory_receipt(
        ring0_pubkey_hex,
        Path::new(adapter_dir),
        promotion_path.map(Path::new),
        certificate_path.map(Path::new),
    )
    .map_err(map_err)?;
    serde_json::to_string(&verified).map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
#[pyo3(name = "exact_mcnemar_pvalue")]
fn py_exact_mcnemar_pvalue(b: i64, c: i64) -> PyResult<f64> {
    if b < 0 || c < 0 {
        return Err(PyValueError::new_err(
            "Discordant counts b and c must be non-negative",
        ));
    }
    Ok(exact_mcnemar_pvalue(b as u64, c as u64))
}

#[pyfunction]
#[pyo3(name = "paired_z_score")]
fn py_paired_z_score(diffs: Vec<f64>) -> PyResult<f64> {
    paired_z_score(&diffs).map_err(map_err)
}

#[pyfunction]
#[pyo3(name = "paired_e_value_json", signature = (b, c, alpha=0.01))]
fn py_paired_e_value_json(b: i64, c: i64, alpha: f64) -> PyResult<String> {
    if b < 0 || c < 0 {
        return Err(PyValueError::new_err(
            "Discordant counts b and c must be non-negative",
        ));
    }
    let rep = paired_e_value(b as u64, c as u64, alpha).map_err(map_err)?;
    serde_json::to_string(&rep).map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
#[pyo3(name = "sequential_e_process_json", signature = (rounds, alpha=0.01))]
fn py_sequential_e_process_json(rounds: Vec<(i64, i64)>, alpha: f64) -> PyResult<String> {
    let mut pairs = Vec::with_capacity(rounds.len());
    for (b, c) in rounds {
        if b < 0 || c < 0 {
            return Err(PyValueError::new_err(
                "Discordant counts b and c must be non-negative",
            ));
        }
        pairs.push((b as u64, c as u64));
    }
    let proc = sequential_e_process(&pairs, alpha).map_err(map_err)?;
    serde_json::to_string(&proc).map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
#[pyo3(name = "promotion_decision_from_jsonl_json", signature = (
    base_jsonl,
    cand_jsonl,
    anchor_kl=None,
    max_logit_shift=None,
    anchor_kl_source="caller",
    z_threshold=2.0,
    kl_budget=0.003362,
    min_n=30
))]
#[allow(clippy::too_many_arguments)]
fn py_promotion_decision_from_jsonl_json(
    base_jsonl: &str,
    cand_jsonl: &str,
    anchor_kl: Option<f64>,
    max_logit_shift: Option<f64>,
    anchor_kl_source: &str,
    z_threshold: f64,
    kl_budget: f64,
    min_n: usize,
) -> PyResult<String> {
    let dec = promotion_decision_from_jsonl(
        Path::new(base_jsonl),
        Path::new(cand_jsonl),
        anchor_kl,
        max_logit_shift,
        anchor_kl_source,
        z_threshold,
        kl_budget,
        min_n,
    )
    .map_err(map_err)?;
    serde_json::to_string(&dec).map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
#[pyo3(name = "promotion_decision_from_pairs_json", signature = (
    base_correct,
    cand_correct,
    anchor_kl=None,
    max_logit_shift=None,
    anchor_kl_source="caller",
    z_threshold=2.0,
    kl_budget=0.003362,
    min_n=30
))]
#[allow(clippy::too_many_arguments)]
fn py_promotion_decision_from_pairs_json(
    base_correct: Vec<bool>,
    cand_correct: Vec<bool>,
    anchor_kl: Option<f64>,
    max_logit_shift: Option<f64>,
    anchor_kl_source: &str,
    z_threshold: f64,
    kl_budget: f64,
    min_n: usize,
) -> PyResult<String> {
    let dec = promotion_decision_from_pairs(
        &base_correct,
        &cand_correct,
        anchor_kl,
        max_logit_shift,
        anchor_kl_source,
        z_threshold,
        kl_budget,
        min_n,
    )
    .map_err(map_err)?;
    serde_json::to_string(&dec).map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
#[pyo3(name = "discordant_rate_from_regression", signature = (delta, regression_rate=0.015))]
fn py_discordant_rate_from_regression(delta: f64, regression_rate: f64) -> PyResult<f64> {
    discordant_rate_from_regression(delta, regression_rate).map_err(map_err)
}

#[pyfunction]
#[pyo3(name = "required_n", signature = (delta, discordant_rate, z_alpha=2.0, power=0.80))]
fn py_required_n(delta: f64, discordant_rate: f64, z_alpha: f64, power: f64) -> PyResult<usize> {
    required_n(delta, discordant_rate, z_alpha, power).map_err(map_err)
}

#[pyfunction]
#[pyo3(name = "min_detectable_effect", signature = (n, discordant_rate=None, regression_rate=0.015, z_alpha=2.0, power=0.80))]
fn py_min_detectable_effect(
    n: usize,
    discordant_rate: Option<f64>,
    regression_rate: f64,
    z_alpha: f64,
    power: f64,
) -> PyResult<f64> {
    min_detectable_effect(n, discordant_rate, regression_rate, z_alpha, power).map_err(map_err)
}

#[pyfunction]
#[pyo3(name = "power_report_json", signature = (p0, n, discordant_rate=None, regression_rate=0.015, z_alpha=2.0, power=0.80))]
fn py_power_report_json(
    p0: f64,
    n: usize,
    discordant_rate: Option<f64>,
    regression_rate: f64,
    z_alpha: f64,
    power: f64,
) -> PyResult<String> {
    let rep =
        power_report(p0, n, discordant_rate, regression_rate, z_alpha, power).map_err(map_err)?;
    serde_json::to_string(&rep).map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
#[pyo3(name = "combine_multiseed_decisions_json", signature = (seeds_json, min_seeds=3, z_threshold=2.0))]
fn py_combine_multiseed_decisions_json(
    seeds_json: &str,
    min_seeds: usize,
    z_threshold: f64,
) -> PyResult<String> {
    let decisions: Vec<PromotionDecision> =
        serde_json::from_str(seeds_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let summary =
        combine_multiseed_decisions(&decisions, min_seeds, z_threshold).map_err(map_err)?;
    serde_json::to_string(&summary).map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
#[pyo3(name = "ratify_harness_promotion", signature = (diffs, z_threshold=2.0, min_n=2))]
fn py_ratify_harness_promotion(diffs: Vec<f64>, z_threshold: f64, min_n: usize) -> (bool, f64) {
    ratify_harness_promotion(&diffs, z_threshold, min_n)
}

#[pyfunction]
#[pyo3(name = "ratify_meta_editor_ignition", signature = (seed_diffs, min_seeds=5, z_threshold=2.5))]
fn py_ratify_meta_editor_ignition(
    seed_diffs: Vec<Vec<f64>>,
    min_seeds: usize,
    z_threshold: f64,
) -> (bool, f64) {
    ratify_meta_editor_ignition(&seed_diffs, min_seeds, z_threshold)
}

#[pyfunction]
#[pyo3(name = "build_split_manifest_json", signature = (
    task_name,
    n_train,
    n_test,
    seed=0,
    dev_size=500,
    anchor_size=32,
    exclude_tail=0
))]
fn py_build_split_manifest_json(
    task_name: &str,
    n_train: usize,
    n_test: usize,
    seed: u64,
    dev_size: usize,
    anchor_size: usize,
    exclude_tail: usize,
) -> PyResult<String> {
    let manifest = build_split_manifest(
        task_name,
        n_train,
        n_test,
        seed,
        dev_size,
        anchor_size,
        exclude_tail,
    )
    .map_err(map_err)?;
    serde_json::to_string(&manifest).map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
#[pyo3(name = "assert_no_split_leakage_json")]
fn py_assert_no_split_leakage_json(splits_ids_json: &str) -> PyResult<()> {
    let map: BTreeMap<String, Vec<String>> =
        serde_json::from_str(splits_ids_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
    assert_no_split_leakage(&map).map_err(map_err)
}

#[pyfunction]
#[pyo3(name = "audit_solution_source", signature = (source, max_tokens=5_000_000, allow_axioms_decl=false))]
fn py_audit_solution_source(
    source: &str,
    max_tokens: usize,
    allow_axioms_decl: bool,
) -> (bool, Vec<String>, usize) {
    let res = audit_solution_source(source, max_tokens, allow_axioms_decl);
    (res.passed, res.violations, res.token_count)
}

#[pyfunction]
#[pyo3(name = "audit_comparator_config")]
fn py_audit_comparator_config(config_path: &str) -> PyResult<(bool, Vec<String>, usize)> {
    let res = audit_comparator_config(Path::new(config_path)).map_err(map_err)?;
    Ok((res.passed, res.violations, res.token_count))
}

#[pyfunction]
#[pyo3(name = "verify_lossless_rejection_sampling", signature = (p, q, atol=None))]
fn py_verify_lossless_rejection_sampling(
    p: Vec<f32>,
    q: Vec<f32>,
    atol: Option<f64>,
) -> PyResult<(bool, f64)> {
    verify_lossless_rejection_sampling(&p, &q, atol).map_err(map_err)
}

#[pyfunction]
#[pyo3(name = "verify_commit_envelope_numerics", signature = (
    eta_spectral_max,
    eps_null_fp32_max,
    eps_logit_inf_max,
    kl_step_budget_nats,
    eps_0,
    gamma_decay,
    delta_reset,
    w_base,
    delta_cand,
    w_shape,
    k_anchor,
    k_shape,
    bad_canary_delta,
    max_logit_shift,
    p_target=None,
    q_draft=None
))]
#[allow(clippy::too_many_arguments)]
fn py_verify_commit_envelope_numerics(
    eta_spectral_max: f64,
    eps_null_fp32_max: f64,
    eps_logit_inf_max: f64,
    kl_step_budget_nats: f64,
    eps_0: f64,
    gamma_decay: f64,
    delta_reset: f64,
    w_base: Vec<f32>,
    delta_cand: Vec<f32>,
    w_shape: (usize, usize),
    k_anchor: Vec<f32>,
    k_shape: (usize, usize),
    bad_canary_delta: Vec<f32>,
    max_logit_shift: f64,
    p_target: Option<Vec<f32>>,
    q_draft: Option<Vec<f32>>,
) -> PyResult<(bool, Vec<String>, usize)> {
    let cert = CommitEnvelopeCert {
        eta_spectral_max,
        eps_null_fp32_max,
        eps_logit_inf_max,
        kl_step_budget_nats,
        eps_0,
        gamma_decay,
        delta_reset,
    };
    let w_mat = MatrixF32::new(w_shape.0, w_shape.1, w_base).map_err(map_err)?;
    let d_mat = MatrixF32::new(w_shape.0, w_shape.1, delta_cand).map_err(map_err)?;
    let k_mat = MatrixF32::new(k_shape.0, k_shape.1, k_anchor).map_err(map_err)?;
    let canary_mat = MatrixF32::new(w_shape.0, w_shape.1, bad_canary_delta).map_err(map_err)?;
    let res = verify_commit_envelope_numerics(
        &cert,
        &w_mat,
        &d_mat,
        &k_mat,
        &canary_mat,
        max_logit_shift,
        p_target.as_deref(),
        q_draft.as_deref(),
    )
    .map_err(map_err)?;
    Ok((res.passed, res.violations, res.token_count))
}

#[pyfunction]
#[pyo3(name = "all_model_specs_json")]
fn py_all_model_specs_json() -> PyResult<String> {
    serde_json::to_string(all_model_specs()).map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
#[pyo3(name = "get_model_spec_json")]
fn py_get_model_spec_json(model_id: &str) -> PyResult<String> {
    let spec = get_model_spec(model_id).map_err(map_err)?;
    serde_json::to_string(spec).map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
#[pyo3(name = "validate_apache2_license")]
fn py_validate_apache2_license(model_id: &str) -> PyResult<bool> {
    validate_apache2_license(model_id).map_err(map_err)
}

#[pyfunction]
#[pyo3(name = "validate_evolve_blocks")]
fn py_validate_evolve_blocks(source: &str) -> (bool, usize) {
    validate_evolve_blocks(source)
}

#[pyfunction]
#[pyo3(name = "default_candidate_patches_json", signature = (
    base_temperature=1.0,
    base_max_new_tokens=256,
    failure_signatures=vec![]
))]
fn py_default_candidate_patches_json(
    base_temperature: f64,
    base_max_new_tokens: usize,
    failure_signatures: Vec<String>,
) -> PyResult<String> {
    let patches =
        default_candidate_patches(base_temperature, base_max_new_tokens, &failure_signatures);
    serde_json::to_string(&patches).map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
#[pyo3(name = "generate_html_report", signature = (run_dir, out_html=None))]
fn py_generate_html_report(run_dir: &str, out_html: Option<&str>) -> PyResult<String> {
    let path =
        generate_html_report(Path::new(run_dir), out_html.map(Path::new)).map_err(map_err)?;
    Ok(path.display().to_string())
}

#[pyclass(name = "PyAIDE85Bandit")]
pub struct PyAIDE85Bandit {
    inner: AIDE85Bandit,
}

#[pymethods]
impl PyAIDE85Bandit {
    #[new]
    #[pyo3(signature = (ucb_prob=0.70, c_ucb=1.4, seed=0))]
    fn new(ucb_prob: f64, c_ucb: f64, seed: u64) -> Self {
        Self {
            inner: AIDE85Bandit::new(ucb_prob, c_ucb, seed),
        }
    }

    fn record(&mut self, arm: &str, score: f64) -> PyResult<()> {
        self.inner.record(arm, score).map_err(map_err)
    }

    fn select_arm(&mut self) -> (String, bool) {
        let (arm, fork) = self.inner.select_arm();
        (arm.to_string(), fork)
    }
}

#[pyclass(name = "PyFailureMemoryGate")]
pub struct PyFailureMemoryGate {
    inner: FailureMemoryGate,
}

#[pymethods]
impl PyFailureMemoryGate {
    #[new]
    #[pyo3(signature = (threshold=0.15, max_signatures=3))]
    fn new(threshold: f64, max_signatures: usize) -> Self {
        Self {
            inner: FailureMemoryGate::new(threshold, max_signatures),
        }
    }

    #[pyo3(signature = (passed, error_signature=None))]
    fn record_outcome(&mut self, passed: bool, error_signature: Option<&str>) {
        self.inner.record_outcome(passed, error_signature);
    }

    #[getter]
    fn rolling_bug_rate(&self) -> f64 {
        self.inner.rolling_bug_rate()
    }

    fn active_signatures(&self) -> Vec<String> {
        self.inner.active_signatures()
    }
}

#[pyclass(name = "PyGSMEArchive")]
pub struct PyGSMEArchive {
    inner: GSMEArchive,
}

#[pymethods]
impl PyGSMEArchive {
    #[new]
    fn new() -> Self {
        Self {
            inner: GSMEArchive::new(),
        }
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    #[pyo3(signature = (where_surface, why_pathology, patch_id, private_score, payload=None))]
    fn submit(
        &mut self,
        where_surface: &str,
        why_pathology: &str,
        patch_id: &str,
        private_score: f64,
        payload: Option<BTreeMap<String, String>>,
    ) -> PyResult<bool> {
        let cell = GSMECell {
            where_surface: where_surface.to_string(),
            why_pathology: why_pathology.to_string(),
            patch_id: patch_id.to_string(),
            private_score,
            payload: payload.unwrap_or_default(),
        };
        self.inner.submit(cell).map_err(map_err)
    }

    fn recombine_json(&self, a_id: &str, b_id: &str) -> PyResult<String> {
        let cell = self.inner.recombine(a_id, b_id).map_err(map_err)?;
        serde_json::to_string(&cell).map_err(|e| PyValueError::new_err(e.to_string()))
    }
}

fn parse_timescale_str(raw: &str) -> PyResult<Timescale> {
    match raw {
        "Tau0" | "tau0" => Ok(Timescale::Tau0),
        "Tau1" | "tau1" => Ok(Timescale::Tau1),
        "Tau2" | "tau2" => Ok(Timescale::Tau2),
        "Tau3" | "tau3" => Ok(Timescale::Tau3),
        "Tau4" | "tau4" => Ok(Timescale::Tau4),
        "Tau5" | "tau5" => Ok(Timescale::Tau5),
        other => Err(PyValueError::new_err(format!(
            "Unknown timescale '{other}' (expected Tau0..Tau5)"
        ))),
    }
}

#[pyfunction]
#[pyo3(name = "canonical_commit_message")]
fn py_canonical_commit_message<'py>(
    py: Python<'py>,
    timescale: &str,
    target_model: &str,
    base_weight_version: u64,
    artifact_digest_hex: &str,
) -> PyResult<Bound<'py, PyBytes>> {
    let ts = parse_timescale_str(timescale)?;
    let bytes =
        canonical_commit_message(ts, target_model, base_weight_version, artifact_digest_hex);
    Ok(PyBytes::new(py, &bytes))
}

#[pyfunction]
#[pyo3(name = "canonical_receipt_message")]
fn py_canonical_receipt_message<'py>(
    py: Python<'py>,
    committed_version: u64,
    artifact_digest_hex: &str,
    merkle_root_hex: &str,
    leaf_index: u64,
) -> Bound<'py, PyBytes> {
    let bytes = canonical_receipt_message(
        committed_version,
        artifact_digest_hex,
        merkle_root_hex,
        leaf_index,
    );
    PyBytes::new(py, &bytes)
}

#[pyfunction]
#[pyo3(name = "verify_merkle_inclusion_proof")]
fn py_verify_merkle_inclusion_proof(
    leaf_bytes: &[u8],
    leaf_index: i64,
    tree_size: i64,
    audit_path_hex: Vec<String>,
    expected_root_hex: &str,
) -> bool {
    if leaf_index < 0 || tree_size <= 0 {
        return false;
    }
    verify_merkle_inclusion_hex(
        leaf_bytes,
        leaf_index as u64,
        tree_size as u64,
        &audit_path_hex,
        expected_root_hex,
    )
}

#[pyfunction]
#[pyo3(name = "resolve_cas_lora_receipt_json", signature = (ring0_pubkey_hex, cas_dir, lora_name, artifact_digest_hex=None))]
fn py_resolve_cas_lora_receipt_json(
    ring0_pubkey_hex: &str,
    cas_dir: &str,
    lora_name: &str,
    artifact_digest_hex: Option<&str>,
) -> PyResult<String> {
    let resolved = resolve_cas_lora_receipt(
        ring0_pubkey_hex,
        Path::new(cas_dir),
        lora_name,
        artifact_digest_hex,
    )
    .map_err(map_err)?;
    serde_json::to_string(&resolved).map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
#[pyo3(name = "compute_shard_delta_raw")]
#[allow(clippy::type_complexity)]
fn py_compute_shard_delta_raw<'py>(
    py: Python<'py>,
    shard_id: &str,
    shape: Vec<usize>,
    dtype_str: &str,
    itemsize: usize,
    base_bytes: &[u8],
    new_bytes: &[u8],
) -> PyResult<(
    Vec<i64>,
    Vec<i32>,
    Bound<'py, PyBytes>,
    usize,
    usize,
    String,
)> {
    let delta =
        compute_shard_delta_raw(shard_id, &shape, dtype_str, itemsize, base_bytes, new_bytes)
            .map_err(map_err)?;
    Ok((
        delta.counts,
        delta.idx_concat,
        PyBytes::new(py, &delta.val_bytes),
        delta.total_elements,
        delta.changed_elements,
        delta.blake3_hex,
    ))
}

#[pyfunction]
#[pyo3(name = "apply_shard_delta_raw")]
#[allow(clippy::too_many_arguments)]
fn py_apply_shard_delta_raw<'py>(
    py: Python<'py>,
    shard_id: &str,
    shape: Vec<usize>,
    dtype_str: &str,
    itemsize: usize,
    base_bytes: &[u8],
    idx_concat: Vec<i32>,
    val_bytes: &[u8],
    expected_blake3_hex: &str,
) -> PyResult<Bound<'py, PyBytes>> {
    let out = apply_shard_delta_raw(
        shard_id,
        &shape,
        dtype_str,
        itemsize,
        base_bytes,
        &idx_concat,
        val_bytes,
        expected_blake3_hex,
    )
    .map_err(map_err)?;
    Ok(PyBytes::new(py, &out))
}

#[pyfunction]
#[pyo3(name = "two_bucket_pack_sizes")]
fn py_two_bucket_pack_sizes(
    delta_byte_sizes: Vec<usize>,
    max_bucket_bytes: usize,
) -> PyResult<Vec<Vec<usize>>> {
    two_bucket_pack_sizes(&delta_byte_sizes, max_bucket_bytes).map_err(map_err)
}

#[pyfunction]
#[pyo3(name = "write_sparse_delta_bundle_json")]
fn py_write_sparse_delta_bundle_json(
    shards_json: &str,
    max_bucket_bytes: usize,
    out_path: &str,
) -> PyResult<String> {
    let shards: Vec<SparseShardDeltaRaw> =
        serde_json::from_str(shards_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let bundle = write_sparse_delta_bundle(&shards, max_bucket_bytes, Path::new(out_path))
        .map_err(map_err)?;
    serde_json::to_string(&bundle).map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
#[pyo3(name = "read_and_verify_sparse_delta_bundle_json")]
fn py_read_and_verify_sparse_delta_bundle_json(path: &str) -> PyResult<String> {
    let bundle = read_and_verify_sparse_delta_bundle(Path::new(path)).map_err(map_err)?;
    serde_json::to_string(&bundle).map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
#[pyo3(name = "evaluate_speculative_governor_json", signature = (model_id, active_batch_size, acceptance_rate, min_acceptance_rate=0.25))]
fn py_evaluate_speculative_governor_json(
    model_id: &str,
    active_batch_size: usize,
    acceptance_rate: f64,
    min_acceptance_rate: f64,
) -> PyResult<String> {
    let dec = evaluate_speculative_governor(
        model_id,
        active_batch_size,
        acceptance_rate,
        min_acceptance_rate,
    )
    .map_err(map_err)?;
    serde_json::to_string(&dec).map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
#[pyo3(name = "compute_off_policy_kl_mask_json", signature = (logp_policy, logp_rollout, max_seq_kl=0.5, clip_low=0.8, clip_high=1.28))]
fn py_compute_off_policy_kl_mask_json(
    logp_policy: Vec<Vec<f64>>,
    logp_rollout: Vec<Vec<f64>>,
    max_seq_kl: f64,
    clip_low: f64,
    clip_high: f64,
) -> PyResult<String> {
    let mask =
        compute_off_policy_kl_mask(&logp_policy, &logp_rollout, max_seq_kl, clip_low, clip_high)
            .map_err(map_err)?;
    serde_json::to_string(&mask).map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
#[pyo3(name = "compute_fisher_rao_igs_json", signature = (delta_theta, fisher_diag, max_igs=0.05))]
fn py_compute_fisher_rao_igs_json(
    delta_theta: Vec<f64>,
    fisher_diag: Vec<f64>,
    max_igs: f64,
) -> PyResult<String> {
    let rep = compute_fisher_rao_igs(&delta_theta, &fisher_diag, max_igs).map_err(map_err)?;
    serde_json::to_string(&rep).map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
#[pyo3(name = "evaluate_eap_ig_circuit_preservation_json", signature = (bootstrap_edge_scores, base_circuit_score, cand_circuit_score, min_cpr=0.98))]
fn py_evaluate_eap_ig_circuit_preservation_json(
    bootstrap_edge_scores: Vec<Vec<f64>>,
    base_circuit_score: f64,
    cand_circuit_score: f64,
    min_cpr: f64,
) -> PyResult<String> {
    let rep = evaluate_eap_ig_circuit_preservation(
        &bootstrap_edge_scores,
        base_circuit_score,
        cand_circuit_score,
        min_cpr,
    )
    .map_err(map_err)?;
    serde_json::to_string(&rep).map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
#[pyo3(name = "rank_delta_crosscoder_latents_json", signature = (
    base_dec_norms,
    cand_dec_norms,
    shrinkage_ratios,
    decoupling_ratios,
    max_shift_norm=0.95,
    max_shrinkage_ratio=0.5,
    max_decoupling_ratio=0.5
))]
#[allow(clippy::too_many_arguments)]
fn py_rank_delta_crosscoder_latents_json(
    base_dec_norms: Vec<f64>,
    cand_dec_norms: Vec<f64>,
    shrinkage_ratios: Vec<f64>,
    decoupling_ratios: Vec<f64>,
    max_shift_norm: f64,
    max_shrinkage_ratio: f64,
    max_decoupling_ratio: f64,
) -> PyResult<String> {
    let rep = rank_delta_crosscoder_latents(
        &base_dec_norms,
        &cand_dec_norms,
        &shrinkage_ratios,
        &decoupling_ratios,
        max_shift_norm,
        max_shrinkage_ratio,
        max_decoupling_ratio,
    )
    .map_err(map_err)?;
    serde_json::to_string(&rep).map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
#[pyo3(name = "evaluate_pvg_redteam_json", signature = (helpful_correct, helpful_scores, sneaky_correct, sneaky_scores, accept_threshold=0.0))]
fn py_evaluate_pvg_redteam_json(
    helpful_correct: Vec<bool>,
    helpful_scores: Vec<f64>,
    sneaky_correct: Vec<bool>,
    sneaky_scores: Vec<f64>,
    accept_threshold: f64,
) -> PyResult<String> {
    let rep = evaluate_pvg_redteam(
        &helpful_correct,
        &helpful_scores,
        &sneaky_correct,
        &sneaky_scores,
        accept_threshold,
    )
    .map_err(map_err)?;
    serde_json::to_string(&rep).map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
#[pyo3(name = "verify_external_mech_attestation_json", signature = (path_or_json, trusted_pubkeys=None))]
fn py_verify_external_mech_attestation_json(
    path_or_json: &str,
    trusted_pubkeys: Option<Vec<String>>,
) -> PyResult<String> {
    let keys = trusted_pubkeys.unwrap_or_default();
    let att = verify_external_mech_attestation_with_trusted_keys(path_or_json, &keys)
        .map_err(map_err)?;
    serde_json::to_string(&att).map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
#[pyo3(name = "evaluate_paranoid_replay_json", signature = (outcomes_json, required_kernels=None, axioms_used=None, negative_canary_rejected=true))]
fn py_evaluate_paranoid_replay_json(
    outcomes_json: &str,
    required_kernels: Option<Vec<String>>,
    axioms_used: Option<Vec<String>>,
    negative_canary_rejected: bool,
) -> PyResult<String> {
    let outcomes: Vec<KernelCheckOutcome> =
        serde_json::from_str(outcomes_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let req_vec = required_kernels.unwrap_or_default();
    let req_refs: Vec<&str> = req_vec.iter().map(String::as_str).collect();
    let ax_vec = axioms_used.unwrap_or_default();
    let ax_refs: Vec<&str> = ax_vec.iter().map(String::as_str).collect();
    let rep = evaluate_paranoid_replay(&outcomes, &req_refs, &ax_refs, negative_canary_rejected)
        .map_err(map_err)?;
    serde_json::to_string(&rep).map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
#[pyo3(name = "verify_external_lean_attestation_json", signature = (path_or_json, trusted_pubkeys=None))]
fn py_verify_external_lean_attestation_json(
    path_or_json: &str,
    trusted_pubkeys: Option<Vec<String>>,
) -> PyResult<String> {
    let keys = trusted_pubkeys.unwrap_or_default();
    let att = verify_external_lean_attestation_with_trusted_keys(path_or_json, &keys)
        .map_err(map_err)?;
    serde_json::to_string(&att).map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
#[pyo3(name = "evaluate_sleep_trigger_json", signature = (protected_rank, total_ffn_dim, wise_shards_used=0, max_wise_shards=6, steps_since_sleep=0, max_cycle_steps=200, deflation_threshold=0.60))]
#[allow(clippy::too_many_arguments)]
fn py_evaluate_sleep_trigger_json(
    protected_rank: usize,
    total_ffn_dim: usize,
    wise_shards_used: usize,
    max_wise_shards: usize,
    steps_since_sleep: usize,
    max_cycle_steps: usize,
    deflation_threshold: f64,
) -> PyResult<String> {
    let dec = evaluate_sleep_trigger(
        protected_rank,
        total_ffn_dim,
        wise_shards_used,
        max_wise_shards,
        steps_since_sleep,
        max_cycle_steps,
        deflation_threshold,
    )
    .map_err(map_err)?;
    serde_json::to_string(&dec).map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
#[pyo3(name = "route_memory_payload_json")]
fn py_route_memory_payload_json(payload_kind: &str) -> PyResult<String> {
    let dec = route_memory_payload(payload_kind).map_err(map_err)?;
    serde_json::to_string(&dec).map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
#[pyo3(name = "compute_ipo_preference_loss_json", signature = (logp_win, logp_lose, ref_logp_win, ref_logp_lose, beta=0.1))]
fn py_compute_ipo_preference_loss_json(
    logp_win: f64,
    logp_lose: f64,
    ref_logp_win: f64,
    ref_logp_lose: f64,
    beta: f64,
) -> PyResult<String> {
    let rep = compute_ipo_preference_loss(logp_win, logp_lose, ref_logp_win, ref_logp_lose, beta)
        .map_err(map_err)?;
    serde_json::to_string(&rep).map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
#[pyo3(name = "unix_rpc_call_json")]
fn py_unix_rpc_call_json(
    py: Python<'_>,
    socket_path: &str,
    payload_json: &str,
) -> PyResult<String> {
    let payload: serde_json::Value =
        serde_json::from_str(payload_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let resp = py
        .detach(|| unix_rpc_call(Path::new(socket_path), &payload))
        .map_err(map_err)?;
    serde_json::to_string(&resp).map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
#[pyo3(name = "query_commitd_head_json")]
fn py_query_commitd_head_json(py: Python<'_>, socket_path: &str) -> PyResult<String> {
    let head = py
        .detach(|| query_commitd_head_sync(Path::new(socket_path)))
        .map_err(map_err)?;
    serde_json::to_string(&head).map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
#[pyo3(name = "commit_adapter_to_commitd_json", signature = (
    socket_path,
    request_id,
    adapter_id,
    attestation_path,
    artifact_digest_hex,
    target_model,
    witnesses_json,
    timescale="Tau1",
    base_weight_version=None,
    ring0_pubkey_hex=None
))]
#[allow(clippy::too_many_arguments)]
fn py_commit_adapter_to_commitd_json(
    py: Python<'_>,
    socket_path: &str,
    request_id: &str,
    adapter_id: &str,
    attestation_path: &str,
    artifact_digest_hex: &str,
    target_model: &str,
    witnesses_json: &str,
    timescale: &str,
    base_weight_version: Option<u64>,
    ring0_pubkey_hex: Option<&str>,
) -> PyResult<(String, String)> {
    let witnesses: Vec<serde_json::Value> =
        serde_json::from_str(witnesses_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let (rec, rcpt_path) = py
        .detach(|| {
            commit_adapter_to_commitd_sync(
                Path::new(socket_path),
                request_id,
                adapter_id,
                Path::new(attestation_path),
                artifact_digest_hex,
                target_model,
                &witnesses,
                timescale,
                base_weight_version,
                ring0_pubkey_hex,
            )
        })
        .map_err(map_err)?;
    let rec_json = serde_json::to_string(&rec).map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok((rec_json, rcpt_path.display().to_string()))
}

#[pyclass(name = "PyLoopLedger")]
pub struct PyLoopLedger {
    inner: LoopLedger,
}

#[pymethods]
impl PyLoopLedger {
    #[new]
    fn new(path: &str) -> PyResult<Self> {
        Ok(Self {
            inner: LoopLedger::new(path).map_err(map_err)?,
        })
    }

    #[getter]
    fn path_str(&self) -> String {
        self.inner.path.display().to_string()
    }

    fn load_entries_json(&self) -> PyResult<String> {
        let entries = self.inner.load_entries().map_err(map_err)?;
        serde_json::to_string(&entries).map_err(|e| PyValueError::new_err(e.to_string()))
    }

    fn completed_map_json(&self) -> PyResult<String> {
        let map = self.inner.completed_map().map_err(map_err)?;
        let rows: Vec<serde_json::Value> = map
            .into_iter()
            .map(|((r, s), entry)| serde_json::json!([r, s, entry]))
            .collect();
        serde_json::to_string(&rows).map_err(|e| PyValueError::new_err(e.to_string()))
    }

    #[pyo3(signature = (round_idx, stage, status="ok", metrics_json=None, artifacts_json=None))]
    fn record_json(
        &self,
        round_idx: i64,
        stage: &str,
        status: &str,
        metrics_json: Option<&str>,
        artifacts_json: Option<&str>,
    ) -> PyResult<String> {
        let metrics = match metrics_json {
            Some(s) => Some(
                serde_json::from_str::<serde_json::Value>(s)
                    .map_err(|e| PyValueError::new_err(e.to_string()))?,
            ),
            None => None,
        };
        let artifacts = match artifacts_json {
            Some(s) => Some(
                serde_json::from_str::<serde_json::Value>(s)
                    .map_err(|e| PyValueError::new_err(e.to_string()))?,
            ),
            None => None,
        };
        let entry = self
            .inner
            .record(round_idx, stage, status, metrics, artifacts)
            .map_err(map_err)?;
        serde_json::to_string(&entry).map_err(|e| PyValueError::new_err(e.to_string()))
    }
}

#[pyfunction]
#[pyo3(name = "select_checkpoint_json", signature = (run_dir, kl_budget=0.003362))]
fn py_select_checkpoint_json(run_dir: &str, kl_budget: f64) -> PyResult<Option<String>> {
    match select_checkpoint(Path::new(run_dir), kl_budget).map_err(map_err)? {
        Some(sel) => Ok(Some(
            serde_json::to_string(&sel).map_err(|e| PyValueError::new_err(e.to_string()))?,
        )),
        None => Ok(None),
    }
}

#[pyfunction]
#[pyo3(name = "select_checkpoint_by_tv_json", signature = (run_dir, tv_cap))]
fn py_select_checkpoint_by_tv_json(run_dir: &str, tv_cap: f64) -> PyResult<Option<String>> {
    match select_checkpoint_by_tv(Path::new(run_dir), tv_cap).map_err(map_err)? {
        Some(sel) => Ok(Some(
            serde_json::to_string(&sel).map_err(|e| PyValueError::new_err(e.to_string()))?,
        )),
        None => Ok(None),
    }
}

#[pyfunction]
#[pyo3(name = "final_info_json")]
fn py_final_info_json(run_dir: &str) -> PyResult<String> {
    let info = final_info(Path::new(run_dir)).map_err(map_err)?;
    serde_json::to_string(&info).map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
#[pyo3(name = "generate_solution_lean", signature = (metrics_json, out_path=None))]
fn py_generate_solution_lean(metrics_json: &str, out_path: Option<&str>) -> PyResult<String> {
    let metrics: serde_json::Value =
        serde_json::from_str(metrics_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
    generate_solution_lean(&metrics, out_path.map(Path::new)).map_err(map_err)
}

#[pyfunction]
#[pyo3(name = "evaluate_certificate_envelope_json", signature = (
    adapter_dir,
    spectral_bound,
    file_hashes_json,
    anchor_kl=None,
    max_logit_shift=None,
    kl_budget=0.003362,
    eta_spectral_max=0.05,
    null_space_residual=0.0,
    eps_null_max=1e-5
))]
#[allow(clippy::too_many_arguments)]
fn py_evaluate_certificate_envelope_json(
    adapter_dir: &str,
    spectral_bound: f64,
    file_hashes_json: &str,
    anchor_kl: Option<f64>,
    max_logit_shift: Option<f64>,
    kl_budget: Option<f64>,
    eta_spectral_max: f64,
    null_space_residual: f64,
    eps_null_max: f64,
) -> PyResult<String> {
    let file_hashes: BTreeMap<String, String> =
        serde_json::from_str(file_hashes_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let val = evaluate_certificate_envelope(
        Path::new(adapter_dir),
        spectral_bound,
        &file_hashes,
        anchor_kl,
        max_logit_shift,
        kl_budget,
        eta_spectral_max,
        null_space_residual,
        eps_null_max,
    );
    serde_json::to_string(&val).map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
#[pyo3(name = "is_loopback_host")]
fn py_is_loopback_host(host: &str) -> bool {
    is_loopback_host(host)
}

#[pyfunction]
#[pyo3(name = "is_origin_allowed")]
fn py_is_origin_allowed(origin: Option<&str>, allowed_origins: Vec<String>) -> bool {
    is_origin_allowed(origin, &allowed_origins)
}

#[pyfunction]
#[pyo3(name = "handle_mcp_jsonrpc_json")]
fn py_handle_mcp_jsonrpc_json(
    payload_json: &str,
    server_version: &str,
    weight_version: u64,
    upstream_configured: bool,
    tasks: Vec<String>,
) -> PyResult<String> {
    let payload: serde_json::Value =
        serde_json::from_str(payload_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let resp = handle_mcp_jsonrpc_value(
        &payload,
        server_version,
        weight_version,
        upstream_configured,
        &tasks,
    );
    serde_json::to_string(&resp).map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
#[pyo3(name = "export_portable_skill_md")]
fn py_export_portable_skill_md(name: &str, description: &str, body: &str) -> String {
    export_portable_skill_md(name, description, body)
}

#[pyfunction]
#[pyo3(name = "normalize_number")]
fn py_normalize_number(s: &str) -> Option<String> {
    normalize_number(s)
}

#[pyfunction]
#[pyo3(name = "extract_reference_answer")]
fn py_extract_reference_answer(answer_text: &str) -> PyResult<String> {
    extract_reference_answer(answer_text).map_err(map_err)
}

#[pyfunction]
#[pyo3(name = "extract_completion_answer")]
fn py_extract_completion_answer(text: &str) -> Option<String> {
    extract_completion_answer(text)
}

#[pyfunction]
#[pyo3(name = "is_gsm8k_correct")]
fn py_is_gsm8k_correct(completion: &str, reference_answer_text: &str) -> PyResult<bool> {
    is_gsm8k_correct(completion, reference_answer_text).map_err(map_err)
}

#[pyfunction]
#[pyo3(name = "azr_proposer_reward")]
fn py_azr_proposer_reward(solve_rate: f64) -> f64 {
    azr_proposer_reward(solve_rate)
}

#[pyfunction]
#[pyo3(name = "evaluate_frontier_stats_json", signature = (solve_rates, zero_signal_threshold=0.65))]
fn py_evaluate_frontier_stats_json(
    solve_rates: Vec<f64>,
    zero_signal_threshold: f64,
) -> PyResult<String> {
    let stats = evaluate_frontier_stats(&solve_rates, zero_signal_threshold).map_err(map_err)?;
    serde_json::to_string(&stats).map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
#[pyo3(name = "mix_curriculum_provenance_json", signature = (human_ids, synthetic_ids, target_n, min_human_fraction=0.25, seed=0))]
fn py_mix_curriculum_provenance_json(
    human_ids: Vec<String>,
    synthetic_ids: Vec<String>,
    target_n: usize,
    min_human_fraction: f64,
    seed: u64,
) -> PyResult<String> {
    let mix = mix_curriculum_provenance(
        &human_ids,
        &synthetic_ids,
        target_n,
        min_human_fraction,
        seed,
    )
    .map_err(map_err)?;
    serde_json::to_string(&mix).map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pymodule]
fn _native(py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("ZeroVarianceError", py.get_type::<ZeroVarianceError>())?;
    m.add_function(wrap_pyfunction!(py_blake3_hex, m)?)?;
    m.add_function(wrap_pyfunction!(py_sha256_hex, m)?)?;
    m.add_function(wrap_pyfunction!(py_hash_adapter_directory, m)?)?;
    m.add_function(wrap_pyfunction!(py_build_adapter_attestation_json, m)?)?;
    m.add_function(wrap_pyfunction!(
        py_verify_adapter_directory_receipt_json,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(py_exact_mcnemar_pvalue, m)?)?;
    m.add_function(wrap_pyfunction!(py_paired_z_score, m)?)?;
    m.add_function(wrap_pyfunction!(py_paired_e_value_json, m)?)?;
    m.add_function(wrap_pyfunction!(py_sequential_e_process_json, m)?)?;
    m.add_function(wrap_pyfunction!(py_promotion_decision_from_jsonl_json, m)?)?;
    m.add_function(wrap_pyfunction!(py_promotion_decision_from_pairs_json, m)?)?;
    m.add_function(wrap_pyfunction!(py_discordant_rate_from_regression, m)?)?;
    m.add_function(wrap_pyfunction!(py_required_n, m)?)?;
    m.add_function(wrap_pyfunction!(py_min_detectable_effect, m)?)?;
    m.add_function(wrap_pyfunction!(py_power_report_json, m)?)?;
    m.add_function(wrap_pyfunction!(py_combine_multiseed_decisions_json, m)?)?;
    m.add_function(wrap_pyfunction!(py_ratify_harness_promotion, m)?)?;
    m.add_function(wrap_pyfunction!(py_ratify_meta_editor_ignition, m)?)?;
    m.add_function(wrap_pyfunction!(py_build_split_manifest_json, m)?)?;
    m.add_function(wrap_pyfunction!(py_assert_no_split_leakage_json, m)?)?;
    m.add_function(wrap_pyfunction!(py_audit_solution_source, m)?)?;
    m.add_function(wrap_pyfunction!(py_audit_comparator_config, m)?)?;
    m.add_function(wrap_pyfunction!(py_verify_lossless_rejection_sampling, m)?)?;
    m.add_function(wrap_pyfunction!(py_verify_commit_envelope_numerics, m)?)?;
    m.add_function(wrap_pyfunction!(py_all_model_specs_json, m)?)?;
    m.add_function(wrap_pyfunction!(py_get_model_spec_json, m)?)?;
    m.add_function(wrap_pyfunction!(py_validate_apache2_license, m)?)?;
    m.add_function(wrap_pyfunction!(py_validate_evolve_blocks, m)?)?;
    m.add_function(wrap_pyfunction!(py_default_candidate_patches_json, m)?)?;
    m.add_function(wrap_pyfunction!(py_generate_html_report, m)?)?;
    m.add_function(wrap_pyfunction!(py_canonical_commit_message, m)?)?;
    m.add_function(wrap_pyfunction!(py_canonical_receipt_message, m)?)?;
    m.add_function(wrap_pyfunction!(py_verify_merkle_inclusion_proof, m)?)?;
    m.add_function(wrap_pyfunction!(py_resolve_cas_lora_receipt_json, m)?)?;
    m.add_function(wrap_pyfunction!(py_compute_shard_delta_raw, m)?)?;
    m.add_function(wrap_pyfunction!(py_apply_shard_delta_raw, m)?)?;
    m.add_function(wrap_pyfunction!(py_two_bucket_pack_sizes, m)?)?;
    m.add_function(wrap_pyfunction!(py_unix_rpc_call_json, m)?)?;
    m.add_function(wrap_pyfunction!(py_query_commitd_head_json, m)?)?;
    m.add_function(wrap_pyfunction!(py_commit_adapter_to_commitd_json, m)?)?;
    m.add_function(wrap_pyfunction!(py_select_checkpoint_json, m)?)?;
    m.add_function(wrap_pyfunction!(py_select_checkpoint_by_tv_json, m)?)?;
    m.add_function(wrap_pyfunction!(py_final_info_json, m)?)?;
    m.add_function(wrap_pyfunction!(py_generate_solution_lean, m)?)?;
    m.add_function(wrap_pyfunction!(py_evaluate_certificate_envelope_json, m)?)?;
    m.add_function(wrap_pyfunction!(py_is_loopback_host, m)?)?;
    m.add_function(wrap_pyfunction!(py_is_origin_allowed, m)?)?;
    m.add_function(wrap_pyfunction!(py_handle_mcp_jsonrpc_json, m)?)?;
    m.add_function(wrap_pyfunction!(py_export_portable_skill_md, m)?)?;
    m.add_function(wrap_pyfunction!(py_normalize_number, m)?)?;
    m.add_function(wrap_pyfunction!(py_extract_reference_answer, m)?)?;
    m.add_function(wrap_pyfunction!(py_extract_completion_answer, m)?)?;
    m.add_function(wrap_pyfunction!(py_is_gsm8k_correct, m)?)?;
    m.add_function(wrap_pyfunction!(py_azr_proposer_reward, m)?)?;
    m.add_function(wrap_pyfunction!(py_evaluate_frontier_stats_json, m)?)?;
    m.add_function(wrap_pyfunction!(py_mix_curriculum_provenance_json, m)?)?;
    m.add_function(wrap_pyfunction!(py_write_sparse_delta_bundle_json, m)?)?;
    m.add_function(wrap_pyfunction!(
        py_read_and_verify_sparse_delta_bundle_json,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(py_evaluate_speculative_governor_json, m)?)?;
    m.add_function(wrap_pyfunction!(py_compute_off_policy_kl_mask_json, m)?)?;
    m.add_function(wrap_pyfunction!(py_compute_fisher_rao_igs_json, m)?)?;
    m.add_function(wrap_pyfunction!(
        py_evaluate_eap_ig_circuit_preservation_json,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(py_rank_delta_crosscoder_latents_json, m)?)?;
    m.add_function(wrap_pyfunction!(py_evaluate_pvg_redteam_json, m)?)?;
    m.add_function(wrap_pyfunction!(
        py_verify_external_mech_attestation_json,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(py_evaluate_paranoid_replay_json, m)?)?;
    m.add_function(wrap_pyfunction!(
        py_verify_external_lean_attestation_json,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(py_evaluate_sleep_trigger_json, m)?)?;
    m.add_function(wrap_pyfunction!(py_route_memory_payload_json, m)?)?;
    m.add_function(wrap_pyfunction!(py_compute_ipo_preference_loss_json, m)?)?;
    m.add_class::<PyAIDE85Bandit>()?;
    m.add_class::<PyFailureMemoryGate>()?;
    m.add_class::<PyGSMEArchive>()?;
    m.add_class::<PyLoopLedger>()?;
    Ok(())
}
