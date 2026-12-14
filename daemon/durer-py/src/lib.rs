use std::collections::BTreeMap;
use std::path::Path;

use durer::{
    AIDE85Bandit, CommitEnvelopeCert, DurerError, FailureMemoryGate, GSMEArchive, GSMECell,
    MatrixF32, PromotionDecision, all_model_specs, assert_no_split_leakage,
    audit_comparator_config, audit_solution_source, blake3_hex, build_adapter_attestation,
    build_split_manifest, combine_multiseed_decisions, default_candidate_patches,
    discordant_rate_from_regression, exact_mcnemar_pvalue, generate_html_report, get_model_spec,
    hash_adapter_directory, min_detectable_effect, paired_z_score, power_report,
    promotion_decision_from_jsonl, promotion_decision_from_pairs, ratify_harness_promotion,
    ratify_meta_editor_ignition, required_n, sha256_hex, validate_apache2_license,
    validate_evolve_blocks, verify_adapter_directory_receipt, verify_commit_envelope_numerics,
    verify_lossless_rejection_sampling,
};
use pyo3::exceptions::{PyFileNotFoundError, PyValueError};
use pyo3::prelude::*;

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
    m.add_class::<PyAIDE85Bandit>()?;
    m.add_class::<PyFailureMemoryGate>()?;
    m.add_class::<PyGSMEArchive>()?;
    Ok(())
}
