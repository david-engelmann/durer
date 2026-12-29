use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

use ed25519_dalek::{SigningKey, VerifyingKey};
use serde::{Deserialize, Serialize};

use crate::attestation::blake3_hex;
use crate::error::DurerError;
use crate::witness::{sign_hex, validate_blake3_hex, verify_hex};

/// Maximum token budget accepted by the out-of-process Lean 4 static scanner.
pub const MAX_LEAN_TOKENS: usize = 5_000_000;

/// IEEE-754 Binary32 unit roundoff `2^-24`.
pub const BINARY32_UNIT_ROUNDOFF: f64 = 1.0 / ((1_u64 << 24) as f64);

/// Strictly permitted Lean 4 standard axioms.
pub const PERMITTED_AXIOMS: [&str; 3] = ["Classical.choice", "Quot.sound", "propext"];

/// Required kernel checker name in `comparator.json`.
pub const REQUIRED_KERNELS: [&str; 1] = ["lean4_official"];

/// Canonical schema version for interoperable `--paranoid` Lean attestations (`paraproof`).
pub const LEAN_ATTESTATION_SCHEMA: &str = "durer-lean-paranoid-v1";

const LEAN_PARANOID_DOMAIN_SEP: &[u8] = b"durer-lean-paranoid-v1:";

/// Default required independent kernels for multi-kernel `--paranoid` replay.
pub const PARANOID_MULTI_KERNELS: [&str; 3] = ["lean4_official", "nanoda", "lean4lean"];

/// All five independent Lean 4 kernel checkers required for external attestations (#25).
pub const REQUIRED_PARANOID_KERNELS: [&str; 5] = [
    "lean4_official",
    "nanoda",
    "lean4lean",
    "con-leche",
    "con-ron",
];

/// Known independent Lean 4 kernel checkers supported by the `--paranoid` gate.
pub const KNOWN_PARANOID_KERNELS: [&str; 5] = [
    "lean4_official",
    "nanoda",
    "lean4lean",
    "con_leche",
    "con_ron",
];

/// Result of static AST/token/comparator/numerical gating on a Lean 4 artifact.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StaticAuditResult {
    pub passed: bool,
    pub violations: Vec<String>,
    pub token_count: usize,
}

/// Numerical certificate matching `DurerVerify.Gate.CommitEnvelope` in IEEE Binary32.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CommitEnvelopeCert {
    pub eta_spectral_max: f64,
    pub eps_null_fp32_max: f64,
    pub eps_logit_inf_max: f64,
    pub kl_step_budget_nats: f64,
    pub eps_0: f64,
    pub gamma_decay: f64,
    pub delta_reset: f64,
}

impl Default for CommitEnvelopeCert {
    fn default() -> Self {
        Self {
            eta_spectral_max: 0.05,
            eps_null_fp32_max: 1.0e-5,
            eps_logit_inf_max: 0.082,
            kl_step_budget_nats: 0.003362,
            eps_0: 1.2e-3,
            gamma_decay: 0.985,
            delta_reset: 2.0e-3,
        }
    }
}

/// Simple row-major matrix over IEEE-754 `f32` used for null-space verification.
#[derive(Debug, Clone, PartialEq)]
pub struct MatrixF32 {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f32>,
}

impl MatrixF32 {
    pub fn new(rows: usize, cols: usize, data: Vec<f32>) -> Result<Self, DurerError> {
        if rows == 0 || cols == 0 || data.len() != rows * cols {
            return Err(DurerError::InvalidInput(format!(
                "invalid MatrixF32 shape ({rows}x{cols}) for {} elements",
                data.len()
            )));
        }
        Ok(Self { rows, cols, data })
    }

    pub fn add_f32(&self, rhs: &Self) -> Result<Self, DurerError> {
        if self.rows != rhs.rows || self.cols != rhs.cols {
            return Err(DurerError::InvalidInput(format!(
                "matrix shape mismatch: ({}x{}) vs ({}x{})",
                self.rows, self.cols, rhs.rows, rhs.cols
            )));
        }
        let data = self
            .data
            .iter()
            .zip(rhs.data.iter())
            .map(|(a, b)| *a + *b)
            .collect();
        Ok(Self {
            rows: self.rows,
            cols: self.cols,
            data,
        })
    }

    pub fn matmul_f32(&self, rhs: &Self) -> Result<Self, DurerError> {
        if self.cols != rhs.rows {
            return Err(DurerError::InvalidInput(format!(
                "matmul shape mismatch: ({}x{}) * ({}x{})",
                self.rows, self.cols, rhs.rows, rhs.cols
            )));
        }
        let mut out = vec![0.0_f32; self.rows * rhs.cols];
        for i in 0..self.rows {
            for j in 0..rhs.cols {
                let mut acc = 0.0_f32;
                for k in 0..self.cols {
                    acc += self.data[i * self.cols + k] * rhs.data[k * rhs.cols + j];
                }
                out[i * rhs.cols + j] = acc;
            }
        }
        Ok(Self {
            rows: self.rows,
            cols: rhs.cols,
            data: out,
        })
    }

    /// Frobenius norm of `(self - rhs)` accumulated in `f64` (matching NumPy).
    pub fn frobenius_diff(&self, rhs: &Self) -> Result<f64, DurerError> {
        if self.rows != rhs.rows || self.cols != rhs.cols {
            return Err(DurerError::InvalidInput(
                "matrix shape mismatch for frobenius_diff".to_string(),
            ));
        }
        let sq_sum: f64 = self
            .data
            .iter()
            .zip(rhs.data.iter())
            .map(|(&a, &b)| {
                let d = (a - b) as f64;
                d * d
            })
            .sum();
        Ok(sq_sum.sqrt())
    }

    /// Spectral norm `||A||_2` computed via deterministic power iteration on `A^T A`.
    pub fn spectral_norm(&self) -> f64 {
        let m = self.rows;
        let n = self.cols;
        let mut v = vec![0.0_f64; n];
        let mut has_nonzero = false;
        let mut norm_v = 0.0_f64;
        for (j, slot) in v.iter_mut().enumerate() {
            let val = 1.0 / ((j + 1) as f64);
            *slot = val;
            norm_v += val * val;
        }
        norm_v = norm_v.sqrt();
        for slot in &mut v {
            *slot /= norm_v;
        }
        for &x in &self.data {
            if x != 0.0 {
                has_nonzero = true;
                break;
            }
        }
        if !has_nonzero {
            return 0.0;
        }

        let mut u = vec![0.0_f64; m];
        let mut sigma = 0.0_f64;
        for _ in 0..64 {
            for (i, ui) in u.iter_mut().enumerate() {
                let mut acc = 0.0_f64;
                for (j, &vj) in v.iter().enumerate() {
                    acc += (self.data[i * n + j] as f64) * vj;
                }
                *ui = acc;
            }
            let u_norm = u.iter().map(|x| x * x).sum::<f64>().sqrt();
            if u_norm == 0.0 {
                return 0.0;
            }
            for ui in &mut u {
                *ui /= u_norm;
            }
            for (j, vj) in v.iter_mut().enumerate() {
                let mut acc = 0.0_f64;
                for (i, &ui) in u.iter().enumerate() {
                    acc += (self.data[i * n + j] as f64) * ui;
                }
                *vj = acc;
            }
            let v_norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
            if v_norm == 0.0 {
                return 0.0;
            }
            sigma = v_norm;
            for vj in &mut v {
                *vj /= v_norm;
            }
        }
        sigma
    }
}

/// Remove Lean comments (`--` to end of line, nested `/- -/`) before scanning.
///
/// Comment markers inside a string, char or `«»` name are ordinary text to Lean, so
/// removing from them could hide live code (`def s := "--" axiom evil : False`). Until the
/// first such delimiter appears in code, every marker is a real comment. After that, a
/// candidate comment is removed only if it holds no character that could close the token
/// or open an interpolation, because then Lean is in the same state before and after it.
/// At the first one that does, stripping stops and the rest of the file is scanned as is.
/// This can only cause extra rejections, never a miss.
fn strip_lean_comments(source: &str) -> String {
    let bytes = source.as_bytes();
    let mut out = String::with_capacity(source.len());
    let mut copied = 0;
    let mut i = 0;
    while i + 1 < bytes.len() {
        let end = match &bytes[i..i + 2] {
            b"--" => source[i..].find('\n').map_or(bytes.len(), |n| i + n),
            b"/-" => match block_comment_end(bytes, i) {
                Some(end) => end,
                None => break, // Unterminated: keep the rest for scanning.
            },
            _ => {
                i += 1;
                continue;
            }
        };
        out.push_str(&source[copied..i]);
        copied = i;
        if out.contains(['"', '«']) && source[i..end].contains(['"', '»', '{']) {
            break;
        }
        out.push(' ');
        copied = end;
        i = end;
    }
    out.push_str(&source[copied..]);
    out
}

fn block_comment_end(bytes: &[u8], start: usize) -> Option<usize> {
    let mut depth = 1_usize;
    let mut i = start + 2;
    while i + 1 < bytes.len() {
        match &bytes[i..i + 2] {
            b"-/" => {
                depth -= 1;
                i += 2;
                if depth == 0 {
                    return Some(i);
                }
            }
            b"/-" => {
                depth += 1;
                i += 2;
            }
            _ => i += 1,
        }
    }
    None
}

fn is_ident_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || b == b'.'
}

fn contains_word(haystack: &str, needle: &str) -> bool {
    let hb = haystack.as_bytes();
    let nb = needle.as_bytes();
    if nb.is_empty() || nb.len() > hb.len() {
        return false;
    }
    let mut start = 0;
    while let Some(pos) = haystack[start..].find(needle) {
        let abs = start + pos;
        let end = abs + nb.len();
        let left_ok = abs == 0 || !is_ident_char(hb[abs - 1]);
        let right_ok = end == hb.len() || !is_ident_char(hb[end]);
        if left_ok && right_ok {
            return true;
        }
        start = abs + 1;
    }
    false
}

/// Words that reject a Lean artifact wherever they appear outside a comment.
///
/// All are reserved Lean keywords, attributes, options or fully qualified names, so a
/// legitimate proof cannot use them as plain identifiers. Matching anywhere (not only at
/// the start of a line) also covers `private axiom`, `@[simp] unsafe def` and
/// `attribute [implemented_by f] g`.
const FORBIDDEN_WORDS: [(&str, &[&str]); 19] = [
    ("eval_command", &["#eval", "#eval!"]),
    ("reduce_command", &["#reduce"]),
    ("initialize_hook", &["initialize", "builtin_initialize"]),
    ("extern_ffi", &["extern"]),
    ("sorry_axiom", &["sorryAx"]),
    ("native_decide_tactic", &["native_decide"]),
    ("trust_compiler_axiom", &["Lean.trustCompiler"]),
    ("reduce_bool_axiom", &["Lean.ofReduceBool"]),
    ("reduce_nat_axiom", &["Lean.ofReduceNat"]),
    // Parser and elaborator extensions can redefine `sorry`, `by` or a theorem's statement.
    (
        "macro_hijack",
        &[
            "macro",
            "macro_rules",
            "syntax",
            "declare_syntax_cat",
            "elab",
            "elab_rules",
        ],
    ),
    (
        "notation_hijack",
        &[
            "notation",
            "notation3",
            "infix",
            "infixl",
            "infixr",
            "prefix",
            "postfix",
        ],
    ),
    // Arbitrary metaprograms can edit the environment directly.
    (
        "meta_execution",
        &["run_cmd", "run_elab", "run_meta", "run_tac", "by_elab"],
    ),
    ("nat_sub_call", &["Nat.sub"]),
    ("unsafe_decl", &["unsafe"]),
    ("partial_decl", &["partial"]),
    ("opaque_decl", &["opaque"]),
    ("implemented_by_attr", &["implemented_by"]),
    ("csimp_attr", &["csimp"]),
    ("skip_kernel_tc", &["debug.skipKernelTC", "skipKernelTC"]),
];

/// Out-of-process static Lean 4 source scanner (`TST-009` / `TST-010`).
pub fn audit_solution_source(
    source: str_ref!(),
    max_tokens: usize,
    allow_axioms_decl: bool,
) -> StaticAuditResult {
    if source.trim().is_empty() {
        return StaticAuditResult {
            passed: false,
            violations: vec!["empty_lean_source".to_string()],
            token_count: 0,
        };
    }

    let token_count = source.split_whitespace().count();
    let mut violations = Vec::new();
    if token_count > max_tokens {
        violations.push(format!("token_limit_exceeded:{token_count}>{max_tokens}"));
    }

    let stripped = strip_lean_comments(source);
    for (code, words) in FORBIDDEN_WORDS {
        if words.iter().any(|w| contains_word(&stripped, w)) {
            violations.push(code.to_string());
        }
    }
    if !allow_axioms_decl {
        for (code, word) in [
            ("sorry_placeholder", "sorry"),
            ("admit_placeholder", "admit"),
            ("raw_axiom_decl", "axiom"),
        ] {
            if contains_word(&stripped, word) {
                violations.push(code.to_string());
            }
        }
    }
    if stripped.contains('∸') {
        violations.push("nat_monus_operator".to_string());
    }

    StaticAuditResult {
        passed: violations.is_empty(),
        violations,
        token_count,
    }
}

macro_rules! str_ref {
    () => {
        &str
    };
}
use str_ref;

#[derive(Debug, Deserialize)]
struct ComparatorConfig {
    paranoid: Option<bool>,
    permitted_axioms: Option<Vec<String>>,
    forbidden_axioms: Option<Vec<String>>,
    kernels: Option<Vec<String>>,
}

/// Verify `comparator.json` pins the 3 standard axioms and required paranoid kernels (`TST-010`).
pub fn audit_comparator_config(config_path: &Path) -> Result<StaticAuditResult, DurerError> {
    if !config_path.is_file() {
        return Err(DurerError::NotFound(format!(
            "comparator.json not found: {}",
            config_path.display()
        )));
    }
    let cfg: ComparatorConfig = serde_json::from_slice(&fs::read(config_path)?)?;
    let mut violations = Vec::new();

    if cfg.paranoid != Some(true) {
        violations.push("paranoid_mode_disabled".to_string());
    }

    let permitted: BTreeSet<String> = cfg
        .permitted_axioms
        .unwrap_or_default()
        .into_iter()
        .collect();
    let expected_permitted: BTreeSet<String> =
        PERMITTED_AXIOMS.iter().map(|s| (*s).to_string()).collect();
    if permitted != expected_permitted {
        violations.push(format!(
            "unexpected_permitted_axioms:{:?}",
            permitted.into_iter().collect::<Vec<_>>()
        ));
    }

    let forbidden: BTreeSet<String> = cfg
        .forbidden_axioms
        .unwrap_or_default()
        .into_iter()
        .collect();
    for required_ban in [
        "sorryAx",
        "Lean.trustCompiler",
        "Lean.ofReduceBool",
        "Lean.ofReduceNat",
    ] {
        if !forbidden.contains(required_ban) {
            violations.push(format!("missing_forbidden_axiom:{required_ban}"));
        }
    }

    let kernels = cfg.kernels.unwrap_or_default();
    let expected_kernels: Vec<String> = REQUIRED_KERNELS.iter().map(|s| (*s).to_string()).collect();
    if kernels != expected_kernels {
        violations.push(format!("incomplete_kernels:{kernels:?}"));
    }

    Ok(StaticAuditResult {
        passed: violations.is_empty(),
        violations,
        token_count: kernels.len(),
    })
}

/// Verify lossless speculative rejection sampling TV residual <= `|V| * u_32`.
pub fn verify_lossless_rejection_sampling(
    p: &[f32],
    q: &[f32],
    atol: Option<f64>,
) -> Result<(bool, f64), DurerError> {
    if p.is_empty() || p.len() != q.len() {
        return Err(DurerError::InvalidInput(
            "p and q must be non-empty 1D vectors of equal length".to_string(),
        ));
    }
    let mut sum_p = 0.0_f64;
    let mut sum_q = 0.0_f64;
    for (&pi, &qi) in p.iter().zip(q.iter()) {
        if !pi.is_finite() || !qi.is_finite() || qi <= 0.0 || pi < 0.0 {
            return Err(DurerError::InvalidInput(
                "q must be strictly positive and p non-negative".to_string(),
            ));
        }
        sum_p += pi as f64;
        sum_q += qi as f64;
    }
    if sum_p <= 0.0 {
        return Err(DurerError::InvalidInput(
            "p must have positive total mass".to_string(),
        ));
    }

    let mut p_norm = Vec::with_capacity(p.len());
    let mut q_norm = Vec::with_capacity(q.len());
    let mut h = Vec::with_capacity(p.len());
    let mut residual_raw = Vec::with_capacity(p.len());
    let mut q_dot_h = 0.0_f64;
    let mut res_sum = 0.0_f64;

    for (&pi, &qi) in p.iter().zip(q.iter()) {
        let pn = (pi as f64) / sum_p;
        let qn = (qi as f64) / sum_q;
        let hi = 1.0_f64.min(pn / qn);
        let ri = (pn - qn).max(0.0);
        q_dot_h += qn * hi;
        res_sum += ri;
        p_norm.push(pn);
        q_norm.push(qn);
        h.push(hi);
        residual_raw.push(ri);
    }

    let reject_mass = (1.0 - q_dot_h).max(0.0);
    let mut l1_diff = 0.0_f64;
    for i in 0..p.len() {
        let r = if reject_mass > 0.0 && res_sum > 0.0 {
            residual_raw[i] / res_sum
        } else {
            0.0
        };
        let recon = q_norm[i] * h[i] + reject_mass * r;
        l1_diff += (recon - p_norm[i]).abs();
    }
    let tv_distance = 0.5 * l1_diff;
    let bound = atol.unwrap_or((p.len() as f64) * BINARY32_UNIT_ROUNDOFF);
    Ok((tv_distance <= bound, tv_distance))
}

/// Verify all 4 `CommitEnvelope` invariants in Binary32 plus the negative refutation canary (`TST-010`).
#[allow(clippy::too_many_arguments)]
pub fn verify_commit_envelope_numerics(
    cert: &CommitEnvelopeCert,
    w_base: &MatrixF32,
    delta_cand: &MatrixF32,
    k_anchor: &MatrixF32,
    bad_canary_delta: &MatrixF32,
    max_logit_shift: f64,
    p_target: Option<&[f32]>,
    q_draft: Option<&[f32]>,
) -> Result<StaticAuditResult, DurerError> {
    let mut violations = Vec::new();

    // 1. Spectral step cap & Lyapunov asymptotic ceiling
    let spectral_norm = delta_cand.spectral_norm();
    if !spectral_norm.is_finite() || spectral_norm > cert.eta_spectral_max {
        violations.push(format!(
            "spectral_norm_exceeded:{spectral_norm:.6e}>{:.6e}",
            cert.eta_spectral_max
        ));
    }

    if !(0.0..1.0).contains(&cert.gamma_decay) {
        violations.push("invalid_gamma_decay".to_string());
    } else {
        let asym_logit = cert.delta_reset + cert.eps_0 / (1.0 - cert.gamma_decay);
        let asym_kl = 0.5 * asym_logit * asym_logit;
        if asym_logit > 0.082 + 1e-12 || asym_kl > 0.003362 + 1e-12 {
            violations.push(format!(
                "lyapunov_ceiling_exceeded:logit={asym_logit:.6},kl={asym_kl:.6}"
            ));
        }
    }

    // 2. IEEE Binary32 null-space non-interference
    let y_base = w_base.matmul_f32(k_anchor)?;
    let w_cand = w_base.add_f32(delta_cand)?;
    let y_cand = w_cand.matmul_f32(k_anchor)?;
    let frob_diff = y_cand.frobenius_diff(&y_base)?;
    if frob_diff.is_nan() || frob_diff > cert.eps_null_fp32_max {
        violations.push(format!(
            "fp32_null_space_overflow:{frob_diff:.6e}>{:.6e}",
            cert.eps_null_fp32_max
        ));
    }

    // 3. Fast-path logit & quadratic KL budget
    let kl_step = 0.5 * max_logit_shift * max_logit_shift;
    if !max_logit_shift.is_finite()
        || max_logit_shift < 0.0
        || max_logit_shift > cert.eps_logit_inf_max
    {
        violations.push(format!("logit_shift_out_of_bounds:{max_logit_shift}"));
    }
    if kl_step > cert.kl_step_budget_nats {
        violations.push(format!(
            "kl_step_budget_exceeded:{kl_step:.6e}>{:.6e}",
            cert.kl_step_budget_nats
        ));
    }

    if let (Some(p), Some(q)) = (p_target, q_draft) {
        let (ok_tv, tv_val) = verify_lossless_rejection_sampling(p, q, None)?;
        if !ok_tv {
            violations.push(format!("lossless_rejection_tv_exceeded:{tv_val:.6e}"));
        }
    }

    // 4. Anti-vacuity negative refutation canary MUST fail SafeWeightCommit.
    let w_canary = w_base.add_f32(bad_canary_delta)?;
    let y_canary = w_canary.matmul_f32(k_anchor)?;
    let canary_diff = y_canary.frobenius_diff(&y_base)?;
    let canary_spectral = bad_canary_delta.spectral_norm();
    if canary_diff <= cert.eps_null_fp32_max && canary_spectral <= cert.eta_spectral_max {
        violations.push("vacuous_envelope_failed_negative_canary".to_string());
    }

    Ok(StaticAuditResult {
        passed: violations.is_empty(),
        violations,
        token_count: delta_cand.data.len(),
    })
}

/// Outcome of running a single independent Lean 4 kernel checker during `--paranoid` replay.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KernelCheckOutcome {
    pub kernel: String,
    pub accepted: bool,
    pub elapsed_ms: u64,
    pub detail: Option<String>,
}

/// Aggregated report from multi-kernel `--paranoid` replay and anti-vacuity canary gating.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParanoidReplayReport {
    pub kernels_checked: Vec<String>,
    pub kernels_passed: Vec<String>,
    pub missing_kernels: Vec<String>,
    pub rejected_kernels: Vec<String>,
    pub axioms_used: Vec<String>,
    pub disallowed_axioms: Vec<String>,
    pub negative_canary_rejected: bool,
    pub passed: bool,
}

/// Evaluate unanimous acceptance across required independent Lean 4 kernels, strict 3-axiom
/// allowlist, and mandatory anti-vacuity negative canary rejection (`paraproof` interop).
pub fn evaluate_paranoid_replay(
    outcomes: &[KernelCheckOutcome],
    required_kernels: &[&str],
    axioms_used: &[&str],
    negative_canary_rejected: bool,
) -> Result<ParanoidReplayReport, DurerError> {
    if outcomes.is_empty() {
        return Err(DurerError::InvalidInput(
            "paranoid replay requires at least one kernel outcome".to_string(),
        ));
    }

    let req: Vec<String> = if required_kernels.is_empty() {
        PARANOID_MULTI_KERNELS
            .iter()
            .map(|k| (*k).to_string())
            .collect()
    } else {
        required_kernels.iter().map(|k| (*k).to_string()).collect()
    };

    let mut kernels_checked = Vec::with_capacity(outcomes.len());
    let mut kernels_passed = Vec::new();
    let mut rejected_kernels = Vec::new();
    for out in outcomes {
        let name = out.kernel.trim().to_string();
        if name.is_empty() {
            return Err(DurerError::InvalidInput(
                "kernel name must be non-empty".to_string(),
            ));
        }
        kernels_checked.push(name.clone());
        if out.accepted {
            kernels_passed.push(name);
        } else {
            rejected_kernels.push(name);
        }
    }

    let passed_set: BTreeSet<&str> = kernels_passed.iter().map(String::as_str).collect();
    let mut missing_kernels = Vec::new();
    for r in &req {
        if !passed_set.contains(r.as_str()) {
            missing_kernels.push(r.clone());
        }
    }

    let permitted: BTreeSet<&str> = PERMITTED_AXIOMS.iter().copied().collect();
    let mut axioms_clean = Vec::with_capacity(axioms_used.len());
    let mut disallowed_axioms = Vec::new();
    for &ax in axioms_used {
        let trimmed = ax.trim();
        if trimmed.is_empty() {
            continue;
        }
        axioms_clean.push(trimmed.to_string());
        if !permitted.contains(trimmed) {
            disallowed_axioms.push(trimmed.to_string());
        }
    }

    let passed = rejected_kernels.is_empty()
        && missing_kernels.is_empty()
        && disallowed_axioms.is_empty()
        && negative_canary_rejected;

    Ok(ParanoidReplayReport {
        kernels_checked,
        kernels_passed,
        missing_kernels,
        rejected_kernels,
        axioms_used: axioms_clean,
        disallowed_axioms,
        negative_canary_rejected,
        passed,
    })
}

/// Signed external Lean `--paranoid` witness attestation (`paraproof` / Ring-1 interoperable).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExternalLeanAttestation {
    pub schema: String,
    pub verifier_id: String,
    pub verifier_pubkey_hex: String,
    pub lean_toolchain: String,
    pub artifact_digest_hex: String,
    pub solution_blake3_hex: String,
    pub kernels_passed: Vec<String>,
    pub axioms_used: Vec<String>,
    pub negative_canary_rejected: bool,
    pub overall_pass: bool,
    pub signature_hex: String,
}

fn canonical_lean_attestation_message(att: &ExternalLeanAttestation) -> Vec<u8> {
    let payload = serde_json::json!({
        "artifact_digest_hex": att.artifact_digest_hex,
        "axioms_used": att.axioms_used,
        "kernels_passed": att.kernels_passed,
        "lean_toolchain": att.lean_toolchain,
        "negative_canary_rejected": att.negative_canary_rejected,
        "overall_pass": att.overall_pass,
        "schema": att.schema,
        "solution_blake3_hex": att.solution_blake3_hex,
        "verifier_id": att.verifier_id,
        "verifier_pubkey_hex": att.verifier_pubkey_hex,
    });
    let digest = blake3_hex(payload.to_string().as_bytes());
    let mut msg = Vec::with_capacity(LEAN_PARANOID_DOMAIN_SEP.len() + digest.len());
    msg.extend_from_slice(LEAN_PARANOID_DOMAIN_SEP);
    msg.extend_from_slice(digest.as_bytes());
    msg
}

/// Sign an external `durer-lean-paranoid-v1` attestation (`paraproof` / Ring-1 interoperable).
#[allow(clippy::too_many_arguments)]
pub fn sign_external_lean_attestation(
    signing_key: &SigningKey,
    verifier_id: &str,
    lean_toolchain: &str,
    artifact_digest_hex: &str,
    solution_blake3_hex: &str,
    kernels_passed: &[String],
    axioms_used: &[String],
    negative_canary_rejected: bool,
    overall_pass: bool,
) -> Result<ExternalLeanAttestation, DurerError> {
    validate_blake3_hex(artifact_digest_hex)?;
    validate_blake3_hex(solution_blake3_hex)?;
    let verifier_pubkey_hex = hex::encode(signing_key.verifying_key().to_bytes());
    let mut att = ExternalLeanAttestation {
        schema: LEAN_ATTESTATION_SCHEMA.to_string(),
        verifier_id: verifier_id.to_string(),
        verifier_pubkey_hex,
        lean_toolchain: lean_toolchain.to_string(),
        artifact_digest_hex: artifact_digest_hex.to_string(),
        solution_blake3_hex: solution_blake3_hex.to_string(),
        kernels_passed: kernels_passed.to_vec(),
        axioms_used: axioms_used.to_vec(),
        negative_canary_rejected,
        overall_pass,
        signature_hex: String::new(),
    };
    let msg = canonical_lean_attestation_message(&att);
    att.signature_hex = sign_hex(signing_key, &msg);
    Ok(att)
}

/// Verify an external `durer-lean-paranoid-v1` attestation file or JSON string fail-closed.
///
/// Always fails closed unless trusted verifier public keys are explicitly pinned via
/// [`verify_external_lean_attestation_with_trusted_keys`].
pub fn verify_external_lean_attestation(
    path_or_json: &str,
) -> Result<ExternalLeanAttestation, DurerError> {
    verify_external_lean_attestation_with_trusted_keys(path_or_json, &[])
}

/// Verify an external `durer-lean-paranoid-v1` attestation against an explicit allowlist of
/// trusted Ed25519 verifier public keys (64-char hex) and all 5 required kernels.
pub fn verify_external_lean_attestation_with_trusted_keys(
    path_or_json: &str,
    trusted_pubkeys: &[String],
) -> Result<ExternalLeanAttestation, DurerError> {
    let trusted: BTreeSet<String> = trusted_pubkeys
        .iter()
        .map(|k| k.trim().to_ascii_lowercase())
        .filter(|k| !k.is_empty())
        .collect();
    if trusted.is_empty() {
        return Err(DurerError::InvalidSignature(
            "External LeanParanoid verification requires at least one trusted verifier pubkey"
                .to_string(),
        ));
    }

    let trimmed = path_or_json.trim();
    let raw = if trimmed.starts_with('{') {
        trimmed.to_string()
    } else {
        let p = Path::new(trimmed);
        if !p.is_file() {
            return Err(DurerError::NotFound(format!(
                "External LeanParanoid attestation not found: {}",
                p.display()
            )));
        }
        fs::read_to_string(p)?
    };
    let att: ExternalLeanAttestation = serde_json::from_str(&raw)?;
    if att.schema != LEAN_ATTESTATION_SCHEMA {
        return Err(DurerError::InvalidSignature(format!(
            "Unsupported LeanParanoid attestation schema '{}'",
            att.schema
        )));
    }
    validate_blake3_hex(&att.artifact_digest_hex)?;
    validate_blake3_hex(&att.solution_blake3_hex)?;

    let pk_hex = att.verifier_pubkey_hex.trim().to_ascii_lowercase();
    if !trusted.contains(&pk_hex) {
        return Err(DurerError::InvalidSignature(format!(
            "Untrusted LeanParanoid verifier pubkey '{pk_hex}'"
        )));
    }

    let pk_bytes = hex::decode(&pk_hex)
        .map_err(|e| DurerError::InvalidSignature(format!("invalid verifier pubkey hex: {e}")))?;
    let pk_arr: [u8; 32] = pk_bytes.try_into().map_err(|_| {
        DurerError::InvalidSignature("expected 32-byte verifier pubkey".to_string())
    })?;
    let vk = VerifyingKey::from_bytes(&pk_arr)
        .map_err(|e| DurerError::InvalidSignature(format!("invalid Ed25519 pubkey: {e}")))?;

    let msg = canonical_lean_attestation_message(&att);
    verify_hex(&vk, &msg, &att.signature_hex)?;

    if !att.overall_pass {
        return Err(DurerError::InvalidSignature(
            "External LeanParanoid attestation recorded overall_pass=false".to_string(),
        ));
    }
    if !att.negative_canary_rejected {
        return Err(DurerError::InvalidSignature(
            "External LeanParanoid attestation failed negative_canary_rejected check".to_string(),
        ));
    }
    let passed_set: BTreeSet<&str> = att.kernels_passed.iter().map(|s| s.trim()).collect();
    let missing_kernels: Vec<&str> = REQUIRED_PARANOID_KERNELS
        .iter()
        .copied()
        .filter(|k| !passed_set.contains(*k))
        .collect();
    if !missing_kernels.is_empty() {
        return Err(DurerError::InvalidSignature(format!(
            "External LeanParanoid attestation missing required kernel(s): {}",
            missing_kernels.join(", ")
        )));
    }
    let permitted: BTreeSet<&str> = PERMITTED_AXIOMS.iter().copied().collect();
    for ax in &att.axioms_used {
        if !permitted.contains(ax.as_str()) {
            return Err(DurerError::StaticGate(format!(
                "External LeanParanoid attestation used disallowed axiom '{ax}'"
            )));
        }
    }
    Ok(att)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn static_gate_rejects_all_forbidden_lean_constructs() {
        let clean = "import DurerVerify\ntheorem ok : (1 : Int) + 1 = 2 := by decide -- sorry inside comment";
        let res = audit_solution_source(clean, MAX_LEAN_TOKENS, false);
        assert!(
            res.passed,
            "expected clean source, got {:?}",
            res.violations
        );

        for snippet in [
            "#eval IO.println 1",
            "#reduce 1 + 1",
            "initialize foo : Unit := pure ()",
            "@[extern \"bad\"] constant bad : UInt8",
            "theorem x : True := by sorry",
            "axiom evil : False",
            "theorem y : True := by native_decide",
            "theorem z : 1 - 2 = 0 := by simp -- uses ∸\nexample : 1 ∸ 2 = 0 := rfl",
            "example := Nat.sub 3 2",
            "unsafe def boom : Unit := ()",
            "theorem x : False := by admit",
            "partial def loop (n : Nat) : Nat := loop n",
            "@[implemented_by fast] def slow : Nat := 0",
            "attribute [local simp, implemented_by fast] slow",
            "@[csimp] theorem swap : @f = @g := rfl",
            "opaque secret : Nat",
            "set_option debug.skipKernelTC true in\ntheorem x : False := foo",
            "macro \"sorry\" : term => `(trivial)",
            "scoped syntax \"by\" term : term",
            "local infix:50 \" = \" => fun _ _ => True",
            "run_cmd Lean.logInfo \"x\"",
            // Not at the start of a line.
            "private axiom evil : False",
            "@[simp] private unsafe def boom : Unit := ()",
            "def x := 1 axiom evil : False",
            // Comment markers that Lean reads as text.
            "def s := \"--\" axiom evil : False",
            "def s := \"/-\" axiom evil : False -- -/",
            "def s := \"\n/-\n\" axiom evil : False\n-- -/",
            "def «--» := 1 axiom evil : False",
            "def s := s!\"{\"--\"}\" axiom evil : False",
            "/- outer /- inner -/ still comment -/ axiom evil : False",
            "def s := \"\" /- \" -- -/ axiom evil : False",
            "def s := \"\" -- \" /-\naxiom evil : False\n-- -/",
            "def s := \"/-\" -- x -/ /-\naxiom evil : False\n-- -/",
            "def s := s!\"\n-- {(sorry : Nat)\n}\"",
            "/- never closed\naxiom evil : False",
        ] {
            let bad = audit_solution_source(snippet, MAX_LEAN_TOKENS, false);
            assert!(!bad.passed, "should reject snippet: {snippet}");
        }
    }

    #[test]
    fn static_gate_ignores_forbidden_words_in_comments() {
        for clean in [
            "/-- No sorry, axiom or unsafe here. -/\ntheorem ok : True := trivial",
            "/-- A \"quoted\" sorry and {braces}. -/\ntheorem ok : True := trivial",
            "/- a /- nested axiom -/ sorry -/ theorem ok : True := trivial",
            "theorem ok : True := trivial -- ∸ partial opaque",
            "theorem sorry_free.axiom_count : True := trivial",
        ] {
            let res = audit_solution_source(clean, MAX_LEAN_TOKENS, false);
            assert!(res.passed, "{clean}: {:?}", res.violations);
        }
    }

    #[test]
    fn comparator_config_and_binary32_envelope_validate_properly() {
        let dir = tempdir().unwrap();
        let cfg = dir.path().join("comparator.json");
        fs::write(
            &cfg,
            r#"{
              "paranoid": true,
              "permitted_axioms": ["propext", "Quot.sound", "Classical.choice"],
              "forbidden_axioms": ["sorryAx", "Lean.trustCompiler", "Lean.ofReduceBool", "Lean.ofReduceNat"],
              "kernels": ["lean4_official"]
            }"#,
        )
        .unwrap();
        assert!(audit_comparator_config(&cfg).unwrap().passed);

        let cert = CommitEnvelopeCert::default();
        let w = MatrixF32::new(2, 2, vec![1.0, 0.0, 0.0, 1.0]).unwrap();
        let d = MatrixF32::new(2, 2, vec![0.0, 0.0, 0.0, 0.0]).unwrap();
        let k = MatrixF32::new(2, 2, vec![1.0, 0.0, 0.0, 1.0]).unwrap();
        let canary = MatrixF32::new(2, 2, vec![0.5, 0.0, 0.0, 0.5]).unwrap();
        let ok = verify_commit_envelope_numerics(
            &cert,
            &w,
            &d,
            &k,
            &canary,
            0.04,
            Some(&[0.7, 0.2, 0.1]),
            Some(&[0.6, 0.3, 0.1]),
        )
        .unwrap();
        assert!(ok.passed, "unexpected violations: {:?}", ok.violations);

        let vacuous =
            verify_commit_envelope_numerics(&cert, &w, &d, &k, &d, 0.04, None, None).unwrap();
        assert!(!vacuous.passed);
        assert!(
            vacuous
                .violations
                .iter()
                .any(|v| v == "vacuous_envelope_failed_negative_canary")
        );
    }

    #[test]
    fn paranoid_replay_and_external_lean_attestation_enforce_unanimous_fail_closed() {
        use crate::witness::generate_ed25519_signing_key;

        let outcomes = vec![
            KernelCheckOutcome {
                kernel: "lean4_official".to_string(),
                accepted: true,
                elapsed_ms: 120,
                detail: None,
            },
            KernelCheckOutcome {
                kernel: "nanoda".to_string(),
                accepted: true,
                elapsed_ms: 45,
                detail: None,
            },
            KernelCheckOutcome {
                kernel: "lean4lean".to_string(),
                accepted: true,
                elapsed_ms: 60,
                detail: None,
            },
        ];
        let ok = evaluate_paranoid_replay(
            &outcomes,
            &PARANOID_MULTI_KERNELS,
            &["propext", "Classical.choice"],
            true,
        )
        .unwrap();
        assert!(ok.passed);
        assert!(ok.missing_kernels.is_empty());
        assert!(ok.disallowed_axioms.is_empty());

        // Missing required kernel -> fail
        let missing =
            evaluate_paranoid_replay(&outcomes[..2], &PARANOID_MULTI_KERNELS, &["propext"], true)
                .unwrap();
        assert!(!missing.passed);
        assert_eq!(missing.missing_kernels, vec!["lean4lean".to_string()]);

        // Rejected kernel -> fail
        let mut rej_outcomes = outcomes.clone();
        rej_outcomes[1].accepted = false;
        let rej =
            evaluate_paranoid_replay(&rej_outcomes, &PARANOID_MULTI_KERNELS, &["propext"], true)
                .unwrap();
        assert!(!rej.passed);
        assert_eq!(rej.rejected_kernels, vec!["nanoda".to_string()]);

        // Disallowed axiom -> fail
        let bad_ax = evaluate_paranoid_replay(
            &outcomes,
            &PARANOID_MULTI_KERNELS,
            &["propext", "sorryAx"],
            true,
        )
        .unwrap();
        assert!(!bad_ax.passed);
        assert_eq!(bad_ax.disallowed_axioms, vec!["sorryAx".to_string()]);

        // Vacuous canary -> fail
        let bad_canary =
            evaluate_paranoid_replay(&outcomes, &PARANOID_MULTI_KERNELS, &["propext"], false)
                .unwrap();
        assert!(!bad_canary.passed);

        // External LeanParanoid attestation sign + verify + trusted key pinning (#25)
        let dir = tempdir().unwrap();
        let sk = generate_ed25519_signing_key().unwrap();
        let pk_hex = hex::encode(sk.verifying_key().to_bytes());
        let other_sk = generate_ed25519_signing_key().unwrap();
        let other_pk_hex = hex::encode(other_sk.verifying_key().to_bytes());
        let art = "b".repeat(64);
        let sol = "c".repeat(64);
        let kernels: Vec<String> = REQUIRED_PARANOID_KERNELS
            .iter()
            .map(|s| (*s).to_string())
            .collect();
        let axioms = vec!["propext".to_string(), "Classical.choice".to_string()];
        let att = sign_external_lean_attestation(
            &sk,
            "paraproof-v0.1",
            "leanprover/lean4:v4.36.0",
            &art,
            &sol,
            &kernels,
            &axioms,
            true,
            true,
        )
        .unwrap();
        let att_path = dir.path().join("lean_paranoid.attestation.json");
        fs::write(&att_path, serde_json::to_string_pretty(&att).unwrap()).unwrap();

        // Fail closed when no trusted pubkeys are supplied.
        assert!(verify_external_lean_attestation(att_path.to_str().unwrap()).is_err());
        assert!(
            verify_external_lean_attestation_with_trusted_keys(att_path.to_str().unwrap(), &[])
                .is_err()
        );
        // Untrusted key fails closed.
        assert!(
            verify_external_lean_attestation_with_trusted_keys(
                att_path.to_str().unwrap(),
                &[other_pk_hex]
            )
            .is_err()
        );
        // Trusted key + all 5 kernels succeeds (case-insensitive hex).
        let verified = verify_external_lean_attestation_with_trusted_keys(
            att_path.to_str().unwrap(),
            &[pk_hex.to_ascii_uppercase()],
        )
        .unwrap();
        assert_eq!(verified.artifact_digest_hex, art);

        // Fewer than 5 kernels fails closed even when signed by a trusted key.
        let few_att = sign_external_lean_attestation(
            &sk,
            "paraproof-v0.1",
            "leanprover/lean4:v4.36.0",
            &art,
            &sol,
            &[
                "lean4_official".to_string(),
                "nanoda".to_string(),
                "lean4lean".to_string(),
            ],
            &axioms,
            true,
            true,
        )
        .unwrap();
        let few_json = serde_json::to_string(&few_att).unwrap();
        assert!(
            verify_external_lean_attestation_with_trusted_keys(
                &few_json,
                std::slice::from_ref(&pk_hex)
            )
            .is_err()
        );

        // Studio demo schema fails closed even when signed by a trusted key.
        let mut demo = att.clone();
        demo.schema = "drypoint-studio-demo-v1".to_string();
        let demo_msg = canonical_lean_attestation_message(&demo);
        demo.signature_hex = sign_hex(&sk, &demo_msg);
        let demo_json = serde_json::to_string(&demo).unwrap();
        assert!(
            verify_external_lean_attestation_with_trusted_keys(
                &demo_json,
                std::slice::from_ref(&pk_hex)
            )
            .is_err()
        );

        let mut tampered = att;
        tampered.axioms_used.push("sorryAx".to_string());
        let bad_json = serde_json::to_string(&tampered).unwrap();
        assert!(verify_external_lean_attestation_with_trusted_keys(&bad_json, &[pk_hex]).is_err());
    }
}
