use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::error::DurerError;

/// Maximum token budget accepted by the out-of-process Lean 4 static scanner.
pub const MAX_LEAN_TOKENS: usize = 5_000_000;

/// IEEE-754 Binary32 unit roundoff `2^-24`.
pub const BINARY32_UNIT_ROUNDOFF: f64 = 1.0 / ((1_u64 << 24) as f64);

/// Strictly permitted Lean 4 standard axioms.
pub const PERMITTED_AXIOMS: [&str; 3] = ["Classical.choice", "Quot.sound", "propext"];

/// Required kernel checker name in `comparator.json`.
pub const REQUIRED_KERNELS: [&str; 1] = ["lean4_official"];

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

fn strip_lean_line_comments(source: &str) -> String {
    source
        .lines()
        .map(|line| match line.find("--") {
            Some(idx) => &line[..idx],
            None => line,
        })
        .collect::<Vec<_>>()
        .join("\n")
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

fn line_starts_with_any(line: &str, prefixes: &[&str]) -> bool {
    let trimmed = line.trim_start();
    for &p in prefixes {
        if let Some(rest) = trimmed.strip_prefix(p)
            && (rest.is_empty() || rest.starts_with(char::is_whitespace))
        {
            return true;
        }
    }
    false
}

fn has_extern_attribute(source: &str) -> bool {
    let mut start = 0;
    while let Some(pos) = source[start..].find("@[") {
        let abs = start + pos + 2;
        if let Some(close) = source[abs..].find(']') {
            let inner = &source[abs..abs + close];
            if contains_word(inner, "extern") {
                return true;
            }
        }
        start = abs;
    }
    false
}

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

    let stripped = strip_lean_line_comments(source);
    if contains_word(&stripped, "#eval")
        || stripped.contains("#eval ")
        || stripped.contains("#eval\n")
    {
        violations.push("eval_command".to_string());
    }
    if contains_word(&stripped, "#reduce")
        || stripped.contains("#reduce ")
        || stripped.contains("#reduce\n")
    {
        violations.push("reduce_command".to_string());
    }
    if stripped
        .lines()
        .any(|l| line_starts_with_any(l, &["initialize", "builtin_initialize"]))
    {
        violations.push("initialize_hook".to_string());
    }
    if has_extern_attribute(&stripped) {
        violations.push("extern_ffi".to_string());
    }
    if !allow_axioms_decl && contains_word(&stripped, "sorry") {
        violations.push("sorry_placeholder".to_string());
    }
    if contains_word(&stripped, "sorryAx") {
        violations.push("sorry_axiom".to_string());
    }
    if contains_word(&stripped, "native_decide") {
        violations.push("native_decide_tactic".to_string());
    }
    if contains_word(&stripped, "Lean.trustCompiler") {
        violations.push("trust_compiler_axiom".to_string());
    }
    if contains_word(&stripped, "Lean.ofReduceBool") {
        violations.push("reduce_bool_axiom".to_string());
    }
    if contains_word(&stripped, "Lean.ofReduceNat") {
        violations.push("reduce_nat_axiom".to_string());
    }
    if !allow_axioms_decl
        && stripped
            .lines()
            .any(|l| line_starts_with_any(l, &["axiom"]))
    {
        violations.push("raw_axiom_decl".to_string());
    }
    if stripped.lines().any(|l| {
        let t = l.trim_start();
        let after_local = t.strip_prefix("local").map_or(t, str::trim_start);
        line_starts_with_any(after_local, &["macro", "macro_rules", "syntax", "elab"])
    }) {
        violations.push("macro_hijack".to_string());
    }
    if stripped.lines().any(|l| {
        let t = l.trim_start();
        let after_local = t.strip_prefix("local").map_or(t, str::trim_start);
        line_starts_with_any(after_local, &["notation", "infixl", "infixr", "prefix"])
    }) {
        violations.push("notation_hijack".to_string());
    }
    if stripped.contains('∸') {
        violations.push("nat_monus_operator".to_string());
    }
    if contains_word(&stripped, "Nat.sub") {
        violations.push("nat_sub_call".to_string());
    }
    if stripped
        .lines()
        .any(|l| line_starts_with_any(l, &["unsafe"]))
    {
        violations.push("unsafe_decl".to_string());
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
        ] {
            let bad = audit_solution_source(snippet, MAX_LEAN_TOKENS, false);
            assert!(!bad.passed, "should reject snippet: {snippet}");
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
}
