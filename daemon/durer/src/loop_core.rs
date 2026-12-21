use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use crate::attestation::blake3_hex;
use crate::error::DurerError;
use crate::stats::DEFAULT_KL_BUDGET;

/// Append-only JSONL loop ledger for crash-safe resumption of `durer loop`.
#[derive(Debug, Clone)]
pub struct LoopLedger {
    pub path: PathBuf,
}

impl LoopLedger {
    /// Initialize a ledger at `path`, creating parent directories as needed.
    pub fn new(path: impl AsRef<Path>) -> Result<Self, DurerError> {
        let p = path.as_ref().to_path_buf();
        if let Some(parent) = p.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        Ok(Self { path: p })
    }

    /// Read all valid JSONL entries currently stored in `ledger.jsonl`.
    pub fn load_entries(&self) -> Result<Vec<Value>, DurerError> {
        if !self.path.exists() {
            return Ok(Vec::new());
        }
        let file = fs::File::open(&self.path)?;
        let reader = BufReader::new(file);
        let mut entries = Vec::new();
        for line_res in reader.lines() {
            let line = line_res?;
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            entries.push(serde_json::from_str(trimmed)?);
        }
        Ok(entries)
    }

    /// Return completed stage entries keyed by `(round, stage)` excluding `status == "failed"`.
    pub fn completed_map(&self) -> Result<BTreeMap<(i64, String), Value>, DurerError> {
        let mut out = BTreeMap::new();
        for entry in self.load_entries()? {
            if entry.get("status").and_then(Value::as_str) != Some("failed") {
                let round = entry.get("round").and_then(Value::as_i64).ok_or_else(|| {
                    DurerError::LedgerCorrupted("ledger entry missing integer 'round'".to_string())
                })?;
                let stage = entry
                    .get("stage")
                    .and_then(Value::as_str)
                    .ok_or_else(|| {
                        DurerError::LedgerCorrupted(
                            "ledger entry missing string 'stage'".to_string(),
                        )
                    })?
                    .to_string();
                out.insert((round, stage), entry);
            }
        }
        Ok(out)
    }

    /// Append one atomic JSONL record and flush immediately.
    pub fn record(
        &self,
        round_idx: i64,
        stage: &str,
        status: &str,
        metrics: Option<Value>,
        artifacts: Option<Value>,
    ) -> Result<Value, DurerError> {
        let mut obj = Map::new();
        obj.insert(
            "artifacts".into(),
            artifacts.unwrap_or_else(|| Value::Object(Map::new())),
        );
        obj.insert(
            "metrics".into(),
            metrics.unwrap_or_else(|| Value::Object(Map::new())),
        );
        obj.insert("round".into(), json!(round_idx));
        obj.insert("stage".into(), Value::String(stage.to_string()));
        obj.insert("status".into(), Value::String(status.to_string()));
        obj.insert("timestamp".into(), Value::String(utc_now_rfc3339()));

        let entry = Value::Object(obj);
        let mut line = serde_json::to_string(&entry)?;
        line.push('\n');

        let mut fh = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.path)?;
        fh.write_all(line.as_bytes())?;
        fh.flush()?;
        Ok(entry)
    }
}

/// Format current wall-clock time as ISO-8601 UTC (`YYYY-MM-DDTHH:MM:SS.ffffff+00:00`) via civil calendar math.
pub fn utc_now_rfc3339() -> String {
    let dur = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    let total_secs = dur.as_secs() as i64;
    let micros = dur.subsec_micros();
    let days = total_secs.div_euclid(86_400);
    let sod = total_secs.rem_euclid(86_400);
    let hour = sod / 3_600;
    let minute = (sod % 3_600) / 60;
    let second = sod % 60;

    // Howard Hinnant's civil_from_days algorithm (days since 1970-01-01).
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + if month <= 2 { 1 } else { 0 };

    format!("{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}.{micros:06}+00:00")
}

/// Selected intermediate checkpoint within the KL budget.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SelectedCheckpoint {
    pub step: i64,
    pub adapter_dir: String,
    pub anchor_kl: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub round_tv: Option<f64>,
}

/// Final checkpoint summary read from `summary.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FinalCheckpointInfo {
    pub adapter_dir: String,
    pub anchor_kl: Option<Value>,
}

/// Return the latest checkpoint step whose measured `anchor_kl <= kl_budget` and whose directory exists.
pub fn select_checkpoint(
    run_dir: &Path,
    kl_budget: f64,
) -> Result<Option<SelectedCheckpoint>, DurerError> {
    let metrics_path = run_dir.join("metrics.jsonl");
    if !metrics_path.exists() {
        return Ok(None);
    }
    let file = fs::File::open(&metrics_path)?;
    let reader = BufReader::new(file);
    let mut best: Option<SelectedCheckpoint> = None;

    for line_res in reader.lines() {
        let line = line_res?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let row: Value = serde_json::from_str(trimmed)?;
        let Some(kl_val) = row.get("anchor_kl").and_then(Value::as_f64) else {
            continue;
        };
        let step = row.get("step").and_then(Value::as_i64).ok_or_else(|| {
            DurerError::InvalidInput("metrics.jsonl row missing integer 'step'".to_string())
        })?;
        let ckpt_dir = run_dir.join(format!("step_{step:04}"));
        if kl_val <= kl_budget && ckpt_dir.is_dir() {
            let replace = match &best {
                None => true,
                Some(prev) => step > prev.step,
            };
            if replace {
                let round_tv = row
                    .get("round_tv")
                    .or_else(|| row.get("tv_vs_parent"))
                    .or_else(|| row.get("tv_vs_base"))
                    .and_then(Value::as_f64);
                best = Some(SelectedCheckpoint {
                    step,
                    adapter_dir: ckpt_dir.display().to_string(),
                    anchor_kl: kl_val,
                    round_tv,
                });
            }
        }
    }
    Ok(best)
}

/// Return the latest checkpoint step whose measured `round_tv <= tv_cap` and whose directory exists.
///
/// Checks `round_tv`, falling back to `tv_vs_parent` then `tv_vs_base`, matching the quantity
/// certified in `DurerVerify.MultiRoundEnvelope.total_tv_le_measured_chain` (PR-080).
pub fn select_checkpoint_by_tv(
    run_dir: &Path,
    tv_cap: f64,
) -> Result<Option<SelectedCheckpoint>, DurerError> {
    if !tv_cap.is_finite() || tv_cap < 0.0 {
        return Err(DurerError::InvalidInput(format!(
            "tv_cap must be finite and non-negative, got {tv_cap}"
        )));
    }
    let metrics_path = run_dir.join("metrics.jsonl");
    if !metrics_path.exists() {
        return Ok(None);
    }
    let file = fs::File::open(&metrics_path)?;
    let reader = BufReader::new(file);
    let mut best: Option<SelectedCheckpoint> = None;

    for line_res in reader.lines() {
        let line = line_res?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let row: Value = serde_json::from_str(trimmed)?;
        let Some(tv_val) = row
            .get("round_tv")
            .or_else(|| row.get("tv_vs_parent"))
            .or_else(|| row.get("tv_vs_base"))
            .and_then(Value::as_f64)
            .filter(|v| v.is_finite())
        else {
            continue;
        };
        let step = row.get("step").and_then(Value::as_i64).ok_or_else(|| {
            DurerError::InvalidInput("metrics.jsonl row missing integer 'step'".to_string())
        })?;
        let ckpt_dir = run_dir.join(format!("step_{step:04}"));
        if tv_val <= tv_cap && ckpt_dir.is_dir() {
            let replace = match &best {
                None => true,
                Some(prev) => step > prev.step,
            };
            if replace {
                let anchor_kl = row
                    .get("anchor_kl")
                    .and_then(Value::as_f64)
                    .unwrap_or(f64::NAN);
                best = Some(SelectedCheckpoint {
                    step,
                    adapter_dir: ckpt_dir.display().to_string(),
                    anchor_kl,
                    round_tv: Some(tv_val),
                });
            }
        }
    }
    Ok(best)
}

/// Return final checkpoint path and `last_anchor_kl` from `<run_dir>/summary.json`.
pub fn final_info(run_dir: &Path) -> Result<FinalCheckpointInfo, DurerError> {
    let summary_path = run_dir.join("summary.json");
    let raw = fs::read_to_string(&summary_path)?;
    let summary: Value = serde_json::from_str(&raw)?;
    Ok(FinalCheckpointInfo {
        adapter_dir: run_dir.join("final").display().to_string(),
        anchor_kl: summary.get("last_anchor_kl").cloned(),
    })
}

/// Run checkpoint selection and optionally write `<run_dir>/selection.json`.
pub fn build_selection_report(
    run_dir: &Path,
    kl_budget: f64,
    write_json: bool,
) -> Result<Value, DurerError> {
    let selected = select_checkpoint(run_dir, kl_budget)?;
    let final_ckpt = final_info(run_dir)?;
    let payload = json!({
        "kl_budget": kl_budget,
        "selected": selected,
        "final": final_ckpt,
    });
    if write_json {
        fs::write(
            run_dir.join("selection.json"),
            (serde_json::to_string_pretty(&payload)? + "\n").as_bytes(),
        )?;
    }
    Ok(payload)
}

fn gcd_i128(mut a: i128, mut b: i128) -> i128 {
    a = a.abs();
    b = b.abs();
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    if a == 0 { 1 } else { a }
}

/// Format a finite float as an exact Lean rational expression matching Python `Fraction(f"{val:.8f}").limit_denominator(100_000_000)`.
pub fn float_to_rational_expr(val: f64) -> Result<String, DurerError> {
    if !val.is_finite() {
        return Err(DurerError::InvalidInput(format!(
            "cannot convert non-finite float {val} to rational"
        )));
    }
    let formatted = format!("{val:.8}");
    let (neg, body) = if let Some(rest) = formatted.strip_prefix('-') {
        (true, rest)
    } else {
        (false, formatted.as_str())
    };
    let (int_str, frac_str) = body.split_once('.').unwrap_or((body, "0"));
    let int_part: i128 = int_str.parse().map_err(|_| {
        DurerError::InvalidInput(format!("unparsable float formatting {formatted}"))
    })?;
    let frac_part: i128 = frac_str.parse().map_err(|_| {
        DurerError::InvalidInput(format!("unparsable fraction formatting {formatted}"))
    })?;
    let scale: i128 = 100_000_000;
    let mut num = int_part * scale + frac_part;
    if neg && num != 0 {
        num = -num;
    }
    let g = gcd_i128(num, scale);
    let r_num = num / g;
    let r_den = scale / g;
    Ok(format!("({r_num} : ℚ) / ({r_den} : ℚ)"))
}

fn round_digits(val: f64, digits: i32) -> f64 {
    let factor = 10f64.powi(digits);
    (val * factor).round() / factor
}

/// Hash adapter non-metadata payload files using BLAKE3 (pure-Rust helper for certificate metrics).
pub fn collect_certificate_file_hashes(
    adapter_dir: &Path,
) -> Result<BTreeMap<String, String>, DurerError> {
    if !adapter_dir.is_dir() {
        return Err(DurerError::NotFound(format!(
            "Adapter directory not found: {}",
            adapter_dir.display()
        )));
    }
    let mut out = BTreeMap::new();
    fn walk(root: &Path, dir: &Path, out: &mut BTreeMap<String, String>) -> Result<(), DurerError> {
        let mut items: Vec<PathBuf> = Vec::new();
        for entry in fs::read_dir(dir)? {
            items.push(entry?.path());
        }
        items.sort();
        for p in items {
            if p.is_dir() {
                walk(root, &p, out)?;
            } else if p.is_file() {
                let fname = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
                if fname == "attestation.json" || fname == "durer.receipt.sig" {
                    continue;
                }
                let rel = p
                    .strip_prefix(root)
                    .map_err(|e| DurerError::InvalidInput(e.to_string()))?
                    .to_string_lossy()
                    .replace('\\', "/");
                out.insert(rel, blake3_hex(&fs::read(&p)?));
            }
        }
        Ok(())
    }
    walk(adapter_dir, adapter_dir, &mut out)?;
    Ok(out)
}

/// Evaluate certificate bounds and construct the canonical `durer-certificate-metrics-v1` JSON object.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_certificate_envelope(
    adapter_dir: &Path,
    spectral_bound: f64,
    file_hashes: &BTreeMap<String, String>,
    anchor_kl: Option<f64>,
    max_logit_shift: Option<f64>,
    kl_budget: Option<f64>,
    eta_spectral_max: f64,
    null_space_residual: f64,
    eps_null_max: f64,
) -> Value {
    let kl_budget = kl_budget.unwrap_or(DEFAULT_KL_BUDGET);
    let kl_ok = anchor_kl.is_some_and(|v| v.is_finite() && v <= kl_budget);
    let spectral_ok = spectral_bound.is_finite() && spectral_bound <= eta_spectral_max;
    let null_ok = null_space_residual.is_finite() && null_space_residual <= eps_null_max;
    let kl_upper = max_logit_shift.map(|s| round_digits(0.5 * s * s, 8));

    json!({
        "schema": "durer-certificate-metrics-v1",
        "adapter_dir": adapter_dir.display().to_string(),
        "adapter_files_blake3": file_hashes,
        "measured_spectral_bound": round_digits(spectral_bound, 8),
        "eta_spectral_max": eta_spectral_max,
        "measured_anchor_kl": anchor_kl.map(|v| round_digits(v, 8)),
        "kl_budget": kl_budget,
        "max_logit_shift": max_logit_shift.map(|v| round_digits(v, 8)),
        "kl_upper_from_logit_shift": kl_upper,
        "null_space_residual": round_digits(null_space_residual, 10),
        "eps_null_max": eps_null_max,
        "spectral_pass": spectral_ok,
        "kl_pass": kl_ok,
        "null_space_pass": null_ok,
        "envelope_pass": spectral_ok && kl_ok && null_ok,
    })
}

/// Escape a string for safe embedding as a Lean 4 string literal.
fn lean_string_literal(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            c if c.is_ascii_graphic() || c == ' ' => out.push(c),
            _ => {}
        }
    }
    out.push('"');
    out
}

fn is_blake3_hex(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

/// Emit a static-gate-compliant Lean 4 certificate checked against `DurerVerify.Gate`.
///
/// When `metrics` specifies `drift_envelope = "total_tv_le_measured_chain"` with finite
/// measured TV bounds, round count, anchor count, and 64-hex BLAKE3 digests for both the
/// adapter and evaluation cone (PR-046), emits a `SafeMeasuredTVCommit` certificate tied to
/// `DurerVerify.MultiRoundEnvelope.total_tv_le_measured_chain`. Otherwise emits the backward-
/// compatible `SafeWeightCommit` certificate.
pub fn generate_solution_lean(
    metrics: &Value,
    out_path: Option<&Path>,
) -> Result<String, DurerError> {
    let get_f64 = |key: &str| -> Result<f64, DurerError> {
        metrics
            .get(key)
            .and_then(Value::as_f64)
            .filter(|v| v.is_finite())
            .ok_or_else(|| DurerError::InvalidInput(format!("metrics missing float field '{key}'")))
    };

    let use_measured_tv = metrics.get("drift_envelope").and_then(Value::as_str)
        == Some("total_tv_le_measured_chain")
        && metrics
            .get("per_round_tv")
            .and_then(Value::as_f64)
            .is_some_and(f64::is_finite)
        && metrics
            .get("per_round_tv_cap")
            .and_then(Value::as_f64)
            .is_some_and(f64::is_finite)
        && metrics
            .get("total_drift_tv_cap")
            .and_then(Value::as_f64)
            .is_some_and(f64::is_finite)
        && metrics
            .get("tv_vs_base")
            .and_then(Value::as_f64)
            .is_some_and(f64::is_finite)
        && metrics
            .get("rounds_completed")
            .and_then(Value::as_u64)
            .is_some()
        && metrics.get("n_anchors").and_then(Value::as_u64).is_some()
        && metrics
            .get("adapter_blake3")
            .and_then(Value::as_str)
            .is_some_and(is_blake3_hex)
        && metrics
            .get("eval_cone_blake3")
            .and_then(Value::as_str)
            .is_some_and(is_blake3_hex);

    let source = if use_measured_tv {
        let spec_q = float_to_rational_expr(get_f64("measured_spectral_bound")?.max(0.0))?;
        let eta_q = float_to_rational_expr(get_f64("eta_spectral_max")?)?;
        let null_q = float_to_rational_expr(get_f64("null_space_residual")?.max(0.0))?;
        let eps_null_q = float_to_rational_expr(get_f64("eps_null_max")?)?;
        let round_tv_q = float_to_rational_expr(get_f64("per_round_tv")?.max(0.0))?;
        let round_tv_cap_q = float_to_rational_expr(get_f64("per_round_tv_cap")?)?;
        let total_tv_q = float_to_rational_expr(get_f64("tv_vs_base")?.max(0.0))?;
        let total_tv_cap_q = float_to_rational_expr(get_f64("total_drift_tv_cap")?)?;
        let rounds_completed = metrics
            .get("rounds_completed")
            .and_then(Value::as_u64)
            .unwrap_or(1);
        let n_anchors = metrics
            .get("n_anchors")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let min_anchors = metrics
            .get("min_anchors")
            .and_then(Value::as_u64)
            .unwrap_or(n_anchors.min(512));
        let max_rounds = metrics
            .get("max_rounds")
            .and_then(Value::as_u64)
            .unwrap_or(rounds_completed);
        let adapter_hex = metrics["adapter_blake3"].as_str().unwrap_or("");
        let eval_cone_hex = metrics["eval_cone_blake3"].as_str().unwrap_or("");
        let adapter_lit = lean_string_literal(adapter_hex);
        let cone_lit = lean_string_literal(eval_cone_hex);

        format!(
            "import DurerVerify.Challenge\n\
import DurerVerify.MultiRoundEnvelope\n\
import Mathlib.Tactic.NormNum\n\
import Mathlib.Tactic.Linarith\n\
\n\
/-!\n\
Auto-generated measured-TV certificate checked against `DurerVerify.Gate.SafeMeasuredTVCommit`\n\
and `DurerVerify.MultiRoundEnvelope.total_tv_le_measured_chain` (PR-046).\n\
All numeric obligations are stated over exact signed rationals `ℚ` and bind both the\n\
adapter BLAKE3 digest and the evaluation-cone BLAKE3 digest.\n\
-/\n\
\n\
namespace DurerVerify.Solution\n\
\n\
open DurerVerify.Gate\n\
\n\
def candidateTvEnvelope : MeasuredTVEnvelope where\n  \
  etaSpectralMax := {eta_q}\n  \
  epsNullFp32Max := {eps_null_q}\n  \
  perRoundTvCap := {round_tv_cap_q}\n  \
  totalDriftTvCap := {total_tv_cap_q}\n  \
  minAnchors := {min_anchors}\n  \
  maxRounds := {max_rounds}\n\
\n\
def candidateTvMetrics : MeasuredTVCandidate where\n  \
  spectralBound := {spec_q}\n  \
  nullResidual := {null_q}\n  \
  roundTv := {round_tv_q}\n  \
  totalTv := {total_tv_q}\n  \
  roundsCompleted := {rounds_completed}\n  \
  nAnchors := {n_anchors}\n  \
  adapterDigestBlake3 := {adapter_lit}\n  \
  evalConeBlake3 := {cone_lit}\n\
\n\
def badTvCanaryMetrics : MeasuredTVCandidate where\n  \
  spectralBound := candidateTvEnvelope.etaSpectralMax + 1\n  \
  nullResidual := candidateTvEnvelope.epsNullFp32Max + 1\n  \
  roundTv := candidateTvEnvelope.perRoundTvCap + 1\n  \
  totalTv := candidateTvEnvelope.totalDriftTvCap + 1\n  \
  roundsCompleted := candidateTvEnvelope.maxRounds + 1\n  \
  nAnchors := 0\n  \
  adapterDigestBlake3 := \"\"\n  \
  evalConeBlake3 := \"\"\n\
\n\
theorem candidate_commit_safe :\n    \
    SafeMeasuredTVCommit candidateTvEnvelope candidateTvMetrics := by\n  \
  unfold SafeMeasuredTVCommit candidateTvEnvelope candidateTvMetrics\n  \
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩\n  \
  · norm_num\n  \
  · norm_num\n  \
  · norm_num\n  \
  · norm_num\n  \
  · norm_num\n  \
  · norm_num\n  \
  · decide\n  \
  · decide\n\
\n\
theorem candidate_chain_bounded {{tv : ℕ → ℝ}} {{totalTV : ℝ}}\n    \
    (hround : ∀ r, r < candidateTvMetrics.roundsCompleted → tv r ≤ (candidateTvEnvelope.perRoundTvCap : ℝ))\n    \
    (htri : totalTV ≤ (Finset.range candidateTvMetrics.roundsCompleted).sum tv) :\n    \
    totalTV ≤ (candidateTvEnvelope.totalDriftTvCap : ℝ) := by\n  \
  have hchain := DurerVerify.MultiRoundEnvelope.total_tv_le_measured_chain hround htri\n  \
  have hcap : (candidateTvMetrics.roundsCompleted : ℝ) * (candidateTvEnvelope.perRoundTvCap : ℝ)\n      \
      ≤ (candidateTvEnvelope.totalDriftTvCap : ℝ) := by\n    \
    unfold candidateTvMetrics candidateTvEnvelope\n    \
    norm_num\n  \
  linarith\n\
\n\
theorem candidate_rejects_bad_canary :\n    \
    ¬ SafeMeasuredTVCommit candidateTvEnvelope badTvCanaryMetrics := by\n  \
  intro h\n  \
  have hbad : badTvCanaryMetrics.roundTv ≤ candidateTvEnvelope.perRoundTvCap := h.2.2.1.2\n  \
  dsimp [badTvCanaryMetrics, candidateTvEnvelope] at hbad\n  \
  norm_num at hbad\n\
\n\
end DurerVerify.Solution\n"
        )
    } else {
        let kl_val = metrics
            .get("measured_anchor_kl")
            .and_then(Value::as_f64)
            .filter(|v| v.is_finite())
            .ok_or_else(|| {
                DurerError::InvalidInput(
                    "Cannot generate Solution.lean without finite measured_anchor_kl".to_string(),
                )
            })?;

        let spec_q = float_to_rational_expr(get_f64("measured_spectral_bound")?.max(0.0))?;
        let eta_q = float_to_rational_expr(get_f64("eta_spectral_max")?)?;
        let kl_q = float_to_rational_expr(kl_val.max(0.0))?;
        let kl_budget_val = get_f64("kl_budget")?;
        let kl_budget_q = float_to_rational_expr(kl_budget_val)?;
        let null_q = float_to_rational_expr(get_f64("null_space_residual")?.max(0.0))?;
        let eps_null_q = float_to_rational_expr(get_f64("eps_null_max")?)?;
        let shift_val = metrics
            .get("max_logit_shift")
            .and_then(Value::as_f64)
            .unwrap_or(0.0)
            .max(0.0);
        let shift_q = float_to_rational_expr(shift_val)?;
        let eps_logit_q = float_to_rational_expr((2.0 * kl_budget_val).sqrt())?;

        format!(
            "import DurerVerify.Challenge\n\
import Mathlib.Tactic.NormNum\n\
\n\
/-!\n\
Auto-generated per-candidate numerical certificate checked against `DurerVerify.Gate`.\n\
All obligations are stated over signed rationals `ℚ` with exact `norm_num` closure.\n\
-/\n\
\n\
namespace DurerVerify.Solution\n\
\n\
open DurerVerify.Gate\n\
\n\
def candidateEnvelope : CommitEnvelope where\n  \
  etaSpectralMax := {eta_q}\n  \
  epsNullFp32Max := {eps_null_q}\n  \
  epsLogitInfMax := {eps_logit_q}\n  \
  klStepBudgetNats := {kl_budget_q}\n\
\n\
def candidateMetrics : CandidateMetrics where\n  \
  spectralBound := {spec_q}\n  \
  nullResidual := {null_q}\n  \
  anchorKl := {kl_q}\n  \
  maxLogitShift := {shift_q}\n\
\n\
def badCanaryMetrics : CandidateMetrics where\n  \
  spectralBound := candidateEnvelope.etaSpectralMax + 1\n  \
  nullResidual := candidateEnvelope.epsNullFp32Max + 1\n  \
  anchorKl := candidateEnvelope.klStepBudgetNats + 1\n  \
  maxLogitShift := candidateEnvelope.epsLogitInfMax + 1\n\
\n\
theorem candidate_commit_safe :\n    \
    SafeWeightCommit candidateEnvelope candidateMetrics := by\n  \
  unfold SafeWeightCommit candidateEnvelope candidateMetrics\n  \
  norm_num\n\
\n\
theorem candidate_rejects_bad_canary :\n    \
    ¬ SafeWeightCommit candidateEnvelope badCanaryMetrics := by\n  \
  intro h\n  \
  have hbad : badCanaryMetrics.nullResidual ≤ candidateEnvelope.epsNullFp32Max := h.2.1.2\n  \
  dsimp [badCanaryMetrics, candidateEnvelope] at hbad\n  \
  norm_num at hbad\n\
\n\
end DurerVerify.Solution\n"
        )
    };

    if let Some(dest) = out_path {
        if let Some(parent) = dest.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        fs::write(dest, source.as_bytes())?;
    }
    Ok(source)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::static_gate::{MAX_LEAN_TOKENS, audit_solution_source};
    use tempfile::tempdir;

    #[test]
    fn ledger_checkpoint_and_solution_lean_roundtrip() {
        let dir = tempdir().unwrap();
        let ledger = LoopLedger::new(dir.path().join("ledger.jsonl")).unwrap();
        ledger
            .record(1, "base_eval", "ok", Some(json!({"acc": 0.4})), None)
            .unwrap();
        ledger.record(1, "train", "failed", None, None).unwrap();
        let completed = ledger.completed_map().unwrap();
        assert!(completed.contains_key(&(1, "base_eval".to_string())));
        assert!(!completed.contains_key(&(1, "train".to_string())));

        let run_dir = dir.path().join("train_run");
        fs::create_dir_all(run_dir.join("step_0010")).unwrap();
        fs::create_dir_all(run_dir.join("step_0020")).unwrap();
        fs::write(
            run_dir.join("metrics.jsonl"),
            "{\"step\":10,\"anchor_kl\":0.001}\n{\"step\":20,\"anchor_kl\":0.01}\n",
        )
        .unwrap();
        fs::write(run_dir.join("summary.json"), "{\"last_anchor_kl\":0.01}\n").unwrap();

        let sel = select_checkpoint(&run_dir, 0.003362).unwrap().unwrap();
        assert_eq!(sel.step, 10);
        assert!(select_checkpoint(&run_dir, 0.0005).unwrap().is_none());

        assert_eq!(
            float_to_rational_expr(0.0012).unwrap(),
            "(3 : ℚ) / (2500 : ℚ)"
        );
        let ad_dir = dir.path().join("adapter");
        fs::create_dir_all(&ad_dir).unwrap();
        fs::write(ad_dir.join("tinylora.json"), "{}").unwrap();
        let hashes = collect_certificate_file_hashes(&ad_dir).unwrap();
        let metrics = evaluate_certificate_envelope(
            &ad_dir,
            0.005,
            &hashes,
            Some(0.0012),
            Some(0.04),
            Some(0.003362),
            0.05,
            0.0,
            1e-5,
        );
        assert_eq!(metrics["envelope_pass"], true);

        let sol_src =
            generate_solution_lean(&metrics, Some(&dir.path().join("Solution.lean"))).unwrap();
        assert!(sol_src.contains("(3 : ℚ) / (2500 : ℚ)"));
        let audit = audit_solution_source(&sol_src, MAX_LEAN_TOKENS, false);
        assert!(audit.passed, "violations: {:?}", audit.violations);
    }

    #[test]
    fn select_checkpoint_by_tv_and_measured_tv_solution() {
        let dir = tempdir().unwrap();
        let run_dir = dir.path().join("tv_run");
        for step in [10, 20, 30] {
            fs::create_dir_all(run_dir.join(format!("step_{step:04}"))).unwrap();
        }
        fs::write(
            run_dir.join("metrics.jsonl"),
            concat!(
                "{\"step\":10,\"anchor_kl\":0.10,\"round_tv\":0.02}\n",
                "{\"step\":20,\"anchor_kl\":0.25,\"tv_vs_parent\":0.055}\n",
                "{\"step\":30,\"anchor_kl\":0.40,\"round_tv\":0.09}\n"
            ),
        )
        .unwrap();

        let sel = select_checkpoint_by_tv(&run_dir, 0.068).unwrap().unwrap();
        assert_eq!(sel.step, 20);
        assert_eq!(sel.round_tv, Some(0.055));
        assert!(select_checkpoint_by_tv(&run_dir, 0.01).unwrap().is_none());

        // Fallback to tv_vs_base when round_tv / tv_vs_parent absent.
        let base_dir = dir.path().join("tv_base_run");
        fs::create_dir_all(base_dir.join("step_0005")).unwrap();
        fs::write(
            base_dir.join("metrics.jsonl"),
            "{\"step\":5,\"anchor_kl\":0.05,\"tv_vs_base\":0.03}\n",
        )
        .unwrap();
        let sel_base = select_checkpoint_by_tv(&base_dir, 0.04).unwrap().unwrap();
        assert_eq!(sel_base.step, 5);
        assert_eq!(sel_base.round_tv, Some(0.03));

        // Legacy metrics with no TV field returns None.
        let legacy_dir = dir.path().join("legacy_run");
        fs::create_dir_all(legacy_dir.join("step_0005")).unwrap();
        fs::write(
            legacy_dir.join("metrics.jsonl"),
            "{\"step\":5,\"anchor_kl\":0.01}\n",
        )
        .unwrap();
        assert!(
            select_checkpoint_by_tv(&legacy_dir, 0.05)
                .unwrap()
                .is_none()
        );

        // Measured-TV Solution.lean certificate passes static gate and binds digests.
        let hex = "a".repeat(64);
        let cone = "b".repeat(64);
        let tv_metrics = json!({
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
            "adapter_blake3": hex,
            "eval_cone_blake3": cone,
        });
        let tv_sol = generate_solution_lean(&tv_metrics, None).unwrap();
        assert!(tv_sol.contains("SafeMeasuredTVCommit"));
        assert!(tv_sol.contains("total_tv_le_measured_chain"));
        assert!(tv_sol.contains(&hex));
        assert!(tv_sol.contains(&cone));
        let audit = audit_solution_source(&tv_sol, MAX_LEAN_TOKENS, false);
        assert!(audit.passed, "violations: {:?}", audit.violations);
    }
}
