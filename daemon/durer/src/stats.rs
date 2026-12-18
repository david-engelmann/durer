use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::error::DurerError;

/// Default KL-divergence ceiling (nats) matching `DurerVerify.ModularLipschitz`.
pub const DEFAULT_KL_BUDGET: f64 = 0.003362;

/// Default minimum paired sample size (`TST-013`).
pub const DEFAULT_MIN_N: usize = 30;

/// Default Type-I anytime error level (`FWER <= alpha` over unbounded rounds).
pub const DEFAULT_EVALUE_ALPHA: f64 = 0.01;

/// Discrete mixture-betting grid in `(0, 1)` for paired e-value martingales.
pub const DEFAULT_BET_GRID: [f64; 6] = [0.05, 0.10, 0.20, 0.35, 0.50, 0.70];

/// Provenance description for the empirical anchor-KL envelope.
pub const KL_BUDGET_SOURCE: &str = "empirical anchor-KL threshold (0.003362 nats; derived from 0.5*0.082^2 logit-shift envelope; Lean gate not executed)";

/// Output of a paired mixture-betting martingale e-value test.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EValueReport {
    pub discordant_gain: u64,
    pub discordant_loss: u64,
    pub log_e_value: f64,
    pub e_value: f64,
    pub alpha: f64,
    pub threshold: f64,
    pub reject_null: bool,
    pub anytime_p_value: f64,
}

/// Single round entry in a sequential martingale e-process.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EValueRound {
    pub round: usize,
    pub discordant_gain: u64,
    pub discordant_loss: u64,
    pub round_log_e: f64,
    pub round_e: f64,
    pub cumulative_log_e: f64,
    pub cumulative_e: f64,
    pub anytime_p_value: f64,
    pub reject_null: bool,
}

/// Anytime-valid sequential e-process across unbounded promotion rounds.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SequentialEProcess {
    pub alpha: f64,
    pub threshold: f64,
    pub rounds: Vec<EValueRound>,
    pub cumulative_log_e: f64,
    pub cumulative_e: f64,
    pub anytime_p_value: f64,
    pub reject_null: bool,
}

/// Output of the paired 2-sigma + McNemar + KL promotion gate.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PromotionDecision {
    pub base_acc: f64,
    pub cand_acc: f64,
    pub delta: f64,
    pub n: usize,
    pub min_n: usize,
    pub n_pass: bool,
    pub discordant_gain: u64,
    pub discordant_loss: u64,
    pub mcnemar_p: f64,
    pub z: f64,
    pub z_pass: bool,
    pub anchor_kl: Option<f64>,
    pub anchor_kl_source: String,
    pub max_logit_shift: Option<f64>,
    pub kl_upper_from_logit_shift: Option<f64>,
    pub kl_pass: bool,
    pub promote: bool,
    pub kl_budget_source: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub e_value: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub anytime_p_value: Option<f64>,
    pub e_pass: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seed: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub adapter_dir: Option<String>,
}

/// Output of the Connor (1987) paired McNemar power and MDE calculator.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PowerReport {
    pub p0: f64,
    pub n: usize,
    pub z_alpha: f64,
    pub power: f64,
    pub regression_rate: Option<f64>,
    pub discordant_rate: Option<f64>,
    pub mde_pct_pts: f64,
    pub mde_1287_pct_pts: f64,
    pub required_n: BTreeMap<String, usize>,
}

/// Aggregated multi-seed Stouffer-z and pooled exact McNemar evaluation summary.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MultiSeedSummary {
    pub n_seeds: usize,
    pub min_seeds: usize,
    pub mean_delta: f64,
    pub std_delta: f64,
    pub min_delta: f64,
    pub max_delta: f64,
    pub all_positive_direction: bool,
    pub all_kl_pass: bool,
    pub stouffer_z: f64,
    pub pooled_discordant_gain: u64,
    pub pooled_discordant_loss: u64,
    pub pooled_z: f64,
    pub pooled_mcnemar_p: f64,
    pub z_threshold: f64,
    pub promote: bool,
    pub seeds: Vec<PromotionDecision>,
}

/// Standard normal inverse CDF using Acklam's rational approximation (< 1.15e-9 error).
pub fn normal_inv_cdf(p: f64) -> Result<f64, DurerError> {
    if !p.is_finite() || p <= 0.0 || p >= 1.0 {
        return Err(DurerError::InvalidInput(format!(
            "probability must lie in (0, 1), got {p}"
        )));
    }
    const A: [f64; 6] = [
        -3.969_683_028_665_376e1,
        2.209_460_984_245_205e2,
        -2.759_285_104_469_687e2,
        1.383_577_518_672_69e2,
        -3.066_479_806_614_716e1,
        2.506_628_277_459_239,
    ];
    const B: [f64; 5] = [
        -5.447_609_879_822_406e1,
        1.615_858_368_580_409e2,
        -1.556_989_798_598_866e2,
        6.680_131_188_771_972e1,
        -1.328_068_155_288_572e1,
    ];
    const C: [f64; 6] = [
        -7.784_894_002_430_293e-3,
        -3.223_964_580_411_365e-1,
        -2.400_758_277_161_838,
        -2.549_732_539_343_734,
        4.374_664_141_464_968,
        2.938_163_982_698_783,
    ];
    const D: [f64; 4] = [
        7.784_695_709_041_462e-3,
        3.224_671_290_700_398e-1,
        2.445_134_137_142_996,
        3.754_408_661_907_416,
    ];
    const P_LOW: f64 = 0.02425;
    const P_HIGH: f64 = 1.0 - P_LOW;

    if p < P_LOW {
        let q = (-2.0 * p.ln()).sqrt();
        let num = ((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5];
        let den = (((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0;
        Ok(num / den)
    } else if p <= P_HIGH {
        let q = p - 0.5;
        let r = q * q;
        let num = (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q;
        let den = ((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0;
        Ok(num / den)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        let num = ((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5];
        let den = (((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0;
        Ok(-(num / den))
    }
}

/// Lanczos approximation to `ln(Gamma(z))` for `z > 0`.
fn lgamma_pos(z: f64) -> f64 {
    const COEFFS: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    if z < 0.5 {
        let sin_pi = (std::f64::consts::PI * z).sin().abs();
        return std::f64::consts::PI.ln() - sin_pi.ln() - lgamma_pos(1.0 - z);
    }
    let z_adj = z - 1.0;
    let mut x = COEFFS[0];
    for (idx, coeff) in COEFFS.iter().enumerate().skip(1) {
        x += coeff / (z_adj + idx as f64);
    }
    let t = z_adj + 7.5;
    0.5 * (2.0 * std::f64::consts::PI).ln() + (z_adj + 0.5) * t.ln() - t + x.ln()
}

/// Two-sided exact McNemar p-value under `Binomial(b + c, 0.5)`.
pub fn exact_mcnemar_pvalue(b: u64, c: u64) -> f64 {
    let n = b.saturating_add(c);
    if n == 0 || b == c {
        return 1.0;
    }
    let k = b.min(c);
    let log_half_n = -(n as f64) * std::f64::consts::LN_2;
    let lgamma_n1 = lgamma_pos((n + 1) as f64);
    let mut tail = 0.0_f64;
    for i in 0..=k {
        let log_pmf =
            lgamma_n1 - lgamma_pos((i + 1) as f64) - lgamma_pos((n - i + 1) as f64) + log_half_n;
        tail += log_pmf.exp();
    }
    (2.0 * tail).clamp(0.0, 1.0)
}

/// `P(X <= k)` for `X ~ Binomial(n, p)`.
fn binomial_cdf(k: u64, n: u64, p: f64) -> f64 {
    if k >= n || p <= 0.0 {
        return 1.0;
    }
    if p >= 1.0 {
        return 0.0;
    }
    let lgamma_n1 = lgamma_pos((n + 1) as f64);
    let tail: f64 = (0..=k)
        .map(|i| {
            (lgamma_n1 - lgamma_pos((i + 1) as f64) - lgamma_pos((n - i + 1) as f64)
                + (i as f64) * p.ln()
                + ((n - i) as f64) * (-p).ln_1p())
            .exp()
        })
        .sum();
    tail.clamp(0.0, 1.0)
}

/// Exact one-sided Clopper-Pearson upper bound on a rate after `k` events in `n` trials.
///
/// The true rate is above the returned value with probability at most `delta`.
pub fn clopper_pearson_upper(k: u64, n: u64, delta: f64) -> Result<f64, DurerError> {
    if n == 0 || k > n || !(delta > 0.0 && delta < 1.0) {
        return Err(DurerError::InvalidInput(format!(
            "clopper_pearson_upper needs 0 <= k <= n, n > 0 and 0 < delta < 1, got k={k} n={n} delta={delta}"
        )));
    }
    if k == n {
        return Ok(1.0);
    }
    let (mut lo, mut hi) = (k as f64 / n as f64, 1.0);
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        if binomial_cdf(k, n, mid) > delta {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Ok(hi)
}

/// Calibrate an accept threshold for a judge's probabilities on labeled data.
///
/// Returns the lowest of `thresholds` at which accepting every item scored at or above it
/// keeps the wrong-accept rate under `max_error`, with confidence `1 - delta`. Thresholds
/// are tested from the strictest down and testing stops at the first failure (Learn-then-Test
/// with fixed-sequence testing), so trying many of them does not weaken the guarantee. Fix
/// `thresholds` before looking at the labels. `None` means no threshold is safe to use.
pub fn calibrate_accept_threshold(
    scored: &[(f64, bool)],
    thresholds: &[f64],
    max_error: f64,
    delta: f64,
) -> Result<Option<f64>, DurerError> {
    let mut order = thresholds.to_vec();
    if order
        .iter()
        .chain(scored.iter().map(|(p, _)| p))
        .any(|v| !v.is_finite())
    {
        return Err(DurerError::InvalidInput(
            "scores and thresholds must be finite".into(),
        ));
    }
    order.sort_by(|a, b| b.total_cmp(a));
    let mut best = None;
    for t in order {
        let accepted = scored.iter().filter(|(p, _)| *p >= t).count() as u64;
        let wrong = scored.iter().filter(|(p, ok)| *p >= t && !ok).count() as u64;
        if accepted == 0 || clopper_pearson_upper(wrong, accepted, delta)? > max_error {
            break;
        }
        best = Some(t);
    }
    Ok(best)
}

/// Paired z-statistic `mean(diffs) / (s_diffs / sqrt(T))`, rejecting nonzero zero-variance diffs.
pub fn paired_z_score(diffs: &[f64]) -> Result<f64, DurerError> {
    if diffs.len() < 2 {
        return Err(DurerError::InvalidInput(
            "diffs must have at least 2 paired observations".to_string(),
        ));
    }
    let n = diffs.len() as f64;
    let mean = diffs.iter().copied().sum::<f64>() / n;
    let var = diffs
        .iter()
        .map(|d| {
            let delta = d - mean;
            delta * delta
        })
        .sum::<f64>()
        / (n - 1.0);
    let std = var.sqrt();
    if std < 1e-12 {
        if mean.abs() < 1e-12 {
            return Ok(0.0);
        }
        return Err(DurerError::ZeroVariance);
    }
    Ok(mean / (std / n.sqrt()))
}

#[derive(Debug, Deserialize)]
struct EvalRow {
    idx: i64,
    correct: bool,
}

fn load_eval_rows(path: &Path) -> Result<BTreeMap<i64, bool>, DurerError> {
    if !path.is_file() {
        return Err(DurerError::NotFound(format!(
            "eval JSONL not found: {}",
            path.display()
        )));
    }
    let file = File::open(path)?;
    let reader = BufReader::new(file);
    let mut rows = BTreeMap::new();
    for line_res in reader.lines() {
        let line = line_res?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let parsed: EvalRow = serde_json::from_str(trimmed)?;
        rows.insert(parsed.idx, parsed.correct);
    }
    Ok(rows)
}

/// Evaluate paired 2-sigma accuracy gain, `min_n` guard, exact McNemar p-value, and KL budget.
#[allow(clippy::too_many_arguments)]
pub fn promotion_decision_from_pairs(
    base_correct: &[bool],
    cand_correct: &[bool],
    anchor_kl: Option<f64>,
    max_logit_shift: Option<f64>,
    anchor_kl_source: &str,
    z_threshold: f64,
    kl_budget: f64,
    min_n: usize,
) -> Result<PromotionDecision, DurerError> {
    if base_correct.len() != cand_correct.len() {
        return Err(DurerError::InvalidInput(format!(
            "mismatched baseline vs candidate lengths: {} vs {}",
            base_correct.len(),
            cand_correct.len()
        )));
    }
    if base_correct.len() < 2 {
        return Err(DurerError::InvalidInput(
            "need at least 2 paired eval examples for promotion gate".to_string(),
        ));
    }
    if min_n < 2 {
        return Err(DurerError::InvalidInput("min_n must be >= 2".to_string()));
    }

    let n_obs = base_correct.len();
    let mut diffs = Vec::with_capacity(n_obs);
    let mut b = 0_u64;
    let mut c = 0_u64;
    let mut base_hits = 0_u64;
    let mut cand_hits = 0_u64;

    for (&base_ok, &cand_ok) in base_correct.iter().zip(cand_correct.iter()) {
        if base_ok {
            base_hits += 1;
        }
        if cand_ok {
            cand_hits += 1;
        }
        if !base_ok && cand_ok {
            b += 1;
        } else if base_ok && !cand_ok {
            c += 1;
        }
        diffs.push((cand_ok as i32 - base_ok as i32) as f64);
    }

    let mcnemar_p = exact_mcnemar_pvalue(b, c);
    let base_acc = base_hits as f64 / n_obs as f64;
    let cand_acc = cand_hits as f64 / n_obs as f64;
    let delta = cand_acc - base_acc;
    let z_val = match paired_z_score(&diffs) {
        Ok(z) => z,
        Err(DurerError::ZeroVariance) => ((b + c) as f64).sqrt().copysign(delta),
        Err(err) => return Err(err),
    };

    let n_pass = n_obs >= min_n;
    let z_pass = n_pass && z_val.is_finite() && z_val >= z_threshold;
    let kl_pass = anchor_kl.is_some_and(|kl| kl.is_finite() && kl <= kl_budget);
    let resolved_source = if anchor_kl.is_none() {
        "missing".to_string()
    } else {
        anchor_kl_source.to_string()
    };
    let kl_upper = max_logit_shift
        .filter(|s| s.is_finite())
        .map(|s| 0.5 * s * s);
    let e_rep = paired_e_value(b, c, DEFAULT_EVALUE_ALPHA)?;

    Ok(PromotionDecision {
        base_acc,
        cand_acc,
        delta,
        n: n_obs,
        min_n,
        n_pass,
        discordant_gain: b,
        discordant_loss: c,
        mcnemar_p,
        z: z_val,
        z_pass,
        anchor_kl,
        anchor_kl_source: resolved_source,
        max_logit_shift,
        kl_upper_from_logit_shift: kl_upper,
        kl_pass,
        promote: n_pass && z_pass && kl_pass,
        kl_budget_source: KL_BUDGET_SOURCE.to_string(),
        e_value: Some(e_rep.e_value),
        anytime_p_value: Some(e_rep.anytime_p_value),
        e_pass: e_rep.reject_null,
        seed: None,
        adapter_dir: None,
    })
}

fn validate_evalue_alpha(alpha: f64) -> Result<f64, DurerError> {
    if !alpha.is_finite() || alpha <= 0.0 || alpha >= 1.0 {
        return Err(DurerError::InvalidInput(format!(
            "e-value alpha must lie in (0, 1), got {alpha}"
        )));
    }
    Ok(alpha)
}

fn mixture_bet_log_e(b: u64, c: u64) -> f64 {
    if b == 0 && c == 0 {
        return 0.0;
    }
    let bf = b as f64;
    let cf = c as f64;
    let mut terms = [0.0_f64; DEFAULT_BET_GRID.len()];
    let mut max_term = f64::NEG_INFINITY;
    for (idx, &lam) in DEFAULT_BET_GRID.iter().enumerate() {
        let log_term = bf * (1.0 + lam).ln() + cf * (1.0 - lam).ln();
        terms[idx] = log_term;
        if log_term > max_term {
            max_term = log_term;
        }
    }
    let sum_exp: f64 = terms.iter().map(|t| (t - max_term).exp()).sum();
    max_term + sum_exp.ln() - (DEFAULT_BET_GRID.len() as f64).ln()
}

/// Evaluate an anytime-valid mixture-betting martingale e-value over paired discordant counts `(b, c)`.
pub fn paired_e_value(b: u64, c: u64, alpha: f64) -> Result<EValueReport, DurerError> {
    let alpha = validate_evalue_alpha(alpha)?;
    let log_e_value = mixture_bet_log_e(b, c);
    let e_value = log_e_value.min(700.0).exp();
    let threshold = 1.0 / alpha;
    let reject_null = log_e_value >= threshold.ln();
    let anytime_p_value = (-log_e_value).exp().min(1.0);
    Ok(EValueReport {
        discordant_gain: b,
        discordant_loss: c,
        log_e_value,
        e_value,
        alpha,
        threshold,
        reject_null,
        anytime_p_value,
    })
}

impl SequentialEProcess {
    /// Initialize a sequential product martingale e-process at Type-I bound `alpha`.
    pub fn new(alpha: f64) -> Result<Self, DurerError> {
        let alpha = validate_evalue_alpha(alpha)?;
        Ok(Self {
            alpha,
            threshold: 1.0 / alpha,
            rounds: Vec::new(),
            cumulative_log_e: 0.0,
            cumulative_e: 1.0,
            anytime_p_value: 1.0,
            reject_null: false,
        })
    }

    /// Accumulate one round's independent paired discordant counts `(b, c)` into the e-process.
    pub fn update(&mut self, round: usize, b: u64, c: u64) -> Result<EValueRound, DurerError> {
        let rep = paired_e_value(b, c, self.alpha)?;
        self.cumulative_log_e += rep.log_e_value;
        self.cumulative_e = self.cumulative_log_e.min(700.0).exp();
        self.anytime_p_value = (-self.cumulative_log_e).exp().min(1.0);
        self.reject_null = self.cumulative_log_e >= self.threshold.ln();
        let entry = EValueRound {
            round,
            discordant_gain: b,
            discordant_loss: c,
            round_log_e: rep.log_e_value,
            round_e: rep.e_value,
            cumulative_log_e: self.cumulative_log_e,
            cumulative_e: self.cumulative_e,
            anytime_p_value: self.anytime_p_value,
            reject_null: self.reject_null,
        };
        self.rounds.push(entry.clone());
        Ok(entry)
    }
}

/// Evaluate a sequential martingale e-process across ordered rounds `[(b_1, c_1), ...]`.
pub fn sequential_e_process(
    rounds: &[(u64, u64)],
    alpha: f64,
) -> Result<SequentialEProcess, DurerError> {
    let mut proc = SequentialEProcess::new(alpha)?;
    for (idx, &(b, c)) in rounds.iter().enumerate() {
        proc.update(idx + 1, b, c)?;
    }
    Ok(proc)
}

/// Evaluate promotion gate directly from paired baseline and candidate `eval.jsonl` files.
#[allow(clippy::too_many_arguments)]
pub fn promotion_decision_from_jsonl(
    base_jsonl: &Path,
    cand_jsonl: &Path,
    anchor_kl: Option<f64>,
    max_logit_shift: Option<f64>,
    anchor_kl_source: &str,
    z_threshold: f64,
    kl_budget: f64,
    min_n: usize,
) -> Result<PromotionDecision, DurerError> {
    let base_rows = load_eval_rows(base_jsonl)?;
    let cand_rows = load_eval_rows(cand_jsonl)?;
    if base_rows.len() != cand_rows.len()
        || !base_rows.keys().all(|idx| cand_rows.contains_key(idx))
    {
        return Err(DurerError::InvalidInput(format!(
            "baseline and candidate eval JSONL files have mismatched idx sets ({} vs {})",
            base_rows.len(),
            cand_rows.len()
        )));
    }
    let mut base_vec = Vec::with_capacity(base_rows.len());
    let mut cand_vec = Vec::with_capacity(base_rows.len());
    for (idx, b_ok) in &base_rows {
        base_vec.push(*b_ok);
        cand_vec.push(cand_rows[idx]);
    }
    promotion_decision_from_pairs(
        &base_vec,
        &cand_vec,
        anchor_kl,
        max_logit_shift,
        anchor_kl_source,
        z_threshold,
        kl_budget,
        min_n,
    )
}

/// Total paired discordant rate `p_disc = delta + 2 * regression_rate`.
pub fn discordant_rate_from_regression(
    delta: f64,
    regression_rate: f64,
) -> Result<f64, DurerError> {
    if regression_rate < 0.0 || !regression_rate.is_finite() {
        return Err(DurerError::InvalidInput(
            "regression_rate must be non-negative".to_string(),
        ));
    }
    Ok((delta + 2.0 * regression_rate).clamp(0.0, 1.0))
}

/// Connor (1987) paired McNemar sample size required to detect gain `delta`.
pub fn required_n(
    delta: f64,
    discordant_rate: f64,
    z_alpha: f64,
    power: f64,
) -> Result<usize, DurerError> {
    if delta <= 0.0 || delta >= 1.0 || !delta.is_finite() {
        return Err(DurerError::InvalidInput(
            "delta must lie in (0, 1)".to_string(),
        ));
    }
    if discordant_rate < delta || discordant_rate > 1.0 || !discordant_rate.is_finite() {
        return Err(DurerError::InvalidInput(
            "discordant_rate must satisfy delta <= discordant_rate <= 1.0".to_string(),
        ));
    }
    let z_beta = normal_inv_cdf(power)?;
    let var_h1 = (discordant_rate - delta * delta).max(1e-12);
    let num = z_alpha * discordant_rate.sqrt() + z_beta * var_h1.sqrt();
    Ok((num / delta).powi(2).ceil() as usize)
}

/// Smallest positive gain `delta` detectable with >= `power` at paired sample size `n`.
pub fn min_detectable_effect(
    n: usize,
    discordant_rate: Option<f64>,
    regression_rate: f64,
    z_alpha: f64,
    power: f64,
) -> Result<f64, DurerError> {
    if n < 2 {
        return Err(DurerError::InvalidInput("n must be >= 2".to_string()));
    }
    let _ = normal_inv_cdf(power)?;

    let mut lo = 1e-6_f64;
    let mut hi = discordant_rate.unwrap_or(0.999);
    if let Some(p_disc) = discordant_rate {
        if p_disc <= 0.0 || p_disc > 1.0 || !p_disc.is_finite() {
            return Err(DurerError::InvalidInput(
                "discordant_rate must lie in (0, 1]".to_string(),
            ));
        }
        let hi_probe = p_disc.min(0.999_999);
        if required_n(hi_probe, p_disc, z_alpha, power)? > n {
            return Ok(p_disc);
        }
    }

    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        let p_disc = match discordant_rate {
            Some(v) => v,
            None => discordant_rate_from_regression(mid, regression_rate)?,
        };
        if p_disc < mid {
            lo = mid;
            continue;
        }
        if required_n(mid, p_disc, z_alpha, power)? > n {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Ok(hi)
}

/// Compute paired McNemar MDE report at `n` and `n=1287` across +2..+5pp targets.
pub fn power_report(
    p0: f64,
    n: usize,
    discordant_rate: Option<f64>,
    regression_rate: f64,
    z_alpha: f64,
    power: f64,
) -> Result<PowerReport, DurerError> {
    let mde_n = min_detectable_effect(n, discordant_rate, regression_rate, z_alpha, power)?;
    let mde_1287 = min_detectable_effect(1287, discordant_rate, regression_rate, z_alpha, power)?;
    let mut required_by_delta = BTreeMap::new();
    for target_pct in [2.0_f64, 3.0, 4.0, 5.0] {
        let d = target_pct / 100.0;
        let p_disc = match discordant_rate {
            Some(v) => v,
            None => discordant_rate_from_regression(d, regression_rate)?,
        };
        if p_disc >= d {
            required_by_delta.insert(
                format!("+{target_pct:.0}pp"),
                required_n(d, p_disc, z_alpha, power)?,
            );
        }
    }
    Ok(PowerReport {
        p0,
        n,
        z_alpha,
        power,
        regression_rate: if discordant_rate.is_none() {
            Some(regression_rate)
        } else {
            None
        },
        discordant_rate,
        mde_pct_pts: (mde_n * 10_000.0).round() / 100.0,
        mde_1287_pct_pts: (mde_1287 * 10_000.0).round() / 100.0,
        required_n: required_by_delta,
    })
}

/// Aggregate per-seed promotion gate outputs into Stouffer z and pooled exact McNemar test.
pub fn combine_multiseed_decisions(
    seed_results: &[PromotionDecision],
    min_seeds: usize,
    z_threshold: f64,
) -> Result<MultiSeedSummary, DurerError> {
    if seed_results.is_empty() {
        return Err(DurerError::InvalidInput(
            "seed_results must be non-empty".to_string(),
        ));
    }
    let n_seeds = seed_results.len();
    let mean_delta = seed_results.iter().map(|r| r.delta).sum::<f64>() / n_seeds as f64;
    let std_delta = if n_seeds > 1 {
        let var = seed_results
            .iter()
            .map(|r| {
                let d = r.delta - mean_delta;
                d * d
            })
            .sum::<f64>()
            / (n_seeds - 1) as f64;
        var.sqrt()
    } else {
        0.0
    };
    let min_delta = seed_results
        .iter()
        .map(|r| r.delta)
        .fold(f64::INFINITY, f64::min);
    let max_delta = seed_results
        .iter()
        .map(|r| r.delta)
        .fold(f64::NEG_INFINITY, f64::max);

    let total_gain: u64 = seed_results.iter().map(|r| r.discordant_gain).sum();
    let total_loss: u64 = seed_results.iter().map(|r| r.discordant_loss).sum();
    let pooled_mcnemar_p = exact_mcnemar_pvalue(total_gain, total_loss);
    let disc_sum = total_gain + total_loss;
    let pooled_z = if disc_sum > 0 {
        (total_gain as f64 - total_loss as f64) / (disc_sum as f64).sqrt()
    } else {
        0.0
    };
    let stouffer_z = seed_results.iter().map(|r| r.z).sum::<f64>() / (n_seeds as f64).sqrt();
    let all_positive = seed_results.iter().all(|r| r.delta > 0.0);
    let all_kl_pass = seed_results.iter().all(|r| r.kl_pass);
    let promote = n_seeds >= min_seeds && all_positive && all_kl_pass && pooled_z >= z_threshold;

    Ok(MultiSeedSummary {
        n_seeds,
        min_seeds,
        mean_delta,
        std_delta,
        min_delta,
        max_delta,
        all_positive_direction: all_positive,
        all_kl_pass,
        stouffer_z,
        pooled_discordant_gain: total_gain,
        pooled_discordant_loss: total_loss,
        pooled_z,
        pooled_mcnemar_p,
        z_threshold,
        promote,
        seeds: seed_results.to_vec(),
    })
}

/// Ratify Ring-1 harness incumbent promotion only at `z >= z_threshold` (`2.0`) over `>= min_n`.
pub fn ratify_harness_promotion(
    paired_private_diffs: &[f64],
    z_threshold: f64,
    min_n: usize,
) -> (bool, f64) {
    if paired_private_diffs.len() < min_n.max(2) {
        return (false, 0.0);
    }
    match paired_z_score(paired_private_diffs) {
        Ok(z) if z.is_finite() => (z >= z_threshold, z),
        _ => (false, 0.0),
    }
}

/// Gate self-promotion into the outer meta-editor role at 5-seed paired 2.5-sigma transfer (`TST-017`).
pub fn ratify_meta_editor_ignition(
    seed_paired_diffs: &[Vec<f64>],
    min_seeds: usize,
    z_threshold: f64,
) -> (bool, f64) {
    if seed_paired_diffs.len() < min_seeds || min_seeds == 0 {
        return (false, 0.0);
    }
    let min_cols = seed_paired_diffs.iter().map(Vec::len).min().unwrap_or(0);
    if min_cols == 0 {
        return (false, 0.0);
    }
    let seed_means: Vec<f64> = seed_paired_diffs
        .iter()
        .map(|row| row.iter().copied().sum::<f64>() / row.len() as f64)
        .collect();
    match paired_z_score(&seed_means) {
        Ok(z) if z.is_finite() => (z >= z_threshold, z),
        _ => (false, 0.0),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use tempfile::tempdir;

    #[test]
    fn exact_mcnemar_matches_binomial_reference() {
        assert!((exact_mcnemar_pvalue(0, 0) - 1.0).abs() < 1e-12);
        assert!((exact_mcnemar_pvalue(5, 5) - 1.0).abs() < 1e-12);
        // P(|Bin(10, 0.5)| <= 0 or >= 10) = 2 * 2^-10 = 1/512
        assert!((exact_mcnemar_pvalue(10, 0) - (1.0 / 512.0)).abs() < 1e-10);
    }

    #[test]
    fn zero_variance_nonzero_returns_err() {
        let err = paired_z_score(&[1.0, 1.0, 1.0, 1.0]).unwrap_err();
        assert_eq!(err.code(), "ZERO_VARIANCE");
        assert_eq!(paired_z_score(&[0.0, 0.0, 0.0]).unwrap(), 0.0);
    }

    #[test]
    fn promotion_gate_enforces_z_min_n_and_kl_budget() {
        let mut base = vec![true; 50];
        let mut cand = vec![true; 50];
        for i in 0..12 {
            base[i] = false;
            cand[i] = true;
        }
        let pass = promotion_decision_from_pairs(
            &base,
            &cand,
            Some(0.0015),
            Some(0.04),
            "measured",
            2.0,
            DEFAULT_KL_BUDGET,
            DEFAULT_MIN_N,
        )
        .unwrap();
        assert!(pass.promote);
        assert!(pass.z_pass && pass.kl_pass && pass.n_pass);
        assert_eq!(pass.discordant_gain, 12);
        assert_eq!(pass.discordant_loss, 0);

        let kl_fail = promotion_decision_from_pairs(
            &base,
            &cand,
            Some(0.01),
            None,
            "measured",
            2.0,
            DEFAULT_KL_BUDGET,
            DEFAULT_MIN_N,
        )
        .unwrap();
        assert!(!kl_fail.kl_pass);
        assert!(!kl_fail.promote);

        let small_fail = promotion_decision_from_pairs(
            &base[..12],
            &cand[..12],
            Some(0.001),
            None,
            "measured",
            2.0,
            DEFAULT_KL_BUDGET,
            DEFAULT_MIN_N,
        )
        .unwrap();
        assert!(!small_fail.n_pass);
        assert!(!small_fail.promote);
    }

    #[test]
    fn promotion_gate_reads_jsonl_files() {
        let dir = tempdir().unwrap();
        let base_p = dir.path().join("base.jsonl");
        let cand_p = dir.path().join("cand.jsonl");
        let mut bf = File::create(&base_p).unwrap();
        let mut cf = File::create(&cand_p).unwrap();
        for idx in 0..40 {
            let b_ok = idx >= 12;
            let c_ok = true;
            writeln!(bf, "{{\"idx\":{idx},\"correct\":{b_ok}}}").unwrap();
            writeln!(cf, "{{\"idx\":{idx},\"correct\":{c_ok}}}").unwrap();
        }
        let dec = promotion_decision_from_jsonl(
            &base_p,
            &cand_p,
            Some(0.002),
            Some(0.05),
            "measured",
            2.0,
            DEFAULT_KL_BUDGET,
            DEFAULT_MIN_N,
        )
        .unwrap();
        assert!(dec.promote);
        assert_eq!(dec.n, 40);
    }

    #[test]
    fn power_and_mde_match_connor_formula() {
        let rep = power_report(0.55, 500, None, 0.015, 2.0, 0.80).unwrap();
        assert!(rep.mde_pct_pts > 2.0 && rep.mde_pct_pts < 6.0);
        assert!(rep.mde_1287_pct_pts < rep.mde_pct_pts);
        assert!(rep.required_n["+3pp"] > rep.required_n["+5pp"]);
    }

    #[test]
    fn multiseed_and_ignition_gates_behave_strictly() {
        let base = vec![false; 40];
        let mut cand = vec![true; 40];
        cand[0] = false;
        let dec = promotion_decision_from_pairs(
            &base,
            &cand,
            Some(0.001),
            None,
            "measured",
            2.0,
            DEFAULT_KL_BUDGET,
            30,
        )
        .unwrap();
        let sum = combine_multiseed_decisions(&[dec.clone(), dec.clone(), dec], 3, 2.0).unwrap();
        assert!(sum.promote);
        assert!(sum.stouffer_z > 5.0);

        // TST-017: 5-seed ignition gate blocks weak noisy differences and passes consistent gains.
        let (fail_ign, _) = ratify_meta_editor_ignition(&vec![vec![0.01, -0.01]; 5], 5, 2.5);
        assert!(!fail_ign);
        let strong = vec![
            vec![0.04, 0.05],
            vec![0.06, 0.05],
            vec![0.05, 0.06],
            vec![0.07, 0.05],
            vec![0.06, 0.07],
        ];
        let (pass_ign, z_ign) = ratify_meta_editor_ignition(&strong, 5, 2.5);
        assert!(pass_ign && z_ign >= 2.5);
    }

    #[test]
    fn evalue_handles_equal_strong_zero_and_invalid_alpha() {
        let equal = paired_e_value(20, 20, DEFAULT_EVALUE_ALPHA).unwrap();
        assert!(equal.e_value <= 1.0);
        assert!(!equal.reject_null);

        let zero = paired_e_value(0, 0, DEFAULT_EVALUE_ALPHA).unwrap();
        assert!((zero.e_value - 1.0).abs() < 1e-12);
        assert!((zero.anytime_p_value - 1.0).abs() < 1e-12);
        assert!(!zero.reject_null);

        // PR-028 Round 1 counts: 39 wins, 6 losses cleanly crosses alpha = 0.01 (E >= 100).
        let strong = paired_e_value(39, 6, DEFAULT_EVALUE_ALPHA).unwrap();
        assert!(strong.e_value > 100.0);
        assert!(strong.reject_null);
        assert!(strong.anytime_p_value < 0.01);

        assert!(paired_e_value(10, 2, 0.0).is_err());
        assert!(paired_e_value(10, 2, 1.0).is_err());
        assert!(paired_e_value(10, 2, f64::NAN).is_err());
    }

    #[test]
    fn sequential_e_process_pools_moderate_gains_across_rounds() {
        // Each round individually falls below both 2-sigma (z = 1.91) and E >= 100,
        // yet their martingale product exceeds 1 / 0.01 = 100 across 5 rounds.
        let rounds = [
            (22_u64, 11_u64),
            (22_u64, 11_u64),
            (22_u64, 11_u64),
            (22_u64, 11_u64),
            (22_u64, 11_u64),
        ];
        for &(b, c) in &rounds {
            let single = paired_e_value(b, c, DEFAULT_EVALUE_ALPHA).unwrap();
            assert!(!single.reject_null, "expected single ({b},{c}) < 100");
        }
        let seq = sequential_e_process(&rounds, DEFAULT_EVALUE_ALPHA).unwrap();
        assert_eq!(seq.rounds.len(), 5);
        assert!(seq.cumulative_e >= 100.0);
        assert!(seq.reject_null);
        assert!(seq.anytime_p_value <= 0.01);
    }

    #[test]
    fn clopper_pearson_matches_closed_forms() {
        // k = 0 has the closed form 1 - delta^(1/n).
        let zero = clopper_pearson_upper(0, 100, 0.05).unwrap();
        assert!((zero - (1.0 - 0.05_f64.powf(0.01))).abs() < 1e-9);
        // Reference value from exact integer binomials.
        let five = clopper_pearson_upper(5, 100, 0.05).unwrap();
        assert!((five - 0.102_253).abs() < 1e-4, "{five}");
        assert_eq!(clopper_pearson_upper(4, 4, 0.05).unwrap(), 1.0);
        assert!(clopper_pearson_upper(1, 0, 0.05).is_err());
    }

    #[test]
    fn threshold_calibration_stops_at_the_first_unsafe_threshold() {
        let mut scored = vec![(0.95, true); 200];
        scored.extend(vec![(0.75, true); 100]);
        scored.extend(vec![(0.55, false); 100]);
        scored.extend(vec![(0.35, true); 5000]);
        let grid = [0.3, 0.5, 0.7, 0.9];
        // 0.3 alone would pass, but the sequence stops at 0.5.
        let t = calibrate_accept_threshold(&scored, &grid, 0.05, 0.05).unwrap();
        assert_eq!(t, Some(0.7));
        let few = calibrate_accept_threshold(&scored[..10], &grid, 0.05, 0.05).unwrap();
        assert_eq!(few, None);
    }
}
