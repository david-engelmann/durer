use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::error::DurerError;

/// Valid edit surface names across the 4 OpenEvolve levers.
pub const EDIT_SURFACES: [&str; 13] = [
    "system_prompt_template",
    "task_wrapper_prompt",
    "judge_prompt",
    "tool_description",
    "skill",
    "memory",
    "hook_new",
    "hook_modify",
    "tool_new",
    "loop_override",
    "context_override",
    "tool_override",
    "config",
];

/// Empirical 5-arm drafting strategy names from AIDE_85.
pub const DRAFTING_ARMS: [&str; 5] = [
    "conservative",
    "aggressive_rewrite",
    "ensemble",
    "tuned_specialist",
    "robust_simple",
];

pub fn is_valid_edit_surface(surface: &str) -> bool {
    EDIT_SURFACES.contains(&surface)
}

pub fn is_valid_drafting_arm(arm: &str) -> bool {
    DRAFTING_ARMS.contains(&arm)
}

/// Verify balanced `EVOLVE-BLOCK-START` / `EVOLVE-BLOCK-END` markers in harness code.
pub fn validate_evolve_blocks(source: &str) -> (bool, usize) {
    let starts = source.matches("EVOLVE-BLOCK-START").count();
    let ends = source.matches("EVOLVE-BLOCK-END").count();
    (starts > 0 && starts == ends, starts)
}

/// Deterministic 5-arm strategy bandit: 70% UCB1 / 30% softmax with 5-step global-best fork.
#[derive(Debug, Clone)]
pub struct AIDE85Bandit {
    ucb_prob: f64,
    c_ucb: f64,
    rng_state: u64,
    counts: [usize; 5],
    best_scores: [f64; 5],
    step_count: usize,
}

impl AIDE85Bandit {
    pub fn new(ucb_prob: f64, c_ucb: f64, seed: u64) -> Self {
        Self {
            ucb_prob,
            c_ucb,
            rng_state: seed.wrapping_add(0x9e37_79b9_7f4a_7c15),
            counts: [0; 5],
            best_scores: [0.0; 5],
            step_count: 0,
        }
    }

    fn next_unit_f64(&mut self) -> f64 {
        self.rng_state = self.rng_state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.rng_state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        let bits = z ^ (z >> 31);
        ((bits >> 11) as f64) / ((1_u64 << 53) as f64)
    }

    pub fn record(&mut self, arm: &str, score: f64) -> Result<(), DurerError> {
        let Some(idx) = DRAFTING_ARMS.iter().position(|&a| a == arm) else {
            return Err(DurerError::InvalidInput(format!(
                "unknown drafting arm: '{arm}'"
            )));
        };
        self.counts[idx] += 1;
        if score > self.best_scores[idx] {
            self.best_scores[idx] = score;
        }
        self.step_count += 1;
        Ok(())
    }

    /// Return `(selected_arm, should_fork_global_best)`.
    pub fn select_arm(&mut self) -> (&'static str, bool) {
        let fork_best = self.step_count > 0 && self.step_count.is_multiple_of(5);
        for (idx, arm) in DRAFTING_ARMS.iter().enumerate() {
            if self.counts[idx] == 0 {
                return (arm, fork_best);
            }
        }
        let total: usize = self.counts.iter().sum();
        if self.next_unit_f64() < self.ucb_prob {
            let mut best_idx = 0;
            let mut best_val = f64::NEG_INFINITY;
            for idx in 0..5 {
                let ucb = self.best_scores[idx]
                    + self.c_ucb * ((total as f64).ln() / (self.counts[idx] as f64)).sqrt();
                if ucb > best_val {
                    best_val = ucb;
                    best_idx = idx;
                }
            }
            return (DRAFTING_ARMS[best_idx], fork_best);
        }

        let max_s = self
            .best_scores
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        let mut weights = [0.0_f64; 5];
        let mut sum = 0.0_f64;
        for (i, w) in weights.iter_mut().enumerate() {
            let e = (self.best_scores[i] - max_s).exp();
            *w = e;
            sum += e;
        }
        let mut draw = self.next_unit_f64() * sum;
        for (idx, w) in weights.iter().enumerate() {
            draw -= *w;
            if draw <= 0.0 {
                return (DRAFTING_ARMS[idx], fork_best);
            }
        }
        (DRAFTING_ARMS[4], fork_best)
    }
}

/// Conditional failure memory: dormant below 15% rolling bug rate; caps at 3 deduplicated signatures.
#[derive(Debug, Clone)]
pub struct FailureMemoryGate {
    pub threshold: f64,
    pub max_signatures: usize,
    outcomes: Vec<bool>,
    signatures: Vec<String>,
}

impl Default for FailureMemoryGate {
    fn default() -> Self {
        Self::new(0.15, 3)
    }
}

impl FailureMemoryGate {
    pub fn new(threshold: f64, max_signatures: usize) -> Self {
        Self {
            threshold,
            max_signatures,
            outcomes: Vec::new(),
            signatures: Vec::new(),
        }
    }

    pub fn record_outcome(&mut self, passed: bool, error_signature: Option<&str>) {
        self.outcomes.push(passed);
        if !passed && let Some(sig) = error_signature {
            let norm = sig.trim();
            if !norm.is_empty() && !self.signatures.iter().any(|s| s == norm) {
                self.signatures.push(norm.to_string());
            }
        }
    }

    pub fn rolling_bug_rate(&self) -> f64 {
        if self.outcomes.is_empty() {
            return 0.0;
        }
        let failures = self.outcomes.iter().filter(|ok| !**ok).count();
        failures as f64 / self.outcomes.len() as f64
    }

    pub fn active_signatures(&self) -> Vec<String> {
        if self.rolling_bug_rate() < self.threshold || self.max_signatures == 0 {
            return Vec::new();
        }
        let start = self.signatures.len().saturating_sub(self.max_signatures);
        self.signatures[start..].to_vec()
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GSMECell {
    pub where_surface: String,
    pub why_pathology: String,
    pub patch_id: String,
    pub private_score: f64,
    pub payload: BTreeMap<String, String>,
}

/// 2D Gated Semantic MAP-Elites archive indexed by `(where_surface, why_pathology)` (`TST-017`).
#[derive(Debug, Default, Clone)]
pub struct GSMEArchive {
    cells: BTreeMap<(String, String), GSMECell>,
}

impl GSMEArchive {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.cells.len()
    }

    pub fn is_empty(&self) -> bool {
        self.cells.is_empty()
    }

    /// Insert `cell` only if it improves upon the incumbent in `(where, why)`.
    pub fn submit(&mut self, cell: GSMECell) -> Result<bool, DurerError> {
        if !is_valid_edit_surface(&cell.where_surface) {
            return Err(DurerError::InvalidInput(format!(
                "unsupported edit surface: '{}'",
                cell.where_surface
            )));
        }
        let key = (cell.where_surface.clone(), cell.why_pathology.clone());
        match self.cells.get(&key) {
            Some(prev) if cell.private_score <= prev.private_score => Ok(false),
            _ => {
                self.cells.insert(key, cell);
                Ok(true)
            }
        }
    }

    /// Cross-cell recombination merging non-empty disjoint payloads from two elites.
    pub fn recombine(&self, a_id: &str, b_id: &str) -> Result<GSMECell, DurerError> {
        let a = self
            .cells
            .values()
            .find(|c| c.patch_id == a_id)
            .ok_or_else(|| DurerError::NotFound(format!("unknown GSME cell: '{a_id}'")))?;
        let b = self
            .cells
            .values()
            .find(|c| c.patch_id == b_id)
            .ok_or_else(|| DurerError::NotFound(format!("unknown GSME cell: '{b_id}'")))?;
        let mut merged = a.payload.clone();
        for (k, v) in &b.payload {
            merged.insert(k.clone(), v.clone());
        }
        Ok(GSMECell {
            where_surface: a.where_surface.clone(),
            why_pathology: format!("{}+{}", a.why_pathology, b.why_pathology),
            patch_id: format!("recomb_{}_{}", a.patch_id, b.patch_id),
            private_score: a.private_score.max(b.private_score),
            payload: merged,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HarnessPatch {
    pub patch_id: String,
    pub surface: String,
    pub pathology: String,
    pub arm: String,
    pub prompt_suffix: String,
    pub temperature: Option<f64>,
    pub max_new_tokens: Option<usize>,
}

impl HarnessPatch {
    pub fn validate(&self) -> Result<(), DurerError> {
        if !is_valid_edit_surface(&self.surface) {
            return Err(DurerError::InvalidInput(format!(
                "unsupported edit surface: '{}'",
                self.surface
            )));
        }
        if !is_valid_drafting_arm(&self.arm) {
            return Err(DurerError::InvalidInput(format!(
                "unsupported drafting arm: '{}'",
                self.arm
            )));
        }
        Ok(())
    }
}

/// Generate deterministic candidate harness patches across `(where x why)` cells.
pub fn default_candidate_patches(
    base_temperature: f64,
    base_max_new_tokens: usize,
    failure_signatures: &[String],
) -> Vec<HarnessPatch> {
    let top_sigs: Vec<&str> = failure_signatures
        .iter()
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .take(3)
        .collect();
    let sig_note = if top_sigs.is_empty() {
        String::new()
    } else {
        format!(" Avoid recurring failure modes: {}.", top_sigs.join("; "))
    };
    vec![
        HarnessPatch {
            patch_id: "patch_verify_wrapper".to_string(),
            surface: "task_wrapper_prompt".to_string(),
            pathology: "careless-verification".to_string(),
            arm: "conservative".to_string(),
            prompt_suffix: format!(
                "Double-check constraints, edge cases, and exact output formatting.{sig_note}"
            ),
            temperature: Some((base_temperature * 0.9 * 1000.0).round() / 1000.0)
                .map(|t| t.max(0.2)),
            max_new_tokens: Some(base_max_new_tokens),
        },
        HarnessPatch {
            patch_id: "patch_concise_budget".to_string(),
            surface: "config".to_string(),
            pathology: "thinking-runaway".to_string(),
            arm: "robust_simple".to_string(),
            prompt_suffix: format!(
                "Keep reasoning concise and emit the final block cleanly.{sig_note}"
            ),
            temperature: Some((base_temperature * 0.8 * 1000.0).round() / 1000.0)
                .map(|t| t.max(0.2)),
            max_new_tokens: Some(base_max_new_tokens.clamp(128, 320)),
        },
        HarnessPatch {
            patch_id: "patch_direct_engage".to_string(),
            surface: "system_prompt_template".to_string(),
            pathology: "empty-engagement".to_string(),
            arm: "tuned_specialist".to_string(),
            prompt_suffix: format!(
                "Always attempt a concrete solution and verify final answer syntax.{sig_note}"
            ),
            temperature: Some((base_temperature * 1.05 * 1000.0).round() / 1000.0)
                .map(|t| t.min(1.3)),
            max_new_tokens: Some(base_max_new_tokens),
        },
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bandit_failure_gate_and_gsme_archive_enforce_invariants() {
        assert_eq!(
            validate_evolve_blocks("# EVOLVE-BLOCK-START\nx=1\n# EVOLVE-BLOCK-END\n"),
            (true, 1)
        );
        assert!(!validate_evolve_blocks("# EVOLVE-BLOCK-START\nx=1\n").0);

        let mut bandit = AIDE85Bandit::new(0.7, 1.4, 0);
        for step in 0..5 {
            let (arm, fork) = bandit.select_arm();
            assert!(!fork);
            bandit.record(arm, 0.5 + 0.05 * step as f64).unwrap();
        }
        let (_arm5, fork5) = bandit.select_arm();
        assert!(fork5);

        let mut gate = FailureMemoryGate::default();
        for _ in 0..10 {
            gate.record_outcome(true, None);
        }
        gate.record_outcome(false, Some("sig-a"));
        assert!(gate.rolling_bug_rate() < 0.15);
        assert!(gate.active_signatures().is_empty());
        for sig in ["sig-b", "sig-c", "sig-d"] {
            gate.record_outcome(false, Some(sig));
        }
        assert_eq!(gate.active_signatures(), vec!["sig-b", "sig-c", "sig-d"]);

        let mut archive = GSMEArchive::new();
        assert!(
            archive
                .submit(GSMECell {
                    where_surface: "config".to_string(),
                    why_pathology: "thinking-runaway".to_string(),
                    patch_id: "p1".to_string(),
                    private_score: 0.04,
                    payload: BTreeMap::from([("max_new_tokens".to_string(), "320".to_string())]),
                })
                .unwrap()
        );
        assert!(
            archive
                .submit(GSMECell {
                    where_surface: "task_wrapper_prompt".to_string(),
                    why_pathology: "careless-verification".to_string(),
                    patch_id: "p2".to_string(),
                    private_score: 0.06,
                    payload: BTreeMap::from([("suffix".to_string(), "verify".to_string())]),
                })
                .unwrap()
        );
        let recomb = archive.recombine("p1", "p2").unwrap();
        assert_eq!(recomb.payload.len(), 2);

        for p in default_candidate_patches(1.0, 256, &gate.active_signatures()) {
            p.validate().unwrap();
        }
    }
}
