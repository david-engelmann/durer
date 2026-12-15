use std::collections::HashMap;

use serde::{Deserialize, Serialize};

use crate::error::DurerError;
use crate::splits::sha256_hex;

/// Mandatory immutable human golden floor preventing synthetic collapse (`ADR-0005`).
pub const MIN_HUMAN_ANCHOR_FRACTION: f64 = 0.25;

/// Default zero-signal fraction threshold above which AZR synthesis activates.
pub const DEFAULT_ZERO_SIGNAL_THRESHOLD: f64 = 0.65;

/// Diagnostic summary of current curriculum solve-rate distribution and saturation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FrontierStats {
    pub n_prompts: usize,
    pub all_pass_frac: f64,
    pub all_fail_frac: f64,
    pub zero_signal_frac: f64,
    pub frontier_frac: f64,
    pub mean_proposer_reward: f64,
    pub should_synthesize: bool,
}

/// Tagged training example identifier tracking human vs synthetic provenance.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CurriculumItem {
    pub id: String,
    pub provenance: String,
}

/// Verified curriculum mix enforcing the `MIN_HUMAN_ANCHOR_FRACTION` floor.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CurriculumMix {
    pub items: Vec<CurriculumItem>,
    pub total_count: usize,
    pub human_count: usize,
    pub synthetic_count: usize,
    pub human_fraction: f64,
    pub min_human_fraction: f64,
    pub mix_sha256: String,
}

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

fn seeded_shuffle<T>(items: &mut [T], seed: u64) {
    let mut state = seed ^ 0xa076_1d64_78bd_642f;
    for i in (1..items.len()).rev() {
        let j = (splitmix64(&mut state) % ((i + 1) as u64)) as usize;
        items.swap(i, j);
    }
}

/// Absolute Zero Reasoner (`AZR`) frontier proposer reward `1 - r_bar` strictly on `(0, 1)`.
pub fn azr_proposer_reward(solve_rate: f64) -> f64 {
    if !solve_rate.is_finite() || solve_rate <= 0.0 || solve_rate >= 1.0 {
        0.0
    } else {
        1.0 - solve_rate
    }
}

/// Inspect per-prompt solve rates `[0, 1]` and decide if frontier `AZR` synthesis should trigger.
pub fn evaluate_frontier_stats(
    solve_rates: &[f64],
    zero_signal_threshold: f64,
) -> Result<FrontierStats, DurerError> {
    if solve_rates.is_empty() {
        return Err(DurerError::InvalidInput(
            "solve_rates must be non-empty".to_string(),
        ));
    }
    if !zero_signal_threshold.is_finite() || !(0.0..=1.0).contains(&zero_signal_threshold) {
        return Err(DurerError::InvalidInput(format!(
            "zero_signal_threshold must lie in [0, 1], got {zero_signal_threshold}"
        )));
    }

    let n = solve_rates.len();
    let mut all_pass = 0_usize;
    let mut all_fail = 0_usize;
    let mut frontier = 0_usize;
    let mut reward_sum = 0.0_f64;

    for &rate in solve_rates {
        if !rate.is_finite() || !(0.0..=1.0).contains(&rate) {
            return Err(DurerError::InvalidInput(format!(
                "solve rate must lie in [0, 1], got {rate}"
            )));
        }
        if rate >= 1.0 - 1e-12 {
            all_pass += 1;
        } else if rate <= 1e-12 {
            all_fail += 1;
        }
        if (0.2 - 1e-12..=0.8 + 1e-12).contains(&rate) {
            frontier += 1;
        }
        reward_sum += azr_proposer_reward(rate);
    }

    let nf = n as f64;
    let all_pass_frac = all_pass as f64 / nf;
    let all_fail_frac = all_fail as f64 / nf;
    let zero_signal_frac = all_pass_frac + all_fail_frac;
    let frontier_frac = frontier as f64 / nf;
    let mean_proposer_reward = reward_sum / nf;
    let should_synthesize = zero_signal_frac > zero_signal_threshold;

    Ok(FrontierStats {
        n_prompts: n,
        all_pass_frac,
        all_fail_frac,
        zero_signal_frac,
        frontier_frac,
        mean_proposer_reward,
        should_synthesize,
    })
}

/// Mix human golden examples with synthetic AZR tasks while strictly enforcing `>= 25%` human floor.
pub fn mix_curriculum_provenance(
    human_ids: &[String],
    synthetic_ids: &[String],
    target_n: usize,
    min_human_fraction: f64,
    seed: u64,
) -> Result<CurriculumMix, DurerError> {
    if !min_human_fraction.is_finite()
        || min_human_fraction < MIN_HUMAN_ANCHOR_FRACTION - 1e-12
        || min_human_fraction > 1.0
    {
        return Err(DurerError::InvalidInput(format!(
            "min_human_fraction must lie in [{MIN_HUMAN_ANCHOR_FRACTION}, 1.0], got {min_human_fraction} (ADR-0005 anti-MAD floor)"
        )));
    }
    if target_n == 0 {
        return Err(DurerError::InvalidInput(
            "target_n must be >= 1".to_string(),
        ));
    }
    if human_ids.is_empty() {
        return Err(DurerError::InvalidInput(
            "human_ids cannot be empty; ADR-0005 requires immutable human golden anchors"
                .to_string(),
        ));
    }

    // Deduplicate while preserving input order so counts remain truthful.
    let mut human_pool: Vec<String> = Vec::with_capacity(human_ids.len());
    let mut seen: HashMap<&str, &str> = HashMap::new();
    for id in human_ids {
        if seen.insert(id.as_str(), "human_golden").is_none() {
            human_pool.push(id.clone());
        }
    }
    let mut syn_pool: Vec<String> = Vec::with_capacity(synthetic_ids.len());
    for id in synthetic_ids {
        if seen.insert(id.as_str(), "azr_synthetic").is_none() {
            syn_pool.push(id.clone());
        }
    }

    seeded_shuffle(&mut human_pool, seed);
    seeded_shuffle(&mut syn_pool, seed.wrapping_add(1));

    let effective_floor = min_human_fraction.max(MIN_HUMAN_ANCHOR_FRACTION);
    let max_total_by_floor = ((human_pool.len() as f64) / effective_floor + 1e-12).floor() as usize;
    let desired_total = target_n
        .min(human_pool.len() + syn_pool.len())
        .min(max_total_by_floor)
        .max(1);

    let min_human_req = (((desired_total as f64) * effective_floor) - 1e-12).ceil() as usize;
    let req_human = min_human_req.max(1).min(human_pool.len());
    let mut syn_count = desired_total.saturating_sub(req_human).min(syn_pool.len());
    let human_count = (desired_total - syn_count).min(human_pool.len());

    while syn_count > 0
        && ((human_count as f64) / ((human_count + syn_count) as f64)) < effective_floor - 1e-12
    {
        syn_count -= 1;
    }

    let mut items = Vec::with_capacity(human_count + syn_count);
    for id in human_pool.into_iter().take(human_count) {
        items.push(CurriculumItem {
            id,
            provenance: "human_golden".to_string(),
        });
    }
    for id in syn_pool.into_iter().take(syn_count) {
        items.push(CurriculumItem {
            id,
            provenance: "azr_synthetic".to_string(),
        });
    }
    seeded_shuffle(&mut items, seed.wrapping_add(2));

    let total_count = items.len();
    let human_fraction = human_count as f64 / total_count as f64;
    let payload_bytes = serde_json::to_vec(&items)?;
    let mix_sha256 = sha256_hex(&payload_bytes);

    Ok(CurriculumMix {
        items,
        total_count,
        human_count,
        synthetic_count: syn_count,
        human_fraction,
        min_human_fraction: effective_floor,
        mix_sha256,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn azr_reward_peaks_in_frontier_and_zeroes_at_extremes() {
        assert_eq!(azr_proposer_reward(0.0), 0.0);
        assert_eq!(azr_proposer_reward(1.0), 0.0);
        assert_eq!(azr_proposer_reward(-0.1), 0.0);
        assert_eq!(azr_proposer_reward(f64::NAN), 0.0);
        assert!((azr_proposer_reward(0.25) - 0.75).abs() < 1e-12);
        assert!((azr_proposer_reward(0.5) - 0.5).abs() < 1e-12);
    }

    #[test]
    fn frontier_stats_triggers_synthesis_when_saturated() {
        let saturated = [0.0, 0.0, 1.0, 1.0, 1.0, 0.5];
        let stats = evaluate_frontier_stats(&saturated, DEFAULT_ZERO_SIGNAL_THRESHOLD).unwrap();
        assert_eq!(stats.n_prompts, 6);
        assert!(stats.zero_signal_frac > 0.8);
        assert!(stats.should_synthesize);

        let healthy = [0.25, 0.5, 0.75, 0.4, 0.6];
        let h_stats = evaluate_frontier_stats(&healthy, DEFAULT_ZERO_SIGNAL_THRESHOLD).unwrap();
        assert!((h_stats.frontier_frac - 1.0).abs() < 1e-12);
        assert!(!h_stats.should_synthesize);
    }

    #[test]
    fn mix_curriculum_enforces_25pct_human_floor_and_determinism() {
        let humans: Vec<String> = (0..10).map(|i| format!("h:{i}")).collect();
        let synthetics: Vec<String> = (0..100).map(|i| format!("s:{i}")).collect();

        // Floor < 0.25 must fail closed.
        assert!(mix_curriculum_provenance(&humans, &synthetics, 40, 0.10, 7).is_err());
        assert!(mix_curriculum_provenance(&[], &synthetics, 20, 0.25, 7).is_err());

        // 10 humans at >= 0.25 caps total mix at 40 (10 human + 30 synthetic) even if 100 synthetics exist.
        let mix_a = mix_curriculum_provenance(&humans, &synthetics, 80, 0.25, 42).unwrap();
        let mix_b = mix_curriculum_provenance(&humans, &synthetics, 80, 0.25, 42).unwrap();
        assert_eq!(mix_a, mix_b);
        assert_eq!(mix_a.human_count, 10);
        assert_eq!(mix_a.synthetic_count, 30);
        assert_eq!(mix_a.total_count, 40);
        assert!(mix_a.human_fraction >= 0.25 - 1e-12);
    }
}
