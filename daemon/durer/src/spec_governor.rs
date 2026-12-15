use serde::{Deserialize, Serialize};

use crate::arch_registry::get_model_spec;
use crate::error::DurerError;

/// Dynamic speculation shutoff ceiling (disabled above batch concurrency 32).
pub const MAX_SPEC_BATCH_CONCURRENCY: usize = 32;

/// Maximum speculative draft token depth `k in {2, 3}`.
pub const MAX_SPEC_DRAFT_DEPTH: usize = 3;

/// Default minimum draft acceptance rate before triggering tau_5 co-evolution.
pub const DEFAULT_MIN_ACCEPTANCE_RATE: f64 = 0.25;

/// Default sequence-level off-policy KL ceiling above which stale sequences are masked.
pub const DEFAULT_OFF_POLICY_KL_THRESHOLD: f64 = 0.5;

/// Default DAPO Clip-Higher importance-sampling ratio bounds.
pub const DEFAULT_IS_CLIP_LOW: f64 = 0.8;
pub const DEFAULT_IS_CLIP_HIGH: f64 = 1.28;

/// Governance decision emitted by the tau_5 speculative rollout controller.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpeculativeDecision {
    pub model_id: String,
    pub draft_architecture: String,
    pub active_batch_size: usize,
    pub acceptance_rate: f64,
    pub min_acceptance_rate: f64,
    pub enabled: bool,
    pub draft_depth: usize,
    pub needs_draft_coevolution: bool,
    pub reason: String,
}

/// Per-sequence off-policy importance-sampling and KL sequence masking result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SequenceOffPolicyMask {
    pub index: usize,
    pub seq_len: usize,
    pub mean_k3_kl: f64,
    pub mean_clipped_is_ratio: f64,
    pub kept: bool,
    pub weight_scale: f64,
}

/// Batch summary of DAPO Clip-Higher IS weighting and KL sequence masking.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OffPolicyBatchMask {
    pub total_sequences: usize,
    pub kept_sequences: usize,
    pub masked_sequences: usize,
    pub max_seq_kl: f64,
    pub clip_low: f64,
    pub clip_high: f64,
    pub sequences: Vec<SequenceOffPolicyMask>,
}

/// Govern tau_5 speculative decoding depth and dynamic shutoff above batch concurrency 32.
pub fn evaluate_speculative_governor(
    model_id: &str,
    active_batch_size: usize,
    acceptance_rate: f64,
    min_acceptance_rate: f64,
) -> Result<SpeculativeDecision, DurerError> {
    if !acceptance_rate.is_finite() || !(0.0..=1.0).contains(&acceptance_rate) {
        return Err(DurerError::InvalidInput(format!(
            "acceptance_rate must lie in [0, 1], got {acceptance_rate}"
        )));
    }
    if !min_acceptance_rate.is_finite() || !(0.0..=1.0).contains(&min_acceptance_rate) {
        return Err(DurerError::InvalidInput(format!(
            "min_acceptance_rate must lie in [0, 1], got {min_acceptance_rate}"
        )));
    }

    let draft_architecture = match get_model_spec(model_id) {
        Ok(spec) if spec.mtp_params > 0 || model_id.contains("Qwen3.8") => "native_mtp",
        _ if model_id.contains("Qwen3.8") => "native_mtp",
        _ => "eagle3_ttt",
    }
    .to_string();

    let needs_draft_coevolution = acceptance_rate < min_acceptance_rate;
    let (enabled, draft_depth, reason) = if active_batch_size > MAX_SPEC_BATCH_CONCURRENCY {
        (false, 0, "batch_concurrency_gt_32")
    } else if needs_draft_coevolution {
        (false, 0, "acceptance_below_threshold")
    } else {
        let depth = if active_batch_size <= 8 {
            MAX_SPEC_DRAFT_DEPTH
        } else {
            2
        };
        (true, depth, "active")
    };

    Ok(SpeculativeDecision {
        model_id: model_id.to_string(),
        draft_architecture,
        active_batch_size,
        acceptance_rate,
        min_acceptance_rate,
        enabled,
        draft_depth,
        needs_draft_coevolution,
        reason: reason.to_string(),
    })
}

/// Apply sequence-level k3 KL masking (`<= max_seq_kl`) and token-level clipped IS weighting.
pub fn compute_off_policy_kl_mask(
    logp_policy: &[Vec<f64>],
    logp_rollout: &[Vec<f64>],
    max_seq_kl: f64,
    clip_low: f64,
    clip_high: f64,
) -> Result<OffPolicyBatchMask, DurerError> {
    if logp_policy.len() != logp_rollout.len() {
        return Err(DurerError::InvalidInput(format!(
            "sequence batch length mismatch: {} vs {}",
            logp_policy.len(),
            logp_rollout.len()
        )));
    }
    if logp_policy.is_empty() {
        return Err(DurerError::InvalidInput(
            "logp_policy must be non-empty".to_string(),
        ));
    }
    if !max_seq_kl.is_finite() || max_seq_kl < 0.0 {
        return Err(DurerError::InvalidInput(format!(
            "max_seq_kl must be finite and >= 0, got {max_seq_kl}"
        )));
    }
    if !clip_low.is_finite() || !clip_high.is_finite() || clip_low <= 0.0 || clip_low > clip_high {
        return Err(DurerError::InvalidInput(format!(
            "invalid IS clip bounds [{clip_low}, {clip_high}]"
        )));
    }

    let mut sequences = Vec::with_capacity(logp_policy.len());
    let mut kept_sequences = 0_usize;

    for (index, (pol, roll)) in logp_policy.iter().zip(logp_rollout.iter()).enumerate() {
        if pol.len() != roll.len() || pol.is_empty() {
            return Err(DurerError::InvalidInput(format!(
                "sequence {index} has mismatched or empty token logprobs ({} vs {})",
                pol.len(),
                roll.len()
            )));
        }

        let mut k3_sum = 0.0_f64;
        let mut is_sum = 0.0_f64;
        for (&lp_pol, &lp_roll) in pol.iter().zip(roll.iter()) {
            if !lp_pol.is_finite() || !lp_roll.is_finite() {
                return Err(DurerError::InvalidInput(format!(
                    "non-finite logprob in sequence {index}"
                )));
            }
            let r_kl = (lp_roll - lp_pol).clamp(-20.0, 20.0);
            let k3 = r_kl.exp() - r_kl - 1.0;
            let is_ratio = (lp_pol - lp_roll)
                .clamp(-20.0, 20.0)
                .exp()
                .clamp(clip_low, clip_high);
            k3_sum += k3;
            is_sum += is_ratio;
        }

        let len_f = pol.len() as f64;
        let mean_k3_kl = k3_sum / len_f;
        let mean_clipped_is_ratio = is_sum / len_f;
        let kept = mean_k3_kl <= max_seq_kl;
        if kept {
            kept_sequences += 1;
        }
        let weight_scale = if kept { mean_clipped_is_ratio } else { 0.0 };

        sequences.push(SequenceOffPolicyMask {
            index,
            seq_len: pol.len(),
            mean_k3_kl,
            mean_clipped_is_ratio,
            kept,
            weight_scale,
        });
    }

    let total_sequences = sequences.len();
    let masked_sequences = total_sequences - kept_sequences;
    Ok(OffPolicyBatchMask {
        total_sequences,
        kept_sequences,
        masked_sequences,
        max_seq_kl,
        clip_low,
        clip_high,
        sequences,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn speculative_governor_enforces_depth_and_batch32_shutoff() {
        let small = evaluate_speculative_governor("Qwen/Qwen3-8B", 4, 0.72, 0.25).unwrap();
        assert!(small.enabled);
        assert_eq!(small.draft_depth, 3);
        assert_eq!(small.draft_architecture, "eagle3_ttt");
        assert!(!small.needs_draft_coevolution);

        let med = evaluate_speculative_governor("Qwen/Qwen3.8-27B", 16, 0.65, 0.25).unwrap();
        assert!(med.enabled);
        assert_eq!(med.draft_depth, 2);
        assert_eq!(med.draft_architecture, "native_mtp");

        let large = evaluate_speculative_governor("Qwen/Qwen3.8-27B", 33, 0.80, 0.25).unwrap();
        assert!(!large.enabled);
        assert_eq!(large.draft_depth, 0);
        assert_eq!(large.reason, "batch_concurrency_gt_32");

        let desync = evaluate_speculative_governor("Qwen/Qwen3-8B", 4, 0.15, 0.25).unwrap();
        assert!(!desync.enabled);
        assert!(desync.needs_draft_coevolution);
        assert_eq!(desync.reason, "acceptance_below_threshold");
    }

    #[test]
    fn off_policy_mask_clips_is_ratio_and_zeros_stale_sequences() {
        let pol = vec![vec![-1.0, -1.2, -0.8], vec![-3.0, -3.2, -3.5]];
        let roll = vec![vec![-1.0, -1.2, -0.8], vec![-1.0, -1.0, -1.0]];
        let mask = compute_off_policy_kl_mask(&pol, &roll, 0.5, 0.8, 1.28).unwrap();
        assert_eq!(mask.total_sequences, 2);
        assert_eq!(mask.kept_sequences, 1);
        assert_eq!(mask.masked_sequences, 1);
        assert!(mask.sequences[0].kept);
        assert!((mask.sequences[0].weight_scale - 1.0).abs() < 1e-12);
        assert!(!mask.sequences[1].kept);
        assert_eq!(mask.sequences[1].weight_scale, 0.0);
        assert!(mask.sequences[1].mean_clipped_is_ratio >= 0.8 - 1e-12);
    }
}
