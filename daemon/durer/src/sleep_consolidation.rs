use serde::{Deserialize, Serialize};

use crate::error::DurerError;

/// Default `τ₂` FP32 null-space deflation fraction triggering `τ₄` sleep consolidation (`60%`).
pub const SLEEP_DEFLATION_TRIGGER: f64 = 0.60;

/// Default number of sequential `τ₂/τ₃` steps before triggering a `τ₄` sleep re-anchoring cycle.
pub const DEFAULT_SLEEP_CYCLE_STEPS: usize = 200;

/// Default Identity Preference Optimization (`IPO`) regularization parameter for `SCoL`/`SEAL`.
pub const DEFAULT_IPO_BETA: f64 = 0.1;

/// Episodic payload categories strictly barred from parametric baking or Cartridge KV (`ADR-0005`).
pub const EPISODIC_PAYLOAD_KINDS: [&str; 6] = [
    "exact_fact",
    "commit_hash",
    "timestamp",
    "biographical",
    "receipt_id",
    "identifier",
];

/// Decision on whether `τ₄` sleep consolidation (`SOAP` + `SCoL` + `Prompt Pursuit`) must run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SleepTriggerDecision {
    pub protected_rank: usize,
    pub total_ffn_dim: usize,
    pub deflation_ratio: f64,
    pub deflation_threshold: f64,
    pub wise_shards_used: usize,
    pub max_wise_shards: usize,
    pub steps_since_sleep: usize,
    pub max_cycle_steps: usize,
    pub should_trigger_sleep: bool,
    pub reasons: Vec<String>,
}

/// Evaluate whether accumulated null-space deflation, `WISE` shards, or step count trigger `τ₄` sleep.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_sleep_trigger(
    protected_rank: usize,
    total_ffn_dim: usize,
    wise_shards_used: usize,
    max_wise_shards: usize,
    steps_since_sleep: usize,
    max_cycle_steps: usize,
    deflation_threshold: f64,
) -> Result<SleepTriggerDecision, DurerError> {
    if total_ffn_dim == 0 {
        return Err(DurerError::InvalidInput(
            "total_ffn_dim must be positive".to_string(),
        ));
    }
    if protected_rank > total_ffn_dim {
        return Err(DurerError::InvalidInput(format!(
            "protected_rank ({protected_rank}) cannot exceed total_ffn_dim ({total_ffn_dim})"
        )));
    }
    if max_wise_shards == 0 {
        return Err(DurerError::InvalidInput(
            "max_wise_shards must be positive".to_string(),
        ));
    }
    if max_cycle_steps == 0 {
        return Err(DurerError::InvalidInput(
            "max_cycle_steps must be positive".to_string(),
        ));
    }
    if !deflation_threshold.is_finite() || deflation_threshold <= 0.0 || deflation_threshold > 1.0 {
        return Err(DurerError::InvalidInput(format!(
            "deflation_threshold must lie in (0, 1], got {deflation_threshold}"
        )));
    }

    let deflation_ratio = (protected_rank as f64) / (total_ffn_dim as f64);
    let mut reasons = Vec::new();
    if deflation_ratio >= deflation_threshold {
        reasons.push("null_space_deflation_limit".to_string());
    }
    if wise_shards_used >= max_wise_shards {
        reasons.push("wise_shard_saturation".to_string());
    }
    if steps_since_sleep >= max_cycle_steps {
        reasons.push("sleep_cycle_step_limit".to_string());
    }

    Ok(SleepTriggerDecision {
        protected_rank,
        total_ffn_dim,
        deflation_ratio,
        deflation_threshold,
        wise_shards_used,
        max_wise_shards,
        steps_since_sleep,
        max_cycle_steps,
        should_trigger_sleep: !reasons.is_empty(),
        reasons,
    })
}

/// Routing verdict enforcing the `ADR-0005` parametric-vs-retrieval split.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryRoutingDecision {
    pub payload_kind: String,
    pub route: String,
    pub allow_parametric_bake: bool,
    pub allow_cartridge_kv: bool,
    pub requires_cas_retrieval: bool,
    pub rationale: String,
}

/// Enforce `ADR-0005`: episodic facts route strictly to non-parametric CAS retrieval, never into weights.
pub fn route_memory_payload(payload_kind: &str) -> Result<MemoryRoutingDecision, DurerError> {
    let normalized = payload_kind.trim().to_ascii_lowercase();
    if EPISODIC_PAYLOAD_KINDS.contains(&normalized.as_str()) {
        return Ok(MemoryRoutingDecision {
            payload_kind: normalized,
            route: "cas_retrieval".to_string(),
            allow_parametric_bake: false,
            allow_cartridge_kv: false,
            requires_cas_retrieval: true,
            rationale: "ADR-0005: episodic facts barred from parametric/Cartridge baking; use CAS retrieval".to_string(),
        });
    }

    match normalized.as_str() {
        "procedural" | "skill" | "cot_trace" | "verified_prompt" => Ok(MemoryRoutingDecision {
            payload_kind: normalized,
            route: "parametric_bake".to_string(),
            allow_parametric_bake: true,
            allow_cartridge_kv: false,
            requires_cas_retrieval: false,
            rationale: "Validated procedural/CoT traces eligible for Prompt Pursuit / SCoL baking"
                .to_string(),
        }),
        "domain_framing" | "static_corpus" | "theorem_index" => Ok(MemoryRoutingDecision {
            payload_kind: normalized,
            route: "cartridge_kv".to_string(),
            allow_parametric_bake: false,
            allow_cartridge_kv: true,
            requires_cas_retrieval: false,
            rationale:
                "Static corpus framing eligible for synthetic Cartridge KV prefix distillation"
                    .to_string(),
        }),
        _ => Err(DurerError::InvalidInput(format!(
            "unsupported memory payload_kind '{payload_kind}'"
        ))),
    }
}

/// Pairwise Identity Preference Optimization (`IPO`) objective metrics for `SCoL`/`SEAL`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IpoPairMetrics {
    pub beta: f64,
    pub margin: f64,
    pub target_margin: f64,
    pub loss: f64,
    pub prefers_winner: bool,
}

/// Compute `L_IPO = (margin - 1/(2*beta))^2` where `margin = (logp_w - ref_w) - (logp_l - ref_l)`.
pub fn compute_ipo_preference_loss(
    logp_win: f64,
    logp_lose: f64,
    ref_logp_win: f64,
    ref_logp_lose: f64,
    beta: f64,
) -> Result<IpoPairMetrics, DurerError> {
    if !logp_win.is_finite()
        || !logp_lose.is_finite()
        || !ref_logp_win.is_finite()
        || !ref_logp_lose.is_finite()
    {
        return Err(DurerError::InvalidInput(
            "log-probabilities must all be finite".to_string(),
        ));
    }
    if !beta.is_finite() || beta <= 0.0 {
        return Err(DurerError::InvalidInput(format!(
            "IPO beta must be positive and finite, got {beta}"
        )));
    }
    let margin = (logp_win - ref_logp_win) - (logp_lose - ref_logp_lose);
    let target_margin = 1.0 / (2.0 * beta);
    let loss = (margin - target_margin).powi(2);
    Ok(IpoPairMetrics {
        beta,
        margin,
        target_margin,
        loss,
        prefers_winner: margin > 0.0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sleep_trigger_fires_at_60_percent_deflation_or_shard_or_cycle_cap() {
        let healthy =
            evaluate_sleep_trigger(2211, 12288, 2, 6, 40, 200, SLEEP_DEFLATION_TRIGGER).unwrap();
        assert!(!healthy.should_trigger_sleep);
        assert!(healthy.reasons.is_empty());

        let deflated =
            evaluate_sleep_trigger(7373, 12288, 2, 6, 40, 200, SLEEP_DEFLATION_TRIGGER).unwrap();
        assert!(deflated.should_trigger_sleep);
        assert_eq!(deflated.reasons, vec!["null_space_deflation_limit"]);

        let shards =
            evaluate_sleep_trigger(100, 12288, 6, 6, 40, 200, SLEEP_DEFLATION_TRIGGER).unwrap();
        assert!(shards.should_trigger_sleep);
        assert_eq!(shards.reasons, vec!["wise_shard_saturation"]);

        let cycle =
            evaluate_sleep_trigger(100, 12288, 1, 6, 200, 200, SLEEP_DEFLATION_TRIGGER).unwrap();
        assert!(cycle.should_trigger_sleep);
        assert_eq!(cycle.reasons, vec!["sleep_cycle_step_limit"]);
    }

    #[test]
    fn adr0005_router_blocks_episodic_baking_and_routes_procedural_vs_framing() {
        for kind in EPISODIC_PAYLOAD_KINDS {
            let dec = route_memory_payload(kind).unwrap();
            assert_eq!(dec.route, "cas_retrieval");
            assert!(!dec.allow_parametric_bake);
            assert!(!dec.allow_cartridge_kv);
            assert!(dec.requires_cas_retrieval);
        }

        let proc_dec = route_memory_payload("verified_prompt").unwrap();
        assert_eq!(proc_dec.route, "parametric_bake");
        assert!(proc_dec.allow_parametric_bake);

        let cart_dec = route_memory_payload("static_corpus").unwrap();
        assert_eq!(cart_dec.route, "cartridge_kv");
        assert!(cart_dec.allow_cartridge_kv);

        assert!(route_memory_payload("arbitrary_unclassified_blob").is_err());
    }

    #[test]
    fn ipo_preference_loss_vanishes_at_target_margin() {
        // beta = 0.1 => target_margin = 5.0
        let optimal = compute_ipo_preference_loss(-1.0, -6.0, -2.0, -2.0, 0.1).unwrap();
        assert!(optimal.prefers_winner);
        assert!((optimal.target_margin - 5.0).abs() < 1e-12);
        assert!(optimal.loss.abs() < 1e-12);

        let suboptimal = compute_ipo_preference_loss(-2.0, -3.0, -2.0, -2.0, 0.1).unwrap();
        assert!(suboptimal.loss > optimal.loss);
    }
}
