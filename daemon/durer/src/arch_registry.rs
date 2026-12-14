use serde::Serialize;

use crate::error::DurerError;

/// Homogeneous layer block signature inside a transformer checkpoint.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct LayerGroupSpec {
    pub name: &'static str,
    pub count: usize,
    pub attention_type: &'static str,
    pub num_q_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub has_v_proj: bool,
    pub has_double_width_gated_q: bool,
    pub symmetry_group: &'static str,
    pub window_size: Option<usize>,
    pub partial_rope_dims: Option<usize>,
}

/// Canonical tensor, licensing, and memory specification for an open-weight checkpoint.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ModelArchSpec {
    pub model_id: &'static str,
    pub role: &'static str,
    pub license: &'static str,
    pub text_params: u64,
    pub mtp_params: u64,
    pub bf16_gb: f64,
    pub fp8_gb: Option<f64>,
    pub num_layers: usize,
    pub hidden_dim: usize,
    pub ffn_dim: usize,
    pub vocab_size: usize,
    pub tied_embeddings: bool,
    pub native_context: usize,
    pub max_context_yarn: Option<usize>,
    pub norm_type: &'static str,
    pub activation: &'static str,
    pub logit_softcap: Option<f64>,
    pub vision_tower_mounted: bool,
    pub layer_groups: &'static [LayerGroupSpec],
}

const QWEN3_8B_GROUPS: [LayerGroupSpec; 1] = [LayerGroupSpec {
    name: "gqa",
    count: 36,
    attention_type: "gqa",
    num_q_heads: 32,
    num_kv_heads: 8,
    head_dim: 128,
    has_v_proj: true,
    has_double_width_gated_q: false,
    symmetry_group: "GL(d_k)xGL(d_v)xS_H",
    window_size: None,
    partial_rope_dims: None,
}];

const QWEN3_8_27B_GROUPS: [LayerGroupSpec; 2] = [
    LayerGroupSpec {
        name: "gated_deltanet",
        count: 48,
        attention_type: "Qwen3_5GatedDeltaNet",
        num_q_heads: 48,
        num_kv_heads: 48,
        head_dim: 128,
        has_v_proj: true,
        has_double_width_gated_q: false,
        symmetry_group: "O(d_k)",
        window_size: None,
        partial_rope_dims: None,
    },
    LayerGroupSpec {
        name: "full_attention_every_4th",
        count: 16,
        attention_type: "full_attention",
        num_q_heads: 48,
        num_kv_heads: 8,
        head_dim: 128,
        has_v_proj: true,
        has_double_width_gated_q: true,
        symmetry_group: "split_q_gate_GL(d_k)",
        window_size: None,
        partial_rope_dims: Some(64),
    },
];

const GEMMA4_31B_GROUPS: [LayerGroupSpec; 2] = [
    LayerGroupSpec {
        name: "sliding_attention",
        count: 50,
        attention_type: "sliding_attention",
        num_q_heads: 32,
        num_kv_heads: 16,
        head_dim: 256,
        has_v_proj: true,
        has_double_width_gated_q: false,
        symmetry_group: "O(d_k)",
        window_size: Some(1024),
        partial_rope_dims: None,
    },
    LayerGroupSpec {
        name: "global_k_eq_v_attention",
        count: 10,
        attention_type: "full_attention_k_eq_v",
        num_q_heads: 16,
        num_kv_heads: 4,
        head_dim: 512,
        has_v_proj: false,
        has_double_width_gated_q: false,
        symmetry_group: "S_512",
        window_size: None,
        partial_rope_dims: None,
    },
];

const GOEDEL_8B_GROUPS: [LayerGroupSpec; 1] = [LayerGroupSpec {
    name: "gqa",
    count: 36,
    attention_type: "gqa",
    num_q_heads: 32,
    num_kv_heads: 8,
    head_dim: 128,
    has_v_proj: true,
    has_double_width_gated_q: false,
    symmetry_group: "GL(d_k)xGL(d_v)xS_H",
    window_size: None,
    partial_rope_dims: None,
}];

const GOEDEL_32B_GROUPS: [LayerGroupSpec; 1] = [LayerGroupSpec {
    name: "gqa",
    count: 64,
    attention_type: "gqa",
    num_q_heads: 64,
    num_kv_heads: 8,
    head_dim: 128,
    has_v_proj: true,
    has_double_width_gated_q: false,
    symmetry_group: "GL(d_k)xGL(d_v)xS_H",
    window_size: None,
    partial_rope_dims: None,
}];

const QWEN3_0_6B_GROUPS: [LayerGroupSpec; 1] = [LayerGroupSpec {
    name: "gqa",
    count: 28,
    attention_type: "gqa",
    num_q_heads: 16,
    num_kv_heads: 8,
    head_dim: 128,
    has_v_proj: true,
    has_double_width_gated_q: false,
    symmetry_group: "GL(d_k)xGL(d_v)xS_H",
    window_size: None,
    partial_rope_dims: None,
}];

const QWEN3_1_7B_GROUPS: [LayerGroupSpec; 1] = [LayerGroupSpec {
    name: "gqa",
    count: 28,
    attention_type: "gqa",
    num_q_heads: 16,
    num_kv_heads: 8,
    head_dim: 128,
    has_v_proj: true,
    has_double_width_gated_q: false,
    symmetry_group: "GL(d_k)xGL(d_v)xS_H",
    window_size: None,
    partial_rope_dims: None,
}];

const SPECS: [ModelArchSpec; 7] = [
    ModelArchSpec {
        model_id: "Qwen/Qwen3-8B",
        role: "single_gpu_dev_policy_and_critic",
        license: "Apache-2.0",
        text_params: 8_190_735_360,
        mtp_params: 0,
        bf16_gb: 16.38,
        fp8_gb: Some(9.40),
        num_layers: 36,
        hidden_dim: 4096,
        ffn_dim: 12288,
        vocab_size: 151_936,
        tied_embeddings: false,
        native_context: 40_960,
        max_context_yarn: Some(131_072),
        norm_type: "per_head_qk_rmsnorm",
        activation: "SwiGLU",
        logit_softcap: None,
        vision_tower_mounted: false,
        layer_groups: &QWEN3_8B_GROUPS,
    },
    ModelArchSpec {
        model_id: "Qwen/Qwen3.8-27B",
        role: "prod_hybrid_policy_and_mtp_drafter",
        license: "Apache-2.0",
        text_params: 26_895_998_464,
        mtp_params: 424_699_392,
        bf16_gb: 54.64,
        fp8_gb: None,
        num_layers: 64,
        hidden_dim: 5120,
        ffn_dim: 17408,
        vocab_size: 151_936,
        tied_embeddings: false,
        native_context: 131_072,
        max_context_yarn: None,
        norm_type: "zero_centered_one_plus_w_rmsnorm",
        activation: "SwiGLU",
        logit_softcap: None,
        vision_tower_mounted: false,
        layer_groups: &QWEN3_8_27B_GROUPS,
    },
    ModelArchSpec {
        model_id: "google/gemma-4-31B-it",
        role: "prod_long_context_dense_policy",
        license: "Apache-2.0",
        text_params: 30_697_345_340,
        mtp_params: 0,
        bf16_gb: 61.39,
        fp8_gb: None,
        num_layers: 60,
        hidden_dim: 5376,
        ffn_dim: 21504,
        vocab_size: 262_144,
        tied_embeddings: true,
        native_context: 262_144,
        max_context_yarn: None,
        norm_type: "4_sandwich_rmsnorm_plus_layer_scalar",
        activation: "GeGLU",
        logit_softcap: Some(30.0),
        vision_tower_mounted: false,
        layer_groups: &GEMMA4_31B_GROUPS,
    },
    ModelArchSpec {
        model_id: "Goedel-LM/Goedel-Prover-V2-8B",
        role: "co_resident_lean4_prover_8b",
        license: "Apache-2.0",
        text_params: 8_190_735_360,
        mtp_params: 0,
        bf16_gb: 16.38,
        fp8_gb: Some(9.40),
        num_layers: 36,
        hidden_dim: 4096,
        ffn_dim: 12288,
        vocab_size: 151_936,
        tied_embeddings: false,
        native_context: 40_960,
        max_context_yarn: Some(131_072),
        norm_type: "per_head_qk_rmsnorm",
        activation: "SwiGLU",
        logit_softcap: None,
        vision_tower_mounted: false,
        layer_groups: &GOEDEL_8B_GROUPS,
    },
    ModelArchSpec {
        model_id: "Goedel-LM/Goedel-Prover-V2-32B",
        role: "co_resident_lean4_prover_32b",
        license: "Apache-2.0",
        text_params: 32_762_123_264,
        mtp_params: 0,
        bf16_gb: 65.52,
        fp8_gb: Some(34.32),
        num_layers: 64,
        hidden_dim: 5120,
        ffn_dim: 25600,
        vocab_size: 151_936,
        tied_embeddings: false,
        native_context: 40_960,
        max_context_yarn: Some(131_072),
        norm_type: "per_head_qk_rmsnorm",
        activation: "SwiGLU",
        logit_softcap: None,
        vision_tower_mounted: false,
        layer_groups: &GOEDEL_32B_GROUPS,
    },
    ModelArchSpec {
        model_id: "Qwen/Qwen3-0.6B",
        role: "mac_dev_policy",
        license: "Apache-2.0",
        text_params: 596_049_920,
        mtp_params: 0,
        bf16_gb: 1.19,
        fp8_gb: None,
        num_layers: 28,
        hidden_dim: 1024,
        ffn_dim: 3072,
        vocab_size: 151_936,
        tied_embeddings: true,
        native_context: 40_960,
        max_context_yarn: Some(131_072),
        norm_type: "per_head_qk_rmsnorm",
        activation: "SwiGLU",
        logit_softcap: None,
        vision_tower_mounted: false,
        layer_groups: &QWEN3_0_6B_GROUPS,
    },
    ModelArchSpec {
        model_id: "Qwen/Qwen3-1.7B",
        role: "mac_dev_policy",
        license: "Apache-2.0",
        text_params: 1_720_574_976,
        mtp_params: 0,
        bf16_gb: 3.44,
        fp8_gb: None,
        num_layers: 28,
        hidden_dim: 2048,
        ffn_dim: 6144,
        vocab_size: 151_936,
        tied_embeddings: true,
        native_context: 40_960,
        max_context_yarn: Some(131_072),
        norm_type: "per_head_qk_rmsnorm",
        activation: "SwiGLU",
        logit_softcap: None,
        vision_tower_mounted: false,
        layer_groups: &QWEN3_1_7B_GROUPS,
    },
];

/// Return all registered Apache-2.0 foundation model specifications.
pub fn all_model_specs() -> &'static [ModelArchSpec] {
    &SPECS
}

/// Lookup canonical architecture metadata for a registered checkpoint.
pub fn get_model_spec(model_id: &str) -> Result<&'static ModelArchSpec, DurerError> {
    SPECS
        .iter()
        .find(|spec| spec.model_id == model_id)
        .ok_or_else(|| DurerError::NotFound(format!("unregistered model checkpoint: '{model_id}'")))
}

/// Verify the checkpoint carries the mandatory permissive Apache-2.0 license.
pub fn validate_apache2_license(model_id: &str) -> Result<bool, DurerError> {
    let spec = get_model_spec(model_id)?;
    if spec.license != "Apache-2.0" {
        return Err(DurerError::InvalidInput(format!(
            "model '{model_id}' has non-Apache-2.0 license: '{}'",
            spec.license
        )));
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layer_group_counts_and_hybrid_signatures_hold() {
        for spec in all_model_specs() {
            assert_eq!(spec.license, "Apache-2.0");
            assert!(validate_apache2_license(spec.model_id).unwrap());
            let total_group_layers: usize = spec.layer_groups.iter().map(|g| g.count).sum();
            assert_eq!(total_group_layers, spec.num_layers);
        }
        let qwen27 = get_model_spec("Qwen/Qwen3.8-27B").unwrap();
        assert!(
            qwen27
                .layer_groups
                .iter()
                .any(|g| g.has_double_width_gated_q)
        );
        let gemma = get_model_spec("google/gemma-4-31B-it").unwrap();
        assert!(gemma.layer_groups.iter().any(|g| !g.has_v_proj));
        assert!(get_model_spec("unknown/model").is_err());
    }
}
