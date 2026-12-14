"""Per-layer operator, norm, and symmetry group descriptors for Durer's 2026 foundation stack."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class LayerGroupSpec:
    """Homogeneous layer block signature inside a transformer checkpoint."""

    name: str
    count: int
    attention_type: str
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    has_v_proj: bool
    has_double_width_gated_q: bool
    symmetry_group: str
    window_size: int | None = None
    partial_rope_dims: int | None = None


@dataclass(frozen=True)
class ModelArchSpec:
    """Canonical tensor, licensing, and memory specification for an open-weight checkpoint."""

    model_id: str
    role: str
    license: str
    text_params: int
    mtp_params: int
    bf16_gb: float
    fp8_gb: float | None
    num_layers: int
    hidden_dim: int
    ffn_dim: int
    vocab_size: int
    tied_embeddings: bool
    native_context: int
    max_context_yarn: int | None
    norm_type: str
    activation: str
    layer_groups: tuple[LayerGroupSpec, ...]
    logit_softcap: float | None = None
    vision_tower_mounted: bool = False


ARCH_REGISTRY: dict[str, ModelArchSpec] = {
    "Qwen/Qwen3-8B": ModelArchSpec(
        model_id="Qwen/Qwen3-8B",
        role="single_gpu_dev_policy_and_critic",
        license="Apache-2.0",
        text_params=8_190_735_360,
        mtp_params=0,
        bf16_gb=16.38,
        fp8_gb=9.40,
        num_layers=36,
        hidden_dim=4096,
        ffn_dim=12288,
        vocab_size=151936,
        tied_embeddings=False,
        native_context=40960,
        max_context_yarn=131072,
        norm_type="per_head_qk_rmsnorm",
        activation="SwiGLU",
        layer_groups=(
            LayerGroupSpec(
                name="gqa",
                count=36,
                attention_type="gqa",
                num_q_heads=32,
                num_kv_heads=8,
                head_dim=128,
                has_v_proj=True,
                has_double_width_gated_q=False,
                symmetry_group="GL(d_k)xGL(d_v)xS_H",
            ),
        ),
    ),
    "Qwen/Qwen3.8-27B": ModelArchSpec(
        model_id="Qwen/Qwen3.8-27B",
        role="prod_hybrid_policy_and_mtp_drafter",
        license="Apache-2.0",
        text_params=26_895_998_464,
        mtp_params=424_699_392,
        bf16_gb=54.64,
        fp8_gb=None,
        num_layers=64,
        hidden_dim=5120,
        ffn_dim=17408,
        vocab_size=151936,
        tied_embeddings=False,
        native_context=131072,
        max_context_yarn=None,
        norm_type="zero_centered_one_plus_w_rmsnorm",
        activation="SwiGLU",
        layer_groups=(
            LayerGroupSpec(
                name="gated_deltanet",
                count=48,
                attention_type="Qwen3_5GatedDeltaNet",
                num_q_heads=48,
                num_kv_heads=48,
                head_dim=128,
                has_v_proj=True,
                has_double_width_gated_q=False,
                symmetry_group="O(d_k)",
            ),
            LayerGroupSpec(
                name="full_attention_every_4th",
                count=16,
                attention_type="full_attention",
                num_q_heads=48,
                num_kv_heads=8,
                head_dim=128,
                has_v_proj=True,
                has_double_width_gated_q=True,
                symmetry_group="split_q_gate_GL(d_k)",
                partial_rope_dims=64,
            ),
        ),
        vision_tower_mounted=False,
    ),
    "google/gemma-4-31B-it": ModelArchSpec(
        model_id="google/gemma-4-31B-it",
        role="prod_long_context_dense_policy",
        license="Apache-2.0",
        text_params=30_697_345_340,
        mtp_params=0,
        bf16_gb=61.39,
        fp8_gb=None,
        num_layers=60,
        hidden_dim=5376,
        ffn_dim=21504,
        vocab_size=262144,
        tied_embeddings=True,
        native_context=262144,
        max_context_yarn=None,
        norm_type="4_sandwich_rmsnorm_plus_layer_scalar",
        activation="GeGLU",
        logit_softcap=30.0,
        layer_groups=(
            LayerGroupSpec(
                name="sliding_attention",
                count=50,
                attention_type="sliding_attention",
                num_q_heads=32,
                num_kv_heads=16,
                head_dim=256,
                has_v_proj=True,
                has_double_width_gated_q=False,
                symmetry_group="O(d_k)",
                window_size=1024,
            ),
            LayerGroupSpec(
                name="global_k_eq_v_attention",
                count=10,
                attention_type="full_attention_k_eq_v",
                num_q_heads=16,
                num_kv_heads=4,
                head_dim=512,
                has_v_proj=False,
                has_double_width_gated_q=False,
                symmetry_group="S_512",
            ),
        ),
        vision_tower_mounted=False,
    ),
    "Goedel-LM/Goedel-Prover-V2-8B": ModelArchSpec(
        model_id="Goedel-LM/Goedel-Prover-V2-8B",
        role="co_resident_lean4_prover_8b",
        license="Apache-2.0",
        text_params=8_190_735_360,
        mtp_params=0,
        bf16_gb=16.38,
        fp8_gb=9.40,
        num_layers=36,
        hidden_dim=4096,
        ffn_dim=12288,
        vocab_size=151936,
        tied_embeddings=False,
        native_context=40960,
        max_context_yarn=131072,
        norm_type="per_head_qk_rmsnorm",
        activation="SwiGLU",
        layer_groups=(
            LayerGroupSpec(
                name="gqa",
                count=36,
                attention_type="gqa",
                num_q_heads=32,
                num_kv_heads=8,
                head_dim=128,
                has_v_proj=True,
                has_double_width_gated_q=False,
                symmetry_group="GL(d_k)xGL(d_v)xS_H",
            ),
        ),
    ),
    "Goedel-LM/Goedel-Prover-V2-32B": ModelArchSpec(
        model_id="Goedel-LM/Goedel-Prover-V2-32B",
        role="co_resident_lean4_prover_32b",
        license="Apache-2.0",
        text_params=32_762_123_264,
        mtp_params=0,
        bf16_gb=65.52,
        fp8_gb=34.32,
        num_layers=64,
        hidden_dim=5120,
        ffn_dim=25600,
        vocab_size=151936,
        tied_embeddings=False,
        native_context=40960,
        max_context_yarn=131072,
        norm_type="per_head_qk_rmsnorm",
        activation="SwiGLU",
        layer_groups=(
            LayerGroupSpec(
                name="gqa",
                count=64,
                attention_type="gqa",
                num_q_heads=64,
                num_kv_heads=8,
                head_dim=128,
                has_v_proj=True,
                has_double_width_gated_q=False,
                symmetry_group="GL(d_k)xGL(d_v)xS_H",
            ),
        ),
    ),
    "Qwen/Qwen3-0.6B": ModelArchSpec(
        model_id="Qwen/Qwen3-0.6B",
        role="mac_dev_policy",
        license="Apache-2.0",
        text_params=596_049_920,
        mtp_params=0,
        bf16_gb=round(596_049_920 * 2 / 1e9, 2),
        fp8_gb=None,
        num_layers=28,
        hidden_dim=1024,
        ffn_dim=3072,
        vocab_size=151936,
        tied_embeddings=True,
        native_context=40960,
        max_context_yarn=131072,
        norm_type="per_head_qk_rmsnorm",
        activation="SwiGLU",
        layer_groups=(
            LayerGroupSpec(
                name="gqa",
                count=28,
                attention_type="gqa",
                num_q_heads=16,
                num_kv_heads=8,
                head_dim=128,
                has_v_proj=True,
                has_double_width_gated_q=False,
                symmetry_group="GL(d_k)xGL(d_v)xS_H",
            ),
        ),
    ),
    "Qwen/Qwen3-1.7B": ModelArchSpec(
        model_id="Qwen/Qwen3-1.7B",
        role="mac_dev_policy",
        license="Apache-2.0",
        text_params=1_720_574_976,
        mtp_params=0,
        bf16_gb=round(1_720_574_976 * 2 / 1e9, 2),
        fp8_gb=None,
        num_layers=28,
        hidden_dim=2048,
        ffn_dim=6144,
        vocab_size=151936,
        tied_embeddings=True,
        native_context=40960,
        max_context_yarn=131072,
        norm_type="per_head_qk_rmsnorm",
        activation="SwiGLU",
        layer_groups=(
            LayerGroupSpec(
                name="gqa",
                count=28,
                attention_type="gqa",
                num_q_heads=16,
                num_kv_heads=8,
                head_dim=128,
                has_v_proj=True,
                has_double_width_gated_q=False,
                symmetry_group="GL(d_k)xGL(d_v)xS_H",
            ),
        ),
    ),
}


def get_model_spec(model_id: str) -> ModelArchSpec:
    """Return canonical architecture metadata for a registered Apache-2.0 checkpoint."""
    if model_id not in ARCH_REGISTRY:
        raise KeyError(f"Unregistered model checkpoint: {model_id!r}")
    return ARCH_REGISTRY[model_id]


def validate_apache2_license(model_id: str) -> bool:
    """Verify the checkpoint carries the mandatory permissive Apache-2.0 license."""
    spec = get_model_spec(model_id)
    if spec.license != "Apache-2.0":
        raise ValueError(f"Model {model_id!r} has non-Apache-2.0 license: {spec.license!r}")
    return True
