"""Apache-2.0 foundation model architecture descriptors backed by Rust `durer._native`."""

from __future__ import annotations

import json
from dataclasses import dataclass

from durer import _native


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


def _from_raw(raw: dict) -> ModelArchSpec:
    groups = tuple(LayerGroupSpec(**g) for g in raw["layer_groups"])
    fields = dict(raw)
    fields["layer_groups"] = groups
    return ModelArchSpec(**fields)


ARCH_REGISTRY: dict[str, ModelArchSpec] = {
    item["model_id"]: _from_raw(item) for item in json.loads(_native.all_model_specs_json())
}


def get_model_spec(model_id: str) -> ModelArchSpec:
    """Return canonical architecture metadata via compiled Rust registry."""
    try:
        raw = json.loads(_native.get_model_spec_json(model_id))
    except FileNotFoundError as exc:
        raise KeyError(f"Unregistered model checkpoint: {model_id!r}") from exc
    return _from_raw(raw)


def validate_apache2_license(model_id: str) -> bool:
    """Verify the checkpoint carries the mandatory permissive Apache-2.0 license."""
    try:
        return bool(_native.validate_apache2_license(model_id))
    except FileNotFoundError as exc:
        raise KeyError(f"Unregistered model checkpoint: {model_id!r}") from exc
