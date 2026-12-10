"""Canonical architecture registry for Apache-2.0 open-weight checkpoints."""

from durer.arch_registry.registry import (
    ARCH_REGISTRY,
    LayerGroupSpec,
    ModelArchSpec,
    get_model_spec,
    validate_apache2_license,
)

__all__ = [
    "ARCH_REGISTRY",
    "LayerGroupSpec",
    "ModelArchSpec",
    "get_model_spec",
    "validate_apache2_license",
]
