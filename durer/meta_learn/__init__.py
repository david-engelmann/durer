"""Phase 3 & 5: Meta-learning optimizers, GMT-Hybrid, BiMuon, PES/ELO, and manifold updates."""

from durer.meta_learn.gmt_hybrid import (
    deltanet_orthogonal_gram,
    gemma_k_eq_v_perm_invariant,
    gl_lora_invariant,
)
from durer.meta_learn.manifold_optim import (
    SOAPOptimizer,
    muon_ogd_step,
    ns5_polar,
    stiefel_landing_step,
)
from durer.meta_learn.pylo_elo import (
    ELOResumeBuffer,
    ELOState,
    PESParticleEstimator,
    bi_muon_neumann_hvp,
)

__all__ = [
    "ELOResumeBuffer",
    "ELOState",
    "PESParticleEstimator",
    "SOAPOptimizer",
    "bi_muon_neumann_hvp",
    "deltanet_orthogonal_gram",
    "gemma_k_eq_v_perm_invariant",
    "gl_lora_invariant",
    "muon_ogd_step",
    "ns5_polar",
    "stiefel_landing_step",
]
