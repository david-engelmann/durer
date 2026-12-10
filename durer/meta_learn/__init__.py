"""Phase 3 & 5: Meta-learning optimizers, GMT-Hybrid, BiMuon, PES/ELO, and manifold updates."""

from durer.meta_learn.manifold_optim import muon_ogd_step, ns5_polar, stiefel_landing_step

__all__ = [
    "muon_ogd_step",
    "ns5_polar",
    "stiefel_landing_step",
]
