---
id: ADR-0006
profile: durer-adr-v1
status: accepted
---

# ADR-0006: Replace Data-Free Spectral Metrics with Fisher-Rao & Delta-Crosscoder Audits

## Context
Late-2026 invariance proofs (`arXiv:2611.15621`) showed data-free power-law metrics (`WeightWatcher`) fail under functionally identical layerwise scale reparameterizations.

## Decision
Durer uses reparameterization-invariant Fisher-Rao / Information Geometric Sharpness (`IGS`) norms paired with four-stage white-box audits (`BatchTopK Delta-Crosscoder`, `JumpReLU CLT` `QK`-attribution, bootstrapped `EAP-IG`, and multi-rank SVD contrastive decoding).

## Falsifiability
Phase 4 audit gate must achieve ≥90% sensitivity on implanted `SDF` and emergent-misalignment model organisms across scale-reparameterized checkpoints.
