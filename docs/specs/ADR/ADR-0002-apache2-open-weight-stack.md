---
id: ADR-0002
profile: durer-adr-v1
status: accepted
---

# ADR-0002: Exclusive Apache-2.0 Open-Weight Foundation Stack

## Context
Proprietary or MAU-gated model licenses restrict derivative weight merging, white-box mechanistic circuit extraction, and open checkpoint redistribution.

## Decision
Standardize exclusively on permissive `Apache-2.0` December 2026 checkpoints (`Qwen/Qwen3-0.6B`, `Qwen/Qwen3-1.7B`, `Qwen/Qwen3-8B`, `Qwen/Qwen3.8-27B`, `google/gemma-4-31B-it`, `Goedel-LM/Goedel-Prover-V2-8B/32B`), registering exact per-layer operator and symmetry signatures in `durer.arch_registry` with vision towers unmounted during text/code RSI loops.

## Falsifiability
Any checkpoint lacking verified `Apache-2.0` licensing fails `validate_apache2_license()` at registration time.
