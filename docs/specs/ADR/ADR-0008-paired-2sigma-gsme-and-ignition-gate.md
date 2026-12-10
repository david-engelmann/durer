---
id: ADR-0008
profile: durer-adr-v1
status: accepted
---

# ADR-0008: Paired 2σ GSME Gate and 2.5σ Meta-Editor Ignition Threshold

## Context
Controlled 50-step `AIDE²` ignition trials found inconclusive difference (`0.780` vs `0.782`) when substituting an evolved agent as the outer-loop improver of future agents.

## Decision
`Ring 1` ratifies inner/harness `GSME` `(where × why)` promotions only when private held-out gains clear a paired `2σ` gate (`z >= 2.0` across `>= 3` runs/task), and blocks self-promotion into the outer meta-editor role unless a 5-seed paired `2.5σ` transfer gate passes.

## Falsifiability
Any candidate patch below `z = 2.0` is logged to the `GSME` archive without replacing the active incumbent.
