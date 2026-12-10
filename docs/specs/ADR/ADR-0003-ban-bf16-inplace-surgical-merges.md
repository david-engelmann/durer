---
id: ADR-0003
profile: durer-adr-v1
status: accepted
---

# ADR-0003: Ban In-Place BF16 Surgical Merges in Favor of FP32 Side-Branches

## Context
Numerical verification showed that merging FP32 `EvoEdit` null-space projections directly into BF16 weights (`u_bf16 = 2^-8`) quantizes away fine orthogonal cancellation components, inflating anchor perturbation from `3.14e-8` to `1.69e-3` (`~5.4e4x` null-space leakage).

## Decision
All `τ₂` surgical edits MUST remain inside unmerged IEEE-754 `FP32` low-rank side-branches during online serving and fold into base weights only during `τ₄` `SOAP` sleep consolidation at 60% null-space deflation.

## Falsifiability
`FloatLib` `Binary32` null-space check in `Challenge.lean` rejects any candidate exceeding `epsNullFp32Max = 1e-5`.
