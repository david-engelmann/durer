---
id: ADR-0007
profile: durer-adr-v1
status: accepted
---

# ADR-0007: Ban `--best-effort` Landlock Fallbacks and `ℕ` Monus Subtraction in Lean Challenges

## Context
December 2026 security audits revealed two silent failure modes: `landrun --best-effort` exits 0 with zero confinement (`ABI 0`) when Landlock is absent, and Lean 4's `Comparator Live` accepted a vacuous Goldbach proof using `ℕ` truncated subtraction (`(p + q) ∸ n = 0`).

## Decision
`durer-sandbox` bans `--best-effort` (failing with exit code `2`), requires Landlock `ABI >= 4`, and runs a pre-flight `EACCES` touch canary. `Challenge.lean` bans `ℕ` monus `∸` in favor of signed rational `ℚ` arithmetic (a `Binary32` proof is planned) and enforces a mandatory negative refutation canary (`specification_rejects_bad_canary`).

## Falsifiability
CI fails if `--best-effort` exits 0, Landlock `ABI < 4` is accepted, or adversarial `goldbach_zero_residual`-class proofs verify.
