---
id: TSD-002
profile: durer-spec-v1
status: accepted
---

# TSD-002: Lean 4.36.0 Paranoid Formal Commit Gate

## Formal Verification Contracts

<!-- CTR:CTR-015 -> REQ-005 -->
### CTR-015: Four-Part Bounded Commit Invariants
`formal_lean/DurerVerify/Challenge.lean` MUST define, over signed rationals `ℚ`: (1) a modular Lipschitz spectral step cap, (2) a rational null-space Frobenius bound (a `FloatLib` `Binary32` proof is planned), (3) the anchor-KL budget, and (4) a non-negative logit shift. These four make up `SafeWeightCommit`, which every per-candidate `Solution.lean` proves. The bounded logit displacement and the quadratic KL step budget `(1/2) * maxLogitShift^2 <= klStepBudgetNats` form the separate, stricter `StrictLogitEnvelope` tier, which candidate certificates do not yet prove (PR-046).

<!-- CTR:CTR-016 -> REQ-005 -->
### CTR-016: Strict Three-Axiom Gate & Multi-Kernel Paranoid Replay
`formal_lean/comparator.json` MUST permit only `["propext", "Quot.sound", "Classical.choice"]`, reject `sorryAx` and compiler-trust axioms (`Lean.trustCompiler`, `Lean.ofReduceBool`, `Lean.ofReduceNat`), and require the `lean4_official` kernel. Optional `--paranoid` replay checks signed reports from `lean4_official`, `nanoda` and `lean4lean`; running those kernels in CI is planned (PR-045).

<!-- CTR:CTR-017 -> REQ-003 -->
### CTR-017: Anti-Vacuity Negative Refutation Canary & Nat Monus Ban
`Challenge.lean` MUST use signed rational `ℚ` arithmetic (banning `ℕ` truncated subtraction `∸` and `sorry` definition holes) and pair `candidate_commit_safe` with `specification_rejects_bad_canary` (`¬ SafeWeightCommit ... badCanaryDelta ...`) so vacuously weak specs fail verification.
