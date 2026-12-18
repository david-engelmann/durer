---
id: TSD-002
profile: durer-spec-v1
status: accepted
---

# TSD-002: Lean 4.36.0 Paranoid Formal Commit Gate

## Formal Verification Contracts

<!-- CTR:CTR-015 -> REQ-005 -->
### CTR-015: Four-Part Bounded Commit Invariants
`formal_lean/DurerVerify/Challenge.lean` MUST enforce: (1) modular Lipschitz spectral step cap, (2) rational null-space Frobenius bound (a `FloatLib` `Binary32` proof is planned), (3) non-negative bounded logit displacement, and (4) quadratic KL step budget `(1/2) * maxLogitShift^2 <= klStepBudgetNats` feeding Lyapunov supermartingale convergence.

<!-- CTR:CTR-016 -> REQ-005 -->
### CTR-016: Strict Three-Axiom & Five-Kernel Paranoid Replay
`formal_lean/comparator.json` MUST permit only `["propext", "Quot.sound", "Classical.choice"]`, reject `sorryAx` and compiler-trust axioms (`Lean.trustCompiler`, `Lean.ofReduceBool`, `Lean.ofReduceNat`), and mandate unanimous replay across `lean4_official`, `con-leche`, `con-ron`, `lean4lean`, and `nanoda`.

<!-- CTR:CTR-017 -> REQ-003 -->
### CTR-017: Anti-Vacuity Negative Refutation Canary & Nat Monus Ban
`Challenge.lean` MUST use signed `ℝ` and `Binary32` arithmetic (banning `ℕ` truncated subtraction `∸` and `sorry` definition holes) and pair `candidate_commit_safe` with `specification_rejects_bad_canary` (`¬ SafeWeightCommit ... badCanaryDelta ...`) so vacuously weak specs fail verification.
