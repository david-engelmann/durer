---
id: BDD-002
profile: durer-spec-v1
status: accepted
---

# BDD-002: Phase 2 Formal Gate & Phase 3 Substrate/Manifold Acceptance Scenarios

<!-- TST:TST-013 -> CTR-015 -->
### TST-013: Four Commit Invariants & Lyapunov Ceiling Certified in Binary32
- **Given** a candidate update envelope with step decay parameters `eps_0 = 1.2e-3`, `gamma = 0.985`, `delta_reset = 2.0e-3`, spectral delta, FP32 null-space projection, and speculative rejection sampling distributions
- **When** `verify_commit_envelope_numerics` evaluates the certificate
- **Then** asymptotic logit displacement `<= 0.082`, KL bound `<= 0.003362` nats, FP32 null-space Frobenius diff `<= eps_null`, and rejection-sampling TV residual `<= |V| * u_32` all pass.

<!-- TST:TST-014 -> CTR-016 -->
### TST-014: Strict Three-Axiom Comparator Gate & 5-Kernel Config Audit
- **Given** `formal_lean/comparator.json` and candidate proof artifacts
- **When** audited by `audit_comparator_config` and `audit_solution_source`
- **Then** only `["propext", "Quot.sound", "Classical.choice"]` are permitted, all 5 kernels (`lean4_official`, `con-leche`, `con-ron`, `lean4lean`, `nanoda`) are required, and `PantographMCTS` + `LooglePremiseIndex` resolve Lean 4.9→4.36.0 lemma drift within 5 repair rounds.

<!-- TST:TST-015 -> CTR-017 -->
### TST-015: 50-Vector Adversarial Proof Rejection & Mandatory Negative Canary
- **Given** a 50-vector adversarial suite spanning `ℕ` monus `∸` / `Nat.sub` (`goldbach_zero_residual` class), `sorry`/`sorryAx`, `native_decide`, `Lean.trustCompiler`, `Lean.ofReduceBool`/`Nat`, `#eval`, `initialize`, `@[extern]`, `axiom` smuggling, `macro`/`notation` hijacking, definition holes, and token overflow
- **When** checked by `audit_solution_source` and `verify_commit_envelope_numerics`
- **Then** 100% of adversarial vectors and any vacuously weak envelope failing the negative canary (`bad_canary_delta`) are rejected.

<!-- TST:TST-016 -> CTR-012 -->
### TST-016: TinyLoRA Payload Scaling & Verifiable-RL Routing Guard
- **Given** `TinyLoRAAdapter` (`u=1..13`) and `SVFAdapter`
- **When** routed across `"verifiable_rl"`, `"sft"`, and `"noisy_open_reward"` regimes
- **Then** `TinyLoRA` yields `2 B` (`u=1`) to `26 B` (`u=13`) BF16 payloads with deterministic projection bases on `"verifiable_rl"`, while `"sft"` and `"noisy_open_reward"` raise `SubstrateRoutingError`.

<!-- TST:TST-017 -> CTR-013 -->
### TST-017: FP32 Side-Branch Null-Space Non-Interference vs BF16 Leakage
- **Given** sequential `EvoEditFP32Branch` surgical updates protecting anchor keys `K_0`
- **When** edits accumulate in the unmerged FP32 side-branch vs an emulated in-place BF16 merge (`simulate_bf16_inplace_merge`)
- **Then** FP32 anchor perturbation stays `< 1e-5` (`> 100x` lower than BF16 in-place leakage) and `needs_sleep_consolidation` triggers at `>= 60%` null-space deflation.

<!-- TST:TST-018 -> CTR-013 -->
### TST-018: Muon-OGD Orthogonal Spectral Descent & Stiefel Landing Convergence
- **Given** `ns5_polar`, `muon_ogd_step`, and `stiefel_landing_step` (`gamma = 1/3`)
- **When** executed over protected singular subspaces `(U, V)` and Stiefel manifold factors `B`
- **Then** `ns5_polar` drives singular values toward `1.0`, `muon_ogd_step` suppresses `||U^T Delta V||_F` while keeping `||Delta||_2` bounded, and `stiefel_landing_step` converges Q-linearly to `||B^T B - I_r||_F < 1e-5`.
