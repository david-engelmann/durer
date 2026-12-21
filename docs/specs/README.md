---
id: SPEC-INDEX
profile: durer-spec-v1
status: accepted
---

# Durer Specification Suite Index

All engineering documents under `docs/specs/` enforce single-direction traceability (`REQ-*` → `CTR-*` → `TST-*`) verified in CI by `tests/test_spec_traceability.py`.

| Document | Scope | Primary IDs |
| :--- | :--- | :--- |
| [PRD-001](PRD-001-autonomy-and-safety-bounds.md) | Autonomy scope, Apache-2.0 floor, 4-ring isolation, empirical routing bounds | `REQ-001`..`REQ-007` |
| [SDD-001](SDD-001-four-ring-control-plane.md) | `SO_PEERCRED`/mTLS auth, Ed25519 witnesses, BLAKE3 Merkle, `vLLM` tx, sandbox, Docker/K8s | `CTR-001`..`CTR-010` |
| [TSD-001](TSD-001-multi-timescale-substrates-and-manifolds.md) | Architecture registry, substrate routing, FP32 side-branches, FSDP2 `delta_sharded` | `CTR-011`..`CTR-014` |
| [TSD-002](TSD-002-lean4-paranoid-commit-gate.md) | Lean 4.36.0 four commit invariants, 3-axiom gate with one required kernel, negative canary | `CTR-015`..`CTR-017` |
| [BDD-001](BDD-001-phase1-commit-and-confinement.md) | Phase 1 Given/When/Then acceptance tests | `TST-001`..`TST-012` |
| [BDD-002](BDD-002-phase2-and-phase3-gates.md) | Phase 2–3 Lean formal gate and substrate acceptance tests | `TST-013`..`TST-018` |
| [ADR-0001](ADR/ADR-0001-four-ring-privilege-separation.md) | Four-ring privilege separation across host, Docker, and Kata microVMs | `ADR-0001` |
| [ADR-0002](ADR/ADR-0002-apache2-open-weight-stack.md) | Exclusive Apache-2.0 foundation model stack | `ADR-0002` |
| [ADR-0003](ADR/ADR-0003-ban-bf16-inplace-surgical-merges.md) | Ban in-place BF16 surgical merges in favor of FP32 side-branches | `ADR-0003` |
| [ADR-0004](ADR/ADR-0004-dual-witness-merkle-commit-receipts.md) | Dual-witness Ed25519 + RFC-6962 BLAKE3 Merkle commit receipts | `ADR-0004` |
| [ADR-0005](ADR/ADR-0005-parametric-skill-vs-episodic-retrieval.md) | Separate parametric skill compilation from non-parametric episodic retrieval | `ADR-0005` |
| [ADR-0006](ADR/ADR-0006-fisher-rao-and-delta-crosscoder-audits.md) | Replace data-free spectral metrics with Fisher-Rao & Delta-Crosscoder audits | `ADR-0006` |
| [ADR-0007](ADR/ADR-0007-ban-best-effort-landlock-and-nat-monus.md) | Ban `--best-effort` Landlock fallbacks and `ℕ` monus subtraction | `ADR-0007` |
| [ADR-0008](ADR/ADR-0008-paired-2sigma-gsme-and-ignition-gate.md) | Paired 2σ `GSME` gate and 2.5σ meta-editor ignition threshold | `ADR-0008` |
| [ADR-0009](ADR/ADR-0009-adapter-attestation.md) | Cryptographic Ed25519 attestation & `durer-commitd` receipts for trained adapters | `ADR-0009` |
| [ADR-0010](ADR/ADR-0010-certificates-with-teeth.md) | Measured-TV `v2` commit certificates with adapter & eval-cone BLAKE3 binding (`PR-046`) | `ADR-0010` |
| [ADR-0011](ADR/ADR-0011-per-round-drift-budget.md) | Per-round drift budget with a measured-TV cap (Amendment 1: the ×32 budget and the hot schedule) | `ADR-0011` |
