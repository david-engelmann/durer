# Durer v1.0 Frozen ABI & Interoperability Specification

This document specifies the public interfaces, wire formats, cryptographic schemas, and numerical safety invariants to be frozen at the **Durer `v1.0.0`** tag (on `main`, not yet released). Changes that break backward compatibility with any frozen contract below require a major version bump (`v2.0.0`).

---

## 1. Interoperable JSON & Ed25519 Attestation Schemas

| Schema ID | Producer / Companion | Purpose | Verification Entry Point |
| :--- | :--- | :--- | :--- |
| `durer-adapter-attestation-v1` | Durer Ring-2/1 / [`durer`](../daemon/durer/src/attestation.rs) | Canonical per-file BLAKE3 manifest (`attestation.json`) + Ring-0 commit receipt (`durer.receipt.sig` in the adapter directory, `<adapter_id>.receipt.sig` in the CAS) | `durer verify-receipt`, `verify_adapter_directory_receipt` |
| `durer-sparse-delta-bundle-v1` | `verl` FSDP2 (`verl_delta_sharded`) / [`sync_core.rs`](../daemon/durer/src/sync_core.rs) | Coordinate-sparse shard delta triples `(counts, idx_concat, val_bytes)` + two-bucket packing + BLAKE3 digest | `durer-cli sparse-diff`, `read_and_verify_sparse_delta_bundle` |
| `durer-mech-eval-v1` | `schlieren` (planned) / Durer Ring-1 [`mech_safety.rs`](../daemon/durer/src/mech_safety.rs) | Signed white-box safety attestation (Fisher-Rao IGS, EAP-IG CPR, Delta-Crosscoder `Delta_norm`, PVG red-team) | `verify_external_mech_attestation`, `Ring1AdapterAuditor` |
| `durer-lean-paranoid-v1` | `paraproof` (planned) / Durer Ring-1 [`static_gate.rs`](../daemon/durer/src/static_gate.rs) | Signed multi-kernel `--paranoid` Lean 4.36.0 replay & anti-vacuity canary attestation | `durer-cli verify-paranoid`, `verify_external_lean_attestation` |
| `durer-fleet-handoff-v1` | Fleet Orchestration / [`FLEET_HANDOFF.md`](FLEET_HANDOFF.md) | Machine-readable project-state front matter | Contributors and automation picking the work up cold |

---

## 2. Ring-0 UDS Wire Framing & Merkle Specification

- **Transport Framing ([`protocol.rs`](../daemon/durer/src/protocol.rs))**:
  - 4-byte big-endian unsigned payload length prefix (`MAX_FRAME_BYTES = 1_048_576` / 1 MiB hard cap).
  - Strict JSON payloads (`#[serde(deny_unknown_fields)]` on `DaemonRequest`, `CommitRequest`, `WitnessAttestation`, and `SyncPayload`).
  - Peer authentication via kernel `SO_PEERCRED` (Linux) / `getpeereid` + `LOCAL_PEERPID` (macOS) or verified SPIFFE identity.
- **RFC-6962 `BLAKE3` Merkle Audit Ledger ([`merkle.rs`](../daemon/durer/src/merkle.rs))**:
  - Leaf domain prefix: `0x00 || leaf_bytes`.
  - Interior node domain prefix: `0x01 || left_hash || right_hash`.
  - Offline verification via `durer-cli verify-merkle` and `durer._native.verify_merkle_inclusion_proof`.

---

## 3. Frozen Safety, Routing & Protocol Constants

| Constant | Frozen `v1.0` Value | Enforcement Module |
| :--- | :--- | :--- |
| `DEFAULT_KL_BUDGET` | `0.003362` nats | `daemon/durer/src/stats.rs`, `Challenge.lean` |
| `DEFAULT_MIN_N` | `30` paired samples | `daemon/durer/src/stats.rs` |
| `DEFAULT_EVALUE_ALPHA` | `0.01` (`e >= 100.0`) | `daemon/durer/src/stats.rs`, `AnytimeEValue.lean` |
| `MIN_HUMAN_ANCHOR_FRACTION` | `0.25` (25% anti-MAD floor) | `daemon/durer/src/curriculum.rs` |
| `MAX_SPEC_BATCH_CONCURRENCY` | `32` (batch-32 speculative shutoff) | `daemon/durer/src/spec_governor.rs`, `OffPolicyMasking.lean` |
| `MAX_SPEC_DRAFT_DEPTH` | `3` tokens | `daemon/durer/src/spec_governor.rs` |
| `DEFAULT_MIN_CIRCUIT_CPR` | `0.98` (98% EAP-IG circuit retention) | `daemon/durer/src/mech_safety.rs` |
| `SLEEP_DEFLATION_TRIGGER` | `0.60` (60% FFN null-space deflation) | `daemon/durer/src/sleep_consolidation.rs` |
| `ADR-0005` Episodic Split | `exact_fact`, `commit_hash`, `timestamp`, `biographical`, `receipt_id`, `identifier` $\to$ `cas_retrieval` only | `daemon/durer/src/sleep_consolidation.rs`, `SleepConsolidation.lean` |
| `PERMITTED_AXIOMS` | `["Classical.choice", "Quot.sound", "propext"]` | `daemon/durer/src/static_gate.rs`, `formal_lean/comparator.json` |

---

## 4. `durer._native` PyO3 (`abi3-py311`) & `Task` Surface

- **Python Extension ABI**: Compiled with PyO3 `abi3-py311` (`durer._native`), exporting statistical gating, anytime e-value sequential processes, split manifests, adapter/external attestation sign-verify helpers, `SparseDeltaBundle` compression/verification, speculative governor & DAPO off-policy KL masking, Fisher-Rao IGS / EAP-IG / Delta-Crosscoder / PVG red-teaming, `--paranoid` multi-kernel replay, `τ₄` sleep trigger & `ADR-0005` routing, `Self-HPO` (`PyAIDE85Bandit`, `PyFailureMemoryGate`, `PyGSMEArchive`), `PyLoopLedger`, and `ZeroVarianceError`.
- **Pluggable `Task` Protocol & Built-in Registry**: [`durer/tasks/base.py`](../durer/tasks/base.py) (`Task`, `JsonlTask`) and built-in tasks `gsm8k`, `text2sql`, `text2sql_heldout`, `code_pytest`, `arithmetic`, with the dataset and split manifests a standalone tool such as the planned `mintmark` would generate.
- **`vLLM` Entrypoint Plugin**: `pyproject.toml` exposes `[project.entry-points."vllm.general_plugins"]` -> `durer_lora_receipt_resolver` (`vllm>=0.8`).

---

## 5. Deprecation Policy

All symbols, CLI flags, JSON schema keys, and UDS framing invariants documented above are covered by automated Rust and Python contract tests ([`abi_v1.rs`](../daemon/durer/tests/abi_v1.rs), [`test_v10_abi_freeze.py`](../tests/test_v10_abi_freeze.py)) enforced on every commit. Additive optional fields may be introduced in minor `v1.x` releases; breaking changes require `v2.0.0`.
