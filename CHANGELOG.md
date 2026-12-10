# Changelog

All notable changes to **Dürer (`durer`)** will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-10

### Added
- **Rust Workspace (`durer`, `durer-commitd`, `durer-sandbox`)**:
  - `durer`: Length-prefixed strict-JSON RPC framing (`MAX_FRAME_BYTES = 1 MiB`), domain-separated Ed25519 dual-witness attestation (`LeanParanoid` + `MechEval`), mode-`0600` keyfile enforcement, and RFC-6962 `BLAKE3` Merkle tree + fsync-backed tamper-detecting `PersistentLedger`.
  - `durer-commitd`: `SO_PEERCRED` (Linux) / `getpeereid`+`LOCAL_PEERPID` (macOS) / SPIFFE peer authorization, transactional `vLLM` `/pause` → staged/sparse sync → `/resume` coordinator with fail-closed rollback, fault-injectable `mock-vllm` server, `keygen`, and `verify-ledger`.
  - `durer-sandbox`: Fail-closed confinement runner enforcing Landlock `ABI >= 4`, pre-flight `EACCES` touch canary, banned `--best-effort` (`exit 2`), `x86_64`/`aarch64` allowlist `seccomp-bpf` blocking `AF_UNIX`/`AF_INET`/`AF_INET6`/`ptrace`/`bpf`/`io_uring_*`/`mount`/`unshare`, zero-swap `cgroups v2`, and `bwrap`/Firecracker builders.
- **Python Package (`durer`)**:
  - `durer.arch_registry`: Canonical Apache-2.0 descriptors for `Qwen/Qwen3-8B`, `Qwen/Qwen3.8-27B`, `google/gemma-4-31B-it`, and `Goedel-LM/Goedel-Prover-V2-8B/32B`.
  - `durer.sync_plugins`: Standard pure-Python `BLAKE3`, bit-exact unsigned integer-view FSDP2 `verl_delta_sharded`, and `DurerLoRAReceiptResolver` + RFC-6962 Merkle proof verification.
  - `durer.cli`: `durer` CLI (`version`, `arch list/show`, `hash`, `verify-receipt`) with PEP 561 `py.typed` marker.
  - `durer.prover_agent` & `formal_lean/DurerVerify`: Lean v4.36.0 specs (`ModularLipschitz`, `NullSpaceFP32`, `FastPathKL`), 50-vector adversarial static gate, Binary32 numeric verifier, `LooglePremiseIndex`, `PantographMCTS`, `LeanParanoidWitnessSigner`, and `Dockerfile.lean4`.
  - `durer.substrates` & `durer.meta_learn`: `PerceiverD2LHypernetwork`, `SRWMFastWeight`, `TinyLoRAAdapter` (2–26 B RL-only), `SVFAdapter`, `EvoEditFP32Branch`, `CoDeLoRAMemory`, `ArrowRouter`, `WISEShardStore`, `ns5_polar`, `muon_ogd_step`, `stiefel_landing_step`, `SOAPOptimizer`, `gmt_hybrid`, `pylo_elo`, `sleep_consolidate` (`SCoL` + `Cartridges` `ADR-0005` split), and `spec_coeval` (batch-32 shutoff).
  - `durer.meta_eval`: Stackelberg `PVG`, `AZR` + `STP` Wasserstein + 25% human anchor floor, debiased `Meta-Rewarding`, and white-box `mech_diff` (`Delta-Crosscoder`, `CLT QK`, `EAP-IG`, `SVD`, `IGS`, `MechEvalWitnessSigner`).
  - `durer.harness` & `durer.adapters`: `EVOLVE-BLOCK` guard, `AIDE85Bandit`, `FailureMemoryGate`, `GSMEArchive` (`2σ`/`2.5σ`), and FastAPI `MCP 2026-07-28` (`Origin 403`) + OpenAI proxy + `SKILL.md` exporter.
- **Docs & Fleet Continuity**:
  - `docs/ROADMAP.md` (M1–M6 & atomic PR queue) and `docs/FLEET_HANDOFF.md` (`durer-fleet-handoff-v1`).
- **Four-Ring Container & Cluster Isolation (`deploy/`)**:
  - Hardened Docker Compose stack (`seccomp-ring3.json`, `internal: true` `sync-net`, `network_mode: none` for Rings 1 & 3, distinct non-root UIDs, `read_only: true`, `cap_drop: [ALL]`).
  - Kubernetes Kustomize manifests (`restricted` PodSecurity namespaces, default-deny `NetworkPolicy`, `kata-fc` Firecracker `RuntimeClass` for Ring 3).
- **Traceable Specifications & Verification**:
  - Machine-parseable `docs/specs/` (`PRD-001`, `SDD-001`, `TSD-001`, `TSD-002`, `BDD-001`, `ADR-0001`..`ADR-0008`) with enforced `REQ -> CTR -> TST` traceability.
  - 1,000 fault-injected sync cycle test suite, Ring-0 security gate tests, confinement policy tests, and Python↔Rust cross-language E2E tests.
