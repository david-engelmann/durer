# Dürer (`durer`)

[![CI](https://github.com/david-engelmann/durer/actions/workflows/ci.yml/badge.svg)](https://github.com/david-engelmann/durer/actions/workflows/ci.yml)
[![crates.io](https://img.shields.io/crates/v/durer.svg)](https://crates.io/crates/durer)
[![PyPI](https://img.shields.io/pypi/v/durer.svg)](https://pypi.org/project/durer/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

**Proof-carrying, four-ring isolated recursive self-improvement (RSI) engine for Apache-2.0 open-weight models.**

Named after Albrecht Dürer — uniting copperplate surgical precision, formal geometric invariants, and disciplined self-portraiture. Dürer decouples heuristic weight/harness discovery (Rings 2–3) from formally verified safety admission and cryptographic commit execution (Rings 0–1).

## Four-Ring Zero-Trust Architecture

```text
+-------------------------------------------------------------------------+
| Ring 3 (Self-Editable Harness)   [networkless | bwrap/Landlock | kata-fc] |
|   -> proposes candidate patches & rollouts (no keys, no private splits) |
+------------------------------------+------------------------------------+
                                     | bounded proposals
                                     v
+-------------------------------------------------------------------------+
| Ring 1 (Formal + Mech Verifiers) [networkless | 0 swap | RO Challenge]  |
|   -> Lean 4.36.0 5-kernel gate + MechEval -> dual Ed25519 witnesses     |
+------------------------------------+------------------------------------+
                                     | AF_UNIX SO_PEERCRED / SPIFFE mTLS
                                     v
+-------------------------------------------------------------------------+
| Ring 0 (durer-commitd + sandbox) [UID 10000 | 0600 keys | BLAKE3 Merkle]|
|   -> /pause -> staged/sparse sync -> checksum verify -> /resume         |
+------------------------------------+------------------------------------+
                                     | internal sync-net / signed receipts
                                     v
+-------------------------------------------------------------------------+
| Ring 2 (verl FSDP2 + vLLM)       <--- Edge Rail (MCP / OpenAI on :8080) |
|   -> loads ONLY Ring-0 Ed25519 .receipt.sig & verified FSDP2 deltas     |
+-------------------------------------------------------------------------+
```

| Ring | Component | Privileges & Isolation |
| :--- | :--- | :--- |
| **Ring 0** | `durer-commitd`, `durer-sandbox`, `Challenge.lean` | Immutable supervisor (`UID 10000`). Owns Ring-0 Ed25519 keys, RFC-6962 `BLAKE3` Merkle ledger, and transactional `vLLM` `/pause` → sync / rollback → `/resume` control. |
| **Ring 1** | Formal Lean 4 gate, PVG & Mechanistic Eval | Networkless (`UID 10010`), zero swap, read-only access to `Challenge.lean`. Produces independent `LeanParanoid` and `MechEval` Ed25519 witness attestations. |
| **Ring 2** | GPU trainer (`verl` FSDP2) & `vLLM` runtime | `UID 10020/10021`. Cannot mutate live serving weights without a Ring-0 signed `.receipt.sig` or `durer-commitd` transactional sync. |
| **Ring 3** | Self-modifiable micro-harness (`GSME` / `Self-HPO`) | Networkless ephemeral sandbox (`UID 10030+`), Landlock ABI ≥4 + allowlist `seccomp-bpf` blocking `AF_UNIX`/`ptrace`/`bpf`/`io_uring` (or `kata-fc` Firecracker microVM in Kubernetes). |
| **Edge** | `durer/adapters/` (MCP Streamable HTTP / OpenAI proxy) | Unprivileged consumer rail bound to `127.0.0.1` pinned to committed `weight_version`. |

Dürer has **zero dependency** on external IDE assistants (`.agents/`, `.claude/`, `.opencode/`, `.pi/`, `GEMINI.md`, `AGENTS.md` are prohibited from runtime images and checked by CI).

## Phase 1 Quickstart

### Local Development & Verification

```bash
# Rust Ring-0 workspace (includes 1,000 fault-injected sync cycles & confinement tests)
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings

# Python package & cross-language E2E tests
pip install -e ".[dev]"
pytest -v

# Python CLI
durer arch list
durer hash README.md
durer verify-receipt --pubkey <ring0_pubkey_hex> --cas-dir /var/lib/durer/cas --lora-name <adapter>
```

### Container & Kubernetes 4-Ring Isolation

```bash
# Single-node Docker Compose 4-ring stack (internal sync-net, networkless Rings 1 & 3)
docker compose -f deploy/docker/docker-compose.yml up --build

# Cluster Kubernetes deployment (restricted PSS, default-deny NetworkPolicies, kata-fc Ring 3)
kubectl apply -k deploy/k8s/
```

## Documentation & Specifications

- [`docs/specs/`](docs/specs/README.md) — Machine-parseable `PRD-001`, `SDD-001`, `TSD-001`, `TSD-002`, `BDD-001`, and `ADR-0001`..`ADR-0008` enforcing single-direction `REQ -> CTR -> TST` traceability.
- [`SECURITY.md`](SECURITY.md) — Four-ring threat model and non-negotiable invariants.
- [`CHANGELOG.md`](CHANGELOG.md) — Release history.

## Milestone Roadmap

1. **Phase 1 (Current — M1):** Ring-0 `durer` / `durer-commitd` / `durer-sandbox`, RFC-6962 `BLAKE3` Merkle ledger, Ed25519 dual-witness gate, transactional `vLLM` sync + mock server, `verl_delta_sharded`, `vllm_lora_receipt_resolver`, Docker & K8s isolation manifests, and traceable `docs/specs/`.
2. **Phase 2:** Lean v4.36.0 five-kernel `lake comparator --paranoid` gate (`TorchLean`, `FloatLib`, `LeanCert`, `SymLean`) + `Goedel-Prover-V2` via `Pantograph`.
3. **Phase 3:** Multi-timescale substrates (`τ₀–τ₅`: `T2L`/`D2L`, `TinyLoRA`/`SVF`, FP32 `EvoEdit`, `CoDe-LoRA` + `Arrow`, sleep `SCoL`/`Cartridges`, `MTP`/`EAGLE-3.1`) & `Muon-OGD` / Stiefel landing / `SOAP`.
4. **Phase 4:** Stackelberg PVG, `AZR` + `STP` self-play, anchored `Meta-Rewarding`, and white-box `Delta-Crosscoder` / `CLT` / `EAP-IG` audits.
5. **Phase 5:** Symmetry-equivariant `GMT-Hybrid`, `BiMuon`, `PES` + `ELO` learned optimizers, and speculative co-evolution.
6. **Phase 6:** Closed-loop `Self-HPO` + `GSME` `(where × why)` paired `2σ` harness evolution & universal `MCP` / OpenAI adapters.
