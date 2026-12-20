---
id: BDD-001
profile: durer-spec-v1
status: accepted
---

# BDD-001: Phase 1 Control-Plane & Confinement Acceptance Scenarios

<!-- TST:TST-001 -> CTR-001 -->
## TST-001: Unauthorized Unix Peer Rejected by SO_PEERCRED
- **Given** `durer-commitd` configured with an explicit UID allowlist excluding the caller's UID
- **When** a client connects over `/run/durer/commitd.sock`
- **Then** `PeerAuthPolicy` rejects the peer with `UnauthorizedPeer` before processing any commit.

<!-- TST:TST-002 -> CTR-002 -->
## TST-002: Oversized & Unknown-Field Wire Frames Rejected
- **Given** a framed RPC client connected to `durer-commitd`
- **When** it sends a frame length exceeding `1 MiB`, `0`, or JSON containing an unknown field
- **Then** the daemon rejects the request with `FrameTooLarge` or `InvalidJson` without unbounded allocation.

<!-- TST:TST-003 -> CTR-003 -->
## TST-003: Single, Duplicate, or Forged Witness Rejected & Key Permissions Checked
- **Given** a `CommitRequest` carrying only one witness, two witnesses sharing a key/ID, or a forged Ed25519 signature
- **When** `Keyring::verify_dual_witnesses` evaluates the request
- **Then** the commit is rejected (`InsufficientWitnesses`, `DuplicateWitness`, or `InvalidSignature`), and keyfiles looser than `0600` fail `enforce_keyfile_permissions`.

<!-- TST:TST-004 -> CTR-004 -->
## TST-004: RFC-6962 BLAKE3 Merkle Inclusion & Tamper Detection
- **Given** a `PersistentLedger` containing committed weight receipts
- **When** an inclusion proof is verified in Rust or Python, or when a stored ledger byte is modified on disk
- **Then** valid proofs pass bit-for-bit across Rust and Python and any ledger tampering triggers `LedgerCorrupted` on reopen.

<!-- TST:TST-005 -> CTR-005 -->
## TST-005: 1,000 Fault-Injected Sync Cycles with Zero Corrupted Serving Events
- **Given** `durer-commitd` coordinating `Tau1` LoRA and `Tau2` sparse updates against `MockVllmServer` under injected faults across every sync phase
- **When** 1,000 commit requests execute over the real Unix socket
- **Then** `corrupted_serving_events == 0`, `weight_version` matches successful commits, `Tau1` mean latency `< 250 ms`, `Tau2` latency `< 3.5 s`, and rollback failure keeps `MockVllmServer` paused.

<!-- TST:TST-006 -> CTR-006 -->
## TST-006: Refusal of --best-effort, Low Landlock ABI, and Writable Canary Escape
- **Given** `durer-sandbox` invoked with `--best-effort`, Landlock ABI `< 4`, or a writable canary path
- **When** pre-flight policy checks execute
- **Then** `--best-effort` exits non-zero (`2`), ABI `< 4` fails with `LandlockAbiTooLow`, and a writable canary triggers `CanaryEscapeDetected`.

<!-- TST:TST-007 -> CTR-007 -->
## TST-007: Seccomp-BPF Blocks AF_UNIX and Dangerous Kernel Syscalls
- **Given** generated `x86_64` and `aarch64` Ring-3 BPF seccomp filters
- **When** evaluated against `socket(AF_UNIX)`, `socket(AF_INET)`, `ptrace`, `bpf`, `io_uring_setup`, `mount`, `unshare`, and benign syscalls (`read`, `write`, `exit_group`)
- **Then** all socket domains and dangerous syscalls return `SECCOMP_RET_ERRNO | EPERM` while benign syscalls return `SECCOMP_RET_ALLOW`.

<!-- TST:TST-008 -> CTR-008 -->
## TST-008: Bubblewrap Namespace Flags and Zero-Swap Cgroups v2
- **Given** `BwrapCommandSpec` and `CgroupLimits`
- **When** CLI args and cgroup v2 control files are generated
- **Then** `bwrap` receives `--unshare-pid --unshare-net --unshare-ipc --new-session --die-with-parent` and `memory.swap.max` is `0`.

<!-- TST:TST-009 -> CTR-009 -->
## TST-009: Docker Compose & Seccomp Manifest Hardening
- **Given** `deploy/docker/docker-compose.yml` and `deploy/docker/seccomp-ring3.json`
- **When** audited by `tests/test_isolation_manifests.py`
- **Then** every ring service is non-root, read-only, drops all capabilities, disables `no-new-privileges` escape, keeps `ring1`/`ring3` networkless, and blocks `AF_UNIX`.

<!-- TST:TST-010 -> CTR-010 -->
## TST-010: Kubernetes Restricted PSS, Default-Deny NetworkPolicy, and Kata Firecracker
- **Given** `deploy/k8s/*.yaml`
- **When** audited by `tests/test_isolation_manifests.py`
- **Then** all 5 namespaces enforce `restricted` PodSecurity, all pods disable `automountServiceAccountToken`, all namespaces apply default-deny `NetworkPolicy`, and `ring3-harness` schedules onto `kata-fc`.

<!-- TST:TST-011 -> CTR-011 -->
## TST-011: Architecture Registry & Zero External IDE Artifacts
- **Given** `durer.arch_registry` and the repository filesystem
- **When** checked by `tests/test_arch_registry.py` and `tests/test_spec_traceability.py`
- **Then** all 7 Apache-2.0 checkpoints match exact parameter/operator specs and zero `.agents/`, `.claude/`, `.opencode/`, `.pi/`, `GEMINI.md`, `AGENTS.md`, `CLAUDE.md`, or `GROK.md` files exist.

<!-- TST:TST-012 -> CTR-014 -->
## TST-012: Bit-Exact Sparse FSDP2 Diff & Ed25519 LoRA Receipt Resolver
- **Given** `verl_delta_sharded` and `DurerLoRAReceiptResolver` tested standalone and E2E against compiled `durer-commitd`
- **When** `float32`/`uint16` shards (including NaNs and signed zeros) and LoRA `.receipt.sig` bundles are processed
- **Then** valid shards/adapters reconstruct and resolve bit-exactly while tampered digests or invalid Ring-0 signatures are rejected.
