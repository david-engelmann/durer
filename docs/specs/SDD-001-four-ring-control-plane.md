---
id: SDD-001
profile: durer-spec-v1
status: accepted
---

# SDD-001: Four-Ring Control Plane & Isolation Design

## Control-Plane Contracts

<!-- CTR:CTR-001 -> REQ-002 -->
### CTR-001: Kernel Peer Authentication & Dual-Transport Identity
`durer-commitd` MUST authenticate every connection on its Unix domain socket via kernel `SO_PEERCRED` (`uid`, `gid`, `pid` on Linux; `getpeereid` + `LOCAL_PEERPID` on macOS) against an explicit UID allowlist, and define a SPIFFE peer identity policy for cross-node Kubernetes deployments (the mTLS listener that would use it is planned, not built).

<!-- CTR:CTR-002 -> REQ-005 -->
### CTR-002: Byte-Counted Strict-JSON Wire Framing
Control-plane RPC frames MUST use a 4-byte big-endian length prefix bounded by `MAX_FRAME_BYTES = 1 MiB` (rejecting `0` or oversized lengths prior to payload allocation) and deserialize strictly with `#[serde(deny_unknown_fields)]`.

<!-- CTR:CTR-003 -> REQ-005 -->
### CTR-003: Distinct Dual-Witness Ed25519 Verification & Keyfile Hygiene
Every `CommitRequest` MUST carry a valid 64-hex-char `BLAKE3` artifact digest and valid Ed25519 signatures from at least two distinct registered witness IDs with distinct public keys covering both `LeanParanoid` and `MechEval` roles. Ring-0 private keyfiles MUST enforce Unix mode `0600` or stricter.

<!-- CTR:CTR-004 -> REQ-005 -->
### CTR-004: RFC-6962 BLAKE3 Merkle Audit Ledger
Committed receipts MUST be appended to an RFC-6962 Merkle tree (`0x00 || leaf`, `0x01 || left || right`) over `BLAKE3` persisted with `fsync`. Reopening the ledger MUST replay and verify every stored root, failing closed on any tampering.

<!-- CTR:CTR-005 -> REQ-007 -->
### CTR-005: Transactional vLLM Sync & Fail-Closed Rollback
`VllmTxCoordinator` MUST `POST /pause` (`mode: "keep"`), execute either staged `.receipt.sig` + `/v1/load_lora_adapter` (`τ₀/τ₁/τ₃`) or `start_weight_update` → `update_weights` → `finish_weight_update` (`τ₂/τ₄`) with digest verification, and only `POST /resume` on full verification. Any mid-sync error MUST trigger `/rollback_weights` to the prior pinned version before resuming; if rollback fails, `vLLM` stays paused.

<!-- CTR:CTR-006 -> REQ-006 -->
### CTR-006: Fail-Closed Landlock ABI >= 4 & EACCES Canary
`durer-sandbox` MUST require Landlock ABI `>= 4`, forbid `--best-effort` (exiting with non-zero code `2`), and execute a pre-flight write canary outside permitted `--rw` paths that MUST fail with `EACCES`/`EROFS` before launching untrusted workloads.

<!-- CTR:CTR-007 -> REQ-006 -->
### CTR-007: Allowlist Seccomp-BPF Blocking AF_UNIX & Kernel Surfaces
`durer-sandbox` and Docker `seccomp-ring3.json` MUST block `ptrace`, `bpf`, `io_uring_setup`, `io_uring_enter`, `io_uring_register`, `mount`, `umount2`, `unshare`, `kexec_load`, `process_vm_readv`, `process_vm_writev`, and `socket()` calls with `AF_UNIX`, `AF_INET`, `AF_INET6`, `AF_NETLINK`, or `AF_PACKET`.

<!-- CTR:CTR-008 -> REQ-006 -->
### CTR-008: Zero-Swap Cgroups v2 & Bubblewrap Namespace Flags
`durer-sandbox` MUST enforce `memory.swap.max = 0` alongside memory, CPU, and PID caps, and invoke `bwrap` with `--unshare-pid --unshare-net --unshare-ipc --new-session --die-with-parent`.

<!-- CTR:CTR-009 -> REQ-002 -->
### CTR-009: Docker Compose Four-Ring Hardening
`deploy/docker/docker-compose.yml` MUST run all services as distinct non-root UIDs with `read_only: true`, `cap_drop: ["ALL"]`, `no-new-privileges: true`, `internal: true` on `sync-net`, and `network_mode: "none"` for `ring1-verifier` and `ring3-harness`.

<!-- CTR:CTR-010 -> REQ-002 -->
### CTR-010: Kubernetes Namespace, NetworkPolicy & Kata Firecracker Isolation
`deploy/k8s/` MUST isolate each ring in a `pod-security.kubernetes.io/enforce: restricted` namespace with `automountServiceAccountToken: false`, default-deny `NetworkPolicy` (zero egress for `durer-ring1` and `durer-ring3`), and `runtimeClassName: kata-fc` on `ring3-harness`.
