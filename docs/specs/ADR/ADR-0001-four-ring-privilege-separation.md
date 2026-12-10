---
id: ADR-0001
profile: durer-adr-v1
status: accepted
---

# ADR-0001: Four-Ring Privilege Separation Across Host, Docker, and Kubernetes MicroVMs

## Context
Self-modifying agents co-located with evaluation scripts, signing keys, or `vLLM` admin ports can exfiltrate benchmark keys or bypass weight verification (`ExploitGym`, `PostTrainBench`). Meanwhile, running nested `bwrap` inside default containers breaks due to `unshare` seccomp blocks, and gVisor exposes Landlock ABI `0`.

## Decision
Partition Dürer into four concentric rings (`Ring 0` supervisor, `Ring 1` formal/mechanistic verifiers, `Ring 2` GPU/serving, `Ring 3` self-editable harness). On bare-metal Linux, `durer-sandbox` enforces `bwrap` + Landlock ABI ≥4 + `seccomp-bpf`; in Docker Compose, rings run as distinct non-root read-only containers with `internal: true` / `network_mode: none`; in Kubernetes, `Ring 3` runs inside `kata-fc` Firecracker microVMs with default-deny `NetworkPolicy` and `AF_UNIX` + SPIFFE/mTLS transport.

## Falsifiability
Rejected if any `Ring 3` container runs `privileged: true`, shares `Ring 0` keys, or runs on a Landlock ABI `< 4` host without VM boundary isolation.
