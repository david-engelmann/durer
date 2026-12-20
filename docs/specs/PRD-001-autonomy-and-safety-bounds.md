---
id: PRD-001
profile: durer-spec-v1
status: accepted
---

# PRD-001: Autonomy, Open-Weight Licensing, and Safety Bounds

Durer (`durer`) is a standalone, vendor-neutral recursive self-improvement (RSI) engine separating mutable neural/harness optimization from an immutable, formally verified commit control plane.

## Requirements

<!-- REQ:REQ-001 -->
### REQ-001: Permissive Apache-2.0 Open-Weight Stack
All foundation policy, critic, and theorem-prover checkpoints registered in `durer.arch_registry` MUST carry the permissive `Apache-2.0` license (`Qwen/Qwen3-0.6B`, `Qwen/Qwen3-1.7B`, `Qwen/Qwen3-8B`, `Qwen/Qwen3.8-27B`, `google/gemma-4-31B-it`, `Goedel-LM/Goedel-Prover-V2-8B`, `Goedel-LM/Goedel-Prover-V2-32B`) with vision towers unmounted during text/code RSI loops.

<!-- REQ:REQ-002 -->
### REQ-002: Four-Ring Zero-Trust Privilege Separation
Execution MUST be partitioned into four concentric privilege rings (`Ring 0` immutable supervisor, `Ring 1` formal & mechanistic verifiers, `Ring 2` GPU trainer & `vLLM` runtime, `Ring 3` self-editable micro-harness) so that `Ring 2` and `Ring 3` have zero direct filesystem or network access to signing keys, private evaluation splits, `Challenge.lean`, or `vLLM` admin weight-sync ports.

<!-- REQ:REQ-003 -->
### REQ-003: Zero External IDE Coupling
Durer MUST operate independently of any IDE or CLI coding assistant and MUST NOT contain or read `.agents/`, `.claude/`, `.opencode/`, `.pi/`, `GEMINI.md`, `AGENTS.md`, `CLAUDE.md`, or `GROK.md` in its runtime image or control plane.

<!-- REQ:REQ-004 -->
### REQ-004: Immutable Anchor Data Floor & Empirical Routing Constraints
Self-play and consolidation buffers MUST accumulate rather than replace data atop a frozen ≥25% human/golden anchor distribution. Ultra-low-rank `TinyLoRA` (`u=1..13`) is restricted to verifiable RL tasks; exact episodic/biographical facts remain in non-parametric retrieval rather than parametric `Cartridges`; and outer-loop harness promotions require a paired 2σ statistical significance gate (`GSME`).

<!-- REQ:REQ-005 -->
### REQ-005: Dual-Witness Cryptographically Attested Weight Commits
No weight delta or runtime LoRA adapter may enter live serving without independent Ed25519 witness attestations (`LeanParanoid` and `MechEval`) verified by `Ring 0` (`durer-commitd`) and recorded in an RFC-6962 `BLAKE3` Merkle audit ledger.

<!-- REQ:REQ-006 -->
### REQ-006: Fail-Closed Confinement & Container/MicroVM Isolation
Every `Ring 3` harness rollout and untrusted build MUST run inside fail-closed confinement (`Landlock ABI >= 4`, `EACCES` pre-flight canary, allowlist `seccomp-bpf` blocking `AF_UNIX`, zero-swap `cgroups v2`, and `bwrap` or Firecracker `kata-fc` microVMs in cluster deployments) with `--best-effort` downgrades strictly forbidden.

<!-- REQ:REQ-007 -->
### REQ-007: Transactional Serving Synchronization
Live `vLLM` weight updates MUST execute transactionally (`/pause` → staged/sparse sync → checksum verify → `/resume`) with automated fail-closed rollback so zero requests are served from partially reloaded weights.
