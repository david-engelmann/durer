# Security Policy

## Four-Ring Trust Model

Durer (`durer`) isolates untrusted policy/harness execution from weight commitment and formal verification across four concentric privilege rings:

- **Ring 0 (`durer-commitd`, `durer-sandbox`, `Challenge.lean`)**: Trusted Computing Base (`UID 10000`). Holds Ed25519 signing keys (`0600`), RFC-6962 `BLAKE3` Merkle ledger, and `vLLM` admin sync control.
- **Ring 1 (statistical gate, `Lean 4` checks & mechanistic evaluators)**: Networkless (`UID 10010`), zero swap, read-only access to `Challenge.lean`.
- **Ring 2 (PyTorch trainer & `vLLM` runtime)**: Cannot load or mutate live serving weights without a Ring-0 signed `.receipt.sig` or transactional `durer-commitd` commit.
- **Ring 3 (Self-editable micro-harness)**: Ephemeral networkless sandbox (`Landlock ABI >= 4`, allowlist `seccomp-bpf` blocking `AF_UNIX`, zero-swap `cgroups v2`, or `kata-fc` Firecracker microVM in Kubernetes).

## Explicit Non-Negotiable Security Invariants

1. **No `--best-effort` sandbox downgrades** (`ADR-0007`): `durer-sandbox` fails closed with exit code `2` if `--best-effort` is passed or Landlock ABI `< 4`.
2. **No in-place BF16 surgical merges** (`ADR-0003`): `τ₂` surgical edits remain in FP32 side-branches.
3. **No unverified `vLLM` reloads**: `durer-commitd` rolls back `/pause` → sync failures before `/resume`, or leaves serving paused fail-closed if rollback fails.
4. **No external IDE agent files**: `.agents/`, `.claude/`, `.opencode/`, `.pi/`, `GEMINI.md`, `AGENTS.md`, `CLAUDE.md`, and `GROK.md` are forbidden from runtime images and checked in CI.
5. **No parametric baking of episodic facts (`ADR-0005`)**: `durer::sleep_consolidation::route_memory_payload` rejects parametric or Cartridge KV baking of `exact_fact`, `commit_hash`, `timestamp`, `biographical`, `receipt_id`, or `identifier` payloads.
6. **Fail-closed external witnesses & SLSA supply-chain provenance**: External `durer-mech-eval-v1` and `durer-lean-paranoid-v1` attestations are verified with strict Ed25519 signatures and domain separation in Rust (`Ring1AdapterAuditor`); starting with `v1.0.0` (not yet released), `.github/workflows/release.yml` attaches SLSA build-provenance attestations to wheels, sdists, Ring-0 binaries and GHCR containers. The `v0.5.0` artifacts have none.

## Scope

Durer is research software. The isolation is tested in CI and against a mock vLLM, but it has not yet run on Linux 6.7+ hardware or a real cluster (`PR-003`). Security fixes go to `main`; there are no maintained release branches.

## Reporting a Vulnerability

Please report security vulnerabilities privately via GitHub Security Advisories on `david-engelmann/durer` rather than opening a public issue. Include reproduction steps, affected ring/component, and kernel/container versions where applicable.
