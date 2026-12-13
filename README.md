# Dürer (`durer`)

[![CI](https://github.com/david-engelmann/durer/actions/workflows/ci.yml/badge.svg)](https://github.com/david-engelmann/durer/actions/workflows/ci.yml)
[![crates.io](https://img.shields.io/crates/v/durer.svg)](https://crates.io/crates/durer)
[![PyPI](https://img.shields.io/pypi/v/durer.svg)](https://pypi.org/project/durer/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

**Proof-carrying, four-ring isolated recursive self-improvement (RSI) engine for Apache-2.0 open-weight models.**

Named after Albrecht Dürer — uniting copperplate surgical precision, formal geometric invariants, and disciplined self-portraiture. Dürer decouples heuristic weight/harness discovery (Rings 2–3) from formally verified safety admission and cryptographic commit execution (Rings 0–1).

## Project Status (v0.1.0 alpha)

- **Verified & working today**: Ring-0 Rust control plane (`durer`, `durer-commitd`, `durer-sandbox`) tested against `mock_vllm.rs` (1,000 fault-injected sync cycles, peer credentials, RFC-6962 `BLAKE3` Merkle ledger, Python↔Rust E2E), Docker/K8s isolation manifests, real PyTorch GSM8K GRPO + `TinyLoRA` (`u=13`, 26 B) training on `Qwen/Qwen3-0.6B`, and paired NVIDIA L4 Google Colab evaluations.
- **Reference / NumPy-only**: Phase 2–6 algorithmic modules (`durer/substrates/`, `durer/meta_learn/`, `durer/meta_eval/`, `durer/harness/`) are NumPy reference implementations validated on synthetic matrices; real PyTorch transformer training lives in `durer/train/`.
- **Not yet completed**: `formal_lean/DurerVerify/Challenge.lean` still contains `sorry` (`PR-019`, though `Lean v4.36.0` and `lake-manifest.json` are pinned), live multi-GPU `vLLM` weight synchronization (`PR-003`), Linux kernel `>= 6.7` Landlock hardware smoke (`PR-003`), and Ring-0 `durer-commitd` receipt routing for `τ₁` TinyLoRA adapters (`PR-018`).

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

## Install

```bash
pip install durer              # core package + `durer` CLI
pip install "durer[train]"     # PyTorch GRPO / TinyLoRA training extras
cargo install durer-commitd durer-sandbox   # Ring-0 daemons

# Optional Lean 4 REPL (installed directly from git; PyPI's `pantograph` is an unrelated canvas package)
pip install "pantograph @ git+https://github.com/lenianiva/PyPantograph@a098035e29f7910a627b8440145b51246ec38484"
```

## Quickstart

### Training Quickstart

```bash
# 1. Local Apple Silicon / Linux Python 3.12 env (pin torch==2.7.1 on macOS 14)
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev,train,mlx]" -c scripts/devenv/constraints-macos14.txt

# 2. Evaluate baseline on GSM8K (n=500 paired split excluding 32-item anchor tail)
.venv/bin/python -m durer.train.eval_gsm8k --model Qwen/Qwen3-0.6B --limit 500 --seed 0 --out runs/eval/qwen3-0.6b-base

# 3. Train TinyLoRA (u=13, 26 B) with GRPO + k3 KL penalty + cosine LR decay
.venv/bin/python -m durer.train.grpo --model Qwen/Qwen3-0.6B --adapter-type tinylora --u 13 --kl-beta 0.1 --lr-decay cosine --out runs/grpo/qwen3-0.6b-kl01

# 4. Run paired 2-sigma + Challenge.lean KL promotion gate
.venv/bin/python -m durer.train.gate --base runs/eval/qwen3-0.6b-base/eval.jsonl --cand runs/eval/qwen3-0.6b-cand/eval.jsonl --anchor-kl 0.0024

# Or offload heavy evals / GRPO training to Google Colab GPU (NVIDIA L4 / T4)
bash scripts/colab/run_job.sh grpo-0.6b
```

## Results So Far (`openai/gsm8k`, `n = 500`, `seed = 0`, NVIDIA L4 `bfloat16`)

| Checkpoint | Accuracy | Δ vs Base | Anchor KL (`<= 0.003362`) | Gate (`promote`) | Notes |
| :--- | ---: | ---: | ---: | :--- | :--- |
| `Qwen/Qwen3-0.6B` (base) | **60.20%** | — | — | — | Same-device L4 baseline (M3 Max MPS ref: `58.80%`) |
| `Qwen/Qwen3-0.6B` + `tinylora-step10` (26 B) | **60.40%** | `+0.20 pts` | `0.002388` (PASS) | `false` (`z=0.135`) | Unconstrained MPS GRPO (`kl_beta=0.0`) |
| `Qwen/Qwen3-0.6B` + `tinylora-step30` (26 B) | **61.00%** | `+0.80 pts` | `0.016871` (FAIL) | `false` (`z=0.441`) | Unconstrained drift past step 10 |
| `Qwen/Qwen3-0.6B` + `tinylora-kl01-cos-step40` (26 B) | **60.40%** | `+0.20 pts` | `0.001322` (PASS) | `false` (`z=0.156`) | PR-020: L4 GRPO, `kl_beta=0.1`, cosine LR |
| `Qwen/Qwen3-0.6B` + `tinylora-kl01-cos-final` (26 B) | **60.00%** | `-0.20 pts` | `0.001311` (PASS) | `false` (`z=-0.152`) | PR-020: step 47 at 150-min cap |
| `Qwen/Qwen3-1.7B` (base) | **75.20%** | — | — | — | Colab L4 baseline (`300.6 s`) |

Full metrics, reward trajectories, and methodology are in [`docs/fleet/TRAINING_RESULTS.md`](docs/fleet/TRAINING_RESULTS.md).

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

- [`docs/ROADMAP.md`](docs/ROADMAP.md) — Milestone overview, reality check, and atomic PR queue (`PR-001`–`PR-021`).
- [`docs/fleet/TRAINING_RESULTS.md`](docs/fleet/TRAINING_RESULTS.md) — Real-model GSM8K baselines, GRPO runs, and gate JSONs.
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
