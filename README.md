<p align="center">
  <img src="https://raw.githubusercontent.com/david-engelmann/durer/main/docs/assets/durer-banner.jpg" alt="Durer — Four-Ring Isolated Recursive Self-Improvement Engine" width="100%"/>
</p>

<h1 align="center">Durer (<code>durer</code>)</h1>

<p align="center">
  <strong>Proof-carrying, four-ring isolated recursive self-improvement (RSI) engine for Apache-2.0 open-weight models.</strong>
</p>

<p align="center">
  <a href="https://github.com/david-engelmann/durer/actions/workflows/ci.yml"><img src="https://github.com/david-engelmann/durer/actions/workflows/ci.yml/badge.svg" alt="CI"/></a>
  <a href="https://github.com/david-engelmann/durer/actions/workflows/lean.yml"><img src="https://github.com/david-engelmann/durer/actions/workflows/lean.yml/badge.svg" alt="Lean Formal Verification"/></a>
  <a href="https://crates.io/crates/durer"><img src="https://img.shields.io/crates/v/durer.svg" alt="crates.io"/></a>
  <a href="https://pypi.org/project/durer/"><img src="https://img.shields.io/pypi/v/durer.svg" alt="PyPI"/></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="License: MIT"/></a>
</p>

Named after Albrecht Durer — uniting copperplate surgical precision, geometric invariants, and disciplined self-portraiture. Durer decouples heuristic weight/harness discovery (**Rings 2–3**) from formal safety admission and cryptographic commit execution (**Rings 0–1**).

## Project Status (v1.0.0 — main)

- **Promoted multi-seed (`L1` / `PR-021`), `MuonOGD` (`PR-028`), and full `v1.0.0` GPU runs (`loop-v10-full`)**:
  - **3/3 seeds promoted (`text2sql`, Colab L4)**: `Qwen/Qwen3-0.6B` with PEFT LoRA (`r=8`, `objective: rft`) gained **`+4.07 pts`** mean (`0.536 -> 0.5767`, `n = 1,000`/seed, **`135 / 13`** wins/losses, **Stouffer `z = 10.21`** / **pooled `z = 10.03`**, **`all_kl_pass: true`**) with all 3 `Solution.lean` certs verified in CI ([`multiseed_summary.json`](docs/fleet/artifacts/d1_rft_kl_v2_qwen3_0_6b_text2sql_lora_r8/multiseed_summary.json)).
  - **Full `v1.0.0` 3-round Colab L4 pipeline (`loop-v10-full`)**: Executed all 3 rounds end-to-end (`2374.51 s`) with `azr_curriculum`, `MuonOGD`, `hybrid` e-values, `code_pytest` retention, `mech_safety_audit` (SVD + Fisher-Rao `IGS`), `spec_governor`, `sleep_consolidation` (`ADR-0005`), and `Solution.lean`. Round 1 promoted (`0.536 -> 0.576`, `42 / 2`, `z = 6.14`, **`e = 7.27e7`**, `anchor_kl = 0.001608`, `code_pytest` `0.275 -> 0.275`, `IGS = 8.45e-6`), while Round 2 (`0.576 -> 0.580`, `11 / 7`, `e = 1.03`) and Round 3 (`dev` `0.590 -> 0.585`) were safely rejected ([`loop_summary.json`](docs/fleet/artifacts/v10_full_qwen3_0_6b_text2sql_3round/loop_summary.json), [`TRAINING_RESULTS.md`](docs/fleet/TRAINING_RESULTS.md)).
- **Safety gate status**: **anytime-valid martingale e-value (`SequentialEProcess`) + paired `2σ` + cross-task retention gate + 14-module pure-Mathlib v4.36.0 Lean certificates (`--lean-verify`) + mechanistic red-teaming (`IGS`, `EAP-IG`, `Delta-Crosscoder`, Stackelberg `PVG`) + Ring-0 Ed25519 adapter receipts (`Ring1AdapterAuditor`)**. Promotion requires `n >= min_n` (`30` default, `500` in GPU configs), paired `z >= 2.0` (and/or sequential `e >= 100.0` at `α = 0.01`), exact McNemar `p`, live-measured anchor KL `<= 0.003362` nats directly inside [`durer/train/gate.py`](durer/train/gate.py), optional cross-task retention anchor check (`retention`), optional per-candidate rational Lean 4 certificate verification (`--certificate lean --lean-verify`) against [`DurerVerify.Gate`](formal_lean/DurerVerify/Challenge.lean), white-box mechanistic checks (`durer/train/mech_audit_torch.py`), and Ring-0 `durer-commitd` dual-witness Ed25519 receipts (`durer verify-receipt --adapter-dir`).
- **Verified & integrated in `v1.0.0`**:
  - **Ring-0 & Control-Plane Rust Core (`~58%` of codebase, `durer` / `durer-commitd` / `durer-sandbox` / `durer-edge` / `durer-cli` + PyO3 `durer._native`)**: Pure-Rust strict Ed25519 (`verify_strict`), `SO_PEERCRED` / SPIFFE checks, RFC-6962 `BLAKE3` Merkle ledger, BLAKE3-sealed `SparseDeltaBundle` (`verl` FSDP2 + `vLLM` `DurerLoRAReceiptResolver`), transactional `vLLM` HTTP `/pause -> /v1/load_lora_adapter -> /rollback_weights -> /resume` contract tests (`tests/test_vllm_contract.py`), `SequentialEProcess` e-value gating, `AZR` `>= 25%` human anchor floor, `τ₅` speculative batch-32 governor + DAPO off-policy KL masking, Fisher-Rao `IGS` / `EAP-IG` / `Delta-Crosscoder` / `PVG` red-teaming, `--paranoid` multi-kernel replay (`lean4_official`, `nanoda`, `lean4lean`), `τ₄` sleep trigger & `ADR-0005` retrieval split, SLSA provenance in `release.yml`, and frozen `v1.0` ABIs ([`docs/ABI_V1.md`](docs/ABI_V1.md)).
  - **14-Module, 55-Theorem `mathlib v4.36.0` Formal Suite** in [`formal_lean/DurerVerify/`](formal_lean/DurerVerify/) proving geometric drift (`ModularLipschitz.lean`), multi-layer Lipschitz stability (`MultiLayerLipschitz.lean`), exact Binary32 vs BF16 roundoff separation (`NullSpaceFP32.lean`), exact lossless rejection sampling (`FastPathKL.lean`), `CoDe-LoRA` harmonic drift (`CoDeLoRA.lean`), primal-dual `Muon-OGD` duality (`MuonOGD.lean`), Stiefel landing convergence (`StiefelLanding.lean`), Stackelberg PVG soundness (`PVGStackelberg.lean`), `TinyLoRA` Cauchy-Schwarz bounds (`TinyLoRASubspace.lean`), anytime Ville/e-value supermartingale (`AnytimeEValue.lean`), speculative batch-32 / DAPO clipping bounds (`OffPolicyMasking.lean`), Fisher-Rao `IGS` invariance (`MechanisticSafety.lean`), `τ₄` sleep reset + `ADR-0005` episodic routing (`SleepConsolidation.lean`), and rational envelope + negative canary safety (`Challenge.lean`), all verified with zero `sorry` and `#print axioms` checks in `.github/workflows/lean.yml` alongside `SubprocessLeanTacticEnv` and `GoedelProverV2OpenAIBackend` (`durer/prover_agent/`).
  - **PyTorch Training, White-Box Audit & Sleep Consolidation (`durer/train/`)**: `MuonOGD` + Stiefel `ManifoldLoRA` (`manifold_torch.py`), `CoDe-LoRA` harmonic merge + `EvoEditFP32SideBranch` (`continual_torch.py`), `BatchTopK` `Delta-Crosscoder` + 5-step bootstrapped `EAP-IG` + SVD/contrastive logit auditing (`mech_audit_torch.py`), `Eagle31DraftHead` TTT co-evolution (`spec_coeval.py`), `SOAPOptimizer` + `Prompt Pursuit` (`sleep_torch.py`), concurrent async `vLLM`/OpenAI rollout backend (`rollout_backend.py`), and `AZR` offline SQL/Python frontier synthesis (`durer/tasks/azr_synth.py`).
  - **Companion Standalone Ecosystem & Open Schemas**: Designed to interoperate cleanly via frozen `v1.0` schemas (`durer-adapter-attestation-v1`, `durer-sparse-delta-bundle-v1`, `durer-mech-eval-v1`, `durer-lean-paranoid-v1`) with companion repositories `mintmark` (verifiable task/split/grader factory), `schlieren` (white-box weight diff & mechanistic safety workbench), and `paraproof` (standalone Lean 4.36.0 proof library & paranoid multi-kernel checker).
  - **Hardened CI across `ubuntu-latest`, `macos-latest`, and `lean.yml`**: zero-skip CPU-torch tests (`test_train_pure`, `test_train_torch`, `test_manifold_torch`, `test_continual_torch`, `test_mech_audit_torch`, `test_spec_coeval_torch`, `test_mech_safety_torch`, `test_sleep_torch`), `cargo-deny`, `pip-audit`, SLSA build-provenance attestations on release tags, and Docker image scan blocking forbidden external IDE paths.
- **Python GPU & Task Layer (`durer/train/`, `durer/tasks/`, `durer/loop/`)**: Python focuses cleanly on PyTorch/PEFT/MLX GPU training (`MuonOGD`, Stiefel `ManifoldLoRA`, `CoDeLoRA`, `EvoEditFP32SideBranch`, `SOAPOptimizer`, `Eagle31DraftHead`, `BatchTopK` `Delta-Crosscoder`, `Self-HPO`, GRPO/RFT, async `vLLM`/OpenAI rollouts) and task verifiers while delegating control-plane math, stats, attestation, Ledger, MCP, and Lean static auditing to `durer._native`.
- **Remaining hardware smoke item (`PR-003`)**: Live bare-metal Linux kernel `>= 6.7` (`Landlock ABI >= 4`) + GPU `vLLM` hardware smoke via `scripts/smoke/linux_vllm_smoke.sh` and multi-GPU `8B/27B/31B` cluster runs await bare-metal Linux/GPU allocation (the `v0.5.0` x86_64 binaries passed end-to-end against `mock-vllm` on Colab `6.6.159+`, where Landlock LSM is unavailable; see [`docs/fleet/LINUX_COLAB_SMOKE_LOG.md`](docs/fleet/LINUX_COLAB_SMOKE_LOG.md) and [`docs/ROADMAP.md`](docs/ROADMAP.md)).

## Four-Ring Zero-Trust Architecture

<p align="center">
  <img src="https://raw.githubusercontent.com/david-engelmann/durer/main/docs/assets/four-ring-architecture.png" alt="Durer Four-Ring Zero-Trust Architecture" width="100%"/>
</p>

For interactive Mermaid diagrams of the Ring-0 `durer-commitd` ↔ `vLLM` state machine, crash-resumable loop transitions, and `τ₀–τ₅` substrate routing, see [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

| Ring | Component | Privileges & Isolation |
| :--- | :--- | :--- |
| **Ring 0** | `durer-commitd`, `durer-sandbox`, `Challenge.lean` | Immutable supervisor (`UID 10000`). Owns Ring-0 Ed25519 keys, RFC-6962 `BLAKE3` Merkle ledger, and transactional `vLLM` `/pause` → sync / rollback → `/resume` control. |
| **Ring 1** | Statistical gate, Lean 4.36.0 envelope certs & `meta_eval` | Networkless (`UID 10010`), zero swap, read-only specs. Statistical promotion gate + NumPy `LeanParanoid` / `MechEval` witness signers. |
| **Ring 2** | GPU trainer (`durer/train`, `verl` FSDP2) & `vLLM` runtime | `UID 10020/10021`. Cannot mutate live serving weights without a Ring-0 signed `.receipt.sig` or `durer-commitd` transactional sync. |
| **Ring 3** | Micro-harness (`GSME` / `Self-HPO`) | Networkless ephemeral sandbox (`UID 10030+`), Landlock ABI ≥4 + allowlist `seccomp-bpf` blocking `AF_UNIX`/`ptrace`/`bpf`/`io_uring` (or `kata-fc` Firecracker microVM in Kubernetes). |
| **Edge** | `durer/adapters/` (MCP Streamable HTTP / OpenAI proxy) | Unprivileged consumer rail bound to `127.0.0.1` pinned to committed `weight_version`. |

Durer has **zero dependency** on external IDE assistants (`.agents/`, `.claude/`, `.opencode/`, `.pi/`, `GEMINI.md`, `AGENTS.md`, `CLAUDE.md`, `GROK.md` are stripped from `Dockerfile.python` and scanned by CI).

## Install

```bash
pip install durer              # core package + `durer` CLI
pip install "durer[train]"     # PyTorch GRPO / TinyLoRA / LoRA training extras
cargo install durer-commitd durer-sandbox   # Ring-0 daemons

# Optional Lean 4 REPL (installed directly from git; PyPI's `pantograph` is an unrelated canvas package)
pip install "pantograph @ git+https://github.com/lenianiva/PyPantograph@a098035e29f7910a627b8440145b51246ec38484"
```

*(Note: Starting in `0.1.1`, the broken PyPI `[lean]` extra has been removed, Darwin `< 24` (`macOS 14`) automatically caps `torch < 2.15` via `platform_version` markers, and both PyPI and crates.io releases publish via zero-secret GitHub Actions OIDC Trusted Publishing.)*

## Quickstart

<p align="center">
  <img src="https://raw.githubusercontent.com/david-engelmann/durer/main/docs/assets/closed-loop-pipeline.png" alt="Unattended Crash-Resumable Closed Loop (durer loop)" width="100%"/>
</p>

### Closed-Loop & Training Quickstart

```bash
# 1. Local Apple Silicon / Linux Python 3.12 env (Darwin < 24 automatically caps torch < 2.15)
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev,train,mlx]"

# 2. Check statistical power before selecting test split size
.venv/bin/python -m durer.train.power --p0 0.60 --n 500

# 3. Run unattended closed loop (offline dry-run, or real M3 Max smoke < 10 min)
.venv/bin/durer loop --config configs/loop_smoke.yaml --dry-run
.venv/bin/durer loop --config configs/loop_smoke.yaml [--resume]

# Or run individual stages explicitly:
.venv/bin/python -m durer.train.eval_gsm8k --task gsm8k --model Qwen/Qwen3-0.6B --split dev --limit 200 --out runs/eval/base_dev
.venv/bin/python -m durer.train.grpo --task gsm8k --model Qwen/Qwen3-0.6B --adapter-type tinylora --u 13 --kl-beta 0.1 --lr-decay cosine --out runs/grpo/run1
.venv/bin/python -m durer.train.gate --task gsm8k --model Qwen/Qwen3-0.6B --base runs/eval/base_test/eval.jsonl --cand runs/eval/cand_test/eval.jsonl --adapter runs/grpo/run1/final

# Or offload 3-seed GPU runs (`text2sql` / `gsm8k`) to Google Colab
bash scripts/colab/run_job.sh loop-text2sql-rft-kl
bash scripts/colab/run_job.sh loop-gsm8k
```

## Results So Far

<p align="center">
  <img src="https://raw.githubusercontent.com/david-engelmann/durer/main/docs/assets/text2sql-rft-results.png" alt="Executable SQLite text2sql 3-Seed Promoted RFT Results" width="100%"/>
</p>

### 1. Executable SQLite `text2sql` (3-Seed `RFT`, `Qwen/Qwen3-0.6B`, LoRA `r=8`, `n = 1,000` per seed, NVIDIA L4 `bfloat16`)

| Seed | Step | Test (`base -> cand`) | Δ vs Base | Wins / Losses | Paired `z` (`>= 2.0`) | Anchor KL (`<= 0.003362`) | `Solution.lean` Static Gate | Promote |
| :--- | :--- | ---: | ---: | :---: | ---: | ---: | :--- | :--- |
| `seed_0` | `step_0016` | `0.536 -> 0.576` | `+4.00 pts` | `46 / 6` | `5.63` (`p=1.03e-8`) | `0.002257` (PASS) | `true` (`safe` + negative canary) | **`true`** |
| `seed_1` | `step_0016` | `0.536 -> 0.576` | `+4.00 pts` | `43 / 3` | `6.00` (`p=4.62e-10`) | `0.002246` (PASS) | `true` (`safe` + negative canary) | **`true`** |
| `seed_2` | `step_0012` | `0.536 -> 0.578` | `+4.20 pts` | `46 / 4` | `6.04` (`p=4.46e-10`) | `0.002626` (PASS) | `true` (`safe` + negative canary) | **`true`** |
| **Multi-Seed** | — | `0.536 -> 0.5767` | **`+4.07 pts`** | **`135 / 13`** | **Stouffer `10.21` / Pooled `10.03`** | **`all_kl_pass: true`** | All 3 checked in `lean.yml` | **`true`** |

### 2. Multi-Round `MuonOGD` + Cross-Task Retention (`PR-028`, `Qwen/Qwen3-0.6B`, LoRA `r=8`, NVIDIA A100 `bfloat16`)

| Round | Active Base | Effective LR | `test` (`base -> cand`) | Δ vs Base | Wins / Losses | `z` (`>= 2.0`) | Gate Anchor KL (`<= 0.003362`) | `code_pytest` Retention (`n=40`) | Outcome |
| :--- | :--- | ---: | ---: | ---: | :---: | ---: | ---: | :--- | :--- |
| **1** | `Qwen/Qwen3-0.6B` (`step_0004`) | `3.0e-5` | `0.539 -> 0.572` | **`+3.30 pts`** | `39 / 6` | **`4.98`** (`p=5.42e-7`) | `0.001614` (PASS) | `0.325 -> 0.325` (`Δ=0.0`, PASS) | **`true`** (`round_01/Solution.lean` in CI) |
| **2** | `round_01/train/step_0004` | `1.05e-5` | `0.572 -> 0.578` | `+0.60 pts` | `11 / 5` | `1.50` (`p=0.210`) | `0.002465` (PASS) | Blocked prior to merge | **`false`** (`z < 2.0`; Round 1 kept) |

### 3. Earlier GSM8K TinyLoRA Baselines (`openai/gsm8k`, `n = 500`, `seed = 0`, NVIDIA L4 `bfloat16`)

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
# Rust Ring-0 & control-plane workspace (includes 1,000 fault-injected sync cycles & confinement tests)
cargo test --workspace --locked
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo clippy --manifest-path daemon/durer-py/Cargo.toml --locked -- -D warnings
cargo deny check advisories bans licenses sources
cargo deny --manifest-path daemon/durer-py/Cargo.toml check advisories bans licenses sources

# Native Rust control-plane CLI (`durer-cli`)
durer-cli gate --base base.jsonl --cand cand.jsonl --anchor-kl 0.0012
durer-cli audit-lean --file formal_lean/DurerVerify/Challenge.lean
durer-cli serve --commitd-socket /run/durer/commitd.sock

# Python package & cross-language E2E tests
pip install -e ".[dev,train]"
pytest -v -rs

# Python CLI
durer arch list
durer tasks
durer hash README.md
durer init-task --name my_task --out runs/my_task
durer loop --config configs/loop_smoke.yaml --dry-run
durer report --run-dir runs/loop/smoke_qwen3_0_6b
durer serve --upstream http://127.0.0.1:8000 --commitd-socket /run/durer/commitd.sock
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

- [`docs/ABI_V1.md`](docs/ABI_V1.md) — Frozen `v1.0` schemas (`durer-mech-eval-v1`, `durer-lean-paranoid-v1`, `durer-sparse-delta-bundle-v1`), UDS wire framing, safety budgets, and `durer._native` ABI policy.
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — Interactive Mermaid system diagrams (Four-Ring boundary, transactional `vLLM` sync sequence, `durer loop` state machine, and `τ₀–τ₅` substrate routing).
- [`docs/ROADMAP.md`](docs/ROADMAP.md) — Milestone status, ground-truth audit, and atomic PR queue (`PR-001`–`PR-041`).
- [`docs/fleet/TRAINING_RESULTS.md`](docs/fleet/TRAINING_RESULTS.md) — Promoted 3-seed `text2sql` RFT results, `PR-028` A100 multi-round `MuonOGD` + retention run, and GSM8K TinyLoRA baselines.
- [`docs/fleet/LINUX_COLAB_SMOKE_LOG.md`](docs/fleet/LINUX_COLAB_SMOKE_LOG.md) — Prebuilt `v0.5.0` Linux `x86_64` Rust binary verification (`durer-commitd`, `durer-cli`) and `6.6.159+` container Landlock readout.
- [`docs/fleet/TASK_ONBOARDING.md`](docs/fleet/TASK_ONBOARDING.md) — Team task JSONL & verifier onboarding guide (`D1`).
- [`docs/specs/`](docs/specs/README.md) — Machine-parseable `PRD-001`, `SDD-001`, `TSD-001`, `TSD-002`, `BDD-001`, `BDD-002`, and `ADR-0001`..`ADR-0009` enforcing single-direction `REQ -> CTR -> TST` traceability across tests.
- [`SECURITY.md`](SECURITY.md) — Four-ring threat model and non-negotiable invariants.
- [`CHANGELOG.md`](CHANGELOG.md) — Release history.

## Four-Pillar Summary (`v1.0.0`)

1. **Pillar I — Multi-Timescale Training, Sleep Consolidation & Manifolds (`durer/train/`)**: PyTorch `TinyLoRAModel`, PEFT `LoRA` (`RFT`/`DAPO`/`GRPO` with off-policy KL masking), `MuonOGD`, Stiefel `ManifoldLoRA`, `CoDe-LoRA` harmonic merge, `EvoEditFP32SideBranch`, `SOAPOptimizer` + `Prompt Pursuit` (`sleep_torch.py`), and `Eagle31DraftHead` TTT speculative co-evolution (`spec_coeval.py`).
2. **Pillar II — Statistical, Curriculum & Mechanistic Evaluation (`daemon/durer`, `durer/train/`, `durer/tasks/`)**: Paired `2σ` (`z >= 2.0`), anytime-valid martingale e-values (`SequentialEProcess`, `α = 0.01`), exact McNemar `p`, live-measured anchor KL ($\le 0.003362$ nats), `AZR` frontier synthesis enforcing a `>= 25%` human anchor floor, Fisher-Rao `IGS`, `BatchTopK` `Delta-Crosscoder`, 5-step bootstrapped `EAP-IG`, Stackelberg `PVG` red-teaming, and `Self-HPO` + `GSME` archive selection.
3. **Pillar III — Lean 4.36.0 Formal Gate & Multi-Kernel Replay (`formal_lean/DurerVerify/`)**: 14-module, 55-theorem `Mathlib v4.36.0` verification library + out-of-process AST/token static gate + `--paranoid` multi-kernel replay (`lean4_official`, `nanoda`, `lean4lean`) + `GoedelProverV2OpenAIBackend` + per-candidate rational `Solution.lean` certificates kernel-checked with `#print axioms` in `.github/workflows/lean.yml`.
4. **Pillar IV — Ring-0 Control Plane, Sparse Transport & Edge Rail (`daemon/`, `durer-edge`, `durer-cli`, `durer._native`)**: Compiled Rust Ed25519 dual-witness commit supervisor (`durer-commitd`) with `SparseDeltaBundle` + `DurerLoRAReceiptResolver`, fail-closed Landlock/seccomp/bwrap runner (`durer-sandbox`), Axum/stdio MCP 2026-07-28 + pinned OpenAI proxy (`durer-edge`), unified Rust CLI (`durer-cli`), SLSA build-provenance attestations, and frozen `v1.0` `durer._native` ABIs.
