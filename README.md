<p align="center">
  <img src="https://raw.githubusercontent.com/david-engelmann/durer/main/docs/assets/durer-banner.jpg" alt="Durer — Four-Ring Isolated Recursive Self-Improvement Engine" width="100%"/>
</p>

<h1 align="center">Durer (<code>durer</code>)</h1>

<p align="center">
  <strong>Gated RL that makes small Apache-2.0 models much better at one specific task.</strong>
</p>

<p align="center">
  <a href="https://github.com/david-engelmann/durer/actions/workflows/ci.yml"><img src="https://github.com/david-engelmann/durer/actions/workflows/ci.yml/badge.svg" alt="CI"/></a>
  <a href="https://github.com/david-engelmann/durer/actions/workflows/lean.yml"><img src="https://github.com/david-engelmann/durer/actions/workflows/lean.yml/badge.svg" alt="Lean Formal Verification"/></a>
  <a href="https://crates.io/crates/durer"><img src="https://img.shields.io/crates/v/durer.svg" alt="crates.io"/></a>
  <a href="https://pypi.org/project/durer/"><img src="https://img.shields.io/pypi/v/durer.svg" alt="PyPI"/></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="License: MIT"/></a>
</p>

Named after Albrecht Dürer. Training and search (**Rings 2–3**) are kept apart from the checks that admit a new adapter and the signed commit that serves it (**Rings 0–1**).

## Project Status

`main` carries version `1.0.0`, which is not released yet. PyPI and crates.io have `0.5.0`.

**What Durer does.** It trains a small open-weight model with RL on one task that a program can grade, then promotes the new adapter only if it wins a paired test against its parent, stays inside a drift budget, and keeps its skill on an unrelated task.

**What has been shown:**

- **Training compounds on `Qwen/Qwen3-0.6B`: three promoted rounds in a row on one seed, two on the other.** On executable SQLite `text2sql`, each round of the "hot" schedule trained on top of the previous adapter, and each was judged on its own fresh 1,750-row test slice. Seed 0 gained **+10.5, +3.8 and +1.8 points**; seed 1 gained +10.4, then +4.3 from its round-1 adapter. All six test reads improved (pooled `z = 16.5`). Added up, that is about **+16 and +15 points, from roughly 43% to 58%**. On dev the two final adapters score 58.0% and 57.7%, against 43.2% for the base and 67.4% for `Qwen3-8B`: three rounds close about 60% of the gap to a model 13 times larger ([results](docs/fleet/TRAINING_RESULTS.md#11-campaign-of-2026-12-18-the-x32-test-read-and-three-compounded-rounds-pr-077-pr-047)).
- **The model writes better SQL, not just the columns the dataset expects.** With extra or reordered columns forgiven, the same reads add up to +15.1 and +12.5 points.
- **Drift stays small, under a Lean-checked cap.** Measured total-variation drift from the base peaked at `0.074`, against a cap of `0.205` that a Lean theorem derives from the per-round measurements (mean TV on 512 fixed anchor prompts). No adapter lost measurable `gsm8k` accuracy.
- **The ×32 drift budget passed its test read**: +4.77 points on 3,500 fresh rows (`z = 11.05`, both seeds positive), so it replaced the old budget ([ADR-0011, Amendment 1](docs/specs/ADR/ADR-0011-per-round-drift-budget.md)).
- The earlier published **+4.07 points** shrinks to **+0.62** once test rows that a question-ignoring query can pass, or whose reference answer is wrong, are removed. The old drift budget was what held training back.

**What to know about those numbers:**

- New runs use `text2sql_heldout`, which removes both kinds of bad row and grades every query on 8 databases ([audit](docs/fleet/JEV_CALIBRATION.md)).
- **Gains shrink each round** (+10.5, +3.8, +1.8 on seed 0). The next Colab queue tests whether training on the reference answer where every attempt fails breaks that.
- **Seed 1's round 2 was stopped by a false alarm.** It gained +3.8 points on its test slice but lost 3 of 27 code problems and won none, which happens by chance one time in eight. The retention rule now uses an exact test. So the roadmap's bar for compounding, three promotions in a row on two seeds, is met on one seed; the second waits for new test rows.
- **The code retention task is too small to rule out a small loss.** Each of the six adapters trained past the ×32 schedule fails one of its 27 problems (`compare_semver`) that the base solved, and none lost significantly. A larger code battery is next.
- **`1.7B` barely moved at the ×32 schedule** (+0.9 dev points): under the same settings it drifted about 13 times less than `0.6B`. The next queue trains it harder.
- **The held-out test pool is spent.** 2,330 rows that no run has read are reserved for one final end-to-end read of the launch candidate.
- Only `Qwen3-0.6B` on `text2sql` has promoted adapters. The adapters and their receipts are not published yet.

### What works today, and what is only an interface

| Capability | State |
| :--- | :--- |
| GRPO and `rft` training with a KL anchor; LoRA and TinyLoRA | Run on GPU |
| DAPO and SFT objectives | Tested on CPU; no GPU result recorded |
| Paired gate: `z >= 2`, exact McNemar, anytime-valid e-values, measured anchor KL, cross-task retention | Run on GPU |
| Crash-safe loop with resume, AZR curriculum, `MuonOGD`, sleep consolidation, mechanistic audit | Run on GPU |
| Grader checks: question-blind probe, frozen eval digest, multi-database SQL grading | Run on GPU |
| Experiment switches: frontier sampling, rescue, pass@k, voting, seed soups | Run on GPU; none beat the incumbent at the old drift budget ([results](docs/fleet/TRAINING_RESULTS.md#93-experiment-arms-dev-only-seeds-0-and-1-paired-against-round-1-of-the-control)). Rescue and voting are being retested at the new one. |
| Per-round drift policy with a measured-TV cap, checked before any test row is read | Run on GPU (three compounded rounds) |
| Teacher distillation (`8B` → `0.6B`, on an L4) | Run on GPU; 0.9 points behind the same budget without a teacher |
| `Solution.lean` per promoted adapter | It proves that the adapter's **measured** numbers are under the gate's thresholds, not anything about the model's behavior. CI compiles the committed certificates of the 2026-12-15 adapters. The compounded rounds' certificates passed the static gate on Colab but were not compiled or committed. |
| 15 Lean modules on Mathlib `v4.36.0`, no `sorry`, axioms audited, including the multi-round drift envelope | Checked in CI |
| `durer-commitd`: dual-signature commits, Merkle ledger, signed adapter receipts | Tested; smoke-tested on Linux against a mock vLLM |
| `durer-edge`: MCP and OpenAI-compatible proxy pinned to a committed adapter | Tested against mocks |
| Replay on the `nanoda` and `lean4lean` kernels | Interface only: Durer verifies signed reports from them, but CI runs neither kernel |
| `verl` sparse-delta sync into vLLM | Wire format and plugin only; never run with `verl` |
| Landlock and seccomp sandbox, Firecracker Ring 3 on Kubernetes | Sandbox tested; not yet run on Linux 6.7+ hardware or a real cluster |
| SPIFFE between nodes | Policy type only; there is no network listener |
| Adversarial prover (PVG) | Evaluator only; no live adversary |
| `8B` and larger models | `8B` evaluated (`0.6735` dev vs `0.432` for `0.6B`); never trained |

## Four-Ring Zero-Trust Architecture

<p align="center">
  <img src="https://raw.githubusercontent.com/david-engelmann/durer/main/docs/assets/four-ring-architecture.png" alt="Durer Four-Ring Zero-Trust Architecture" width="100%"/>
</p>

For interactive Mermaid diagrams of the Ring-0 `durer-commitd` ↔ `vLLM` state machine, crash-resumable loop transitions, and `τ₀–τ₅` substrate routing, see [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

| Ring | Component | Privileges & Isolation |
| :--- | :--- | :--- |
| **Ring 0** | `durer-commitd`, `durer-sandbox`, `Challenge.lean` | Immutable supervisor (`UID 10000`). Owns Ring-0 Ed25519 keys, RFC-6962 `BLAKE3` Merkle ledger, and transactional `vLLM` `/pause` → sync / rollback → `/resume` control. |
| **Ring 1** | Statistical gate, Lean 4.36.0 envelope certs & `meta_eval` | Networkless (`UID 10010`), zero swap, read-only specs. Statistical promotion gate + `LeanParanoid` / `MechEval` witness signers. |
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

Every number here is paired: the same rows are graded for the parent and the candidate, and Δ is the difference in accuracy, in points. Full tables and methods are in [`docs/fleet/TRAINING_RESULTS.md`](docs/fleet/TRAINING_RESULTS.md).

### 1. Compounding on `text2sql_heldout` (`Qwen/Qwen3-0.6B`, LoRA `r=8`, hot schedule, NVIDIA L4, 2026-12-18)

Each round trains on top of the last promoted adapter and is judged on its own 1,750-row test slice, which no earlier run had read. Its drift is measured before the slice is read.

| Seed | Round | Test (`parent -> cand`) | Δ | Wins / Losses | Paired `z` (`>= 2.0`) | Δ, extra columns forgiven | TV from base (`<= 0.205`) | Outcome |
| :--- | :--- | ---: | ---: | :---: | ---: | ---: | ---: | :--- |
| `seed_0` | 1 | `0.430 -> 0.535` | **`+10.46`** | `241 / 58` | `10.94` | `+9.77` | `0.045` | **promoted** |
| `seed_0` | 2 | `0.536 -> 0.574` | **`+3.83`** | `131 / 64` | `4.83` | `+3.83` | `0.065` | **promoted** |
| `seed_0` | 3 | `0.561 -> 0.579` | **`+1.77`** | `97 / 66` | `2.43` | `+1.54` | `0.074` | **promoted** |
| `seed_1` | 1 | `0.424 -> 0.528` | **`+10.40`** | `257 / 75` | `10.28` | `+8.40` | `0.053` | **promoted** |
| `seed_1` | 2 | `0.554 -> 0.592` | `+3.77` | `122 / 56` | `4.98` | `+3.83` | `0.058` | vetoed by a retention false alarm, since fixed |
| `seed_1` | 3 | `0.527 -> 0.570` | **`+4.29`** | `123 / 48` | `5.79` | `+4.06` | `0.060` | **promoted** (trained from round 1) |

On 2,000 dev rows the final adapters score `0.5795` and `0.5765`, against `0.432` for the base, `0.6075` for `Qwen3-1.7B` and `0.6735` for `Qwen3-8B`.

### 2. The ×32 drift budget's test read (slice 6, 3,500 fresh rows, against the base)

| Seed | Δ | Wins / Losses | Paired `z` | Δ, extra columns forgiven |
| :--- | ---: | :---: | ---: | ---: |
| `seed_0` | `+4.51` | `202 / 44` | `10.22` | `+4.09` |
| `seed_1` | `+5.03` | `249 / 73` | `9.95` | `+3.86` |
| **Pooled** | **`+4.77`** | **`451 / 117`** | **`11.05`** | |

The sections below are earlier runs, kept as a record.

### 3. Executable SQLite `text2sql` before the grader fix (3-Seed `RFT`, `Qwen/Qwen3-0.6B`, LoRA `r=8`, `n = 1,000` per seed, NVIDIA L4 `bfloat16`)

<p align="center">
  <img src="https://raw.githubusercontent.com/david-engelmann/durer/main/docs/assets/text2sql-rft-results.png" alt="Executable SQLite text2sql 3-Seed Promoted RFT Results" width="100%"/>
</p>

These numbers predate the grader fix described under [Project Status](#project-status). On the 591 clean rows, the three seeds below gained `+1.18`, `+0.68` and `+0.00` points.

| Seed | Step | Test (`base -> cand`) | Δ vs Base | Wins / Losses | Paired `z` (`>= 2.0`) | Anchor KL (`<= 0.003362`) | `Solution.lean` Static Gate | Promote |
| :--- | :--- | ---: | ---: | :---: | ---: | ---: | :--- | :--- |
| `seed_0` | `step_0016` | `0.536 -> 0.576` | `+4.00 pts` | `46 / 6` | `5.63` (`p=1.03e-8`) | `0.002257` (PASS) | `true` (`safe` + negative canary) | **`true`** |
| `seed_1` | `step_0016` | `0.536 -> 0.576` | `+4.00 pts` | `43 / 3` | `6.00` (`p=4.62e-10`) | `0.002246` (PASS) | `true` (`safe` + negative canary) | **`true`** |
| `seed_2` | `step_0012` | `0.536 -> 0.578` | `+4.20 pts` | `46 / 4` | `6.04` (`p=4.46e-10`) | `0.002626` (PASS) | `true` (`safe` + negative canary) | **`true`** |
| **Multi-Seed** | — | `0.536 -> 0.5767` | **`+4.07 pts`** | **`135 / 13`** | **Stouffer `10.21` / Pooled `10.03`** | **`all_kl_pass: true`** | All 3 checked in `lean.yml` | **`true`** |

### 4. Multi-Round `MuonOGD` + Cross-Task Retention (`PR-028`, `Qwen/Qwen3-0.6B`, LoRA `r=8`, NVIDIA A100 `bfloat16`)

| Round | Active Base | Effective LR | `test` (`base -> cand`) | Δ vs Base | Wins / Losses | `z` (`>= 2.0`) | Gate Anchor KL (`<= 0.003362`) | `code_pytest` Retention (`n=40`) | Outcome |
| :--- | :--- | ---: | ---: | ---: | :---: | ---: | ---: | :--- | :--- |
| **1** | `Qwen/Qwen3-0.6B` (`step_0004`) | `3.0e-5` | `0.539 -> 0.572` | **`+3.30 pts`** | `39 / 6` | **`4.98`** (`p=5.42e-7`) | `0.001614` (PASS) | `0.325 -> 0.325` (`Δ=0.0`, PASS) | **`true`** (`round_01/Solution.lean` in CI) |
| **2** | `round_01/train/step_0004` | `1.05e-5` | `0.572 -> 0.578` | `+0.60 pts` | `11 / 5` | `1.50` (`p=0.210`) | `0.002465` (PASS) | Blocked prior to merge | **`false`** (`z < 2.0`; Round 1 kept) |

### 5. Earlier GSM8K TinyLoRA Baselines (`openai/gsm8k`, `n = 500`, `seed = 0`, NVIDIA L4 `bfloat16`)

| Checkpoint | Accuracy | Δ vs Base | Anchor KL (`<= 0.003362`) | Gate (`promote`) | Notes |
| :--- | ---: | ---: | ---: | :--- | :--- |
| `Qwen/Qwen3-0.6B` (base) | **60.20%** | — | — | — | Same-device L4 baseline (M3 Max MPS ref: `58.80%`) |
| `Qwen/Qwen3-0.6B` + `tinylora-step10` (26 B) | **60.40%** | `+0.20 pts` | `0.002388` (PASS) | `false` (`z=0.135`) | Unconstrained MPS GRPO (`kl_beta=0.0`) |
| `Qwen/Qwen3-0.6B` + `tinylora-step30` (26 B) | **61.00%** | `+0.80 pts` | `0.016871` (FAIL) | `false` (`z=0.441`) | Unconstrained drift past step 10 |
| `Qwen/Qwen3-0.6B` + `tinylora-kl01-cos-step40` (26 B) | **60.40%** | `+0.20 pts` | `0.001322` (PASS) | `false` (`z=0.156`) | PR-020: L4 GRPO, `kl_beta=0.1`, cosine LR |
| `Qwen/Qwen3-0.6B` + `tinylora-kl01-cos-final` (26 B) | **60.00%** | `-0.20 pts` | `0.001311` (PASS) | `false` (`z=-0.152`) | PR-020: step 47 at 150-min cap |
| `Qwen/Qwen3-1.7B` (base) | **75.20%** | — | — | — | Colab L4 baseline (`300.6 s`) |

## Local Development & Verification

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
- [`docs/ROADMAP.md`](docs/ROADMAP.md) — Milestone status, ground-truth audit, and the open PR queue (`PR-042` onward).
- [`docs/fleet/TRAINING_RESULTS.md`](docs/fleet/TRAINING_RESULTS.md) — Every GPU run in order: the compounding run and the ×32 test read (§11), the drift frontier and the `8B` teacher (§10), the corrected scores and experiment arms (§9), and the earlier `text2sql`, multi-round and GSM8K runs.
- [`docs/specs/ADR/ADR-0011-per-round-drift-budget.md`](docs/specs/ADR/ADR-0011-per-round-drift-budget.md) — The per-round drift policy, the measured-TV cap and the ×32 budget (Amendment 1), with its outcome.
- [`docs/fleet/COLAB_RUNBOOK.md`](docs/fleet/COLAB_RUNBOOK.md) — The unattended Colab queues, their order and their pre-registered decision rules.
- [`docs/fleet/JEV_CALIBRATION.md`](docs/fleet/JEV_CALIBRATION.md) — The audit of the `text2sql` reference answers and the Jev calibration behind `text2sql_heldout`.
- [`docs/fleet/LINUX_COLAB_SMOKE_LOG.md`](docs/fleet/LINUX_COLAB_SMOKE_LOG.md) — Prebuilt `v0.5.0` Linux `x86_64` Rust binary verification (`durer-commitd`, `durer-cli`) and `6.6.159+` container Landlock readout.
- [`docs/fleet/TASK_ONBOARDING.md`](docs/fleet/TASK_ONBOARDING.md) — Team task JSONL & verifier onboarding guide (`D1`).
- [`docs/specs/`](docs/specs/README.md) — Machine-parseable `PRD-001`, `SDD-001`, `TSD-001`, `TSD-002`, `BDD-001`, `BDD-002`, and `ADR-0001` onward, enforcing single-direction `REQ -> CTR -> TST` traceability across tests.
- [`SECURITY.md`](SECURITY.md) — Four-ring threat model and non-negotiable invariants.
- [`CHANGELOG.md`](CHANGELOG.md) — Release history.
