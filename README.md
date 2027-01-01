<p align="center">
  <img src="https://raw.githubusercontent.com/david-engelmann/durer/main/docs/assets/durer-banner.jpg" alt="Durer: Proof-Carrying Recursive Self-Improvement, Rust Ring-0 Control Plane, 4-Kernel Lean 4.36" width="100%"/>
</p>

<h1 align="center">Durer (<code>durer</code>)</h1>

<p align="center">
  <strong>Closed-loop, proof-carrying reinforcement learning that compounds small open-weight models inside a four-ring Rust control plane.</strong>
</p>

<p align="center">
  <a href="https://github.com/david-engelmann/durer/actions/workflows/ci.yml"><img src="https://github.com/david-engelmann/durer/actions/workflows/ci.yml/badge.svg" alt="CI"/></a>
  <a href="https://github.com/david-engelmann/durer/actions/workflows/lean.yml"><img src="https://github.com/david-engelmann/durer/actions/workflows/lean.yml/badge.svg" alt="Lean 4.36.0 4-Kernel Replay"/></a>
  <a href="https://durer.online/"><img src="https://img.shields.io/badge/Live_Site-durer.online-34d399.svg" alt="Live Interactive Site"/></a>
  <a href="https://crates.io/crates/durer"><img src="https://img.shields.io/crates/v/durer.svg" alt="crates.io"/></a>
  <a href="https://pypi.org/project/durer/"><img src="https://img.shields.io/pypi/v/durer.svg" alt="PyPI"/></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="License: MIT"/></a>
</p>

<p align="center">
  <a href="https://durer.online/"><strong>durer.online</strong></a> &middot;
  <a href="https://durer.online/benchmarks">Benchmarks</a> &middot;
  <a href="https://durer.online/simulator">Certificate Inspector</a> &middot;
  <a href="https://durer.online/rings">Four-Ring Explorer</a>
</p>

---

## Interactive Showcase &amp; Verified Telemetry

<a href="https://durer.online/">
  <img src="https://raw.githubusercontent.com/david-engelmann/durer/main/docs/assets/money-shot-hero.png" alt="Durer live flagship hero showing Qwen3-8B strict tpl1-v2 promoted at +76.2 pp and 2,747 pts/TV inside the 0.068 TV cap" width="100%"/>
</a>

<a href="https://durer.online/benchmarks">
  <img src="https://raw.githubusercontent.com/david-engelmann/durer/main/docs/assets/money-shot-dashboard.png" alt="Durer Compounding and Scale Dashboard showing verified runs, measured TV vs. Pinsker bounds, and paired test reads" width="100%"/>
</a>

<p align="center">
  <a href="https://durer.online/simulator">
    <img src="https://raw.githubusercontent.com/david-engelmann/durer/main/docs/assets/money-shot-certificate.png" alt="Durer Lean 4.36.0 Certificate Inspector and 4-kernel replay matrix" width="49%"/>
  </a>
  <a href="https://durer.online/rings">
    <img src="https://raw.githubusercontent.com/david-engelmann/durer/main/docs/assets/money-shot-rings.png" alt="Durer Four-Ring Control Plane and Ecosystem Explorer" width="49%"/>
  </a>
</p>

<p align="center"><em>Zero-CDN live showcase at <a href="https://durer.online/">durer.online</a> &mdash; interactive benchmarks, <code>MultiRoundEnvelope</code> proof simulator, and Rings 0&ndash;3 architecture explorer.</em></p>

---

## Why Durer?

**RL training is untrusted code &mdash; nothing ships until it passes the gate.**

| Pillar | What It Guarantees |
| :--- | :--- |
| **Proof-Carrying Promotion** | Candidates ship only with a passing `certificate.json` (`envelope_pass: true`), kernel-compiled `Lean 4.36.0` `Solution.lean` (replayed across 4 kernels in CI), and dual-witness Ed25519 Merkle `.receipt.sig` signed by a separate Ring-0 Rust daemon. |
| **Measured-TV Drift Control** | Replaces overly loose Pinsker KL limits (`8×–15×` slack) with direct total-variation (TV) measurement on 256–512 fixed base-generated anchors, bounding multi-round drift by the triangle inequality (`ADR-0011` Amendment 1). |
| **Four-Ring Privilege Separation** | Isolates Ed25519 keys (`Ring 0`, `UID 10000`), statistical/Lean gates (`Ring 1`, `UID 10010`), PyTorch/`vLLM` (`Ring 2`, `UID 10020/10021`), and ephemeral `bwrap` + Landlock + `seccomp-bpf` micro-harnesses (`Ring 3`, `UID 10030+`). |
| **Closed-Loop Compounding** | Crash-safe `ledger.jsonl` rounds with single-use SHA-256 test slices, anytime-valid martingale `e`-values (anti-piggybacking reset per promotion), exact sign-test retention (`gsm8k`, `code_pytest`), and transactional `vLLM` hot-swap (`809 ms` live on L4). |

---

## Headline Verified Results

Executive summary of the **41 live runs** on Apple M3 Max (`MPS`) and Google Colab (`NVIDIA L4` &amp; `A100-SXM4-80GB`). Full synthesis: [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md) &middot; Raw campaign logs: [`docs/fleet/TRAINING_RESULTS.md`](docs/fleet/TRAINING_RESULTS.md) &middot; Public leaderboard: [`trialproof.dev`](https://trialproof.dev/).

| Model | Run / Task | Base &rarr; Cand | Key Metrics | Outcome |
| :--- | :--- | :---: | :--- | :--- |
| **`Qwen3-8B`** | Strict `tpl1-v2` (`tpl1_novel_dsl_v2`, `test n=500`) | **`15.40% → 91.60%`** | `+76.20 pp`, `381/0`, `z=39.97`, `TV=0.027737` (`11.29×` < Pinsker), **`2,747.3 pts/TV`** | **`promote: true`** |
| **`Qwen3-8B`** | `open-v1` `klguard`† (`tpl1_novel_dsl`, `test n=500`) | **`22.60% → 99.80%`** | `+77.20 pp`, `386/0`, `TV=0.0322`, **`2,398.2 pts/TV`** | **`promote: true`** |
| **`gemma-4-12B-it`** | `open-v1` `klguard` (`tpl1_novel_dsl`, `test n=500`) | **`49.60% → 100.00%`** | `+50.40 pp`, `252/0`, `TV=0.0344`, **`1,465.8 pts/TV`** | **`promote: true`** |
| **`gpt-oss-20b`** | Harmony `mxfp4` `lr=4e-4` (`tpl1_novel_dsl`, `test n=500`) | **`4.20% → 53.40%`** | `+49.20 pp`, `250/4`, `KL=0.0497`, `TV=0.0626`, **`786.4 pts/TV`** | **`promote: true`** |
| **`Qwen3-1.7B`** | Sealed `text2sql` final exam (`n=2,330`)‡ | **`59.14% → 64.55%`** | `+5.41 pp`, `242/116`, `z=6.72`, `TV=0.0483` (`8.0×` < Pinsker), `71.6%` of 8B gap closed | Promoted‡ |
| **`Qwen3-1.7B`** | `SDPO` vs `CISPO` (`text2sql_heldout` `dev n=2,000`) | **`60.05% → 64.30%`** | `SDPO +4.25 pp` (`z=4.82`, `110.85 pts/TV`) vs `CISPO 60.55%` (`+0.50 pp`) | **`promote: true`** |
| **`Qwen3-0.6B`** | 4-round compounding (`text2sql_heldout` `dev n=2,000`) | **`43.2% → 59.8%`** | Greedy R4 `59.75%`, 8-vote R3 `59.70%`, `469/188` (`z=11.0`) across 3 promoted s0 slices | **3/3 s0 promoted** |
| **`Qwen3-0.6B`** | `r4_rescue` (`PR-055`, negative result) | `57.95% → 58.20%` (s1) | `-0.53 pp` vs `r4_hot` (`z=-1.04`), **`TV=0.0719 > 0.068` cap** | **Vetoed cleanly** |

<p><sub>
  † Ran <code>14:53–15:18 UTC</code> Dec 28 under pre-<code>3693d6b</code> <code>tpl1-legacy-v1</code>; the other 7 <code>open-v1</code> runs used <code>tpl1-strict-v2</code>, and the strict <code>tpl1-v2</code> re-run is row 1 above.<br/>
  ‡ Honest disclosures: throughput (<code>158.6 tok/s @ batch=64</code> vs untrained <code>Qwen3-8B</code> <code>85.2 tok/s @ batch=32</code>) is not matched-batch; this pre-fix Dec 22 archive had <code>measured_spectral_bound=0.4180 &gt; 0.05</code> default <code>eta_spectral_max</code> (<code>spectral_pass: false</code>, <code>envelope_pass: false</code>, not Lean-certified).
</sub></p>

<details>
<summary><strong>Expand compounding, drift-vs-cap, and paired test-read figures</strong></summary>

<br/>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/david-engelmann/durer/main/docs/assets/compounding-dev-accuracy-dark.png"/>
  <img src="https://raw.githubusercontent.com/david-engelmann/durer/main/docs/assets/compounding-dev-accuracy-light.png" alt="Dev accuracy of Qwen3-0.6B from 43.2% to 59.8% across four rounds and Qwen3-1.7B from 60.8% to 66.4% in one blaze round, against untrained Qwen3-8B at 67.4%" width="100%"/>
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/david-engelmann/durer/main/docs/assets/drift-vs-cap-dark.png"/>
  <img src="https://raw.githubusercontent.com/david-engelmann/durer/main/docs/assets/drift-vs-cap-light.png" alt="Total-variation drift from base after each promoted round on 512 fixed anchors, peaking at 0.074 against the Lean-checked 0.205 cap" width="100%"/>
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/david-engelmann/durer/main/docs/assets/paired-test-reads-dark.png"/>
  <img src="https://raw.githubusercontent.com/david-engelmann/durer/main/docs/assets/paired-test-reads-light.png" alt="Six fresh 1,750-row test slices showing 971 rows won and 367 lost (pooled z = 16.5)" width="100%"/>
</picture>

</details>

---

## How a Gated Round Works &amp; Four-Ring Isolation

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/david-engelmann/durer/main/docs/assets/gated-round-dark.png"/>
  <img src="https://raw.githubusercontent.com/david-engelmann/durer/main/docs/assets/gated-round-light.png" alt="Eight crash-safe stages in one gated round of durer loop" width="100%"/>
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/david-engelmann/durer/main/docs/assets/four-rings-dark.png"/>
  <img src="https://raw.githubusercontent.com/david-engelmann/durer/main/docs/assets/four-rings-light.png" alt="Durer four-ring zero-trust architecture and edge rail" width="100%"/>
</picture>

| Ring | Component | Isolation &amp; Authority |
| :--- | :--- | :--- |
| **Ring 0** | `durer-commitd`, `Challenge.lean` | `UID 10000`, mode `0600` Ed25519 keys, kernel `SO_PEERCRED`, RFC-6962 `BLAKE3` Merkle ledger, transactional `vLLM` `/pause?mode=keep` &rarr; load / rollback &rarr; `/resume`. |
| **Ring 1** | Gate, retention, Lean `4.36.0` | Networkless (`UID 10010`), read-only specs. Drift precheck runs before opening test slices; `LeanParanoid` / `MechEval` witness signers. |
| **Ring 2** | `durer/train` &amp; `vLLM` | `UID 10020/10021`. Trainer emits unsigned weights; `vLLM` refuses any LoRA without a valid Ring-0 `.receipt.sig`. |
| **Ring 3** | `durer-sandbox` (`GSME` / `Self-HPO`) | Ephemeral (`UID 10030+`), `bwrap` + Landlock ABI &ge; 4 + allowlist `seccomp-bpf` (no `--best-effort`), or `kata-fc` on Kubernetes. |
| **Edge** | `durer serve` | Loopback-only (`127.0.0.1`), strict `Origin` check, MCP Streamable HTTP / OpenAI proxy pinned to committed `weight_version`. |

---

## 60-Second Quickstart

```bash
# 1. Install Python trainer + Rust Ring-0 daemons
pip install "durer[train]"
cargo install durer-commitd durer-sandbox

# 2. Size your paired test set before spending GPU time
python -m durer.train.power --p0 0.60 --n 500

# 3. Run the gated loop offline, then execute a smoke run
durer loop --config configs/loop_smoke.yaml --dry-run
durer loop --config configs/loop_smoke.yaml --resume

# 4. Verify a Lean certificate & package a promoted adapter
durer verify-certificate --metrics certificate_metrics.json --solution Solution.lean --adapter-dir ./adapter
durer package-adapter --adapter-dir ./adapter --evidence-dir ./evidence --name my-adapter --out ./serving_bundle
```

For source installs (`uv`), Docker Compose, Kubernetes, and unattended Colab GPU queues, see [`docs/GETTING_STARTED.md`](docs/GETTING_STARTED.md).

---

## Documentation &amp; Runnable Examples

| Resource | Description |
| :--- | :--- |
| [`docs/GETTING_STARTED.md`](docs/GETTING_STARTED.md) | 5-minute walkthrough: install, power sizing, dry-run, Colab GPU, certificate checks, serving, Docker/k8s. |
| [`docs/HOW_IT_WORKS.md`](docs/HOW_IT_WORKS.md) | Why small-model RL collapses, 8-stage loop, Four-Ring isolation, measured TV vs. Pinsker, `e`-values, Lean proofs. |
| [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md) | Scannable executive synthesis of all **41 live runs** (incl. `standard-v1` 23/23 &amp; `open-v1` 8/8). |
| [`examples/`](examples/README.md) | 3 offline runnable examples: power + dry-run, `TPL-1 v2` strict grading, certificate &amp; interop audit. |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) &middot; [`docs/ABI_V1.md`](docs/ABI_V1.md) | Sequence/state diagrams, timescales `τ₁–τ₅`, and frozen `v1.0` cryptographic wire formats. |
| [`docs/specs/`](docs/specs/README.md) | `PRD-001`, `SDD-001`, `TSD-001..002`, `BDD-001..002`, `ADR-0001..0011`. |
| [`docs/fleet/TRAINING_RESULTS.md`](docs/fleet/TRAINING_RESULTS.md) | Complete verbatim campaign ledgers, §9 grader audit, and §§18–21 raw tables. |
| [`docs/fleet/COLAB_RUNBOOK.md`](docs/fleet/COLAB_RUNBOOK.md) &middot; [`docs/fleet/TASK_ONBOARDING.md`](docs/fleet/TASK_ONBOARDING.md) | Unattended GPU queues, custom verifiable task onboarding, and [`SECURITY.md`](SECURITY.md). |

---

## Honest Verification Status

| Capability | Verified State |
| :--- | :--- |
| **41 live GPU runs (`0.6B`–`26.4B`)** | **Verified on L4 / A100-80GB:** `standard-v1` **`23/23`** (`fail=0`), `open-v1` **`8/8`** (`6` promoted), `perfection_pack` strict `tpl1-v2` `Qwen3-8B` (`2,747.3 pts/TV`), `text2sql` compounding &amp; sealed 2,330-row final exam. |
| **15 Lean `4.36.0` modules (zero `sorry`)** | **Verified in CI:** `Challenge` and `MultiRoundEnvelope` replayed across `lean4_official`, `lean4lean`, `con-ron`, and `nanoda_bin` (3-axiom cap). |
| **Live `durer-commitd` + `vLLM` hot-swap** | **Verified live on GPU:** `vllm 0.35.0` on NVIDIA L4, **`809 ms`** `/pause?mode=keep` &rarr; LoRA load &rarr; `/resume` (`durer_06b_r3`, `status: verified`; 1,000 fault-injected cycles). |
| **`durer-sandbox` Landlock / `seccomp-bpf`** | **Verified live in CI:** Linux `7.0.0` (`landlock_abi=8`, `EACCES` canary, `seccomp-bpf`, `--best-effort` exit `2`). |
| **Certificate scope &amp; `Ministral-3-8B` v2** | Per-adapter `Solution.lean` certifies *measured* metrics and digests inside caps (not future unseen inputs). `ministral-3-8b-klguard-eu` stopped cleanly on missing `kernels==0.18.2`. |
| **Interface / CPU / wire format only** | `kata-fc` Kubernetes cluster, `verl` sparse-delta sync, SPIFFE network listener, PVG live adversary, and DAPO on GPU. |

---

## Canonical 5-Repo Ecosystem

Every repository works standalone and interoperates through frozen cryptographic contracts tested in [`tests/test_sister_repo_interop.py`](tests/test_sister_repo_interop.py):

| Repo | Version | Live Site | Role |
| :--- | :--- | :--- | :--- |
| [`hardground`](https://github.com/david-engelmann/hardground) | `v1.1.0` | [hardground.durer.online](https://hardground.durer.online/) | Pre-loop verifiable task bundles, 8-world SQL vacuity filtering, adversarial grader fuzzing, DSSE attestations |
| **`durer`** | `v1.0.0` | [durer.online](https://durer.online/) | Four-ring gated compounding RL, Rust Ring-0 Merkle commit daemon, Lean 4.36.0 measured-TV proofs |
| [`schlieren`](https://github.com/david-engelmann/schlieren) | `v0.5.1` | [schlieren.durer.online](https://schlieren.durer.online/) | Zero-copy weight diffs, factorized LoRA chain interference, TV vs. Pinsker optical cards |
| [`drypoint`](https://github.com/david-engelmann/drypoint) | `v0.4.0` | [drypoint.durer.online](https://drypoint.durer.online/) | Standalone Lean 4.36.0 theorem library (16 modules, 87 theorems) &amp; 5-kernel paranoid Rust verifier |
| [`trialproof`](https://github.com/david-engelmann/trialproof) | `suite-v1` (41 runs) | [trialproof.dev](https://trialproof.dev/) | Open-weight model malleability &amp; refinability benchmark across 23 CN/US/EU models (TPL-1 zero-contamination DSL) |

---

<p align="center">
  Named after Albrecht Durer &middot; MIT Licensed (<a href="LICENSE"><code>LICENSE</code></a>) &middot; Zero external CDNs &middot; <a href="CHANGELOG.md">Changelog</a>
</p>
