# Durer (`durer`) Engineering Roadmap & Atomic PR Queue

> **Contributors:** pick an unchecked `[ ]` item, keep every `REQ-*` / `CTR-*` / `TST-*` link in [`docs/specs/`](specs/README.md) valid, and run `make launch-check` before opening a pull request. The current state and the repository's invariants are in [`docs/FLEET_HANDOFF.md`](FLEET_HANDOFF.md).

## Milestone Overview (M1–M6)

| Phase | Milestone | Core Deliverables | Passing Evidence | Status |
| :--- | :--- | :--- | :--- | :--- |
| **Phase 1** | **M1: Ring-0 Control Plane & 4-Ring Isolation** | `durer`, `durer-commitd`, `durer-sandbox`, `verl_delta_sharded`, `DurerLoRAReceiptResolver`, Docker Compose & K8s (`kata-fc`), `docs/specs/` | [`fault_injection.rs`](../daemon/durer-commitd/tests/fault_injection.rs), [`security_gates.rs`](../daemon/durer-commitd/tests/security_gates.rs), [`confinement_policy.rs`](../daemon/durer-sandbox/tests/confinement_policy.rs), [`test_e2e_phase1_commit.py`](../tests/test_e2e_phase1_commit.py), [`test_isolation_manifests.py`](../tests/test_isolation_manifests.py) | **Integrated** *(tested against `mock_vllm.rs`; live GPU/Linux kernel smoke is `PR-003`)* |
| **Phase 2** | **M2: Lean 4.36.0 Static Gate & Prover Agent** | `ModularLipschitz`, `NullSpaceFP32`, `FastPathKL`, `Challenge`, `CoDeLoRA`, `MuonOGD`, `StiefelLanding`, `PVGStackelberg`, `MultiLayerLipschitz`, `TinyLoRASubspace`, `AnytimeEValue`, `OffPolicyMasking`, `MechanisticSafety`, `SleepConsolidation`, `MultiRoundEnvelope`, `durer.prover_agent`, `.github/workflows/lean.yml` | [`test_phase2_formal_gate.py`](../tests/test_phase2_formal_gate.py), [`test_certificate.py`](../tests/test_certificate.py), [`test_lean_env.py`](../tests/test_lean_env.py), [`test_v06_compounding.py`](../tests/test_v06_compounding.py), [`test_v07_scale_and_spec.py`](../tests/test_v07_scale_and_spec.py), [`test_v08_mech_safety.py`](../tests/test_v08_mech_safety.py), [`test_v09_formal_and_sleep.py`](../tests/test_v09_formal_and_sleep.py) | **Integrated (Mathlib v4.36.0 15 modules / 64 audited theorems)** *(zero `sorry`, `#print axioms` verified in `lean.yml` alongside per-candidate `Solution.lean` certs)* |
| **Phase 3** | **M3: Multi-Timescale Substrates & Manifolds** | PyTorch `TinyLoRAModel`, `MuonOGD`, Stiefel `ManifoldLoRA`, `CoDe-LoRA`, `EvoEditFP32SideBranch`, `durer/train/` + `CoDeLoRA.lean` / `MuonOGD.lean` / `StiefelLanding.lean` / `TinyLoRASubspace.lean` | [`test_manifold_torch.py`](../tests/test_manifold_torch.py), [`test_continual_torch.py`](../tests/test_continual_torch.py), [`test_train_pure.py`](../tests/test_train_pure.py), [`test_train_torch.py`](../tests/test_train_torch.py) | **Integrated PyTorch + Lean 4** *(superseded earlier NumPy prototypes removed in `v0.5.0`)* |
| **Phase 4** | **M4: Recursive Meta-Eval & White-Box Diff** | `audit_adapter_svd_concentration`, `audit_contrastive_logit_amplification`, `Ring1AdapterAuditor`, `PVGStackelberg.lean`, `MultiLayerLipschitz.lean` | [`test_mech_audit_torch.py`](../tests/test_mech_audit_torch.py), [`test_ring1_loop_wiring.py`](../tests/test_ring1_loop_wiring.py) | **Integrated PyTorch Auditor + Lean 4** |
| **Phase 5** | **M5: Native Control Plane & PyO3 Core (`v0.5.0`)** | `daemon/durer` (`stats`, `attestation`, `static_gate`, `splits`, `arch_registry`, `self_hpo`, `report`, `sync_core`, `rpc_client`, `loop_core`, `edge_protocol`, `tasks_eval`), `durer-edge`, `durer-cli`, `durer._native` (`maturin`) | [`e2e_core.rs`](../daemon/durer/tests/e2e_core.rs), [`edge_gateway.rs`](../daemon/durer-edge/tests/edge_gateway.rs), [`cli_integration.rs`](../daemon/durer-cli/tests/cli_integration.rs) | **Integrated Rust + `abi3` Wheels** |
| **Phase 6** | **M6: Ring-3 `Self-HPO` + `GSME`, Edge Rail & `durer loop`** | `AIDE85Bandit` / `GSMEArchive` / `SelfHPOController`, `durer-edge` (`MCP 2026-07-28`, `Origin 403`, OpenAI proxy, `SKILL.md`), `durer/tasks/`, `durer/loop/` | [`test_self_hpo.py`](../tests/test_self_hpo.py), [`test_edge_serve.py`](../tests/test_edge_serve.py), [`test_tasks.py`](../tests/test_tasks.py), [`test_text2sql.py`](../tests/test_text2sql.py), [`test_loop.py`](../tests/test_loop.py) | **Integrated Rust Core + Thin Python Loop/Edge** |

---

## Reality Check (Current Ground Truth)

- **Gate & Formal Verification (Option A Resolved)**: Statistical promotion gate (`durer/train/gate.py` measures anchor KL & max logit shift directly, enforces `min_n`, paired `z >= 2.0` and the KL budget, and records the exact McNemar `p`), Ring-0 Ed25519 adapter receipts (`ADR-0009`, `durer verify-receipt`), and pure-`mathlib v4.36.0` Lean certificates (`--certificate lean`) are all active. Every file in `formal_lean/DurerVerify/` has zero `sorry` and is checked in `.github/workflows/lean.yml` (`#print axioms` restricting to `propext`, `Quot.sound`, `Classical.choice`). Lean certifies the bounded rational safety envelope and core mathematical identities (geometric decay, FP32-vs-BF16 roundoff separation, lossless rejection sampling), not full neural-network weights.
- **Rust-First Control Plane (`v0.5.0`)**: Core control-plane math, stats, attestation, CAS receipt resolution, `LoopLedger`, split manifests, `Self-HPO` / `GSME`, Lean static auditing, HTML reporting, Edge MCP/Origin validation, and GSM8K normalization now live in pure Rust ([`daemon/durer/`](../daemon/durer/src/lib.rs)) and are exposed directly to Python via PyO3/Maturin `durer._native` ([`daemon/durer-py/`](../daemon/durer-py/src/lib.rs)); duplicated pure-Python/NumPy stubs (`durer/substrates/`, `durer/meta_learn/`, `durer/meta_eval/`, `durer/harness/`, `durer/sync_plugins/_blake3.py`) were retired in `v0.5.0` so PyTorch training and task verifiers stay focused in [`durer/train/`](../durer/train/), [`durer/tasks/`](../durer/tasks/), and [`durer/loop/`](../durer/loop/).
- **Serving weight sync**: `durer-commitd` transactional `/pause -> /v1/load_lora_adapter -> /rollback_weights -> /resume` and `DurerLoRAReceiptResolver` are tested against `mock_vllm.rs` and Python HTTP contract harnesses (`tests/test_vllm_contract.py`); live Linux `>= 6.7` + GPU `vLLM` execution (`scripts/smoke/linux_vllm_smoke.sh`) runs on a GPU host (`PR-003`).
- **Promoted Training Result (`L1` / `PR-021`)**: `Qwen/Qwen3-0.6B` with PEFT LoRA (`r=8`, `objective: rft`, `text2sql`) promoted on **3/3 seeds (`0, 1, 2`)** on Colab L4 (`n=1,000` test/seed): `+4.07 pts` mean (`0.536 -> 0.5767`, `135/13` wins/losses, Stouffer `z=10.21`, pooled `z=10.03`, `p=9.45e-27`), `all_kl_pass: true` (`0.002246–0.002626 <= 0.003362`), and per-seed `Solution.lean` certificates archived under [`docs/fleet/artifacts/d1_rft_kl_v2_qwen3_0_6b_text2sql_lora_r8/`](fleet/artifacts/d1_rft_kl_v2_qwen3_0_6b_text2sql_lora_r8/multiseed_summary.json) ([`TRAINING_RESULTS.md`](fleet/TRAINING_RESULTS.md)). **Corrected 2026-12-17:** on the 591 test rows that are neither vacuous nor wrongly referenced, the three seeds gained `+1.18`, `+0.68` and `+0.00` points (mean `+0.62`). On the clean `text2sql_heldout` pool the same recipe gains `+0.31` points over six 3,500-row slices ([`TRAINING_RESULTS.md`](fleet/TRAINING_RESULTS.md) §9). Earlier TinyLoRA GSM8K runs (`+0.80 pts` unconstrained / `+0.20 pts` KL-regularized) remain documented for comparison.
- **Compounding (`PR-047`, 2026-12-18):** at the hot schedule under `ADR-0011` Amendment 1, seed 0 promoted three rounds in a row (`+10.46`, `+3.83`, `+1.77` test points, each on a fresh 1,750-row slice) and seed 1 promoted two (`+10.40`, `+4.29`). Dev accuracy went from `0.432` to `0.5795` and `0.5765`; total TV from the base peaked at `0.074` against the `0.205` cap ([`TRAINING_RESULTS.md`](fleet/TRAINING_RESULTS.md) §11).
- **Not yet live (code audit, 2026-12-17; updated 2026-12-20)**: `v1.0.0` is untagged and unpublished, and the promoted adapter weights are not published anywhere. `Solution.lean` proves thresholds on measured numbers and does not enforce its logit-shift envelope. Only `Qwen3-0.6B` has promoted adapters; `1.7B` has been trained on dev only, and `8B` only evaluated. The `text2sql_heldout` test pool is spent (PR-079). `verl` sync is a wire format only, and `nanoda`/`lean4lean` are never run. See the [Carry-Over Audit](#carry-over-audit-promised-but-not-yet-live).

---

## Atomic PR Queue

- `[x]` **PR-001**: Phase 1 Ring-0 Rust workspace (`durer`, `durer-commitd`, `durer-sandbox`), Python sync plugins, Docker/K8s isolation, `docs/specs/`, and green GitHub CI.
- `[x]` **PR-002 (External Registry Ops)**: Published `v0.1.0` through `v0.5.0` via `release.yml` — [PyPI `durer`](https://pypi.org/project/durer/0.5.0/), crates.io [`durer`](https://crates.io/crates/durer), [`durer-commitd`](https://crates.io/crates/durer-commitd), [`durer-sandbox`](https://crates.io/crates/durer-sandbox), and the [GitHub release](https://github.com/david-engelmann/durer/releases/tag/v0.5.0). Both PyPI (`pypi` environment) and crates.io (`crates` environment, `rust-lang/crates-io-auth-action`) use zero-secret OIDC Trusted Publishing.
- `[~]` **PR-003 (Linux Hardware Smoke)**: Part A **verified live in CI** (2026-12-22, `49f6080`, `Rust Workspace (ubuntu-latest)`): `Linux 7.0.0-1021-aws x86_64` — `landlock_abi=8 min_required=4 canary=EACCES_OK`, live `durer-sandbox exec` with read-only binds + `seccomp-bpf`, and `--best-effort` rejected with exit code `2` (`LIVE_LINUX_RING0_CONFINEMENT_OK`). Part B (live GPU `vLLM` transactional `/pause -> load -> /resume` smoke via [`scripts/smoke/linux_vllm_smoke.sh`](../scripts/smoke/linux_vllm_smoke.sh)) is running in `campaign-launch` on Colab L4.
- `[x]` **PR-004**: `formal_lean/DurerVerify/{ModularLipschitz,NullSpaceFP32,FastPathKL}.lean`, `durer/prover_agent/{static_gate,lsp_mcp_loogle,pantograph_mcts}.py`, and 50-vector adversarial suite.
- `[x]` **PR-005**: `deploy/docker/Dockerfile.lean4` pinning `leanprover/lean4:v4.36.0` (`UID 10010`) + `ComparatorRunner` protocol.
- `[x]` **PR-006**: `LeanParanoidWitnessSigner` bridging formal gates to `durer-commitd` Ed25519 attestations.
- `[x]` **PR-007**: `TinyLoRAAdapter` / `SVFAdapter`, `EvoEditFP32Branch`, `ns5_polar`, `muon_ogd_step`, `stiefel_landing_step`.
- `[x]` **PR-008**: `PerceiverD2LHypernetwork` + `SRWMFastWeight` and `CoDeLoRAMemory` + `ArrowRouter` + `WISEShardStore`.
- `[x]` **PR-009**: `SOAPOptimizer` Kronecker-eigenbasis optimizer in `durer/meta_learn/manifold_optim.py`.
- `[x]` **PR-010**: `pvg_stackelberg.py` + `azr_stp_selfplay.py` (with 25% immutable human anchor floor).
- `[x]` **PR-011**: `meta_rewarding.py` + `mech_diff/auditor.py` + `MechEvalWitnessSigner` end-to-end dual-witness commit test.
- `[x]` **PR-012**: `gmt_hybrid.py` (`GL(r)` / `O(d_k)` / `S_{d_k}`) + `pylo_elo.py` (`BiMuon`, `PES`, `ELO`).
- `[x]` **PR-013**: `sleep_consolidate.py` (`SCoL` + `Cartridges` `ADR-0005` split) + `spec_coeval.py` (batch-32 shutoff).
- `[x]` **PR-014**: `micro_harness.py` (`EVOLVE-BLOCK`, `AIDE85Bandit`, `FailureMemoryGate`, `GSMEArchive` `2σ` & `2.5σ` gates).
- `[x]` **PR-015**: `edge_rail.py` (`MCP 2026-07-28` Streamable HTTP with `Origin 403`, OpenAI proxy, `export_portable_skill_md`).
- `[x]` **PR-016**: Local training environment (`pyproject.toml` `train`/`mlx` extras, macOS 14 `torch<2.15` marker + `constraints-macos14.txt`), IDE-walk test fix, `Qwen3-0.6B`/`1.7B` registry descriptors, and `formal_lean/` toolchain + `lake-manifest.json` pin.
- `[x]` **PR-017**: `durer/train/` (`TinyLoRAModel`, `eval_gsm8k`, `grpo` + `k3` KL & cosine LR, `gate`), 30-step M3 Max TinyLoRA GRPO run, and NVIDIA L4 Colab paired evaluations (`0.6B` `60.20% -> 61.00%`, `1.7B` `75.20%`, see [`docs/fleet/TRAINING_RESULTS.md`](fleet/TRAINING_RESULTS.md)).
- `[x]` **PR-018**: Route promoted `durer.train` adapters through `durer-commitd` Ed25519 receipts (`P0-05`, `ADR-0009`, `durer verify-receipt --adapter-dir`, `tests/test_adapter_receipts.py`).
- `[x]` **PR-019**: Resolved D3 Option A (`P0-06`, `P1-10`) — pure `mathlib v4.36.0` `formal_lean/DurerVerify/` with zero `sorry`, `SubprocessLeanTacticEnv`, per-candidate rational `Solution.lean` certificates, `scripts/ci/check_lean_axioms.py`, and `.github/workflows/lean.yml`.
- `[x]` **PR-020**: KL-regularized Colab L4 GRPO (`tinylora-kl01-cos`: `kl_beta=0.1`, cosine LR, 47 steps / 150-min cap) + KL-budget checkpoint selection (`select_checkpoint.py`) + same-device eval/gate. Held-out accuracy `60.40%` vs `60.20%` base (`z=0.156`), **no adapter promoted**.
- `[x]` **PR-021**: Promoted 3-seed PEFT `LoRA` (`r=8`, `objective: rft`, `lr=7e-6`, `kl_beta=2.0`, `select_kl_margin=0.85`, `Qwen/Qwen3-0.6B`) on executable `text2sql` via `configs/loop_text2sql_rft_0_6b_kl.yaml` (`d1_rft_kl_v2_qwen3_0_6b_text2sql_lora_r8`): `+4.07 pts` mean (`0.536 -> 0.5767`), `135` wins / `13` losses across `n=3,000` paired evaluations, Stouffer `z=10.21`, pooled `z=10.03`, `all_kl_pass: true`, `promote: true`, with per-seed `Solution.lean` certificates checked in CI (`docs/fleet/artifacts/d1_rft_kl_v2_qwen3_0_6b_text2sql_lora_r8/`).
- `[x]` **PR-022 (Wave A/B Hardening & Loop)**: Fixed `getrandom 0.4` + `ed25519-dalek 3.0` (`verify_strict`), cleared Dependabot PRs, removed broken `[lean]` PyPI extra, added macOS 14 `platform_version` torch cap (`<2.15`), stripped IDE paths from `Dockerfile.python` with CI image scan, hardened CI, eliminated `paired_z_score` `+inf` + enforced `min_n=30` + McNemar exact `p`, added pluggable `Task` protocol (`durer/tasks/` including executable SQLite `text2sql`) + `splits`/`power`/`multiseed`, measured anchor KL + max logit shift inside `gate.py`, and implemented `durer loop --all-seeds`.

---

## Product Roadmap (`v0.2.0` -> `v1.2.0`)

Version labels below are milestones. Only `v0.1.x`, `v0.4.0` and `v0.5.0` were tagged; `v1.0.0` is on `main` but untagged. Items marked *(planned)* are not in the code (audit item 10). The modules named in PR-004 to PR-015 were folded into Rust or retired in `v0.5.0`.

| Release | Theme | Concrete Deliverables & Exit Criteria |
| :--- | :--- | :--- |
| **`v0.2.0`** | **True End-to-End Closed Loop & Live Serving** | Real `durer serve` OpenAI/MCP proxy pinned to `durer-commitd` head; CLI-wired Ring-1 Ed25519 witness auditor + live `--lean-verify` promotion blocker; sandboxed `code_pytest` task, `durer tasks` / `eval` / `report` (HTML dashboard) / `init-task`. |
| **`v0.3.0`** | **PyTorch Manifold, Continual Memory & Multi-Round RSI** | PyTorch `MuonOGD` + Stiefel `ManifoldLoRA` optimizer inside `durer/train/`; PyTorch `CoDe-LoRA` + `EvoEdit` FP32 null-space side-branch; multi-round (`Round 1 -> 2 -> 3`) compounding GPU benchmark (`text2sql` + `code_pytest`, `gsm8k` retention) within `0.003362` KL budget. |
| **`v0.4.0`** | **Harness Co-Evolution, White-Box Auditing & Fast Rollouts** | Live `Self-HPO` + `GSME` H-step/P-step loop inside `durer loop`; white-box PyTorch candidate-vs-base SVD/contrastive-logit diff auditor in Ring 1; async `vLLM`/OpenAI rollout backend unlocking `Qwen3-1.7B`/`8B` multi-seed scaling. |
| **`v0.5.0`** | **Rust-First Overhaul, PyO3 `durer._native` & 10-Module Lean Suite** | Consolidated control plane into pure Rust (`daemon/durer`, `durer-edge`, `durer-cli`, PyO3/Maturin `durer._native`), retired duplicated Python/NumPy stubs, expanded `formal_lean/DurerVerify/` to 10 modules / 35 theorems, and built `manylinux2014` wheels + 4-binary release archives. |
| **`v0.6.0`** | **True Multi-Round Compounding (`Round 1 -> Round 5+`)** | Rust + Lean 4 `AnytimeEValue.lean` martingale e-value sequential gating (`FWER <= 0.01`), execution-grounded `AZR` frontier curriculum synthesis with `>= 25%` Rust-enforced human anchor floor (`ADR-0005`), and multi-round hybrid gating wired into `durer loop`. |
| **`v0.7.0`** | **Frontier Scale & Disaggregated Serving** | Live `verl` FSDP2 `delta_sharded` + `vLLM` `SparseNCCLWeightTransferEngine` (`/pause -> /update_weights -> /resume`), native `DurerLoRAReceiptResolver` plugin, bare-metal Linux `>= 6.7` + GPU hardware smoke (`PR-003`), and `τ₅` speculative draft co-evolution with batch-32 shutoff. |
| **`v0.8.0`** | **White-Box Mechanistic Safety & Adversarial Red-Teaming** | `BatchTopK` `Delta-Crosscoder` + 5-step bootstrapped `EAP-IG` circuit preservation (`>= 98%` CPR), reparameterization-invariant Fisher-Rao `IGS`, live Stackelberg PVG sneaky-prover red-teaming, and an open `MechEval` attestation format (interop with `schlieren` *(planned)*). |
| **`v0.9.0`** | **Deep Formal Verification & Sleep Consolidation** | `paraproof` Lake/Cargo integration *(planned)*, `FloatLib` Binary32 `float_decide` + `LeanCert` tactics *(planned)*, multi-kernel `--paranoid` replay of signed reports (`official` + `nanoda` + `lean4lean`; running the kernels in CI is PR-045), `Goedel-Prover-V2` + `Pantograph`/`Loogle`, and `τ₄` `SOAP` sleep consolidation + `ADR-0005` retrieval split. |
| **`v1.0.0`** | **Audited, Hardware-Verified Production Release** | Multi-model frontier compounding benchmarks (`Qwen3-8B`, `Qwen3.8-27B`, `Gemma 4 31B`) *(planned, PR-049)*, SLSA build-provenance attestations in `release.yml` (SLSA Level 3 / Cosign *(planned)*), Firecracker (`kata-fc`) K8s E2E verification *(planned, PR-003)*, and frozen `v1.0` UDS, `Task` and `durer._native` ABIs. |
| **`v1.0.x`** | **Launch Truth** | A truthful README (PR-042), the real `v1.0.0` tag and publish (PR-043), reference adapters anyone can verify (PR-044), real multi-kernel replay in CI (PR-045), and `PR-003`. |
| **`v1.1.0`** | **Compounding & RL on Steroids** | A multi-round drift policy and ≥ 3 consecutive promotions on ≥ 2 seeds (PR-047). Certificates with teeth (PR-046), a second task family (PR-048), and a `0.6B`/`1.7B`/`8B` size ladder (PR-049). Reward-hacking defense (PR-050–052) and a pinned `jev-1.16.0` client (PR-053). Tier-1 experiments: multi-world verification, frontier curriculum with dead-prompt rescue, big-teacher on-policy distillation, pass@k + execution voting, seed soups, and hindsight relabeling (PR-054–059). |
| **`v1.2.0`** | **Boundary-Pushing Experiments & Ecosystem Backends** | Jev dense rubric reward and diversity bonus, repair-diff credit, a task compiler, test-time RL, and train-what-you-ship quantized RL (PR-060–065). Moonshots: delta transplant, subnetwork-targeted rounds, a rank-1 specialist swarm, self-verification, and hypernetwork warm start (PR-066–070). Optional SkyRL (Tinker API) / verl backends, Ray Data evals, Ray Tune PBT, HF Hub / Ray Serve formats, and Ray-job packaging (PR-071–076). |

### Companion Repos (Shipped)

All three standalone, vendor-neutral sister repositories are shipped on GitHub with green CI, and their schemas/exporters were verified locally against `durer` (`cargo test --workspace --locked` passing on all three):

- **[`hardground`](https://github.com/david-engelmann/hardground) (`v1.0.0`)** — *(formerly planned as `mintmark`)* Pre-loop verifiable task bundle (`VTB v1`), leak-free split manifest, anti-hack grader fuzzer (`hardground audit-grader`), SQL vacuity-row filter, bundled SQLite multi-world grading, `eval_cone_blake3`, single-use `test_slices.json`, exact sign-test retention, quarantine, e-values, DSSE, and LSH. Load exports directly via `JsonlTask.from_hardground_export`.
- **[`schlieren`](https://github.com/david-engelmann/schlieren) (`v0.5.0`)** — Post-train white-box weight-diff (`safetensors` + `GGUF` v2/v3 geometry, SVD, Intruder Dimensions, `GMT-Hybrid` invariants), multi-round LoRA chain interference (`schlieren interference`), `Delta-Crosscoder`, `EAP-IG`, Fisher-Rao `IGS`, Linear CKA, interactive HTML5 Model/Trajectory Diff Cards (with TV vs. Pinsker KL chart), and native `durer-mech-eval-v1` + `DURER-COMMIT-V1` Ed25519 attestations.
- **[`drypoint`](https://github.com/david-engelmann/drypoint) (`v0.3.0`)** — *(formerly planned as `paraproof`)* Standalone Lean 4.36.0 proof-carrying ML theorem library (including `Drypoint.MultiRoundEnvelope` and `SafeMeasuredTVCommit`, zero `sorry`) and fail-closed Rust 5-kernel `--paranoid` verifier (`lean4_official`, `nanoda`, `lean4lean`, `con-leche`, `con-ron`) with Landlock ABI ≥4 enforcement and native `durer-lean-paranoid-v1` attestation interop.

### `v0.2.0` – `v1.0.0` Atomic PR Queue

- `[x]` **PR-023 (`v0.2.0` — Live Edge Serving Gateway)**: Live `EdgeASGIApp` upstream proxy (`vLLM` / LM Studio / OpenAI-compatible) + `durer-commitd` `weight_version` pinning + `durer.tasks`/`durer.status` MCP tools + `durer serve` (HTTP loopback server & MCP `stdio`) ([`test_edge_serve.py`](../tests/test_edge_serve.py)).
- `[x]` **PR-024 (`v0.2.0` — CLI Ring-1 Witnessing & Live Lean Gate)**: `Ring1AdapterAuditor` (`LeanParanoid` + `MechEval` Ed25519 witness provider inspecting `promotion.json`, `certificate_metrics.json`, `Solution.lean`, and finite/spectral-norm bounds on real weights) + `--lean-verify` promotion blocker in `durer loop` ([`test_ring1_loop_wiring.py`](../tests/test_ring1_loop_wiring.py)).
- `[x]` **PR-025 (`v0.2.0` — `code_pytest` Task, HTML Dashboard & CLI UX)**: Sandboxed Python coding task plugin (`code_pytest`, AST import allowlist + `-I` isolated subprocess timeout), self-contained SVG/HTML report (`durer report`), and `durer tasks` / `durer eval` / `durer init-task` ([`test_code_pytest_and_cli.py`](../tests/test_code_pytest_and_cli.py)).
- `[x]` **PR-026 (`v0.3.0` — PyTorch `MuonOGD` & Stiefel `ManifoldLoRA`)**: Real PyTorch primal-dual spectral-norm orthogonal gradient descent + retraction-free Stiefel landing optimizer integrated into `durer/train/grpo.py` ([`test_manifold_torch.py`](../tests/test_manifold_torch.py)).
- `[x]` **PR-027 (`v0.3.0` — PyTorch `CoDe-LoRA` & `EvoEdit` FP32 Side-Branch)**: Continual harmonic orthogonal adapter merge, wired into `durer loop` as `codelora_merge`, and an IEEE-754 FP32 null-space side branch, which is a library with unit tests that the loop does not call ([`test_continual_torch.py`](../tests/test_continual_torch.py)).
- `[x]` **PR-028 (`v0.3.0` — Cross-Task Retention Gate & Multi-Round GPU Run)**: Cross-task retention gate and `configs/loop_multiround_v03_0_6b.yaml` verified locally ([`test_retention_gate.py`](../tests/test_retention_gate.py)) and executed on Colab Pro+ (`NVIDIA A100-SXM4-40GB`): Round 1 promoted under `MuonOGD` + `rft` (`0.539 -> 0.572` `text2sql`, `z = 4.98`, `anchor_kl = 0.001614`, `0.325 -> 0.325` `code_pytest` retention pass, `round_01/Solution.lean`), while Round 2 (`0.572 -> 0.578`, `z = 1.50`) was cleanly rejected by the `2σ` gate prior to `CoDe-LoRA` merge ([`TRAINING_RESULTS.md`](fleet/TRAINING_RESULTS.md)).
- `[x]` **PR-029 (`v0.4.0` — Live `Self-HPO` + `GSME` Co-Evolution)**: Alternating H-step (`2σ` gated prompt/harness patch search, `AIDE85Bandit`, `FailureMemoryGate`, `GSMEArchive`) and geometric `round_lr_decay` wired into `durer loop` ([`test_self_hpo.py`](../tests/test_self_hpo.py)).
- `[x]` **PR-030 (`v0.4.0` — White-Box PyTorch Circuit & Logit Diff Auditor)**: Real candidate-vs-base SVD concentration, stable-rank, and top-K contrastive logit amplification auditing in `durer/train/mech_audit_torch.py` integrated with `Ring1AdapterAuditor` ([`test_mech_audit_torch.py`](../tests/test_mech_audit_torch.py)).
- `[x]` **PR-031 (`v0.4.0` — Async `vLLM`/OpenAI Rollout Engine)**: Concurrent `AsyncOpenAIRolloutClient` with retry/backoff wired into `durer/train/grpo.py` and `durer loop` ([`test_rollout_backend.py`](../tests/test_rollout_backend.py)).
- `[x]` **PR-032 (`v0.5.0` — Release Binaries & Signed Containers)**: Cross-compiled `durer-commitd` / `durer-sandbox` / `durer-edge` / `durer-cli` release binary tarballs and `ghcr.io` container publishing verified for `v0.5.0` (bare-metal Linux `>= 6.7` + GPU `vLLM` hardware smoke tracked in `PR-003`).
- `[x]` **PR-033 (`v0.6.0` — Anytime-Valid Martingale E-Values & Lean Formalization)**: Mixture-betting martingale e-value sequential gating (`paired_e_value`, `SequentialEProcess`, `durer-cli evalue`, PyO3 `_native`) + zero-`sorry` `formal_lean/DurerVerify/AnytimeEValue.lean` (`single_step_supermartingale`, `ville_markov_tail_bound`) checked in CI ([`test_v06_compounding.py`](../tests/test_v06_compounding.py)).
- `[x]` **PR-034 (`v0.6.0` — Execution-Grounded `AZR` Frontier Curriculum & Anti-MAD Floor)**: Rust `daemon/durer/src/curriculum.rs` enforcing `MIN_HUMAN_ANCHOR_FRACTION = 0.25` + offline execution-verified SQL & Python `AZR` (`deduction`/`abduction`/`induction`) synthesis in `durer/tasks/azr_synth.py` ([`test_v06_compounding.py`](../tests/test_v06_compounding.py)).
- `[x]` **PR-035 (`v0.6.0` — Multi-Round Hybrid Gate & Curriculum Loop Integration)**: Wired `gate.mode` (`z_score` / `anytime_evalue` / `hybrid`) and `curriculum.azr_enabled` into `durer/loop/runner.py`, added [`configs/loop_multiround_v06_0_6b.yaml`](../configs/loop_multiround_v06_0_6b.yaml), and verified 3-round dry-run compounding in [`test_v06_compounding.py`](../tests/test_v06_compounding.py).
- `[x]` **PR-036 (`v0.7.0` — Live `verl` FSDP2 `delta_sharded` + `vLLM` Sparse NCCL Sync)**: Packaged BLAKE3-sealed `SparseDeltaBundle` wire format in Rust (`daemon/durer/src/sync_core.rs`), `durer-cli sparse-diff`, transactional `commit_sparse_delta_to_commitd`, and `vllm.general_plugins` entrypoint (`pyproject.toml`, `register_durer_lora_resolver`) ([`test_v07_scale_and_spec.py`](../tests/test_v07_scale_and_spec.py); bare-metal Linux `>= 6.7` + CUDA hardware smoke remains tracked in `PR-003`).
- `[x]` **PR-037 (`v0.7.0` — `τ₅` Speculative Draft Co-Evolution & Off-Policy Masking)**: Rust `spec_governor.rs` (`evaluate_speculative_governor` batch-32 shutoff + `compute_off_policy_kl_mask` DAPO Clip-Higher IS weighting), zero-`sorry` `formal_lean/DurerVerify/OffPolicyMasking.lean`, and PyTorch `Eagle31DraftHead` TTT co-evolution in `durer/train/spec_coeval.py` ([`test_v07_scale_and_spec.py`](../tests/test_v07_scale_and_spec.py), [`test_spec_coeval_torch.py`](../tests/test_spec_coeval_torch.py)).
- `[x]` **PR-038 (`v0.8.0` — White-Box `Delta-Crosscoder`, `EAP-IG`, `IGS` & PVG Red-Teaming)**: Rust `daemon/durer/src/mech_safety.rs` (`compute_fisher_rao_igs`, `evaluate_eap_ig_circuit_preservation`, `rank_delta_crosscoder_latents`, `evaluate_pvg_redteam`, Ed25519 `durer-mech-eval-v1` external witness verification wired into `Ring1AdapterAuditor`), PyTorch `BatchTopK` `Delta-Crosscoder` + 5-step bootstrapped `EAP-IG` in `durer/train/mech_audit_torch.py`, and zero-`sorry` `formal_lean/DurerVerify/MechanisticSafety.lean` ([`test_v08_mech_safety.py`](../tests/test_v08_mech_safety.py), [`test_mech_safety_torch.py`](../tests/test_mech_safety_torch.py)).
- `[x]` **PR-039 (`v0.9.0` — `paraproof` Interop, Multi-Kernel Replay & `Goedel-Prover-V2` Hooks)**: Rust `evaluate_paranoid_replay` (`lean4_official`, `nanoda`, `lean4lean`) + signed `durer-lean-paranoid-v1` external attestations wired into `Ring1AdapterAuditor` & `durer-cli verify-paranoid`, `GoedelProverV2OpenAIBackend` (`</think>` stripping + compiler-error MCTS repair) with `Loogle` drift remapping, and `SleepConsolidation.lean` (`ADR-0005` + `SOAP` reset invariants) ([`test_v09_formal_and_sleep.py`](../tests/test_v09_formal_and_sleep.py)).
- `[x]` **PR-040 (`v0.9.0` — `τ₄` `SOAP` Sleep Consolidation & `ADR-0005` Retrieval Split)**: Rust `sleep_consolidation.rs` (`evaluate_sleep_trigger` at 60% null-space deflation / 200-step cycle, `route_memory_payload` barring episodic facts from parametric/Cartridge baking, `compute_ipo_preference_loss`), `durer-cli route-memory`, and PyTorch `SOAPOptimizer` + `run_prompt_pursuit_step` in `durer/train/sleep_torch.py` ([`test_v09_formal_and_sleep.py`](../tests/test_v09_formal_and_sleep.py), [`test_sleep_torch.py`](../tests/test_sleep_torch.py)).
- `[x]` **PR-041 (`v1.0.0` — Audited Production Release Readiness)**: Frozen `v1.0` ABI & schema contracts ([`docs/ABI_V1.md`](ABI_V1.md), [`abi_v1.rs`](../daemon/durer/tests/abi_v1.rs), [`test_v10_abi_freeze.py`](../tests/test_v10_abi_freeze.py)), SLSA build-provenance attestations (`actions/attest-build-provenance`) across wheels, Ring-0 archives, and GHCR containers in `.github/workflows/release.yml`, Kubernetes `kata-fc` + PSS isolation audits ([`test_isolation_manifests.py`](../tests/test_isolation_manifests.py)), end-to-end `durer loop` integration ([`test_v10_full_loop_wiring.py`](../tests/test_v10_full_loop_wiring.py)) verified on Colab L4 (`loop-v10-full`: Round 1 `+4.00 pts`, `e = 7.27e7`, `round_01/Solution.lean` in CI; [`TRAINING_RESULTS.md`](fleet/TRAINING_RESULTS.md)), and `1.0.0` workspace parity *(bare-metal Linux `>= 6.7` + CUDA hardware smoke remains tracked in `PR-003`; multi-GPU `8B/27B/31B` cluster sweeps await bare-metal GPU allocation)*.


---

## Road to Launch & `v1.x` (re-baselined 2026-12-17)

> **Mission (unchanged):** take small open-weight models and use gated, proof-carrying RL to make them dramatically better at one specific task. Everything below serves that. Jev and the Ray/Anyscale world are tools Durer uses where they make the loop stronger, not new directions.
>
> **Sources:** a code-level audit of this roadmap and the README (2026-12-17); the fact-checked Jev digest [`JEV_116_DIGEST.md`](fleet/JEV_116_DIGEST.md); the Ray/Anyscale compatibility survey [`RAY_ECOSYSTEM.md`](fleet/RAY_ECOSYSTEM.md). Third-party numbers are never exit criteria. Every gate is measured inside Durer.
>
> **Compute and spend:** GPU work runs on Colab per [`FLEET_HANDOFF.md`](FLEET_HANDOFF.md) §5. Anything that needs paid cloud (an Anyscale or other Ray cluster, the `8B` rung if Colab cannot hold it) or a paid API (Jev, PR-053) needs an approved budget first.

### Carry-Over Audit: Promised but Not Yet Live

Checked against the code on `main` (`a1adb95`), not against the docs.

| # | Item | Where it was promised | Actual state | Fix |
| :- | :--- | :--- | :--- | :--- |
| 1 | Multi-round compounding ("Round 1 -> Round 5+") | `v0.3.0`, `v0.6.0` | Round 1 promoted in all three multi-round runs; **Round 2 has never promoted.** Three structural causes, below. *Fixed 2026-12-18:* three consecutive promotions on seed 0, two on seed 1. | **PR-047** |
| 2 | Per-candidate Lean certificate | README Pillar III, `PR-019` | `Solution.lean` proves that four *measured* numbers sit under thresholds. `SafeWeightCommit` only requires `0 ≤ maxLogitShift`, so the `0.082` logit-shift envelope that the `0.003362` KL budget is derived from is never enforced: promoted seed 0 has `maxLogitShift = 13/8` against `epsLogitInfMax = 41/500`, and the proven bound from that shift is `1.32` nats. | **PR-042**, **PR-046** |
| 3 | `v1.0.0` release | `PR-041`, `FLEET_HANDOFF.md` | Latest tag is `v0.5.0`; PyPI and crates.io are at `0.5.0` | **PR-043** |
| 4 | Promoted adapters anyone can verify | Launch criteria L1 / L4 | The weights live only on a private Drive path (`/content/drive/MyDrive/durer-runs/…`). The repo archives `promotion.json`, `Solution.lean` and file digests, but no weights and no signed receipt files, so nobody outside can run `durer verify-receipt` on a real promoted adapter. | **PR-044** |
| 5 | `nanoda` / `lean4lean` replay | `v0.9.0`, README | Rust verifies signed per-kernel *reports*; CI never runs either kernel | **PR-045** |
| 6 | `Qwen3-8B` / `Qwen3.8-27B` / `Gemma 4 31B` runs | `v1.0.0` row | Only `Qwen/Qwen3-0.6B` has ever been trained. *Since 2026-12-18:* `1.7B` trained on dev at two schedules; `8B` evaluated and used as a teacher, never trained. | **PR-049** |
| 7 | Second promoted task family | Launch goal | Only `text2sql` has a promoted adapter | **PR-048** |
| 8 | Live `verl` FSDP2 `delta_sharded` sync | `v0.7.0`, README | Wire format + vLLM plugin entrypoint only; `verl` has never run | **PR-072** |
| 9 | `kata-fc` Ring 3 in Kubernetes | `v1.0.0` row | Manifest audits only | `PR-003` |
| 10 | Docs-only claims | `v0.8.0` – `v1.0.0` rows, README, `SDD-001` | Not in code: `paraproof` Lake/Cargo integration, `FloatLib` / `LeanCert` tactics (the lakefile requires only Mathlib), Cosign / "SLSA Level 3" (the workflow uses `attest-build-provenance`), a cross-node SPIFFE/mTLS listener (policy type only), a live sneaky prover for PVG (evaluator only), and the `mintmark` / `paraproof` repos. | **PR-042** |

**Why Round 2 never promoted (item 1).** These were the measured causes, in order of severity. All three are fixed: drift is budgeted per round (`ADR-0011`), each gate reads 1,750 to 3,500 rows, and dev has 2,000 rows.

1. **The KL budget is cumulative.** `measure_adapter_anchor_kl` compares the candidate against the *original* base model in every round. Round 1 spends 48–78% of the `0.003362`-nat budget (`0.0016`–`0.0026`). Round-2 candidates measured `0.0025`–`0.0029`, and checkpoint selection caps at 85% of the budget (`0.00286`). There is almost no room left after one round, so "Round 5+" is impossible by construction. PR-047 step 1 changes the policy.
2. **The test is underpowered.** The Round-2 effects seen (`+0.4`–`+0.6 pts`, 1.6–1.8% discordant) need **~3.6k–9.1k** paired items for 80% power (`durer.train.power.required_n`). Runs use `test_limit: 1000`.
3. **The dev pre-check is noise.** `dev_limit: 200` skipped Round 3 on a `0.590 → 0.585` move, which is well inside one standard error. Per-round LR decay (`0.55×`, `0.35×`) shrinks later rounds further.

### Track L — Launch Truth

- `[x]` **PR-042 (`v1.0.0` — Truthful README, before the tag)**: Relabel every claim in audit item 10 as "planned" in README and this roadmap, and items 5, 8 and 9 as "interop format; live run pending" until their PRs land. State exactly what `Solution.lean` proves today (audit item 2). *Exit:* every capability sentence in README maps to a passing test, a CI job or an archived artifact. Run `rescore-vacuous` first and publish the `text2sql` gain on the meaningful rows next to the original number (PR-052 finding). *Done 2026-12-17:* the README status section separates what has run from what is only an interface. The specs that named `FloatLib` and an mTLS listener now say these are planned. *Rescored 2026-12-17:* the README shows `+4.07 → +0.62` for the old runs. *Since 2026-12-19* it leads with the compounding result (PR-047).
- `[x]` **PR-043 (`v1.0.0` — Cut the Real Release)**: Tagged `v1.0.0` on 2026-12-22 and triggered `release.yml` (PyPI, crates.io, GHCR, tarballs, SLSA attestations, polished GitHub Release).
- `[~]` **PR-044 (`v1.0.x` — Publish Reference Adapters)**: Push the three promoted `text2sql` seed adapters to the HF Hub as PEFT folders, each with its receipt, `Solution.lean`, `promotion.json` and a model card. Re-run `loop_text2sql_rft_0_6b_kl.yaml` if the Drive copies are gone. *Exit:* a stranger can download one adapter, run `durer verify-receipt`, and reproduce the paired eval from the README. *Built 2026-12-17:* `durer package-adapter` makes the folder (adapter, evidence, model card) and verifies its receipt. It uploads nothing; the push needs the weights from Drive and the owner. *Re-aimed 2026-12-20:* the reference adapters are now the compounded hot-schedule adapters, after their final-exam read (PR-079), not the 2026-12-15 seeds, which gain only `+0.62` on clean rows.
- `[x]` **PR-045 (`v1.0.x` — Real Multi-Kernel Replay in CI)**: Added `paranoid-multi-kernel` job to [`.github/workflows/lean.yml`](../.github/workflows/lean.yml) building and caching pinned Lean `v4.36.0` `lean4lean` (`d0d21c1`), `con-ron` (`ec96f76`), `lean4export` (`26cd00e`), and `nanoda_bin` (`7aa17cf`) — matching [`drypoint`](https://github.com/david-engelmann/drypoint) — and replaying `DurerVerify.Challenge` and `DurerVerify.MultiRoundEnvelope`.
- `[x]` **PR-046 (`v1.1.0` — Certificates With Teeth)**: Added backward-compatible `MeasuredTVEnvelope` / `MeasuredTVCandidate` / `SafeMeasuredTVCommit` in [`Challenge.lean`](../formal_lean/DurerVerify/Challenge.lean) binding `perRoundTv`, `totalTv`, `roundsCompleted`, `nAnchors`, `adapterDigestBlake3`, and `evalConeBlake3` to `MultiRoundEnvelope.total_tv_le_measured_chain`, documented in [`ADR-0010`](specs/ADR/ADR-0010-certificates-with-teeth.md). Rust `generate_solution_lean` and `durer/loop/runner.py` emit `v2` measured-TV certificates when `per_round_tv_cap` is active, `durer verify-certificate` checks metrics/digests/cone/static-gate offline, and all archived `v1` certificates keep passing CI.
- `[~]` **PR-047 (`v1.1.0` — Compounding Proof, flagship)**: Get Round 2 and beyond promoted on merit. Steps, in order:
  *Rails built 2026-12-17 (steps 1–3): `gate.drift_policy: per_round`, `text2sql_heldout` with `test_slicing`, and [`configs/loop_text2sql_compound_0_6b.yaml`](../configs/loop_text2sql_compound_0_6b.yaml), run with `bash scripts/colab/run_job.sh loop-compound`. Tests: `tests/test_drift_policy.py`. The live Colab runs (2026-12-17 and 2026-12-18) and the Lean type-check of `MultiRoundEnvelope.lean` (`run_job.sh lean-multiround`) followed.*
  1. **Multi-round drift policy (decided 2026-12-17: re-anchor per round).**
     - Each round gets its own KL budget (`0.003362` nats), measured against its promoted parent instead of the original base.
     - Total drift from the original base is still measured directly every round and capped. The default cap is sized for five full-budget rounds: mean total-variation drift ≤ `0.205`.
     - A new `MultiRoundEnvelope.lean` proves the cap cannot be exceeded while every round is inside its budget: mean TV drift ≤ Σ_r √(KL_r / 2), by Pinsker plus the triangle inequality.
     - Every round must be measured on the same anchor contexts, generated once from the original base. The bound does not chain otherwise.
     - All rounds of a run share one train/dev/anchor partition. Re-splitting each round put 1,326 of Round 2's 2,000 dev rows in Round 1's train split.
     - Retention gates are unchanged, and they remain the real guard on lost capability. Record the policy as `ADR-0011`.
  2. **Power.** Carve a large held-out pool (target ≥ 30k rows; the upstream `text2sql` set turned out to have 52,534 usable rows, and the pool took 35,000) via the split manifest. Cut it into single-use slices, each sized by `required_n` for the effect it must detect. Raise `dev_limit` to ≥ 2k, or replace the dev pre-check with the sequential e-value.
  3. **Schedule.** Drop the fixed per-round LR decay. The compounding config trains every round at full LR, and KL-budgeted checkpoint selection against the parent decides how far each round moves. Add a dev-selected LR sweep only if Round-2 candidates fail the dev check.
  4. **Fresh signal each round:** PR-054, PR-055, PR-059.
  5. **Interference check:** PR-067's diagnostic, before assuming rounds overwrite each other.

  *Exit:* **≥ 3 consecutive promotions on ≥ 2 seeds**, retention passing, cumulative drift inside the declared cap. Until it is met on two seeds, public copy states how many seeds met it and claims no more.

  *Ran 2026-12-17 ([`TRAINING_RESULTS.md`](fleet/TRAINING_RESULTS.md) §9):* exit not met. Rounds 1 and 2 were rejected on both seeds (test `z` 0.6–1.2), so round 3 retrained from the base; it passed `z` on both seeds and retention on seed 0 only (`code_pytest` 14/40 → 11/40 on seed 1). All six reads were positive, mean `+0.31` points. `MultiRoundEnvelope.lean` type-checks. The multiseed verdict ignored the retention veto; fixed (`seed_vetoes`). The blocker is now how far a round may move: see PR-077.

  *Ran 2026-12-18 at the hot schedule ([`TRAINING_RESULTS.md`](fleet/TRAINING_RESULTS.md) §11): it compounds.* Seed 0 promoted three rounds in a row (`+10.46`, `+3.83`, `+1.77` test points, each on its own fresh slice). Seed 1 promoted rounds 1 and 3 (`+10.40`, `+4.29`); its round 2 gained `+3.77` but was vetoed by a retention false alarm (3 of 27 code problems, chance `1/8`; the test is now exact). All six reads positive, pooled `z = 16.5`; paired deltas add to `+16.1` and `+14.7`. Total TV from the base peaked at `0.074` against `0.205`. **Exit met on one seed of two.** The held-out pool is now spent, so the second seed's confirmation waits for the PR-079 protocol. Gains shrink per round (`+10.5`, `+3.8`, `+1.8` on seed 0): breaking that is step 4, tested by `campaign-scale`.
- `[ ]` **PR-048 (`v1.1.0` — Second Task Family)**: Promote an adapter on `code_pytest` or a real team task, ideally onboarded through PR-063, under the same 3-seed gate.
- `[~]` **PR-049 (`v1.1.0` — Small-Model Size Ladder)**: Run the same task on the registered `Qwen3-0.6B`, `1.7B` and `8B`, 3 seeds each, reporting gain per parameter and per nat of KL. This also gives the `8B` baseline PR-057 needs and the teacher PR-056 needs. `27B`/`31B` wait until compounding is proven. *Configs built 2026-12-17:* `configs/experiments/ladder_1_7b.yaml`, `ladder_8b.yaml`. *Measured 2026-12-17:* dev accuracy `0.432` (`0.6B`), `0.6075` (`1.7B`), `0.6735` (`8B`, eval only). The control recipe moves `1.7B` by `−0.05` to `−0.10` points (mean `−0.07`) at anchor KL `0.0005`–`0.0008`. `8B` training needs an A100. *Measured 2026-12-18:* at the ×32 schedule `1.7B` gains `+1.65` and `+0.15` dev points (pooled `z = 3.79`) at training anchor KL `0.0045`–`0.0056`, about 13 times less drift than `0.6B` under the same settings. *Measured 2026-12-21 (`campaign-scale`, complete):* `ladder_1_7b_hot` hit `0.6405` / `0.6380` (`+3.30` / `+3.05`, `z = 2.39` / `2.21`, `TV = 0.0195`, retention PASS both seeds); **`ladder_1_7b_blaze` (`4×` LR) hit `0.6635` / `0.6515` (`+5.60` / `+4.40`, `z = 4.06` / `3.16`, `+4.10` vs ×32 `z = 3.12`, `TV = 0.0456`, `9.2×` below Pinsker, retention PASS both seeds, `gsm8k −3.2 / −3.0` to monitor)** — closing ~85% of the gap to `8B` (`0.6735`) in one round. Next: compound `1.7B` past `0.6735` under PR-079.
- `[ ]` **PR-003** (existing): bare-metal Linux `>= 6.7` + GPU `vLLM` smoke, now also a live `kata-fc` Ring-3 run.

### Track H — Reward-Hacking Defense (so RL can be pushed hard)

The harder the RL, the more it hunts for shortcuts. The surfaces it can bend are task graders, Self-HPO harness patches and prover-authored Lean.

- `[x]` **PR-050 (`v1.1.0` — Static-Gate Gap Closure)**: Make `static_gate.rs` also reject `admit`, `partial def`, `@[implemented_by]`, `@[csimp]`, bodiless `opaque`, `set_option debug.skipKernelTC`, and macro redefinitions of `sorry`/`by`, with one negative canary each. Add `#![forbid(unsafe_code)]` to the crates that have no `unsafe` today (`durer`, `durer-edge`, `durer-cli`). *Built 2026-12-17.* All `opaque` declarations are rejected, not only bodiless ones. The scan also closed bypasses in the old gate: keywords not at the start of a line (`private axiom`), comment markers inside strings (`"--"`), and block comments.
- `[x]` **PR-051 (`v1.1.0` — Frozen Eval Cone)**: Add a BLAKE3 digest of each task's grader + split manifest + eval config to `promotion.json` and the receipt as an optional field. Reject any harness patch or generated batch that changes it. A deliberate grader change is a new cone version, and both arms are re-scored under it. *Built 2026-12-17* in `durer/tasks/eval_cone.py`: the cone also covers the test rows, a gate whose two arms have different cones cannot promote, and a half-finished eval refuses to resume under a new cone.
- `[~]` **PR-052 (`v1.1.0` — Grader Vacuity Probe)**: Run ≥ 20 seeded wrong answers per task through every grader. A grader or generated task that accepts one is vetoed. With `jev` enabled, a battery of atomic Nouls pre-screens harness patches and generated tasks (`grader_check_weakened`, `answer_leaked_in_prompt`, `task_trivially_satisfiable`, …), and the mutants confirm. *Deterministic part built 2026-12-17* in `durer/tasks/vacuity.py` (loop setting `vacuity_probe`); the Jev pre-screen is not built. **First finding:** 27% of executable `text2sql` rows, including 301 of the 1,000 test rows behind the published `+4.07 pts`, are passed by a query that ignores the question (`SELECT NULL WHERE 0`, `SELECT NULL`, `SELECT 0`, `SELECT 1`). `text2sql_heldout` drops them. `run_job.sh rescore-vacuous` re-scores the saved runs on CPU.

### Jev in Durer: Where It Makes the Loop Stronger

`jev-1.16.0` is a calibrated judgment engine that answers many typed questions in one request, cheaply: the whole PR-053 calibration cost about $0.60. Durer uses it where judgments are the bottleneck:

- **reward density** (PR-060)
- **strategy diversity** (PR-061)
- **turning failures into data** (PR-055, PR-059)
- **clean generated data** (PR-063)
- **routing among specialist adapters** (PR-068)
- **reward-hack screening** (PR-052)

Rules:

- **Never the promotion decision.** The gate stays on the held-out executable eval, because the policy being trained can learn to steer any judge.
- **Optional.** Behind the `jev` feature, default off. Task data leaves the machine when it is on.
- **Pinned.** `jev-1.16.0` exactly. `jev-latest` still points to `1.14.0`.
- **Question hygiene.** Descriptive option names and one condition per Noul. An option-order permutation check for any Choice that feeds a decision is planned, not built.
- **Math stays in Rust.** Arithmetic, counts and statistics are never asked of Jev.

- `[x]` **PR-053 (`v1.1.0` — Jev Client + Calibration)**: Build a Rust `PinnedJevClient` with:
  - zstd above 2 KiB, 429/529 backoff, a rate limiter, and `resp.model` checks
  - a BLAKE3 request→response cache, which doubles as the replay record in the loop ledger
  - exact Clopper–Pearson / Learn-then-Test threshold calibration in `stats.rs` (shared with PR-046)

  *Built 2026-12-17:* `durer-edge/src/jev.rs` behind the `jev` feature (off by default), with a hard cap on live calls, and `durer-cli jev-ask` for JSONL batches. It compresses with gzip instead of zstd, which the API also accepts and which needs no C library. `stats.rs` has `clopper_pearson_upper` and `calibrate_accept_threshold`. *Calibrated 2026-12-17* ([`JEV_CALIBRATION.md`](fleet/JEV_CALIBRATION.md), about $0.60 in total): 15% of the usable upstream rows have a wrong or unusable reference answer, including 108 of the 699 non-vacuous test rows behind the published result. `text2sql_heldout` now drops them through a frozen list. Failure labels are reliable (PR-055), judging without a reference is not (PR-059, PR-064), and throughput is no obstacle (150 requests per second). PR-061 was not measured.

  The plan was: generate a labeled `text2sql` rollout sample (none is archived today) and run the question sets for PR-052, PR-055, PR-059, PR-060 and PR-061 over it. *Exit:* `docs/fleet/JEV_CALIBRATION.md` with, per question set, agreement against executable ground truth or hand labels, cost, latency, and sustained throughput under the org rate limit. PR-060 and PR-061 are only viable if that throughput keeps up with training.

### Experiments — RL on Steroids for Small Models

Each item is a falsifiable bet against the incumbent loop (`objective: rft` + KL anchor, which is what promoted; `grpo` is the alternative objective).

**Protocol for every experiment:**

- **Pre-register** the config and the success metric before running.
- **Iterate on dev only.** Each experiment gets one test read, on a fresh single-use slice of the PR-047 held-out pool. The compounding campaign (2026-12-18 and 19) used up that pool; PR-079 replaces it. Seventeen experiments on one reused 1,000-row test set would promote noise.
- **Report three numbers:** accuracy gain, anchor KL spent, and gain per nat. Durer's real objective is the most task gain inside a certified drift budget.
- **Ship or record.** It ships behind a config flag only if it beats the incumbent on the paired gate at equal compute. Otherwise it is written up as a negative result in `TRAINING_RESULTS.md`.
- **Big models are tools, with one licence rule.** Any model whose output becomes training data must be an Apache-2.0 open-weight model from the registry (`Qwen3-8B`, `Qwen3.8-27B`), per `ADR-0002`. Proprietary endpoints may write scaffolding code that a human reviews (PR-063), never training text.

**Tools (built 2026-12-17):** each arm is one file in [`configs/experiments/`](../configs/experiments/) that `extends` the flagship config. Arms run dev-only. `durer/train/arms.py` reports the paired difference, KL and gain per nat, and gives an arm its single test read. `test_slices.json` refuses a slice that was already read. Run order and decision rules: [`COLAB_RUNBOOK.md`](fleet/COLAB_RUNBOOK.md).

**Tier 1 — highest leverage, start now**

- `[x]` **PR-077 (Drift Frontier: how far may a round move?)**: Every arm on 2026-12-17 changed fewer than 2% of dev answers, and gain on clean rows has tracked the KL spent in every run: `+0.3` to `+0.6` points at `0.002` nats, `+1.0` at `0.0034`, `+4.6` at `0.079` ([`TRAINING_RESULTS.md`](fleet/TRAINING_RESULTS.md) §9). The `0.003362` budget is an empirical constant, not a measured harm.
  - *Run:* the control recipe at budgets ×4, ×16 and ×32 (`configs/experiments/drift_x{4,16,32}.yaml`), each with a schedule that can spend it, 2 seeds, dev only. Every adapter also gets the retention battery of PR-078.
  - *Output:* two curves against anchor KL: dev gain, and retention loss on `gsm8k` and `code_pytest`.
  - *Decision:* adopt the largest budget whose retention loss is not significant, as an amendment to `ADR-0011`, and rerun PR-047 and the Tier 1 arms on it. If retention falls as fast as dev rises, keep the budget and say so.
  - *Built 2026-12-17:* the three configs and the second Colab queue (`run_job.sh campaign-drift`).
  - *Ran 2026-12-18 ([`TRAINING_RESULTS.md`](fleet/TRAINING_RESULTS.md) §10):* dev gain over base `+0.68` (×4), `+2.08` (×16), **`+4.98` (×32, anchor KL `0.068`, `z = 8.0` against the control)**, and no measurable `gsm8k` loss at any budget. ×32's last checkpoint was still its best, so the frontier is not mapped. A weak KL penalty with a high LR bought the most per nat.
  - *Decided 2026-12-18 (`ADR-0011` Amendment 1):* train at the ×32 schedule (`0.107584` nats), if it passes its slice-6 read. Pinsker cannot bound total drift at that budget, so the formal bound moves to measured TV:
    - `gate.per_round_tv_cap` caps each round's mean TV from its parent;
    - the cap is checked before the round's test slice is read (`drift_precheck`);
    - `MultiRoundEnvelope.total_tv_le_measured_chain` then bounds total drift by the triangle inequality alone.
    Three rounds at `0.068` stay under `0.205`. Tests: `tests/test_drift_policy.py`.
  - *Queued 2026-12-18 (`run_job.sh campaign-push`):*
    - the one test read of ×32 on slice 6 against the base, and KL and TV drift of the ×32 adapters;
    - `drift_x64` (60 steps) and `drift_hot` (`lr = 8e-5`, `kl_beta = 0.05`, 60 steps), with retention;
    - `arms pick-schedule` applies the pre-registered rule, then PR-047 reruns: three rounds, two seeds, at the picked schedule (`configs/loop_text2sql_compound_{x32,x64,hot}.yaml`), on 1,750-row slices 14–19;
    - voting on ×32, and the ×32 schedule on `1.7B`.
  - *Done 2026-12-19 ([`TRAINING_RESULTS.md`](fleet/TRAINING_RESULTS.md) §11):* ×32 passed slice 6 (`+4.77`, `z = 11.05`, both seeds). Measured TV ran 7–8 times below the Pinsker bound (`drift_hot`: KL `0.253`, TV `0.0525`). `drift_x64` gained `+9.20` and `drift_hot` `+11.55` dev points over base; the rule picked hot, and PR-047 compounded at it. `MultiRoundEnvelope.total_tv_le_measured_chain` type-checks.
- `[x]` **PR-078 (Retention That Can Tell)**: `code_pytest` has 40 problems, so three flipped answers (7.5 points) veto a promotion, and a real 5-point loss would usually pass. Add `gsm8k` (500 test rows) and judge retention with a paired non-inferiority test instead of a raw drop.
  - *Built 2026-12-17:* `run_job.sh retention` measures both tasks for any adapter; the drift queue pairs each with the base.
  - *Found 2026-12-18:* the 40 `code_pytest` test rows hold 27 distinct problems. `compare_semver` appears three times, and it was then the only problem any adapter had lost, including the one that vetoed seed 1 round 3 on 2026-12-17.
  - *Done 2026-12-18:* `retention_decision` pairs rows by question (a repeat counts once) and vetoes a loss larger than `max_drop` only at paired `z ≤ −1.645`. `retention.tasks` takes several tasks; the flagship checks `gsm8k` (500) and `code_pytest`. Tests: `tests/test_retention_gate.py`.
  - *Fixed 2026-12-20:* the normal approximation vetoed 3 losses and no wins out of 27 problems (`z = −1.73`, exact chance `1/8`), which cost the compounding run a `+3.8`-point round. Significance is now an exact one-sided sign test at level `0.05`.
  - `[x]` *Done 2026-12-21, PR-078b (a code battery with power):* added [`durer/tasks/code_mbpp.py`](../durer/tasks/code_mbpp.py) (`code_mbpp`, 500 distinct MBPP test problems graded in the same AST-allowlisted `-I` sandbox as `code_pytest`) and made `scripts/colab/run_job.sh retention` accept `TASKS="gsm8k code_pytest code_mbpp"`. Tests: [`tests/test_code_mbpp.py`](../tests/test_code_mbpp.py).

- `[x]` **PR-079 (Test Rows That Last)**: Built 2026-12-21:
  - **Sealed final exam (`text2sql_final_exam`):** added `final_exam=True`, `skip_upstream_test=1000`, `sealed=True` in [`durer/tasks/text2sql.py`](../durer/tasks/text2sql.py) collecting only unread leftover clean rows after `text2sql_heldout`'s 35k pool and legacy `text2sql`'s first 1,000 test rows.
  - **Dev gates rounds, test certifies the run:** added `gate.round_eval_split: dev` in [`durer/loop/runner.py`](../durer/loop/runner.py) plus single end-of-run `final_test_cert` (claiming one slice per seed, or whole sealed exam once).
  - **External SQL exam (`text2sql_spider`):** added [`durer/tasks/spider.py`](../durer/tasks/spider.py) supporting both local Spider `.sqlite` directories (`DURER_SPIDER_DB_DIR`) and Hugging Face `richardr1126/spider-context-validation`. Tests: [`tests/test_pr079_test_rows.py`](../tests/test_pr079_test_rows.py).
- `[x]` **PR-080 (Drift-Targeted Stopping)**: Built 2026-12-21: `grpo.py` logs `round_tv`, `tv_vs_base`, `kl_vs_base` and supports `stop_on_tv_cap`; Rust `select_checkpoint_by_tv` (exported via `durer._native` and `select_checkpoint.py --tv-cap`) selects the latest checkpoint under `per_round_tv_cap`; `durer loop` accepts `gate.select_by: tv` and `gate.select_tv_margin`. Tests: [`tests/test_drift_policy.py`](../tests/test_drift_policy.py) and Rust `loop_core` tests.

- `[~]` **PR-054 (Multi-World Verification)**: Grade every SQL rollout on K = 8 randomized database instances generated from the task schema, in the style of distilled test suites (Zhong et al., 2020). Code tasks get auto-generated property tests.
  - *Why:* a single fixed DB lets accidentally-right queries pass, and gives a 0/1 reward.
  - *Change:* eval is strict (all worlds must match). Training reward is the fraction of worlds matched: used directly by `grpo`, and as a sample weight by `rft`.
  - *Bet:* fewer false passes (measured on PR-052 mutants) and a denser reward from one change. *Kill:* steps to promotion get worse.
  - *Built 2026-12-17:* `durer/tasks/sql_worlds.py`, on in `text2sql_heldout`. On 1,500 rows, every reference passes its own worlds, 1,279 rows get all 8, and broken queries that still pass fall from 55.1% to 7.7%. The weak spot is inner→left join (62% still pass; many are truly equivalent). Live arm: `configs/experiments/soft_reward.yaml`. Property tests for code tasks are not built. *Measured 2026-12-17:* `soft_reward` `−0.05` points against the control (`z = −0.32`).
- `[x]` **PR-055 (Frontier Curriculum + Dead-Prompt Rescue — Negative Result)**: Zero-signal groups are already filtered and resampled (`filter_zero_signal_groups`, `min_kept_groups`). *Measured 2026-12-21 (`campaign-scale`, complete):* `r4_rescue` (`0.5960` / `0.5820`) lost `−0.525` pts paired against plain `r4_hot` (`0.5910` / `0.5975`, `z = −1.04`, `besides_columns = 0.0`, `advance_to_test: false`), breached the `0.068` per-round TV cap (`tv_vs_parent = 0.0719` vs `0.0209`), and lost `6/40` `code_pytest` problems on `s0` (`−12.5` pts). **Decision: reject `rescue`; keep plain on-policy RFT.** This adds:
  - *Targeting:* track pass rate per prompt online and sample by `p(1−p)`. Have AZR synthesize variants of prompts near `p ≈ 0.5`.
  - *Rescue:* for prompts where every rollout fails, add one executor-verified teacher solution: a positive under `rft`, an importance-clipped off-policy group member under `grpo` (LUFFY-style).
  - *With `jev`:* each failed rollout is labeled with a fixed failure taxonomy (wrong table, join, filter, aggregation…), so generation targets the weakest skill.
  - *Bet:* ≥ 2× useful gradient per GPU-hour.
  - *Built 2026-12-17:* `durer/train/frontier.py` and `rescue_weight` (`rft` only, using the dataset's reference answer). Live arms: `frontier.yaml`, `rescue.yaml`. Not built: AZR variants near `p ≈ 0.5`, the `grpo` rescue, generation aimed at the weakest skill.
  - *Measured 2026-12-17:* Jev's failure labels are right on 480 of 480 planted mistakes. Of 95 real `0.6B` failures, a third are grouping or aggregation and a fifth are only about which columns to show. Aim generation at grouping first, if `frontier.yaml` wins. *Measured 2026-12-17:* `rescue` `+0.05` (`z = 0.27`), `frontier` `−0.15` (`z = −0.87`). Neither advances; rerun on top of PR-077's budget. *Measured 2026-12-21 (`campaign-scale`):* rejected (see status line above and `TRAINING_RESULTS.md` §12.1).
- `[~]` **PR-056 (Big-Teacher On-Policy Distillation × RL)**:
  - *Mechanics:* the small model samples; a larger same-tokenizer teacher (`Qwen3-8B`) scores the student's own tokens via vLLM log-probs or any Tinker-API sampler. Loss = RL term + `λ_t` · per-token reverse KL to the teacher, with `λ_t → 0` so the executable reward can carry the student past the teacher.
  - *Precedent:* on-policy distillation (GKD); Qwen3's small models were trained by strong-to-weak distillation.
  - *Bet:* 3–10× fewer steps to the same gated gain. *Kill:* not faster at equal FLOPs counting the teacher, or worse gain per nat.
  - *Built 2026-12-17:* `teacher_model`, `distill_lambda`, `distill_steps`, with the teacher loaded in-process. Live arm: `teacher.yaml`. vLLM or Tinker scoring is not built. *2026-12-17:* the `8B` teacher is 24 points ahead of the student on dev, so the bet has room. `teacher_l4.yaml` runs it on an L4 (`micro_batch: 1`) at the `drift_x16` budget, paired against `drift_x16`. *Measured 2026-12-18:* it fits on an L4 but loses: `−0.90` points against `drift_x16` (`z = −2.66`) at twice the training time. Reverse KL to the `8B` spends the drift budget by step 6–8. Retry only with the teacher term restricted to tokens of rewarded rollouts, or as offline rejection sampling from the `8B`.
- `[~]` **PR-057 (Pass@k Training + Execution-Voted Inference)**:
  - *Training:* optimize an unbiased pass@k objective so the policy keeps several working strategies instead of collapsing to one.
  - *Serving:* sample N, execute, cluster by result and return the majority, abstaining when there is none. This becomes a `durer-edge` voting mode for tasks with an executor at serving time.
  - *Headline target:* **`0.6B` + 8-way voting ≥ `Qwen3-8B` greedy** on held-out `text2sql`, reported with cost per query for both.
  - *Built 2026-12-17:* `pass_at_k` weighting and `evaluate_task(vote_n=)`. Live arm: `pass_at_k.yaml`. The `durer-edge` voting mode waits for the result. *Measured 2026-12-17:* the headline target fails: control + 8-way vote `0.447` against `8B` greedy `0.6735`. Voting adds `+1.0` to the control and `+0.3` to the base. `pass_at_k` trains to `−0.23` against the control. Do not build the voting mode until a trained model gains more from voting. *Measured 2026-12-18:* 8-way voting adds `+1.4` to the ×32 adapter (`0.4885 → 0.5025`). `campaign-scale` measures it on the three-round adapter.
- `[~]` **PR-058 (Seed Soups & Evolutionary Merging)**: Average the three promoted seed adapters (plain, TIES and DARE), then run CMA-ES over per-layer merge coefficients on dev, and gate on a fresh test slice. Needs the weights from PR-044.
  - *Bet:* a free gain and lower variance, since soups of fine-tuned runs tend to land in flatter regions.
  - *Cost:* evaluations only.
  - *Built 2026-12-17:* plain, TIES and DARE soups in `durer/train/merge.py` (`run_job.sh soup`). It soups seeds that share one partition, because one published seed's dev rows can be another seed's training rows. CMA-ES waits for a soup that works. *Measured 2026-12-17:* plain `+0.05`, DARE `+0.15` against one seed (`z ≤ 0.6`); TIES exceeds the KL budget. No gain to soup at this budget.
- `[ ]` **PR-059 (Hindsight Relabeling)**: A failed rollout that executes cleanly is a correct answer to *some* question.
  - *Mechanics:* an open-weight teacher writes that question; Jev Nouls check that it is natural and equivalent; the executor confirms. The pair joins the training pool, never the eval pool, and passes a near-duplicate check against eval rows.
  - *Calibration (PR-053):* a blind Jev score of 0.8 or more is right only 70% of the time, so it cannot be the only check. Also require the teacher's own SQL for the new question to return the same rows on every world.
  - *Bet:* turn a large share of failures into on-distribution positives, which matters most under `rft`, where failures are otherwise discarded.

**Tier 2 — strong bets**

- `[ ]` **PR-060 (Dense Rubric Reward via Jev)**: 10–30 atomic Nouls per rollout, all answered in one request. For SQL: right tables, joins, filter columns, aggregation, grouping.
  - *Mechanics:* each Noul becomes a reward dimension: a group-normalized advantage under `grpo`, a soft sample weight under `rft`. It is added to the executable reward and annealed to zero.
  - *Tripwire:* abort if the Jev reward climbs while dev accuracy stays flat, because that means the policy is steering the judge.
  - *Calibration (PR-053):* next to the reference, Jev agrees with the executor (AUC 0.989), so for SQL it repeats what PR-054 gives for free. Run `soft_reward.yaml` first, and try this on a task whose grader is only pass or fail.
  - *Bet:* faster early learning on sparse tasks.
- `[ ]` **PR-061 (Strategy-Diversity Bonus via Jev)**: Pairwise "same approach?" Nouls cluster each rollout group by strategy. Correct rollouts in rare clusters get a bonus. Pairs with PR-057.
  - *Bet:* delays entropy collapse and raises pass@k, leaving more room for later rounds.
- `[ ]` **PR-062 (Repair-Diff Credit Assignment)**: An open-weight teacher proposes a minimal repair of a failed rollout and the executor verifies it.
  - *Under `rft`:* the repaired attempt becomes a positive that stays close to the student's own distribution, unlike a from-scratch teacher answer.
  - *Under `grpo`:* only the tokens inside the repaired span get the negative advantage, instead of a sequence-level penalty smeared over every token.
  - *Bet:* sharper credit and less KL spent per point gained.
- `[ ]` **PR-063 (Task Compiler)**: `durer init-task --from-description "…" --examples ex.jsonl`. A coding agent behind any OpenAI-compatible endpoint writes the grader, data generator, PR-054 worlds and split manifest, for human review.
  - *Checks:* PR-052 must pass. Jev filters generated items for ambiguity, leakage and near-duplicates of eval rows.
  - *Goal:* a new team task goes from description to first gated round in an afternoon. *Ship when* three different tasks onboard with no hand-written grader code.
- `[ ]` **PR-064 (Test-Time RL on Team Traffic)**: Opt-in unlabeled queries from `durer-edge` logs are sampled N times. Execution-voted majorities become pseudo-labels (TTRL), and the model trains on them. Promotion still requires the labeled held-out gate.
  - *Bet:* continuous self-improvement from real usage. *Kill:* pseudo-label accuracy too low for the gate to ever pass. *Calibration (PR-053):* blind Jev labels alone are too weak (70% right); use the execution vote, with Jev as a second filter.
- `[ ]` **PR-065 (Train What You Ship)**: Run rollouts and training on the exact 4-bit / FP8 base the team deploys. Correct sampler/trainer mismatch with truncated importance sampling, extending the existing off-policy masking.
  - *Bet:* a larger gated gain on the deployed quantized model than training in `bf16` and quantizing afterwards.

**Tier 3 — moonshots**

- `[ ]` **PR-066 (RL Delta Transplant Across Base Versions)**: When the base model gets a point release, re-apply the promoted RL deltas (direct, then Procrustes-aligned per layer), gate them, and retrain only if the gate fails.
  - *Bet:* most RL gain survives same-family upgrades, because RL updates are sparse and low-rank.
- `[~]` **PR-067 (Round Interference → Subnetwork-Targeted Rounds)**: Diagnostic first: after Round 2 training, how much of Round 1's gain is lost, and how aligned are the two rounds' update subspaces? `MuonOGD` and CoDe-LoRA already aim at this, so measure before building.
  - *If interference is real:* constrain each round to a complementary mask or null-space (a progressive basis updated per round), with `r_t / r_0` feeding `evaluate_sleep_trigger`.
  - *Bet:* later rounds keep earlier gains at lower KL cost. *Kill:* the diagnostic shows no interference.
  - *Built 2026-12-17:* the diagnostic. Every `per_round` run writes `round_interference.json` from round 2 on. The targeted rounds wait for its result.
- `[ ]` **PR-068 (Rank-1 Specialist Swarm + Router)**: Build dozens of rank-1 LoRA or ReFT adapters, one per sub-skill, each a few KB. LoRA-without-regret results suggest rank-1 can suffice for RL.
  - *Routing:* at `durer-edge`, a Jev Choice + companion Noul (or a learned router) picks the adapter per request, with base-model fallback.
  - *Bet:* the swarm beats one adapter with the same total parameters.
- `[ ]` **PR-069 (Calibrated Self-Verification)**: RL with a Brier-score reward on a model-emitted "I'm right" token. Used for abstain/escalate at serving and for selection in PR-057.
  - *Kill:* calibration is no better than using Jev as an external verifier.
- `[ ]` **PR-070 (Hypernetwork Warm Start)**: A hypernetwork generates a starting adapter from the task description (text-to-LoRA), and RL begins from there. The NumPy `PerceiverD2LHypernetwork` prototype was retired in `v0.5.0`, so this is a PyTorch rebuild.
  - *Kill:* no reduction in steps to the first promotion.

### Ecosystem Compatibility (Ray / Anyscale world)

Durer speaks the formats and protocols people already use, and lets them drop the big open tools into its loop as optional backends behind a `[ray]` extra. The gate, certificate and receipt flow is unchanged whichever backend trains or evaluates.

- `[ ]` **PR-071 (Tinker-API Training Backend → SkyRL)**: A `tinker` backend so `durer loop` can train through any Tinker-compatible service: SkyRL on a local Ray cluster (Anyscale's documented GRPO path), or a hosted one. `durer/train` stays the default.
- `[ ]` **PR-072 (verl Backend, live)**: Run Durer's loop with `verl` as the trainer, the most-used RL framework on Ray. Run `delta_sharded` live with verl's checkpoint engine, and register it as a vLLM weight-transfer backend. This closes audit item 8.
- `[ ]` **PR-073 (Ray Data Eval Backend)**: `durer eval --backend ray-data` scores baseline and candidate on the same rows via `ray.data.llm.build_processor` with LoRA, and emits the JSONL the gate already reads. The existing eval path is enough for 10k pairs at `0.6B`; this backend is for the `8B` rung of PR-049 and beyond.
- `[ ]` **PR-074 (Population-Based Training via Ray Tune)**: PBT across seeds. Periodically copy the best run's adapter, perturb LR / KL β / rank, and continue, on the dev split only. Multi-seed becomes a population instead of three independent bets.
- `[ ]` **PR-075 (Formats & Serving Protocols)**: Promoted adapters are already PEFT folders. This adds:
  - an HF Hub push with a model card (`base_model`, gate stats, receipt digest), reusing PR-044
  - an object-storage layout that loads unchanged in vLLM and Ray Serve LLM multi-LoRA (`model="<base>:<adapter>"`, `s3://` / `gs://` paths), with the receipt beside the weights
  - optional MLflow / W&B logging of every gate decision
- `[ ]` **PR-076 (Run as a Ray Job)**: a container image + `runtime_env`, plus example KubeRay `RayJob` and Anyscale `job.yaml` files that run `durer loop` with `durer-commitd` as a sidecar where the platform allows it, or in-container where it does not.

### Suggested Sequencing

Re-baselined 2026-12-20, after compounding worked (PR-047, [`TRAINING_RESULTS.md`](fleet/TRAINING_RESULTS.md) §11). Done since 2026-12-17: PR-042, PR-050, PR-051, PR-053, PR-077, PR-078, the PR-047 rails and run, and first measurements for PR-049 and PR-054 to PR-058.

0. **Now, on Colab:** `campaign-scale`, dev rows only (the pool is spent):
   - 8-vote dev eval of the three-round adapter;
   - `1.7B` at the hot schedule and at four times its LR, with `1.7B` retention and drift (PR-049);
   - a fourth round from the compounding run, plain (`r4_hot`) and with rescue (`r4_rescue`, PR-055).
1. **Now, locally, before the next test read:** PR-079 (sealed final exam, dev-gated rounds, an external test source), PR-078b (a code battery with power), PR-080 (drift-targeted stopping).
2. **Next, on Colab:** `1.7B` compounds at the schedule `campaign-scale` picks, under PR-079. Its target is the `8B` base (`0.6735` dev). The `0.6B` recipe gains rescue only if `r4_rescue` wins.
3. **Launch:** the final-exam read of the best compounded adapter against its base → PR-043 tag `v1.0.0` → PR-044 publish that adapter with its receipt → PR-046 certificates that name the measured-TV theorem.
4. **After that:** PR-048 second task family · PR-045 kernels · PR-059 and PR-067 by measured results · Tier 2 and Tier 3 · ecosystem backends (PR-071, PR-072 first) as users ask for them.

### Deferred or Rejected

| Proposal | Decision | Reason |
| :--- | :--- | :--- |
| Jevstiller ONNX edge router, Typed-IR executor, edge guardrails, verify-and-escalate cascade | Defer | Serving-side add-ons that don't make the RL loop stronger. |
| Shadow-ablation adapter credit, 1-step REPL lookahead in `prover_agent`, a DSSE export of receipts, stall detection, CatBoost feature discovery | Defer | Useful, but not on the critical path to compounding. Rationale in the Jev digest. |
| `TWLR` / `NP-LoRA` | Reject | Not on the path to better small-model weights. |
| A receipt-verifying Ray Serve loader, Ray Train gate hook, cross-node mTLS listener, RLlib | Defer | Revisit when a real deployment needs them. Notes are in the Ray survey. |
