# Changelog

All notable changes to **Durer (`durer`)** will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed
- **Hardground export prompt key default (`#21`)**: Changed `JsonlTask.from_hardground_export` default `prompt_key` from `"question"` to `"prompt"` to match real `hardground export --format durer` JSONL rows (while leaving `JsonlTask.__init__` default `"question"` unchanged).
- **Pre-strip final-channel decoding & strict `TPL-1` extraction (`#22`, `#24`)**: Added `decode_final_completion` in `durer/tasks/base.py` (used by `eval_gsm8k.py` and `grpo.py`) to preserve Harmony/Inkling channel markers before stripping special tokens, tightened `TrialproofDSLTask._extract_program` (rejecting unclosed reasoning tags, decoded `analysis...` without `assistantfinal`, and broken rule 1 before `;\nWHEN `; handling inline backticks and prose with lowercase `when `), added `grader_version` (`"tpl1-v2"` on `TrialproofDSLTask`) with automatic `--resume` regrading in `eval_gsm8k.py`, optional `truncated_frac` export in `durer/trialproof.py`, and commit-SHA support for `DURER_GIT_REF` in the Colab notebooks.
- **Measured TV cap enforcement & archived sweep reconciliation (`#23`)**: Added optional `tv_vs_base` / `tv_cap` checking to `promotion_decision` (and `--tv` / `--tv-cap` CLI flags), wired it into `sweep_runner.py`, `campaign_trialproof_16.sh` (with `--stop-on-kl-cap` and `best_in_budget` selection), and `campaign_trialproof_open_v1.sh`, and corrected 6 archived `trialproof.json` files exceeding `TV > 0.068` to `promote: false` alongside `TRAINING_RESULTS.md` and `README.md`.

## [1.0.0] - 2026-12-22

First stable **`v1.0.0`** release of **Durer (`durer`)** — combining compounding gated RL verified on NVIDIA L4 GPUs, four-kernel `Lean 4.36.0` measured-TV proofs replayed in CI, signed Ring-0 adapter receipts, sister-repo interop (`hardground`, `schlieren`, `drypoint`), and a live zero-CDN interactive GitHub Pages showcase.

### Added
- **Compounding on `text2sql` (`PR-047`)**: per-round drift policy (`gate.drift_policy: per_round`) that measures each round against its promoted parent on shared anchor contexts, a per-round total-variation cap (`gate.per_round_tv_cap`) checked before any test row is read, and a total TV cap of `0.205`. At the hot schedule, `Qwen3-0.6B` promoted three rounds in a row on seed 0 (`+10.46`, `+3.83`, `+1.77` test points on fresh slices) and two on seed 1. Results: [`docs/fleet/TRAINING_RESULTS.md`](docs/fleet/TRAINING_RESULTS.md) §11. Decision record: [`ADR-0011`](docs/specs/ADR/ADR-0011-per-round-drift-budget.md) and its Amendment 1.
- **`campaign-scale` Scaling & Round-4 Results (`PR-049`, `PR-055`)**: 8.8-hour NVIDIA L4 run archived in `docs/fleet/artifacts/campaign_2026-12-21_scale/` (`TRAINING_RESULTS.md` §12). `Qwen3-1.7B` `ladder_1_7b_blaze` (`4x` LR, 1 round) reached **`66.35%` / `65.15%`** dev (`+5.60` / `+4.40` pts, `z = 4.06` / `3.16`, `TV = 0.0456`, **`9.2x` tighter than Pinsker**), closing ~85% of the gap to untrained `Qwen3-8B` (`67.35%`); `Qwen3-0.6B` `r4_hot` reached `59.75%` greedy matching 3-round 8-vote (`59.70%`); `r4_rescue` (`PR-055`) was cleanly rejected (`-0.525` pts vs `r4_hot`, `tv_vs_parent = 0.0719 > 0.068` cap).
- **Measured-TV Lean Certificates & Offline Verification (`PR-046`, `ADR-0010`)**: backward-compatible `MeasuredTVEnvelope`, `MeasuredTVCandidate`, `SafeMeasuredTVCommit`, `reference_measured_tv_safe`, and `specification_rejects_bad_tv_canary` in `formal_lean/DurerVerify/Challenge.lean`, Rust `generate_solution_lean` binding 64-hex `adapter_blake3` and `eval_cone_blake3` to `total_tv_le_measured_chain`, and offline `durer verify-certificate` CLI.
- **Real Four-Kernel Paranoid Replay in CI (`PR-045`)**: `.github/workflows/lean.yml` `paranoid-multi-kernel` job replays `DurerVerify.Challenge` and `DurerVerify.MultiRoundEnvelope` through pinned Lean `v4.36.0` `lean4_official`, `lean4lean` (`d0d21c1`), `con-ron` (`ec96f76`), and `nanoda_bin` (`7aa17cf` via `lean4export` `26cd00e`).
- **Drift-Targeted Stopping, Sealed Final Exam & Code Retention (`PR-078b`, `PR-079`, `PR-080`)**: Rust `select_checkpoint_by_tv`, dev-gated rounds + sealed 2,330-row `text2sql_final_exam`, external real-DB `text2sql_spider` task, and 500-problem sandboxed `code_mbpp` retention task.
- **Sister-Repo Interop & Serving Packager (`PR-075`)**: `JsonlTask.from_hardground_export` (`hardground v1.0.0`), `tests/test_sister_repo_interop.py` verifying `schlieren v0.5.1` (`DURER-MECH-EVAL-V1\0`) and `drypoint v0.3.0` (`durer-lean-paranoid-v1`), and `durer package-adapter` emitting `serving/vllm_multilora.json` and `serving/ray_serve_llm.yaml`.
- **Flagship Showcase, 2x Retina Assets & Live GitHub Pages**: zero-CDN interactive showcase at `https://david-engelmann.github.io/durer/` (`index.html`, `compounding_demo.html`, `certificate_demo.html`, `ring_explorer.html`), vector hero banner (`durer-banner.jpg`), browser-framed money shots, `durer-social-preview.png`, and redesigned `README.md`.
- **`formal_lean/DurerVerify/MultiRoundEnvelope.lean`**: total drift bounded by the sum of measured per-round TV (`total_tv_le_measured_chain`), plus the Pinsker envelope for the old budget. Its theorems join the CI axiom audit (15 modules, 64+ audited theorems).
- **`text2sql_heldout` task**: drops rows a question-ignoring query passes (`durer/tasks/vacuity.py`, `PR-052`) and rows whose reference answer failed the Jev audit, grades every query on 8 generated databases (`durer/tasks/sql_worlds.py`, `PR-054`), and cuts its test pool into single-use slices. Each test read also reports the gain with extra or reordered columns forgiven.
- **Frozen eval cone (`PR-051`)**: a BLAKE3 digest of grader, rows and eval settings in `promotion.json` and, as an optional field, in the adapter attestation.
- **Experiment tooling**: `durer/train/arms.py` (paired dev comparisons, single-use test confirms, the pre-registered `pick-schedule`), frontier sampling, rescue, soft and pass@k rewards, execution voting, adapter soups (`durer/train/merge.py`), teacher distillation, and `durer package-adapter`.
- **Retention battery (`PR-078`)**: several tasks (`gsm8k` 500, `code_pytest`, `code_mbpp`), rows paired by question.
- **Jev client (`PR-053`)**: `durer-edge` `PinnedJevClient` behind the `jev` feature (off by default), `durer-cli jev-ask`, and Clopper–Pearson calibration in `stats.rs`.
- **Unattended Colab queues**: `scripts/colab/campaign*.sh` and zero-upload `durer_campaign.ipynb`, resumable, with a GPU preflight, per-step time limits and GPU release on stop ([`docs/fleet/COLAB_RUNBOOK.md`](docs/fleet/COLAB_RUNBOOK.md)).
- **Figures generated from the results** (`scripts/generate_assets.py`): the compounding curve, the six paired test reads, drift against its caps, one gated round and the four rings, each in a light and a dark version that GitHub picks by color scheme. The generator reads the committed ledgers and configs, so the figures cannot drift from the numbers ([`docs/assets/README.md`](docs/assets/README.md)).

### Changed
- The README now leads with the hero banner, live interactive GitHub Pages demos, browser-framed money shots, `campaign-scale` + compounding results (`PR-047`, `PR-049`), and keeps the `+4.07 → +0.62` correction for the old runs.
- The public docs were checked claim by claim against the code. Among the fixes: the architecture diagrams show the loop's real stages and rejection reasons and the `/run/durer/commitd.sock` path; the gate is described as recording McNemar `p`, not enforcing it; unbuilt parts are marked honestly.
- Internal agent briefs and dated handoff notes were removed from `docs/fleet/`; `docs/FLEET_HANDOFF.md` is now a contributor checklist.
- **Dependencies match the code.**
  - `fastapi` and `pydantic` left the core install, and `trl`, `accelerate` and `openai` left the `train` extra: nothing imports them. The unused `mlx` extra is gone.
  - `transformers` now needs `>=4.56`, the first version whose `from_pretrained` accepts the `dtype=` keyword Durer's loaders pass. Earlier versions crashed on load.
  - A new CI job installs the lowest version of every dependency that `pyproject.toml` allows, on Python 3.11, and runs the whole suite. The torch job now runs the whole suite too, not a hand-picked list.
  - Both Rust lockfiles were refreshed within semver (`tokio` 1.55, `tracing` 0.1.45, `tracing-subscriber` 0.3.24). Dependabot now covers the `durer-py` lockfile, groups minor and patch updates, and leaves the macOS 14 `torch` cap alone.
  - `scripts/devenv/check_lmstudio.py`, a probe for a local judge Durer no longer uses, was removed with its `make devenv-check` line.
- The Lean static gate strips comments before scanning and rejects `admit`, `partial def`, `@[implemented_by]`, `@[csimp]`, `opaque` and `debug.skipKernelTC` (`PR-050`).

### Fixed
- The retention veto uses an exact one-sided sign test. The normal approximation vetoed a `+3.8`-point round for 3 losses and no wins out of 27 code problems, a one-in-eight chance event.
- The multiseed verdict honors every seed's retention, drift and eval-cone vetoes.
- The gate records where its KL budget came from (config or native default).

### Core `v1.0.0` Platform (Previously Staged on `main`)
- **Multi-Round Anytime E-Value Gating & Anti-MAD Frontier Curriculum (`PR-033`, `PR-034`, `PR-035`)**: Added Rust mixture-betting martingale e-value gating (`SequentialEProcess`, `paired_e_value`, `durer-cli evalue`), zero-`sorry` `formal_lean/DurerVerify/AnytimeEValue.lean` (`single_step_supermartingale`, `ville_markov_tail_bound`), Rust `curriculum.rs` enforcing the immutable `25%` human anchor floor (`ADR-0005`), execution-verified offline SQL/Python `AZR` (`deduction`/`abduction`/`induction`) synthesis in `durer/tasks/azr_synth.py`, and hybrid `z_score` / `anytime_evalue` gating in `durer loop` with `configs/loop_multiround_v06_0_6b.yaml`.
- **`verl` FSDP2 Sparse Transport & `τ₅` Speculative Co-Evolution (`PR-036`, `PR-037`)**: Added BLAKE3-sealed `SparseDeltaBundle` compression/verification in Rust (`sync_core.rs`, `durer-cli sparse-diff`, `commit_sparse_delta_to_commitd`), `[project.entry-points."vllm.general_plugins"]` for `DurerLoRAReceiptResolver`, Rust `spec_governor.rs` (batch-32 speculative shutoff, `k <= 3`, DAPO Clip-Higher off-policy KL sequence masking), zero-`sorry` `OffPolicyMasking.lean`, and PyTorch `Eagle31DraftHead` TTT co-evolution (`durer/train/spec_coeval.py`).
- **White-Box Mechanistic Safety & Stackelberg PVG Red-Teaming (`PR-038`)**: Added Rust `mech_safety.rs` (reparameterization-invariant Fisher-Rao `IGS`, bootstrapped `EAP-IG` `>= 98%` CPR check, `Delta-Crosscoder` + `MNEME` shrinkage/decoupling filter, Stackelberg PVG sneaky-prover red-team evaluation, and signed `durer-mech-eval-v1` external witness verification for `schlieren` interop), PyTorch `BatchTopK` `Delta-Crosscoder` + 5-step bootstrapped `EAP-IG` (`durer/train/mech_audit_torch.py`), and zero-`sorry` `MechanisticSafety.lean`.
- **Paranoid Multi-Kernel Replay, `Goedel-Prover-V2` & `τ₄` Sleep Consolidation (`PR-039`, `PR-040`)**: Added Rust `--paranoid` multi-kernel replay (`evaluate_paranoid_replay`) + signed `durer-lean-paranoid-v1` external attestations (`paraproof` interop, `durer-cli verify-paranoid`, `Ring1AdapterAuditor`), `GoedelProverV2OpenAIBackend` (`</think>` stripping + compiler-error MCTS repair) with `Loogle` drift remapping, Rust `sleep_consolidation.rs` (`evaluate_sleep_trigger` at 60% null-space deflation, strict `ADR-0005` `route_memory_payload` barring episodic baking, `durer-cli route-memory`, `compute_ipo_preference_loss`), PyTorch `SOAPOptimizer` + `run_prompt_pursuit_step` (`durer/train/sleep_torch.py`), and zero-`sorry` `SleepConsolidation.lean` (expanding the Lean 4.36.0 suite to **14 modules / 55 theorems**).
- **SLSA Provenance & Frozen `v1.0` ABI Suite (`PR-041`)**: Added `actions/attest-build-provenance` SLSA attestations across Python wheels/sdists, Ring-0 binary tarballs, and GHCR container images in `.github/workflows/release.yml`, published [`docs/ABI_V1.md`](docs/ABI_V1.md), enforced frozen Rust/PyO3/`Task`/workflow contracts in `daemon/durer/tests/abi_v1.rs` and `tests/test_v10_abi_freeze.py`, wired `mech_safety`, `sleep`/`ADR-0005`, `SOAP`, and `spec_governor` directly into `durer/loop/runner.py` with `since_promotion_pairs` e-value reset protection, and archived the live 3-round Colab L4 `loop-v10-full` GPU run (`+4.00 pts` Round 1 promotion, `42/2`, `z=6.14`, `e=7.27e7`, `round_01/Solution.lean` checked in CI) under `docs/fleet/artifacts/v10_full_qwen3_0_6b_text2sql_3round/`.

## [0.5.0] - 2026-12-14

### Changed
- **Rust-First Control-Plane Overhaul (`daemon/`)**: Ported statistical gating (`stats.rs`, Connor 1987 power, Acklam normal inverse CDF, Lanczos exact McNemar), adapter BLAKE3/Ed25519 attestation & CAS receipt verification (`attestation.rs`, `sync_core.rs`), zero-regex Lean static AST gate & Binary32 `CommitEnvelopeCert` (`static_gate.rs`), leak-free split manifests (`splits.rs`), 7-model Apache-2.0 registry (`arch_registry.rs`), `AIDE85Bandit` / `GSMEArchive` / `Self-HPO` (`self_hpo.rs`), HTML5/SVG dashboard (`report.rs`), crash-safe `LoopLedger` + `Solution.lean` generator (`loop_core.rs`), synchronous UDS RPC client (`rpc_client.rs`), MCP/Origin edge protocol (`edge_protocol.rs`), and GSM8K normalization/scoring (`tasks_eval.rs`) into pure-Rust `durer` (zero new external crate dependencies).
- **Native Edge Gateway & Unified Control-Plane CLI (`durer-edge`, `durer-cli`)**: Added Axum async Edge HTTP/MCP gateway (`durer-edge`) and unified native Rust control-plane CLI (`durer-cli`) with `gate`, `power`, `multiseed`, `splits`, `attest-adapter`, `verify-receipt`, `audit-lean`, `audit-comparator`, `report`, `arch`, `commit`, `serve`, `select-checkpoint`, `generate-solution-lean`, `export-skill`, `score-gsm8k`, and `verify-merkle`.
- **Compiled PyO3/Maturin `durer._native` Extension & Stub Retirement**: Switched Python packaging to `maturin>=1.8,<2.0` (`daemon/durer-py`, `abi3-py311`, GIL-detached UDS RPC) so Python wrappers (`sync_plugins`, `train/{gate,power,splits,multiseed,select_checkpoint,certificate}`, `loop/{state,report,self_hpo}`, `arch_registry`, `prover_agent/static_gate`, `adapters/edge_rail`, `tasks/gsm8k`) call compiled Rust directly. Retired duplicated pure-Python/NumPy stubs (`durer/substrates/`, `durer/meta_learn/`, `durer/meta_eval/`, `durer/harness/`, `durer/sync_plugins/_blake3.py`), bringing core libraries (`daemon/` + `durer/` + `formal_lean/`) to **54.0% Rust / 4.8% Lean 4 / 41.2% Python**.
- **Cross-Platform Wheels & Multi-Stage Containers**: Updated `.github/workflows/release.yml` to build `sdist` + `manylinux2014` `abi3` wheels (`x86_64` & `aarch64`) via `maturin[zig]` and bundle `durer-commitd`, `durer-sandbox`, `durer-edge`, and `durer-cli` tarballs; converted `Dockerfile.python` to multi-stage Maturin wheel build and added `durer-edge` / `durer-cli` to `Dockerfile.ring0`.

### Added
- **Expanded 10-Module, 35-Theorem Lean 4.36.0 Formal Suite**: Added zero-`sorry` `Mathlib v4.36.0` formalizations `CoDeLoRA.lean`, `MuonOGD.lean`, `StiefelLanding.lean`, `PVGStackelberg.lean`, `MultiLayerLipschitz.lean`, and `TinyLoRASubspace.lean`, all checked via `#print axioms` (`propext`, `Quot.sound`, `Classical.choice` only) in `.github/workflows/lean.yml`.

## [0.4.0] - 2026-12-14

### Added
- **Live Edge Serving Gateway (`PR-023`)**: Upgraded `durer/adapters/edge_rail.py` (`EdgeASGIApp` + `create_edge_app`) into an OpenAI-compatible upstream proxy (`/v1/chat/completions`, `/v1/responses`, `/v1/models`) injecting Ring-0 `X-Durer-Weight-Version` / `durer_weight_version` headers and `durer-commitd` head lookup, added `durer.tasks` / `durer.status` MCP tools and newline-delimited `run_mcp_stdio`, enforced loopback-only binding in `make_edge_http_server` / `serve_edge_http`, and added `durer serve` (`tests/test_edge_serve.py`).
- **CLI-Wired Ring-1 Witnessing & Live Lean Blocker (`PR-024`)**: Added `durer/loop/witness.py` (`Ring1AdapterAuditor`, `inspect_adapter_mech_audit`, `build_local_witness_provider`) signing `LeanParanoid` (`lean_witness_1`) and `MechEval` (`mech_witness_1`) Ed25519 attestations over verified adapters, plus `--lean-verify`, `--commitd-socket`, `--lean-witness-key`, and `--mech-witness-key` in `durer loop` (`tests/test_ring1_loop_wiring.py`).
- **Sandboxed `code_pytest`, HTML5 Dashboard & Developer CLI (`PR-025`)**: Added AST-guarded isolated `-I` subprocess Python coding task (`durer/tasks/code_pytest.py` across 15 deterministic algorithmic families), self-contained single-file HTML5/SVG dashboard (`durer/loop/report.py` -> `durer report`), and `durer tasks` / `durer eval` / `durer init-task` (`tests/test_code_pytest_and_cli.py`).
- **PyTorch `MuonOGD` & Stiefel `ManifoldLoRA` (`PR-026`)**: Added `ns5_polar_torch`, `MuonOGD`, and `build_manifold_optimizer` in `durer/train/manifold_torch.py` integrated into `durer/train/grpo.py` and `durer loop` via `optimizer_type` (`adam`, `muon_ogd`, `manifold_lora`) (`tests/test_manifold_torch.py`).
- **PyTorch `CoDe-LoRA` & `EvoEdit` FP32 Side-Branch (`PR-027`)**: Added `codelora_merge_peft_adapters` and `EvoEditFP32SideBranch` in `durer/train/continual_torch.py`; the CoDe-LoRA merge is wired into `durer loop` via `continual.merge_mode: "codelora"`, and the side branch is not called by the loop (`tests/test_continual_torch.py`).
- **Cross-Task Retention Anchor Gate & Multi-Round Config (`PR-028`)**: Added cross-task `retention` evaluation gate and `configs/loop_multiround_v03_0_6b.yaml` (`text2sql` + `code_pytest` retention + `codelora`) to block forgetting regressions (`tests/test_retention_gate.py`).
- **Live `Self-HPO` + `GSME` Co-Evolution & `round_lr_decay` (`PR-029`)**: Added `durer/loop/self_hpo.py` (`HarnessPatch`, `SelfHPOController`) wired before training (`h_step`) alongside geometric `round_lr_decay` (`tests/test_self_hpo.py`).
- **White-Box PyTorch SVD & Contrastive Logit Auditor (`PR-030`)**: Added `durer/train/mech_audit_torch.py` (`audit_adapter_svd_concentration`, `audit_contrastive_logit_amplification`) integrated into `Ring1AdapterAuditor` (`tests/test_mech_audit_torch.py`).
- **Async OpenAI/`vLLM` Rollout Backend (`PR-031`)**: Added concurrent `AsyncOpenAIRolloutClient` with retry/backoff (`durer/train/rollout_backend.py`) wired into `durer/train/grpo.py` and `durer loop` (`tests/test_rollout_backend.py`).
- **Prebuilt Release Binaries, GHCR Container Publishing & Expanded CI (`PR-032`)**: Expanded `.github/workflows/ci.yml` CPU-torch zero-skip test matrix (`100` Python tests total locally) and added cross-platform Ring-0 tarballs + `.sha256` + scanned `ghcr.io` container pushes to `.github/workflows/release.yml`.

## [0.1.2] - 2026-12-13

### Changed / Fixed
- Standardized ASCII `Durer` naming (replaced `u`/`U` umlaut occurrences across code, Cargo/PyPI metadata, documentation, Lean comments, tests, `durer-banner.jpg`, and `four-ring-architecture.png`).

## [0.1.1] - 2026-12-13

### Added
- High-craft visual assets (`docs/assets/`: hero banner, Four-Ring Zero-Trust diagram, Crash-Resumable Loop diagram, 3-seed `text2sql` RFT results & Lean envelope figure generated reproducibly via `scripts/generate_assets.py`), custom GitHub Social Preview banner, `CODE_OF_CONDUCT.md`, and interactive Mermaid architecture blueprint (`docs/ARCHITECTURE.md`).
- Promoted 3-seed `text2sql` RFT results (`L1` / `PR-021`) on `Qwen/Qwen3-0.6B` PEFT LoRA `r=8` (`configs/loop_text2sql_rft_0_6b_kl.yaml`, Colab L4): `+4.07 pts` mean (`0.536 -> 0.5767`, `n=1000`/seed, Stouffer `z=10.21`, pooled `z=10.03`, `p=9.45e-27`, `all_kl_pass: true`, `promote: true`), archived under `docs/fleet/artifacts/d1_rft_kl_v2_qwen3_0_6b_text2sql_lora_r8/` and verified in `scripts/ci/check_lean_axioms.py`.
- `objective: rft` (on-policy rejection-sampling NLL + `k3` KL on exact-reward frontier rollouts) and bounded quadratic KL (`objective: sft`) in `durer/train/grpo.py`, DAPO frontier resampling (`min_kept_groups`, `max_resample_rounds`), fused `F.cross_entropy` memory optimization reducing L4 VRAM to `2.78 GiB` (`0.6B`) / `8.37 GiB` (`1.7B`), and `gate.select_kl_margin` checkpoint headroom in `durer/loop/runner.py`.
- Executable SQLite `text2sql` task plugin (`durer/tasks/text2sql.py` on Apache-2.0 `gretelai/synthetic_text_to_sql`) with read-only SQLite authorizer + VM step-cap sandboxing, `configs/loop_text2sql_lora.yaml`, and `durer loop --all-seeds` multi-seed orchestration.
- Real `LeanTacticEnv` backends (`SubprocessLeanTacticEnv`, `SubprocessComparatorRunner`, optional `PantographLeanTacticEnv` in `durer/prover_agent/lean_env.py`), `scripts/ci/check_lean_axioms.py`, and `.github/workflows/lean.yml` building `formal_lean/` with Mathlib cache, zero `sorry`, and `#print axioms` checks.
- Pluggable `Task` protocol and registry (`durer/tasks/{base,gsm8k,text2sql,arithmetic,__init__}.py`) decoupling training, eval, and gating from hardcoded `openai/gsm8k`, plus [`docs/fleet/TASK_ONBOARDING.md`](docs/fleet/TASK_ONBOARDING.md).
- Deterministic split manifests (`durer/train/splits.py`), McNemar power/MDE calculator (`durer/train/power.py`), multi-seed aggregation (`durer/train/multiseed.py`), shared live anchor-KL + max-logit-shift measurement (`durer/train/kl.py`), and `durer loop` unattended orchestrator (`durer/loop/`) with `configs/loop_smoke.yaml`, `configs/loop_gsm8k_lora.yaml`, and `configs/loop_text2sql_lora.yaml`.
- Container forbidden-path scanner (`scripts/ci/scan_image_forbidden.py`) enforced in CI alongside SHA-pinned actions, `macos-latest` + `ubuntu-latest` matrix, CPU-torch zero-skip tests, `cargo deny check advisories bans licenses sources`, and `pip-audit`.
- Direct `TST-001`..`TST-018` traceability assertion across Rust & Python tests in `tests/test_spec_traceability.py`.
- Trained adapter directory attestation & Ring-0 commit receipts (`ADR-0009`, `durer/sync_plugins/adapter_attestation.py`, `durer verify-receipt --adapter-dir`).
- `--certificate {none,lean}` metrics extractor (`lora_A`/`lora_B` paired spectral norm) and zero-`sorry` `Solution.lean` generator (`durer/train/certificate.py`) verified against `DurerVerify.Gate`, `durer-commitd` vLLM HTTP contract tests (`tests/test_vllm_contract.py`), Linux GPU smoke script (`scripts/smoke/linux_vllm_smoke.sh`), pinned Colab requirements (`scripts/colab/requirements-colab.txt`), `runtime_versions()` telemetry, and `make launch-check`.

### Changed / Fixed
- Migrated crates.io publishing (`durer`, `durer-commitd`, `durer-sandbox`) in `.github/workflows/release.yml` from static `CARGO_REGISTRY_TOKEN` to short-lived OIDC Trusted Publishing (`rust-lang/crates-io-auth-action` + GitHub `crates` environment), matching PyPI Trusted Publishing.
- Resolved D3 Option A by rebuilding `formal_lean/` on pure `mathlib v4.36.0` (removing broken/case-colliding `TorchLean`/`FloatLib`/`LeanCert`/`SymLean` deps), replacing all `sorry` and placeholder `axiom`s with proved geometric-decay, FP32-vs-BF16 roundoff separation, lossless rejection sampling, and rational `SafeWeightCommit` + negative canary theorems.
- Bumped `getrandom` to `0.4` (`getrandom::fill`), upgraded `ed25519-dalek` to `3.0.0` (resolving `RUSTSEC-2026-0620`), switched `verify_hex` to `verify_strict` against small-order / non-canonical signatures, and merged/closed all Dependabot PRs.
- Added Darwin Kernel `< 24` `platform_version` marker to `pyproject.toml` so macOS 14 automatically installs `torch<2.15` (bisected last-good `2.14.1`, first-bad `2.15.0`) while Linux resolves latest PyTorch cleanly.
- Eliminated `paired_z_score` `+inf` via `ZeroVarianceError`, added `exact_mcnemar_pvalue`, enforced `min_n=30` in `durer/train/gate.py`, and measured candidate anchor KL directly inside the gate (`anchor_kl_source: "measured"`).
- Removed the broken `durer[lean]` optional extra from `pyproject.toml` (`pantograph` on PyPI is an unrelated HTML5 canvas package) and documented manual PyPantograph installation at pinned commit `a098035e29f7910a627b8440145b51246ec38484` (fixes metadata in next `0.1.1` release).
- Updated `docs/ROADMAP.md` and `README.md` status sections honestly (`PR-018`, `PR-019` Option A, and `PR-021` 3-seed `text2sql` RFT complete; `PR-003` live Linux `>= 6.7` + vLLM smoke pending).

## [0.1.0] - 2026-12-11

First public **alpha** release. See the README "Project Status" section for what is verified versus reference-only.

### Added
- **Rust Workspace (`durer`, `durer-commitd`, `durer-sandbox`)**:
  - `durer`: Length-prefixed strict-JSON RPC framing (`MAX_FRAME_BYTES = 1 MiB`), domain-separated Ed25519 dual-witness attestation (`LeanParanoid` + `MechEval`), mode-`0600` keyfile enforcement, and RFC-6962 `BLAKE3` Merkle tree + fsync-backed tamper-detecting `PersistentLedger`.
  - `durer-commitd`: `SO_PEERCRED` (Linux) / `getpeereid`+`LOCAL_PEERPID` (macOS) / SPIFFE peer authorization, transactional `vLLM` `/pause` → staged/sparse sync → `/resume` coordinator with fail-closed rollback, fault-injectable `mock-vllm` server, `keygen`, and `verify-ledger`.
  - `durer-sandbox`: Fail-closed confinement runner enforcing Landlock `ABI >= 4`, pre-flight `EACCES` touch canary, banned `--best-effort` (`exit 2`), `x86_64`/`aarch64` allowlist `seccomp-bpf` blocking `AF_UNIX`/`AF_INET`/`AF_INET6`/`ptrace`/`bpf`/`io_uring_*`/`mount`/`unshare`, zero-swap `cgroups v2`, and `bwrap`/Firecracker builders.
- **Python Package (`durer`)**:
  - `durer.arch_registry`: Canonical Apache-2.0 descriptors for `Qwen/Qwen3-8B`, `Qwen/Qwen3.8-27B`, `google/gemma-4-31B-it`, and `Goedel-LM/Goedel-Prover-V2-8B/32B`.
  - `durer.sync_plugins`: Standard pure-Python `BLAKE3`, bit-exact unsigned integer-view FSDP2 `verl_delta_sharded`, and `DurerLoRAReceiptResolver` + RFC-6962 Merkle proof verification.
  - `durer.cli`: `durer` CLI (`version`, `arch list/show`, `hash`, `verify-receipt`) with PEP 561 `py.typed` marker.
  - `durer.prover_agent` & `formal_lean/DurerVerify`: Lean v4.36.0 specs (`ModularLipschitz`, `NullSpaceFP32`, `FastPathKL`), 50-vector adversarial static gate, Binary32 numeric verifier, `LooglePremiseIndex`, `PantographMCTS`, `LeanParanoidWitnessSigner`, and `Dockerfile.lean4`.
  - `durer.substrates` & `durer.meta_learn`: `PerceiverD2LHypernetwork`, `SRWMFastWeight`, `TinyLoRAAdapter` (2–26 B RL-only), `SVFAdapter`, `EvoEditFP32Branch`, `CoDeLoRAMemory`, `ArrowRouter`, `WISEShardStore`, `ns5_polar`, `muon_ogd_step`, `stiefel_landing_step`, `SOAPOptimizer`, `gmt_hybrid`, `pylo_elo`, `sleep_consolidate` (`SCoL` + `Cartridges` `ADR-0005` split), and `spec_coeval` (batch-32 shutoff).
  - `durer.meta_eval`: Stackelberg `PVG`, `AZR` + `STP` Wasserstein + 25% human anchor floor, debiased `Meta-Rewarding`, and white-box `mech_diff` (`Delta-Crosscoder`, `CLT QK`, `EAP-IG`, `SVD`, `IGS`, `MechEvalWitnessSigner`).
  - `durer.harness` & `durer.adapters`: `EVOLVE-BLOCK` guard, `AIDE85Bandit`, `FailureMemoryGate`, `GSMEArchive` (`2σ`/`2.5σ`), and FastAPI `MCP 2026-07-28` (`Origin 403`) + OpenAI proxy + `SKILL.md` exporter.
- **Docs & Fleet Continuity**:
  - `docs/ROADMAP.md` (M1–M6 & atomic PR queue) and `docs/FLEET_HANDOFF.md` (`durer-fleet-handoff-v1`).
- **Four-Ring Container & Cluster Isolation (`deploy/`)**:
  - Hardened Docker Compose stack (`seccomp-ring3.json`, `internal: true` `sync-net`, `network_mode: none` for Rings 1 & 3, distinct non-root UIDs, `read_only: true`, `cap_drop: [ALL]`).
  - Kubernetes Kustomize manifests (`restricted` PodSecurity namespaces, default-deny `NetworkPolicy`, `kata-fc` Firecracker `RuntimeClass` for Ring 3).
- **Traceable Specifications & Verification**:
  - Machine-parseable `docs/specs/` (`PRD-001`, `SDD-001`, `TSD-001`, `TSD-002`, `BDD-001`, `ADR-0001`..`ADR-0008`) with enforced `REQ -> CTR -> TST` traceability.
  - 1,000 fault-injected sync cycle test suite, Ring-0 security gate tests, confinement policy tests, and Python↔Rust cross-language E2E tests.
- `durer.train` PyTorch/MPS/CUDA training and evaluation suite:
  - `device.py` (`pick_device_and_dtype`, `sync_and_free` supporting CUDA, Apple Silicon MPS, and CPU without Qwen fp16 overflow).
  - `gsm8k.py` (canonical Decimal answer normalization, `</think>` stripping, deterministic split subsampling with tail exclusion).
  - `grpo_math.py` (`group_advantages`, `filter_zero_signal_groups`, DAPO global `token_level_pg_loss_weights`, Schulman unbiased `k3_kl`).
  - `tinylora_torch.py` (`TinyLoRALinear` & `TinyLoRAModel` with global shared `v`, safetensors SVD cache, JSON save/load).
  - `eval_gsm8k.py` (batched greedy evaluation with `--resume` and inline `--adapter-json` support).
  - `grpo.py` (on-policy GRPO/DAPO loop with per-group rollout generation, `--kl-beta`, `--lr-decay cosine`, `--resume`, and anchor KL tracking).
  - `gate.py` & `select_checkpoint.py` (paired 2-sigma + `Challenge.lean` KL promotion gating and latest-in-budget checkpoint selector).
- `scripts/colab/run_job.sh`: Google Colab GPU runner (`eval-base-0.6b`, `eval-tinylora-0.6b`, `eval-base-1.7b`, `grpo-0.6b`, `eval-gate-run`, `gate`, `bundle`).
- `scripts/devenv/`: macOS 14 constraint pin (`torch==2.7.1`) and devenv verification scripts (`smoke_torch_train.py`, `check_gsm8k.py`, `check_lmstudio.py`).
- `Qwen/Qwen3-0.6B` and `Qwen/Qwen3-1.7B` descriptors in `durer.arch_registry`.
- Pinned `formal_lean/lean-toolchain` (`leanprover/lean4:v4.36.0`) and `formal_lean/lake-manifest.json` (`Mathlib v4.36.0`, `TorchLean`, `FloatLib`, `LeanCert`, `SymLean`).

### Fixed
- `tests/test_spec_traceability.py::test_zero_external_ide_files_in_repo` now walks with `os.walk` pruning `.venv`, `.lake`, `runs`, `data`, `models`, and build artifacts so pip-installed `.agents/` inside `.venv` do not cause false positives.
- `durer/adapters/edge_rail.py::create_edge_app` now returns `EdgeASGIApp` directly to avoid FastAPI future-annotation HTTP `422` validation mismatches.

[Unreleased]: https://github.com/david-engelmann/durer/compare/v0.5.0...HEAD
[1.0.0]: https://github.com/david-engelmann/durer/compare/v0.5.0...main
[0.5.0]: https://github.com/david-engelmann/durer/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/david-engelmann/durer/compare/v0.1.2...v0.4.0
[0.1.2]: https://github.com/david-engelmann/durer/compare/v0.1.1...v0.1.2
[0.1.1]: https://github.com/david-engelmann/durer/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/david-engelmann/durer/releases/tag/v0.1.0
