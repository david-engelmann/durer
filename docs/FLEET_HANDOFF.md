---
schema: durer-fleet-handoff-v1
updated_utc: "2026-12-20T00:00:00Z"
repo: "https://github.com/david-engelmann/durer"
local_path: "/Users/david/personal/rsi-tinker"
default_branch: main
git_object_format: sha256
current_phase: "Road to Launch (re-baselined 2026-12-20): PR-001..PR-041 on main; compounding shown on Qwen3-0.6B (PR-047); PR-003 and the open items of PR-043..PR-080 in docs/ROADMAP.md"
completed_prs:
  - PR-001
  - PR-002
  - PR-004
  - PR-005
  - PR-006
  - PR-007
  - PR-008
  - PR-009
  - PR-010
  - PR-011
  - PR-012
  - PR-013
  - PR-014
  - PR-015
  - PR-016
  - PR-017
  - PR-018
  - PR-019
  - PR-020
  - PR-021
  - PR-022
  - PR-023
  - PR-024
  - PR-025
  - PR-026
  - PR-027
  - PR-028
  - PR-029
  - PR-030
  - PR-031
  - PR-032
  - PR-033
  - PR-034
  - PR-035
  - PR-036
  - PR-037
  - PR-038
  - PR-039
  - PR-040
  - PR-041
remaining_ops_prs:
  - PR-003 (live Linux kernel >=6.7 + GPU vLLM cluster run via scripts/smoke/linux_vllm_smoke.sh; Colab L4 host is kernel 6.6.159+ without vllm)
open_roadmap_prs:
  - "PR-043..PR-049 Track L (PR-042 done; PR-047 met on one seed; next PR-079, then PR-043 tag v1.0.0 and PR-044 adapters)"
  - "PR-052 Track H (Jev pre-screen open; PR-050 and PR-051 done)"
  - "PR-054..PR-070 and PR-078b..PR-080 experiments (PR-053, PR-077 and PR-078 done; see Suggested Sequencing)"
  - "PR-071..PR-076 Ray/Anyscale compatibility backends"
ci_status: "green on main"
published_versions:
  crates_io: "0.5.0 (durer, durer-commitd, durer-sandbox) via zero-secret OIDC Trusted Publishing; 1.0.0 staged on main awaiting tag sign-off"
  pypi: "0.5.0 (durer) via zero-secret OIDC Trusted Publishing; 1.0.0 staged on main awaiting tag sign-off"
release_notes: "Zero-secret OIDC Trusted Publishing is configured for both PyPI (GitHub environment `pypi`, `pypa/gh-action-pypi-publish`) and crates.io (`durer`, `durer-commitd`, `durer-sandbox`; GitHub environment `crates`, `rust-lang/crates-io-auth-action`). release.yml is idempotent (skips already-published versions)."
---

# Durer Fleet Handoff & Autonomous Worker Protocol

This file is the canonical cold-start state record for any autonomous coding agent (e.g., Grokbot) or human engineer resuming work on `durer`.

---

## 1. Cold-Start Resume Protocol

1. Read `docs/FLEET_HANDOFF.md` (this file), `docs/ROADMAP.md`, and `docs/specs/README.md`.
2. Inspect `git status -s` and `git log -n 5 --oneline`.
3. `v0.5.0` is the latest tag and the latest version on PyPI and crates.io; `1.0.0` is on `main` but untagged. Open work is the "Road to Launch & `v1.x`" section of `docs/ROADMAP.md` (`PR-003`, `PR-042`–`PR-076`). Start with its Carry-Over Audit and Suggested Sequencing. Background: [`docs/fleet/JEV_116_DIGEST.md`](fleet/JEV_116_DIGEST.md) and [`docs/fleet/RAY_ECOSYSTEM.md`](fleet/RAY_ECOSYSTEM.md).
4. Verify `make lint && make test` before making any release tag or cluster deployment.

---

## 2. Hard-Won Environment & Toolchain Invariants

1. **Git Object Format is `sha256`**:
   - This repository uses `extensions.objectformat=sha256` (64-char commit hashes).
   - **NEVER** use `uses: actions/checkout@v4` in `.github/workflows/*.yml` — always keep the `git init --object-format=sha256 .` checkout block in `ci.yml` and `release.yml`.
2. **Rust Toolchain Path on Host macOS**:
   - `/opt/homebrew/bin/rustc` has a broken `libz3.5.3.dylib` link. Always prepend `$HOME/.cargo/bin` (`PATH="$HOME/.cargo/bin:$PATH"`).
3. **macOS Unix Socket `sun_path` 104-Byte Limit**:
   - Bind `AF_UNIX` test sockets inside `/tmp/durer-*` rather than pytest `tmp_path`.
4. **crates.io Ordered Publishing**:
   - `durer-commitd` depends on `durer = { version = "0.1.2", path = "../durer" }`.
   - Always publish `durer` first, wait ~30s for index propagation, then publish `durer-commitd` and `durer-sandbox`.
5. **Zero-Secret OIDC Trusted Publishing (`pypi` & `crates.io`)**:
   - **PyPI (`durer`)**: Trusted Publisher registered on `pypi.org` (`Owner: david-engelmann`, `Repo: durer`, `Workflow: release.yml`, `Environment: pypi`); GitHub environment `pypi` is provisioned.
   - **crates.io (`durer`, `durer-commitd`, `durer-sandbox`)**: GitHub Actions Trusted Publishers registered on `crates.io` (`Owner: david-engelmann`, `Repo: durer`, `Workflow: release.yml`, `Environment: crates`); GitHub environment `crates` is provisioned and `.github/workflows/release.yml` mints short-lived OIDC tokens via `rust-lang/crates-io-auth-action` (revoked in `post`).
6. **Spec Traceability & Zero-IDE-Files Gate (`tests/test_spec_traceability.py`)**:
   - Every `.md` file under `docs/specs/` MUST have canonical YAML frontmatter (`id`, `profile`, `status`).
   - All 17 `CTR-*` contracts MUST map to valid `REQ-*` IDs and have `>= 1` `TST-*`.
   - **NEVER** create `.agents/`, `.claude/`, `.opencode/`, `.pi/`, `GEMINI.md`, or `AGENTS.md` anywhere in this repo.
7. **Ruff Cross-Version Formatting**:
   - Keep long `assert` error messages in a local `err_msg` variable so `ruff format --check` is invariant across macOS and Ubuntu CI.

---

## 3. Exact Verification Commands

```bash
PATH="$HOME/.cargo/bin:$PATH" cargo fmt --all -- --check
PATH="$HOME/.cargo/bin:$PATH" cargo clippy --workspace --all-targets -- -D warnings
PATH="$HOME/.cargo/bin:$PATH" RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps
PATH="$HOME/.cargo/bin:$PATH" cargo deny check licenses bans sources
PATH="$HOME/.cargo/bin:$PATH" cargo check --workspace --target x86_64-unknown-linux-gnu
PATH="$HOME/.cargo/bin:$PATH" cargo test --workspace
ruff check durer tests && ruff format --check durer tests
python3 -m pytest -v
python3 -m build --no-isolation --outdir /tmp/durer-dist && rm -rf /tmp/durer-dist build durer.egg-info
```

---

## 4. Module Map (`v1.0.0`)

- **Rust Control Plane & PyO3 Core (`daemon/`)**:
  - `daemon/durer`: `arch_registry.rs`, `attestation.rs`, `curriculum.rs`, `edge_protocol.rs`, `error.rs`, `loop_core.rs`, `mech_safety.rs`, `merkle.rs`, `protocol.rs`, `report.rs`, `rpc_client.rs`, `self_hpo.rs`, `sleep_consolidation.rs`, `spec_governor.rs`, `splits.rs`, `static_gate.rs`, `stats.rs`, `sync_core.rs`, `tasks_eval.rs`, `witness.rs`, plus integration tests `tests/{e2e_core,abi_v1}.rs`.
  - `daemon/durer-commitd` (`peercred.rs`, `vllm_tx.rs`, `mock_vllm.rs`, `server.rs`), `daemon/durer-sandbox` (`landlock.rs`, `seccomp.rs`, `cgroup.rs`, `runner.rs`), `daemon/durer-edge` (`src/lib.rs`, `tests/edge_gateway.rs`), `daemon/durer-cli` (`src/main.rs`, `tests/cli_integration.rs`), `daemon/durer-py` (PyO3 `abi3-py311` `durer._native` extension).
- **Lean 4.36.0 Formal Suite (`formal_lean/`)**: `DurerVerify/{Challenge,ModularLipschitz,NullSpaceFP32,FastPathKL,CoDeLoRA,MuonOGD,StiefelLanding,PVGStackelberg,MultiLayerLipschitz,TinyLoRASubspace,AnytimeEValue,OffPolicyMasking,MechanisticSafety,SleepConsolidation}.lean` (14 modules / 55 zero-`sorry` theorems), `deploy/docker/Dockerfile.lean4`, `durer/prover_agent/{static_gate,lsp_mcp_loogle,pantograph_mcts,witness_signer,lean_env}.py`.
- **Thin Python Delegates & PyTorch/Task Layer (`durer/`)**:
  - `durer/sync_plugins/{adapter_attestation,verl_delta_sharded,vllm_lora_receipt_resolver}.py`, `durer/adapters/edge_rail.py`, `durer/arch_registry/registry.py`, `durer/cli.py`.
  - `durer/tasks/`: `Task` protocol & registry (`base.py`, `gsm8k.py`, `text2sql.py`, `code_pytest.py`, `arithmetic.py`, `jsonl_task.py`, `azr_synth.py`).
  - `durer/train/`: `device.py`, `splits.py`, `power.py`, `kl.py`, `grpo_math.py`, `tinylora_torch.py`, `eval_gsm8k.py`, `grpo.py`, `manifold_torch.py`, `continual_torch.py`, `mech_audit_torch.py`, `spec_coeval.py`, `sleep_torch.py`, `rollout_backend.py`, `select_checkpoint.py`, `gate.py`, `certificate.py`, `multiseed.py`.
  - `durer/loop/`: `LoopLedger` (`state.py`), `SelfHPOController` (`self_hpo.py`), `Ring1AdapterAuditor` (`witness.py`), `generate_html_report` (`report.py`), `run_loop` (`runner.py`).
- **Frozen `v1.0` ABI & Sister-Repo Interop**: [`docs/ABI_V1.md`](ABI_V1.md) (`mintmark`, `schlieren`, `paraproof`).
- **Deployment Isolation (`deploy/`)**: `deploy/docker/{Dockerfile.ring0,Dockerfile.python,Dockerfile.lean4,seccomp-ring3.json,docker-compose.yml}`, `deploy/k8s/{kustomization,namespaces,runtime-classes,network-policies,workloads}.yaml`.

---

## 5. Training on this Mac / Google Colab Offload Policy

- **Next Colab campaign**: follow [`fleet/COLAB_RUNBOOK.md`](fleet/COLAB_RUNBOOK.md) (the current queue, its decision rules, and the test-row rules). Current state: [`fleet/HANDOFF_2026-12-17.md`](fleet/HANDOFF_2026-12-17.md).
- **Offload Heavy GPU Work**: Do NOT run heavy model training or 500-item evaluations on the local Mac laptop without explicit user permission. Offload heavy training/evals to **Google Colab** on the user's personal Google account using `scripts/colab/run_job.sh` (fetch the repo via tarball `https://github.com/david-engelmann/durer/archive/refs/heads/main.tar.gz`, NOT `git clone`, due to SHA-256 Git format).
- **No Work `gcloud` / Paid Cloud**: Never run jobs against the local `gcloud` CLI config (authenticated to `david@beatgig.com` / project `beatgigtest`) or spin up paid cloud resources.
- **macOS 14 MPS Guard**: `pyproject.toml` automatically caps `torch<2.15` on Darwin Kernel 22/23 via `platform_version` markers (`2.7.1..2.14.1` pass MPS bfloat16 forward+backward; `2.15.0` crashes on macOS 14.6). `scripts/devenv/constraints-macos14.txt` remains as a fallback.
- **Judge Backend Preference**: For `PR-018` meta-evaluation, prefer free Gemini API calls from the user's AI account when available, or OpenAI/Claude APIs.
- **Environment & Experiment Logs**: See [`docs/fleet/DEVENV_REPORT.md`](fleet/DEVENV_REPORT.md) and [`docs/fleet/TRAINING_RESULTS.md`](fleet/TRAINING_RESULTS.md).
