---
schema: durer-fleet-handoff-v1
updated_utc: "2026-12-14T01:15:00Z"
repo: "https://github.com/david-engelmann/durer"
local_path: "/Users/david/personal/rsi-tinker"
default_branch: main
git_object_format: sha256
current_phase: "v0.1.1 Release: Promoted 3-Seed text2sql RFT, Mathlib v4.36.0 Lean CI, Visual Architecture & Zero-Secret OIDC Publishing"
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
remaining_ops_prs:
  - PR-003 (live Linux kernel >=6.7 + GPU vLLM cluster run via scripts/smoke/linux_vllm_smoke.sh; Colab L4 host is kernel 6.6.159+ without vllm)
ci_status: "green on main"
published_versions:
  crates_io: "0.1.1 (durer, durer-commitd, durer-sandbox) via zero-secret OIDC Trusted Publishing"
  pypi: "0.1.1 (durer) via zero-secret OIDC Trusted Publishing"
release_notes: "Zero-secret OIDC Trusted Publishing is configured for both PyPI (GitHub environment `pypi`, `pypa/gh-action-pypi-publish`) and crates.io (`durer`, `durer-commitd`, `durer-sandbox`; GitHub environment `crates`, `rust-lang/crates-io-auth-action`). release.yml is idempotent (skips already-published versions)."
---

# Dürer Fleet Handoff & Autonomous Worker Protocol

This file is the canonical cold-start state record for any autonomous coding agent (e.g., Grokbot) or human engineer resuming work on `durer`.

---

## 1. Cold-Start Resume Protocol

1. Read `docs/FLEET_HANDOFF.md` (this file), `docs/ROADMAP.md`, and `docs/specs/README.md`.
2. Inspect `git status -s` and `git log -n 5 --oneline`.
3. `v0.1.1` is released to PyPI, crates.io, and GitHub Releases via zero-secret OIDC Trusted Publishing. Remaining hardware ops item: `PR-003` (live Linux `>= 6.7` + GPU vLLM cluster verification via `scripts/smoke/linux_vllm_smoke.sh`). See `docs/ROADMAP.md`.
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
   - `durer-commitd` depends on `durer = { version = "0.1.1", path = "../durer" }`.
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

## 4. Complete Module Map (Phases 1–6)

- **Ring 0 Rust (`daemon/`)**: `durer` (`protocol.rs`, `witness.rs`, `merkle.rs`), `durer-commitd` (`peercred.rs`, `vllm_tx.rs`, `mock_vllm.rs`, `server.rs`), `durer-sandbox` (`landlock.rs`, `seccomp.rs`, `cgroup.rs`, `runner.rs`).
- **Phase 1 Sync & Registry**: `durer/arch_registry/registry.py`, `durer/sync_plugins/{_blake3,verl_delta_sharded,vllm_lora_receipt_resolver}.py`, `durer/cli.py`.
- **Phase 2 Formal Gate**: `formal_lean/DurerVerify/{Challenge,ModularLipschitz,NullSpaceFP32,FastPathKL}.lean`, `deploy/docker/Dockerfile.lean4`, `durer/prover_agent/{static_gate,lsp_mcp_loogle,pantograph_mcts,witness_signer}.py`.
- **Phase 3 Substrates & Manifolds**: `durer/substrates/{perceiver_d2l,tinylora_svf,evoedit_fp32,codelora_wise}.py`, `durer/meta_learn/manifold_optim.py` (`ns5_polar`, `muon_ogd_step`, `stiefel_landing_step`, `SOAPOptimizer`).
- **Phase 4 Meta-Eval & MechDiff**: `durer/meta_eval/{pvg_stackelberg,azr_stp_selfplay,meta_rewarding}.py`, `durer/meta_eval/mech_diff/auditor.py` (`MechEvalWitnessSigner`).
- **Phase 5 Equivariance, Sleep & Speculative**: `durer/meta_learn/{gmt_hybrid,pylo_elo}.py`, `durer/substrates/{sleep_consolidate,spec_coeval}.py`.
- **Phase 6 Ring-3 Harness & Edge Rail**: `durer/harness/micro_harness.py`, `durer/adapters/edge_rail.py`.
- **Real Training, Tasks, Splits & Orchestration (`durer/tasks/`, `durer/train/`, `durer/loop/`)**:
  - `durer/tasks/`: `Task` protocol & registry (`base.py`, `gsm8k.py`, `arithmetic.py`).
  - `durer/train/`: `device.py`, `splits.py`, `power.py`, `kl.py`, `grpo_math.py`, `tinylora_torch.py`, `eval_gsm8k.py`, `grpo.py`, `select_checkpoint.py`, `gate.py`, `multiseed.py` (with `gsm8k.py` as thin re-export).
  - `durer/loop/`: `LoopLedger` (`state.py`) and `run_loop` (`runner.py`), exposed as `durer loop --config ... [--resume] [--dry-run]`.
  - **Trained adapter receipts & polish**: `durer verify-receipt --pubkey ... --adapter-dir ...` (`durer/sync_plugins/adapter_attestation.py`, `ADR-0009`), `certificate.py` (`--certificate {none,lean}`), `scripts/smoke/linux_vllm_smoke.sh`, and `make launch-check`.
- **Reference implementations (NumPy)**: `durer/substrates/`, `durer/meta_learn/`, `durer/meta_eval/`, `durer/harness/micro_harness.py`.
- **Deployment Isolation (`deploy/`)**: `deploy/docker/{Dockerfile.ring0,Dockerfile.python,Dockerfile.lean4,seccomp-ring3.json,docker-compose.yml}`, `deploy/k8s/{kustomization,namespaces,runtime-classes,network-policies,workloads}.yaml`.

---

## 5. Training on this Mac / Google Colab Offload Policy

- **Offload Heavy GPU Work**: Do NOT run heavy model training or 500-item evaluations on the local Mac laptop without explicit user permission. Offload heavy training/evals to **Google Colab** on the user's personal Google account using `scripts/colab/run_job.sh` (fetch the repo via tarball `https://github.com/david-engelmann/durer/archive/refs/heads/main.tar.gz`, NOT `git clone`, due to SHA-256 Git format).
- **No Work `gcloud` / Paid Cloud**: Never run jobs against the local `gcloud` CLI config (authenticated to `david@beatgig.com` / project `beatgigtest`) or spin up paid cloud resources.
- **macOS 14 MPS Guard**: `pyproject.toml` automatically caps `torch<2.15` on Darwin Kernel 22/23 via `platform_version` markers (`2.7.1..2.14.1` pass MPS bfloat16 forward+backward; `2.15.0` crashes on macOS 14.6). `scripts/devenv/constraints-macos14.txt` remains as a fallback.
- **Judge Backend Preference**: For `PR-018` meta-evaluation, prefer free Gemini API calls from the user's AI account when available, or OpenAI/Claude APIs.
- **Environment & Experiment Logs**: See [`docs/fleet/DEVENV_REPORT.md`](fleet/DEVENV_REPORT.md) and [`docs/fleet/TRAINING_RESULTS.md`](fleet/TRAINING_RESULTS.md).
