---
schema: durer-fleet-handoff-v1
updated_utc: "2026-12-25T17:10:00Z"
repo: "https://github.com/david-engelmann/durer"
default_branch: main
git_object_format: sha256
current_phase: "v1.0.0 Released + Sealed Final Exam + Live vLLM Verified (2026-12-22): Qwen3-1.7B 59.14% -> 64.55% (+5.41 pts, z=6.72, TV=0.0483) vs Qwen3-8B 66.70%; PR-003 DONE (CI landlock_abi=8 + live vLLM 0.35.0 809 ms L4 hot-swap); PR-044 signed packages verified in Drive"
completed_prs:
  - PR-001
  - PR-002
  - PR-003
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
  - PR-042
  - PR-043
  - PR-045
  - PR-046
  - PR-050
  - PR-051
  - PR-053
  - PR-055
  - PR-077
  - PR-078
  - PR-078b
  - PR-079
  - PR-080
  - PR-081
  - PR-082
  - PR-084
  - PR-085
  - PR-087
  - PR-088
  - PR-089
remaining_ops_prs: []
open_roadmap_prs:
  - "PR-043..PR-049 Track L (PR-042, PR-043, PR-045, PR-046, PR-079, PR-003 done; PR-044 signed packages verified in Drive, HF publisher ready, awaiting .safetensors; PR-047 proven on 0.6B AND 1.7B SDPO CoDe-LoRA R1+R3 -> 64.63% test, gsm8k +2.2; PR-049 1.7B final exam done 59.14%->64.55%, 8B training pending; PR-048 second task family PROVEN LIVE on tpl1_novel_dsl 10.80%->52.40%, 208/0)"
  - "PR-052 Track H (Jev pre-screen open; PR-050 and PR-051 done)"
  - "PR-054..PR-070 experiments (PR-053, PR-077, PR-078, PR-078b, PR-079, PR-080 done; see Suggested Sequencing)"
  - "Durer v2.0 (PR-081..PR-091): PR-081/082/084/085/087/088/089 verified live on L4. campaign-v2-compound 4/4 DONE (2026-12-24–25): 3-round SDPO CoDe-LoRA promoted R1+R3 (60.05%->64.30% dev, 59.89%->64.63% sealed test slice 0, +4.74 pts, z=5.48, e=665,511.2, TV=0.0418, gsm8k 76.2%->78.4% +2.2 pts); tpl1_sdpo_r2 held 52.40% at 1.82x speed / 0% trunc (KL rejected 0.6799); v2-spider-transfer DONE (base 60.60%, 1-round SDPO 57.80%, 3-round sdpo-codelora-r3 61.00% / 61.40% repair=1, reversing OOD drop by +3.20 pts); v2-tpl1-sft-sdpo DONE (25-step SFT 10.80%->100.00% 500/500 446/0 in 91.8s, RLVR drift gate honestly flagged KL=1.5475 / TV=0.1329). Remaining: regime-scoped SFT vs RLVR drift caps, PR-044 HF upload, and 16-model trialproof sweep when approved."
  - "trialproof (shipped & live): https://github.com/david-engelmann/trialproof + https://david-engelmann.github.io/trialproof/ (16-model CN/US/EU matrix, bit-exact TPL-1 DSL, 4-SVG zero-CDN site)"
ci_status: "green on main"
published_versions:
  crates_io: "1.0.0 (durer, durer-commitd, durer-sandbox) via zero-secret OIDC Trusted Publishing"
  pypi: "1.0.0 (durer) via zero-secret OIDC Trusted Publishing"
release_notes: "Zero-secret OIDC Trusted Publishing is configured for both PyPI (GitHub environment `pypi`, `pypa/gh-action-pypi-publish`) and crates.io (`durer`, `durer-commitd`, `durer-sandbox`; GitHub environment `crates`, `rust-lang/crates-io-auth-action`). release.yml is idempotent (skips already-published versions)."
---

# Durer project state and contributor checklist

Where the project stands, the repository's build invariants, and the checks to run before a release. The front matter above is machine-readable (`durer-fleet-handoff-v1`, listed in [`ABI_V1.md`](ABI_V1.md)), so a new contributor or an automated agent can pick the work up cold.

---

## 1. Starting cold

1. Read this file, [`ROADMAP.md`](ROADMAP.md) and [`specs/README.md`](specs/README.md).
2. Run `git status -s` and `git log -n 5 --oneline`.
3. `v1.0.0` is tagged and live on PyPI (`durer 1.0.0`), crates.io (`durer`, `durer-commitd`, `durer-sandbox`), and GitHub Releases. The sealed 2,330-row final exam (`TRAINING_RESULTS.md` §13) and live Linux/GPU `vLLM` smoke (`PR-003`, `LINUX_VLLM_SMOKE_LOG.md`) both completed on 2026-12-22. Open work is `PR-044` (HF Hub upload of the two verified Drive packages), `PR-048` (second task family), `PR-049` (`8B` training rung), and optional `kata-fc` K8s smoke. Background reading: [`fleet/JEV_116_DIGEST.md`](fleet/JEV_116_DIGEST.md) and [`fleet/RAY_ECOSYSTEM.md`](fleet/RAY_ECOSYSTEM.md).
4. Run `make launch-check` before any release tag or cluster deployment (section 3).

---

## 2. Repository invariants

1. **The Git object format is `sha256`.**
   - The repository uses `extensions.objectformat=sha256` (64-character commit hashes).
   - Workflows must not use `actions/checkout@v4`; keep the `git init --object-format=sha256 .` checkout block in `ci.yml` and `release.yml`.
2. **macOS limits a Unix socket path to 104 bytes.** Tests bind `AF_UNIX` sockets under `/tmp/durer-*`, not under pytest's `tmp_path`.
3. **crates.io publishing order.** `durer-commitd`, `durer-cli` and `durer-edge` depend on `durer = { version = "1.0.0", path = "../durer" }`. `release.yml` publishes `durer` first, then `durer-commitd` and `durer-sandbox`, retrying each every 30 seconds (up to four tries) until the index has its dependency.
4. **Keyless releases (OIDC Trusted Publishing).**
   - **PyPI (`durer`):** a Trusted Publisher is registered on pypi.org for `david-engelmann/durer`, workflow `release.yml`, GitHub environment `pypi`.
   - **crates.io (`durer`, `durer-commitd`, `durer-sandbox`):** Trusted Publishers are registered for the same repository and workflow, GitHub environment `crates`. `release.yml` mints a short-lived token with `rust-lang/crates-io-auth-action` and revokes it afterwards.
5. **Spec traceability and assistant files** (`tests/test_spec_traceability.py`).
   - Every `.md` file under `docs/specs/` needs YAML front matter with `id`, `profile` and `status`.
   - All 17 `CTR-*` contracts must map to valid `REQ-*` IDs and have at least one `TST-*`.
   - The test fails if `.agents/`, `.claude/`, `.opencode/`, `.pi/`, `GEMINI.md`, `AGENTS.md`, `CLAUDE.md` or `GROK.md` exists in the repository (ignored directories such as `.venv/` are skipped). The container image scan in CI enforces the same list.
6. **Ruff formatting is the same on macOS and Linux** only if long `assert` messages live in a local `err_msg` variable.

---

## 3. Verification

```bash
make launch-check   # cargo fmt, clippy and tests, cargo-deny (advisories included), ruff, pytest,
                    # the power calculator and a dry run of the loop
make check-linux    # cargo check for x86_64-unknown-linux-gnu
make package-check  # cargo package and a Python sdist/wheel build
```

---

## 4. Module map (`v1.0.0`)

- **Rust control plane and PyO3 core (`daemon/`):**
  - `daemon/durer`: `arch_registry.rs`, `attestation.rs`, `curriculum.rs`, `edge_protocol.rs`, `error.rs`, `loop_core.rs`, `mech_safety.rs`, `merkle.rs`, `protocol.rs`, `report.rs`, `rpc_client.rs`, `self_hpo.rs`, `sleep_consolidation.rs`, `spec_governor.rs`, `splits.rs`, `static_gate.rs`, `stats.rs`, `sync_core.rs`, `tasks_eval.rs`, `witness.rs`, with integration tests `tests/{e2e_core,abi_v1}.rs`.
  - `daemon/durer-commitd` (`peercred.rs`, `vllm_tx.rs`, `mock_vllm.rs`, `server.rs`), `daemon/durer-sandbox` (`landlock.rs`, `seccomp.rs`, `cgroup.rs`, `runner.rs`), `daemon/durer-edge` (`lib.rs`, `main.rs`, and `jev.rs` behind the `jev` feature), `daemon/durer-cli` (`src/main.rs`, `tests/cli_integration.rs`), and `daemon/durer-py` (the PyO3 `abi3-py311` extension `durer._native`).
- **Lean 4.36.0 suite (`formal_lean/`):** `DurerVerify/{Challenge,ModularLipschitz,NullSpaceFP32,FastPathKL,CoDeLoRA,MuonOGD,StiefelLanding,PVGStackelberg,MultiLayerLipschitz,TinyLoRASubspace,AnytimeEValue,OffPolicyMasking,MechanisticSafety,SleepConsolidation,MultiRoundEnvelope}.lean`: 15 modules, no `sorry`, 64 theorems whose axioms CI audits (`scripts/ci/check_lean_axioms.py`). Also `deploy/docker/Dockerfile.lean4` and `durer/prover_agent/{static_gate,lsp_mcp_loogle,pantograph_mcts,witness_signer,lean_env}.py`.
- **Python layer (`durer/`):**
  - `durer/sync_plugins/{adapter_attestation,verl_delta_sharded,vllm_lora_receipt_resolver}.py`, `durer/adapters/edge_rail.py`, `durer/arch_registry/registry.py`, `durer/publish.py` (`durer package-adapter`), `durer/cli.py`.
  - `durer/tasks/`: `base.py` (`Task`, `JsonlTask`, the registry), `gsm8k.py`, `text2sql.py` (including `text2sql_heldout`), `sql_worlds.py`, `eval_cone.py`, `vacuity.py`, `jev_rubric.py`, `code_pytest.py`, `arithmetic.py`, `azr_synth.py`.
  - `durer/train/`: `device.py`, `splits.py`, `power.py`, `kl.py`, `grpo_math.py`, `grpo.py`, `tinylora_torch.py`, `eval_gsm8k.py`, `gsm8k.py`, `manifold_torch.py`, `continual_torch.py`, `mech_audit_torch.py`, `spec_coeval.py`, `sleep_torch.py`, `rollout_backend.py`, `select_checkpoint.py`, `gate.py`, `certificate.py`, `multiseed.py`, `arms.py`, `frontier.py`, `merge.py`.
  - `durer/loop/`: `LoopLedger` (`state.py`), `SelfHPOController` (`self_hpo.py`), `Ring1AdapterAuditor` (`witness.py`), `generate_html_report` (`report.py`), `run_loop` (`runner.py`).
- **Frozen `v1.0` ABI and sister-repository interop:** [`ABI_V1.md`](ABI_V1.md) (`mintmark`, `schlieren`, `paraproof`).
- **Deployment (`deploy/`):** `deploy/docker/{Dockerfile.ring0,Dockerfile.python,Dockerfile.lean4,seccomp-ring3.json,docker-compose.yml}` and `deploy/k8s/{kustomization,namespaces,runtime-classes,network-policies,workloads}.yaml`.

---

## 5. Where GPU work runs

- **Google Colab.** Training and full evaluations run on Colab (an L4; an A100 for `8B`), as described in [`fleet/COLAB_RUNBOOK.md`](fleet/COLAB_RUNBOOK.md): the notebook unpacks a bundle of the checkout from Google Drive and runs a queue of jobs unattended. What to run next is the Suggested Sequencing in [`ROADMAP.md`](ROADMAP.md#suggested-sequencing).
- **Not on a laptop.** Training runs and evaluations of 500 rows or more go to a GPU host, not a contributor's laptop, unless a maintainer agrees. A Mac with MPS is for smoke tests.
- **No paid cloud.** Nothing uses a local `gcloud` configuration or starts paid cloud resources.
- **macOS 14 MPS guard.** `pyproject.toml` caps `torch<2.15` on Darwin kernels 22 and 23 through `platform_version` markers: `2.7.1`–`2.14.1` pass an MPS `bfloat16` forward and backward pass, and `2.15.0` crashes on macOS 14.6. `scripts/devenv/constraints-macos14.txt` is the fallback.
- **Results** are recorded in [`fleet/TRAINING_RESULTS.md`](fleet/TRAINING_RESULTS.md).
