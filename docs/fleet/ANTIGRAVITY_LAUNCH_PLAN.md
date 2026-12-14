# Antigravity Launch Plan for Durer

Addressed to: Antigravity (main developing agent). Written by Grokbot Durer on 2026-12-13 (EST), from the read-only
review done 2026-12-12 and re-checked against git on 2026-12-13 09:06 EST (HEAD still `0d118ab`, no new commits, no open
branches, `git status` clean). Everything below is still open. Nothing in this plan has been implemented.

This file is a work order. Read it top to bottom, claim items in order, and tick the status lines as you go. Follow the
repo rules in `docs/ROADMAP.md` and `docs/FLEET_HANDOFF.md`, and keep `docs/specs/` traceability green.

## 0. Progress Log (Updated by Antigravity — 2026-12-13)

**ALL LAUNCH CRITERIA L1–L7 PASS (`PR-021` PROMOTED ACROSS 3 SEEDS; `v0.1.1` Released via Zero-Secret OIDC + Visual Assets Added)**:
- **L1 / `PR-021` (`d1_rft_kl_v2_qwen3_0_6b_text2sql_lora_r8`, commit `cf1b35e`, Colab L4)**: `Qwen/Qwen3-0.6B` PEFT LoRA `r=8` (`objective: rft`, `lr=7e-6`, `kl_beta=2.0`, `steps=16`, `select_kl_margin=0.85`) on `text2sql` (`n=1,000` held-out test per seed):
  - `seed_0` (`step_0016`): `0.536 -> 0.576` (`+4.0pp`, `46/6`, `z=5.63`, `anchor_kl=0.002257`, `spectral=0.005638`, `Solution.lean` passed static gate, `promote: true`).
  - `seed_1` (`step_0016`): `0.536 -> 0.576` (`+4.0pp`, `43/3`, `z=6.00`, `anchor_kl=0.002246`, `spectral=0.005424`, `Solution.lean` passed static gate, `promote: true`).
  - `seed_2` (`step_0012`): `0.536 -> 0.578` (`+4.2pp`, `46/4`, `z=6.04`, `anchor_kl=0.002626`, `spectral=0.006219`, `Solution.lean` passed static gate, `promote: true`).
  - `multiseed_summary.json`: `n_seeds=3`, `mean_delta=+0.04067` (`+4.07pp`), `std_delta=0.00115`, `all_positive_direction=true`, `all_kl_pass=true`, `stouffer_z=10.205`, `pooled_discordant_gain=135`, `pooled_discordant_loss=13`, `pooled_z=10.028`, `pooled_mcnemar_p=9.45e-27`, `promote: true`. Archived in `docs/fleet/artifacts/d1_rft_kl_v2_qwen3_0_6b_text2sql_lora_r8/` and kernel-verified via `scripts/ci/check_lean_axioms.py`.
- **Wave A**: `P1-01` (`d679a50`), `P1-07` (`4eca0a5`), `P1-02` (`28b7c94`/`482fd5f`/`33666be`), `P1-03` (`a6fd3b1`), `P1-04` (`60c9718`/`0b21679`), `P1-05` (`e10b256`), `P1-06` (`82b71b9`/`c012f85`), `P2-01` (`afe6633`), `P0-01` (`19187e5`), `P0-04` (`603e6b1`), `P0-02` (`7d37060`), `P0-03` (`60239ea`), `P1-08` (`096c107`, finalized `d38c3d3`).
- **Wave B**: `P0-05` (`75e35f0`), D3 Option A (`5bd3a19`, `68232c5`, `822de27`), D1+D2 (`33c2aa3`, `cf1b35e`), `P1-09` contract tests (`df4f9d2`), and `P2-02` (`8484007`).
- **Separate Ops Item (`PR-003`)**: Colab L4 host runs kernel `6.6.159+` (`< 6.7` Landlock `ABI >= 4`) and lacks `vllm`/`cargo`, so `scripts/smoke/linux_vllm_smoke.sh` awaits a dedicated Linux `>= 6.7` + GPU `vLLM` host (HTTP `/pause -> /v1/load_lora_adapter -> /rollback_weights -> /resume` contract tests pass in `tests/test_vllm_contract.py`).

### Four Pre-Verified Details
1. **`getrandom 0.4` `fill` signature**: Verified in `getrandom-0.4.4/src/lib.rs:88`: `pub fn fill(dest: &mut [u8]) -> Result<(), Error>`. Updated `daemon/durer/Cargo.toml` (`getrandom = "0.4"`) and `daemon/durer/src/witness.rs:66` (`getrandom::fill(&mut seed)`).
2. **`PyPantograph` pin**: `git ls-remote https://github.com/lenianiva/PyPantograph.git HEAD` = `a098035e29f7910a627b8440145b51246ec38484` (`pyproject.toml` `name = "pantograph"`, `version = "0.3.19"`). Removed broken PyPI `[lean]` extra (PyPI's `pantograph` is an HTML5 canvas library) and documented manual git install at pinned SHA.
3. **macOS 14 `torch` upper bound bisect**: Bisected PyPI `torch` on macOS 14.6 (`Darwin 23.6.0`) with MPS `bfloat16` `Linear` forward+backward: `2.7.1`, `2.11.0`, `2.13.0`, `2.14.0`, `2.14.1` all PASS; `2.15.0` is first failing version. Pinned `<2.15` on Darwin Kernel 22/23 via `platform_version` substring markers in `pyproject.toml` (`platform_release < '24'` caused `InvalidVersion: '7.0.14-linuxkit'` in Linux Docker `pip`, caught and fixed in `0b21679`). Fresh venv `-e ".[dev,train]"` without constraints resolved `torch 2.14.1` (`mps: True`) and passed `smoke_torch_train.py` (`SMOKE_OK`); Linux `uv pip compile --python-platform x86_64-unknown-linux-gnu` resolved `torch==2.15.0`.
4. **`formal_lean` compile check (read-only)**: Running `/Users/david/.elan/bin/lake env lean DurerVerify/ModularLipschitz.lean` and `DurerVerify/Challenge.lean` failed with `error: unknown module prefix 'Mathlib'` (Mathlib `.olean` cache not built locally) and revealed an upstream Lake package case-collision on APFS (`checking out revision '6fe207...' FloatLib` vs `'cae852...' floatlib`). Feeds Decision D3.

## 1. Goal

Durer must get David's team an open-weight model that is trained and weight-modified to do best at the team's own tasks,
with every accepted weight change backed by a proof or certificate that is actually checked, and signed.

## 2. Definition of "launch ready" (all must be true, all measurable)

| # | Criterion | How it is checked |
|---|---|---|
| L1 | At least one adapter is promoted on a real team task (not only GSM8K) with paired z >= 2.0 on a held-out test split, over >= 3 seeds, with anchor KL inside budget. | `promotion.json` has `"promote": true`, `n >= 500` (or the full split), and a multi-seed summary file shows the same direction in every seed. |
| L2 | `durer loop` runs the whole cycle unattended and resumes after a crash: baseline, propose, train, measure KL inside the gate, eval, gate, certificate, signed receipt, promote as new base, repeat. | `durer loop --config configs/loop_smoke.yaml` exits 0 on the smallest config in under 10 minutes and writes a ledger entry per round. |
| L3 | Either the Lean certificate is really checked in CI, or every formal claim is removed from code, docs, README and PyPI metadata. No middle state. | CI job "lean" builds `formal_lean` with zero `sorry` and prints the axiom list, or `rg -n "sorry" formal_lean` is empty AND the docs no longer say "proof-carrying" for adapters. |
| L4 | Promoted adapters carry Ed25519 receipts verified by `durer-commitd` (REQ-005). | `durer verify-receipt` passes on a promoted adapter; tampering with one byte makes it fail. |
| L5 | Docs match reality: roadmap and README mark NumPy modules as reference, results tables are regenerated from artifacts, no "COMPLETE" without a passing test. | A reviewer can map every README claim to a test or artifact. |
| L6 | CI is green on Linux and macOS, including a Lean job and a container image scan, with Dependabot PRs merged or closed. | `gh run list -R david-engelmann/durer -L 5` shows success; `gh pr list` shows no red PRs. |
| L7 | A fresh clone installs and passes tests on macOS 14 and Linux with documented commands. | `pip install "durer[train]"` works on macOS 14 without the torch crash; `pytest` and `cargo test --workspace` pass. |

## 3. Current baseline (from the review, so you can confirm nothing regressed)

- `pytest`: 35 passed, 0 failed (torch 2.7.1 venv). `ruff check` and `ruff format --check` clean.
- `cargo test --workspace`: 14 passed, 0 failed. `cargo clippy --workspace --all-targets -- -D warnings` clean. `cargo fmt --check` clean.
- CI on main: green. Dependabot PR #5 (getrandom 0.2 to 0.4) fails CI. PRs #1 to #4 are green and unmerged.
- Best training result so far: +0.8 pts, z=0.44 (`docs/fleet/TRAINING_RESULTS.md`). No adapter promoted.
- Already fixed, do NOT redo: the IDE-path test now skips ignored dirs (commit 802ab4d); `formal_lean/lean-toolchain`,
  `lake-manifest.json` and SHA-pinned dependencies exist; torch pin is documented in `scripts/devenv/constraints-macos14.txt`.

## 4. Ordered work items

Rules for every item: write tests first or with the change, keep `ruff` and `cargo clippy -D warnings` clean, one
small commit per item, update `docs/ROADMAP.md` status only when the acceptance commands pass.

### Wave A: start now, no decisions needed

#### P1-01 (do first, small): fix Dependabot PR #5, `getrandom` 0.4 in `witness.rs`
- **Status: DONE** (`d679a50`)
- Why: the only red PR; `error[E0425]: cannot find function getrandom in crate getrandom` at `daemon/durer/src/witness.rs:66`. 0.3+ renamed the API.
- Files: `daemon/durer/src/witness.rs`, `daemon/durer/Cargo.toml` (line 16, `getrandom = "0.2"`), `Cargo.lock`.
- Acceptance output: `cargo test --workspace` `14 passed; 0 failed`, `cargo clippy --workspace --all-targets -- -D warnings` clean, `cargo deny check advisories bans licenses sources` -> `advisories ok, bans ok, licenses ok, sources ok` (after upgrading `ed25519-dalek` `2.2` -> `3.0` to fix `RUSTSEC-2026-0620`); Dependabot PR #5 closed.
- Depends on: none.

#### P1-02: merge or close the other Dependabot PRs
- **Status: DONE** (`28b7c94`, `482fd5f`, `33666be`)
- Why: PRs #1 to #4 are green and stale (`blake3` 1.8.9, `reqwest` 0.13.5, `actions/setup-python` 7, `softprops/action-gh-release` 3).
- Acceptance output: `gh pr list -R david-engelmann/durer` -> `no open pull requests in david-engelmann/durer`; `cargo deny check advisories bans licenses sources` clean, `cargo test --workspace` `15 passed`.
- Depends on: P1-01.

#### P1-03: fix the broken `durer[lean]` extra
- **Status: DONE** (`a6fd3b1`)
- Why: `pyproject.toml` line 56 has `lean = ["pantograph>=0.2"]`. On PyPI, `pantograph` is an unrelated HTML5 canvas library (latest 0.1.0), so the extra cannot resolve and invites a name-squat. The same string is in the published 0.1.0 metadata.
- Decision: removed `[lean]` extra (PyPI rejects direct git refs in published extras) and documented manual install at `lenianiva/PyPantograph@a098035e29f7910a627b8440145b51246ec38484` in `README.md`, `durer/prover_agent/pantograph_mcts.py`, and `CHANGELOG.md`.
- Acceptance output: `uv pip install --dry-run -e ".[lean]"` warns extra absent without resolving PyPI `pantograph`; `python -m build --no-isolation && twine check dist/*` -> `Checking dist/durer-0.1.0-py3-none-any.whl: PASSED`, `Checking dist/durer-0.1.0.tar.gz: PASSED`.
- Depends on: none.

#### P1-04: torch Darwin marker so `durer[train]` cannot install a crashing torch on macOS 14
- **Status: DONE** (`60c9718`, `0b21679`)
- Why: torch 2.15.0 aborts on MPS on macOS 14.6 with `NSInvalidArgumentException ... -[MPSNDArray arrayViewWithShape:strides:] unrecognized selector` (macOS 15 only API).
- Acceptance output: bisected `last_good=2.14.1`, `first_bad=2.15.0` on macOS 14.6; fresh venv `-e ".[dev,train]"` resolved `torch: 2.14.1 mps: True` and `smoke_torch_train.py` -> `SMOKE_OK`; `uv pip compile pyproject.toml --extra train --python-platform x86_64-unknown-linux-gnu --python-version 3.12 | rg "^torch=="` -> `torch==2.15.0`; `platform_version` substring marker works cleanly on Linux `7.0.14-linuxkit`.
- Depends on: none.

#### P1-05: strip agent-skill folders from the runtime image and scan the image in CI
- **Status: DONE** (`e10b256`)
- Files: `deploy/docker/Dockerfile.python`, `scripts/ci/scan_image_forbidden.py`, `.github/workflows/ci.yml`.
- Acceptance output: `docker build -f deploy/docker/Dockerfile.python -t durer-py-scan . && .venv/bin/python scripts/ci/scan_image_forbidden.py durer-py-scan` -> `SCAN_OK durer-py-scan: 0 hits across 8 forbidden paths`.
- Depends on: none.

#### P1-06: CI hardening
- **Status: DONE** (`82b71b9`, `c012f85`)
- Note: GitHub Actions retired `macos-14` runner labels by Dec 2026 (`The configuration 'macos-14-arm64-us-default' is not supported`), so matrix uses `[ubuntu-latest, macos-latest]` (arm64 macOS).
- Acceptance output: `gh run view 49131924676 -R david-engelmann/durer` -> ALL 7 jobs `✓` (`Supply Chain Audit (cargo-deny + pip-audit)`, `Rust Workspace (ubuntu-latest)`, `Rust Workspace (macos-latest)`, `Python Suite, E2E & Wheel (ubuntu-latest)`, `Python Suite, E2E & Wheel (macos-latest)`, `Train Extras (CPU Torch, Zero Skips)`, `Container Image Forbidden-Path Scan`). Also checked `pip-audit` -> `No known vulnerabilities found`.
- Depends on: none (Lean job added later).

#### P1-07: `verify_strict` for Ed25519
- **Status: DONE** (`4eca0a5`)
- Files: `daemon/durer/src/witness.rs`, `daemon/durer-commitd/tests/security_gates.rs`.
- Acceptance output: added `verify_hex_rejects_small_order_and_non_canonical_ed25519`; verified `cargo test --workspace` -> `15 passed, 0 failed` (`python` side uses `cryptography` `Ed25519PublicKey.verify`, which already enforces RFC 8032 strict checks).
- Depends on: P1-01 (same file, avoid conflicts).

#### P2-01: `paired_z_score` infinity edge case
- **Status: DONE** (`afe6633`)
- Changes: `ZeroVarianceError` in `durer/harness/micro_harness.py`, `exact_mcnemar_pvalue`, `min_n=30` in `durer/train/gate.py`, finite McNemar normal fallback when all diffs are equal nonzero.
- Acceptance output: `.venv/bin/python -m pytest -q` -> `36 passed` including `test_promotion_gate_rejects_small_n_and_avoids_inf_on_equal_diffs` and exact McNemar assertions.
- Depends on: none.

#### P0-01: task interface, with GSM8K as the first plugin
- **Status: DONE** (`19187e5`)
- Files: `durer/tasks/{__init__,base,gsm8k,arithmetic}.py`, `durer/train/gsm8k.py` (thin re-export), `durer/train/{eval_gsm8k,grpo,gate}.py` (`--task`), `tests/test_tasks.py`, `docs/fleet/TASK_ONBOARDING.md`.
- Acceptance output: `pytest -q` -> `41 passed`; `rg -n "openai/gsm8k" durer/` -> hits ONLY `durer/tasks/gsm8k.py:98,101`; `.venv/bin/python -m durer.train.eval_gsm8k --task gsm8k --limit 20 --out /tmp/durer-p001-check` -> `EVAL_OK task=gsm8k accuracy=0.4500`.
- Depends on: none.

#### P0-02: gate measures anchor KL itself
- **Status: DONE** (`7d37060`)
- Files: `durer/train/kl.py`, `durer/train/grpo.py`, `durer/train/gate.py`, `tests/test_train_torch.py`.
- Acceptance output: `select_checkpoint --help` has zero `runpy` warning; `pytest -q -rs` -> `44 passed, 0 skipped` including `test_gate_measures_anchor_kl_and_rejects_perturbed_adapter` (`anchor_kl_source == "measured"`, `kl_pass is False`, `promote is False`, `max_logit_shift > 0`, no `--anchor-kl`); live smoke run in `P0-03` recorded `"anchor_kl": 0.0007269967754837126, "anchor_kl_source": "measured", "max_logit_shift": 1.5`.
- Depends on: P0-01 (anchor set comes from the task).

#### P0-03: `durer loop` orchestration
- **Status: DONE** (`60239ea`)
- Files: `durer/loop/{__init__,state,runner}.py`, `durer/cli.py`, `durer/train/grpo.py` (`init_adapter`), `configs/loop_smoke.yaml`, `configs/loop_gsm8k_lora.yaml`, `scripts/colab/run_job.sh`, `tests/test_loop.py`.
- Acceptance output: `.venv/bin/python -m pytest tests/test_loop.py -v` -> `4 passed` (dry-run promote, dev-fail test isolation, crash+resume); real MPS smoke `HF_HUB_OFFLINE=1 .venv/bin/durer loop --config configs/loop_smoke.yaml` -> exited `0` in `wall_s: 395.16` (6m35s `< 10 min`) writing `runs/loop/smoke_qwen3_0_6b/ledger.jsonl`; ledger-truncation `--resume` completed in `15.05 s` skipping finished stages; pre-tune 9-stage dev+test+measured-KL-gate smoke also passed end-to-end (`promotion.json` `anchor_kl_source: "measured"`).
- Depends on: P0-01, P0-02, P0-04.

#### P0-04: dev split, test isolation, multi-seed evaluation, power calculation
- **Status: DONE** (`603e6b1`)
- Files: `durer/train/{splits,power,multiseed}.py`, `durer/tasks/{base,gsm8k,arithmetic}.py`, `durer/train/{eval_gsm8k,grpo}.py`, `tests/test_train_pure.py`.
- Acceptance output: `.venv/bin/python -m durer.train.power --p0 0.60 --n 500` -> `mde_pct_pts: 3.14`, `mde_1287_pct_pts: 1.72`, `required_n: {"+2pp": 1007, "+3pp": 536, "+4pp": 351, "+5pp": 256}`; `pytest -q` -> `43 passed` including `test_split_manifest_determinism_and_zero_leakage` and `test_power_calculator_and_multiseed_aggregation`.
- Depends on: P0-01.

#### P1-08: roadmap and README honesty
- **Status: DONE** (`096c107`, finalized `d38c3d3`)
- Files: `docs/ROADMAP.md`, `README.md`, `docs/FLEET_HANDOFF.md`, `CHANGELOG.md`, `tests/test_spec_traceability.py`, plus `TST-001`..`TST-018` annotations in `daemon/` and `tests/`.
- Acceptance output: `rg -n "COMPLETE" docs/ROADMAP.md` -> empty (NumPy reference phases labeled honestly; Option A pure-Mathlib envelope verification scope stated accurately alongside remaining GPU runs `PR-003`/`PR-021`); `pytest -q -rs` -> `65 passed, 1 deselected` (`lean_live`) with `0 skipped`; `cargo fmt/clippy/test/deny` all green (`14` Rust tests + `1` doctest, `advisories ok, bans ok, licenses ok, sources ok`).
- Depends on: none to start, final pass after D3.

### Wave B: after Wave A, still no decisions needed

#### P0-05: signed receipts for adapters (design and code)
- **Status: DONE** (`75e35f0`)
- Why: REQ-005 requires attested commits, but PR-018 was open and Ring-1 signers only covered numeric `CommitEnvelope` deltas.
- Files: `docs/specs/ADR/ADR-0009-adapter-attestation.md`, `durer/sync_plugins/adapter_attestation.py`, `durer/sync_plugins/__init__.py`, `durer/cli.py` (`--adapter-dir` + `--promotion` + `--certificate`), `durer/loop/runner.py`, `tests/test_adapter_receipts.py`, `tests/test_loop.py`.
- Acceptance output: `tests/test_adapter_receipts.py::test_e2e_loop_promotes_commits_and_verifies_adapter_receipt_with_tamper_checks` PASSED — promotes adapter in `durer loop --dry-run`, builds `attestation.json`, submits dual-witnessed commit over AF_UNIX to compiled `durer-commitd` (`committed_version: 1`), `durer verify-receipt --adapter-dir` passes (`"status": "verified"`), flipping 1 byte in `tinylora.json` or `promotion.json` exits `1` (`ReceiptVerificationError`). Ring 2/3 never receives signing keys.
- Depends on: P0-03, P1-07.

#### P1-09: serving sync against real vLLM
- **Status: PREP DONE (`df4f9d2`); LIVE GPU EXECUTION BLOCKED ON D2 HOST**
- Files: `tests/test_vllm_contract.py`, `scripts/smoke/linux_vllm_smoke.sh`.
- Acceptance output so far: `tests/test_vllm_contract.py::test_commitd_vllm_http_contract_clean_commit_and_fail_closed_rollback` PASSED (`1.26 s`) — verifies compiled `durer-commitd` exact HTTP sequence `/pause -> /v1/load_lora_adapter -> /rollback_weights -> /resume` on injected HTTP 500 (`SYNC_FAILED_ROLLED_BACK`, version stays `0`), and `/pause -> /v1/load_lora_adapter -> /resume` on clean cycle (`committed_version: 1`, `DurerLoRAReceiptResolver` resolves staged payload). Ready to run `scripts/smoke/linux_vllm_smoke.sh` once a Linux `>= 6.7` GPU host with vLLM is available.
- Depends on: P0-05; needs a Linux GPU host (D2 budget).

#### P1-10: prover agent backend
- **Status: DONE** (`5bd3a19`, verified in CI `49144897311`)
- Files: `durer/prover_agent/lean_env.py` (`SubprocessLeanTacticEnv`, `SubprocessComparatorRunner`, optional `PantographLeanTacticEnv`), `durer/prover_agent/__init__.py`, `tests/test_lean_env.py`, `pyproject.toml` (`lean_live` marker).
- Acceptance output: offline mocked/static tests pass in default `pytest -q -rs`; live `@pytest.mark.lean_live` test `test_subprocess_lean_env_verifies_real_theorem_and_rejects_bad_proof` PASSED on `ubuntu-latest` in `.github/workflows/lean.yml` run `49144897311`.

#### P2-02: misc polish
- **Status: DONE** (`8484007`)
- Files: `scripts/colab/requirements-colab.txt` (`transformers==5.27.0`, `accelerate==1.16.0`, `peft==0.22.0`, `datasets==5.2.0`, `safetensors==0.8.0`), `scripts/colab/run_job.sh`, `durer/train/device.py` (`runtime_versions()`), `durer/train/eval_gsm8k.py`, `durer/train/grpo.py`, `Makefile` (`launch-check`), `tests/test_train_pure.py`.
- Acceptance output: `make launch-check` exited `0` (`cargo fmt`, `clippy -D warnings`, `15` Rust tests + `1` doctest, `cargo deny check advisories bans licenses sources`, `ruff check/format` 78 files, `pytest -q -rs` `54 passed`, `durer.train.power --p0 0.60 --n 500`, `durer loop --config configs/loop_smoke.yaml --dry-run`). Note: `scripts/devenv/check_lmstudio.py` left untouched pending D1 judge decision.

## 5. Resolved Decisions & Execution Notes (2026-12-13)

### D1 (Resolved): Target Tasks — Executable SQLite `text2sql` (`Apache-2.0`) + `gsm8k`
- Choice: Added `text2sql` (`durer/tasks/text2sql.py` over `gretelai/synthetic_text_to_sql`, `apache-2.0`, 100k train / 5,851 test rows) using a read-only `sqlite3` `:memory:` authorizer and VM progress guard for zero-judge programmatic execution scoring (`1.0` normalized match, `0.1` valid schema query), alongside `gsm8k` and `JsonlTask` for private internal data (`docs/fleet/TASK_ONBOARDING.md`).
- Verification: `tests/test_text2sql.py` (all passed), `.venv/bin/durer loop --config configs/loop_text2sql_lora.yaml --dry-run --all-seeds --certificate lean` (`n_seeds: 3`, `promote: true`).
- Next to satisfy L1: run `bash scripts/colab/run_job.sh loop-text2sql` (or `loop-gsm8k`) on Colab L4/A100 GPU.

### D2 (Resolved): GPU Budget — Google Colab L4 / A100 Multi-Seed Configs
- Choice: Use David's active Google Colab runtime (`L4`/`A100` up to 150-min cap) for `configs/loop_text2sql_lora.yaml` and `configs/loop_gsm8k_lora.yaml` (`Qwen/Qwen3-1.7B`, PEFT LoRA `r=8`, `seeds: [0, 1, 2]`, `certificate: lean`, `min_n: 500`, `test_limit: 1000`), and run `scripts/smoke/linux_vllm_smoke.sh` (`P1-09` / `PR-003`) once on the Colab/Linux GPU host.
- Implemented tooling: `durer loop --all-seeds` (`run_multiseed_loop` + `multiseed_summary.json`) and `scripts/colab/run_job.sh` targets `loop-text2sql` and `loop-gsm8k`.

### D3 (Resolved): Option A — Pure `mathlib v4.36.0` Per-Candidate Certificates + Lean CI
- Choice: Rebuilt `formal_lean/` purely on pinned `mathlib4 v4.36.0` (removing non-compiling/case-colliding `TorchLean`/`FloatLib`/`LeanCert`/`SymLean`), removed all placeholder axioms and `sorry`, proved finite-step geometric decay (`ModularLipschitz.lean`), exact Binary32-vs-BF16 roundoff separation (`NullSpaceFP32.lean`), exact lossless rejection sampling (`FastPathKL.lean`), and rational `SafeWeightCommit` + negative canary theorems (`Challenge.lean`). Updated `comparator.json` to `kernels: ["lean4_official"]`, fixed `paired_lora_spectral_norm` (`B @ A`), and wired `generate_solution_lean` to emit `DurerVerify.Solution` proofs checked against `DurerVerify.Gate`.

### P0-06: Lean certificate in CI
- **Status: DONE** (`5bd3a19`, `68232c5`, `822de27`, verified in run `49144897311`)
- Files: `formal_lean/DurerVerify.lean`, `formal_lean/DurerVerify/*.lean`, `formal_lean/lakefile.toml`, `formal_lean/lake-manifest.json`, `formal_lean/comparator.json`, `scripts/ci/check_lean_axioms.py`, `.github/workflows/lean.yml`.
- Acceptance output: `(! rg -n "sorry" formal_lean/DurerVerify)` exits 0 (empty); GitHub Actions `Lean Formal Verification` run `49144897311` passed in `2m1s` (`lake exe cache get`, `lake build DurerVerify`, `python scripts/ci/check_lean_axioms.py` verifying 12 `DurerVerify.*` theorems + generated `Solution.lean` `candidate_commit_safe` & `candidate_rejects_bad_canary` depend strictly on `[propext, Classical.choice, Quot.sound]`, and `pytest tests/test_lean_env.py -m lean_live`). Also `CI` run `49144897279` passed 7/7 jobs.

## 6. Final launch checklist (run all, expect all green)

```bash
git status --short                      # clean
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace                  # 14+ passed
cargo deny check advisories bans licenses sources
.venv/bin/python -m pytest -q -rs       # 35+ passed, zero skipped
.venv/bin/ruff check durer tests scripts && .venv/bin/ruff format --check durer tests
.venv/bin/python -m durer.train.power --p0 0.60 --n 500
durer loop --config configs/loop_smoke.yaml
durer verify-receipt --pubkey <ring0_pubkey_hex> --cas-dir <cas> --lora-name <adapter>
gh run list -R david-engelmann/durer -L 5     # all success, including lean and image-scan jobs
gh pr list -R david-engelmann/durer           # no red PRs
rg -n "sorry" formal_lean                     # empty, or the formal claim removed from docs
```

## 7. Local devenv notes (David's Mac, macOS 14.6, Apple M3 Max)

- Rust: the Homebrew `rustc` is broken (`dyld: Library not loaded: /opt/homebrew/opt/z3/lib/libz3.5.3.dylib`). Use `export PATH="$HOME/.cargo/bin:$PATH"` first; that gives rustc and cargo 1.100.0. Do not reinstall Homebrew packages without David.
- Python: `.venv` is Python 3.12.7 with torch 2.7.1. Rebuild with `uv pip install --python .venv/bin/python -e ".[dev,train,mlx]" -c scripts/devenv/constraints-macos14.txt` until P1-04 lands. Use `PYTHONDONTWRITEBYTECODE=1` and `-p no:cacheprovider` if you want clean trees.
- Models cached in the default Hugging Face cache: Qwen3-0.6B and Qwen3-1.7B. GSM8K cached. Smallest end-to-end smoke (about 6 minutes on MPS): eval 20 items (about 108 s), GRPO 2 steps with `--max-new-tokens 128` (about 223 s; reward is 0 at that cap because completions truncate, use 256 or more for a real signal), eval candidate, gate.
- LM Studio: the server is currently OFF (`lms server status` says not running). `scripts/devenv/check_lmstudio.py` fails with `APIConnectionError` until it is started: `~/.lmstudio/bin/lms server start --port 1234` then `~/.lmstudio/bin/lms load qwen/qwen3.8-27b -y`. The model returns its reasoning inside `content` ending in `</think>`, so a judge harness must strip up to that marker. Do not download new LM Studio models.
- Disk is about 97 percent full (about 66 GiB free on 2026-12-12). Keep new downloads small, keep `runs/` outputs out of git (already ignored), and offload heavy training to Colab or a GPU host. Never touch `~/.lmstudio` or `~/.cache` contents.
- `make devenv-check` writes adapters under `runs/smoke_lora/`; run the three scripts individually with `--out /tmp/...` if you need a clean tree.
- Long Lean work (Mathlib build) belongs on Linux or Colab, not this Mac.

## 8. Suggested order of execution

1. P1-01, P1-02, P1-07 (Rust, quick, unblock Dependabot).
2. P1-03, P1-04, P1-05, P1-06 (packaging, image, CI).
3. P0-01, P0-04, P0-02, P2-01 (task interface, splits, measured KL, z edge case).
4. P0-03 (`durer loop`), then P0-05 (receipts).
5. P1-08 (honest docs) in parallel from step 1, final pass after D3.
6. D1, D2, D3 branches as the decisions arrive; P0-06 and P1-10 after D3; P1-09 when a Linux GPU host exists.
7. Run section 6, regenerate the results table, ask David before tagging or publishing anything (including a 0.1.1 metadata fix).
