---
schema: durer-fleet-handoff-v1
updated_utc: "2026-12-10T22:05:00Z"
repo: "https://github.com/david-engelmann/durer"
local_path: "/Users/david/personal/rsi-tinker"
default_branch: main
git_object_format: sha256
current_phase: "Phase 2 & Phase 3 Core Shipped"
completed_prs:
  - PR-001
  - PR-004
  - PR-007
next_pr_id: PR-002
ci_status: "green (run 48656613618 on 5337a44; verify latest push after commit)"
published_versions:
  crates_io: "pending_publish (durer, durer-commitd, durer-sandbox verified available)"
  pypi: "pending_publisher_registered (durer -> david-engelmann/durer release.yml env=pypi)"
---

# Dürer Fleet Handoff & Autonomous Worker Protocol

This file is the canonical cold-start state record for any autonomous coding agent (e.g. Grokbot, Claude, Gemini) or human engineer resuming work on `durer`.

---

## 1. Cold-Start Resume Protocol (Read This First)

1. Read `docs/FLEET_HANDOFF.md` (this file), `docs/ROADMAP.md`, and `docs/specs/README.md`.
2. Inspect `git status -s` and `git log -n 5 --oneline`.
3. Select the highest-priority unchecked `[ ]` PR from `docs/ROADMAP.md` (`PR-002`, `PR-005`, `PR-008`, etc.).
4. Check all linked `REQ-*`, `CTR-*`, and `TST-*` contracts in `docs/specs/`.
5. Implement the PR with tests, verify all local gates pass, update `docs/FLEET_HANDOFF.md` + `docs/ROADMAP.md` (`[x]`), commit cleanly, and verify GitHub Actions CI passes.

---

## 2. Hard-Won Environment & Toolchain Invariants

Do **not** waste turns rediscovering these environment specifics:

1. **Git Object Format is `sha256`**:
   - This repository uses `extensions.objectformat=sha256` (64-char commit hashes).
   - **NEVER** use `uses: actions/checkout@v4` in `.github/workflows/*.yml` — it runs `git init` (SHA-1) and fails with exit code `128` (`couldn't find remote ref ...`). Always keep the `git init --object-format=sha256 .` checkout block in `ci.yml` / `release.yml`.
2. **Rust Toolchain Path on Host macOS**:
   - `/opt/homebrew/bin/rustc` on this host has a broken `libz3.5.3.dylib` link. Always prepend `$HOME/.cargo/bin` (`PATH="$HOME/.cargo/bin:$PATH"`) when invoking `cargo` / `rustc` / `rustfmt` / `clippy` / `cargo-deny`.
3. **macOS Unix Socket `sun_path` 104-Byte Limit**:
   - Never bind `AF_UNIX` test sockets inside pytest `tmp_path` (`/private/var/folders/...` exceeds 104 bytes on macOS). Always use `/tmp/durer-*` short temp directories in Python E2E tests.
4. **crates.io Ordered Publishing (`durer-commitd` depends on `durer`)**:
   - `durer-commitd` depends on `durer = { version = "0.1.0", path = "../durer" }`.
   - `cargo package -p durer-commitd` will fail until `durer 0.1.0` is live on `crates.io`.
   - Always publish `durer` first, wait ~30s for index propagation, then publish `durer-commitd` and `durer-sandbox`.
5. **PyPI Trusted Publisher**:
   - Pending publisher `durer` is registered on `pypi.org` (`Owner: david-engelmann`, `Repo: durer`, `Workflow: release.yml`, `Environment: pypi`). The `pypi` environment exists on GitHub (`repos/david-engelmann/durer/environments/pypi`).
6. **Spec Traceability & Zero-IDE-Files Gate (`tests/test_spec_traceability.py`)**:
   - Every `.md` file under `docs/specs/` MUST have canonical YAML frontmatter (`id`, `profile`, `status`).
   - Every `REQ-*` must have `>= 1` `CTR-*`, every `CTR-*` must link to a valid `REQ-*` AND have `>= 1` `TST-*`.
   - **NEVER** create `.agents/`, `.claude/`, `.opencode/`, `.pi/`, `GEMINI.md`, or `AGENTS.md` anywhere in this repo — CI fails immediately if present.
7. **Ruff Cross-Version Formatting**:
   - Ubuntu CI installs latest `ruff`, which can format multiline `assert ..., "msg"` tuples differently from older local `ruff`. Keep `assert` messages assigned to a short variable (`err_msg = ...; assert cond, err_msg`) so `ruff format --check` is identical everywhere.

---

## 3. Exact Verification Commands

```bash
# Rust checks (use $HOME/.cargo/bin on macOS)
PATH="$HOME/.cargo/bin:$PATH" cargo fmt --all -- --check
PATH="$HOME/.cargo/bin:$PATH" cargo clippy --workspace --all-targets -- -D warnings
PATH="$HOME/.cargo/bin:$PATH" RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps
PATH="$HOME/.cargo/bin:$PATH" cargo deny check licenses bans sources
PATH="$HOME/.cargo/bin:$PATH" cargo check --workspace --target x86_64-unknown-linux-gnu
PATH="$HOME/.cargo/bin:$PATH" cargo test --workspace

# Python checks
ruff check durer tests
ruff format --check durer tests
python3 -m pytest -v
python3 -m build --no-isolation --outdir /tmp/durer-dist && rm -rf /tmp/durer-dist build durer.egg-info
```

---

## 4. Current File Inventory & Capabilities

- **Ring 0 Rust (`daemon/`)**:
  - `daemon/durer`: framed strict-JSON RPC (`protocol.rs`), Ed25519 dual-witness verification + `0600` check (`witness.rs`), RFC-6962 `BLAKE3` Merkle + `PersistentLedger` (`merkle.rs`).
  - `daemon/durer-commitd`: `SO_PEERCRED`/macOS/SPIFFE auth (`peercred.rs`), transactional `vLLM` `/pause` → sync / rollback → `/resume` (`vllm_tx.rs`), fault-injectable `mock-vllm` (`mock_vllm.rs`), socket server (`server.rs`). Verified with 1,000 fault-injected sync cycles (`0` corruption).
  - `daemon/durer-sandbox`: Landlock `ABI >= 4` + `EACCES` canary (`landlock.rs`), banned `--best-effort` (`exit 2`), `x86_64`/`aarch64` BPF seccomp blocking `AF_UNIX` & dangerous syscalls (`seccomp.rs`), zero-swap `cgroups v2` (`cgroup.rs`), `bwrap`/Firecracker builders (`runner.rs`).
- **Phase 2 Formal Gate (`formal_lean/` + `durer/prover_agent/`)**:
  - `formal_lean/DurerVerify/{Challenge,ModularLipschitz,NullSpaceFP32,FastPathKL}.lean` + `comparator.json`.
  - `durer/prover_agent/static_gate.py`: AST/lexer gate banning `ℕ` monus `∸`, `sorryAx`, `native_decide`, compiler axioms, notation hijacking, plus IEEE-754 `float32` numerical verifier for all 4 commit invariants + mandatory negative refutation canary.
  - `durer/prover_agent/{lsp_mcp_loogle,pantograph_mcts}.py`: v4.36.0 `Loogle` premise index + Lean 4.9→4.36.0 lemma remapping + 5-round compiler-guided MCTS proof search.
- **Phase 3 Substrates & Manifolds (`durer/substrates/` + `durer/meta_learn/`)**:
  - `durer/substrates/tinylora_svf.py`: `TinyLoRAAdapter` (`u=1..13`, 2–26 B BF16) with strict RL-only regime guard (`validate_tinylora_regime`), plus `SVFAdapter`.
  - `durer/substrates/evoedit_fp32.py`: `EvoEditFP32Branch` recursive thin-SVD null-space projection + Woodbury FP32 side-branch + BF16 quantization leakage simulator + 60% sleep-consolidation trigger.
  - `durer/meta_learn/manifold_optim.py`: `ns5_polar`, `muon_ogd_step` (primal-dual spectral-norm orthogonal descent), and `stiefel_landing_step` (`γ=1/3` retraction-free BLAS3 Stiefel landing).
- **Phase 1 Sync & Registry (`durer/sync_plugins/` + `durer/arch_registry/`)**:
  - Pure-Python standard `BLAKE3`, `verl_delta_sharded.py` (integer-view bit-exact diffing), `DurerLoRAReceiptResolver`, `durer/cli.py`, and 5 Apache-2.0 checkpoint descriptors.
- **Deployment Isolation (`deploy/`)**:
  - `deploy/docker/{Dockerfile.ring0,Dockerfile.python,seccomp-ring3.json,docker-compose.yml}`
  - `deploy/k8s/{kustomization,namespaces,runtime-classes,network-policies,workloads}.yaml` (`kata-fc` on Ring 3, `restricted` PSS, default-deny `NetworkPolicy`).
