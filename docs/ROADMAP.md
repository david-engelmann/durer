# Dürer (`durer`) Engineering Roadmap & Atomic PR Queue

> **Autonomous Fleet Rule:** Claim any unchecked `[ ]` ops/release task below, verify every `REQ-*` / `CTR-*` / `TST-*` link in [`docs/specs/`](specs/README.md), pass all Rust + Python gates locally, and update [`docs/FLEET_HANDOFF.md`](FLEET_HANDOFF.md) before pushing.

## Milestone Overview (M1–M6)

| Phase | Milestone | Core Deliverables | Passing Evidence | Status |
| :--- | :--- | :--- | :--- | :--- |
| **Phase 1** | **M1: Ring-0 Control Plane & 4-Ring Isolation** | `durer`, `durer-commitd`, `durer-sandbox`, `verl_delta_sharded`, `DurerLoRAReceiptResolver`, Docker Compose & K8s (`kata-fc`), `docs/specs/` | [`fault_injection.rs`](../daemon/durer-commitd/tests/fault_injection.rs), [`security_gates.rs`](../daemon/durer-commitd/tests/security_gates.rs), [`confinement_policy.rs`](../daemon/durer-sandbox/tests/confinement_policy.rs), [`test_e2e_phase1_commit.py`](../tests/test_e2e_phase1_commit.py), [`test_isolation_manifests.py`](../tests/test_isolation_manifests.py) | **Integrated** *(tested against `mock_vllm.rs`; live GPU/Linux kernel smoke is `PR-003`)* |
| **Phase 2** | **M2: Lean 4.36.0 Static Gate & Prover Agent** | `ModularLipschitz.lean`, `NullSpaceFP32.lean`, `FastPathKL.lean`, `Dockerfile.lean4`, `durer.prover_agent` (`static_gate`, `lsp_mcp_loogle`, `pantograph_mcts`, `witness_signer`) | [`test_phase2_formal_gate.py`](../tests/test_phase2_formal_gate.py) | **Experimental / Reference** *(statistical gate active; Lean certificate experimental pending D3 — `Challenge.lean` has `sorry` and does not compile standalone)* |
| **Phase 3** | **M3: Multi-Timescale Substrates & Manifolds** | `perceiver_d2l.py` (`D2L`+`SRWM`), `tinylora_svf.py` (`TinyLoRA` 2–26 B + `SVF`), `evoedit_fp32.py`, `codelora_wise.py`, `Muon-OGD`, Stiefel landing, `SOAP`; PyTorch `durer/train/` | [`test_phase3_substrates_and_manifolds.py`](../tests/test_phase3_substrates_and_manifolds.py), [`test_train_pure.py`](../tests/test_train_pure.py), [`test_train_torch.py`](../tests/test_train_torch.py) | **Reference implementation (NumPy)**; PyTorch `TinyLoRA` + LoRA GRPO integrated in [`durer/train/`](../durer/train/) |
| **Phase 4** | **M4: Recursive Meta-Eval & White-Box Diff** | `pvg_stackelberg.py`, `azr_stp_selfplay.py`, `meta_rewarding.py`, `mech_diff/auditor.py`, `MechEvalWitnessSigner` | [`test_phase4_meta_eval.py`](../tests/test_phase4_meta_eval.py) | **Reference implementation (NumPy)** *(API/local LLM judge wiring deferred to `PR-018`)* |
| **Phase 5** | **M5: Equivariant Meta-Learning & Speculative Co-Eval** | `gmt_hybrid.py`, `pylo_elo.py`, `sleep_consolidate.py`, `spec_coeval.py` | [`test_phase5_equivariance_and_sleep.py`](../tests/test_phase5_equivariance_and_sleep.py) | **Reference implementation (NumPy)** |
| **Phase 6** | **M6: Ring-3 `Self-HPO` + `GSME`, Edge Rail & `durer loop`** | `micro_harness.py`, `edge_rail.py` (`MCP 2026-07-28`, `Origin 403`, OpenAI proxy, `SKILL.md`), `durer/tasks/`, `durer/loop/` | [`test_phase6_harness_and_adapters.py`](../tests/test_phase6_harness_and_adapters.py), [`test_tasks.py`](../tests/test_tasks.py), [`test_loop.py`](../tests/test_loop.py) | **Reference + Integrated Loop/Edge** *(micro-harness/GSME NumPy reference; FastAPI adapters & `durer loop` integrated)* |

---

## Reality Check (Current Ground Truth)

- **Gate & Formal Verification**: Statistical promotion gate active (`durer/train/gate.py` measures anchor KL & max logit shift directly, enforces `min_n=30`, paired `z >= 2.0`, and exact McNemar `p`-value); **Lean certificate experimental (pending decision D3)** — `formal_lean/DurerVerify/Challenge.lean` still contains `sorry` and fails local `lake env lean` compilation (`Mathlib` cache not built locally, placeholder symbols unimplemented).
- **M2–M6 algorithmic modules** (`durer/substrates/`, `durer/meta_learn/`, `durer/meta_eval/`, `durer/harness/`) are NumPy reference implementations validated on synthetic matrices; PyTorch transformer training, split isolation, power calculation, and closed-loop orchestration live in [`durer/train/`](../durer/train/), [`durer/tasks/`](../durer/tasks/), and [`durer/loop/`](../durer/loop/).
- **Serving weight sync**: `durer-commitd` transactional rollback and `LoRAResolver` verification are tested end-to-end against `mock_vllm.rs`, not yet against a live multi-GPU `vLLM` server (`PR-003`).
- **Best Training Result So Far**: `+0.80 pts` (`z = 0.441`) unconstrained step 30 (KL failed) and `+0.20 pts` (`z = 0.156`) KL-regularized step 40 on GSM8K (`Qwen/Qwen3-0.6B` TinyLoRA, `n=500`, [`TRAINING_RESULTS.md`](fleet/TRAINING_RESULTS.md)). No adapter has been promoted yet (`PR-021` pending GPU budget decision D2; team tasks pending D1).

---

## Atomic PR Queue

- `[x]` **PR-001**: Phase 1 Ring-0 Rust workspace (`durer`, `durer-commitd`, `durer-sandbox`), Python sync plugins, Docker/K8s isolation, `docs/specs/`, and green GitHub CI.
- `[x]` **PR-002 (External Registry Ops)**: Published `v0.1.0` (alpha) on 2026-12-12 via `release.yml` — [PyPI `durer`](https://pypi.org/project/durer/0.1.0/), crates.io [`durer`](https://crates.io/crates/durer), [`durer-commitd`](https://crates.io/crates/durer-commitd), [`durer-sandbox`](https://crates.io/crates/durer-sandbox), and the [GitHub release](https://github.com/david-engelmann/durer/releases/tag/v0.1.0). `CARGO_REGISTRY_TOKEN` is stored as a GitHub Actions secret.
- `[ ]` **PR-003 (Linux Hardware Smoke)**: Run live `docker compose -f deploy/docker/docker-compose.yml` + `durer-sandbox self-check` + real `vLLM` `/pause`/`/resume`/LoRA contract smoke on a Linux kernel `>= 6.7` host with Landlock `ABI >= 4` and GPU/vLLM cluster.
- `[x]` **PR-004**: `formal_lean/DurerVerify/{ModularLipschitz,NullSpaceFP32,FastPathKL}.lean`, `durer/prover_agent/{static_gate,lsp_mcp_loogle,pantograph_mcts}.py`, and 50-vector adversarial suite.
- `[x]` **PR-005**: `deploy/docker/Dockerfile.lean4` pinning `leanprover/lean4:v4.36.0` (`UID 10010`) + `ComparatorRunner` protocol.
- `[x]` **PR-006**: `LeanParanoidWitnessSigner` bridging formal gates to `durer-commitd` Ed25519 attestations.
- `[x]` **PR-007**: `TinyLoRAAdapter` / `SVFAdapter`, `EvoEditFP32Branch`, `ns5_polar`, `muon_ogd_step`, `stiefel_landing_step`.
- `[x]` **PR-008**: `PerceiverD2LHypernetwork` + `SRWMFastWeight` and `CoDeLoRAMemory` + `ArrowRouter` + `WISEShardStore`.
- `[x]` **PR-009**: `SOAPOptimizer` Kronecker-eigenbasis optimizer in `durer/meta_learn/manifold_optim.py`.
- `[x]` **PR-010**: `pvg_stackelberg.py` + `azr_stp_selfplay.py` (with 25% immutable human anchor floor).
- `[x]` **PR-011**: `meta_rewarding.py` + `mech_diff/auditor.py` + `MechEvalWitnessSigner` end-to-end dual-witness commit test.
- `[x]` **PR-012**: `gmt_hybrid.py` (`GL(r)` / `O(d_k)` / `S_{d_k}`) + `pylo_elo.py` (`BiMuon`, `PES`, `ELO`).
- `[x]` **PR-013**: `sleep_consolidate.py` (`SCoL` IPO, `Prompt Pursuit`, `Cartridges` `ADR-0005` split) + `spec_coeval.py` (batch-32 shutoff, `LayerSkip`, `EAGLE-3.1`).
- `[x]` **PR-014**: `micro_harness.py` (`EVOLVE-BLOCK`, `AIDE85Bandit`, `FailureMemoryGate`, `GSMEArchive` `2σ` & `2.5σ` gates).
- `[x]` **PR-015**: `edge_rail.py` (`MCP 2026-07-28` Streamable HTTP with `Origin 403`, OpenAI proxy, `export_portable_skill_md`).
- `[x]` **PR-016**: Local training environment (`pyproject.toml` `train`/`mlx` extras, macOS 14 `torch<2.15` marker + `constraints-macos14.txt`), IDE-walk test fix, `Qwen3-0.6B`/`1.7B` registry descriptors, and `formal_lean/` toolchain + `lake-manifest.json` pin.
- `[x]` **PR-017**: `durer/train/` (`TinyLoRAModel`, `eval_gsm8k`, `grpo` + `k3` KL & cosine LR, `gate`), 30-step M3 Max TinyLoRA GRPO run, and NVIDIA L4 Colab paired evaluations (`0.6B` `60.20% -> 61.00%`, `1.7B` `75.20%`, see [`docs/fleet/TRAINING_RESULTS.md`](fleet/TRAINING_RESULTS.md)).
- `[ ]` **PR-018**: Route trained `durer.train` adapters through `durer-commitd` Ed25519 receipts (`P0-05`) + wire LLM judge meta-eval (`Gemini` free-tier / `OpenAI` / `Claude` API / LM Studio backend).
- `[ ]` **PR-019**: Decide D3 and either implement/verify `formal_lean/DurerVerify/` certificates in CI (`P0-06`) or remove formal claims from adapter docs.
- `[x]` **PR-020**: KL-regularized Colab L4 GRPO (`tinylora-kl01-cos`: `kl_beta=0.1`, cosine LR, 47 steps / 150-min cap) + KL-budget checkpoint selection (`select_checkpoint.py`) + same-device eval/gate. Held-out accuracy `60.40%` vs `60.20%` base (`z=0.156`), **no adapter promoted**.
- `[ ]` **PR-021**: Controlled PEFT `LoRA` (`r=8`, `lr=1e-4`, cosine LR, `Qwen/Qwen3-1.7B`, 3 seeds) via `configs/loop_gsm8k_lora.yaml` once GPU budget (D2) and team tasks (D1) are confirmed.
- `[x]` **PR-022 (Wave A Hardening & Loop)**: Fixed `getrandom 0.4` + `ed25519-dalek 3.0` (`verify_strict`), cleared Dependabot PRs, removed broken `[lean]` PyPI extra, added macOS 14 `platform_version` torch cap (`<2.15`), stripped IDE paths from `Dockerfile.python` with CI image scan, hardened CI (SHA pins, `macos-latest` + `ubuntu-latest`, CPU torch zero-skip job, `pip-audit`), eliminated `paired_z_score` `+inf` + enforced `min_n=30` + McNemar exact `p`, added pluggable `Task` protocol (`durer/tasks/`) + `splits`/`power`/`multiseed`, measured anchor KL + max logit shift inside `gate.py`, and implemented `durer loop` with `--resume`, `--dry-run`, and verified M3 Max smoke config (`configs/loop_smoke.yaml`).
