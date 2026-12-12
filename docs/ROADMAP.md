# Dürer (`durer`) Engineering Roadmap & Atomic PR Queue

> **Autonomous Fleet Rule:** Claim any unchecked `[ ]` ops/release task below, verify every `REQ-*` / `CTR-*` / `TST-*` link in [`docs/specs/`](specs/README.md), pass all Rust + Python gates locally, and update [`docs/FLEET_HANDOFF.md`](FLEET_HANDOFF.md) before pushing.

## Milestone Overview (M1–M6)

| Phase | Milestone | Core Deliverables | Exit Gate | Status |
| :--- | :--- | :--- | :--- | :--- |
| **Phase 1** | **M1: Ring-0 Control Plane & 4-Ring Isolation** | `durer`, `durer-commitd`, `durer-sandbox`, `verl_delta_sharded`, `DurerLoRAReceiptResolver`, Docker Compose & K8s (`kata-fc`), `docs/specs/` | 1,000 fault-injected sync cycles (`0` corrupted serving), Landlock ABI ≥4 / `--best-effort` exit `2`, seccomp `AF_UNIX` block, cross-language E2E | **COMPLETE** |
| **Phase 2** | **M2: Lean 4.36.0 Paranoid Gate & Prover Agent** | `ModularLipschitz.lean`, `NullSpaceFP32.lean`, `FastPathKL.lean`, `Dockerfile.lean4`, `durer.prover_agent` (`static_gate`, `lsp_mcp_loogle`, `pantograph_mcts`, `witness_signer`) | 100% rejection across 50-vector adversarial suite (`ℕ` monus `∸`, `sorryAx`, `native_decide`, compiler axioms, notation hijack) + Ring-1 Ed25519 commit attestation | **COMPLETE** *(live GPU/Lean cluster replay queued for Linux host)* |
| **Phase 3** | **M3: Multi-Timescale Substrates & Manifolds** | `perceiver_d2l.py` (`D2L`+`SRWM`), `tinylora_svf.py` (`TinyLoRA` 2–26 B + `SVF`), `evoedit_fp32.py`, `codelora_wise.py` (`CoDe-LoRA` + `Arrow` + `WISE`), `Muon-OGD`, Stiefel landing, `SOAP` | Routing guards (`verifiable_rl`-only `TinyLoRA`), FP32 null-space drift `< 1e-4` vs `>100x` BF16 leakage, `CoDe-LoRA` norm bound, `SOAP` & Stiefel convergence | **COMPLETE** |
| **Phase 4** | **M4: Recursive Meta-Eval & White-Box Diff** | `pvg_stackelberg.py`, `azr_stp_selfplay.py` (25% anchor floor), `meta_rewarding.py` (debiased Elo + ECE/saturation veto), `mech_diff/auditor.py` (`Delta-Crosscoder`, `CLT QK`, `EAP-IG`, SVD, `IGS`, `MechEvalWitnessSigner`) | Dual Ring-1 `LeanParanoid` + `MechEval` signers verified end-to-end against live `durer-commitd` | **COMPLETE** |
| **Phase 5** | **M5: Equivariant Meta-Learning & Speculative Co-Eval** | `gmt_hybrid.py` (`O(d_k)`/`GL(r)`/`S_{d_k}`), `pylo_elo.py` (`BiMuon` HVP, `PES`, `ELO`), `sleep_consolidate.py` (`SCoL`, `Prompt Pursuit`, `Cartridges` + `EpisodicRetrievalIndex`), `spec_coeval.py` (batch-32 shutoff) | Exact `< 1e-5` symmetry invariance, `CartridgeStore` episodic rejection (`ADR-0005`), batch-32 speculative shutoff | **COMPLETE** |
| **Phase 6** | **M6: Ring-3 `Self-HPO` + `GSME` & Edge Adapters** | `micro_harness.py` (`EVOLVE-BLOCK`, `AIDE_85` 5-arm bandit, `>=15%` failure memory gate, `GSME` `where × why` paired `2σ` & `2.5σ` gates), `edge_rail.py` (`MCP 2026-07-28`, `Origin 403`, OpenAI proxy, `SKILL.md` exporter) | `TestClient` `/mcp` `Origin 403` guard, version-pinned `/v1/chat/completions`, `disable-model-invocation: true` | **COMPLETE** |

---

## Reality Check (Current Ground Truth)

- **M2–M6 algorithmic modules** (`substrates/`, `meta_learn/`, `meta_eval/`, `harness/`) are NumPy reference implementations validated on synthetic matrices; real PyTorch transformer training lives in `durer/train/`.
- **Formal Lean gate**: `formal_lean/` now pins `Lean v4.36.0` (`lean-toolchain` + `lake-manifest.json`), but `Challenge.lean` obligations still contain `sorry` until `PR-019`.
- **Serving weight sync**: `durer-commitd` transactional rollback and `LoRAResolver` verification were tested end-to-end against `mock_vllm.rs`, not a live multi-GPU `vLLM` server.
- **Judge / Meta-Eval Backend**: Per owner decision, judge/critic API evaluation (`PR-018`) will target Gemini free-tier API calls (if available via user AI account) or OpenAI/Claude APIs.

---

## Atomic PR Queue

- `[x]` **PR-001**: Phase 1 Ring-0 Rust workspace (`durer`, `durer-commitd`, `durer-sandbox`), Python sync plugins, Docker/K8s isolation, `docs/specs/`, and green GitHub CI.
- `[x]` **PR-002 (External Registry Ops)**: Published `v0.1.0` (alpha) on 2026-12-12 via `release.yml` — [PyPI `durer`](https://pypi.org/project/durer/0.1.0/), crates.io [`durer`](https://crates.io/crates/durer), [`durer-commitd`](https://crates.io/crates/durer-commitd), [`durer-sandbox`](https://crates.io/crates/durer-sandbox), and the [GitHub release](https://github.com/david-engelmann/durer/releases/tag/v0.1.0). `CARGO_REGISTRY_TOKEN` is stored as a GitHub Actions secret.
- `[ ]` **PR-003 (Linux Hardware Smoke)**: Run live `docker compose -f deploy/docker/docker-compose.yml` + `durer-sandbox self-check` on a Linux kernel `>= 6.7` host with Landlock `ABI >= 4` and GPU/vLLM cluster.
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
- `[x]` **PR-016**: Local training environment (`pyproject.toml` `train`/`mlx` extras, macOS 14 `torch==2.7.1` pin), IDE-walk test fix, `Qwen3-0.6B`/`1.7B` registry descriptors, and `formal_lean/` toolchain + `lake-manifest.json` pin.
- `[x]` **PR-017**: `durer/train/` (`TinyLoRAModel`, `eval_gsm8k`, `grpo` + `k3` KL & cosine LR, `gate`), 30-step M3 Max TinyLoRA GRPO run, and NVIDIA L4 Colab paired evaluations (`0.6B` `60.20% -> 61.00%`, `1.7B` `75.20%`, see [`docs/fleet/TRAINING_RESULTS.md`](fleet/TRAINING_RESULTS.md)).
- `[ ]` **PR-018**: Route trained `durer.train` adapters through `durer-commitd` Ed25519 receipts + wire LLM judge meta-eval (`Gemini` free-tier / `OpenAI` / `Claude` API backend). *Deferred:* the Ring-1 witness signers' numeric `CommitEnvelope` targets `τ₂` FP32 null-space edits; `τ₁` TinyLoRA adapters need their own attestation design (parametric template checks) before they can carry receipts.
- `[ ]` **PR-019**: Replace `sorry` and machine-check `formal_lean/DurerVerify/Challenge.lean` obligations under `Lean v4.36.0` / `lake comparator --paranoid`. *Deferred:* needs a full Mathlib build or olean cache fetch (multi-GB), best done on a Linux/Colab host.
- `[x]` **PR-020**: KL-regularized Colab L4 GRPO (`tinylora-kl01-cos`: `kl_beta=0.1`, cosine LR, 47 steps / 150-min cap) + KL-budget checkpoint selection (`select_checkpoint.py`) + same-device eval/gate. Anchor KL stayed at `~0.0013` (within budget); held-out accuracy `60.40%` (step 40) / `60.00%` (final) vs `60.20%` base, so **no adapter promoted** (`z < 2`). See [`docs/fleet/TRAINING_RESULTS.md`](fleet/TRAINING_RESULTS.md) §5.
- `[ ]` **PR-021**: Controlled `TinyLoRA` (`u=13`) vs PEFT `LoRA` (`r=8`, `lr=2e-5`) comparison on the same Colab budget, plus larger `u` / untied `v`, longer horizons with `--steps` matched to the wall cap, and `Qwen/Qwen3-1.7B` as policy.
