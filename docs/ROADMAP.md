# Dürer (`durer`) Engineering Roadmap & Atomic PR Queue

> **Autonomous Fleet Rule:** Claim exactly one `[ ]` PR below, verify every `REQ-*` / `CTR-*` / `TST-*` link in [`docs/specs/`](specs/README.md), pass all Rust + Python gates locally, and update [`docs/FLEET_HANDOFF.md`](FLEET_HANDOFF.md) before pushing.

## Milestone Overview (M1–M6)

| Phase | Milestone | Core Deliverables | Exit Gate | Status |
| :--- | :--- | :--- | :--- | :--- |
| **Phase 1** | **M1: Ring-0 Control Plane & 4-Ring Isolation** | `durer`, `durer-commitd`, `durer-sandbox`, `verl_delta_sharded`, `DurerLoRAReceiptResolver`, Docker Compose & K8s (`kata-fc`), `docs/specs/` | 1,000 fault-injected sync cycles (`0` corrupted serving), Landlock ABI ≥4 / `--best-effort` exit `2`, seccomp `AF_UNIX` block, cross-language E2E | **COMPLETE** |
| **Phase 2** | **M2: Lean 4.36.0 Paranoid Gate & Prover Agent** | `ModularLipschitz.lean`, `NullSpaceFP32.lean`, `FastPathKL.lean`, `durer.prover_agent` (`static_gate`, `lsp_mcp_loogle`, `pantograph_mcts`), 5-kernel container harness | 100% rejection across 50-vector adversarial suite (`ℕ` monus `∸`, `sorryAx`, `native_decide`, compiler axioms, notation hijack) + live `lake comparator --paranoid` | **IN PROGRESS** (`static_gate`, `loogle`, `MCTS`, `.lean` specs shipping now; live Lean container execution next) |
| **Phase 3** | **M3: Multi-Timescale Substrates & Manifolds** | `TinyLoRA` (`u=1..13`), `SVF`, FP32 `EvoEdit` side-branch, `Muon-OGD` (`NS5`), Stiefel landing (`γ=1/3`), `D2L`/`T2L` + `SRWM`, `CoDe-LoRA` + `Arrow`/`PHATGOOSE`, `SOAP` | `1,500` sequential FP32 rank-4 surgical edits & `500` `Muon-OGD` + `200`-step sleep steps with KL `< 0.0034` nats and `≥5pt` margin over `O-LoRA` | **IN PROGRESS** (`TinyLoRA`, `SVF`, `EvoEditFP32Branch`, `Muon-OGD`, `Stiefel` landing shipping now; `D2L`/`CoDe-LoRA`/`SOAP` next) |
| **Phase 4** | **M4: Recursive Meta-Eval & White-Box Diff** | `pvg_stackelberg.py` (`SRC` + sneaky/Goodhart), `azr_stp_selfplay.py`, `meta_rewarding.py`, `BatchTopK Delta-Crosscoder`, `JumpReLU CLT`, `EAP-IG` + ILP, SVD decoding | `0` sneaky exploits vs `0.01x` PVG verifier across `8,000` RL steps; `≥90%` sensitivity on `SDF`/misalignment organisms | **QUEUED** |
| **Phase 5** | **M5: Equivariant Meta-Learning & Speculative Co-Eval** | `gmt_hybrid.py` (`O(d_k)`/`GL(r)`/`S_512`), `trilevel_bimuon.py`, `pylo_elo.py` (`PES` + `ELO` + `MuLO_CUDA`), `sleep_consolidate.py` (`SCoL`, `Prompt Pursuit`, `Cartridges`), `spec_coeval.py` (`MTP`/`EAGLE-3.1`) | `GMT-Hybrid` `>0.95` F1 on parameter-level edit localization; `MTP`/`EAGLE-3.1` restores `≥0.80` acceptance under lossless rejection sampling | **QUEUED** |
| **Phase 6** | **M6: Ring-3 `Self-HPO` + `GSME` & Edge Adapters** | `ucb_bandit.py`, `failure_memory.py` (`≥15%` bug gate), `gsme_archive.py` (`where × why`, paired `2σ`), `self_hpo.py`, `MCP 2026-07-28` Streamable HTTP / `stdio`, `openai_proxy`, `shim_exporter` | Paired `>2σ` gains on sealed OOD benchmarks; lower spec-gaming than Round 0; `100%` Ed25519 + 5-kernel receipts | **QUEUED** |

---

## Atomic PR Queue (For Autonomous Workers / Grokbot)

### Phase 1 Release & Live Container Verification
- `[x]` **PR-001**: Phase 1 Ring-0 Rust workspace (`durer`, `durer-commitd`, `durer-sandbox`), Python sync plugins, Docker/K8s isolation, `docs/specs/`, and green GitHub CI.
- `[ ]` **PR-002**: Publish `0.1.0` to `crates.io` (`durer` → 30s → `durer-commitd`, `durer-sandbox`) & push tag `v0.1.0` for PyPI OIDC Trusted Publisher release; add `CARGO_REGISTRY_TOKEN` secret.
- `[ ]` **PR-003**: Linux Docker smoke suite (`docker compose -f deploy/docker/docker-compose.yml` + `durer-sandbox self-check` on Landlock `ABI >= 4` kernel).

### Phase 2 (Formal Verification Gate)
- `[x]` **PR-004**: Complete `formal_lean/DurerVerify/{ModularLipschitz,NullSpaceFP32,FastPathKL}.lean`, `durer/prover_agent/{static_gate,lsp_mcp_loogle,pantograph_mcts}.py`, and 50-vector adversarial suite (`tests/test_phase2_formal_gate.py`).
- `[ ]` **PR-005**: Add `deploy/docker/Dockerfile.lean4` pinning `leanprover/lean4:v4.36.0` + `lake comparator --paranoid` 5-kernel runner (`lean4_official`, `con-leche`, `con-ron`, `lean4lean`, `nanoda`) and wire `Pantograph` live tactic environment backend.
- `[ ]` **PR-006**: Connect `Ring 1` Lean witness signer (`LeanParanoid` role) to submit signed `CommitRequest`s over `durer-commitd` socket upon `comparator --paranoid` exit `0`.

### Phase 3 (Multi-Timescale Substrates & Manifolds)
- `[x]` **PR-007**: Implement `durer/substrates/tinylora_svf.py` (`TinyLoRA` 2–26 B + `SVF` + RL routing gate), `durer/substrates/evoedit_fp32.py` (FP32 side-branch vs BF16 leakage), and `durer/meta_learn/manifold_optim.py` (`NS5`, `Muon-OGD`, Stiefel landing `γ=1/3`).
- `[ ]` **PR-008**: Implement `durer/substrates/perceiver_d2l.py` (`T2L`/`D2L` Perceiver cross-attention hypernetwork + `SRWM` episodic fast weights) and `durer/substrates/codelora_wise.py` (`CoDe-LoRA` $1/\sqrt{t}$ merge + `PHATGOOSE`/`Arrow` routing + `WISE` shards).
- `[ ]` **PR-009**: Implement `SOAP` Kronecker-eigenbasis optimizer in `durer/meta_learn/manifold_optim.py` and `1,500`-step surgical + `500`-step `Muon-OGD` + `200`-step sleep KL benchmark (`< 0.0034` nats).

### Phase 4 (Meta-Evaluation & White-Box Mechanistic Diffing)
- `[ ]` **PR-010**: Implement `durer/meta_eval/pvg_stackelberg.py` (`SRC` reward + sneaky/Goodhart red-team) and `durer/meta_eval/azr_stp_selfplay.py` (`AZR` code-triplet self-play + `TRR++` + `STP` Wasserstein filter + 25% immutable anchor check).
- `[ ]` **PR-011**: Implement `durer/meta_eval/meta_rewarding.py` (debiased Battle Matrix Elo) and `durer/meta_eval/mech_diff/{delta_crosscoder,clt_qk_tracer,eap_ig_ilp,svd_adv_decode}.py` + `Ring 1` `MechEval` witness signer.

### Phase 5 (Equivariant Meta-Learning & Speculative Co-Evolution)
- `[ ]` **PR-012**: Implement `durer/meta_learn/gmt_hybrid.py` (`O(d_k)`/`GL(r)`/`S_512` symmetry gadgets), `trilevel_bimuon.py`, and `pylo_elo.py` (`PES` + `ELO` resume buffer).
- `[ ]` **PR-013**: Implement `durer/substrates/sleep_consolidate.py` (`SCoL`/`SEAL`, `Prompt Pursuit`, `Cartridges` with episodic retrieval split per `ADR-0005`) and `spec_coeval.py` (`MTP`/`EAGLE-3.1`/`LayerSkip` + batch-32 shutoff).

### Phase 6 (Ring-3 Micro-Harness & Universal Adapters)
- `[ ]` **PR-014**: Implement `durer/harness/{ucb_bandit,failure_memory,gsme_archive,self_hpo}.py` (`AIDE_85` UCB1/softmax, ≥15% bug gate, `GSME` `(where × why)` paired `2σ` gate, `2.5σ` ignition gate).
- `[ ]` **PR-015**: Implement `durer/adapters/{mcp_server,openai_proxy,shim_exporter}/` (`MCP 2026-07-28` Streamable HTTP on `127.0.0.1` with `Origin` `403` guard + OpenAI version-pinned proxy).
