# Durer architecture

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/four-rings-dark.png"/>
  <img src="assets/four-rings-light.png" alt="Durer's four rings: Ring 3 micro-harness, Ring 1 promotion gate and Lean checks, Ring 0 commit control plane, Ring 2 GPU trainer and vLLM, plus a read-only edge rail and the hard invariants." width="100%"/>
</picture>

Durer keeps training and search (**Rings 2 and 3**) apart from the checks that admit a new adapter and the signed commit that serves it (**Rings 0 and 1**). The diagrams below describe that control plane and the loop. Edges marked *(planned)* are designed but not built; the [status table](../README.md#what-works-today-and-what-is-only-an-interface) in the README says what has run where.

---

## 1. Four-ring privilege separation

```mermaid
flowchart TB
  subgraph Edge["Edge rail (127.0.0.1:8080, read-only consumer)"]
    MCP["MCP Streamable HTTP\n(Origin 403 / OpenAI proxy)"]
    SK["SKILL.md exporter\n(disable-model-invocation: true)"]
  end

  subgraph R3["Ring 3 (UID 10030+, networkless ephemeral sandbox)"]
    H["Micro-harness (daemon/durer::self_hpo + durer/loop/self_hpo.py)\nSelf-HPO + GSME + EVOLVE-BLOCK"]
    SB["durer-sandbox\nbwrap + Landlock ABI >= 4 + seccomp (no AF_UNIX) + 0-swap cgroups v2"]
  end

  subgraph R1["Ring 1 (UID 10010, networkless, read-only specs)"]
    GATE["Promotion gate (durer/loop/runner.py, durer/train/gate.py)\nPaired z >= 2 or e-value · anchor KL <= budget · TV caps · retention"]
    LEAN["Lean 4.36.0 + Mathlib checks\nChallenge.lean · Solution.lean · #print axioms · LeanParanoidWitnessSigner"]
    MECH["Mechanistic audit (durer/train/mech_audit_torch.py + Ring1AdapterAuditor)\nSVD concentration · contrastive logit amplification · Ed25519"]
  end

  subgraph R0["Ring 0 (UID 10000, mode 0600 keys, immutable TCB)"]
    COMMITD["durer-commitd (Rust supervisor)\nSO_PEERCRED · verify_strict dual Ed25519 · RFC-6962 BLAKE3 Merkle ledger"]
    CHAL["formal_lean/DurerVerify/Challenge.lean\nSigned rational envelope + mandatory BadCanary rejection"]
  end

  subgraph R2["Ring 2 (UID 10020/10021, internal sync-net)"]
    TRAIN["PyTorch trainer (durer/train)\nRFT / DAPO / GRPO · PEFT LoRA / TinyLoRA"]
    VLLM["vLLM serving engine\nDurerLoRAReceiptResolver (verifies .receipt.sig in memory)"]
  end

  H -- "bounded candidate patches\n(no keys, no private test splits)" --> GATE
  GATE --> LEAN
  GATE --> MECH
  LEAN -- "AF_UNIX SO_PEERCRED\n+ dual Ed25519 signatures" --> COMMITD
  MECH --> COMMITD
  CHAL -. "immutable rational spec" .-> LEAN
  COMMITD -- "POST /pause -> staged .receipt.sig -> /resume" --> VLLM
  TRAIN -- "unsigned candidate checkpoint" --> GATE
  TRAIN -. "verl sparse deltas (planned)" .-> COMMITD
  MCP -- "reads only committed weight_version" --> VLLM
```

Node-to-node identity with SPIFFE is a policy type only; there is no network listener.

---

## 2. Transactional `durer-commitd` ↔ `vLLM` weight sync

Every promoted adapter crosses Ring 0 as a length-prefixed JSON RPC frame on `/run/durer/commitd.sock`, authenticated by the kernel: `SO_PEERCRED` on Linux, `getpeereid` and `LOCAL_PEERPID` on macOS (`daemon/durer-commitd/`). Sparse-delta bundles use the same path, but no `verl` trainer has produced one yet. Failures before commit roll back and resume only cleanly reverted weights—or hold serving paused fail-closed if rollback itself fails (`daemon/durer-commitd/tests/fault_injection.rs`).

```mermaid
sequenceDiagram
  autonumber
  participant R1 as Ring 1 Witnesses<br/>(LeanParanoid + MechEval)
  participant C as Ring 0 durer-commitd<br/>(BLAKE3 Merkle + Ed25519)
  participant CAS as Content-Addressed Store<br/>(.receipt.sig)
  participant V as Ring 2 vLLM<br/>(DurerLoRAReceiptResolver)

  R1->>C: CommitRequest (payload digest, 2x Ed25519 witness sigs)
  C->>C: Check SO_PEERCRED / allowed UID + frame cap (<= 1 MiB)
  C->>C: verify_strict both witness sigs + non-duplicate signer IDs
  C->>CAS: Stage adapter payload + Ring-0 signed .receipt.sig
  C->>V: POST /pause (wait_for_in_flight)
  alt Clean Load & Resume
    C->>V: POST /v1/load_lora_adapter (adapter_id, staged path)
    V->>V: Verify Ring-0 Ed25519 .receipt.sig + BLAKE3 in-memory
    V-->>C: 200 OK
    C->>C: Append RFC-6962 BLAKE3 Merkle leaf to PersistentLedger
    C->>V: POST /resume
    C-->>R1: CommitResponse (COMMITTED, weight_version + 1)
  else Sync Failure -> Rollback Succeeds
    V-->>C: 500 Internal Error / timeout
    C->>V: POST /rollback_weights (prior weight_version)
    V-->>C: 200 OK
    C->>V: POST /resume
    C-->>R1: CommitResponse (SYNC_FAILED_ROLLED_BACK, weight_version unchanged)
  else Sync Failure -> Rollback Fails (Fail-Closed)
    V-->>C: 500 on /rollback_weights
    Note over C,V: Serving stays PAUSED fail-closed (state = SYNC_ROLLBACK_FAILED_PAUSED)
    C-->>R1: Error (serving halted — operator recovery required)
  end
```

---

## 3. One round of `durer loop`

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/gated-round-dark.png"/>
  <img src="assets/gated-round-light.png" alt="One gated round in eight stages, from locking the splits to committing a signed receipt, with each check able to reject the round and keep the parent." width="100%"/>
</picture>

Each stage writes a row to `ledger.jsonl` before the next one starts, so `durer loop --resume` restarts a crashed run at the first unfinished stage. Every rejection ends the round with the parent kept; the next round, if any, trains from the parent again.

```mermaid
stateDiagram-v2
  [*] --> split_manifest : Lock one train / dev / anchor / test partition (SHA-256)
  split_manifest --> grader_probe : Seeded wrong answers must fail the grader
  grader_probe --> base_dev_eval
  base_dev_eval --> train : Optional h_step (Self-HPO) and azr_curriculum first
  train --> select_checkpoint : Latest step within select_kl_margin x KL budget
  select_checkpoint --> cand_dev_eval
  cand_dev_eval --> round_complete : cand_dev <= base_dev (skipped_test_dev_not_improved), or dev_only
  cand_dev_eval --> drift_precheck : cand_dev > base_dev
  drift_precheck --> round_complete : TV from parent > per-round cap (rejected_by_drift_precheck)
  drift_precheck --> base_test_eval : Claim a single-use test slice
  base_test_eval --> cand_test_eval
  cand_test_eval --> gate
  gate --> round_complete : rejected_by_gate
  gate --> retention_eval : z >= 2 (or e-value), min_n, KL <= budget, TV <= caps, same eval cone
  retention_eval --> round_complete : rejected_by_retention_gate
  retention_eval --> mech_safety_audit
  mech_safety_audit --> round_complete : rejected_by_mech_safety_gate
  mech_safety_audit --> certificate
  certificate --> round_complete : rejected_by_lean_gate
  certificate --> receipt : Solution.lean passes the static gate (compiled with --lean-verify)
  receipt --> promote_base : durer-commitd receipt, or skipped_no_commitd
  promote_base --> round_complete : Optional codelora_merge, spec_governor, sleep trigger
  round_complete --> [*]
```

`grader_probe`, `drift_precheck`, `retention_eval` and `mech_safety_audit` run only when the config turns them on. The gate decides on `min_n`, the paired `z` (or the anytime-valid e-value), the KL budget and the drift caps; it records the exact McNemar `p` but does not gate on it.

---

## 4. Weight-update timescales (`τ₁–τ₅`)

| Timescale | Mechanism | Payload / regime | State |
| :--- | :--- | :--- | :--- |
| **`τ₁` (seconds)** | `TinyLoRAModel` (`2–26 B`) | Verifiable on-policy RL (`DAPO` / `RFT` / `GRPO`) | Run on GPU (`durer/train/tinylora_torch.py`, `durer/train/grpo.py`); Lean proof in `TinyLoRASubspace.lean` |
| **`τ₂` (~90 s)** | `EvoEditFP32SideBranch` recursive null-space projection | Surgical fixes kept in an FP32 side branch | Library and unit tests (`durer/train/continual_torch.py`); `durer loop` does not call it. Lean proof in `NullSpaceFP32.lean` |
| **`τ₃` (minutes)** | `PEFT LoRA` (`r=8`), `CoDe-LoRA` merge, `MuonOGD`, `ManifoldLoRA` | Continual multi-domain training with a `1/√t` bound and Stiefel landing | Run on GPU: LoRA, `MuonOGD` (`grpo.py --optimizer muon_ogd`) and the loop's `codelora_merge`. Lean proofs in `CoDeLoRA.lean`, `MuonOGD.lean`, `StiefelLanding.lean` |
| **`τ₄` / `τ₅`** | `SCoL` / `FastPathKL` / rejection sampling and softmax bounds | Distributional drift bounds and lossless speculative sampling | Rust numerical envelope (`daemon/durer::static_gate`); Lean proofs in `FastPathKL.lean`, `Challenge.lean`. The gate's drift limits come from each config (`kl_budget`, `per_round_tv_cap`, `total_drift_tv_cap`), not from a fixed constant |
