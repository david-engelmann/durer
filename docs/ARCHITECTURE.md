# Durer Architecture & Verification Blueprint

<p align="center">
  <img src="assets/four-ring-architecture.png" alt="Durer Four-Ring Zero-Trust Architecture" width="100%"/>
</p>

Durer (`durer`) separates untrusted heuristic discovery (**Rings 2–3**) from safety evaluation, Lean 4 envelope verification, and cryptographic weight commitment (**Rings 0–1**). Interactive Mermaid specifications below mirror the implemented control plane and closed loop.

---

## 1. Four-Ring Privilege Separation & Isolation Boundary

```mermaid
flowchart TB
  subgraph Edge["Edge Rail (127.0.0.1:8080 · Read-Only Consumer)"]
    MCP["MCP Streamable HTTP\n(Origin 403 / OpenAI Proxy)"]
    SK["SKILL.md Exporter\n(disable-model-invocation: true)"]
  end

  subgraph R3["Ring 3 (UID 10030+ · Networkless Ephemeral Sandbox)"]
    H["Micro-Harness (durer/harness)\nSelf-HPO + GSME + EVOLVE-BLOCK"]
    SB["durer-sandbox\nbwrap + Landlock ABI >= 4 + seccomp (no AF_UNIX) + 0-swap cgroups v2"]
  end

  subgraph R1["Ring 1 (UID 10010 · Networkless · Read-Only Specs)"]
    GATE["Statistical & KL Gate (durer/train/gate.py)\nPaired z >= 2.0 · McNemar p · Live KL <= 0.003362"]
    LEAN["Lean 4.36.0 + Mathlib Gate\nChallenge.lean · Solution.lean · #print axioms · LeanParanoidWitnessSigner"]
    MECH["Mechanistic Evaluation (durer/meta_eval)\nPVG · AZR+STP · Delta-Crosscoder · MechEvalWitnessSigner"]
  end

  subgraph R0["Ring 0 (UID 10000 · Mode 0600 Keys · Immutable TCB)"]
    COMMITD["durer-commitd (Rust Supervisor)\nSO_PEERCRED · verify_strict Dual Ed25519 · RFC-6962 BLAKE3 Merkle Ledger"]
    CHAL["formal_lean/DurerVerify/Challenge.lean\nSigned Rational Envelope + Mandatory BadCanary Rejection"]
  end

  subgraph R2["Ring 2 (UID 10020/10021 · internal sync-net)"]
    TRAIN["PyTorch Trainer & verl FSDP2\nRFT / DAPO / GRPO · PEFT LoRA / TinyLoRA · verl_delta_sharded"]
    VLLM["vLLM Serving Engine\nDurerLoRAReceiptResolver (verifies .receipt.sig in memory)"]
  end

  H -- "bounded candidate patches\n(no keys, no private test splits)" --> GATE
  GATE --> LEAN
  GATE --> MECH
  LEAN -- "AF_UNIX SO_PEERCRED / SPIFFE mTLS\n+ Dual Ed25519 Signatures" --> COMMITD
  MECH --> COMMITD
  CHAL -. "immutable rational spec" .-> LEAN
  COMMITD -- "POST /pause -> staged .receipt.sig / sparse delta -> /resume" --> VLLM
  TRAIN -- "unsigned candidate checkpoint" --> GATE
  TRAIN -- "shard-local uint diffs" --> COMMITD
  MCP -- "reads only committed weight_version" --> VLLM
```

---

## 2. Transactional `durer-commitd` ↔ `vLLM` Weight Sync Protocol

Every promoted adapter or sparse FSDP2 delta crosses Ring 0 via a length-prefixed JSON RPC frame on `/run/aegis/commitd.sock` authenticated by kernel `SO_PEERCRED` (Linux) / `getpeereid`+`LOCAL_PEERPID` (macOS) or SPIFFE IDs (`daemon/durer-commitd/`). Failures before commit roll back and resume only cleanly reverted weights—or hold serving paused fail-closed if rollback itself fails (`daemon/durer-commitd/tests/fault_injection.rs`).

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

## 3. Crash-Resumable `durer loop` State Machine

<p align="center">
  <img src="assets/closed-loop-pipeline.png" alt="Unattended Crash-Resumable Closed Loop" width="100%"/>
</p>

```mermaid
stateDiagram-v2
  [*] --> split_manifest : Lock SHA-256 train / dev / anchor splits
  split_manifest --> base_dev_eval : Evaluate active policy on dev
  base_dev_eval --> train : RFT / DAPO / GRPO / SFT + k3 KL
  train --> select_checkpoint : Pick latest step <= select_kl_margin * kl_budget
  select_checkpoint --> cand_dev_eval : Score selected checkpoint on dev
  cand_dev_eval --> skipped_test_dev_not_improved : cand_dev <= base_dev (test untouched)
  cand_dev_eval --> base_test_eval : cand_dev > base_dev
  base_test_eval --> cand_test_eval : Evaluate base & cand paired on sealed test
  cand_test_eval --> promotion_gate : Paired z >= 2.0, McNemar p, live KL <= 0.003362
  promotion_gate --> rejected_by_gate : z < 2.0 or KL > budget (base kept)
  promotion_gate --> certificate : All gate checks pass
  certificate --> receipt : Measure ||DeltaW||_2 + emit & audit Solution.lean
  receipt --> promote_base : Dual witnesses + durer-commitd receipt (if socket configured)
  promote_base --> [*] : Advance active_adapter_path (+ aggregate multiseed_summary.json)
```

---

## 4. Multi-Timescale Weight Substrates (`τ₀–τ₅`)

| Timescale | Mechanism | Payload / Regime | Implementation Status |
| :--- | :--- | :--- | :--- |
| **`τ₀` (`<1 s`)** | `PerceiverD2LHypernetwork` (`T2L`/`D2L`) + `SRWMFastWeight` | Variable-length context / episodic fast weights | Reference NumPy (`durer/substrates/perceiver_d2l.py`) |
| **`τ₁` (`~s`)** | `TinyLoRAModel` (`2–26 B`) / `SVFAdapter` | Verifiable on-policy RL (`DAPO` / `RFT` / `GRPO`) | Integrated PyTorch (`durer/train/tinylora_torch.py`, `durer/train/grpo.py`) + Reference (`tinylora_svf.py`) |
| **`τ₂` (`~90 s`)** | `EvoEditFP32Branch` recursive null-space projection | Surgical fixes strictly offloaded to FP32 side-branch | Reference NumPy (`durer/substrates/evoedit_fp32.py`) + Lean proof (`NullSpaceFP32.lean`) |
| **`τ₃` (Min)** | `PEFT LoRA` (`r=8`) / `CoDe-LoRA` + `ArrowRouter` + `WISE` | Continual multi-domain expansion with `1/√t` bound | Integrated PyTorch LoRA (`durer/train/grpo.py`) + Reference (`codelora_wise.py`) |
| **`τ₄` (Hours)** | `SCoL` / `Prompt Pursuit` / `Cartridges` | Sleep-time consolidation split from episodic retrieval | Reference NumPy (`durer/substrates/sleep_consolidate.py`) + `ADR-0005` |
| **`τ₅` (Coupled)** | `MTP` / `EAGLE-3.1` + batch-32 speculation shutoff | Lossless rejection sampling + concurrency governor | Reference NumPy (`durer/substrates/spec_coeval.py`) + Lean proof (`FastPathKL.lean`) |
