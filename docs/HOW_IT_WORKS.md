# How Durer Works

**Durer treats RL training as untrusted code — nothing ships until it passes the gate.**

This guide explains *why* small-model RL silently collapses without formal gating, how one crash-safe round of `durer loop` executes, how four privilege rings contain untrusted training and search code, and why measured total variation (TV) plus Lean 4.36.0 proofs replace brittle point-estimate heuristics.

---

## 1. Why Small-Model RL Silently Collapses

Standard RL loops on 0.6B–12B open-weight models fail in four quiet ways that single-number reward curves miss:

1. **Vacuous graders & reward hacking:** On the legacy `text2sql` split, 301 of 1,000 test rows could be passed by a query that ignored the question entirely. After auditing those rows out (`docs/fleet/TRAINING_RESULTS.md` §9.1), a published `+4.07 pp` mean gain collapsed to **`+0.62 pp`** on clean rows.
2. **Repeated peeking & optional stopping:** Reading the same test set across multiple rounds inflates false positives. Durer locks splits via SHA-256 manifests (`eval_cone_blake3`), consumes single-use test slices, and tracks anytime-valid martingale `e`-values (`since_promotion_pairs` resets on every promotion so new rounds cannot piggyback on old wins).
3. **Distribution drift & catastrophic forgetting:** Aggressive RL pushes models far off their base manifold, hurting unrelated skills. Conversely, naive Pinsker KL bounds are `8×–15×` too loose in practice, choking legitimate learning if enforced directly.
4. **Mutable serving planes:** If a training process can overwrite live serving weights directly, a bug, exploit, or diverged checkpoint immediately degrades production traffic.

---

## 2. One Crash-Safe Gated Round (8 Stages)

Every round of `durer loop` records each stage to `ledger.jsonl` before advancing, so `durer loop --resume` restarts at the exact unfinished step. Any failure rejects the candidate and keeps the parent adapter intact:

```text
1. split_manifest     Lock train / dev / anchor / test partitions (SHA-256)
2. grader_probe       Seeded wrong answers MUST fail the grader (anti-vacuity)
3. train + select     Run RFT / GRPO / CISPO / SDPO / SFT; pick best checkpoint in budget
4. cand_dev_eval      Require cand_dev > base_dev before opening any test slice
5. drift_precheck     Measure anchor TV vs parent <= per_round_tv_cap on fixed anchors
6. test_eval + gate   Fresh paired test read: z >= 2 (or e-value), min_n, KL & TV caps
7. retention + audit  Exact sign-test retention (gsm8k, code_pytest) + mech_safety_audit
8. cert + receipt     Generate Solution.lean + dual-witness Ring-0 Ed25519 Merkle commit
```

Notice the **ordering invariant**: `drift_precheck` runs *before* opening a single-use test slice, so a runaway adapter never burns test budget.

---

## 3. Four-Ring Privilege Separation

Durer isolates training, search, verification, and key custody across four Unix privilege rings plus a loopback-only edge rail:

| Ring | UID / Runtime | Component | Hard Boundary |
| :--- | :--- | :--- | :--- |
| **Ring 0** | `UID 10000` (mode `0600` keys) | `durer-commitd`, `Challenge.lean` | Immutable supervisor. Authenticates callers via kernel `SO_PEERCRED` (`getpeereid` on macOS), runs `verify_strict` over dual Ed25519 witness signatures (`LeanParanoid` + `MechEval`), appends to the RFC-6962 `BLAKE3` Merkle ledger, and drives transactional `vLLM` `/pause?mode=keep` -> stage `.receipt.sig` -> `/v1/load_lora_adapter` -> `/resume` (verified live in **`809 ms`** on `vllm 0.35.0`). Rollback failures stay paused fail-closed. |
| **Ring 1** | `UID 10010` (networkless) | Promotion gate, Lean `4.36.0`, mechanistic auditor | Read-only specs and test slices. Runs statistical gating, retention checks, `Solution.lean` static/compiler audits, and SVD/Fisher-Rao safety audits. Holds witness signing keys, never Ring-0 keys. |
| **Ring 2** | `UID 10020` / `10021` | PyTorch trainer (`durer/train`) & `vLLM` server | Internal sync network only. Trainer produces *unsigned* checkpoints. `vLLM` runs `DurerLoRAReceiptResolver`, refusing to activate any LoRA lacking a valid Ring-0 `.receipt.sig`. |
| **Ring 3** | `UID 10030+` (ephemeral) | `durer-sandbox` (`bwrap` + Landlock + seccomp) | Networkless (`AF_UNIX` stripped), 0-swap cgroups v2, Landlock ABI >= 4 (no `--best-effort`; verified live on Linux `7.0.0`, `landlock_abi=8`, `EACCES` canary), allowlist `seccomp-bpf` (or `kata-fc` on Kubernetes). |
| **Edge** | Loopback `127.0.0.1:8080` | `durer serve` (MCP Streamable HTTP / OpenAI proxy) | Strict `Origin` check, reads only the committed `weight_version` exposed by Ring 0. |

---

## 4. Measured TV vs. Pinsker Bounds (8×–15× Tighter)

Classic Pinsker's inequality bounds total-variation (TV) distance between next-token distributions from KL divergence:

$$\mathrm{TV}(P, Q) \le \sqrt{\frac{\mathrm{KL}(P \| Q)}{2}}$$

For Durer's default `0.205` five-round total TV cap, Pinsker forces a tiny per-round KL budget (`0.003362` nats), which stalls `0.6B`–`8B` models after roughly `+0.5` points of gain.

Across real GPU runs on 256–512 fixed base-generated anchors, **empirical measured TV runs `8×` to `15×` tighter than Pinsker**:

| Run | Measured KL (nats) | Measured TV | Pinsker Bound `sqrt(KL/2)` | Looseness Ratio |
| :--- | ---: | ---: | ---: | ---: |
| `Qwen3-8B` `standard-v1` (`tpl1_novel_dsl`) | `0.6229` | `0.0370` | `0.5581` | **`15.074×`** |
| `gemma-4-12B-it` `standard-v1` (`tpl1_novel_dsl`) | `0.4633` | `0.0356` | `0.4813` | **`13.515×`** |
| `Qwen3-1.7B` `sdpo-codelora-r3` (`text2sql` slice 0) | `0.0664` | `0.0418` | — | **`11.859×`** |
| `Qwen3-8B` `klguard-v2` (`tpl1_novel_dsl_v2`) | `0.196203` | `0.027737` | `0.313211` | **`11.29×`** |
| `Qwen3-1.7B` `ladder_1_7b_blaze` s1 (dev) | `0.3528` | `0.0456` | `0.4200` | **`9.2×`** |
| `Qwen3-1.7B` `ladder_1_7b_blaze` s0 (sealed test) | `0.3003` | `0.0483` | `0.3875` | **`8.0×`** |

Instead of discarding legitimate progress to Pinsker slack, `ADR-0011` Amendment 1 measures mean TV directly on the shared anchor set each round (`tv_r <= per_round_tv_cap`, e.g., `0.068` for 3 rounds -> `3 * 0.068 = 0.204 <= 0.205`). Because every round evaluates on the *same* base-generated anchor contexts, the triangle inequality bounds total drift strictly without invoking Pinsker.

---

## 5. Anytime-Valid E-Values & Anti-Piggybacking

Durer reports paired `z`, exact McNemar `p`, and sequential betting supermartingale `e`-values (`formal_lean/DurerVerify/AnytimeEValue.lean`). Unlike fixed-horizon `p`-values, `e`-values remain valid under optional stopping and sequential looks.

Crucially, `durer/loop/runner.py` resets `since_promotion_pairs` on every promotion: if Round 1 earns `e = 7.27e7` and Round 2 only delivers `e = 1.03` (`11/7`, `z = 0.94`), Round 2 is rejected cleanly rather than riding Round 1's cumulative evidence (`docs/fleet/TRAINING_RESULTS.md` §8).

Cross-task retention (`gsm8k`, `code_pytest`) pairs rows by distinct question ID (preventing duplicated test rows like `compare_semver` from counting 3×) and uses an **exact one-sided sign test** instead of a fragile normal approximation on small counts.

---

## 6. Lean 4.36.0 `SafeMeasuredTVCommit` & 4-Kernel Replay

Durer ships 15 zero-`sorry` Lean `4.36.0` modules in `formal_lean/DurerVerify/`, including:

- `MultiRoundEnvelope.lean`: proves `round_tv_le`, `multi_round_tv_envelope`, `default_total_drift_cap`, `total_tv_le_measured_chain`, `measured_total_drift_cap`, and `measured_three_round_cap` (`n <= 3`, `tv r <= 68/1000` => `totalTV <= 205/1000`).
- `Challenge.lean` & `FastPathKL.lean`: signed rational envelope and mandatory `BadCanary` rejection.
- `AnytimeEValue.lean`, `CoDeLoRA.lean`, `MuonOGD.lean`, `NullSpaceFP32.lean`, `StiefelLanding.lean`, `TinyLoRASubspace.lean`, `MechanisticSafety.lean`, `OffPolicyMasking.lean`, `ModularLipschitz.lean`, `MultiLayerLipschitz.lean`, `PVGStackelberg.lean`, `SleepConsolidation.lean`.

Every push replays `Challenge` and `MultiRoundEnvelope` through **four independent checkers** in CI under the 3-axiom cap (`propext`, `Quot.sound`, `Classical.choice`):

1. `lean4_official` (C++ kernel, `Lean v4.36.0`)
2. `lean4lean` (independent Lean checker, `--fresh`)
3. `con-ron` (verified Rust kernel, `--olean`)
4. `nanoda_bin` (Rust export checker)

For external paranoid verification, the standalone [`drypoint`](https://drypoint.durer.online/) (`v0.4.0`) library extends this with 16 Lean modules (87 theorems) and a 5-kernel Rust verifier (`lean4_official`, `nanoda`, `lean4lean`, `con-leche`, `con-ron`).

> **Scope note:** Per-adapter `Solution.lean` certificates certify the *measured* metrics and `BLAKE3` digests inside the configured caps (not behavior on arbitrary unseen future inputs).

---

## 7. Ed25519 / BLAKE3 Merkle Receipts

When Ring 1 accepts an adapter, it signs two distinct domain-separated witnesses:

- `LeanParanoid` (`durer-lean-paranoid-v1:<digest>`, 5 kernels required)
- `MechEval` (`DURER-MECH-EVAL-V1\0<digest>`, emitted by [`schlieren`](https://schlieren.durer.online/) `v0.5.1`)

`durer-commitd` validates both with `verify_strict`, rejects duplicate signer IDs or missing/untrusted keys fail-closed, appends the commit leaf to an RFC-6962 `BLAKE3` Merkle ledger, writes `durer.receipt.sig`, and executes the transactional `vLLM` swap. Any offline consumer can audit the entire chain with `durer verify-receipt` and `durer verify-certificate` — zero trust in the trainer or the host runtime required.

---

## Deeper Reading

- [`docs/ARCHITECTURE.md`](ARCHITECTURE.md) — Mermaid sequence & state diagrams, weight timescales `tau_1..tau_5`
- [`docs/ABI_V1.md`](ABI_V1.md) — Frozen `v1.0` wire formats and cryptographic domain separators
- [`docs/specs/`](specs/README.md) — `PRD-001`, `SDD-001`, `TSD-001`, `TSD-002`, `BDD-001..002`, `ADR-0001..0011`
- [`docs/EXPERIMENTS.md`](EXPERIMENTS.md) — Executive synthesis of all 41 verified live runs
