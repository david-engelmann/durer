# Digest: an external Jev 1.16 research report, triaged for Durer

Source: an external research report on Jev 1.16 and launch practice (generated 2026-12-16; not in this repository). Triaged on 2026-12-17 against `main` @ `a1adb95`
(version `1.0.0` on `main`, not yet tagged). The adopted work is in [`docs/ROADMAP.md`](../ROADMAP.md#road-to-launch--v1x-re-baselined-2026-12-17): Track H (PR-050 – PR-052), the Jev client (PR-053), the Jev-backed experiments (PR-055, PR-059 – PR-061, PR-063, PR-068), and the null-space idea inside PR-067.

## 1. How to read the source document

The report is a research synthesis, not a spec. Three things about it matter before acting on it:

1. **It targets a different `durer` than the one in this repo.** It assumes a `crates/durer-core` crate, a `proofs/`
   directory, Lean `v4.22.0` / `v4.35.0`, a `con-ron` kernel, a Lean-for-Rust code-verification product (`google/anneal`
   MIR refinement), and a pre-`v1.0` codebase with no public source. This repo is an RL/LoRA self-improvement kernel at version `1.0.0` with a frozen ABI ([`ABI_V1.md`](../ABI_V1.md)), Lean `v4.36.0` in `formal_lean/`, and
   signed-report replay for `lean4_official`, `nanoda` and `lean4lean` (interface only; CI runs neither `nanoda` nor `lean4lean`). Every recommendation below is re-mapped onto the real modules.
2. **Many of its features already exist under other names** (see §3). Re-building them would duplicate shipped code.
3. **Most third-party numbers are unverified.** The vendor facts were checked against the live TypeSafe docs (§2). The
   arXiv results (`JevOut`, `JevCoder`, `Confidence Is Not a Promise`, `LiteEvo`, `OrthoEdit`, Typed-IR, `Runoff`,
   `JevPTS`) were **not** checked, and the Table 3.3B economics are a model built on assumptions (62% Tier-B rejection,
   0.6144 rank per edit), not measurements. Roadmap exit gates use numbers Durer will measure, not the numbers quoted.

## 2. Fact check of load-bearing claims

| Claim in the report | Status | Evidence / correction |
| :--- | :--- | :--- |
| `jev-1.16.0` is TypeSafe's first LTSafe model; 24-month life to at least 2028-12-16; ≥12 months' deprecation notice | **Verified** | `docs.typesafe.ai/go/models.md` |
| $0.042/M input tokens; 50%-off promo ($0.021/M) through 2026-12-31 UTC; output free | **Verified** | models page. Promo is 1.16-only. |
| `api.us.typesafe.ai` is US-only processing at 1.1× | **Verified** | `docs.typesafe.ai/api/regional-endpoints.md` |
| Multi-region processing starts "no earlier than 2027-01-16", so Durer must cut over by **2027-01-15** | **Not found** | No such date appears on the models, regional or legal pages. ZDR is an enterprise support request, with no published price. **The Jan 15 deadline is dropped.** |
| `jev-latest` is a moving alias | **Verified, with more detail** | `jev-latest` currently resolves to **`jev-1.14.0`**, and it is the SDK default. An unpinned client is *not* on 1.16. |
| Noul answers carry only `noul`, with no `confidence`; Choice criteria is a map (≤255); Score criteria is an array of ≤10 levels | **Verified** | `docs.typesafe.ai/go/api.md` (OpenAPI). The schema accepts 1–10 Score levels; the Score page describes 2–10. |
| 32 MiB body cap (compressed and decompressed), single-layer zstd with window ≤8 MiB, nesting ≤64, finite numbers only; 429/529 retryable | **Verified** | `docs.typesafe.ai/api/errors.md`. gzip is also accepted. |
| Jev is weak at arithmetic, counting and date comparison, and has first-option position bias | **Verified** | `docs.typesafe.ai/go/jaggedness.md`. Weakness at "simulation / lookahead" is not named there; the closest entry is "indirection". |
| **Use opaque Choice keys `opt_0`, `opt_1`, … to remove label bias** | **Contradicted by vendor guidance** | The TypeSafe skill and docs say option names are sent to the model, that descriptive names help, and that positional names "give it nothing meaningful to go on and can bias the answer". **Durer uses descriptive option names.** Order bias is not controlled yet: no option-order permutation check is built. |
| Exact Clopper–Pearson bounds in Table 3.3A | **Verified** | Recomputed by exact binomial inversion. All nine rows match to within ±0.0002. |
| Table 3.3B savings (−70% spend, −72% wall-clock, 81.8% rank retained) | **Model output, not evidence** | It rests on assumed rejection and rank-loss rates. To be replaced by Durer's own measurements in PR-053. |
| `SelectiveCeiling.lean` / `DynamicGate.lean` exist in `pcbrom/typed-deciders-audit` | **Unverified** | Re-derive in `formal_lean/` (optional, alongside PR-053) rather than vendor an unchecked file. |
| Several named ecosystem crates are available to depend on | **Not checked** | Durer depends on none of them. |

## 3. Already shipped in Durer (do not rebuild)

| Proposal in the report | Existing Durer equivalent |
| :--- | :--- |
| Tier-A deterministic Lean pre-flight (`sorry`, `axiom`, `unsafe`, FFI) | `daemon/durer/src/static_gate.rs` (zero-regex AST gate: `sorry`, `axiom`, `native_decide`, `unsafe`, `@[extern]`) + `#print axioms` in `lean.yml`. **Gaps remain** → PR-050. |
| Multi-kernel replay (`nanoda`, `con-ron`) | `evaluate_paranoid_replay` (`lean4_official` + `nanoda` + `lean4lean`), signed `durer-lean-paranoid-v1`. Interface only: CI runs neither `nanoda` nor `lean4lean` (PR-045). |
| `wald` anytime-valid e-processes | `stats.rs` `SequentialEProcess` / `paired_e_value` + `AnytimeEValue.lean` |
| Ed25519/BLAKE3 Merkle receipts | `attestation.rs`, `merkle.rs`, `ADR-0004`, `ADR-0009`, `durer verify-receipt` |
| `LiteEvo` "route lessons to non-parametric rules before spending weight rank" | `ADR-0005` + `route_memory_payload` (procedural vs. domain framing vs. episodic) |
| Null-space plasticity floor | `NullSpaceFP32.lean`, `EvoEditFP32SideBranch`, `evaluate_sleep_trigger` (60% null-space deflation) |
| Anti-hack human anchors | `curriculum.rs` `MIN_HUMAN_ANCHOR_FRACTION = 0.25` |
| Supply-chain attestations | SLSA provenance in `release.yml` (`PR-041`) |

## 4. Triage decisions

### Adopt now (launch-critical, deterministic, no Jev needed)

The document's strongest idea does not depend on Jev: **a passing verifier is worthless if the thing being verified
was weakened.** In Durer, the surfaces an RSI loop can weaken are not Lean theorem statements; those are generated
deterministically by `generate-solution-lean`. They are:

- **task graders** (`text2sql`, `code_pytest`, AZR-synthesized tasks),
- **Self-HPO harness patches** (`EDIT_SURFACES`), and
- **`prover_agent` Lean sources** that pass through the static gate.

Hence PR-050 (close static-gate gaps), PR-051 (freeze the eval cone by digest) and PR-052 (grader vacuity mutation probe).

The same idea applies to Durer's own spec. The code audit found that `SafeWeightCommit` does not enforce the
logit-shift envelope its KL budget is derived from, which is exactly the kind of weakened specification the report
warns about. That is fixed in PR-046.

### Adopt Jev where it makes the RL loop stronger (optional, `jev` feature)

One pinned `jev-1.16.0` client (PR-053) with exact Clopper–Pearson / Learn-then-Test threshold calibration.
Calibration spend is small: the whole PR-053 calibration cost about $0.60 ([`JEV_CALIBRATION.md`](JEV_CALIBRATION.md)),
and 50k judgments of about 2k input tokens each cost a few dollars.

From the report, Durer keeps the reward-hack pre-screen, folded into the grader vacuity probe (PR-052). It also uses
Jev wherever a TypeSafe-documented pattern fits a real seam in the RL loop:

- **Failure taxonomy driving the curriculum** (PR-055)
- **Hindsight-relabel equivalence checks** (PR-059)
- **Dense rubric reward** (PR-060)
- **Strategy-diversity bonus** (PR-061)
- **Generated-data quality and leakage filter** in the task compiler (PR-063)
- **Router for a rank-1 specialist swarm** (PR-068)

The promotion decision always stays on the held-out executable eval, because the policy being trained can learn to
steer any judge. TypeSafe offers no fine-tuning, self-hosted weights or batch endpoint. Scale therefore comes from
bundling many questions per request and from the client's rate limiter and content-addressed cache.

### Research adopted as experiments

The progressive (OrthoEdit-style) null-space basis feeding the sleep trigger is folded into **PR-067**, behind a
diagnostic that first checks whether rounds interfere at all. `OrthoEdit` itself is an unverified citation, so the
update rule is derived in-tree. The other research items in
the report are deferred: shadow-ablation credit, 1-step REPL lookahead in `prover_agent`, a DSSE export of receipts,
and stall detection.

### Rejected or deferred, with reasons

| Proposal | Decision | Reason |
| :--- | :--- | :--- |
| `Jevstiller` 15 ms ONNX edge router + 2% live audit | Defer | `durer-edge` proxies generation to `vLLM`; it has no high-volume closed-set classification traffic to distil. |
| Typed-IR wave executor, `JevPTS-Gating`, Dual-View TV guard, embedding-probe tolls | Defer | Durer is not a tool-calling agent runtime. Revisit only if `durer-edge` grows Jev-gated tool routing. |
| Wiring in a family of market-mechanism crates (escrows, reputation, general equilibrium, tolls) | Reject for v1.x | They solve multi-tenant market problems Durer does not have, and they would add many dependencies to the Ring-0 trust base. Revisit only if an experiment shows a measured need. |
| `TWLR` / `NP-LoRA` probationary adapter staging | Defer | The source itself notes both were validated on diffusion LoRAs. Existing CoDe-LoRA covers merge interference. |
| CatBoost AutoResearch co-evolution | Defer | Needs a labeled corpus; revisit once the loop ledger has ≥2k labeled verdicts. |
| `google/anneal` Receipt v3 / MIR refinement | Reject | Durer does not verify Rust programs in Lean. The TCB zone-isolation *idea* is kept in PR-051. |
| A third-party Jev benchmark audit and a community showcase | Defer, out of scope | It benchmarks Jev, not Durer. A Durer launch post should lead with Durer's own promoted-adapter results. |
| `durer-core` crate, `#![forbid(unsafe_code)]` sweep, `CONTRACT.md` per slice | Partial | There is no `durer-core`. A `forbid(unsafe_code)` audit of `daemon/durer` is cheap and folded into PR-050. |
| 2027-01-15 cutover deadline | Drop | Unsupported by vendor docs (§2). |

## 5. What this digest does not change

Nothing in the report touched the items that were already planned and never finished, or the structural reasons
Round 2 had never promoted: a cumulative KL budget, an underpowered test split and a noisy dev pre-check. Those
mattered more for launch than anything in the source document. They are tracked in the roadmap's
[Carry-Over Audit](../ROADMAP.md#carry-over-audit-promised-but-not-yet-live) and Track L.

*Update 2026-12-20:* all three are fixed (`ADR-0011`, 1,750-row test slices, a 2,000-row dev set), and rounds now
compound: three promotions in a row on one seed and two on the other ([`TRAINING_RESULTS.md`](TRAINING_RESULTS.md) §11).
