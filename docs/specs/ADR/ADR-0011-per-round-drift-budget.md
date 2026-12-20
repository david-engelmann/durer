---
id: ADR-0011
profile: durer-adr-v1
status: accepted
---

# ADR-0011: Per-Round Drift Budget With a Total-Variation Cap

## Context
The promotion gate holds each candidate's mean anchor KL under `0.003362` nats. Until now that KL was measured against the original base model in every round, so the budget was cumulative. Round 1 promotions spend 48–78% of it, and Round-2 candidates measured `0.0025`–`0.0029` against an 85% selection cap of `0.00286`. Multi-round compounding was ruled out by construction rather than by evidence. The training KL penalty (`kl_beta`) also pulled every round back toward the base instead of toward the policy the previous round promoted.

## Decision
1. A new loop setting, `gate.drift_policy`, takes `cumulative` (the default, unchanged behavior) or `per_round`. `per_round` requires PEFT LoRA adapters.
2. Under `per_round`, each round's KL budget is measured against its promoted parent (base + parent adapter, loaded as a frozen second PEFT adapter). The checkpoint-selection KL, the training KL penalty and the gate KL all use the parent as the reference. Round 1, or any round with no promoted parent, uses the base.
3. Every round is measured on the same anchor contexts: greedy base-model completions of the anchor split drawn with the run's seed, not each round's seed. The whole train/dev/anchor partition uses the run's seed too, so a later round never trains on the anchors and never checks itself on rows an earlier round trained on. The round seed only varies which train prompts are sampled.
4. Mean total-variation drift from the base is measured directly in every round, on the same contexts, and must stay at or below `gate.total_drift_tv_cap` (default `0.205`) for promotion. `promotion.json` records `kl_vs_parent`, `kl_vs_base`, `tv_vs_parent`, `tv_vs_base`, the chain of promoted round KLs, and its Pinsker chain bound.
5. `formal_lean/DurerVerify/MultiRoundEnvelope.lean` proves that rounds inside the budget cannot exceed the cap: mean TV drift ≤ Σ_r √(KL_r / 2) ≤ n · 0.041, which is ≤ `0.205` for n ≤ 5. Pinsker's inequality and the TV triangle inequality enter as stated hypotheses; the second holds only because the contexts are shared (point 3).
6. Retention gates are unchanged and remain the guard against lost capability. The TV cap bounds how far the policy moves; it does not say the movement is harmless.

## Consequences
- Each round gets a full budget, so a second and later promotion is possible without loosening the per-round gate.
- Total drift is still bounded, by direct measurement and by a proof, and the default cap allows five full-budget rounds. Raising the cap is a config change recorded in every `promotion.json`.
- Measuring against the parent costs one extra forward pass per anchor micro-batch and one extra adapter in memory.

## Falsifiability
`tests/test_drift_policy.py` checks that a candidate equal to its parent measures zero KL against the parent and its parent's KL against the base, that measured values obey Pinsker and the TV triangle inequality, that the parent adapter is never saved with the candidate, and that a run whose chained drift exceeds `total_drift_tv_cap` stops promoting even when the per-round KL passes.

## Amendment 1 (decided 2026-12-18): train at 32 times the budget, bound drift by measured TV

**Status:** decided by the owner's delegate on 2026-12-18; **in effect since 2026-12-18**, when the slice-6 read passed. The training schedule was conditional on `drift_x32` passing its one test read (slice 6): it did, `+4.77` points pooled, `z = 11.05`, both seeds positive. By the pre-registered rule of point 5 the compounding schedule became `drift_hot`. See *Outcome* below.

**Context.**
- At `0.003362` nats no training change moved the model. Every arm of 2026-12-17 differed from the control on under 2% of dev answers, and the control gained `+0.31` points on test.
- The drift frontier of 2026-12-18 ([`TRAINING_RESULTS.md`](../../fleet/TRAINING_RESULTS.md) §10) found `+4.98` dev points at anchor KL `0.068` (`drift_x32`). It found no measurable loss on `gsm8k` (500 rows) or `code_pytest`.
- The old envelope bounds total drift through Pinsker: a round inside `κ` nats moves mean TV at most `√(κ/2)`. At `κ = 0.107584` that is `0.232`, more than the `0.205` total cap for a single round, so the proof would say nothing.
- Pinsker is very loose here. Measured mean TV is a small fraction of its Pinsker bound (KL `0.0018` gave TV `0.0063`, where Pinsker allows `0.030`).

**Decision.**
1. **Training.** The flagship schedule becomes `drift_x32`: `lr = 4e-5`, `kl_beta = 0.15`, 30 steps, per-round KL budget `0.107584` nats (32 times the old value). The KL budget is now a training and checkpoint-selection knob. It is no longer the formal bound.
2. **Formal bound: measured per-round TV.** `gate.per_round_tv_cap` caps each round's mean TV from its promoted parent, measured on the same fixed anchor contexts as every other round. The run checks `rounds × per_round_tv_cap ≤ total_drift_tv_cap` at start. Then `MultiRoundEnvelope.total_tv_le_measured_chain` bounds total drift by the triangle inequality alone, with no Pinsker step. Three rounds at `0.068` stay under `0.205` (`measured_three_round_cap`); five rounds at `0.041` do too (`measured_total_drift_cap`). The KL-based theorems still hold and still apply at the old budget.
3. **Drift before test rows.** A round's drift is measured before its test slice is read (`drift_precheck` in the ledger). A round over its TV cap is rejected without reading a test row, so the scarce held-out pool is spent only on candidates that could promote.
4. **Retention.** The retention gate is the powered battery of PR-078: `gsm8k` (500) and `code_pytest`, paired by question. It vetoes a loss larger than 5 points at paired `z ≤ −1.645`.
5. **Schedule choice is pre-registered.** `durer.train.arms pick-schedule` chooses the compounding schedule from results on disk:
   - `drift_x64` or `drift_hot` replaces x32 only if it beat x32 on dev (`z ≥ 1.5`), passed retention, and moved at most the per-round TV cap from the base.
   - Among those, the larger dev gain wins.
   - With no such schedule, x32 is used if its own TV is within the cap on both seeds.
   - If x32 failed slice 6, nothing is compounded.

**Consequences.**
- The five-round (or three-round) envelope is a theorem again at the larger budget. Its premise is a measurement the gate enforces, not an inequality that stopped applying.
- If a round needs more than its TV cap to improve, the gate rejects it, and fewer rounds fit under `0.205`. That is the intended trade: total drift stays proven, and the cap is spent where gains are.
- Measuring TV costs one extra anchor pass per round, before the test read. That pass replaces the KL pass the gate already made, so the cost is the same.
- The certificate (PR-046) states which theorem applies: the measured-TV chain when `per_round_tv_cap` is set, the Pinsker envelope otherwise.
- Lost capability is still guarded empirically, by retention on unrelated tasks, not by any bound on drift.
- If the slice-6 read fails, the flagship schedule stays at `0.003362` nats. The measured-TV gate remains available for any budget.

**Outcome (2026-12-19, [`TRAINING_RESULTS.md`](../../fleet/TRAINING_RESULTS.md) §11).**
- `pick-schedule` chose `drift_hot` (`lr = 8e-5`, `kl_beta = 0.05`, 60 steps, KL budget `0.430336`): `+6.58` dev points over x32 (`z = 10.17`), retention passed, TV `0.0525` from the base.
- Three rounds at that schedule compounded: seed 0 promoted all three, seed 1 rounds 1 and 3. All six fresh test slices improved (pooled `z = 16.5`); the promoted rounds' paired deltas add up to `+16.1` and `+14.7` points.
- The measured-TV cap never bound: the largest round moved `0.053`, and the largest total drift from the base was `0.074` against `0.205`. KL from the base reached `0.47` nats, so the Pinsker envelope could not have certified this run, while the measured-chain theorem (type-checked on Colab in the same campaign, and in CI) does.
- One round was vetoed by retention on 3 of 27 code problems, a `1/8` chance event under no loss. The retention test is now exact (point 4 amended: one-sided exact sign test at level `0.05`, still only for losses over 5 points).
