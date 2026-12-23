# `trialproof` Wire Contract & Benchmark Specification (`trialproof-run-v1`)

> **Status:** Spec frozen (`v1.0` draft) inside `durer` for the standalone **`trialproof`** sister repository — an open, vendor-neutral, `peira`-style **Open-Weight Model Malleability & Refinability Benchmark**.

## 1. Purpose
Static leaderboards measure only zero-shot accuracy. **`trialproof`** measures how *refinable* an open-weight model is under gated, verifiable RL at a fixed drift and compute budget — pairing every **Pre-RL Base** run against its **Post-RL Refined** twin on frozen `hardground` splits.

## 2. Six Orthogonal Metrics (`suite-v1`)
| Axis | Field | Formula / Source |
| :--- | :--- | :--- |
| 1. Paired Gain | `delta_pts`, `z`, `mcnemar_p`, `e_value` | Post-RL minus Base on sealed held-out split (`promotion.json`) |
| 2. Error Reduction Ratio | `error_reduction_ratio` | `(cand_acc - base_acc) / (1 - base_acc)` |
| 3. Malleability Index | `malleability_per_tv` | `delta_pts / tv_vs_base` (points gained per unit of 512-anchor TV drift) |
| 4. Retention Elasticity | `retention` | Paired delta on held-out `gsm8k` (500) + `code_mbpp` (500) at fixed TV caps |
| 5. Crystallization Gap | `crystallization_gap` | `ERR(Base) - ERR(Instruct)` for same-family checkpoints |
| 6. Size Multiplier & Speed | `base_tokens_per_s`, `cand_tokens_per_s`, `ref_beats_model` | Serving throughput and smallest untrained larger tier beaten or approached |

## 3. Canonical Schema (`trialproof-run-v1`)
Export directly from any Durer run via:
```bash
durer trialproof-export \
  --base-summary base/summary.json \
  --cand-summary cand/summary.json \
  --promotion evidence/promotion.json \
  --drift drift.json \
  --out trialproof_record.json
```

Cross-ecosystem bindings:
- **`hardground`**: frozen `eval_cone_blake3` + single-use `test_slices.json`
- **`durer`**: `promotion.json` + Ring-0 Ed25519 `.receipt.sig`
- **`schlieren`**: `tv_vs_base`, `kl_vs_base`, Pinsker looseness ratio
- **`drypoint`**: Lean 4.36.0 `SafeMeasuredTVCommit` attestation digest
