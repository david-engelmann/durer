# `trialproof` Wire Contract & Benchmark Specification (`trialproof-run-v1`)

> **Standalone repo:** [`david-engelmann/trialproof`](https://github.com/david-engelmann/trialproof)  
> **Live leaderboard (GitHub Pages):** [david-engelmann.github.io/trialproof](https://david-engelmann.github.io/trialproof/)

## 1. Purpose
Static leaderboards measure only zero-shot accuracy. **`trialproof`** treats open-weight models as *trainable materials*, pairing every **Pre-RL Base** run against its **Post-RL Refined** twin on frozen splits across China (`CN`), United States (`US`), and Europe (`EU`) — covering both Tier 1 (`0.6B–4B`, single L4) and Tier 2 (`7B–9B`, single A100).

## 2. Six Orthogonal Axes (`suite-v1`)
| Axis | Field(s) | Formula / Source |
| :--- | :--- | :--- |
| 1. Latent Headroom | `pre_rl_headroom` | Pre-RL `pass@8 - pass@1` and mean token entropy (`durer/train/headroom.py`) |
| 2. Plasticity / Yield | `delta_pts`, `error_reduction_ratio`, `z`, `mcnemar_p`, `e_value` | Paired gain across RLVR (`text2sql`, `code_mbpp`) and SFT/RL (`tpl1_novel_dsl`) |
| 3. Drift Efficiency | `malleability_per_tv`, `tv_vs_base`, `kl_vs_base`, `pinsker_looseness_x` | Points gained per unit of 512-anchor TV drift |
| 4. Elastic Retention | `retention`, `retention_elasticity` | Paired deltas on held-out `gsm8k` (`500`) + `code_pytest` (`500`) per `+1 pt` gained |
| 5. Crystallization Gap & Forgiveness | `crystallization_gap`, `lr_bandwidth` | `ERR(Base) - ERR(Instruct)` + 3-LR sweep survival rate |
| 6. Compounding & Speed | `compounding_curve`, `reference_model`, `cand_tokens_per_s` | Multi-round gain/TV curve, `schlieren` diff, and larger untrained ceiling comparison |

## 3. Zero-Contamination `TPL-1` Policy DSL
`durer/tasks/tpl1_dsl.py` (`tpl1_novel_dsl`) mirrors `trialproof/src/dsl.rs` bit-for-bit (identical SplitMix64 constants, grammar, evaluator, and runtime error feedback) so SFT and RLVR can measure pure zero-contamination skill acquisition.

## 4. Export CLI
```bash
durer trialproof-export \
  --base-summary base/summary.json \
  --cand-summary cand/summary.json \
  --promotion evidence/promotion.json \
  --drift drift.json \
  --retention retention.json \
  --headroom headroom.json \
  --region CN --lab "Alibaba Qwen" --tier-class tier1_edge_1_4b --regime rlvr \
  --out trialproof_record.json
```
