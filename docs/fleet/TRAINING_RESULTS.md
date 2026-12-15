# Durer Real-Model Training & Evaluation Results (`text2sql` RFT & GSM8K)

Observed runs on `Qwen/Qwen3-0.6B` and `Qwen/Qwen3-1.7B` (`openai/gsm8k`, `main`), executed 2026-12-11 across Apple M3 Max (`MPS`, `bfloat16`) and Google Colab (`NVIDIA L4`, `CUDA 13.0`, `bfloat16`).

---

## 1. Evaluation Set & Protocol

- **Dataset**: `openai/gsm8k` (`main`, `split="test"`).
- **Split & Anchor Isolation**: `exclude_tail=32` removes the last 32 test items (`1287..1318`) as a fixed KL anchor set. Evaluations sample `n = 500` items deterministically with `--limit 500 --seed 0` over the remaining `1,287` examples (`0..1286`).
- **Why `n = 500` instead of `1,287`**: A 16-item timing probe of `Qwen/Qwen3-1.7B` on Apple M3 Max (`--batch-size 16`) took `93.926 s` (`68.75%`, `30.1 tok/s`), projecting `> 129 min` (`> 40 min` threshold) for the full test split. Both models and all checkpoints use the exact same 500 paired item IDs.
- **Prompting & Extraction**: Greedy decoding (`do_sample=False`, `enable_thinking=False`, `max_new_tokens=384`), stripping any `</think>` prefix, reading the normalized number after `####` (or last numeric match fallback) via [`durer/train/gsm8k.py`](../../durer/train/gsm8k.py).
- **Paired-Gate Hardware Consistency**: Because greedy decoding diverges slightly across backends (`58.80%` on M3 Max MPS vs `60.20%` on NVIDIA L4 CUDA for the identical `Qwen/Qwen3-0.6B` weights), [`durer/train/gate.py`](../../durer/train/gate.py) always pairs baseline and candidate runs on the same device and dtype (NVIDIA L4 `CUDA`, `torch.bfloat16`).

---

## 2. Evaluations & Paired Gate Decisions (`n = 500`, `seed = 0`)

### 2.1 Reference Laptop Baseline (MPS `bfloat16`, Reference Only)

| Model | Device / Dtype | Batch | Accuracy | Truncated | Speed | Output Dir |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| `Qwen/Qwen3-0.6B` (base) | `mps` / `torch.bfloat16` | 16 | **58.80%** (`0.588`) | 5.4% | `68.73 tok/s` (`1156.23 s` resumed 372 items) | `runs/eval/qwen3-0.6b-base` |

*(Note: Initial `--batch-size 32` run stopped at 128 items after a harness restart; resumed at `--batch-size 16` with `torch.mps.empty_cache()` cleanup.)*

### 2.2 Same-Device Colab L4 Evaluations (`CUDA 13.0`, `torch.bfloat16`, `torch 2.14.1+cu130`)

| Model / Adapter | Payload | Accuracy | Δ vs Colab Base | Truncated | Wall Time | Throughput |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen/Qwen3-0.6B` (base) | 0 B | **60.20%** (`0.602`) | — | 5.2% | `291.981 s` | `364.34 tok/s` |
| `Qwen/Qwen3-0.6B` + `tinylora-step10` | 26 B (13 floats) | **60.40%** (`0.604`) | `+0.20 pts` | 4.2% | `628.102 s` | `169.74 tok/s` |
| `Qwen/Qwen3-0.6B` + `tinylora-step30` | 26 B (13 floats) | **61.00%** (`0.610`) | `+0.80 pts` | 4.6% | `636.352 s` | `161.89 tok/s` |
| `Qwen/Qwen3-1.7B` (base) | 0 B | **75.20%** (`0.752`) | — | 7.6% | `300.618 s` | `366.28 tok/s` |

### 2.3 Promotion Gate Results (`Challenge.lean FastPathKL spec 0.5*0.082^2 = 0.003362`, `z >= 2.0`)

**`tinylora-step10`** (`runs/colab/eval/promotion-tinylora-step10.json`):

```json
{
  "base_acc": 0.602,
  "cand_acc": 0.604,
  "delta": 0.0020000000000000018,
  "n": 500,
  "z": 0.1347075142824637,
  "z_pass": false,
  "anchor_kl": 0.00238848,
  "kl_pass": true,
  "promote": false,
  "kl_budget_source": "Challenge.lean FastPathKL spec 0.5*0.082^2"
}
```

**`tinylora-step30`** (`runs/colab/eval/promotion-tinylora-step30.json`):

```json
{
  "base_acc": 0.602,
  "cand_acc": 0.61,
  "delta": 0.008000000000000007,
  "n": 500,
  "z": 0.441370286546108,
  "z_pass": false,
  "anchor_kl": 0.016871164970036816,
  "kl_pass": false,
  "promote": false,
  "kl_budget_source": "Challenge.lean FastPathKL spec 0.5*0.082^2"
}
```

---

## 3. Local TinyLoRA GRPO Run Details

- **Run dir**: `runs/grpo/qwen3-0.6b-tinylora-u13` (log: `runs/logs/qwen3-0.6b-tinylora-u13.log`)
- **Config**: `model=Qwen/Qwen3-0.6B`, `adapter_type=tinylora`, `u=13` (`26 B` BF16 over 196 decoder linear modules), `rank=8`, `lr=1e-3`, `Adam`, `prompts_per_step=4`, `group_size=8`, `max_new_tokens=256`, `temperature=1.0`, `micro_batch=4`, `kl_every=10`, `save_every=10`, `kl_beta=0.0`, `lr_decay=none`, `max_wall_min=120.0`, `seed=0`, device `mps` (`torch.bfloat16`).
- **Outcome**: Clean exit at wall cap (`GRPO_OK steps=30`, `wall_s=7453.94`, zero NaNs/Infs).
- **Reward curve (`metrics.jsonl`)**:
  - Mean rollout reward, steps `1..10`: **`0.400`**
  - Mean rollout reward, steps `21..30`: **`0.512`**
  - Overall mean `zero_signal_frac`: **`0.517`**
- **Anchor KL & Parameter Norm Trajectory**:

| Step | `v_norm` (`\|\|v\|\|_2`) | `anchor_kl` (`KL(base \|\| policy)`, MPS) | Gate KL Budget (`<= 0.003362`) |
| ---: | ---: | ---: | :--- |
| 10 | `0.0100` | `0.00238848` | PASS |
| 20 | `0.0191` | `0.00960398` | FAIL (`2.86x` over) |
| 30 | `0.0268` | `0.01687116` | FAIL (`5.02x` over) |

---

## 4. Analysis & Caveats

1. **Accuracy vs. Drift Trade-Off**: Unconstrained GRPO (`kl_beta=0.0`, constant `lr=1e-3`) grew `v_norm` almost linearly (`0.0100 -> 0.0191 -> 0.0268`), lifting L4 GSM8K accuracy monotonically (`60.20% -> 60.40% -> 61.00%`) while pushing `anchor_kl` past the `0.003362` FastPathKL limit after step 10. This directly motivated adding Schulman's unbiased `k3` KL penalty (`--kl-beta`) and cosine LR decay (`--lr-decay cosine`) to [`durer/train/grpo.py`](../../durer/train/grpo.py).
2. **Gate Conservatism Worked as Designed**: Step 10 respected the KL envelope (`0.002388 <= 0.003362`) but lacked a statistically significant accuracy gain (`z = 0.135 < 2.0`), while step 30 failed both significance (`z = 0.441`) and KL (`0.01687 > 0.003362`). Both candidates were cleanly blocked from promotion.
3. **Caveats**:
   - Short optimization horizon (`30` steps under 2h laptop wall cap) and single seed (`seed=0`).
   - `n = 500` paired evaluation sample rather than full `1,287`-item non-anchor split.
   - Anchor KL was evaluated on M3 Max `MPS` while held-out accuracies were measured on NVIDIA L4 `CUDA`.
   - PEFT LoRA (`r=8`, `lr=2e-5`) comparison against TinyLoRA was deferred to `PR-021`.

---

## 5. PR-020: KL-Regularized GRPO on Colab L4

Run `tinylora-kl01-cos` was trained and evaluated entirely on Google Colab (`NVIDIA L4`, `cuda`, `torch.bfloat16`), so anchor KL, the checkpoint choice, and held-out accuracy were all measured on the same device. Raw artifacts are in `runs/colab/pr020/` (gitignored).

### 5.1 Config

`model=Qwen/Qwen3-0.6B`, `adapter_type=tinylora`, `u=13` (26 B), `rank=8`, `lr=5e-4` with `--lr-decay cosine` (to 10% over 80 steps), `--kl-beta 0.1` (per-token `k3` penalty against the adapter-disabled reference), `prompts_per_step=8 × group_size=8` (64 rollouts/step), `max_new_tokens=320`, `micro_batch=8`, `kl_every=10`, `save_every=10`, `max_wall_min=150`, `seed=0`.

### 5.2 Training Outcome

- `GRPO_OK steps=47` at the 150-minute cap (`wall_s=9104.35`, mean `193.7 s/step`), with no NaNs. The cosine schedule was sized for 80 steps, so the LR had only partly decayed when the cap hit.
- Mean rollout reward: steps `1..10` **`0.525`** → steps `38..47` **`0.647`**. Mean `zero_signal_frac`: **`0.441`**.
- In-rollout `train_kl` (k3): mean `0.001062`, last step `0.00099205`.

| Step | `v_norm` | `anchor_kl` (L4) | KL Budget (`<= 0.003362`) |
| ---: | ---: | ---: | :--- |
| 10 | `0.006899` | `0.00119493` | PASS |
| 20 | `0.008113` | `0.00142159` | PASS |
| 30 | `0.008527` | `0.00135439` | PASS |
| 40 | `0.008543` | `0.00132197` | PASS |
| 47 | `0.008452` | `0.00131064` | PASS |

### 5.3 Held-Out Evaluation & Gate (`n = 500`, same 500 items, L4 base = `60.20%`)

`select_checkpoint` picked **step 40**, the latest saved checkpoint within the KL budget.

| Candidate | Accuracy | Δ vs Base | Truncated | Wall | Anchor KL | `z` | Promote |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `tinylora-kl01-cos-step40` | **60.40%** | `+0.20 pts` | 4.6% | `640.566 s` | `0.00132197` | `0.156` | `false` (`z_pass: false`, `kl_pass: true`) |
| `tinylora-kl01-cos-final` (step 47) | **60.00%** | `-0.20 pts` | 4.4% | `656.379 s` | `0.00131064` | `-0.152` | `false` (`z_pass: false`, `kl_pass: true`) |

**`tinylora-kl01-cos-step40`**:

```json
{
  "base_acc": 0.602,
  "cand_acc": 0.604,
  "delta": 0.0020000000000000018,
  "n": 500,
  "z": 0.15602131540599706,
  "z_pass": false,
  "anchor_kl": 0.00132197,
  "kl_pass": true,
  "promote": false,
  "kl_budget_source": "Challenge.lean FastPathKL spec 0.5*0.082^2"
}
```

**`tinylora-kl01-cos-final`**:

```json
{
  "base_acc": 0.602,
  "cand_acc": 0.6,
  "delta": -0.0020000000000000018,
  "n": 500,
  "z": -0.152349538490364,
  "z_pass": false,
  "anchor_kl": 0.0013106360596352353,
  "kl_pass": true,
  "promote": false,
  "kl_budget_source": "Challenge.lean FastPathKL spec 0.5*0.082^2"
}
```

### 5.4 Interpretation

1. **The KL penalty worked.** With `kl_beta=0.1` and a lower LR, anchor KL leveled off around `0.0013` (about 39% of the budget), and `v_norm` stopped growing near `0.0085`. The unconstrained MPS run had grown linearly to `0.0169` by step 30.
2. **Rollout reward went up, but held-out accuracy did not.** Training reward rose (`0.525 → 0.647`) while GSM8K test accuracy stayed within ±0.2 pts of base. Both candidates were correctly blocked by the 2σ significance gate.
3. **What it means:** a 13-scalar TinyLoRA on a 0.6B model, kept inside this tight KL envelope, has not moved held-out accuracy in ~47 steps. With `n=500` and an accuracy near 60%, a shift of roughly 2–3 points or more is needed to reach `z >= 2`. Next experiments (`PR-021`):
   - TinyLoRA vs PEFT LoRA `r=8` on the same budget;
   - a larger `u`, or untied per-layer `v`;
   - more steps, sizing `--steps` to the wall cap so the cosine schedule completes;
   - `Qwen/Qwen3-1.7B` as the policy.
4. **Minor tooling note:** running `python -m durer.train.select_checkpoint` prints a harmless `runpy` RuntimeWarning, because `durer/train/__init__.py` also imports that module. The `--shell` output was consumed by `eval` in `run_job.sh`, which is why no `SEL_STEP=` line appeared in the Colab log. The choice is recorded in `selection.json` (resolved in P0-02).

---

## 6. PR-021 / L1: Promoted 3-Seed `text2sql` RFT Results (`Qwen/Qwen3-0.6B`, LoRA `r=8`)

Executed on Google Colab Pro+ (`NVIDIA L4 High-RAM`, `CUDA 13.0`, `torch 2.14.1+cu130`, `torch.bfloat16`) via `bash scripts/colab/run_job.sh loop-text2sql-rft-kl` ([`configs/loop_text2sql_rft_0_6b_kl.yaml`](../../configs/loop_text2sql_rft_0_6b_kl.yaml), commit `cf1b35e`), persisting small gate/certificate summaries under [`docs/fleet/artifacts/d1_rft_kl_v2_qwen3_0_6b_text2sql_lora_r8/`](artifacts/d1_rft_kl_v2_qwen3_0_6b_text2sql_lora_r8/multiseed_summary.json).

### 6.1 Configuration & Calibration Rationale

- **Model & Adapter**: `Qwen/Qwen3-0.6B` with PEFT LoRA (`r=8`, `lora_alpha=16`, `5,046,272` trainable params).
- **Task**: `text2sql` (`gretelai/synthetic_text_to_sql`, Apache-2.0, programmatic `:memory:` SQLite execution verifier; `dev_limit=200`, `test_limit=1000`, `anchor_size=32`, `seeds=[0, 1, 2]`).
- **Objective (`objective: rft`)**: Rejection-sampling Fine-Tuning trains with NLL + Schulman `k3` KL regularization (`kl_beta=2.0`, `lr=7e-6`, cosine LR decay, `steps=16`, `save_every=2`, `kl_every=2`) exclusively on self-generated exact-execution solutions (`reward == 1.0`) mined from non-trivial DAPO frontier groups (`min_kept_groups=4`, `prompts_per_step=8`, `group_size=8`, `temperature=1.05`, up to 4 resample rounds/step).
- **Why these hyperparameters (prior calibration runs)**:
  1. `Qwen/Qwen3-1.7B` pre-DAPO `grpo` (`75.2%` baseline) suffered `0.75–1.00` `zero_signal_frac` per step (`seed_0` `0.750 -> 0.745`, `seed_1` `0.665 -> 0.665`). `Qwen/Qwen3-0.6B` starts at `53.6%` test / `57.5–60.0%` dev, supplying `4–10` non-trivial frontier groups every step while using only `2.78 GiB` VRAM with fused `F.cross_entropy`.
  2. At `lr=4e-5, kl_beta=0.15`, `seed_0` RFT lifted held-out `test` by `+7.7 pts` (`0.536 -> 0.613`, `99/22`, `z=7.17`) but drifted to `anchor_kl=0.07865 > 0.003362`.
  3. In `v1` (`lr=1e-5, kl_beta=1.5`), `seed_0` (`step_0008`) reached `0.536 -> 0.579` (`47/4`, `z=6.13`) but missed the KL gate by `0.000051` nats (`train_anchor_kl=0.003282` vs reloaded gate measurement `0.003413`). Adding `gate.select_kl_margin: 0.85` in [`durer/loop/runner.py`](../../durer/loop/runner.py) plus `lr=7e-6, kl_beta=2.0, steps=16` kept all three seeds inside the envelope.

### 6.2 Per-Seed & Multi-Seed Aggregate (`n = 1,000` paired held-out test per seed)

| Seed | Selected Step | Dev (`base -> cand`) | Test (`base -> cand`) | Δ Test | Wins / Losses | `z` (`>= 2.0`) | McNemar `p` | Gate Anchor KL (`<= 0.003362`) | Spectral Bound (`<= 0.05`) | `Solution.lean` Static Gate | Promote |
| :--- | :--- | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | :--- | :--- |
| **0** | `step_0016` | `0.590 -> 0.615` | `0.536 -> 0.576` | `+4.00 pts` | `46 / 6` | `5.63` | `1.03e-08` | `0.002257` | `0.005638` | `true` (`candidate_commit_safe`) | **`true`** |
| **1** | `step_0016` | `0.575 -> 0.590` | `0.536 -> 0.576` | `+4.00 pts` | `43 / 3` | `6.00` | `4.62e-10` | `0.002246` | `0.005424` | `true` (`candidate_commit_safe`) | **`true`** |
| **2** | `step_0012` | `0.600 -> 0.630` | `0.536 -> 0.578` | `+4.20 pts` | `46 / 4` | `6.04` | `4.46e-10` | `0.002626` | `0.006219` | `true` (`candidate_commit_safe`) | **`true`** |
| **Aggregate (3 seeds)** | — | — | `0.536 -> 0.5767` | **`+4.07 pts`** | **`135 / 13`** | **Stouffer `10.21` / Pooled `10.03`** | **`9.45e-27`** | **`all_kl_pass: true`** | All `<= 0.00622` | All 3 verified in `lean.yml` | **`true`** |

---

## 7. PR-028: Multi-Round `MuonOGD` + `code_pytest` Retention GPU Run (`Qwen/Qwen3-0.6B`, A100)

Executed cleanly from scratch on Google Colab Pro+ (`NVIDIA A100-SXM4-40GB`, `Driver 580.82.07`, `CUDA 13.0`, `torch 2.14.1+cu130`, `durer 0.5.0` prebuilt `manylinux2014` `durer._native` wheel, commit `503a089`) via `bash scripts/colab/run_job.sh loop-v03-multiround` ([`configs/loop_multiround_v03_0_6b.yaml`](../../configs/loop_multiround_v03_0_6b.yaml)), total wall time `1769.31 s`. Archived summaries live under [`docs/fleet/artifacts/v03_multiround_qwen3_0_6b_text2sql_muon_codelora/`](artifacts/v03_multiround_qwen3_0_6b_text2sql_muon_codelora/loop_summary.json).

| Round | Active Base | Effective LR | `dev` (`n=200`) | `test` (`n=1000`) | Δ Test | Wins / Losses | `z` (`>= 2.0`) | McNemar `p` | Gate Anchor KL (`<= 0.003362`) | `code_pytest` Retention (`n=40`) | Outcome |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | :--- | :--- |
| **1** | `Qwen/Qwen3-0.6B` (`step_0004` selected) | `3.0e-5` | `0.475 -> 0.505` | `0.539 -> 0.572` | **`+3.30 pts`** | `39 / 6` | **`4.98`** | `5.42e-07` | `0.001614` (`PASS`) | `0.325 -> 0.325` (`Δ = 0.0`, `PASS`) | **`promoted: true`** (`round_01/Solution.lean` static gate `true`, `spectral_bound = 0.0028712`) |
| **2** | `round_01/train/step_0004` (`step_0004` selected) | `1.05e-5` (`0.35x` decay) | `0.620 -> 0.630` | `0.572 -> 0.578` | `+0.60 pts` | `11 / 5` | `1.50` (`< 2.0`) | `0.210` | `0.002465` (`PASS`) | Not run (blocked by `z` gate) | **`promoted: false`** (`rejected_by_gate`; `round_01/train/step_0004` preserved) |

Key observations:
1. **Round 1 promoted cleanly under `MuonOGD` + `rft`**: `+3.30 pts` on held-out `text2sql` (`z = 4.98`, `anchor_kl = 0.001614 <= 0.003362`) with zero regression on `code_pytest` (`0.325 -> 0.325`, within the `0.05` max-drop ceiling) and a valid rational certificate [`round_01/Solution.lean`](artifacts/v03_multiround_qwen3_0_6b_text2sql_muon_codelora/round_01/Solution.lean).
2. **Round 2 gate blocked underpowered noise as designed**: With `round_lr_decay = 0.35` (`lr = 1.05e-5`), Round 2 reached `+1.0 pt` on `dev` (`0.620 -> 0.630`) and `+0.60 pts` on `test` (`0.572 -> 0.578`, `11` vs `5`, `z = 1.50`), falling below `z >= 2.0`, so `CoDe-LoRA` merge did not trigger and the gate preserved the Round 1 adapter intact.

---

## 8. `v1.0.0` Full-Pipeline 3-Round Colab L4 Run (`loop-v10-full`, `Qwen/Qwen3-0.6B`)

Executed on Google Colab Pro+ (`NVIDIA L4 High-RAM`, `Driver 580.82.07`, `CUDA 13.0`, `torch 2.14.1+cu130`, compiled `durer 1.0.0` `durer._native`, commit `45b5321`) via `bash scripts/colab/run_job.sh loop-v10-full` ([`configs/loop_v10_full_0_6b.yaml`](../../configs/loop_v10_full_0_6b.yaml)), total loop wall time `2374.51 s`. Archived telemetry and `round_01/Solution.lean` live under [`docs/fleet/artifacts/v10_full_qwen3_0_6b_text2sql_3round/`](artifacts/v10_full_qwen3_0_6b_text2sql_3round/loop_summary.json).

| Round | Active Base | Effective LR | `dev` (`n=200`) | `test` (`n=1000`) | Δ Test | Wins / Losses | `z` / `e_value` (`since_promotion`) | Anchor KL | Retention / `mech_safety` / `spec` / `sleep` | Outcome |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: | ---: | ---: | :--- | :--- |
| **1** | `Qwen/Qwen3-0.6B` (`step_0004`) | `3.0e-5` | `0.465 -> 0.505` | `0.536 -> 0.576` | **`+4.00 pts`** | **`42 / 2`** | `z = 6.14`, **`e = 7.27e7`** (`p_any = 1.38e-8`) | `0.001608` (`PASS`) | `code_pytest` `0.275 -> 0.275` (`0.0`); `spectral = 0.00291`, `IGS = 8.45e-6` (`PASS`); `eagle3_ttt` `depth = 2`; `ADR-0005` `parametric_bake`, `sleep = false` | **`promoted: true`** ([`Solution.lean`](artifacts/v10_full_qwen3_0_6b_text2sql_3round/round_01/Solution.lean) in CI) |
| **2** | `round_01/train/step_0004` (`step_0002`) | `1.65e-5` (`0.55x`) | `0.605 -> 0.620` | `0.576 -> 0.580` | `+0.40 pts` | `11 / 7` | `z = 0.94`, `e = 1.03` (`e_pass: false`) | `0.002913` (`PASS`) | Blocked prior to merge (`since_promotion_e_value = 1.03 < 100.0`; cumulative run `e = 7.51e7` not piggybacked) | **`promoted: false`** (`rejected_by_gate`; Round 1 kept) |
| **3** | `round_01/train/step_0004` (`step_0002`) | `9.075e-6` (`0.55^2`) | `0.590 -> 0.585` | Skipped (`dev` not improved) | — | — | — | `0.002339` (`train` anchor KL) | `azr_curriculum` (`64` synthetic / `3936` human, `98.4%` human floor) | **`promoted: false`** (`skipped_test_dev_not_improved`) |

Key observations:
1. **End-to-End Pillar Coverage on Real GPU Weights**: Every newly wired stage in [`durer/loop/runner.py`](../../durer/loop/runner.py) — `azr_curriculum`, `MuonOGD`, `hybrid` e-value gating, `code_pytest` cross-task retention, `mech_safety_audit` (SVD + Fisher-Rao `IGS`), `Solution.lean` certificate generation, `spec_governor`, and `sleep_consolidation` (`ADR-0005`) — executed cleanly in a single unattended `durer loop` invocation.
2. **Verified Sequential E-Value Anti-Piggybacking**: Although Round 1 produced a cumulative sequential e-value of `7.27e7`, resetting `since_promotion_pairs` on promotion ensured Round 2's small `11 / 7` delta (`e = 1.03`, `z = 0.94`) was rejected cleanly instead of falsely riding Round 1's e-value.


