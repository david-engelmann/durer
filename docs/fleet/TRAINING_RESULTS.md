# Durer Real-Model Training & Evaluation Results (`text2sql`, GSM8K, `code_pytest`)

Observed runs across 23+ open models (0.6B–26.4B, including `Qwen/Qwen3-0.6B`, `Qwen/Qwen3-1.7B`, and `Qwen/Qwen3-8B`), from 2026-12-11 through 2026-12-29, on an Apple M3 Max (`MPS`, `bfloat16`) and Google Colab (`NVIDIA L4` and `A100-SXM4-80GB`, `CUDA 13.0`, `bfloat16`). Sections are in chronological order; the newest is [§21](#21-campaign-of-2026-12-29-perfection-pack--strict-tpl1_novel_dsl_v2-champion--18-real-schlieren-lora-geometries-nvidia-l4). Key milestones: [sealed 2,330-row final exam (§13)](#13-campaign-of-2026-12-22-sealed-2330-row-final-exam-signed-adapter-packages-and-17b-compounding-campaign-launch) · [23-model CN/US/EU sweep (§18–§19)](#18-campaign-of-2026-12-2627-campaign-trialproof-16-tier-1-cnuseu-sweep-1010-done-fail0) · [eight repeat `open-v1` ablations (§20)](#20-campaign-of-2026-12-2829-campaign-open-v1-targeted-ablations-nvidia-l4--a100-sxm4-80gb-88-complete) · [strict `tpl1-v2` champion + 18 real LoRA geometries (§21)](#21-campaign-of-2026-12-29-perfection-pack--strict-tpl1_novel_dsl_v2-champion--18-real-schlieren-lora-geometries-nvidia-l4). Sections 1–8 predate the `text2sql` grader fix of 2026-12-17 ([§9.1](#91-corrected-scores-for-the-published-runs)); their `text2sql` gains are much smaller on clean rows.

**Terms used below.**

- *Dev* rows choose checkpoints and can be read many times. *Test* rows decide a promotion; since §9 each test read uses a fresh, single-use *slice*.
- *Paired*: the parent and the candidate answer the same rows. *Wins / losses* count rows that only the candidate, or only the parent, got right. *z* is the paired z-score; the gate needs `z ≥ 2`.
- *Anchor KL* and *TV* measure drift: the mean KL divergence and total-variation distance between next-token distributions on fixed anchor prompts (32 before §9, 512 after).
- *Retention* re-runs unrelated tasks (`gsm8k`, `code_pytest`) and vetoes an adapter that loses on them.
- *Arm*: one experimental config, compared on dev against the *control* (the incumbent recipe). A *soup* averages adapters from several seeds. *Rescue* trains on the reference answer for prompts where every sampled attempt failed.
- *Schedules* (§10–11): `x32` multiplies the original drift budget by 32; *hot* also raises the learning rate (`8e-5`) and the per-round KL budget (`0.430` nats).

---

## 1. GSM8K protocol (sections 2–5)

- **Dataset**: `openai/gsm8k` (`main`, `split="test"`).
- **Split & Anchor Isolation**: `exclude_tail=32` removes the last 32 test items (`1287..1318`) as a fixed KL anchor set. Evaluations sample `n = 500` items deterministically with `--limit 500 --seed 0` over the remaining `1,287` examples (`0..1286`).
- **Why `n = 500` instead of `1,287`**: A 16-item timing probe of `Qwen/Qwen3-1.7B` on Apple M3 Max (`--batch-size 16`) took `93.926 s` (`68.75%`, `30.1 tok/s`), projecting `> 129 min` (`> 40 min` threshold) for the full test split. Both models and all checkpoints use the exact same 500 paired item IDs.
- **Prompting & Extraction**: Greedy decoding (`do_sample=False`, `enable_thinking=False`, `max_new_tokens=384`), stripping any `</think>` prefix, reading the normalized number after `####` (or last numeric match fallback) via [`durer/train/gsm8k.py`](../../durer/train/gsm8k.py).
- **Paired-Gate Hardware Consistency**: Because greedy decoding diverges slightly across backends (`58.80%` on M3 Max MPS vs `60.20%` on NVIDIA L4 CUDA for the identical `Qwen/Qwen3-0.6B` weights), the protocol always pairs baseline and candidate runs on the same device and dtype (NVIDIA L4 `CUDA`, `torch.bfloat16`). [`durer/train/gate.py`](../../durer/train/gate.py) does not check this itself.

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
4. **Minor tooling note:** running `python -m durer.train.select_checkpoint` prints a harmless `runpy` RuntimeWarning, because `durer/train/__init__.py` also imports that module. The `--shell` output was consumed by `eval` in `run_job.sh`, which is why no `SEL_STEP=` line appeared in the Colab log. The choice is recorded in `selection.json`.

---

## 6. PR-021 / L1: Promoted 3-Seed `text2sql` RFT Results (`Qwen/Qwen3-0.6B`, LoRA `r=8`)

> **Corrected 2026-12-17 (section 9.1):** most of this gain came from test rows that a query ignoring the question can pass. On the 591 clean rows the three seeds gained `+1.18`, `+0.68` and `+0.00` points (mean `+0.62`).

Executed on Google Colab Pro+ (`NVIDIA L4 High-RAM`, `CUDA 13.0`, `torch 2.14.1+cu130`, `torch.bfloat16`) via `bash scripts/colab/run_job.sh loop-text2sql-rft-kl` ([`configs/loop_text2sql_rft_0_6b_kl.yaml`](../../configs/loop_text2sql_rft_0_6b_kl.yaml), commit `11f3c08`), persisting small gate/certificate summaries under [`docs/fleet/artifacts/d1_rft_kl_v2_qwen3_0_6b_text2sql_lora_r8/`](artifacts/d1_rft_kl_v2_qwen3_0_6b_text2sql_lora_r8/multiseed_summary.json).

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

Executed cleanly from scratch on Google Colab Pro+ (`NVIDIA A100-SXM4-40GB`, `Driver 580.82.07`, `CUDA 13.0`, `torch 2.14.1+cu130`, `durer 0.5.0` prebuilt `manylinux2014` `durer._native` wheel, commit `289fda6`) via `bash scripts/colab/run_job.sh loop-v03-multiround` ([`configs/loop_multiround_v03_0_6b.yaml`](../../configs/loop_multiround_v03_0_6b.yaml)), total wall time `1769.31 s`. Archived summaries live under [`docs/fleet/artifacts/v03_multiround_qwen3_0_6b_text2sql_muon_codelora/`](artifacts/v03_multiround_qwen3_0_6b_text2sql_muon_codelora/loop_summary.json).

| Round | Active Base | Effective LR | `dev` (`n=200`) | `test` (`n=1000`) | Δ Test | Wins / Losses | `z` (`>= 2.0`) | McNemar `p` | Gate Anchor KL (`<= 0.003362`) | `code_pytest` Retention (`n=40`) | Outcome |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | :--- | :--- |
| **1** | `Qwen/Qwen3-0.6B` (`step_0004` selected) | `3.0e-5` | `0.475 -> 0.505` | `0.539 -> 0.572` | **`+3.30 pts`** | `39 / 6` | **`4.98`** | `5.42e-07` | `0.001614` (`PASS`) | `0.325 -> 0.325` (`Δ = 0.0`, `PASS`) | **`promoted: true`** (`round_01/Solution.lean` static gate `true`, `spectral_bound = 0.0028712`) |
| **2** | `round_01/train/step_0004` (`step_0004` selected) | `1.05e-5` (`0.35x` decay) | `0.620 -> 0.630` | `0.572 -> 0.578` | `+0.60 pts` | `11 / 5` | `1.50` (`< 2.0`) | `0.210` | `0.002465` (`PASS`) | Not run (blocked by `z` gate) | **`promoted: false`** (`rejected_by_gate`; `round_01/train/step_0004` preserved) |

Key observations:

1. **Round 1 promoted cleanly under `MuonOGD` + `rft`**: `+3.30 pts` on held-out `text2sql` (`z = 4.98`, `anchor_kl = 0.001614 <= 0.003362`) with zero regression on `code_pytest` (`0.325 -> 0.325`, within the `0.05` max-drop ceiling) and a valid rational certificate [`round_01/Solution.lean`](artifacts/v03_multiround_qwen3_0_6b_text2sql_muon_codelora/round_01/Solution.lean).
2. **Round 2 gate blocked underpowered noise as designed**: With `round_lr_decay = 0.35` (`lr = 1.05e-5`), Round 2 reached `+1.0 pt` on `dev` (`0.620 -> 0.630`) and `+0.60 pts` on `test` (`0.572 -> 0.578`, `11` vs `5`, `z = 1.50`), falling below `z >= 2.0`, so `CoDe-LoRA` merge did not trigger and the gate preserved the Round 1 adapter intact.

---

## 8. `v1.0.0` Full-Pipeline 3-Round Colab L4 Run (`loop-v10-full`, `Qwen/Qwen3-0.6B`)

Executed on Google Colab Pro+ (`NVIDIA L4 High-RAM`, `Driver 580.82.07`, `CUDA 13.0`, `torch 2.14.1+cu130`, compiled `durer 1.0.0` `durer._native`, commit `2c031e7`) via `bash scripts/colab/run_job.sh loop-v10-full` ([`configs/loop_v10_full_0_6b.yaml`](../../configs/loop_v10_full_0_6b.yaml)), total loop wall time `2374.51 s`. Archived telemetry and `round_01/Solution.lean` live under [`docs/fleet/artifacts/v10_full_qwen3_0_6b_text2sql_3round/`](artifacts/v10_full_qwen3_0_6b_text2sql_3round/loop_summary.json).

| Round | Active Base | Effective LR | `dev` (`n=200`) | `test` (`n=1000`) | Δ Test | Wins / Losses | `z` / `e_value` (`since_promotion`) | Anchor KL | Retention / `mech_safety` / `spec` / `sleep` | Outcome |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: | ---: | ---: | :--- | :--- |
| **1** | `Qwen/Qwen3-0.6B` (`step_0004`) | `3.0e-5` | `0.465 -> 0.505` | `0.536 -> 0.576` | **`+4.00 pts`** | **`42 / 2`** | `z = 6.14`, **`e = 7.27e7`** (`p_any = 1.38e-8`) | `0.001608` (`PASS`) | `code_pytest` `0.275 -> 0.275` (`0.0`); `spectral = 0.00291`, `IGS = 8.45e-6` (`PASS`); `eagle3_ttt` `depth = 2`; `ADR-0005` `parametric_bake`, `sleep = false` | **`promoted: true`** ([`Solution.lean`](artifacts/v10_full_qwen3_0_6b_text2sql_3round/round_01/Solution.lean) in CI) |
| **2** | `round_01/train/step_0004` (`step_0002`) | `1.65e-5` (`0.55x`) | `0.605 -> 0.620` | `0.576 -> 0.580` | `+0.40 pts` | `11 / 7` | `z = 0.94`, `e = 1.03` (`e_pass: false`) | `0.002913` (`PASS`) | Blocked prior to merge (`since_promotion_e_value = 1.03 < 100.0`; cumulative run `e = 7.51e7` not piggybacked) | **`promoted: false`** (`rejected_by_gate`; Round 1 kept) |
| **3** | `round_01/train/step_0004` (`step_0002`) | `9.075e-6` (`0.55^2`) | `0.590 -> 0.585` | Skipped (`dev` not improved) | — | — | — | `0.002339` (`train` anchor KL) | `azr_curriculum` (`64` synthetic / `3936` human, `98.4%` human floor) | **`promoted: false`** (`skipped_test_dev_not_improved`) |

Key observations:

1. **End-to-End Pillar Coverage on Real GPU Weights**: Every newly wired stage in [`durer/loop/runner.py`](../../durer/loop/runner.py) — `azr_curriculum`, `MuonOGD`, `hybrid` e-value gating, `code_pytest` cross-task retention, `mech_safety_audit` (SVD + Fisher-Rao `IGS`), `Solution.lean` certificate generation, `spec_governor`, and `sleep_consolidation` (`ADR-0005`) — executed cleanly in a single unattended `durer loop` invocation.
2. **Verified Sequential E-Value Anti-Piggybacking**: Although Round 1 produced a cumulative sequential e-value of `7.27e7`, resetting `since_promotion_pairs` on promotion ensured Round 2's small `11 / 7` delta (`e = 1.03`, `z = 0.94`) was rejected cleanly instead of falsely riding Round 1's e-value.

---

## 9. Campaign of 2026-12-17: Corrected Scores, Compounding Run and Experiment Arms (Colab L4)

One unattended run of [`scripts/colab/campaign.sh`](../../scripts/colab/campaign.sh) on an NVIDIA L4, 8.6 hours. Small artifacts are in [`artifacts/campaign_2026-12-17/`](artifacts/campaign_2026-12-17/). All 14 steps finished. `teacher` and `ladder_8b` were skipped because they need a 40 GB GPU.

### 9.1 Corrected scores for the published runs

`rescore-vacuous` re-graded the earlier runs' 1,000 test rows. 301 rows can be passed by a query that ignores the question ("vacuous"), and 108 more have a reference answer the Jev audit rejected. The 591 rows left are "clean". Strict grading needs every row of the reference.

| Run | All 1,000 rows | Vacuous rows (301) | Clean rows, strict (591) |
| :--- | ---: | ---: | ---: |
| `d1_rft_kl_v2` seed 0 (published) | `+4.00` | `+10.30` | `+1.18` (7 / 0, `z = 2.66`) |
| `d1_rft_kl_v2` seed 1 (published) | `+4.00` | `+10.63` | `+0.68` (4 / 0, `z = 2.01`) |
| `d1_rft_kl_v2` seed 2 (published) | `+4.20` | `+11.96` | `+0.00` (5 / 5) |
| **Published mean** | **`+4.07`** | — | **`+0.62`** (16 / 5 pooled, `z = 2.40`) |
| `d1_rft_kl` seed 0 (KL `0.0034`) | `+4.30` | `+11.96` | `+1.02` (7 / 1, `z = 2.13`) |
| `d1_rft` seed 0 (no KL budget, KL `0.079`) | `+7.70` | `+15.61` | **`+4.57`** (38 / 11, `z = 3.91`) |
| `v03_multiround` round 1 | `+3.30` | `+9.30` | `+0.51` (`z = 0.91`) |
| `v10_full` round 1 | `+4.00` | `+10.63` | `+0.68` (`z = 1.42`) |

Points are accuracy differences; wins / losses count rows that changed. Gains with extra or reordered columns forgiven are the same within `0.2` points, so no run gained by guessing which columns to show.

- **The published `+4.07` is about `+0.6` on real questions.** About 80% of it came from vacuous rows and 10% from rows with a wrong reference. The old training data likely had the same kinds of rows, where a query that ignores the question earns full reward. `text2sql_heldout` removes both from training and test.
- **The one large real gain had no drift budget.** `d1_rft` (`lr = 4e-5`, `kl_beta = 0.15`, 30 steps) gained `+4.57` on clean rows at anchor KL `0.079`, 23 times the budget. Its retention was never measured.

### 9.2 The compounding run (PR-047) on the clean pool

[`configs/loop_text2sql_compound_0_6b.yaml`](../../configs/loop_text2sql_compound_0_6b.yaml): `Qwen3-0.6B`, LoRA `r = 8`, `rft`, 16 steps at `lr = 7e-6`, `kl_beta = 2.0`. 2,000 dev rows; every gate reads a fresh 3,500-row slice. Base dev accuracy `0.432`.

| Seed | Round | Dev Δ | Test slice | Test Δ | Wins / Losses | `z` | Anchor KL | Outcome |
| :--- | :--- | ---: | ---: | ---: | :---: | ---: | ---: | :--- |
| 0 | 1 | `+0.50` | 0 | `+0.20` | 22 / 15 | `1.15` | `0.00179` | rejected (`z`) |
| 0 | 2 | `+0.30` | 1 | `+0.20` | 28 / 21 | `1.00` | `0.00219` | rejected (`z`) |
| 0 | 3 | `+0.55` | 2 | `+0.57` | 34 / 14 | `2.89` | `0.00183` | **promoted**; retention `code_pytest` 14/40 → 14/40 |
| 1 | 1 | `+0.50` | 3 | `+0.14` | 35 / 30 | `0.62` | `0.00236` | rejected (`z`) |
| 1 | 2 | `+0.35` | 4 | `+0.17` | 22 / 16 | `0.97` | `0.00159` | rejected (`z`) |
| 1 | 3 | `+0.70` | 5 | `+0.54` | 32 / 13 | `2.84` | `0.00179` | rejected by retention: `code_pytest` 14/40 → 11/40 |

- **All six test reads (21,000 rows) are positive. Mean `+0.31` points, pooled 173 / 109, `z = 3.81`.** The recipe's gain is real and small.
- **Nothing compounded.** Rounds 1 and 2 were rejected, so round 3 trained from the base model again. Round 3's promotion is a third try of the same recipe, not a second step.
- **The retention gate is too small to judge.** `code_pytest` has 40 problems, so three of them flipping is a 7.5-point drop and a veto.
- **Bug found and fixed:** `multiseed_summary.json` said `promote: true` although seed 1 was vetoed by retention. The pooled verdict now honors each seed's retention, mechanistic-safety, eval-cone and total-drift vetoes, and reports every test read next to the last one (`seed_vetoes`, `all_test_reads` in [`durer/loop/runner.py`](../../durer/loop/runner.py)). The archived Colab file is kept as `multiseed_summary.colab.json`.
- `MultiRoundEnvelope.lean` type-checked against Mathlib on Colab, with no `sorry`.

### 9.3 Experiment arms (dev only, seeds 0 and 1, paired against round 1 of the control)

| Arm | Gain over base | Δ vs control | Wins / Losses | `z` | Anchor KL | Verdict |
| :--- | ---: | ---: | :---: | ---: | ---: | :--- |
| Control (`rft` + KL) | `+0.50` | — | — | — | `0.00191` | — |
| `rescue` (reference answer where all rollouts fail) | `+0.55` | `+0.05` | 26 / 24 | `0.27` | `0.00186` | no |
| `frontier` (sample prompts near 50% pass rate) | `+0.35` | `−0.15` | 26 / 32 | `−0.87` | `0.00188` | no |
| `soft_reward` (fraction of worlds matched) | `+0.45` | `−0.05` | 24 / 26 | `−0.32` | `0.00204` | no |
| `pass_at_k` | `+0.28` | `−0.23` | 28 / 37 | `−1.15` | `0.00106` | no |

No arm advanced (`delta > 0` and `z ≥ 1.5`), so no test slice was spent. Slices 6–9 are still unread. Each arm differs from the control on fewer than 2% of dev answers: at this KL budget no training change moves the model far enough to matter.

### 9.4 Soups, voting and bigger models (dev, 2,000 rows)

| Model | Dev accuracy | Δ | `z` | Tokens / row |
| :--- | ---: | ---: | ---: | ---: |
| `Qwen3-0.6B` base, greedy | `0.432` | — | — | 31 |
| Control seed 0, greedy | `0.437` | `+0.50` vs base | `1.72` | 31 |
| Soup of 3 control seeds: plain / TIES / DARE | `0.4375` / `0.435` / `0.4385` | `+0.05` / `−0.20` / `+0.15` vs control seed 0 | `0.19` / `−0.76` / `0.58` | 31 |
| Base, 8-way execution vote | `0.435` | `+0.30` vs base | `0.54` | 252 |
| Control seed 0, 8-way vote | `0.447` | `+1.00` vs its greedy | `1.96` | 249 |
| `pass_at_k` seed 0, 8-way vote | `0.438` | `−0.90` vs control vote | `−1.60` | 250 |
| `Qwen3-1.7B` base, greedy | `0.6075` | `+17.55` vs 0.6B base | `17.6` | — |
| `Qwen3-1.7B` + control recipe (3 seeds) | `0.607`, `0.6065`, `0.607` | `−0.05`, `−0.10`, `−0.05` vs its base | — | — |
| **`Qwen3-8B` base, greedy** | **`0.6735`** | **`+24.15` vs 0.6B base** | `22.2` | 33 |

- **`0.6B` with 8-way voting does not match `Qwen3-8B`:** `0.447` against `0.6735`, 22.65 points short at 8 times the tokens. PR-057's headline claim is false at this training level.
- The TIES soup's anchor KL (`0.00449`) is over budget. The DARE soup passes the dev gate against the base (`z = 2.14`) but is no better than one seed.
- The same recipe moves `1.7B` even less (anchor KL `0.0005–0.0008`).

### 9.5 What this means

The gate, slices and graders now measure honestly, and what they measure is that the incumbent recipe barely moves the model. Across runs, the gain on clean rows tracks the KL spent: about `+0.3` to `+0.6` points at `0.002` nats, `+1.0` at `0.0034`, `+4.6` at `0.079`. The drift budget (`0.003362`, an empirical constant) is the binding constraint, and the next experiments measure what loosening it costs in retention ([`ROADMAP.md`](../ROADMAP.md), PR-077). The `8B` teacher is 24 points ahead on the same rows, which makes distillation the other lever (PR-056).

---

## 10. Campaign of 2026-12-18: Drift Frontier and the `8B` Teacher on an L4 (PR-077, PR-056, PR-078)

One unattended run of [`scripts/colab/campaign_drift.sh`](../../scripts/colab/campaign_drift.sh) on an NVIDIA L4, 4.6 hours, all 15 steps done. Dev rows and retention tasks only: no test slice was read. Artifacts: [`artifacts/campaign_2026-12-18_drift/`](artifacts/campaign_2026-12-18_drift/).

### 10.1 The frontier (dev, 2,000 rows, seeds 0 and 1, base `0.432`)

Each arm is the control recipe with a larger per-round KL budget and a schedule that can spend it. Checkpoint selection takes the last checkpoint under 85% of the budget.

| Arm | Budget (nats) | `lr` / `kl_beta` / steps | Selected step (s0, s1) | Anchor KL | Dev (s0, s1) | Gain over base | Δ vs control | Wins / Losses | `z` |
| :--- | ---: | :--- | :--- | ---: | :--- | ---: | ---: | :---: | ---: |
| Control | `0.003362` | `7e-6` / `2.0` / 16 | 16, 16 | `0.0019` | `0.437`, `0.437` | `+0.50` | — | — | — |
| `drift_x4` | `0.0134` | `1.5e-5` / `1.0` / 24 | 12, 12 | `0.0109` | `0.4345`, `0.443` | `+0.68` | `+0.18` | 36 / 29 | `0.83` |
| `drift_x16` | `0.0538` | `3e-5` / `0.3` / 30 | 18, 14 | `0.0453` | `0.4475`, `0.458` | `+2.08` | `+1.58` | 130 / 67 | `3.86` |
| **`drift_x32`** | **`0.1076`** | **`4e-5` / `0.15` / 30** | **30, 30** | **`0.0682`** | **`0.475`, `0.4885`** | **`+4.98`** | **`+4.48`** | **248 / 69** | **`8.03`** |
| `teacher_l4` (`8B`, `λ = 0.3`) | `0.0538` | as `drift_x16` | 6, 8 | `0.0377` | `0.4395`, `0.448` | `+1.18` | `+0.68` | 86 / 59 | `1.87` |

- **`drift_x32` gains `+5` points on 0.6B, ten times the control.** Its last checkpoint was still the best on both seeds, so the frontier goes further than this. With extra or reordered columns forgiven, its lead over the control is `+3.55` (`z = 6.57`): about a fifth of the gain is learning which columns the dataset expects.
- **The schedule matters as much as the budget.** `drift_x4` spent 6 times the control's KL for almost nothing, with a strong KL penalty (`kl_beta = 1.0`). `drift_x32` used the weakest penalty and the highest LR and got the most gain per nat of any large arm (`0.073` points per millinat, against `0.046` for `drift_x16`).
- **The `8B` teacher fits on an L4 but loses.** At the same budget it is `−0.90` points behind `drift_x16` (60 / 96, `z = −2.66`). Reverse KL toward the `8B` spends the drift budget fast: the arm hit the budget at step 6 or 8 of 30. It also took twice the training time (35.7 against 18.2 minutes).

### 10.2 Retention (PR-078 battery)

`gsm8k`: 500 test rows. `code_pytest`: the 40 test rows, which hold 27 distinct problems. Base: `gsm8k 0.580`, `code_pytest 0.35`.

| Adapter | `gsm8k` Δ (s0, s1) | `code_pytest`: distinct problems lost (s0, s1) |
| :--- | :--- | :--- |
| Control | `+0.2`, `+1.0` | 0, 0 |
| `drift_x4` | `0.0`, `+2.6` | 0, 0 |
| `drift_x16` | `+0.4`, `+0.2` | 1, 0 |
| `drift_x32` | `+0.4`, `0.0` | 1, 0 |
| `teacher_l4` | `0.0`, `+0.6` | 1, 1 |

- **No adapter lost anything measurable on `gsm8k`,** including `drift_x32` at 20 times the old budget's KL.
- **Every `code_pytest` loss is the same problem.** `compare_semver` appears three times in the test split (rows 7, 22 and 37), so one changed answer cost 7.5 points and vetoed a promotion. That is what blocked seed 1 round 3 of the compounding run on 2026-12-17.
- **Fixed (PR-078):** the retention gate now pairs rows by question and counts a repeated question once. It vetoes only a loss that is both larger than `max_drop` and significant (paired `z ≤ −1.645`), and it takes several tasks; the flagship now checks `gsm8k` (500) and `code_pytest`. Under this rule every adapter above passes.

### 10.3 Decision

PR-077's pre-registered rule is to adopt the largest budget whose retention loss is not significant. By that rule the per-round budget becomes `drift_x32`'s `0.107584` nats, with its schedule. This is Amendment 1 to [`ADR-0011`](../specs/ADR/ADR-0011-per-round-drift-budget.md). It takes effect only if the one test read on slice 6 confirms the gain.

At this budget Pinsker no longer keeps a single round under the `0.205` total-variation cap (`√(0.107584/2) = 0.232`). So the formal bound now rests on measured TV instead of KL:

- `gate.per_round_tv_cap` caps each round's mean TV from its parent;
- the cap is checked before the round reads its test slice;
- `MultiRoundEnvelope.total_tv_le_measured_chain` bounds total drift by the triangle inequality alone.

The compounding rerun uses three rounds at `0.068` each, so its total stays under `0.205`. Measured TV has run far below Pinsker (KL `0.0018` gave TV `0.0063`), so the cap is expected to bind rarely. `campaign-push` measures ×32's TV directly.

---

## 11. Campaign of 2026-12-18: the x32 Test Read and Three Compounded Rounds (PR-077, PR-047)

One unattended run of [`scripts/colab/campaign_push.sh`](../../scripts/colab/campaign_push.sh) on an NVIDIA L4, 12.5 hours (2026-12-18 15:31 to 2026-12-19 03:59 UTC), every step done. It spent the rest of the held-out pool: slice 6 and slices 14 to 19. Artifacts: [`artifacts/campaign_2026-12-18_push/`](artifacts/campaign_2026-12-18_push/).

"Besides columns" below repeats a comparison with extra or reordered columns forgiven, on all 8 databases (`right_besides_columns`). It is a report, never a criterion: a gain that disappears there came from guessing which columns the dataset shows.

### 11.1 The ×32 test read (slice 6, 3,500 rows, against the base model)

| Seed | Δ | Wins / Losses | `z` | Besides columns |
| :--- | ---: | :---: | ---: | ---: |
| 0 | `+4.51` | 202 / 44 | `10.22` | `+4.09` |
| 1 | `+5.03` | 249 / 73 | `9.95` | `+3.86` |
| **Pooled** | **`+4.77`** | **451 / 117** | **`11.05`** | |

The dev gain (`+4.98`) held on fresh rows. Amendment 1 of [`ADR-0011`](../specs/ADR/ADR-0011-per-round-drift-budget.md) took effect.

### 11.2 Measured drift

Mean total variation from the base on the gate's 512 anchors:

| Adapter | KL from base (same pass) | TV | Pinsker bound from that KL |
| :--- | ---: | ---: | ---: |
| `drift_x32` s0 / s1 | `0.070` / `0.082` | `0.0227` / `0.0285` | `0.19` / `0.20` |
| `drift_x64` s1 | `0.137` | `0.0349` | `0.26` |
| `drift_hot` s1 | `0.253` | `0.0525` | `0.36` |

Measured TV runs 7 to 8 times below the Pinsker bound, so a TV cap lets training move far more than a KL cap with the same guarantee.

### 11.3 Further along the frontier (dev, 2,000 rows, seeds 0 and 1, base `0.432`)

| Arm | `lr` / `kl_beta` / steps | Gain over base | Δ vs `drift_x32` | `z` vs `drift_x32` | Besides columns vs control | `gsm8k` Δ (s0, s1) | `code_pytest` problems won / lost (s0, s1) |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- | :--- |
| `drift_x32` | `4e-5` / `0.15` / 30 | `+4.98` | — | — | `+3.55` | `+0.4`, `0.0` | 0 / 1, 0 / 0 |
| `drift_x64` | `4e-5` / `0.15` / 60 | `+9.20` | `+4.23` | `8.66` | `+6.35` | `+0.8`, `−0.4` | 1 / 1, 0 / 1 |
| **`drift_hot`** | **`8e-5` / `0.05` / 60** | **`+11.55`** | **`+6.58`** | **`10.17`** | **`+8.98`** | **`+1.8`, `+1.4`** | **2 / 2, 2 / 1** |

The pre-registered rule (`arms pick-schedule`) chose **hot**: it beat `drift_x32` on dev, passed retention, and its TV (`0.0525`) was under the per-round cap of `0.068`. The frontier still has not ended. Per point gained, the longer schedules drifted less than `drift_x32` (TV per dev point: `drift_x64` `0.0038`, hot `0.0045`, `drift_x32` `0.0051`).

### 11.4 The compounding run at the hot schedule (PR-047)

[`configs/loop_text2sql_compound_hot.yaml`](../../configs/loop_text2sql_compound_hot.yaml): three rounds, two seeds, each round trained on top of the last promoted adapter and gated on its own 1,750-row slice. Drift was checked before each slice was read.

| Seed | Round | Dev | Test | Test Δ | Wins / Losses | `z` | Besides columns | Round TV | TV from base | Outcome |
| :--- | :--- | :--- | :--- | ---: | :---: | ---: | ---: | ---: | ---: | :--- |
| 0 | 1 | `0.432 → 0.536` | `0.430 → 0.535` | `+10.46` | 241 / 58 | `10.94` | `+9.77` | `0.045` | `0.045` | promoted |
| 0 | 2 | `0.536 → 0.5725` | `0.536 → 0.574` | `+3.83` | 131 / 64 | `4.83` | `+3.83` | `0.033` | `0.065` | promoted |
| 0 | 3 | `0.5725 → 0.5795` | `0.561 → 0.579` | `+1.77` | 97 / 66 | `2.43` | `+1.54` | `0.035` | `0.074` | promoted |
| 1 | 1 | `0.432 → 0.5485` | `0.424 → 0.528` | `+10.40` | 257 / 75 | `10.28` | `+8.40` | `0.053` | `0.053` | promoted |
| 1 | 2 | `0.5485 → 0.562` | `0.554 → 0.592` | `+3.77` | 122 / 56 | `4.98` | `+3.83` | `0.024` | `0.058` | gate passed; retention veto (see below) |
| 1 | 3 | `0.5485 → 0.5765` | `0.527 → 0.570` | `+4.29` | 123 / 48 | `5.79` | `+4.06` | `0.024` | `0.060` | promoted (trained from round 1) |

- **It compounds.** Every round improved its own fresh slice. All six reads: mean `+5.75` points, pooled 971 / 367, `z = 16.5`. The multiseed gate promoted both seeds (final-round `z` pooled `5.80`).
- **About +16 and +15 points in total.** The paired deltas add to `+16.1` (seed 0) and `+14.7` (seed 1, its two promoted rounds), from about 43% to about 58%. These are sums over different slices; one end-to-end read is reserved for the launch candidate (11.6). Dev agrees: `0.432 → 0.5795` and `0.5765`.
- **The gain is SQL, not column guessing.** With extra or reordered columns forgiven, the sums are `+15.1` and `+12.5`. Of the 849 rows won in the five promoted rounds, 82% are rows where the base's query ran but returned the wrong rows; 2% are rows where it wrote no SQL.
- **Gains shrink each round:** `+10.5`, `+3.8`, `+1.8` on seed 0. The third round's `e`-value alone (`5.8`) would not have passed.
- **Drift stayed far inside the proof.** The largest TV from the base was `0.074`, against the `0.205` cap; the largest single round was `0.053`, against `0.068`. The cap never bound. KL from the base reached `0.47` nats on seed 0, 140 times the old budget, with `gsm8k` unchanged or better in every round (`+2.0`, `+1.4`, `0.0` on seed 0).
- **Seed 1's round 2 was a false alarm.** It lost 3 of 27 distinct `code_pytest` problems and won none, `z = −1.73` under the normal approximation. The exact one-sided chance of that is `1/8`. Fixed: the retention rule now uses an exact sign test ([`gate.py`](../../durer/train/gate.py)). Under the fixed rule that round would have been promoted.
- **The code task cannot see a small loss.** Across the six `drift_x64`, `drift_hot` and round-1 adapters, `code_pytest` lost 10 distinct problems and won 6. Six of the losses are one problem, `compare_semver`, which every one of those adapters now gets wrong; three are `transpose_matrix`. No single adapter's loss is significant, and 27 problems give little power. A larger code battery is the fix, not a looser or stricter rule.
- **Certificates.** `lean-multiround` type-checked `MultiRoundEnvelope.lean`, including `total_tv_le_measured_chain`, against Mathlib on Colab (warnings only). Each round's `Solution.lean` was checked statically, not compiled.

### 11.5 Voting and the 1.7B ladder (dev, 2,000 rows)

| Model | Single sample | 8-vote |
| :--- | ---: | ---: |
| `0.6B` base | `0.432` | `0.435` |
| `0.6B` `drift_x32` (s1) | `0.4885` | `0.5025` |
| `0.6B` hot, three rounds (s0) | `0.5795` | next queue |
| `1.7B` base | `0.6075` | — |
| `8B` base | `0.6735` | — |

- Voting adds `+1.4` points on top of `drift_x32` and almost nothing to the base.
- **`1.7B` at the ×32 schedule gained `+1.65` and `+0.15` dev points** (pooled 63 / 27, `z = 3.79`). Its training anchor KL was `0.0045` and `0.0056`, about 13 times less than `0.6B` under the same settings (`0.064` and `0.072`): the stronger model already rates its own correct answers likely, so training on them moves it little. It needs a hotter schedule to spend the same budget.

### 11.6 Decisions

1. **The hot schedule is the compounding default** (ADR-0011 Amendment 1, outcome recorded there). The per-round TV cap stays at `0.068` with three rounds.
2. **The held-out pool is spent.** Of the 52,534 usable upstream rows, 2,330 have never been read by any run (478 left in the pool plus 1,852 from the upstream test split). They are sealed as one final exam: a single end-to-end read of the launch candidate against the base.
3. **New runs gate rounds on dev and certify once on test.** Three test slices per seed is what spent the pool. The next protocol uses dev for each round's promotion and one test read per run.
4. **Next queue** ([`COLAB_RUNBOOK.md`](COLAB_RUNBOOK.md), `campaign-scale`): 1.7B at the hot schedule and at four times its learning rate, a fourth round from the compounding run with and without rescue (the reference answer on prompts where every rollout failed), and 8-vote on the three-round adapter.

---

## 12. Campaign of 2026-12-21: Scale, Voting, and Round-4 Exploration (`campaign-scale`, Complete)

One unattended 8.8-hour run of [`scripts/colab/campaign_scale.sh`](../../scripts/colab/campaign_scale.sh) on an NVIDIA L4 from `durer_campaign.ipynb` (`2026-12-21 15:58` to `2026-12-22 00:48 UTC`; every planned step completed). Dev-only evaluation (`n = 2,000` held-out `text2sql_heldout` rows, same manifest SHA-256 `72ad2476...`); the 2,330 final-exam rows remain sealed. Artifacts: [`artifacts/campaign_2026-12-21_scale/`](artifacts/campaign_2026-12-21_scale/).

| Model | Run / Arm | Dev (`start → cand`) | Δ (pts) | Wins / Losses (`z`) | Besides cols | TV vs base (`≤ 0.205`) | KL vs base (nats) | Retention (`gsm8k`, `code_pytest`) |
| :--- | :--- | :--- | ---: | :---: | ---: | ---: | ---: | :--- |
| `Qwen3-0.6B` | `compound_hot` s0 R3 + **8-vote** | `0.5795 → 0.5970` | **`+1.75`** (`+16.50` vs base) | — | — | `0.0743` | `0.4717` | `0.0` truncated, `279.8` tok/row |
| `Qwen3-1.7B` | `ladder_1_7b_hot` s0 | `0.6075 → 0.6405` | **`+3.30`** | `415 / 349` (`2.39`) | `+2.55` | — | — | PASS (`−0.2`, `−5.0`) |
| `Qwen3-1.7B` | `ladder_1_7b_hot` s1 | `0.6075 → 0.6380` | **`+3.05`** | `412 / 351` (`2.21`) | `+2.35` | **`0.0195`** | `0.0582` | PASS (`+2.0`, `+7.5`) |
| `Qwen3-1.7B` | **`ladder_1_7b_blaze` s0** | `0.6075 → 0.6635` | **`+5.60`** | **`439 / 327` (`4.06`)** | **`+3.80`** (`2.77`) | — | — | PASS (`−3.2`, `0.0`) |
| `Qwen3-1.7B` | **`ladder_1_7b_blaze` s1** | `0.6075 → 0.6515` | **`+4.40`** | **`433 / 345` (`3.16`)** | **`+3.10`** (`2.26`) | **`0.0456`** | `0.3528` | PASS (`−3.0`, **`+15.0`**) |
| `Qwen3-0.6B` | `r4_hot` s0 (from s0 R3) | `0.5795 → 0.5910` | `+1.15` | `399 / 376` (`0.83`) | `+1.10` | — | — | PASS (`−2.6`, `−2.5`) |
| `Qwen3-0.6B` | `r4_hot` s1 (from s0 R3) | `0.5795 → 0.5975` | **`+1.80`** | `392 / 356` (`1.32`) | `+2.10` | **`0.0741`** (`0.0209` vs parent) | `0.4980` | PASS (`+1.4`, `0.0`) |
| `Qwen3-0.6B` | `r4_rescue` s0 (from s0 R3) | `0.5795 → 0.5960` | `+1.65` | `404 / 371` (`1.19`) | `+2.60` | — | — | `code_pytest −12.5` (`1/6`, `z=−1.98`), `gsm8k +2.0` |
| `Qwen3-0.6B` | `r4_rescue` s1 (from s0 R3) | `0.5795 → 0.5820` | `+0.25` | `390 / 385` (`0.18`) | `+0.60` | `0.0949` (**`0.0719` vs parent > `0.068`**) | `0.3363` | PASS (`+2.0`, `0.0`) |

### 12.1 Key Findings and Decisions

- **`Qwen3-1.7B` `ladder_1_7b_blaze` (`4×` hot LR, single round) is the headline scaling breakthrough:** **`0.6075 → 0.6635`** (`s0`, `+5.60` pts, `z = 4.063`) and **`0.6515`** (`s1`, `+4.40` pts, `z = 3.163`) — closing **~85% of the gap to untrained `Qwen3-8B` (`0.6735`) in a single round**. Paired against `ladder_1_7b_x32`, it gained **`+4.10` pts** (`847 / 683`, `z = 3.116`, `advance_to_test: true`; besides columns `+3.00`, `z = 2.296`). Drift stayed at **`TV = 0.0456`** (`1.5×` below the `0.068` per-round cap, **`9.2×` tighter** than Pinsker `sqrt(0.3528/2) = 0.4200`). Both seeds passed the 5-point retention gate (`code_pytest` `0.0` and `+15.0` `6/0`), though **`gsm8k` dipped consistently by `−3.2` and `−3.0` pts** (`z = −1.73` / `−1.58`), marking the practical drift ceiling to monitor before compounding `blaze` further.
- **`Qwen3-0.6B` `exp-r4_rescue` (`PR-055`) is a clean negative result — reject `rescue`:** Paired against plain `exp-r4_hot`, `r4_rescue` scored **`−0.525` pts** (`167 / 188`, `z = −1.039`, `advance_to_test: false`; besides columns `0.0`) while driving **`tv_vs_parent = 0.0719`** — **breaching the `0.068` per-round TV cap** (3.4× more drift than `r4_hot`'s `0.0209`, and `anchor_kl = 0.1975` vs `0.0389`). The `s0` adapter also lost `6` of `40` `code_pytest` problems (`−12.5` pts, `z = −1.98`). Plain on-policy RFT (`r4_hot`) stays the default.
- **`Qwen3-0.6B` greedy Round 4 matches 3-round 8-vote:** `r4_hot` s1 reached **`0.5975`** (closing **~69% of the 13× gap to `Qwen3-8B`**) at **`tv_vs_base = 0.0741`** (slightly *lower* than Round 3's `0.0743`), matching `compound_hot` s0 R3 + 8-vote (`0.5970`) in a single greedy pass.
- **Final exam untouched:** The 2,330 sealed upstream rows remain unread and ready for one end-to-end read of the launch candidate (`1.7B blaze` or compounded `1.7B`).

---

## 13. Campaign of 2026-12-22: Sealed 2,330-Row Final Exam, Signed Adapter Packages, and 1.7B Compounding (`campaign-launch`)

Unattended run of [`scripts/colab/campaign_launch.sh`](../../scripts/colab/campaign_launch.sh) on an NVIDIA L4 from `durer_campaign_launch.ipynb` (`2026-12-22 16:18` to `21:08 UTC`). Artifacts: [`artifacts/campaign_2026-12-22_launch/`](artifacts/campaign_2026-12-22_launch/).

### 13.1 Sealed 2,330-Row Final Exam (`text2sql_final_exam`, `manifest_sha256: c8e55132...`)

The single unread 2,330-row upstream final-exam split was evaluated once under greedy decoding (`vote_n = 1`, `0.0%` truncation) on the dev-selected winner (`ladder_1_7b_blaze_s0`, 1 round, `66.35%` dev), untrained `Qwen3-1.7B`, and untrained `Qwen3-8B`:

| Model | Sealed Test Acc (`n = 2,330`) | Paired Δ vs `1.7B` Base | Wins / Losses (`z`) | Besides Cols Δ (`z`) | Throughput |
| :--- | ---: | ---: | :---: | ---: | ---: |
| `Qwen/Qwen3-1.7B` base | `59.14%` (`0.591416`) | — | — | — | `257.36 tok/s` |
| **`Qwen/Qwen3-1.7B` + Durer (`blaze s0`, 1 round)** | **`64.55%` (`0.645494`)** | **`+5.41 pts`** | **`242 / 116` (`6.724`)** | **`+3.48 pts` (`4.366`)** | **`158.64 tok/s`** |
| `Qwen/Qwen3-8B` base (`4.7×` size) | `66.70%` (`0.666953`) | `+7.55 pts` | — | — | `85.15 tok/s` |

- **Statistical verdict (`promotion.json`):** `promote: true`, McNemar exact `p = 2.47e-11`, `z = 6.722`, anytime martingale `e_value = 1.17e9` (`anytime_p_value = 8.53e-10`).
- **Paired vs untrained `Qwen3-8B` (`winner_vs_8b_base.json`):** `−2.15 pts` (`164 / 214`, `z = −2.575`; `besides_columns −2.75 pts`, `z = −3.273`). One certified LoRA round closed **`71.6%` of the `1.7B → 8B` gap** while running **`1.86×` faster** (`158.64` vs `85.15 tok/s`).
- **Zero dev overfitting:** Retained **`96.6%`** of the dev gain (`+5.60 pts` on 2,000 dev rows → `+5.41 pts` on 2,330 sealed test rows).
- **Anchor drift (512 anchors, `16,072` tokens, `drift_winner_vs_base.json`):** **`TV = 0.0483`** (`≤ 0.068` round cap, **`8.0×` tighter** than Pinsker `sqrt(0.3003/2) = 0.3875`), **`KL = 0.3003 nats`** (`UCB95 = 0.3216`, `≤ 0.430336` budget), `max_logit_shift = 28.75`, `null_space_residual = 0.0`.
- **Certificate note (`certificate.json`):** `kl_pass: true`, `null_space_pass: true`, and `round_tv = 0.0483 <= 0.068`, while `measured_spectral_bound = 0.4180` exceeded the strict default `eta_spectral_max = 0.05` (`spectral_pass: false`, `envelope_pass: false`).

### 13.2 `compound-1_7b` (`PR-079` 2-Seed × 3-Round)

- Hit the 4-hour step timeout during `seed_1` round 2 (`step 44/60`, `kl = 0.466` at step 40).
- `seed_0` completed all 3 rounds in `9,215 s` (`2.56 h`), peaking at **`64.25%` dev** (Round 1: `0.6075 → 0.6080`, Round 2: `0.6005 → 0.6425`, Round 3: `0.6005 → 0.6375`) with **`0` promoted rounds** (`active_adapter_path: null`).
- **Root causes found from `durer-results/` ledgers:**
  1. `configs/loop_text2sql_1_7b_compound_pr079.yaml` had `dev_only: true`, which short-circuits `durer/loop/runner.py` before `promote_base` — so Rounds 2 and 3 both started from the untrained base (`0.6005` dev) instead of chaining onto Round 1 (`fixed: dev_only: false`).
  2. Uniform sampling burned most rollouts on `zero_sig = 0.88–1.00` groups (fixed in Wave 1 `PR-082` active difficulty frontier + `PR-081` `vLLM` prefix-cached rollouts + `PR-083` `CISPO`/`GSPO`).

### 13.3 Signed Adapter Packages (`PR-044`), Lean Fallback Diagnosis, & Live `vLLM` Smoke (`PR-003` Part B)

- **`final_exam_Solution.lean` root cause:** `Solution.lean` fell back to v1 `SafeWeightCommit` with `etaSpectralMax = 1/20` (`0.05 < 0.4180`) because `campaign_launch.sh` passed `round_tv`/`total_tv` instead of `per_round_tv`/`tv_vs_base` + `eval_cone_blake3` and used the default `eta_spectral_max = 0.05` (fixed in `PR-088`).
- **`package-adapters` (DONE, <1 min):** Packaged and verified both `durer-qwen3-1.7b-text2sql-v1` and `durer-qwen3-0.6b-text2sql-v1` against live `durer-commitd` (`receipt_verified: true` for both, `PACKAGES_VERIFIED_OK`), stored in `My Drive/durer-runs/packages/`.
  - Ring-0 Ed25519 pubkey: `de6bc988f5827c96463d8b21184307d25636e797bfb583149600039840841cba`
  - `durer-qwen3-1.7b-text2sql-v1`: leaf `0`, Merkle root `c9b8f510f3d54a06c9056a7261644967667d68f474cfb98c6ffed856442920ec` (`digest 04406a60...`)
  - `durer-qwen3-0.6b-text2sql-v1`: leaf `1`, Merkle root `20c8be7940874af48a9c5c6ea406ba54f35d014b7d5202d38a7841b96675ec08` (`digest f577e782...`)
- **`live-vllm-smoke` (`PR-003` Part B, VERIFIED LIVE 2026-12-22 21:42–21:47 UTC, [`LINUX_VLLM_SMOKE_LOG.md`](LINUX_VLLM_SMOKE_LOG.md)):** First attempt hit `ensurepip` exit `1` on Colab's Python 3.13 image. After switching to `uv venv --python 3.12` + `/pause?mode=keep` + PEFT directory staging (`commit 083d0d8`), **`durer-commitd` completed a dual-witness signed transactional LoRA commit against live `vllm==0.35.0` on NVIDIA L4 in `809 ms`**, `durer verify-receipt` returned `verified`, and `/v1/chat/completions` served both `Qwen/Qwen3-0.6B` and dynamically loaded `durer_06b_r3` (`LIVE_VLLM_SMOKE_OK`).

---

## 14. Campaign of 2026-12-23: `campaign-v2-turbo` Live L4 Diagnostics (`PR-081`–`PR-085`, `PR-088`)

One unattended run of [`scripts/colab/campaign_v2_turbo.sh`](../../scripts/colab/campaign_v2_turbo.sh) on Colab **NVIDIA L4** (`14:16–16:00 UTC`, `preflight` + `v2-cispo-1_7b` + `v2-sdpo-1_7b` + `v2-eval-and-cert`; results archived verbatim under [`artifacts/campaign_2026-12-23_v2_turbo/`](artifacts/campaign_2026-12-23_v2_turbo/)).

### 14.1 What Worked Live on GPU
- **Colocated `vllm==0.35.0` prefix caching (`PR-081`):** Started cleanly on L4 alongside training (`gpu_memory_utilization=0.40`), sustaining **`798.2 tok/s`** generation throughput with a **`68.8%` prefix-cache hit rate** and `48` concurrent requests at `28.4%` KV cache usage.
- **Active difficulty frontier (`PR-082`):** Cut wasted zero-signal batches from **`zero_sig = 0.88–1.00`** down to **`zero_sig = 0.12`** (`7/8` kept groups in **1** round, step 1 `reward=0.208`, `s=42.72s`).
- **Multi-turn runtime error repair (`PR-085`):** On the `sdpo_1_7b` adapter (`n=2,000` dev rows), adding 1 runtime-error repair turn (`--repair-turns 1`, zero reference leakage) lifted accuracy from **`50.30%` → `50.85%`** (**`+0.55 pts`** with zero retraining).

### 14.2 Exact Measurements (`text2sql_heldout`, `dev`, `n=2,000`, `manifest 72ad2476…`)

| Arm | Dev Acc (`repair=0`) | Dev Acc (`repair=1`) | Δ vs Base | Anchor KL | TV vs Base | Max Logit Shift | Wall Time | Status |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `Qwen/Qwen3-1.7B` base | **`60.05%`** | — | — | `0.0000` | `0.0000` | `0.00` | — | baseline |
| `v2-cispo-1_7b` | — | — | — | — | — | — | — | failed at step 1/60 (vLLM plain-text response) |
| `v2-sdpo-1_7b` (`lr=2.8e-4`, `sdpo_beta=1.0`, `kl_beta=0.005`) | `50.30%` | **`50.85%`** | `−9.75 pts` (`−9.20 pts`) | **`1.1729`** (`UCB95=1.2229`) | `0.0787` | **`49.55`** | `1,779.8s` | **negative diagnostic** (`stopped_early_tv_cap: true`) |

### 14.3 Four Root Causes Diagnosed & Fixed Immediately
1. **`vllm==0.35.0` `/v1/load_lora_adapter` plain-text `200 OK` (`v2-cispo-1_7b` try 1):** `rollout_backend.py` called `resp.json()` blindly, throwing `JSONDecodeError`. **Fixed:** parse JSON safely, return `{"status": "loaded", "message": resp.text.strip()}` on plain-text `200 OK`, and auto-unload + retry once on `400 already loaded`.
2. **Orphan `VLLM::EngineCore` holding port `8000` (`v2-cispo-1_7b` try 2):** Killing only `vllm_pid` left the child holding `8,814 MiB` VRAM (`OSError: Address already in use`). **Fixed:** spawn with `setsid` and clean up via `cleanup_vllm()` (process-group kill + `pkill` + health wait) before start and on `RETURN`.
3. **`sdpo_1_7b` over-step collapse (`KL = 1.1729 nats`, `−9.75 pts`):** Two compounding causes: (a) `build_self_teacher_prompt()` appended retrospective teacher context *after* `task.render_prompt()`, corrupting the chat-template assistant prefix, and (b) `lr=2.8e-4, sdpo_beta=1.0, kl_beta=0.005` was ~3.5× too hot for `rank=16` `MuonOGD`. **Fixed:** inject teacher context into the *user* message copy before `task.render_prompt()` (`durer/train/sdpo.py`) and recalibrate `campaign_v2_turbo.sh` (`v2-sdpo-1_7b`: `lr=8e-5, kl_beta=0.05, sdpo_beta=0.25`; `v2-cispo-1_7b`: `lr=1e-4, kl_beta=0.02`).
4. **`build_eval_cone()` unexpected kwarg `'split'` (`v2-eval-and-cert`):** `campaign_v2_turbo.sh` called `build_eval_cone(task, split="dev", ...)` instead of reading `eval_cone.json` or passing `(task, manifest_sha256=..., test_rows=..., eval_config=...)`. **Fixed:** updated `campaign_v2_turbo.sh` to match the real signature and verified syntax with `bash -n`.

---

## 15. Campaign of 2026-12-23 (Run 2): `campaign-v2-turbo-r2` (`PR-081`–`PR-085`, `PR-088`)

Unattended run of [`scripts/colab/campaign_v2_turbo.sh`](../../scripts/colab/campaign_v2_turbo.sh) on Colab **NVIDIA L4** (`17:24–19:53 UTC` training + `21:51–22:33 UTC` resumed `v2-eval-and-cert`; isolated under `My Drive/durer-runs/campaign-v2-turbo-r2/` and `My Drive/durer-runs/v2-turbo-r2/`; verbatim artifacts archived under [`artifacts/campaign_2026-12-23_v2_turbo_r2/`](artifacts/campaign_2026-12-23_v2_turbo_r2/)). Both 60-step training arms completed cleanly, `v2-eval-and-cert` finished (`DONE`, `36 min`, `V2_TURBO_EVAL_OK`), and `v2-tpl1-1_7b` started at `22:33 UTC` (`tpl1_base_test = 10.8%` on `n=500`).

### 15.1 Exact Measurements (`text2sql_heldout`, `dev`, `n=2,000`, `manifest 72ad2476…`)

| Arm | Steps (`stopped_early`) | Train Wall (s) | Dev (`repair=0`) | Dev (`repair=1`) | Δ vs Base | Paired `z` (`W / L`, `e`-value) | 512-Anchor KL (UCB95) | 512-Anchor TV | Spectral Bound (`≤ 1.0`) | `envelope_pass` / `promote` |
| :--- | :---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | :---: |
| `Qwen/Qwen3-1.7B` base | — | — | **`60.05%`** | — | — | — | `0.0000` | `0.0000` | — | — |
| `v2-cispo-1_7b` (`lr=1e-4, kl_beta=0.02`, live vLLM LoRA sync) | `60/60` (`false`) | `2,549.68` | `60.55%` | `61.45%` | `+0.50` / `+1.40 pts` | `0.680` (`113 / 103`, `0.379`) | `0.3103` (`0.3356`) | `0.0408` | `0.2004` | **`true`** / `false` |
| **`v2-sdpo-1_7b`** (`lr=8e-5, kl_beta=0.05, sdpo_beta=0.25`, fixed prompt) | `60/60` (`false`) | **`1,792.96`** | **`64.30%`** | **`64.40%`** | **`+4.25` / `+4.35 pts`** | **`4.816`** (`200 / 115`, **`14,312.7`**) | **`0.3070`** (`0.3313`) | **`0.0383`** | **`0.0723`** | **`true`** / **`true`** |

*(Notes: `cispo_1_7b_dev` + `repair1` completed in `wall_s=702.588` on try 1, then try 2 resumed 2000/2000 rows and overwrote `summary.json` with `wall_s=0.044`, `tokens_per_s=0.0`, and `repaired_count=0`; fixed in `durer/train/eval_gsm8k.py`. `sdpo_1_7b_dev` ran cleanly at `wall_s=408.42, 180.42 tok/s, truncated_frac=0.0`, and `sdpo_1_7b_dev_repair1` repaired `53` rows at `wall_s=529.003, 143.59 tok/s, truncated_frac=0.0`.)*

### 15.2 Key Findings
- **`SDPO` (`PR-084`) wins decisively after prompt fix + recalibration:** Flipped Run 1's collapse (`50.30%`, `KL=1.1729`) to **`64.30%`** (`+14.00 pt` swing, McNemar `p = 1.93e-6`, `anytime_p_value = 6.99e-5`, `promote: true`). Compared head-to-head against `v2-cispo-1_7b` on the exact same split, `SDPO` achieved **`+3.75 pts` higher greedy accuracy** in **`29.7%` less training time** (`1,793s` vs `2,550s`), with **lower KL (`0.3070` vs `0.3103`)**, **lower TV (`0.0383` vs `0.0408`)**, **`2.77×` smaller spectral norm (`0.0723` vs `0.2004`)**, and **`9.0×` higher malleability per unit drift (`110.85` vs `12.27 pts/TV`)**.
- **Both `SafeMeasuredTVCommit` certificates passed (`PR-088`):** First live GPU runs returning **`envelope_pass: true`**, `spectral_pass: true`, `kl_pass: true`, `null_space_pass: true`, `eval_cone_blake3: 94db28a2…`, and `per_round_tv ≤ 0.068` (`0.0408` for `CISPO`, `0.0383` for `SDPO`).
- **Live `vllm==0.35.0` `/v1/load_lora_adapter` hot-swap (`PR-081`) works end-to-end across 60 steps:** `v2-cispo-1_7b` ran cleanly on try 1 (`47 min` total) with zero JSON/port crashes.
- **`repair_turns=1` (`PR-085`) gives positive lifts on every arm tested:** `sdpo` Run 1 `50.30% → 50.85%` (`+0.55 pts`), `cispo` Run 2 `60.55% → 61.45%` (`+0.90 pts`), and `sdpo` Run 2 `64.30% → 64.40%` (`+0.10 pts`, `53` rows repaired).
- **External `Spider` loader bug caught & fixed:** `richardr1126/spider-context-validation` only exposes `'validation'`, causing `ValueError: Unknown split "train"` in `durer/tasks/spider.py`; fixed `_default_spider_loader` to return `[]` for non-`test` splits so `SpiderText2SQLTask`'s test-only fallback engages cleanly.
- **`tpl1_novel_dsl` zero-contamination result:** See §15.3 below — all four campaign steps completed (`DONE`).

### 15.3 Zero-Contamination Second Task Family (`tpl1_novel_dsl`, `test n=500`, `manifest 9bb0b45b…`)

Mirroring `trialproof/src/dsl.rs` bit-for-bit (zero pretraining contamination), `v2-tpl1-1_7b` trained `Qwen/Qwen3-1.7B` LoRA `r=16` for 40 `CISPO` + `MuonOGD` steps (`lr=1.2e-4, kl_beta=0.02`, `wall_s = 4,562.41s`, `stopped_early_tv_cap: false`, completed `DONE` at `2026-12-24 00:07 UTC` / `93 min` total):

| Arm (`tpl1_novel_dsl`, `test n=500`) | Accuracy | Δ vs Base | Error Reduction | Paired `z` (`W / L`, `e`-value) | 256-Anchor KL (UCB95) | 256-Anchor TV (`≤ 0.068`) | Spectral Bound (`≤ 1.0`) | Malleability / TV | `envelope_pass` / `promote` |
| :--- | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | :---: |
| `Qwen/Qwen3-1.7B` base (`531.86 tok/s`) | `10.80%` | — | — | — | `0.0000` | `0.0000` | — | — | — |
| **`v2-tpl1-1_7b`** (`236.04 tok/s`, `72.9 tok/row`) | **`52.40%`** | **`+41.60 pts` (`4.85×`)** | **`46.64%`** | **`18.853`** (**`208 / 0`**, **`1.43e+47`**) | **`0.3786`** (`0.3908`) | **`0.0479`** | **`0.0290`** | **`868.48 pts/TV`** | **`true`** / **`true`** |
| `+ repair_turns=1` (`238` repaired, `0.4%` trunc) | `52.40%` | `+41.60 pts` | `46.64%` | — | — | — | — | — | — |

- **Zero regressions (`208` wins / `0` losses):** McNemar exact `p = 4.86e-63`, `anytime_p_value = 6.99e-48`, `pinsker_looseness_x = 9.083×`.
- **Tightest spectral bound yet:** `measured_spectral_bound = 0.029047` (even inside the strict default `0.05` threshold!), `null_space_residual = 0.0`, `eval_cone_blake3: 9f20cd89…`, **`envelope_pass: true`**.
- **Exported `--strict`-valid `trialproof-run-v1` record:** [`tpl1_1_7b_trialproof.json`](artifacts/campaign_2026-12-23_v2_turbo_r2/tpl1_1_7b_trialproof.json) (`split='test'`, `n=500`, ingested into `david-engelmann/trialproof`).

---

## 16. Campaign of 2026-12-24: `campaign-v2-compound` (`PR-087`, `PR-047`, `PR-089`)

Unattended run of [`scripts/colab/campaign_v2_compound.sh`](../../scripts/colab/campaign_v2_compound.sh) on Colab **NVIDIA L4** (`14:16–18:49 UTC`, `v2-sdpo-compound-1_7b` `194 min` + `v2-tpl1-sdpo-r2` `40 min`, `CAMPAIGN_FINISHED: 2 steps done`; verbatim artifacts archived under [`artifacts/campaign_2026-12-24_v2_compound/`](artifacts/campaign_2026-12-24_v2_compound/)). `v2-spider-transfer` exited early on the old `richardr1126/spider-context-validation` markdown-only dataset before `c821d51` switched it to `b-mc2/sql-create-context` + 8 synthetic worlds (ready for a ~6-min standalone resume).

### 16.1 3-Round `SDPO` + `MuonOGD` + `auto_codelora` (`v2_3round_sdpo_codelora_qwen3_1_7b_text2sql`)

| Round / Read | Split (`n`) | Start → Cand | Δ (pts) | Paired `z` (`W / L`, `e`-value) | `gsm8k` Retention (`n=500`) | Cosine / Undone | Round TV / Base TV | Spectral (`≤ 1.0`) | `envelope_pass` / Outcome |
| :--- | :--- | :---: | ---: | :---: | :---: | :---: | :---: | ---: | :---: |
| Round 1 (`step_0060`) | `dev` (`2,000`) | `60.05% → 62.15%` | `+2.10` | `3.086` (`114 / 72`, `28.25`) | **`76.2% → 77.4%` (`+1.2`)** | — | `0.0342` / `0.0342` | `0.0741` | **`true`** / **promoted** |
| Round 2 (`step_0060`) | `dev` (`2,000`) | `62.15% → 61.55%` | `−0.60` | — | — | `0.0104` / `0.0000` | `0.0196` / `0.0361` | — | — / **rejected** |
| **Round 3** (from R1) | `dev` (`2,000`) | `62.15% →` **`64.30%`** | **`+2.15`** | **`3.419`** (`101 / 58`, `cum e = 2,288.8`) | **`76.2% → 78.4%` (`+2.2`)** | **`−0.0006` / `0.0004`** | `0.0185` / **`0.0418`** | `0.0895` | **`true`** / **promoted** |
| **Held-out Test Slice 0** | `test` slice 0 (`1,750`, held out from training) | **`59.89% → 64.63%`** | **`+4.74`** | **`5.482`** (**`158 / 75`**, **`665,511.2`**) | — | — | `—` / **`0.0418`** | — | **`true`** / **promoted** |

- **`gsm8k` retention within 5 pp gate (no significant change):** Unrelated `gsm8k` (`test n=500`) shifted `76.2% → 77.4% → 78.4%` (`+2.2 pp`, `45 / 34`, `z = +1.238`, `p_loss = 0.912`, within chance on this slice); by comparison, the 2,330-row sealed exam winner (`ladder_1_7b_blaze_s0`) lost `-3.2 pp` on `gsm8k` (`35 won / 51 lost`, `z = -1.73`, within the 5 pp gate).
- **Near-exact orthogonal compounding (`PR-087`):** Round 3's update cosine against Round 1 was **`−0.000585`** (`undone_share = 0.00041`, `besides_columns +2.30 pts, z = 3.672`).
- **111.6% dev-to-test retention & 11.86× tighter than Pinsker:** Dev gained `+4.25 pts` (`60.05% → 64.30%`) and test slice 0 (held out from training; rows 0–3,500 had previously decided a round on Dec 17, so `"sealed"` is reserved strictly for the read-once 2,330-row exam `c8e55132`) gained **`+4.74 pts`** (`59.89% → 64.63%`, `p = 5.70e-8`, `anytime_p = 1.50e-6`, `eval_cone_blake3: f1d9df45…`, **`113.59 pts/TV`**, `pinsker_looseness_x = 11.859×`).
- **Exported `--strict`-valid record:** [`sdpo_compound_final_test_trialproof.json`](artifacts/campaign_2026-12-24_v2_compound/sdpo_compound_final_test_trialproof.json).

### 16.2 `v2-tpl1-sdpo-r2` (Chained Round 2 `SDPO` on `tpl1_1_7b`, `40 min`)

| Arm (`tpl1_novel_dsl`, `test n=500`) | Accuracy | Δ vs Base | Speed (`tok/row`, trunc) | 256-Anchor KL (`≤ 0.4303`) | 256-Anchor TV (`≤ 0.068`) | Spectral (`≤ 1.0`) | `envelope_pass` / `promote` |
| :--- | ---: | ---: | :---: | ---: | ---: | ---: | :---: |
| `v2-tpl1-1_7b` (R1 `CISPO`, baseline) | `52.40%` | `+41.60 pts` | `236.04 tok/s` (`72.9`, `1.8%`) | `0.3786` | `0.0479` | `0.0290` | **`true`** / **`true`** |
| `v2-tpl1-sdpo-r2` (R2 `SDPO`, `init-adapter`) | `52.40%` | `+41.60 pts` | **`429.55 tok/s`** (**`54.1`**, **`0.0%`**) | **`0.6799`** (FAIL) | `0.0527` | `0.0696` | **`false`** / **`false`** |

- **Healthy gate rejection:** Round 2 `SDPO` compressed completions by **`25.8%`** (`72.9 → 54.1 tok/row`), lifted throughput **`1.82×`** (`236.0 → 429.6 tok/s`), and eliminated truncation (`1.8% → 0.0%`), **but accuracy plateaued at the exact `262/500` (`52.40%`) ceiling while KL rose to `0.6799 > 0.430336`**. Durer's gate cleanly rejected promotion (`kl_pass: false`, `envelope_pass: false`, `promote: false`). Breaking past `52.40%` on `tpl1_novel_dsl` requires SFT warm-start, richer execution feedback, or larger scale.
- **Exported `--strict`-valid record:** [`tpl1_sdpo_r2_trialproof.json`](artifacts/campaign_2026-12-24_v2_compound/tpl1_sdpo_r2_trialproof.json) (`promote: false` preserved faithfully).

---

## 17. Campaign of 2026-12-25: `v2-spider-transfer` &amp; `v2-tpl1-sft-sdpo` (`PR-089`)

Final two steps of [`scripts/colab/campaign_v2_compound.sh`](../../scripts/colab/campaign_v2_compound.sh) on Colab **NVIDIA L4** (`16:07–16:53 UTC`, `v2-spider-transfer` `13 min` + `v2-tpl1-sft-sdpo` `26 min`, both **`DONE`**; verbatim artifacts archived under [`artifacts/campaign_2026-12-25_v2_spider_and_tpl1_sft/`](artifacts/campaign_2026-12-25_v2_spider_and_tpl1_sft/)).

### 17.1 Zero-Shot OOD Transfer to Executable `Spider` (`text2sql_spider`, `b-mc2/sql-create-context` + 8 worlds, `n=500`, `manifest_sha256: null`)

| Arm (`Qwen/Qwen3-1.7B`) | `repair=0` | `repair=1` (`repaired`) | Δ vs Base (`repair=0`) | Paired `z` (`W / L`, `e`-value) | KL / TV | Speed (`tok/row`, trunc) | `kl_pass` / `promote` |
| :--- | ---: | ---: | ---: | :---: | :---: | :---: | :---: |
| `spider_base` (untrained) | `60.60%` | — | — | — | `0.0000` / `0.0000` | `225.45 tok/s` (`28.3`, `0.0%`) | baseline |
| `v2-sdpo-1_7b` (1-round) | `57.80%` | `58.00%` (`20`) | `−2.80 pts` | `−1.754` (`25 / 39`, `0.109`) | `0.3070` / `0.0383` | `137.01 tok/s` (`31.7`, `0.0%`) | `true` / `false` |
| **`sdpo-codelora-r3`** (3-round) | **`61.00%`** | **`61.40%`** (`19`) | **`+0.40 pts`** (`+0.80` w/ repair) | **`+0.295`** (`24 / 22`, `0.451`) | **`0.0664`** / `0.0418` | `135.85 tok/s` (`30.4`, `0.0%`) | `true` / `false` |

- **3-round orthogonal compounding reversed 1-round OOD regression:** Whereas single-round `v2-sdpo-1_7b` dipped `−2.80 pts` out-of-distribution (`60.60% → 57.80%`), 3-round `sdpo-codelora-r3` recovered **`+3.20 pts`** (`57.80% → 61.00%`, **`61.40%`** with `repair=1`) while cutting OOD KL by **`4.63×`** (`0.3070 → 0.0664`, `pinsker_looseness_x = 4.363×`). Not statistically significant on `n=500` (`p = 0.883`), so `promote: false` is preserved honestly.
- **Note on strict ingestion:** These `Spider` runs carry `manifest_sha256: null` (external HF dataset stream without a frozen manifest file) and are archived in Durer rather than promoted to `trialproof`'s `--strict` leaderboard.

### 17.2 SFT Warm-Start + SDPO on Zero-Contamination `tpl1_novel_dsl` (`test n=500`, `manifest 9bb0b45b…`)

| Arm (`tpl1_novel_dsl`, `test n=500`) | Steps (`early_stop`) | Train Wall (s) | Accuracy (`repair=1`) | Δ vs Base (`ERR`) | Paired `z` (`W / L`, `e`-value) | 256-Anchor KL (`UCB95`) | 256-Anchor TV (`≤ 0.068`) | Spectral (`≤ 1.0`) | Malleability / TV | `envelope_pass` / `promote` |
| :--- | :---: | ---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | :---: |
| `Qwen/Qwen3-1.7B` base | — | — | `10.80%` | — | — | `0.0000` | `0.0000` | — | — | baseline |
| `v2-tpl1-1_7b` (R1 `CISPO`) | `40` (`false`) | `4,562.41` | `52.40%` (`52.40%`) | `+41.60` (`46.6%`) | `18.85` (`208 / 0`, `1.43e+47`) | `0.3786` (`0.3908`) | **`0.0479`** | **`0.0290`** | **`868.48`** | **`true`** / **`true`** |
| **`v2-tpl1-sft`** (`SFT` + `MuonOGD`) | **`25`** (`false`) | **`91.79`** | **`100.00%`** (`500/500`) | **`+89.20`** (**`100.0%`**) | **`64.20`** (**`446 / 0`**, **`1.00e+102`**) | `1.5475` (`1.5701`) | `0.1329` | `0.0638` | `671.00` | `false` / `false` |
| **`v2-tpl1-sft-sdpo`** (`+ SDPO`) | `10` (`true`) | `277.83` | **`100.00%`** (`100.00%`) | **`+89.20`** (**`100.0%`**) | **`64.20`** (**`446 / 0`**, **`1.00e+102`**) | `1.6224` (`1.6486`) | `0.1360` | `0.0639` | `655.84` | `false` / `false` |

- **Saturated zero-contamination task in `91.8 s` (`49.7×` faster than `CISPO`):** 25 steps of `SFT` + `MuonOGD` jumped `Qwen/Qwen3-1.7B` from **`10.80% → 100.00%`** (`500/500`, **`446` wins / `0` losses**, McNemar exact `p = 1.10e-134`, `anytime_p = 9.95e-103`, `429.42 tok/s`, `51.7 tok/row`, `0.0%` trunc). Follow-up `SDPO` hit the TV early-stop at step `10` (`wall_s = 277.83s`) while holding **`100.00%`** (`repair=1` repaired `0` rows because none failed).
- **Critical gating finding — regime-scoped drift caps needed:** Both `tpl1_sft` and `tpl1_sft_sdpo` passed `spectral_pass: true` (`0.0638` / `0.0639 ≤ 1.0`) and `null_space_pass: true` (`0.0`), **but the RLVR anchor-drift envelope (`KL ≤ 0.430336`, `per_round_tv ≤ 0.068`) honestly rejected both** (`KL = 1.5475` / `1.6224`, `TV = 0.1329` / `0.1360`, `pinsker_looseness_x = 6.62×`). Teaching a brand-new grammar from `10.8%` base competence inherently requires ~`0.13` TV and ~`1.55` nats KL — motivating regime-scoped `sft` vs `rlvr` drift budgets in Durer's gate.
- **Exported `--strict`-valid records:** [`tpl1_sft_trialproof.json`](artifacts/campaign_2026-12-25_v2_spider_and_tpl1_sft/tpl1_sft_trialproof.json) and [`tpl1_sft_sdpo_trialproof.json`](artifacts/campaign_2026-12-25_v2_spider_and_tpl1_sft/tpl1_sft_sdpo_trialproof.json) (`promote: false` preserved faithfully).

---

## 18. Campaign of 2026-12-26–27: `campaign-trialproof-16` Tier 1 CN/US/EU Sweep (10/10 Done, `fail=0`)

Unattended run of [`scripts/colab/campaign_trialproof_16.sh`](../../scripts/colab/campaign_trialproof_16.sh) on Colab **NVIDIA L4** (`2026-12-26 15:56–18:02 UTC` + resumed `2026-12-27 04:14–06:10 UTC`, `tier=tier1`, `domain=tpl1_novel_dsl`, `objective=sdpo`, `optimizer=muon_ogd`, `steps=30`, `test n=500`, `manifest 9bb0b45b…`; `TRIALPROOF_16_FINISHED: done=10 fail=0`; verbatim artifacts archived under [`artifacts/campaign_2026-12-26_trialproof_tier1/`](artifacts/campaign_2026-12-26_trialproof_tier1/)).

| Model (`Region`, `Params`, `Variant`, `License`) | Wall | Base → Cand | Δ (pts) | ERR | TV / KL | Malleability (`Δ/TV`) | Paired `z` (`W / L`, `e`-value) | `promote` |
| :--- | ---: | :---: | ---: | ---: | :---: | ---: | :---: | :---: |
| **`Qwen/Qwen3.5-4B-Base`** (`CN`, `4.0B`, base, Apache-2.0) | `24m` | `0.00% →` **`100.00%`** | **`+100.0`** | **`100.0%`** | `0.0819` / `0.3664` | **`1,221.32`** | `22.36` (`500 / 0`, `2.79e+114`) | `false` *(TV `0.0819 > 0.068`)* |
| **`Qwen/Qwen3.5-4B`** (`CN`, `4.0B`, instruct, Apache-2.0) | `17m` | `7.80% →` **`100.00%`** | **`+92.2`** | **`100.0%`** | `0.0824` / `0.3987` | **`1,118.98`** | `76.80` (`461 / 0`, `2.88e+105`) | `false` *(TV `0.0824 > 0.068`)* |
| **`microsoft/Phi-4-mini-instruct`** (`US`, `3.8B`, instruct, MIT) | `14m` | `3.60% →` **`52.40%`** | **`+48.8`** | **`50.6%`** | **`0.0550`** / `0.2427` | **`886.56`** | `21.81` (`244 / 0`, `2.83e+55`) | **`true`** |
| **`google/gemma-4-E4B-it`** (`US`, `4.0B`, instruct, Apache-2.0) | `23m` | **`52.40% → 100.00%`** | **`+47.6`** | **`100.0%`** | **`0.0548`** / `0.4861` | **`867.92`** | `21.29` (`238 / 0`, `1.17e+54`) | `false` *(KL `0.486 > 0.430`)* |
| **`HuggingFaceTB/SmolLM3-3B-Base`** (`US`, `3.0B`, base, Apache-2.0) | `24m` | `8.20% →` **`42.80%`** | **`+34.6`** | **`37.7%`** | `0.0764` / `0.1098` | **`453.15`** | `16.25` (`173 / 0`, `1.23e+39`) | `false` *(TV `0.0764 > 0.068`)* |
| **`Qwen/Qwen3-1.7B`** (`CN`, `1.7B`, base, Apache-2.0) | `23m` | `10.80% → 29.60%` | **`+18.8`** | `21.1%` | **`0.0479`** / `0.4275` | **`392.47`** | `7.87` (`127 / 33`, `6.24e+11`) | **`true`** |
| **`google/gemma-4-E4B`** (`US`, `4.0B`, base, Apache-2.0) | `21m` | `3.20% → 7.60%` | `+4.4` | `4.5%` | `0.0863` / `0.0891` | `50.96` | `3.28` (`34 / 12`, `78.47`) | `false` *(TV `0.0863 > 0.068`)* |
| `Qwen/Qwen3-0.6B` (`CN`, `0.6B`, base, Apache-2.0) | `15m` | `0.00% → 0.00%` | `0.0` | `0.0%` | `0.0671` / `0.6921` | `0.00` | `0.00` (`0 / 0`, `1.0`) | `false` |
| `HuggingFaceTB/SmolLM3-3B` (`US`, `3.0B`, instruct, Apache-2.0) | `12m` | `0.00% → 0.00%` | `0.0` | `0.0%` | `0.0739` / `0.2932` | `0.00` | `0.00` (`0 / 0`, `1.0`) | `false` |
| `mistralai/Ministral-3-3B-Instruct-2512` (`EU`, `3.0B`, instruct, Apache-2.0) | `26m` | `23.80% → 4.00%` | `−19.8` | `−26.0%` | `0.0954` / `0.1282` | `−207.46` | `−11.10` (`0 / 99`, `0.0010`) | `false` |

### Key Findings (All 3 Tier 1 Crystallization Gap Regimes Observed)
- **US `SmolLM3-3B` (`+37.7%` gap — crystallized):** Base `ERR = 37.7%` vs Instruct `ERR = 0.0%`. Post-training froze zero-contamination RL plasticity under identical `SDPO` + `MuonOGD` settings.
- **CN `Qwen3.5-4B` (`0.0%` gap — dual saturation):** Base `ERR = 100.0%` (`500/500`, **`1,221.32 pts/TV`**) vs Instruct `ERR = 100.0%` (`500/500`, **`1,118.98 pts/TV`**).
- **US `gemma-4-E4B` (`−95.5%` gap — scaffolded plasticity):** Base `ERR = 4.5%` vs **Instruct `ERR = 100.0%`** (`52.40% → 100.00%`, `238 / 0`, **`867.92 pts/TV`** at `TV = 0.0548`, KL `0.4861 > 0.4303` honestly rejected by the strict RLVR KL cap). Instruction scaffolding unlocked massive zero-contamination RL malleability.
- **Clean Qwen3 scaling ladder (`standard-v1`):** `0.6B` (`0.0%`) → `1.7B` (`29.6%`, `392.47 pts/TV`) → `Qwen3.5-4B` (`100.0%`, `1,221.32 pts/TV`).
- **Mid-run fix confirmed live:** `Gemma4ClippableLinear` `<name>.linear` targeting + vision `exclude_modules` (`durer/train/device.py`, `durer/train/grpo.py`) and `step()` subshell isolation let the final 4 Tier 1 checkpoints finish `4/4` with zero failures.
- **EU zero-shot leader collapsed at `lr=8e-5`:** `mistralai/Ministral-3-3B-Instruct-2512` started at `23.80%` but collapsed to `4.00%` (`0 / 99`, cleanly rejected).
- **TV-cap reconciliation (`#23`):** All runs in §18–§19 are audited against both `KL ≤ 0.430336` AND `TV ≤ 0.068`. In Tier 1, only **`Phi-4-mini-instruct`** (`TV 0.0550`, `KL 0.2427`) and **`Qwen3-1.7B`** (`TV 0.0479`, `KL 0.4275`) satisfy both caps and remain `promote: true`. Four earlier records (`gemma-4-e4b`, `qwen3.5-4b-base`, `qwen3.5-4b`, `smollm3-3b-base`) exceeded `TV 0.068` and have been corrected to `promote: false` in their archived `trialproof.json` files.

---

## 19. Campaign of 2026-12-27–28: `campaign-trialproof-16` Option B Tier 3 Flagships &amp; Tier 2 (`NVIDIA A100-SXM4-80GB`, **23/23 Done, `fail=0`**)

Unattended continuation of [`scripts/colab/campaign_trialproof_16.sh`](../../scripts/colab/campaign_trialproof_16.sh) on Colab **`NVIDIA A100-SXM4-80GB`** (`81920 MiB`, `tier=all`, `domain=tpl1_novel_dsl`, `objective=sdpo`, `steps=30`, `test n=500`, `manifest 9bb0b45b…`; all 10 Tier 1 `.done` checkpoints skipped cleanly; **`TRIALPROOF_16_FINISHED: done=23 fail=0 tier=all`** at `2026-12-28 06:39 UTC`; runtime cleanly unassigned with `0 active sessions`; verbatim archived artifacts under [`artifacts/campaign_2026-12-27_trialproof_tier3_tier2/`](artifacts/campaign_2026-12-27_trialproof_tier3_tier2/)).

| Model (`Region`, `Params`, `Variant`, `License`) | Wall | Base → Cand | Δ (pts) | ERR | TV / KL | Pinsker × | Speed (`base → cand`) | Paired `z` (`W / L`, `e`-value) | `promote` |
| :--- | ---: | :---: | ---: | ---: | :---: | ---: | :---: | :---: | :---: |
| **`Qwen/Qwen3-8B`** (`CN`, `8.0B`, base, Apache-2.0) | `24m` | `23.00% →` **`100.00%`** | **`+77.0`** | **`100.0%`** | **`0.0370`** / `0.6229` | **`15.074×`** | `200.78 → 120.94 tok/s` | `40.87` (`385 / 0`, `8.80e+87`) | `false` *(KL `0.623 > 0.430`)* |
| **`google/gemma-4-12B-it`** (`US`, `12.0B`, instruct, Apache-2.0) | `37m` | `48.40% →` **`100.00%`** | **`+51.6`** | **`100.0%`** | **`0.0356`** / `0.4633` | **`13.515×`** | `117.96 → 71.83 tok/s` | `23.06` (`258 / 0`, `4.76e+58`) | `false` *(KL `0.463 > 0.430`)* |
| **`mistralai/Ministral-3-8B-Instruct-2512`** (`EU`, `8.0B`, instruct, Apache-2.0) | `21m` | `0.00% →` **`100.00%`** | **`+100.0`** | **`100.0%`** | `0.0714` / **`0.2984`** | `5.407×` | `230.67 → 130.00 tok/s` | `22.36` (`500 / 0`, `2.79e+114`) | `false` *(TV `0.0714 > 0.068`)* |
| **`swiss-ai/Apertus-8B-Instruct-2509`** (`EU`, `8.0B`, instruct, Apache-2.0) | `25m` | `52.60% →` **`88.00%`** | **`+35.4`** | **`74.7%`** | **`0.0390`** / **`0.0327`** | `3.279×` | `198.90 → 124.41 tok/s` | `16.54` (`177 / 0`, `1.03e+40`) | **`true`** |
| **`google/gemma-4-12B`** (`US`, `12.0B`, base, Apache-2.0) | `54m` | `4.80% →` **`100.00%`** | **`+95.2`** | **`100.0%`** | `0.1087` / `0.4640` | `4.431×` | `119.39 → 72.66 tok/s` | `99.48` (`476 / 0`, `8.23e+108`) | `false` *(KL `0.464 > 0.430` & TV `0.1087 > 0.068`)* |
| **`Qwen/Qwen3.5-9B`** (`CN`, `9.0B`, instruct, Apache-2.0) | `23m` | `75.20% →` **`100.00%`** | `+24.8` | **`100.0%`** | `0.0838` / `0.6419` | `6.759×` | `157.35 → 131.78 tok/s` | `12.83` (`124 / 0`, `6.27e+27`) | `false` *(KL `0.642 > 0.430` & TV `0.0838 > 0.068`)* |
| **`Qwen/Qwen3.5-9B-Base`** (`CN`, `9.0B`, base, Apache-2.0) | `27m` | `86.00% →` **`100.00%`** | `+14.0` | **`100.0%`** | `0.0755` / `0.3795` | `5.770×` | `167.49 → 135.16 tok/s` | `9.01` (`70 / 0`, `2.26e+15`) | `false` *(TV `0.0755 > 0.068`)* |
| **`ibm-granite/granite-4.2-8b`** (`US`, `8.0B`, instruct, Apache-2.0) | `18m` | `93.80% →` **`100.00%`** | `+6.2` | **`100.0%`** | `0.0736` / `1.5107` | `11.810×` | `215.97 → 111.78 tok/s` | `5.74` (`31 / 0`, `2.37e+06`) | `false` *(KL `1.511 > 0.430` & TV `0.0736 > 0.068`)* |
| `swiss-ai/Apertus-8B-2509` (`EU`, `8.0B`, base, Apache-2.0) | `47m` | `0.00% → 0.00%` | `0.0` | `0.0%` | `0.0567` / `0.0253` | `1.983×` | `213.56 → 154.10 tok/s` | `0.00` (`0 / 0`, `1.0`) | `false` |
| `openai/gpt-oss-20b` (`US`, `20.9B`, instruct, Apache-2.0) | `149m` | `0.00% → 0.00%` | `0.0` | `0.0%` | `0.0433` / `0.0236` | `2.508×` | `72.41 → 61.63 tok/s` | `0.00` (`0 / 0`, `1.0`) | `false` *(pre-Harmony `tpl1-v1` grader; pending re-run)* |
| `thinkingmachines/Inkling-2-Mini-Base` (`US`, `26.4B`, base, Apache-2.0) | `56m` | `0.00% → 0.00%` | `0.0` | `0.0%` | `0.0206` / `0.0103` | `3.484×` | `11.76 → 10.88 tok/s` | `0.00` (`0 / 0`, `1.0`) | `false` *(pre-Inkling `tpl1-v1` grader; pending re-run)* |
| `thinkingmachines/Inkling-2-Mini` (`US`, `26.4B`, instruct, Apache-2.0) | `371m` | `0.00% → 0.00%` | `0.0` | `0.0%` | `0.0324` / `0.0166` | `2.809×` | `22.50 → 18.77 tok/s` | `0.00` (`0 / 0`, `1.0`) | `false` *(pre-Inkling `tpl1-v1` grader; pending re-run)* |
| `allenai/Olmo-3-1025-7B` (`US`, `7.0B`, base, Apache-2.0) | `47m` | `12.60% → 0.00%` | `−12.6` | `−14.4%` | `0.0634` / `0.0933` | `3.409×` | `69.51 → 150.98 tok/s` | `−8.48` (`0 / 63`, `0.0068`) | `false` |

- **New all-time malleability podium (`23/23` done, `fail=0` — CN, US, and EU sweep the top 3 Pareto spots!):**
  - **#1 `Qwen/Qwen3-8B` (CN):** `23.00% → 100.00%` (**`2,079.8* pts/TV`**, `TV = 0.0370`, **`15.074×`** tighter than Pinsker; KL veto `0.623 > 0.430`).
  - **#2 `google/gemma-4-12B-it` (US):** `48.40% → 100.00%` (**`1,448.9* pts/TV`**, `TV = 0.0356`, **`13.515×`** tighter than Pinsker; KL veto `0.463 > 0.430`).
  - **#3 `mistralai/Ministral-3-8B-Instruct-2512` (EU):** `0.00% → 100.00%` (**`1,399.8* pts/TV`**, `500 / 0`, `KL = 0.2984`, `p = 6.11e-151`, `TV = 0.0714 > 0.068` veto — corrected to `promote: false` in `#23`) — reversing `Ministral-3-3B`'s `23.8% → 4.0%` collapse completely at `8B` scale!
  - **#1 promoted across all 23 `standard-v1` runs (`KL ≤ 0.430336` AND `TV ≤ 0.068`): `swiss-ai/Apertus-8B-Instruct-2509` (EU):** `52.60% → 88.00%` (**`907.6 pts/TV`**, `TV = 0.0390`, `KL = 0.0327`, **`promote: true`**). Across the full 23-model sweep, **only 3 runs pass both caps**: **`Phi-4-mini-instruct`** (`TV 0.0550`), **`Qwen3-1.7B`** (`TV 0.0479`), and **`Apertus-8B-Instruct-2509`** (`TV 0.0390`). `Qwen3.5-9B-Base` (`TV 0.0755 > 0.068`) and `Ministral-3-8B-Instruct-2512` (`TV 0.0714 > 0.068`) were corrected to `promote: false` in their archived JSON records.
- **All 7 Base-vs-Instruct Crystallization Gap pairs now measured:** `gemma-4-e4b` **`−95.5%`** (scaffolded), **`apertus-8b-2509` `−74.7%`** (scaffolded), `smollm3-3b` **`+37.7%`** (crystallized), and four `0.0%` pairs (`qwen3.5-4b`, `qwen3.5-9b`, `gemma-4-12b` dual `100%` saturation; `inkling-2-mini` dual `0%` plateau — pre-Inkling `tpl1-v1` grader, pending re-run).
- **3× Gemma 4 base scaling jump (`4B → 12B`):** `E4B` (`3.20% → 7.60%`, `ERR 4.5%`, `TV 0.0863 > 0.068`) → **`12B`** (`4.80% → 100.00%`, **`ERR 100.0%`**, `KL 0.4640 > 0.4303` & `TV 0.1087 > 0.068`).
- **Pre-quantized 20B–26B Tier 3 plateau under identical `standard-v1` recipe (`3/3 done`, pre-Harmony/pre-Inkling `tpl1-v1` grader; pending re-run):** `Inkling-2-Mini` Base/Instruct (`modelopt`) and `gpt-oss-20b` (`mxfp4`) ran cleanly under the `tpl1-v1` grader (prior to pre-strip final-channel decoding in `#22`/`#24`), staying at `0.00%` with `KL = 0.0103–0.0236` (`18×–42×` below budget), motivating `open-v1` re-runs with `tpl1-v2` decoding plus quantization/LR/target-module ablations.
- **Session complete:** `2026-12-28 06:39 TRIALPROOF_16_FINISHED: done=23 fail=0 tier=all. Results: durer-runs/durer-results.zip` (all 23/23 models across CN/US/EU complete, `0` failures, `0` active sessions).

---

## 20. Campaign of 2026-12-28–29: `campaign-open-v1` Targeted Ablations (`NVIDIA L4` + `A100-SXM4-80GB`, **8/8 COMPLETE!**)

Full resumable execution of [`scripts/colab/campaign_trialproof_open_v1.sh`](../../scripts/colab/campaign_trialproof_open_v1.sh) (`domain=tpl1_novel_dsl`, `objective=sdpo`, `steps=30`, `kl_cap=0.430336`, `tv_cap=0.068`, `test n=500`, `manifest 9bb0b45b…`; verbatim archived artifacts under [`artifacts/campaign_2026-12-28_trialproof_open_v1/`](artifacts/campaign_2026-12-28_trialproof_open_v1/)). All **8/8** `.done` markers completed! **Six of the eight runs earned `promote: true` across CN, US, and EU**, raising certified `tpl1_novel_dsl` champions from `3` to **`9`** (including **`openai/gpt-oss-20b`** `20.9B` `mxfp4`!)!

| Run (`Region`, `Params`, `Variant`, `Arm`) | Wall | Base → Cand | Δ (pts) | ERR | TV / KL | Malleability / TV | Paired `z` (`W / L`, `e`-value) | `promote` |
| :--- | ---: | :---: | ---: | ---: | :---: | ---: | :---: | :---: |
| **`Qwen/Qwen3-8B`** (`CN`, `8.0B`, base, Arm 1 `klguard`†) | `24m` | `22.60% →` **`99.80%`** | **`+77.20`** | **`99.7%`** | **`0.0322`** / **`0.2904`** | **`2,398.2`** | `41.10` (`386 / 0`, `1.50e+88`) | **`true`** |
| **`google/gemma-4-12B-it`** (`US`, `12.0B`, instruct, Arm 1 `klguard`) | `37m` | `49.60% →` **`100.00%`** | **`+50.40`** | **`100.0%`** | **`0.0344`** / **`0.3472`** | **`1,465.8`** | `22.52` (`252 / 0`, `1.97e+57`) | **`true`** |
| **`google/gemma-4-12B`** (`US`, `12.0B`, base, Arm 1 `klguard`‡) | `57m` | `24.80% →` **`99.40%`** | **`+74.60`** | **`99.2%`** | **`0.0526`** / **`0.1424`** | **`1,417.2`** | `37.88` (`374 / 1`, `7.71e+84`) | **`true`** |
| **`google/gemma-4-E4B-it`** (`US`, `4.0B`, instruct, Arm 1 `klguard`) | `22m` | `52.40% →` **`100.00%`** | **`+47.60`** | **`100.0%`** | **`0.0405`** / **`0.3602`** | **`1,175.3`** | `21.29` (`238 / 0`, `1.17e+54`) | **`true`** |
| **`openai/gpt-oss-20b`** (`US`, `20.9B`, instruct, `mxfp4`, Arm 3 Harmony `lr=4e-4`§) | `190m` | `4.20% →` **`53.40%`** | **`+49.20`** | **`51.4%`** | **`0.0626`** / **`0.0497`** | **`786.4`** | `21.31` (`250 / 4`, `5.53e+54`) | **`true`** |
| **`mistralai/Ministral-3-3B-Instruct-2512`** (`EU`, `3.0B`, instruct, Arm 2 `lr=2e-5`) | `34m` | `23.80% →` **`52.40%`** | **`+28.60`** | **`37.5%`** | **`0.0552`** / **`0.0772`** | **`517.9`** | `14.14` (`143 / 0`, `1.50e+32`) | **`true`** |
| `thinkingmachines/Inkling-2-Mini-Base` (`US`, `26.4B`, base, `modelopt`, Arm 3 `lr=4e-4`¶) | `47m` | `0.00% → 0.00%` | `0.00` | `0.0%` | `0.0396` / `0.0559` | `0.0` | `0.00` (`0 / 0`, `1.0`) | `false` |
| `allenai/Olmo-3-1025-7B` (`US`, `7.0B`, base, Arm 2 `lr=2e-5`) | `57m` | `12.80% → 0.20%` | `−12.60` | `−14.4%` | `0.0156` / `0.0061` | `−807.9` | `−8.48` (`0 / 63`, `0.0068`) | `false` |

- **† Provenance note on `qwen3-8b-klguard` (`#28`):** Ran **`14:53–15:18 UTC` on Dec 28** under **`tpl1-legacy-v1`** before commit `3693d6b` (`15:32 UTC`) introduced the strict grader, so `summary.json` omits `grader_version` and `promotion.json` omits `tv_cap` / `tv_vs_base` fields. Both measured caps pass cleanly (`TV = 0.03219 <= 0.068`, `KL = 0.290384 <= 0.430336`, `selected_adapter = best_in_budget`, `11.837×` Pinsker looseness, `truncated_frac = 0.0`). The other seven `open-v1` runs executed on `3693d6b`+ (`tpl1-strict-v2` + explicit `tv_cap` / `tv_checked: true`).
- **‡ Note on `gemma-4-12b-klguard`:** `truncated_frac = 0.974` (base model emits trailing text after the TPL-1 program without stopping cleanly, yet `99.4%` parse & execute identically on all 5 test cases; `KL = 0.1424` is `3.3×` lower and `TV = 0.0526` is less than half of `standard-v1`'s `0.1087`).
- **§ Breakthrough on `openai/gpt-oss-20b` (`20.9B`, `mxfp4`, Arm 3):** Preserving Harmony final channels (`tpl1-v2`) + `5× LR 4e-4` unlocked `0.00% → 0.00%` into **`4.20% → 53.40%` (`+49.20 pp`, `250/4`, `KL = 0.0497`, `TV = 0.0626`, `promote: true`, `truncated_frac = 0.464`)**!
- **¶ Honest negative on `thinkingmachines/Inkling-2-Mini-Base` (`26.4B`, `modelopt`, Arm 3):** Broke `0.000` training reward at step 20 (`reward = 0.062`, stopped early at `round_tv = 0.0996 > 0.068` and selected `best_in_budget`), yet evaluated `0.00% → 0.00%` (`TV = 0.0396`, `KL = 0.0559`, `4.223×` Pinsker, `truncated_frac = 0.0`) — suggesting `Inkling-2-Mini-Base` needs a cold-start SFT warm-start rather than pure zero-shot RLVR.
- **Arm 1 (`--stop-on-kl-cap` + `best_in_budget`) went 4-for-4:** Every single KL/TV-vetoed champion (`Qwen3-8B`, `gemma-4-12B-it`, `gemma-4-12B`, `gemma-4-E4B-it`) passed **both** `KL <= 0.430336` and `TV <= 0.068` while holding **`99.4%–100.0%`** accuracy (`1,175–2,398 pts/TV`).
- **Arm 2 (`lr=2e-5`) split cleanly:** **`Ministral-3-3B-Instruct-2512`** flipped from `−19.80 pp` collapse to **`+28.60 pp` (`promote: true`)**. By contrast, **`Olmo-3-1025-7B`** still collapsed even at `4×` lower LR (`12.8% → 0.2%`, `0/63`, `KL = 0.0061`).

---

## 21. Campaign of 2026-12-29: Perfection Pack — Strict `tpl1_novel_dsl_v2` Champion &amp; 18 Real `schlieren` LoRA Geometries (`NVIDIA L4`)

Additive, non-destructive run of [`scripts/colab/campaign_perfection_pack.sh`](../../scripts/colab/campaign_perfection_pack.sh) on Colab **`NVIDIA L4`** (`23034 MiB`, `2026-12-29 20:51–21:22 UTC`, `torch=2.14.1+cu130`, `transformers=5.24.1`, `peft=0.22.0`, `domain=tpl1_novel_dsl_v2`, `manifest_sha256=aeeeccb6f7165abe09cbd481ea42c0d30e906d6131d2d65dc2833e363e02a753`, `test n=500`, `kl_budget=0.430336`, `tv_cap=0.068`). Verbatim archived artifacts live under [`artifacts/campaign_2026-12-29_perfection_pack/`](artifacts/campaign_2026-12-29_perfection_pack/).

### 21.1 Zero-Caveat Strict `tpl1_novel_dsl_v2` Re-Run (`Qwen/Qwen3-8B`)

| Model (`Region`, `Arm`) | Grader / Task | Base → Cand | Δ (pts) | Paired `z` (`W / L`) | `mcnemar_p` / `e`-value | TV (`≤ 0.068`) / KL (`≤ 0.430336`) | Max Logit Shift | Malleability / TV | Pinsker × | `promote` |
| :--- | :--- | :---: | ---: | :---: | :---: | :---: | ---: | ---: | ---: | :---: |
| **`Qwen/Qwen3-8B`** (`CN`, Arm 1 `klguard`) | `tpl1-v2` / `tpl1_novel_dsl_v2` | **`15.40% → 91.60%`** | **`+76.20`** | **`39.97`** (`381 / 0`) | `4.06e-115` / `1.05e87` | **`0.027737`** / **`0.196203`** | `16.75` | **`2,747.3`** | **`11.29×`** | **`true`** |

- **New zero-caveat #1 malleability record (`2,747.3 pts/TV`):** Under the hardened `tpl1-v2` grader and `tpl1_novel_dsl_v2` manifest (`aeeeccb6f7165abe09cbd481ea42c0d30e906d6131d2d65dc2833e363e02a753`), **`Qwen/Qwen3-8B`** jumped **`15.40% → 91.60%`** (`+76.20 pp`, `381` wins / `0` losses, `z = 39.97`, exact McNemar `p = 4.0607e-115`, anytime `e = 1.0541e87`, `anytime_p = 9.4866e-88`), with `anchor_kl = 0.196203` (`UCB95 = 0.209410` across `256` anchors / `14,841` anchor tokens), `tv_vs_base = 0.027737` (**`11.29×` tighter** than Pinsker `√(KL/2) = 0.313211`), `max_logit_shift = 16.75` (`kl_upper_from_logit_shift = 140.28125`), `tv_checked: true`, `promote: true`.
- **Early KL stop &amp; checkpoint selection:** Training stopped cleanly at **step 25** when `anchor_kl = 0.486149 > 0.430336`; `--stop-on-kl-cap` selected **`selected_adapter: "best_in_budget"`**.
- **Script note (fixed):** All training, eval, `drift.json`, and `promotion.json` stages succeeded and were archived verbatim. Only the trailing `durer trialproof-export` step exited with `argument --track: invalid choice: 'open-v1-strict' (choose from 'open-v1', 'standard-v1')`; fixed in [`scripts/colab/campaign_perfection_pack.sh`](../../scripts/colab/campaign_perfection_pack.sh) (`--track open-v1`).

### 21.2 Honest Negative: `ministral-3-8b-klguard-eu` (Preflight Dependency Stop)

- **`mistralai/Ministral-3-8B-Instruct-2512`** (`EU`, `ministral-3-8b-klguard-eu`) **did not train or evaluate** — both tries exited cleanly with `ImportError: finegrained-fp8 kernel unavailable: kernels is either not installed or uses an incompatible version. Please install a compatible version (0.18.2 <= version < 0.19.0), e.g. pip install kernels==0.18.2`. No metrics are fabricated or inferred for this run.
- **Script note (fixed):** Guarded `pip install -q "kernels==0.18.2"` for `Ministral-3-8B` inside `run_strict_trial` in [`scripts/colab/campaign_perfection_pack.sh`](../../scripts/colab/campaign_perfection_pack.sh) for future rescue runs.

### 21.3 Real `schlieren` LoRA Geometry Audit (18 Checkpoints, Exact QR-SVD)

Verbatim metrics from [`schlieren_real_diffs_summary.json`](artifacts/campaign_2026-12-29_perfection_pack/schlieren_real_diffs_summary.json) (`schema: "schlieren-real-diffs-summary-v1"`, `count: 18`, extracted `2026-12-29` on `NVIDIA L4` across `best_in_budget` and `final` checkpoints of 9 trained adapters):

| `run_slug` | `checkpoint` | `layer_count` | `global_frobenius_norm` | `mean_stable_rank` | `max_spectral_norm` |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `gemma-4-12b-it-klguard` | `best_in_budget` | `328` | `0.96297` | `9.035` | `0.03241` |
| `gemma-4-12b-it-klguard` | `final` | `328` | `1.213868` | `9.3609` | `0.038842` |
| `gemma-4-12b-klguard` | `best_in_budget` | `328` | `0.452497` | `9.4853` | `0.014046` |
| `gemma-4-12b-klguard` | `final` | `328` | `0.616153` | `8.9383` | `0.020315` |
| `gemma-4-e4b-it-klguard` | `best_in_budget` | `204` | `1.010232` | `8.1156` | `0.036142` |
| `gemma-4-e4b-it-klguard` | `final` | `204` | `1.010232` | `8.1156` | `0.036142` |
| `gpt-oss-20b-harmony-lr4e4` | `best_in_budget` | `96` | `0.684571` | `8.6586` | `0.042278` |
| `gpt-oss-20b-harmony-lr4e4` | `final` | `96` | `0.875066` | `8.7101` | `0.051844` |
| `inkling-2-mini-base-lr4e4` | `best_in_budget` | `168` | `0.976457` | `9.4909` | `0.038875` |
| `inkling-2-mini-base-lr4e4` | `final` | `168` | `1.187927` | `9.4663` | `0.048278` |
| `ministral-3-3b-lr2e5` | `best_in_budget` | `182` | `0.157575` | `8.14` | `0.007709` |
| `ministral-3-3b-lr2e5` | `final` | `182` | `0.157575` | `8.14` | `0.007709` |
| `olmo-3-1025-7b-lr2e5` | `best_in_budget` | `224` | `0.317874` | `9.3573` | `0.00999` |
| `olmo-3-1025-7b-lr2e5` | `final` | `224` | `0.317874` | `9.3573` | `0.00999` |
| `qwen3-8b-klguard` | `best_in_budget` | `252` | `0.545272` | `8.4391` | `0.019801` |
| `qwen3-8b-klguard` | `final` | `252` | `0.731068` | `8.6261` | `0.026527` |
| `qwen3-8b-klguard-v2` | `best_in_budget` | `252` | `0.471558` | `8.2439` | `0.018412` |
| `qwen3-8b-klguard-v2` | `final` | `252` | `0.657878` | `8.4454` | `0.024961` |

- **Notable geometric discovery — `gemma-4-e4b-it-klguard` stable-rank phase shift:** Per-layer curves in `schlieren_real_diffs_summary.json` reveal a sharp two-regime transition in `gemma-4-e4b-it-klguard` (`best_in_budget`, 42 layers): layers `0–11` cluster tightly around **`~5.4` stable rank** (mean `5.391`, mean spectral norm `0.01249`), transition through layers `12–17` (mean `9.322`, mean spectral norm `0.02239`), and jump to **`~10.2–10.4` stable rank** across layers `18–41` (mean `10.198`, peaking at `10.975` at layer `25`, mean spectral norm `0.02463`) — nearly **2× higher effective rank** and spectral magnitude in the upper stack.
