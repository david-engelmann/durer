# Dürer Real-Model GSM8K Baseline & TinyLoRA GRPO Results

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
   - PEFT LoRA (`r=8`, `lr=2e-5`) comparison against TinyLoRA was deferred to `PR-020` on Colab GPU (`--kl-beta > 0`, `--lr-decay cosine`).
