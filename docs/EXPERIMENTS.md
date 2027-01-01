# Verified Experiment Results

Executive synthesis of all **41 live runs** across `Qwen3-0.6B`, `Qwen3-1.7B`, `Qwen3-8B`, and 23 CN/US/EU open-weight models (`0.6B`–`26.4B`), run on Apple M3 Max (`MPS`) and Google Colab (`NVIDIA L4` & `A100-SXM4-80GB`, `bfloat16`) between 2026-12-11 and 2026-12-29.

For raw campaign logs, exact per-seed JSON summaries, and full historical diagnostics (including the 2026-12-17 grader audit), see [`docs/fleet/TRAINING_RESULTS.md`](fleet/TRAINING_RESULTS.md). Live interactive charts live on [durer.online/benchmarks](https://durer.online/benchmarks) and the zero-contamination benchmark leaderboard lives on [trialproof.dev](https://trialproof.dev/).

---

## 1. Zero-Caveat Strict `tpl1_novel_dsl_v2` Champion (`§21`, 2026-12-29)

Re-running `open-v1` Arm 1 (`klguard`, `--stop-on-kl-cap`, `best_in_budget`, stopped cleanly at step 25 when `anchor_kl = 0.486149 > 0.430336`) under the hardened `grader_version: "tpl1-v2"` (`manifest aeeeccb6f7165abe09cbd481ea42c0d30e906d6131d2d65dc2833e363e02a753`, `test n=500`, `256` anchors / `14,841` tokens):

| Model (`Region`, `Arm`) | Grader / Task | Base → Cand | Δ (pp) | Paired `z` (`W / L`) | `mcnemar_p` / `e`-value | TV (`≤ 0.068`) / KL (`≤ 0.430336`) | Malleability / TV | Pinsker × | Outcome |
| :--- | :--- | :---: | ---: | :---: | :---: | :---: | ---: | ---: | :---: |
| **`Qwen/Qwen3-8B`** (`CN`, Arm 1 `klguard`) | `tpl1-v2` / `tpl1_novel_dsl_v2` | **`15.40% → 91.60%`** | **`+76.20`** | **`39.97`** (`381 / 0`) | `4.06e-115` / `1.05e87` | **`0.027737`** / **`0.196203`** | **`2,747.3`** | **`11.29×`** | **`promote: true`** |

- `max_logit_shift = 16.75`, `kl_upper_from_logit_shift = 140.28125`, `anchor_kl_ucb95 = 0.209410`, `tv_checked: true`.
- **Honest dependency stop:** `mistralai/Ministral-3-8B-Instruct-2512` (`ministral-3-8b-klguard-eu`) did not train or evaluate — exited cleanly on missing `kernels==0.18.2` (`finegrained-fp8`). No metrics fabricated or inferred.
- **18 real `schlieren` LoRA geometry snapshots** (`schlieren_real_diffs_summary.json`, exact QR-SVD on `NVIDIA L4`): `gemma-4-e4b-it-klguard` (`best_in_budget`, 42 layers) exhibits a sharp two-regime stable-rank phase shift — layers `0–11` average **`5.391`** stable rank (mean spectral norm `0.01249`), layers `12–17` transition (`9.322`), and layers `18–41` jump to **`10.198`** (peaking at `10.975` at layer 25, mean spectral norm `0.02463`).

---

## 2. `trialproof` `open-v1` Targeted Ablations (`§20`, 8/8 Complete, 6 Promoted)

Resumable ablations (`domain=tpl1_novel_dsl`, `objective=sdpo`, `steps=30`, `kl_cap=0.430336`, `tv_cap=0.068`, `test n=500`, `manifest 9bb0b45b…`). Arm 1 (`--stop-on-kl-cap` + `best_in_budget`) went **4-for-4**; Arm 3 (`Harmony` final-channel extraction + `lr=4e-4`) unlocked **`openai/gpt-oss-20b` (`20.9B` `mxfp4`)**:

| Run (`Region`, `Params`, `Arm`) | Base → Cand | Δ (pp) | ERR | TV / KL | Malleability / TV | Paired `z` (`W / L`) | `promote` |
| :--- | :---: | ---: | ---: | :---: | ---: | :---: | :---: |
| **`Qwen/Qwen3-8B`** (`CN`, `8.0B`, Arm 1 `klguard`†) | `22.60% →` **`99.80%`** | **`+77.20`** | `99.7%` | `0.0322` / `0.2904` | **`2,398.2`** | `41.10` (`386 / 0`) | **`true`** |
| **`google/gemma-4-12B-it`** (`US`, `12.0B`, Arm 1 `klguard`) | `49.60% →` **`100.00%`** | **`+50.40`** | `100.0%` | `0.0344` / `0.3472` | **`1,465.8`** | `22.52` (`252 / 0`) | **`true`** |
| **`google/gemma-4-12B`** (`US`, `12.0B`, Arm 1 `klguard`‡) | `24.80% →` **`99.40%`** | **`+74.60`** | `99.2%` | `0.0526` / `0.1424` | **`1,417.2`** | `37.88` (`374 / 1`) | **`true`** |
| **`google/gemma-4-E4B-it`** (`US`, `4.0B`, Arm 1 `klguard`) | `52.40% →` **`100.00%`** | **`+47.60`** | `100.0%` | `0.0405` / `0.3602` | **`1,175.3`** | `21.29` (`238 / 0`) | **`true`** |
| **`openai/gpt-oss-20b`** (`US`, `20.9B`, `mxfp4`, Harmony `lr=4e-4`) | `4.20% →` **`53.40%`** | **`+49.20`** | `51.4%` | `0.0626` / `0.0497` | **`786.4`** | `21.31` (`250 / 4`) | **`true`** |
| **`mistralai/Ministral-3-3B-Instruct-2512`** (`EU`, `3.0B`, `lr=2e-5`) | `23.80% →` **`52.40%`** | **`+28.60`** | `37.5%` | `0.0552` / `0.0772` | **`517.9`** | `14.14` (`143 / 0`) | **`true`** |
| `thinkingmachines/Inkling-2-Mini-Base` (`US`, `26.4B`, `modelopt`, `lr=4e-4`) | `0.00% → 0.00%` | `0.00` | `0.0%` | `0.0396` / `0.0559` | `0.0` | `0.00` (`0 / 0`) | `false` |
| `allenai/Olmo-3-1025-7B` (`US`, `7.0B`, base, `lr=2e-5`) | `12.80% → 0.20%` | `−12.60` | `−14.4%` | `0.0156` / `0.0061` | `−807.9` | `−8.48` (`0 / 63`) | `false` |

- **† Provenance disclosure:** `qwen3-8b-klguard` ran `14:53–15:18 UTC` Dec 28 under `tpl1-legacy-v1` before commit `3693d6b` (`15:32 UTC`) introduced `tpl1-strict-v2` (so its summary omits `grader_version` / `tv_cap` fields, though both measured caps pass: `TV=0.03219`, `KL=0.290384`). The other 7 `open-v1` runs used `tpl1-strict-v2`. See §1 above for the zero-caveat `tpl1-v2` re-run (`2,747.3 pts/TV`, `promote: true`).
- **‡ Truncation note:** `gemma-4-12b-klguard` emits trailing text (`truncated_frac = 0.974`), yet `99.4%` parse and execute identically on all 5 test cases. `gpt-oss-20b` had `truncated_frac = 0.464`.
- **`Inkling-2-Mini-Base`:** Broke `0.000` train reward at step 20 (`0.062`, stopped at `round_tv = 0.0996 > 0.068`, selected `best_in_budget`) yet evaluated `0.00% → 0.00%`, pointing toward cold-start SFT rather than zero-shot RLVR.

---

## 3. `standard-v1` 23-Model CN/US/EU Sweep (`§18–§19`, 23/23 Done, `fail=0`)

Uniform recipe (`tier=all`, `domain=tpl1_novel_dsl`, `objective=sdpo`, `steps=30`, `test n=500`, `manifest 9bb0b45b…`). Across all 23 runs, **only 3 pass both `KL ≤ 0.430336` AND `TV ≤ 0.068`**: `Phi-4-mini-instruct` (`TV=0.0550`), `Qwen3-1.7B` (`TV=0.0479`), and `Apertus-8B-Instruct-2509` (`TV=0.0390`).

### Notable Frontier & Promoted Highlights (Full 23-Row Matrix in `TRAINING_RESULTS.md` §§18–19)

| Model (`Region`, `Params`, `Variant`) | Base → Cand | Δ (pp) | TV / KL | Pinsker × | Paired `z` (`W / L`) | `promote` |
| :--- | :---: | ---: | :---: | ---: | :---: | :---: |
| `Qwen/Qwen3-8B` (`CN`, `8.0B`, base) | `23.00% → 100.00%` | `+77.0` | `0.0370` / `0.6229` | **`15.074×`** | `40.87` (`385 / 0`) | `false` *(KL veto)* |
| `google/gemma-4-12B-it` (`US`, `12.0B`, instruct) | `48.40% → 100.00%` | `+51.6` | `0.0356` / `0.4633` | **`13.515×`** | `23.06` (`258 / 0`) | `false` *(KL veto)* |
| `mistralai/Ministral-3-8B-Instruct-2512` (`EU`, `8.0B`, instruct) | `0.00% → 100.00%` | `+100.0` | `0.0714` / `0.2984` | `5.407×` | `22.36` (`500 / 0`) | `false` *(TV veto)* |
| **`swiss-ai/Apertus-8B-Instruct-2509`** (`EU`, `8.0B`, instruct) | **`52.60% → 88.00%`** | **`+35.4`** | **`0.0390` / `0.0327`** | `3.279×` | `16.54` (`177 / 0`) | **`true`** |
| **`microsoft/Phi-4-mini-instruct`** (`US`, `3.8B`, instruct) | **`3.60% → 52.40%`** | **`+48.8`** | **`0.0550` / `0.2427`** | — | `21.81` (`244 / 0`) | **`true`** |
| **`Qwen/Qwen3-1.7B`** (`CN`, `1.7B`, base) | **`10.80% → 29.60%`** | **`+18.8`** | **`0.0479` / `0.4275`** | — | `7.87` (`127 / 33`) | **`true`** |
| `Qwen/Qwen3.5-4B-Base` (`CN`, `4.0B`, base) | `0.00% → 100.00%` | `+100.0` | `0.0819` / `0.3664` | — | `22.36` (`500 / 0`) | `false` *(TV veto)* |
| `google/gemma-4-12B` (`US`, `12.0B`, base) | `4.80% → 100.00%` | `+95.2` | `0.1087` / `0.4640` | `4.431×` | `99.48` (`476 / 0`) | `false` *(KL & TV)* |
| `HuggingFaceTB/SmolLM3-3B-Base` vs Instruct (`US`, `3.0B`) | `8.2% → 42.8%` vs `0% → 0%` | `+34.6` / `0.0` | `0.0764` / `0.0739` | — | — | `false` *(+37.7% gap)* |

**All 7 Base-vs-Instruct Crystallization Gap pairs measured:** `gemma-4-e4b` (`−95.5%`, scaffolded), `apertus-8b-2509` (`−74.7%`, scaffolded), `smollm3-3b` (`+37.7%`, crystallized), plus four `0.0%` pairs (`qwen3.5-4b`, `qwen3.5-9b`, `gemma-4-12b` dual saturation; `inkling-2-mini` dual 0% on pre-Inkling `tpl1-v1` grader).

---

## 4. `Qwen3-1.7B`: `SFT` vs `CISPO` vs `SDPO` vs OOD `Spider` (`§§15–17`)

| Arm (`Qwen/Qwen3-1.7B`) | Task (`split`, `n`) | Base → Cand (`repair=1`) | Δ (pp) | Paired `z` (`W / L`, `e`) | KL / TV (`≤ 0.068`) | Spectral | Outcome |
| :--- | :--- | :---: | ---: | :---: | :---: | ---: | :--- |
| **`v2-tpl1-sft`** (`25` steps, `91.8 s`) | `tpl1_novel_dsl` (`test`, `500`) | `10.80% →` **`100.00%`** | **`+89.20`** | `64.20` (`446 / 0`, `1.00e+102`) | `1.5475` / `0.1329` | `0.0638` | RLVR drift veto (`SFT` regime) |
| **`v2-tpl1-sft-sdpo`** (`10` steps) | `tpl1_novel_dsl` (`test`, `500`) | `10.80% →` **`100.00%`** | **`+89.20`** | `64.20` (`446 / 0`, `1.00e+102`) | `1.6224` / `0.1360` | `0.0639` | RLVR drift veto (early TV stop) |
| **`v2-tpl1-1_7b`** (`40` `CISPO` steps) | `tpl1_novel_dsl` (`test`, `500`) | `10.80% →` **`52.40%`** (`52.40%`) | **`+41.60`** | `18.85` (`208 / 0`, `1.43e+47`) | `0.3786` / **`0.0479`** | **`0.0290`** | **`envelope_pass` / `promote: true`** |
| `v2-tpl1-sdpo-r2` (R2 `SDPO`) | `tpl1_novel_dsl` (`test`, `500`) | `10.80% → 52.40%` (`429.6 tok/s`) | `+41.60` | `18.85` (`208 / 0`, `1.43e+47`) | `0.6799` / `0.0527` | `0.0696` | KL veto (`0.68 > 0.43`) |
| **`v2-sdpo-1_7b`** (fixed prompt) | `text2sql_heldout` (`dev`, `2,000`) | `60.05% →` **`64.30%`** (`64.40%`) | **`+4.25`** | **`4.82`** (`200 / 115`, `14,312.7`) | **`0.3070`** / **`0.0383`** | **`0.0723`** | **`envelope_pass` / `promote: true`** |
| `v2-cispo-1_7b` | `text2sql_heldout` (`dev`, `2,000`) | `60.05% → 60.55%` (`61.45%`) | `+0.50` | `0.68` (`113 / 103`, `0.379`) | `0.3103` / `0.0408` | `0.2004` | `envelope_pass` / not promoted |
| **`v2-sdpo-compound`** (R1 + R3) | `text2sql_heldout` (`test` s0, `1,750`) | `59.89% →` **`64.63%`** | **`+4.74`** | **`5.48`** (`158 / 75`, `665,511`) | `0.4903` / **`0.0418`** | **`0.0895`** | **`envelope_pass` / `promote: true`** |
| `spider_sdpo_r3` (3-rd OOD) | `text2sql_spider` (`test`, `500`) | `60.60% →` **`61.00%`** (`61.40%`) | `+0.40` | `+0.29` (`24 / 22`, `0.451`) | **`0.0664`** / `0.0418` | — | Reversed 1-rd drop; flat vs base |
| `spider_sdpo` (1-rd OOD) | `text2sql_spider` (`test`, `500`) | `60.60% → 57.80%` (`58.00%`) | `−2.80` | `−1.75` (`25 / 39`, `0.109`) | `0.3070` / `0.0383` | — | OOD check (not promoted) |

- Head-to-head on `text2sql_heldout` dev (`n=2,000`), fixed `SDPO` beat `CISPO` by **`+3.75 pp`** greedy in **`29.7%` less training time** (`1,792.96 s` vs `2,549.68 s`), with **`2.77×` smaller spectral norm** (`0.0723` vs `0.2004`) and **`110.85` vs `12.27 pts/TV`**.
- On `b-mc2/sql-create-context` + 8 worlds (`n=500`), 3-round `sdpo-codelora-r3` reversed the 1-round `−2.80 pp` drop (`57.80% → 61.00%`, **`+3.20 pp`** vs 1-round), though flat versus the untrained base (`60.60% → 61.00%`, `24 / 22`).

---

## 5. `Qwen3-1.7B` Sealed 2,330-Row Final Exam (`§13`, 2026-12-22)

Evaluated **once** on the unread 2,330-row upstream split (`manifest c8e55132…`, greedy, `0.0%` trunc):

| Model | Sealed Test (`n = 2,330`) | Δ vs `1.7B` Base | Paired `z` (`W / L`) | Besides Cols Δ (`z`) | Throughput (Note Batch!) |
| :--- | ---: | ---: | :---: | ---: | ---: |
| `Qwen/Qwen3-1.7B` base | `59.14%` (`0.591416`) | — | — | — | `257.36 tok/s` |
| **`Qwen/Qwen3-1.7B` + `blaze s0`** | **`64.55%`** (`0.645494`) | **`+5.41 pp`** | **`6.72`** (`242 / 116`) | **`+3.48 pp`** (`4.37`) | **`158.64 tok/s`** (`batch=64`) |
| `Qwen/Qwen3-8B` base (`4.7×` size) | `66.70%` (`0.666953`) | `+7.55 pp` | — | — | `85.15 tok/s` (`batch=32`) |

- **Honest disclosures:**
  1. **Throughput is not matched-batch:** `158.6 tok/s` (`158.64 tok/s`) ran at **`batch=64`**, while `Qwen3-8B`'s `85.2 tok/s` (`85.15 tok/s`) ran at **`batch=32`**.
  2. **Pre-fix spectral envelope:** `kl_pass: true` (`0.3003 nats`, `UCB95 = 0.3216`), `null_space_pass: true` (`0.0`), and `round_tv = 0.0483 <= 0.068` (`8.0×` tighter than Pinsker `0.3875`), **but** this pre-fix Dec 22 archive had `measured_spectral_bound = 0.4180 > 0.05` default `eta_spectral_max`, so `spectral_pass: false` and `envelope_pass: false` (not Lean-certified).
- Retained **`96.6%`** of its dev gain (`+5.60 → +5.41 pp`), closing **`71.6%` of the `1.7B → 8B` gap** (`mcnemar_p = 2.47e-11`, anytime `e = 1.17e9`).

---

## 6. `Qwen3-0.6B` 4-Round Compounding & `r4_rescue` Drift Veto (`§§11–12`)

- **3 promoted `compound_hot` rounds (seed 0, `text2sql_heldout`):** `43.2% → 57.95%` dev (`+16.1` summed paired deltas over fresh 1,750-row test slices, **`469` wins / `188` losses**, pooled **`z = 11.0`**, `besides_columns +15.1`, peak `TV = 0.074` vs `0.205` cap; note the Dec 18 archive carried `envelope_pass: false` with status `static_gate_passed_uncompiled`).
- **8-way execution voting (seed 0 R3):** `57.95% →` **`59.70%`** dev (`+16.50` vs base, `0.0` truncated, `279.8 tok/row`).
- **Round 4 greedy (`r4_hot` s1):** `57.95% →` **`59.75%`** dev (`59.8%`, `+16.55` vs base, `TV = 0.0741` vs base / `0.0209` vs parent) — closing **~69% of the 13× gap to `Qwen3-8B`** (`67.35%` dev).
- **`r4_rescue` negative result (`PR-055`):** Scored **`−0.53 pp`** vs plain `r4_hot` (`167 / 188`, `z = −1.04`), breached the `0.068` round TV cap (`tv_vs_parent = 0.0719`), and lost `6/40` `code_pytest` problems on `s0` (`−12.5 pp`, `z = −1.98`). Rejected cleanly.

---

## 7. Live Infrastructure Verification

- **Live `durer-commitd` + `vLLM 0.35.0` hot-swap (`docs/fleet/LINUX_VLLM_SMOKE_LOG.md`):** Dual-witness Ed25519 commit, `/pause?mode=keep`, PEFT staging, `/v1/load_lora_adapter`, and `/resume` completed in **`809 ms`** on an NVIDIA L4 (`durer_06b_r3`, `status: verified`).
- **Live `durer-sandbox` confinement (`PR-003` Part A):** Verified in CI on Linux `7.0.0` (`landlock_abi=8`, `EACCES` canary, `seccomp-bpf`, `--best-effort` exit `2`).
- **4-kernel Lean `4.36.0` CI replay:** `lean4_official`, `lean4lean`, `con-ron`, and `nanoda_bin` pass on every push under the 3-axiom cap.
