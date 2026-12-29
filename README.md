<p align="center">
  <img src="https://raw.githubusercontent.com/david-engelmann/durer/main/docs/assets/durer-banner.jpg" alt="Durer: Proof-Carrying Recursive Self-Improvement, Rust Ring-0 Control Plane, 4-Kernel Lean 4.36" width="100%"/>
</p>

<h1 align="center">Durer (<code>durer</code>)</h1>

<p align="center">
  <strong>Closed-loop, proof-carrying reinforcement learning that compounds small Apache-2.0 models inside a four-ring Rust control plane.</strong>
</p>

<p align="center">
  <a href="https://github.com/david-engelmann/durer/actions/workflows/ci.yml"><img src="https://github.com/david-engelmann/durer/actions/workflows/ci.yml/badge.svg" alt="CI"/></a>
  <a href="https://github.com/david-engelmann/durer/actions/workflows/lean.yml"><img src="https://github.com/david-engelmann/durer/actions/workflows/lean.yml/badge.svg" alt="Lean 4.36.0 4-Kernel Replay"/></a>
  <a href="https://durer.online/"><img src="https://img.shields.io/badge/Live_Site-durer.online-d98245.svg" alt="Live Interactive Site"/></a>
  <a href="https://crates.io/crates/durer"><img src="https://img.shields.io/crates/v/durer.svg" alt="crates.io"/></a>
  <a href="https://pypi.org/project/durer/"><img src="https://img.shields.io/pypi/v/durer.svg" alt="PyPI"/></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="License: MIT"/></a>
</p>

<p align="center">
  <a href="https://durer.online/"><strong>Interactive Showcase Hub</strong></a> &middot;
  <a href="https://durer.online/benchmarks">Compounding &amp; Scale Dashboard</a> &middot;
  <a href="https://durer.online/simulator">Lean 4 Certificate Inspector</a> &middot;
  <a href="https://durer.online/rings">Four-Ring &amp; Ecosystem Explorer</a>
</p>

**Durer** treats RL training as untrusted code — nothing ships until it passes the gate: a candidate adapter is promoted only after winning a paired statistical test against its parent, passing a measured total-variation (TV) drift check on 512 fixed anchors, retaining unrelated skills, and carrying a passing `certificate.json` (`envelope_pass: true`), kernel-compiled `Lean 4.36.0` `Solution.lean`, and Ed25519 Merkle receipt signed by a separate Ring-0 Rust daemon.

---

## Interactive Compounding &amp; Scale Dashboard

<a href="https://durer.online/benchmarks">
  <img src="https://raw.githubusercontent.com/david-engelmann/durer/main/docs/assets/money-shot-dashboard.png" alt="Durer Compounding and Scale Dashboard showing Qwen3-1.7B sealed 2,330-row final exam at 64.55% (+5.41 pts, z=6.72, 71.6% of 8B gap closed), Qwen3-0.6B reaching 59.8% greedy and 59.7% 8-vote, and 469 wins vs 188 losses (z=11.0) across the three promoted seed-0 rounds" width="100%"/>
</a>

<p align="center"><em>Click to open the live zero-CDN dashboard: hover trajectories, compare measured TV vs. Pinsker bounds, sort every run, and export canonical JSON.</em></p>

- **Zero-caveat strict `tpl1_novel_dsl_v2` champion (`Qwen/Qwen3-8B`, `§21`):** Re-running `open-v1` Arm 1 (`klguard`, `best_in_budget`, stopped at step 25 on `anchor_kl=0.486149 > 0.430336`) under hardened `grader_version: "tpl1-v2"` (`manifest aeeeccb6f716...`, `test n=500`) jumps **`15.40% → 91.60%`** (**`+76.20 pp`**, `381/0`, `z = 39.97`, `mcnemar_p = 4.06e-115`, `e = 1.05e87`, `KL = 0.196203`, `TV = 0.027737`, `max_logit_shift = 16.75`, **`2,747.3 pts/TV`**, **`11.29×` tighter** than Pinsker, **`promote: true`**!) alongside 18 real `schlieren` LoRA geometry snapshots (`gemma-4-e4b-it-klguard` exhibits a `~5.4 → ~10.4` stable-rank phase shift across layers `0–11` vs `18–41`). `ministral-3-8b-klguard-eu` stopped cleanly on missing `kernels==0.18.2` (`finegrained-fp8`, no metrics reported).
- **`trialproof` `open-v1` ablations COMPLETE (`8/8` done — 6 NEW `promote: true` champions across CN/US/EU, incl. `gpt-oss-20b` `20.9B` `mxfp4`!):** `--stop-on-kl-cap` + `best_in_budget` rescues **`Qwen/Qwen3-8B`** (**`22.60% → 99.80%`**, `KL = 0.2904`, `TV = 0.0322`, **`2,398.2 pts/TV`**, #1 `suite-v1`; *disclosure: ran `14:53–15:18 UTC` Dec 28 under `tpl1-legacy-v1` before commit `3693d6b` at `15:32 UTC`, while the other 7 `open-v1` runs used `tpl1-strict-v2`*), **`google/gemma-4-12B-it`** (**`49.60% → 100.00%`**, **`1,465.8 pts/TV`**, #2!), **`google/gemma-4-12B`** (**`24.80% → 99.40%`**, **`1,417.2 pts/TV`**, #3!), and **`google/gemma-4-E4B-it`** (**`52.40% → 100.00%`**, **`1,175.3 pts/TV`**); Harmony `tpl1-v2` + `lr=4e-4` unlocks **`openai/gpt-oss-20b`** (**`4.20% → 53.40%`**, **`+49.20 pp`**, `250/4`, `KL = 0.0497`, `TV = 0.0626`, **`786.4 pts/TV`**, **`promote: true`**!); `lr=2e-5` rescues **`Ministral-3-3B-Instruct-2512`** (**`23.80% → 52.40%`**, **`+28.60 pp`**), while `Olmo-3-1025-7B` (`12.80% → 0.20%`) and `Inkling-2-Mini-Base` (`0.00% → 0.00%`, broke `0.062` train reward at step 20) remain non-promoted.
- **`trialproof` Option B CN/US/EU sweep COMPLETE (`23/23` done, `fail=0`, zero-contamination `tpl1_novel_dsl`):** Top 3 Pareto frontier spans **CN, US, and EU**: **`Qwen/Qwen3-8B`** **`23.00% → 100.00%`** (**`2,079.8* pts/TV`**, `15.07×` Pinsker, KL veto), **`google/gemma-4-12B-it`** **`48.40% → 100.00%`** (**`1,448.9* pts/TV`**, `13.52×` Pinsker, KL veto), and **`mistralai/Ministral-3-8B-Instruct-2512`** **`0.00% → 100.00%`** (**`1,399.8* pts/TV`**, `500/0`, `KL=0.2984`, `TV=0.0714 > 0.068` veto), ahead of `Qwen3.5-4B-Base` (`1,221.3 pts/TV`, `TV=0.0819 > 0.068`), `Apertus-8B-Instruct-2509` (`907.6 pts/TV`, `TV=0.0390`, **`promote: true`**, `−74.7%` gap), `gemma-4-12B` (`+95.2 pts`, `KL=0.4640` & `TV=0.1087`), and `SmolLM3-3B` (**`+37.7%` Crystallization Gap**). Under both `KL ≤ 0.430336` and `TV ≤ 0.068`, **3/23 `standard-v1` runs pass both caps** (`Phi-4-mini-instruct` `TV=0.0550`, `Qwen3-1.7B` `TV=0.0479`, `Apertus-8B-Instruct-2509` `TV=0.0390`); all **40 live runs** (`23/23` `standard-v1` + `8/8` `open-v1`) and 7 gap pairs are live on [`trialproof`](https://trialproof.dev/).
- **`Qwen3-1.7B` jumps `+41.60` pts on `CISPO` and saturates `100.00%` (`500/500`) on `SFT` in `91.8 s` (`tpl1_novel_dsl`, zero contamination):** One 40-step `CISPO` + `MuonOGD` round lifts **`10.80% → 52.40%`** (`208/0`, `z = 18.85`, `TV = 0.0479`, `spectral = 0.0290`, **`868.48 pts/TV`**, `envelope_pass: true`, `promote: true`); 25 steps of `SFT` + `MuonOGD` reaches **`100.00%`** (`+89.20 pts`, **`446/0`**, `z = 64.20`, `e = 1.00e+102`, `429.4 tok/s`), honestly flagged by the strict RLVR drift gate (`KL = 1.5475`, `TV = 0.1329`) &mdash; live on the [`trialproof` leaderboard](https://trialproof.dev/).
- **3-round `SDPO` CoDe-LoRA reverses 1-round OOD `Spider` drop (`+3.20 pp` vs 1-round; flat vs untrained base):** On executable `b-mc2/sql-create-context` + 8 synthetic worlds (`n=500`), 1-round `v2-sdpo-1_7b` dips `60.60% → 57.80%` (`−2.80 pp`), while 3-round `sdpo-codelora-r3` reaches **`61.00%`** (`61.40%` `repair=1`, `KL = 0.0664` vs `0.3070`) — no significant gain over the untrained base (`60.60% → 61.00%`, `24` won / `22` lost).
- **`SDPO` beats `CISPO` decisively (`v2-sdpo-1_7b` vs `v2-cispo-1_7b`):** On identical `text2sql_heldout` dev splits (`n=2,000`), fixed `SDPO` reaches **`64.30%`** greedy (**`+4.25` pts**, `200/115`, `z = 4.82`, `e = 14,312.7`, **`110.85 pts/TV`**, `envelope_pass: true`, `promote: true`) and **`64.40%`** with `repair_turns=1` &mdash; `+3.75` pts ahead of `CISPO` in `29.7%` less training time with `2.77×` smaller spectral norm.
- **`Qwen3-1.7B` passes sealed 2,330-row final exam (`64.55%`, pre-fix spectral envelope):** One `blaze` round lifts `59.14% → 64.55%` (**`+5.41` pts, `242/116`, `z = 6.72`**, McNemar `p = 2.47e-11`, anytime `e = 1.17e9`, `besides_columns +3.48`, `z = 4.37`) &mdash; retaining **`96.6%`** of its dev gain (`+5.60 → +5.41`), closing **`71.6%` of the `1.7B → 8B` gap** (`Qwen3-8B` `66.70%`; `158.6 tok/s` at `batch=64` vs `85.2 tok/s` at `batch=32`, so throughput is not matched-batch), and holding **`TV = 0.0483`** (**`8.0×` tighter** than Pinsker `0.3875`, `null_space_residual = 0.0`; note this pre-fix Dec 22 archive had `envelope_pass: false` because `spectral_pass: false`, `0.418 > 0.05` default `eta_spectral_max`, and is not Lean-certified).
- **`Qwen3-1.7B` hits `66.35%` dev in one round (`blaze`):** `60.75% → 66.35%` (`s0`, `+5.60` pts, `z = 4.06`) and `65.15%` (`s1`, `+4.40` pts, `z = 3.16`) at `TV = 0.0456` (**`9.2×` tighter** than Pinsker `0.420`); both seeds pass the 5-pt retention gate (`gsm8k` dipped `~3.1` pts).
- **`Qwen3-0.6B` compounds 4 rounds without collapse:** On seed 0, `43.2% → 57.95%` dev over three promoted test-gated rounds (**`+16.1` pts**, **`469` wins / `188` losses**, pooled **`z = 11.0`**; note the Dec 18 archive had `envelope_pass: false` with status `static_gate_passed_uncompiled`), **`59.7%`** with 8-way execution voting, and **`59.8%`** greedy at Round 4 (`r4_hot` s1) &mdash; closing **~69% of the 13&times; gap to `Qwen3-8B`**.
- **Measured TV gates caught `rescue` (`PR-055`) cleanly:** `r4_rescue` scored `-0.53` pts vs plain `r4_hot` (`z = -1.04`) while breaching the `0.068` round TV cap (`0.0719`) and losing `6/40` code problems on `s0` &mdash; rejected cleanly.
- **4-kernel formal verification in CI:** Every push replays `DurerVerify.Challenge` and `DurerVerify.MultiRoundEnvelope` through `lean4_official`, `lean4lean`, `con-ron`, and `nanoda_bin` under the 3-axiom cap (`propext`, `Quot.sound`, `Classical.choice`).

---

## Formal Proof Inspector &amp; Four-Ring Control Plane

<p align="center">
  <a href="https://durer.online/simulator">
    <img src="https://raw.githubusercontent.com/david-engelmann/durer/main/docs/assets/money-shot-certificate.png" alt="Durer Lean 4.36.0 Certificate Inspector showing 4-kernel CI replay matrix, interactive MultiRoundEnvelope simulator, SafeMeasuredTVCommit definition, and Ed25519 receipt anatomy" width="49%"/>
  </a>
  <a href="https://durer.online/rings">
    <img src="https://raw.githubusercontent.com/david-engelmann/durer/main/docs/assets/money-shot-rings.png" alt="Durer Four-Ring Control Plane and Ecosystem Explorer showing privilege rings 0-3, transactional vLLM rollback sync, and hardground, durer, schlieren, drypoint wire contracts" width="49%"/>
  </a>
</p>

<p align="center"><em>Left: interactive <code>MultiRoundEnvelope</code> simulator &amp; 4-kernel Lean replay matrix. Right: click through Rings 0&ndash;3, vLLM rollback sync, and sister-repo wire contracts.</em></p>

---

## Headline Results (`text2sql_heldout`, NVIDIA L4)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/david-engelmann/durer/main/docs/assets/compounding-dev-accuracy-dark.png"/>
  <img src="https://raw.githubusercontent.com/david-engelmann/durer/main/docs/assets/compounding-dev-accuracy-light.png" alt="Dev accuracy of Qwen3-0.6B from 43.2% to 59.8% across four rounds and Qwen3-1.7B from 60.8% to 66.4% in one blaze round, against untrained Qwen3-8B at 67.4%" width="100%"/>
</picture>

| Model | Run / Schedule | Split | Base → Cand | Δ (pts) | Paired `z` | TV vs Base (`≤ 0.205`) | Outcome |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **`Qwen3-1.7B`** | **`ladder_1_7b_blaze` s0 (winner)** | **2,330 sealed test** | **`59.14% → 64.55%`** | **`+5.41`** | **`6.72`** | **`0.0483` (8.0× < Pinsker)** | **promoted (`p = 2.47e-11`, `1.86×` vs `8B`)** |
| `Qwen3-8B` | Untrained reference (4.7× vs `1.7B`) | 2,330 sealed test | `66.70%` | — | — | — | `85.2 tok/s` (`-2.15` vs winner) |
| **`Qwen3-1.7B`** | **`ladder_1_7b_blaze` s0 / s1 (4× LR)** | 2,000 dev | **`60.75% → 66.35%` / `65.15%`** | **`+5.60` / `+4.40`** | **`4.06` / `3.16`** | **`0.0456`** (s1, 9.2× < Pinsker) | **retention pass** (`gsm8k -3.1` avg) |
| `Qwen3-1.7B` | `ladder_1_7b_hot` s0 / s1 | 2,000 dev | `60.75% → 64.05%` / `63.80%` | **`+3.30` / `+3.05`** | `2.39` / `2.21` | **`0.0195`** (s1) | **retention pass** (both seeds) |
| `Qwen3-0.6B` | `compound_hot` s0 (3 rounds) | 3 × 1,750 test | `43.2% → 58.0%` (dev) | **`+16.1`** sum | `10.9` / `4.8` / `2.4` | `0.074` | **3/3 promoted** |
| `Qwen3-0.6B` | `compound_hot` s1 (R1 + R3) | 2 × 1,750 test | `43.2% → 57.7%` (dev) | **`+14.7`** sum | `10.3` / `5.8` | `0.060` | **2 promoted** (R2 false alarm fixed) |
| `Qwen3-0.6B` | `compound_hot` s0 R3 + **8-vote** | 2,000 dev | `57.95% → 59.70%` | **`+16.50`** vs base | — | `0.074` | **0.0 truncated**, `279.8` tok/row |
| `Qwen3-0.6B` | `r4_hot` s1 (from s0 R3) | 2,000 dev | `57.95% → 59.75%` | **`+1.80`** (`+16.55` base) | `1.32` | **`0.074`** (`0.021` parent) | **retention pass** |
| `Qwen3-0.6B` | `r4_rescue` s0 / s1 (`PR-055`) | 2,000 dev | `57.95% → 59.60%` / `58.20%` | `+1.65` / `+0.25` | `1.19` / `0.18` | `0.095` (**`0.072` parent**) | **rejected** (`-0.53` vs `r4_hot`, cap veto) |
| `Qwen3-8B` | Untrained reference (13&times; size) | 2,000 dev | `67.35%` | &mdash; | &mdash; | &mdash; | reference ceiling |

### Multi-Task &amp; v2.0 Ablation (`campaign-v2-turbo-r2` &amp; `campaign-v2-compound`, NVIDIA L4)

All promoted adapters passed live `SafeMeasuredTVCommit` certification (`envelope_pass: true`, `spectral_pass: true`, `kl_pass: true`, `null_space_pass: true`). Full ledger: [`docs/fleet/TRAINING_RESULTS.md`](docs/fleet/TRAINING_RESULTS.md) §§15–17 &middot; Live leaderboard: [trialproof.dev](https://trialproof.dev/).

| Arm (`Qwen3-1.7B`) | Task (`split`, `n`) | Base → Cand (`repair=1`) | Δ (pts) | Paired `z` (`W / L`, `e`-value) | KL / TV (`≤ 0.068`) | Spectral | Malleability / TV | Outcome |
| :--- | :--- | :---: | ---: | :---: | :---: | ---: | ---: | :--- |
| **`v2-tpl1-sft`** | **`tpl1_novel_dsl`** (`test`, `500`) | **`10.80% → 100.00%`** (`91.8 s`, `25` steps) | **`+89.20` (`ERR 100%`)** | **`64.20`** (**`446 / 0`**, `1.00e+102`) | `1.5475` / `0.1329` | `0.0638` | `671.00 pts/TV` | RLVR drift gate rejected (`SFT` regime) |
| **`v2-tpl1-sft-sdpo`** | `tpl1_novel_dsl` (`test`, `500`) | `10.80% → 100.00%` (`100.00%`) | `+89.20` (`ERR 100%`) | `64.20` (`446 / 0`, `1.00e+102`) | `1.6224` / `0.1360` | `0.0639` | `655.84 pts/TV` | RLVR drift gate rejected (early TV stop) |
| **`v2-tpl1-1_7b`** | **`tpl1_novel_dsl`** (`test`, `500`) | **`10.80% → 52.40%`** (`52.40%`) | **`+41.60` (`4.85×`)** | **`18.85`** (**`208 / 0`**, `1.43e+47`) | `0.3786` / **`0.0479`** | **`0.0290`** | **`868.48 pts/TV`** | **`envelope_pass` / promoted** |
| `v2-tpl1-sdpo-r2` | `tpl1_novel_dsl` (`test`, `500`) | `10.80% → 52.40%` (`429.6 tok/s`, `0%` trunc) | `+41.60` | `18.85` (`208 / 0`, `1.43e+47`) | `0.6799` / `0.0527` | `0.0696` | `788.73 pts/TV` | **KL gate rejected** (`0.68 > 0.43`) |
| **`v2-sdpo-compound`** | `text2sql_heldout` (`test` s0, `1,750`) | **`59.89% → 64.63%`** (`gsm8k +2.2 pts`) | **`+4.74`** | **`5.48`** (`158 / 75`, **`665,511`**) | `0.4903` / **`0.0418`** | **`0.0895`** | **`113.59 pts/TV`** | **`envelope_pass` / promoted (R1+R3)** |
| `spider_sdpo_r3` | `text2sql_spider` OOD (`test`, `500`) | `60.60% →` **`61.00%`** (`61.40%`) | `+0.40` (`+0.80`) | `+0.29` (`24 / 22`, `0.451`) | **`0.0664`** / `0.0418` | — | `9.58 pts/TV` | OOD reversed (`+3.20` vs 1-rd), not promo |
| `spider_sdpo` | `text2sql_spider` OOD (`test`, `500`) | `60.60% → 57.80%` (`58.00%`) | `−2.80` (`−2.60`) | `−1.75` (`25 / 39`, `0.109`) | `0.3070` / `0.0383` | — | `−73.03 pts/TV` | OOD check (not promoted) |
| **`v2-sdpo-1_7b`** | `text2sql_heldout` (`dev`, `2,000`) | `60.05% →` **`64.30%`** (`64.40%`) | **`+4.25`** (`+4.35`) | **`4.82`** (`200 / 115`, `14,312.7`) | **`0.3070`** / **`0.0383`** | **`0.0723`** | **`110.85 pts/TV`** | **`envelope_pass` / promoted** |
| `v2-cispo-1_7b` | `text2sql_heldout` (`dev`, `2,000`) | `60.05% → 60.55%` (`61.45%`) | `+0.50` (`+1.40`) | `0.68` (`113 / 103`, `0.379`) | `0.3103` / `0.0408` | `0.2004` | `12.27 pts/TV` | `envelope_pass` / not promoted |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/david-engelmann/durer/main/docs/assets/drift-vs-cap-dark.png"/>
  <img src="https://raw.githubusercontent.com/david-engelmann/durer/main/docs/assets/drift-vs-cap-light.png" alt="Total-variation drift from base after each promoted round on 512 fixed anchors, peaking at 0.074 against the Lean-checked 0.205 cap" width="100%"/>
</picture>

<details>
<summary><strong>Expand per-slice paired wins/losses &amp; caveat summary (all 6 compounding slices + full context)</strong></summary>

<br/>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/david-engelmann/durer/main/docs/assets/paired-test-reads-dark.png"/>
  <img src="https://raw.githubusercontent.com/david-engelmann/durer/main/docs/assets/paired-test-reads-light.png" alt="Six fresh 1,750-row test slices showing 971 rows won and 367 lost (pooled z = 16.5)" width="100%"/>
</picture>

- **Real SQL gains, not column guessing:** Forgiving extra or reordered columns (`right_besides_columns`) keeps `+15.1` (s0) and `+12.5` (s1) points.
- **Seed 1 Round 2 false alarm (fixed):** It won `122/56` (`+3.77` pts, `z = 4.98`) on test but was vetoed by a normal-approximation loss on 3 of 27 `code_pytest` problems (`p = 1/8` exact). Retention now uses an exact sign test.
- **Sealed 2,330-row final exam completed once (2026-12-22):** `59.14% → 64.55%` (`+5.41` pts, `242/116`, `z = 6.72`, `besides_columns +3.48`, `z = 4.37`, `TV = 0.0483`) vs untrained `Qwen3-8B` `66.70%` (`-2.15` pts, `z = -2.58`, `1.86×` throughput).
- **Complete history &amp; earlier corrected runs:** See [`docs/fleet/TRAINING_RESULTS.md`](docs/fleet/TRAINING_RESULTS.md) (including §9 grader audit showing why the legacy `+4.07` shrank to `+0.62` on clean rows, §11 compounding run, §12 `campaign-scale`, and §13 `campaign-launch` sealed final exam).

</details>

---

## How a Gated Round Works &amp; Four-Ring Isolation

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/david-engelmann/durer/main/docs/assets/gated-round-dark.png"/>
  <img src="https://raw.githubusercontent.com/david-engelmann/durer/main/docs/assets/gated-round-light.png" alt="Eight crash-safe stages in one gated round of durer loop" width="100%"/>
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/david-engelmann/durer/main/docs/assets/four-rings-dark.png"/>
  <img src="https://raw.githubusercontent.com/david-engelmann/durer/main/docs/assets/four-rings-light.png" alt="Durer four-ring zero-trust architecture and edge rail" width="100%"/>
</picture>

| Ring | Component | Privileges &amp; Isolation |
| :--- | :--- | :--- |
| **Ring 0** | `durer-commitd`, `durer-sandbox`, `Challenge.lean` | Immutable supervisor (`UID 10000`). Owns Ed25519 keys, RFC-6962 `BLAKE3` Merkle ledger, and transactional `vLLM` `/pause` &rarr; load / rollback &rarr; `/resume`. |
| **Ring 1** | Statistical gate, retention, Lean `4.36.0` certificates | Networkless (`UID 10010`), read-only specs. Drift precheck runs before opening test slices; `LeanParanoid` / `MechEval` witness signers. |
| **Ring 2** | PyTorch trainer (`durer/train`) &amp; `vLLM` serving | `UID 10020/10021`. Cannot activate live weights without a Ring-0 `.receipt.sig`. |
| **Ring 3** | Micro-harness (`GSME` / `Self-HPO`) | Ephemeral (`UID 10030+`), `bwrap` + Landlock ABI &ge; 4 + allowlist `seccomp-bpf` (no `--best-effort`), or `kata-fc` on Kubernetes. |
| **Edge** | `durer/adapters/` (MCP Streamable HTTP / OpenAI proxy) | Loopback-only (`127.0.0.1`), strict `Origin` check, pinned `weight_version`. |

---

## Modular Open-Weight RSI Ecosystem

Every component works standalone and interoperates through frozen `v1.0` cryptographic schemas (verified by [`tests/test_sister_repo_interop.py`](tests/test_sister_repo_interop.py)):

| Repository | Version | Role | Frozen Wire Contract |
| :--- | :--- | :--- | :--- |
| [`hardground`](https://github.com/david-engelmann/hardground) | `v1.1.0` | Hardened evals: 8-world SQL vacuity filtering, bundled `rusqlite`, slice locking, e-values, DSSE receipts | `eval_cone_blake3`, `test_slices.json` |
| **`durer`** | `v1.0.0` | Four-ring gated compounding RL, Rust `durer-commitd` / `durer-sandbox`, Lean `4.36.0` measured-TV proofs ([live hub](https://durer.online/)) | `SafeMeasuredTVCommit`, `.receipt.sig` |
| [`schlieren`](https://github.com/david-engelmann/schlieren) | `v0.5.1` | Zero-copy weight diffs, factorized LoRA chain interference, TV vs. Pinsker HTML5 cards, `K-FAC` / `EAP-IG` ([live hub](https://schlieren.durer.online/)) | `DURER-MECH-EVAL-V1\0` |
| [`drypoint`](https://github.com/david-engelmann/drypoint) | `v0.3.1` | Standalone paranoid Lean 5-kernel attestor supporting `MultiRoundEnvelope` &amp; measured-TV proofs ([Drypoint Studio](https://drypoint.durer.online/)) | `durer-lean-paranoid-v1` |
| [`trialproof`](https://github.com/david-engelmann/trialproof) | `v0.1.0` (`suite-v1`) | Open-weight model malleability &amp; refinability benchmark ([live leaderboard](https://trialproof.dev/)), CN/US/EU 23-model 3-tier matrix, bit-exact `TPL-1` zero-contamination DSL | `trialproof-run-v1` |

---

## Install &amp; 60-Second Quickstart

Install `v1.0.0` directly from PyPI and crates.io (on macOS 14, Darwin `< 24`, `torch` is capped `< 2.15` due to an MPS crash in `2.15.0`):

```bash
# Python package + PyTorch training extras, and Rust Ring-0 daemons
pip install "durer[train]"
cargo install durer-commitd durer-sandbox

# 1. Size your paired test set before spending GPU time
python -m durer.train.power --p0 0.60 --n 500

# 2. Run the gated loop offline, then execute a smoke run
durer loop --config configs/loop_smoke.yaml --dry-run
durer loop --config configs/loop_smoke.yaml --resume

# 3. Verify a Lean measured-TV certificate & adapter digests offline
durer verify-certificate --metrics certificate_metrics.json --solution Solution.lean --adapter-dir ./adapter

# 4. Package a promoted adapter with vLLM Multi-LoRA & Ray Serve configs
durer package-adapter --adapter ./adapter --out ./serving_bundle

# Unattended Colab GPU queue (zero manual Drive upload)
CONFIG=configs/loop_text2sql_compound_hot.yaml bash scripts/colab/run_job.sh loop-compound
```

<details>
<summary><strong>Source install, Docker Compose, Kubernetes &amp; local verification commands</strong></summary>

```bash
# Source install (Python 3.12 + Rust Ring-0 workspace)
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev,train]"

# Optional Lean 4 REPL (PyPI `pantograph` is an unrelated canvas package)
pip install "pantograph @ git+https://github.com/lenianiva/PyPantograph@a098035e29f7910a627b8440145b51246ec38484"

# Four-ring Docker Compose / Kubernetes deployment
docker compose -f deploy/docker/docker-compose.yml up --build
kubectl apply -k deploy/k8s/

# Full local verification (Rust Ring-0 workspace + Python E2E)
cargo test --workspace --locked
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo deny check advisories bans licenses sources
pytest -v -rs
```

</details>

---

## Honest Verification Status

<details open>
<summary><strong>What has run on real GPU / CI hardware vs. mocks and wire formats</strong></summary>

| Capability | Verified State |
| :--- | :--- |
| GRPO &amp; `rft` with KL anchor, LoRA `r=8`, TinyLoRA (26 B), `MuonOGD`, AZR, crash-safe loop | **Run on GPU** (L4 / A100; sleep trigger checked, never fired) |
| Paired gate (`z >= 2` / e-value), exact McNemar &amp; sign-test retention, TV caps, 8-DB SQL grader | **Run on GPU** (`text2sql_heldout`) |
| 15 Lean `4.36.0` modules (`Challenge`, `MultiRoundEnvelope`, `SafeMeasuredTVCommit`, zero `sorry`) | **Checked in CI** (`lean4_official`, `lean4lean`, `con-ron`, `nanoda_bin`) |
| Per-adapter `Solution.lean` certificates | Certify *measured* metrics &amp; digests under caps (not arbitrary future inputs); 6 archived `v1` certs compile in CI |
| `durer-commitd` dual-signature Merkle ledger &amp; live `vLLM` hot-swap | **Verified live on GPU** (`vllm 0.35.0` on NVIDIA L4, **`809 ms`** `/pause?mode=keep` → LoRA load → `/resume`, `durer_06b_r3` served, `status: verified`; 1,000 fault-injected cycles) |
| `durer-sandbox` Landlock / `seccomp-bpf` confinement (`PR-003`) | **Verified live in CI** on Linux `7.0.0` (`landlock_abi=8`, `EACCES` canary, `seccomp-bpf`, `--best-effort` exit `2`); `kata-fc` cluster pending |
| `SFT` on GPU (`v2-tpl1-sft`) | **Run on GPU** (L4: `10.80% → 100.00%` in `91.8 s`, `446/0`, `KL = 1.5475` RLVR-vetoed) |
| `verl` sparse-delta sync, SPIFFE policy, PVG live adversary, DAPO on GPU | **Interface / CPU / wire format only** |
| `Qwen3-8B` and larger models (`7B–26B`) | **`Qwen/Qwen3-8B`** (`23.0% → 100.0%`, `2,079.8* pts/TV`, KL veto), **`google/gemma-4-12B-it`** (`1,448.9*`, KL veto), **`Ministral-3-8B-Instruct-2512`** (`0.0% → 100.0%`, `1,399.8*`, `TV=0.0714 > 0.068` veto), **`Apertus-8B-Instruct-2509`** (`52.6% → 88.0%`, `TV=0.0390`, promoted), `gemma-4-12B` (`KL=0.4640` & `TV=0.1087`), `Qwen3.5-9B`/`-Base` (`TV > 0.068`), `granite-4.2-8b`, `Olmo-3-1025-7B`, `gpt-oss-20b`*, &amp; `Inkling-2-Mini`* (`26.4B`, *pre-Harmony/pre-Inkling `tpl1-v1` grader, pending re-run*) **run on A100-80GB** (`23/23` done, `fail=0`); `Qwen3-8B` also evaluated on `text2sql` (`67.35%` dev, `66.70%` sealed test) |

</details>

## Documentation &amp; License

- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) &middot; [`docs/ABI_V1.md`](docs/ABI_V1.md) &middot; [`docs/ROADMAP.md`](docs/ROADMAP.md) &middot; [`docs/specs/`](docs/specs/README.md) (`PRD`, `SDD`, `TSD`, `BDD`, `ADR-0001..0011`)
- [`docs/fleet/TRAINING_RESULTS.md`](docs/fleet/TRAINING_RESULTS.md) &middot; [`docs/fleet/COLAB_RUNBOOK.md`](docs/fleet/COLAB_RUNBOOK.md) &middot; [`docs/fleet/JEV_CALIBRATION.md`](docs/fleet/JEV_CALIBRATION.md) &middot; [`docs/fleet/TASK_ONBOARDING.md`](docs/fleet/TASK_ONBOARDING.md)
- [`docs/assets/README.md`](docs/assets/README.md) (regenerate every asset via `python3 scripts/generate_assets.py`) &middot; [`SECURITY.md`](SECURITY.md) &middot; [`CHANGELOG.md`](CHANGELOG.md)

Zero dependency on external IDE assistants (`.agents/`, `.claude/`, `.opencode/`, `.pi/`, `GEMINI.md`, `AGENTS.md`, `CLAUDE.md`, `GROK.md` are banned and CI-scanned). Named after Albrecht Durer. Licensed under **MIT** ([`LICENSE`](LICENSE)).
