# Durer Dev and Training Environment Report

Run: 2026-12-11, 10:04 to 10:16 EST, by Grokbot Durer, following docs/fleet/DEVENV_SETUP_BRIEF.md.
Host: Apple M3 Max, 128 GB unified memory, macOS 14.6 (23G80).

## Summary
- Phases 1 to 6 done. Torch + MPS LoRA training works for Qwen3-0.6B and Qwen3-1.7B, GSM8K is cached,
  LM Studio is serving qwen/qwen3.8-27b on port 1234, elan is installed, Lean deps all exist upstream.
- Two failures, details in "Failures": (1) torch 2.15.0 (what `torch>=2.5` resolves to) crashes on MPS
  on macOS 14, so the venv is pinned to torch 2.7.1; (2) `pytest -q` gives 27 passed, 1 failed, because
  pip packages inside the in-repo `.venv` ship `.agents/` folders that the forbidden-path test finds.

## Versions (.venv, created with `uv venv --python 3.12 .venv`)
| package | version |
|---|---|
| python | 3.12.7 (pyenv build, used by uv; global pyenv untouched) |
| torch | 2.7.1 (downgraded from 2.15.0, see Failures) |
| transformers | 5.27.0 |
| peft | 0.22.0 |
| trl | 1.20.0 |
| datasets | 5.2.0 |
| mlx | 0.32.5 (checked: `mx.default_device()` = Device(gpu, 0)) |
| mlx-lm | 0.32.2 |
| accelerate | 1.16.0 |
| safetensors | 0.8.0 |
| openai | 3.66.0 |
| huggingface_hub | 2.7.0 |
| pytest | 9.2.0 |
| uv | 0.10.9 |

MPS: `torch.backends.mps.is_available()` = True (on both torch 2.15.0 and 2.7.1).

To rebuild the venv on this Mac:
`uv pip install --python .venv/bin/python -e ".[dev,train,mlx]" -c scripts/devenv/constraints-macos14.txt`

## Phase 1: test suite in the new venv
`.venv/bin/python -m pytest -q` gives `1 failed, 27 passed`. The one failure is
`tests/test_spec_traceability.py::test_zero_external_ide_files_in_repo` (see Failures). The other 27 pass.

## Model cache (default HF cache, ~/.cache/huggingface/hub)
| model | snapshot path | size |
|---|---|---|
| Qwen/Qwen3-0.6B | ~/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca | 1.4 GB |
| Qwen/Qwen3-1.7B | ~/.cache/huggingface/hub/models--Qwen--Qwen3-1.7B/snapshots/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e | 3.8 GB |
| openai/gsm8k (main) | ~/.cache/huggingface/datasets/openai___gsm8k | 4.5 MB |

Download times: 0.6B 22.6 s, 1.7B 53.1 s (unauthenticated HF requests, no token used).

## Phase 2: smoke test numbers (scripts/devenv/smoke_torch_train.py, MPS, bfloat16)
LoRA r=8, alpha=16, targets q_proj and v_proj, AdamW lr 1e-3, 3 steps on one GSM8K example (prompt
tokens masked). "mem" is `torch.mps.driver_allocated_memory()`. Numbers are from warm runs (models
already cached); the first cold 0.6B run had step 1 at 4.937 s, the same losses, and generation at 3.7 tok/s
while LM Studio was loading.

| metric | Qwen3-0.6B | Qwen3-1.7B |
|---|---|---|
| parameters | 596,049,920 | 1,720,574,976 |
| dtype / device | torch.bfloat16 / mps:0 | torch.bfloat16 / mps:0 |
| load time | 1.02 s | 6.78 s |
| generate 64 tokens | 5.00 s (12.8 tok/s) | 7.38 s (8.7 tok/s) |
| answer log-prob (37 tokens) sum / mean | -84.5216 / -2.2844 | -181.5884 / -4.9078 |
| trainable params (LoRA) | 1,146,880 (0.1924%) | 1,605,632 (0.0933%) |
| loss step 1 / 2 / 3 | 2.2844 / 0.8961 / 0.3323 | 4.9078 / 2.4316 / 1.0843 |
| s/step step 1 / 2 / 3 | 0.462 / 0.242 / 0.280 | 1.031 / 0.475 / 0.526 |
| peak MPS driver mem | 2.81 GB | 4.48 GB |
| adapter saved to | runs/smoke_lora/Qwen3-0.6B | runs/smoke_lora/Qwen3-1.7B |
| reload logits identical | True (max abs diff 0.0) | True (max abs diff 0.0) |
| result | SMOKE_OK | SMOKE_OK |

Generated text, 0.6B (generation stops at 64 tokens): "Natalia sold **48 clips** in April. In **May**, she sold
**half as many** as in April, so: 1/2 x 48 = 24 ... Now, to find the total number of clips sold in April and May".
1.7B output is close to that. `enable_thinking=False` was accepted by the Qwen3 chat template.

Note: the answer string scored is GSM8K-reference style ("In May she sold 48 / 2 = 24 clips ... #### 72"), not the
models' own markdown style. That is why its log-probs are low, and why 1.7B is less likely to produce it than 0.6B.
The script prints the per-token values.

Each output dir is a subfolder of `runs/smoke_lora/` so the 1.7B run does not overwrite the 0.6B adapter.
`--out` changes the location.

## Phase 3: GSM8K (scripts/devenv/check_gsm8k.py)
- Splits: train 7473, test 1319.
- Example (train[0]): "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May.
  How many clips did Natalia sell altogether in April and May?" Reference ends "#### 72", extracted "72".
- `extract_final_answer(text) -> str | None` returns the number after `####` if present, otherwise the last number in
  the text. It strips commas and `$` and normalizes "18.50" to "18.5". It returns None when there is no number.
  Built-in self-tests pass, and all 1319 test references extract. Output: GSM8K_OK.

## Phase 4: LM Studio
- `lms` is ~/.lmstudio/bin/lms. Every command prints a harmless protocol warning
  (`Received invalid result for rpc, endpointName = lmLinkStatus ... Zod error`).
  The first `lms ls` hung for more than 2 minutes while the LM Studio service was waking up. A retry worked.
- `lms ls` (before): 20 models, 543.39 GB. LLMs: google/gemma-3-4b, google/gemma-4-26b-a4b, google/gemma-4-26b-a4b-qat,
  google/gemma-4-31b, google/gemma-4-e4b, ibm/granite-4.1-30b, liquid/lfm2-24b-a2b, meta/muse-glimmer,
  minimax/minimax-m2.7, nvidia/nemotron-3-nano-omni, nvidia/nemotron-3-super, poolside/laguna-s-2.1, prism-ml/bonsai-27b,
  qwen/qwen3.5-35b-a3b, qwen/qwen3.6-27b, qwen/qwen3.6-35b-a3b, qwen/qwen3.8-27b, ternary-bonsai-2-27b-mlx,
  zai-org_glm-4.6v-flash. Embedding: text-embedding-nomic-embed-text-v1.5.
- `lms ps` (before): "No models are currently loaded." Server status (before): "The server is not running."
- The brief's name `lmstudio-community/Qwen3.8-27B-MLX-4bit` appears in `lms ls` as **qwen/qwen3.8-27b**
  (variant qwen/qwen3.8-27b@4bit, safetensors/MLX, arch qwen3_5, 16.08 GB). The REST API reports type vlm.
- `lms server start --port 1234`, then `lms load qwen/qwen3.8-27b -y`: "Model loaded successfully in 23.98s. (16.08 GB)".
  API identifier: `qwen/qwen3.8-27b`. The gemma-3-4b fallback was not needed. No models were downloaded.
- Final state (left running): server on port 1234; `lms ps` shows `qwen/qwen3.8-27b  IDLE  16.08 GB  context 262144`.
- scripts/devenv/check_lmstudio.py: `/v1/models` lists every downloaded model, not only loaded ones. So the script
  picks a model the LM Studio REST API (`/api/v0/models`) reports as `state == loaded`, to avoid a JIT load.
  `--model` overrides this.
- Judge run (temperature 0, max_tokens 512), prompt "Score this answer 1-5 and explain: Q: 2+2? A: 4":
  - latency 23.59 s on the first call, then 19.64 s and 18.38 s; 73 prompt tokens, 145 completion tokens,
    6.1 to 7.4 tok/s end to end. The server returned no per-request stats.
  - Response (as returned):
    "We need to respond to user: "Score this answer 1-5 and explain: Q: 2+2? A: 4". Need produce final. ... Score 5? ...
    Ensure final concise. </think> Score: 5/5 Explanation: The answer "4" is correct, direct, and fully addresses the
    question "2+2?" with no unnecessary information."
  - Observation: the model's reasoning comes back inside `content` with a closing `</think>` and no opening tag.
    No `reasoning_content` field is returned. A judge harness must strip everything up to `</think>`, or turn on
    LM Studio's reasoning-section parsing for this model.
  - Throughput is low for a 27B 4-bit MLX model on an M3 Max. Other GPU jobs were running on the Mac during
    the test, so this is not a clean benchmark.

## Phase 5: Lean (time-boxed, under 5 minutes)
- elan was missing. Installed it with the official script plus `--no-modify-path`, so no shell profile was
  edited: `elan 4.5.0 (36ddaff58 2026-11-30)` in ~/.elan (5.7 MB). Default toolchain: none. No Lean toolchain,
  Mathlib, or `lake build` was fetched or run. ~/.elan/bin is not on PATH; call it by full path or add it yourself.
- formal_lean/lakefile.toml (not edited) pins:

| dependency | url | rev | exists upstream (`git ls-remote`) |
|---|---|---|---|
| mathlib | https://github.com/leanprover-community/mathlib4.git | v4.36.0 (tag) | yes, refs/tags/v4.36.0 = fc4f59e577feb1a4956671bc04ac18aaaf8cd842 |
| TorchLean | https://github.com/lean-dojo/TorchLean.git | main (branch, unpinned) | yes, refs/heads/main = 41562cf021e8419ecc57f18065d2d4485a5444a6 |
| FloatLib | https://github.com/lean-dojo/FloatLib.git | main (branch, unpinned) | yes, refs/heads/main = 6fe207c9044861df3647d27fcdc5c42ef455ccd4 |
| LeanCert | https://github.com/alerad/leancert.git | main (branch, unpinned) | yes, refs/heads/main = fe6aa4903b16e9b27209deac8a64302abd62e030 |
| SymLean | https://github.com/lean-dojo/SymLean.git | main (branch, unpinned) | yes, refs/heads/main = 27d1ee4cf3ecfca6255ab19679a7850be10caa10 |
| (Lean itself) | leanVersion = "leanprover/lean4:v4.36.0" | v4.36.0 | yes, leanprover/lean4 refs/tags/v4.36.0 = 611c117bfaf7b7ae1cfcf246ce6fba31e8f509e9 |

- Findings for the Lean owner (report only):
  (a) formal_lean/ has no `lean-toolchain` file and no `lake-manifest.json`. elan picks the toolchain from
  `lean-toolchain`, and `leanVersion` is not a standard Lake lakefile key, so elan will not pick v4.36.0 by itself.
  (b) Four of the five deps track `main`, so builds are not reproducible until a manifest pins them.
  (c) Whether TorchLean, FloatLib, LeanCert, and SymLean `main` build against Lean/Mathlib v4.36.0 was not
  checked, because building was out of scope.

## Phase 6: Makefile
New target `devenv-check` (with `VENV_PY ?= .venv/bin/python`) runs check_gsm8k.py, check_lmstudio.py, and
smoke_torch_train.py. Verified with `make devenv-check`: GSM8K_OK, LMSTUDIO_OK, SMOKE_OK. The LM Studio check
needs the server running with a model loaded.

## Disk
- Before: `df -h ~` gave 63Gi available (97%) at 10:04 EST, then 62Gi at the start of Phase 1.
- After: `df -h ~` gave 96Gi available (95%) at 10:14 EST. Other processes on the Mac freed space during the run,
  so the df delta does not measure this run's usage.
- Added by this run (measured): HF models 5.2 GB (1.4 + 3.8), GSM8K 4.5 MB, .venv 1.0 GB, runs/ 11 MB,
  ~/.elan 5.7 MB, plus uv wheel cache entries (two torch wheels, est. under 0.5 GB). About 6.3 to 6.8 GB total,
  under the 10 GB cap. Nothing was deleted or moved. ~/.lmstudio was not modified except by starting the server
  and loading the existing model.

## Failures (exact errors)
1. **torch 2.15.0 MPS crash on macOS 14.6.** `uv pip install -e ".[dev,train,mlx]"` resolved `torch>=2.5` to
   torch 2.15.0. The smoke test aborted twice in the first forward pass (`_mps_linear`), before generation:
   ```
   *** Terminating app due to uncaught exception 'NSInvalidArgumentException', reason: '-[MPSNDArray arrayViewWithShape:strides:]: unrecognized selector sent to instance 0x13e695ab0'
   ...
   5   libtorch_cpu.dylib  at::native::mps::getStridedMPSNDArray(at::TensorBase const&, MPSNDArray*) + 924
   7   libtorch_cpu.dylib  at::native::_mps_linear_nograph(...)
   libc++abi: terminating due to uncaught exception of type NSException
   ```
   `arrayViewWithShape:strides:` is a macOS 15 only MPS API (pytorch PR #128393). torch 2.15.0 calls it on macOS 14.
   Fix (environment only, no Durer code changed): `uv pip install --python .venv/bin/python "torch==2.7.1"`.
   After that, every Phase 2 check passed. Recorded in `scripts/devenv/constraints-macos14.txt`. A plain
   `uv pip install -e ".[train]"` without that constraint brings 2.15.0 back on this Mac. The fix is either
   to upgrade the Mac to macOS 15+ or to always pass the constraints file.
2. **pytest: 1 failed, 27 passed (brief expected 28 passed).** It failed twice, the same way each time:
   ```
   FAILED tests/test_spec_traceability.py::test_zero_external_ide_files_in_repo
   AssertionError: Forbidden external IDE path(s) found: [PosixPath('/Users/david/personal/rsi-tinker/.venv/lib/python3.12/site-packages/typer/.agents'), PosixPath('/Users/david/personal/rsi-tinker/.venv/lib/python3.12/site-packages/fastapi/.agents')]
   ```
   Cause: fastapi 0.167.0 and typer 0.29.3 wheels ship a `.agents/skills/` folder. The test does
   `REPO_ROOT.rglob(".agents")`, which goes into the in-repo `.venv` the brief requires. Those folders are
   not tracked by git (`.venv/` is gitignored) and this run did not create them on purpose. Per the rules I
   did not delete them or edit the test. Someone has to decide between: (a) the test skipping `.venv`
   (a tests/ change by the owner), (b) moving the venv outside the repo, or (c) pinning older fastapi/typer.
3. `lms ls` hung for more than 2 minutes on the first call ("Waking up LM Studio service..." followed by the
   lmLinkStatus Zod warning). I killed my own process and the retry finished. Not a blocker.

## Files created or modified
Modified (repo, all within allowed scope):
- `pyproject.toml`: added the `train` and `mlx` optional-dependency extras exactly as the brief specifies. Existing extras unchanged.
- `.gitignore`: added `models/`, `data/`, `runs/` (`.venv/` was already present).
- `Makefile`: appended the `VENV_PY` variable and the `devenv-check` target. Existing targets unchanged.

Created (repo):
- `scripts/devenv/smoke_torch_train.py`
- `scripts/devenv/check_gsm8k.py`
- `scripts/devenv/check_lmstudio.py`
- `scripts/devenv/constraints-macos14.txt`
- `docs/fleet/DEVENV_REPORT.md` (this file)
- `.venv/` (gitignored), `runs/smoke_lora/Qwen3-0.6B/`, `runs/smoke_lora/Qwen3-1.7B/` (gitignored)

Created outside the repo:
- `~/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B`, `models--Qwen--Qwen3-1.7B`, `datasets--openai--gsm8k`,
  `~/.cache/huggingface/datasets/openai___gsm8k` (new entries only, nothing existing touched)
- `~/.elan/` (elan 4.5.0, no toolchain)
- Scratch logs in /tmp: durer_uv_install.log, durer_hf_dl.log, durer_smoke_*.log, durer_lms_*.log, durer_elan.log
- uv cache entries (wheels) in uv's default cache

Not done, by rule: no git commit, push, or tag; no sudo; no edits under durer/, tests/, daemon/, docs/specs/,
formal_lean/, deploy/, .github/, Cargo.*; no forbidden agent files created by me; no new LM Studio models;
no .env read; no secrets written.
