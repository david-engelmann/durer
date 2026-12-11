# Grokbot Brief: Dürer Dev & Training Environment Setup

You are setting up the local development and training environment for the Dürer repo
(`/Users/david/personal/rsi-tinker`, GitHub `david-engelmann/durer`). This is ENVIRONMENT WORK ONLY.
Another agent will write the actual training code afterwards. Work through the phases in order,
verify each one, and finish by writing the report described in Phase 6.

## Hard rules (violating any of these is a failure)
1. Do NOT create `AGENTS.md`, `AGENT.md`, `CLAUDE.md`, `GEMINI.md`, `GROK.md`, `.agents/`, `.claude/`,
   `.grok/`, `.opencode/`, or `.pi/` anywhere in the repo. A test enforces this.
2. Do NOT edit anything under `durer/`, `tests/`, `daemon/`, `docs/specs/`, `formal_lean/`, `deploy/`,
   `.github/`, `Cargo.toml`, or `Cargo.lock`. Allowed edits: `pyproject.toml` (optional-dependency
   extras only), `.gitignore`, `Makefile` (new targets only), and new files under `scripts/devenv/`
   and `docs/fleet/`.
3. Do NOT run `git commit`, `git push`, `git tag`, `cargo publish`, or any `sudo`.
4. Disk is nearly full (~68 GiB free). Keep total new downloads <= 10 GB. NEVER delete or move
   anything in `~/.lmstudio`, `~/.cache`, or elsewhere. Do not download new LM Studio models.
5. Put the Python env in `/Users/david/personal/rsi-tinker/.venv` (Python 3.12, created with `uv`).
   Do not touch the global pyenv Python.
6. If a step fails after 2 honest attempts, record the exact error in the report and move on.
   Do not invent workarounds that modify Dürer code.

## Phase 1: Python training env
- `uv venv --python 3.12 .venv` in the repo root.
- In `pyproject.toml` `[project.optional-dependencies]`, ADD (do not change existing extras):
  - `train = ["torch>=2.5", "transformers>=4.51", "accelerate>=1.0", "peft>=0.13", "datasets>=3.0", "safetensors>=0.4", "trl>=0.12", "openai>=1.50"]`
  - `mlx = ["mlx>=0.20", "mlx-lm>=0.20"]`
- `uv pip install --python .venv/bin/python -e ".[dev,train,mlx]"`
- Verify: `.venv/bin/python -c "import torch; print(torch.__version__, torch.backends.mps.is_available())"`
  must print `True` for MPS.
- Verify the existing suite still passes in the new venv: `.venv/bin/python -m pytest -q` (expect 28 passed).
- Add `.venv/`, `models/`, `data/`, and `runs/` to `.gitignore` if missing.

## Phase 2: Trainable model download and smoke test (torch + MPS)
- Download `Qwen/Qwen3-0.6B` with `huggingface_hub.snapshot_download` into the default HF cache.
  Also download `Qwen/Qwen3-1.7B`.
- Write `scripts/devenv/smoke_torch_train.py` (argparse `--model`, default `Qwen/Qwen3-0.6B`) that on MPS in bfloat16:
  1. loads tokenizer and model, prints parameter count and dtype/device;
  2. generates up to 64 tokens for a chat-templated GSM8K-style question (pass `enable_thinking=False`
     to `apply_chat_template` if supported) and prints the text;
  3. computes per-token log-probs of a fixed answer string;
  4. attaches a PEFT LoRA (r=8 on `q_proj`,`v_proj`), runs 3 optimizer steps of supervised loss
     on one example, prints loss each step (it must decrease), and prints peak MPS memory
     (`torch.mps.driver_allocated_memory()`), wall time per step, and trainable param count;
  5. saves the adapter to `runs/smoke_lora/` and reloads it, asserting identical logits on one input.
  Exit non-zero on any failure.
- Run it for both 0.6B and 1.7B and record all printed numbers.

## Phase 3: Dataset
- Download `openai/gsm8k` (`main`) with `datasets`. Write `scripts/devenv/check_gsm8k.py` that prints
  split sizes and one example, and implements `extract_final_answer(text) -> str | None` (the number
  after `####` for references; the last number in a model completion). Run it.

## Phase 4: LM Studio inference server
- Use `~/.lmstudio/bin/lms`. Run `lms ls` and `lms ps` and record the output.
- Start the server: `lms server start` (port 1234). Load `lmstudio-community/Qwen3.8-27B-MLX-4bit`
  with `lms load` (use the identifier exactly as `lms ls` shows it). If loading fails or takes
  > 5 minutes, fall back to `mlx-community/gemma-3-4b-it-qat-4bit`.
- Write `scripts/devenv/check_lmstudio.py` (uses the `openai` package with
  `base_url=http://127.0.0.1:1234/v1`, `api_key="lm-studio"`) that lists models and sends one
  judge-style prompt ("Score this answer 1-5 and explain: Q: 2+2? A: 4") and prints the response,
  latency, and tokens/sec if available. Run it.
- Leave the model loaded and the server running at the end.

## Phase 5: Optional, time-boxed to 20 minutes: Lean toolchain
- If `elan` is missing, install it with the official script (`curl https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh -sSf | sh -s -- -y --default-toolchain none`).
- Read `formal_lean/lakefile.toml` and report which dependencies it pins, and whether each one
  exists upstream (check with `git ls-remote <url>`). Do NOT run `lake build`, do NOT fetch Mathlib,
  and do NOT edit the lakefile. Just report.

## Phase 6: Deliverables
- Add a `Makefile` target `devenv-check` that runs the three `scripts/devenv/*.py` checks with `.venv/bin/python`.
- Write `docs/fleet/DEVENV_REPORT.md` containing: exact versions (python, torch, transformers, peft,
  trl, datasets, mlx, mlx-lm), MPS availability, model cache paths and sizes, every smoke-test number
  from Phase 2 (loss per step, peak memory, s/step for 0.6B and 1.7B), GSM8K split sizes, the LM Studio
  model actually loaded with its identifier, judge latency and response, Lean findings, disk free
  before and after (`df -h ~`), every failure with its exact error text, and a list of every file you
  created or modified.
- Final message: a 10-line summary pointing to `docs/fleet/DEVENV_REPORT.md`.
