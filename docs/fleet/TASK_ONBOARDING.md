# Team Task Onboarding Guide (Decision D1)

This guide defines what David's team needs to supply to onboard 1 to 3 internal tasks into Dürer's training, evaluation, and promotion-gate pipeline (`durer/tasks/`).

## 1. Required Inputs Per Team Task

For each target task, provide:

1. **Task Identifier & License / Data Classification**
   - Short kebab-case name (for example `sql-fix` or `pr-triage`).
   - Explicit confirmation of whether prompts and ground-truth labels may be processed on:
     - **Option A**: Local hardware / private GPU only (never uploaded to Google Colab, Hugging Face, or external APIs), OR
     - **Option B**: Colab GPU (only anonymized or cleared non-sensitive datasets).
2. **Local JSONL Dataset Files**
   - `data/<task>/train.jsonl`: used to carve `train`, `dev` (checkpoint selection), and `anchor` (KL measurement).
   - `data/<task>/test.jsonl`: sealed held-out evaluation split touched **only** when dev improves and the promotion gate runs.
   - Canonical fields per JSONL line:
     ```json
     {"question": "<exact user task prompt>", "answer": "<reference output or expected tag>", "meta": {"id": "..."}}
     ```
3. **Sample Size Targets (`python -m durer.train.power`)**
   - Run `.venv/bin/python -m durer.train.power --p0 <baseline_acc> --n <test_count>` before committing a split.
   - To detect a `+3.0` percentage-point improvement at 80% power (`z >= 2.0`, 1.5% discordant regression rate), target **at least 1,000 test examples** (`MDE ~ 3.0 pts` requires ~1,100 paired items at `p0=0.60`; 500 items only resolves ~`4.2–4.5 pts` reliably).
   - Reserve **32 anchor items** from `train` (never from `test`) and **100–500 dev items** from `train`.

## 2. Automatic Verifier vs. Judge Backend

- **Preferred (Determinism + RLVR)**: Supply a pure Python verifier `verify(example, completion) -> bool` using regex, AST/JSON schema validation, unit-test execution, or SQL result checks. Wire it with `JsonlTask` or subclass/implement `Task` in `durer/tasks/<your_task>.py` and call `register_task(...)`.
- **Open-Ended Rubrics (Model Judge)**: If no deterministic programmatic verifier exists, route scoring through Dürer's `durer.meta_eval.meta_rewarding` Battle-Matrix interface rather than ad-hoc prompts.
  - Note on local judge: LM Studio (`http://127.0.0.1:1234/v1`, `qwen/qwen3.8-27b`) is the configured local option when started (`lms server start --port 1234`, currently OFF by default). Any `</think>` reasoning prefix must be stripped before parsing judge verdicts (handled automatically if `extract_completion_answer` / judge parser strips up to `</think>`).

## 3. Verification Checklist Before Training

1. Add the task plugin and register it in `durer/tasks/__init__.py`.
2. Add unit tests verifying split disjointness (`train`, `dev`, `anchor`, `test`) and edge cases in `reward()` and `is_correct()`.
3. Run a small smoke eval (`--task <name> --split dev --limit 20`) on the base model to confirm prompt rendering, `max_new_tokens` budget, and baseline accuracy before running GRPO or LoRA.
