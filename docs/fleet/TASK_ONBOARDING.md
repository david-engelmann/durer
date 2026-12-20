# Adding your own task

Durer trains on any task where a program can say whether an answer is right. This guide covers what a task needs: data in JSONL, a verifier, and a test set large enough for the gate to see the gain you are after. The built-in tasks in [`durer/tasks/`](../../durer/tasks/) (`gsm8k`, `text2sql`, `text2sql_heldout`, `code_pytest`, `arithmetic`) are working examples.

## 1. What to supply

1. **A name and a data decision.**
   - A short `snake_case` name, such as `sql_fix` or `pr_triage`.
   - Where the prompts and reference answers may be processed. Either on your own hardware only (never uploaded to Colab, the Hugging Face Hub or an external API), or on a hosted GPU such as Colab, which suits public or cleared data.
2. **Two JSONL files.**
   - `data/<task>/train.jsonl`: Durer carves `train`, `dev` (checkpoint choice) and `anchor` (drift measurement) out of it.
   - `data/<task>/test.jsonl`: the held-out rows. The loop reads them only when a candidate has already improved on dev, and each promotion reads a fresh slice.
   - One example per line:

     ```json
     {"question": "<the exact prompt>", "answer": "<the reference output>", "meta": {"id": "..."}}
     ```

     `JsonlTask` reads `question` and `answer` by default; `prompt_key` and `answer_key` change that.
3. **Enough test rows.** Check before you split:

   ```bash
   .venv/bin/python -m durer.train.power --p0 <base accuracy> --n <test rows>
   ```

   At a base accuracy of 60%, 500 paired rows detect a gain of about +3.1 points with 80% power under the gate's `z >= 2`, and a +2-point gain needs about 1,000. These figures assume the default 1.5% regression rate; if you know how often base and candidate disagree, pass it with `--discordant-rate`. Plan for more test rows than one read needs: every promotion reads its own slice, so three compounded rounds need three slices.
   - `anchor` takes 32 rows of `train` by default and `dev` takes 100 (`anchor_size`, `dev_size`). Neither ever comes from `test`. A larger dev set (the `text2sql` campaigns used 2,000 rows) makes checkpoint choice less noisy.

## 2. The verifier

Write a function `verify(example, completion) -> bool` that checks the answer with code: a regex, an AST or JSON-schema check, a unit-test run, or an executed SQL query compared against the reference result. Then either:

- wrap it in `JsonlTask(name=..., train_path=..., test_path=..., verifier=verify)`, or
- implement the `Task` protocol in `durer/tasks/<your_task>.py` for custom prompts or partial rewards,

and call `register_task(...)` in [`durer/tasks/__init__.py`](../../durer/tasks/__init__.py). `durer init-task --name <name> --out runs/<name>` scaffolds a starter dataset and loop config.

Durer's promotion decision always rests on a programmatic verifier. A model judge, such as Jev ([`JEV_CALIBRATION.md`](JEV_CALIBRATION.md)), can audit reference answers or screen generated data, but it never decides a promotion, because the policy being trained can learn to steer any judge.

## 3. Checks before the first training run

1. **Unit tests.** Cover the verifier's edge cases (`is_correct()` and `reward()`), and check that `train`, `dev`, `anchor` and `test` are disjoint.
2. **The vacuity probe.** A verifier that accepts an answer written without reading the question hands RL a free reward and the gate a free "gain"; 27% of the original `text2sql` rows had that flaw. Turn the probe on in the loop config, and add task-specific wrong answers through a `vacuity_probes` attribute on the task:

   ```yaml
   vacuity_probe:
     enabled: true
     examples: 200
   ```

   The loop then stops before training if the verifier accepts empty answers, refusals, constant guesses or another row's reference answer ([`durer/tasks/vacuity.py`](../../durer/tasks/vacuity.py)).
3. **A smoke eval** of the base model on a few dev rows, to check prompt rendering, the `max_new_tokens` budget and the baseline accuracy:

   ```bash
   .venv/bin/python -m durer.train.eval_gsm8k --task <name> --split dev --limit 20 --out runs/eval/<name>-smoke
   ```

4. **A loop dry run** with your config: `durer loop --config <config>.yaml --dry-run`. Then run the loop on a GPU host ([`COLAB_RUNBOOK.md`](COLAB_RUNBOOK.md)).
