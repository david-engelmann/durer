# Colab runbook: compounding run and experiment arms

How Durer's GPU work runs on Colab: unattended queues of jobs, each with decision rules written down before it ran. Whoever runs a queue, a person or an agent, follows the same rules. Four queues have been built; the results of the first three are in [`TRAINING_RESULTS.md`](TRAINING_RESULTS.md) §9 to §11. Run the steps in order, and stop where a step says to stop.

## Rules

1. Results go to Drive. A queue never commits, pushes or publishes anything (the Hugging Face Hub included), never uses the `gcloud` CLI and never starts paid cloud resources.
2. Do not change a config after seeing its results. The files in `configs/experiments/` are the pre-registration. A new idea gets a new file and a new `run_id`.
3. Iterate on dev only. A test slice is read once, through `loop-compound` or `confirm`. Never edit or delete `test_slices.json`. Since 2026-12-19 every slice of `text2sql_heldout` has been read; the 2,330 rows left are sealed as a final exam (ROADMAP PR-079), and no queue reads them.
4. Report failures and negative results as they are. They go in the results document too.
5. No live Jev (TypeSafe) calls. Nothing here needs an API key: the reference audit is a file in the repo.

**Terms.** An *arm* is one experimental config in `configs/experiments/`, compared on dev against the *control*, the incumbent recipe. A *soup* averages the adapters of several seeds. *Rescue* trains on the reference answer for prompts where every sampled attempt failed. *Voting* samples several queries and keeps the answer most of them return. A *slice* is a block of test rows that can be read once.

## Short version: one unattended run

[`scripts/colab/durer_campaign.ipynb`](../../scripts/colab/durer_campaign.ipynb) runs the current queue by itself. Open it directly in Colab from GitHub — no manual Drive upload needed:

```text
https://colab.research.google.com/github/david-engelmann/durer/blob/main/scripts/colab/durer_campaign.ipynb
```

1. Select an **L4** GPU (`Runtime > Change runtime type > L4`) and choose **Runtime > Run all**. Allow access to Drive. The first cell downloads the latest `main` tarball directly from GitHub (`https://github.com/david-engelmann/durer/archive/refs/heads/main.tar.gz`) into `/content/durer`.
2. Wait for `PREFLIGHT_OK`. Then leave it alone and keep the tab open.
3. After a disconnect, choose **Run all** again. Finished steps are skipped.

*(Fallback for uncommitted local edits only: build `runs/durer-colab.tar.gz` below, upload it to `MyDrive/`, and set `USE_DRIVE_BUNDLE=1` in the notebook environment:)*

```bash
git ls-files -co --exclude-standard | grep -v '\.DS_Store$' | grep -v '\.zip$' \
  | COPYFILE_DISABLE=1 tar --no-xattrs -czf runs/durer-colab.tar.gz -T -
```

Progress is in `durer-runs/<queue>/STATUS.txt`, with one log per step next to it. A failed step does not stop the others. To retry one, choose **Run all** again. To repeat a finished step, delete its `.done` file. A queue reads test rows only where its section says so. The first queue (`campaign`) skips `teacher` and `ladder_8b` on an L4; run them on an A100.

### Fourth queue: scale to 1.7B and break saturation (current notebook)

The notebook runs `run_job.sh campaign-scale` ([`scripts/colab/campaign_scale.sh`](../../scripts/colab/campaign_scale.sh)). It needs the third campaign's folders on Drive (the hot compounding run, `exp_ladder_1_7b_x32`, `retention/base`). It reads **no test rows**: the held-out pool is spent. Roughly 9 to 12 hours on an L4 (an estimate; the third queue's 9-hour estimate ran 12.5 hours). Progress: `durer-runs/campaign-scale/STATUS.txt`. Most important first, so a queue cut short keeps what matters:

1. **8-vote** dev eval of the three-round adapter (seed 0; single sample `0.5795`): `eval-dev/compound_hot-s0-vote8`.
2. **`1.7B` at the hot schedule** (`ladder_1_7b_hot`): the `1.7B` retention base, the arm, its comparison with `exp_ladder_1_7b_x32` (`comparison.json`) and with its start (`vs_start_s*.json`), retention against the `1.7B` base, and TV.
3. **A fourth round** from the compounding run's seed 0 adapter: plain (`r4_hot`), then with rescue (`r4_rescue`, compared with `r4_hot`). Retention against the `0.6B` base, TV from the base and from the three-round adapter.
4. **`1.7B` at four times the hot LR** (`ladder_1_7b_blaze`, same KL budget), compared with `exp_ladder_1_7b_x32`.

Decision rules, fixed before the run:
- **`1.7B` schedule.** Among `ladder_1_7b_x32`, `_hot` and `_blaze`, the one with the largest dev gain over the `1.7B` base, among those that beat `ladder_1_7b_x32` on dev (`Δ > 0`, `z ≥ 1.5`), lost nothing significant on retention for either seed, and moved at most `0.068` TV from the base. If neither beats x32, x32. That schedule is the one `1.7B` compounds at, under PR-079.
- **Rescue.** It joins the compounding recipe for rounds 2 and later if `r4_rescue` beats `r4_hot` on dev (`Δ > 0`, `z ≥ 1.5`), passes retention, and moves at most `0.068` TV from its parent. If `r4_hot` itself gains nothing on dev (`z < 1.5` against its start), three rounds is the plain schedule's limit.
- **Voting.** Reported only; it changes inference cost, not the weights.

### Third queue: confirm and push (ran 2026-12-18)

The notebook ran `run_job.sh campaign-push` ([`scripts/colab/campaign_push.sh`](../../scripts/colab/campaign_push.sh)). It needs the first two campaigns' folders on Drive and took 12.5 hours on an L4. Progress: `durer-runs/campaign-push/STATUS.txt`. In order:

1. **Test read:** slice 6 (rows 21,000–24,500), for `drift_x32` against the base model (`loop/confirm/drift_x32/confirm.json`).
2. **Dev only:**
   - KL and TV drift of the ×32 adapters (`drift/`);
   - `drift_x64` and `drift_hot`, with retention and a comparison against ×32.
3. **Pick the schedule:** `arms pick-schedule` writes `campaign-push/schedule.json`. If ×32 failed its test read, nothing is compounded.
4. **Compound:** the PR-047 rerun at the picked schedule, with three rounds on two seeds (`loop/pr077_compound_*`). Each round's TV cap is checked before the round reads a 1,750-row test slice (slices 14–19, rows 24,500–35,000). These are the last unread rows of the pool.
5. **Then:** 8-way voting on ×32 seed 1, and the ×32 schedule on `1.7B`.

On the CPU, alongside the queue, `lean-multiround` type-checks the measured-TV envelope.

To save compute units:
- If ×32 does not beat the base on slice 6, the queue stops right after it. Everything later builds on ×32.
- A step that runs past its time limit is killed and not retried. The limit is 4 hours, or 10 hours for the compounding run.
- When the queue stops for any reason, the notebook's last cell releases the GPU. A failed preflight still leaves `durer-results.zip` on Drive.

### Second queue: drift frontier (PR-077, ran 2026-12-18)

This queue was `run_job.sh campaign-drift` ([`scripts/colab/campaign_drift.sh`](../../scripts/colab/campaign_drift.sh)). It needs the first campaign's `durer-runs/loop/pr047_compound_...` on Drive, reads no test slice, and takes roughly 5 hours on an L4 (an estimate). In order:

1. Preflight, as before.
2. Retention battery (`run_job.sh retention`: `gsm8k` 500 test rows, `code_pytest` 40) for the base model and both control adapters.
3. `drift_x4`, `drift_x16`, `drift_x32`: the control recipe at 4, 16 and 32 times the KL budget, each compared with the control (`comparison.json`), then the retention battery for each seed's adapter.
4. `teacher_l4`: the `8B` teacher at the `drift_x16` budget, compared with `drift_x16` (`comparison_vs_drift_x16.json`). If it runs out of memory, the queue records `FAIL` and goes on.
5. `retention/<name>/<task>_vs_base.json` for every adapter, then the results zip.

Progress is in `durer-runs/campaign-drift/STATUS.txt`.

The rest of this document explains each step, for reading the results or running steps by hand.

## Setup

Use an L4 for everything except `teacher` and `ladder_8b`, which need an A100 (40 GB).

1. Build `runs/durer-colab.tar.gz` as in the short version and upload it to `MyDrive/`. It holds uncommitted work, so the GitHub tarball is not a substitute.
2. In a notebook:

```python
from google.colab import drive; drive.mount('/content/drive')
!mkdir -p /content/durer && tar -xzf /content/drive/MyDrive/durer-colab.tar.gz -C /content/durer
%cd /content/durer
```

Results are written to `/content/drive/MyDrive/durer-runs`. Every job resumes after a disconnect: run the same command again. The first job in each session builds the Rust extension, which takes a few minutes.

> Steps 1 to 7 are the first queue (`campaign`, ran 2026-12-17), kept as the record of what ran and why. Its results are in [`TRAINING_RESULTS.md`](TRAINING_RESULTS.md) §9.

## Step 1: checks that need no GPU

| Command | What to do with the result |
| :--- | :--- |
| `bash scripts/colab/run_job.sh rescore-vacuous` | Re-scores the published `+4.07 pts` runs. Save the output. For each run, report every block. 301 of those 1,000 test rows could be passed by a query that ignores the question, and 108 more have a wrong reference answer, so the corrected gain may be larger, smaller or not significant. `clean_rows_strict` is the corrected number. If the gain is there but not in `clean_rows_besides_columns`, the model learned which columns the dataset shows, not better SQL: say so. |
| `bash scripts/colab/run_job.sh lean-multiround` | Type-checks `MultiRoundEnvelope.lean` (done 2026-12-17 and 2026-12-19; CI now builds it). If it fails, fix the proof without weakening the theorem statements and without `sorry`, `axiom` or `native_decide`. Likely trouble spots: imports, `push_cast` in `sum_range_le`, the final `linarith`. |

If the rescore finds no runs, the old results are no longer on Drive. Say so and continue.

## Step 2: the compounding run

```bash
bash scripts/colab/run_job.sh loop-compound
```

Three rounds for each of seeds 0 and 1. Expect up to about 6 hours on an L4, judging by earlier runs at a smaller batch size. If it runs out of memory, set `eval_batch_size: 64` in the config **before any eval has finished**, then start over with an empty run folder.

Check after the first round:

- `round_01/grader_probe.json` passes. The job stops by itself if it does not.
- Base accuracy may differ from the old `0.536`. The free rows are gone and grading is stricter, but rows with a wrong reference are gone too. Old and new accuracies are not comparable.
- `round_01/cand_test/promotion.json` has `n_anchors: 512`.

Check from round 2 on:

- `anchor_kl_source` is `measured_vs_parent`.
- `tv_vs_base` is at most `0.205`.
- `round_interference.json` exists. A negative `cosine` or a `gain_kept_share` well below 1 means the round undoes its parent.

**Success:** three promotions in a row on both seeds, with retention passing. If round 2 fails, do not retune. Record which check failed (dev, `z`, KL or retention) and go on: step 4 tests what could fix it.

Round 1 of this run is also the control for every experiment, so steps 3 to 5 need at least round 1 of both seeds.

## Step 3: reference evals on dev

```bash
NAME=qwen3-8b MODEL=Qwen/Qwen3-8B BATCH=32 bash scripts/colab/run_job.sh eval-dev
NAME=base-vote8 VOTE_N=8 bash scripts/colab/run_job.sh eval-dev
```

If `qwen3-8b` is not more accurate than the 0.6B base (`round_01/base_dev/summary.json`), skip the `teacher` arm.

## Step 4: experiment arms

About 30 minutes each on an L4; `teacher` takes longer.

```bash
for EXP in frontier rescue soft_reward pass_at_k teacher control_seed2; do
  EXP=$EXP bash scripts/colab/run_job.sh exp
done
```

Each arm writes `loop/exp_<name>/comparison.json`:

- `paired`: accuracy difference against the control on the same dev rows, with `z`.
- `paired_besides_columns`: the same difference with extra and reordered columns forgiven. Report it, but do not decide on it. If it is near zero while `paired` is not, the arm learned the dataset's column habits.
- `control` and `arm`: gain over base, anchor KL, gain per thousandth of a nat, training minutes, adapter folders.
- `advance_to_test`: true when the difference is positive and `z >= 1.5`.

`control_seed2` has no comparison. It is the third ingredient for the soup. If `teacher` runs out of memory on an A100, add a new config with `teacher_model: Qwen/Qwen3-1.7B`.

## Step 5: soups and voting

Take the adapter folders from `control.adapters` in any `comparison.json`. For `control_seed2`, use `adapter_dir` from the `select_checkpoint` line in its `ledger.jsonl`.

```bash
ADAPTERS="<seed 0 folder> <seed 1 folder> <seed 2 folder>" bash scripts/colab/run_job.sh soup
```

This writes plain, TIES and DARE soups to `soup/`, with dev accuracy and KL in `eval-dev/soup-<method>/promotion.json`. A soup over the KL budget is out. Compare the rest with each single seed:

```bash
CONTROL=<seed run>/round_01/cand_dev/eval.jsonl ARM=<durer-runs>/eval-dev/soup-plain/eval.jsonl \
  bash scripts/colab/run_job.sh compare-dev
```

Then voting. Run `eval-dev` with `VOTE_N=8` and `ADAPTER=<folder>` for the seed 0 control and the seed 0 `pass_at_k` adapter, under different `NAME`s. Compare them with each other and with `eval-dev/qwen3-8b`. The headline question is whether **0.6B with 8-way voting matches Qwen3-8B greedy**. Report `tokens_per_row` for both.

## Step 6: combine, then one test read

This step is from the first campaign. Slices 6 to 9 have since been read (slice 6 by the ×32 confirm; the rows of 7 to 9 as slices 14 to 19), so it cannot run again until PR-079 provides new test rows.

1. If two or more training arms advance, add `configs/experiments/combo.yaml` with all their settings and run it with `EXP=combo`.
2. Slices 6, 7, 8 and 9 are the only ones available. Spend them on the strongest candidates by dev gain: the combination or best arm, the best soup, and the voting claim.

```bash
NAME=combo SLICE=6 bash scripts/colab/run_job.sh confirm \
  --control-adapters <control seed 0> <control seed 1> --arm-adapters <arm seed 0> <arm seed 1>

NAME=soup SLICE=7 bash scripts/colab/run_job.sh confirm \
  --control-adapters <control seed 0> <control seed 1> --arm-adapters <soup folder>

NAME=vote8-vs-8b SLICE=8 bash scripts/colab/run_job.sh confirm \
  --control-model Qwen/Qwen3-8B --control-adapters none \
  --arm-adapters <best seed 0> <best seed 1> --arm-vote-n 8 --batch-size 32 --arm-batch-size 16
```

`beats_control` is the verdict: pooled `z >= 2` and a positive difference in every pair. An arm over its own KL budget (`gate.kl_budget` in its config) does not get a test read; `confirm` does not check this, so check it before the read.

## Step 7: size ladder

```bash
EXP=ladder_1_7b bash scripts/colab/run_job.sh exp
EXP=ladder_8b bash scripts/colab/run_job.sh exp   # A100
```

There is no comparison file. Report each size's gain over its own base, KL and gain per nat.

## What to hand back

1. `bash scripts/colab/run_job.sh bundle` writes `/content/durer-results.zip`, without weights. Copy it to Drive.
2. Leave the adapter folders on Drive. Publishing reference adapters (PR-044) needs them.
3. One table with a row for every arm, including the failed ones: dev difference, `z`, KL, gain per nat, training minutes, test verdict if it had one.
4. Anything that had to be changed to make a job run, as a diff.
