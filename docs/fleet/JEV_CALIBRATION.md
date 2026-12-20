# Jev calibration on `text2sql` (PR-053)

Jev is TypeSafe's hosted judgment model: it answers typed questions (yes/no, a choice among options, a score) about text a program supplies, with calibrated probabilities. Durer never lets it decide a promotion; this page measures where it helps.

Measured on 2026-12-17 with `jev-1.16.0`. Questions are in [`durer/tasks/jev_rubric.py`](../../durer/tasks/jev_rubric.py). Only public dataset rows and SQL written by `Qwen3-0.6B` were sent.

## What we decided

| Use | Decision | Evidence |
| :--- | :--- | :--- |
| Audit the dataset's reference answers | **In use.** 15.4% of usable upstream rows are dropped from `text2sql_heldout`. | Below 0.2, nearly every flagged reference is wrong when read by hand. |
| Explain why a rollout failed (PR-055) | **Good enough to build on.** | Right on all 480 planted mistakes, and on 12 of 12 real failures read by hand. |
| Judge a rollout next to the reference answer (PR-060) | **Accurate, but adds little for SQL.** Run the `soft_reward` arm first. | AUC 0.989 against the executor, which gives the same signal for free. Worth more on tasks without an executor. |
| Judge a rollout with no reference answer (PR-059, PR-064) | **Not alone.** Combine with execution voting. | Accepting at 0.8 or more is right only 70% of the time. |
| Decide promotions | **Never.** | The gate stays executable and deterministic. |

PR-061 (strategy diversity) was not measured.

## Finding 1: many reference answers are wrong

The upstream dataset (`gretelai/synthetic_text_to_sql`) is synthetic, and some of its queries do not answer their own question. Examples: `COUNT(DISTINCT player_id)` for "most matches played", a query that leaves out "in the LA region", and `founder = 'Jane Smith'` for "startups founded by women". Such rows punish correct answers in training and in the test.

Every row that survives the vacuity filter was judged once, without any model's answers:

| Upstream split | Rows judged | Rejected (below 0.5) |
| :--- | ---: | ---: |
| train | 49,632 | 7,642 (15.4%) |
| test | 2,902 | 460 (15.9%) |

Two samples were read by hand, about 48 and 22 rejected rows. Below 0.2 (8% of rows) nearly all are wrong. Between 0.2 and 0.5 (7.5%) about two thirds are wrong, and the rest are ambiguous or ask for something the schema cannot answer. Some wrong references scored above 0.5 and remain in the pool, so this lowers label noise but does not remove it.

The result is frozen in `durer/tasks/text2sql_reference_audit.json.gz`, its digest is part of the eval cone, and loading the task needs no API key. Because the audit never saw a model's output, it cannot favor a candidate over its baseline.

**Effect on the published `+4.07 pts`:** of those 1,000 test rows, 301 can be passed without reading the question and another 108 have a rejected reference. That leaves 591. `run_job.sh rescore-vacuous` reports the result on them ([`TRAINING_RESULTS.md` §9.1](TRAINING_RESULTS.md#91-corrected-scores-for-the-published-runs)).

## Finding 2: a fifth of "errors" are about columns

95 rollouts failed on rows with an accepted reference. Checked by execution on up to 9 databases, not by Jev:

- 10 return the right rows with an extra column or another column order.
- 11 return the right rows but lack a column the reference shows.

The question often does not say which columns to show. A model can therefore gain accuracy by learning this dataset's habits. The gate is unchanged, but arm comparisons and the rescore now also report the difference with extra and reordered columns forgiven (`paired_besides_columns`). A gain that disappears there is not better SQL.

Jev's label for the 95 failures: columns 20, grouping 17, aggregate 15, filter value 15, missing filter 14, join 5, order or limit 4, DISTINCT 2, table 2, filter logic 1. Grouping and aggregation together are a third, which makes them the first target for a failure-driven curriculum.

## Accuracy against the executor

215 runnable greedy rollouts from `Qwen3-0.6B` on training rows. The label is the multi-database grader.

| Rows | n | Blind AUC | AUC with reference | Share right when blind score is 0.8 or more |
| :--- | ---: | ---: | ---: | ---: |
| All | 215 | 0.853 | 0.988 | 68% |
| Reference accepted by the audit | 183 | 0.863 | 0.989 | 70% |
| Reference rejected by the audit | 32 | 0.522 | 1.000 | 40% (5 rows) |

Many of the blind judge's "false accepts" are the column cases above, so it is better at SQL than these numbers suggest.

Planted mistakes the blind judge rates below 0.5 (40 each): `MAX`→`MIN` 100%, `AVG`→`MAX` 97%, `SUM`→`AVG` 93%, dropped `WHERE` 78%, dropped `DESC` 72%, `AND`→`OR` 70%, `>=`→`>` 65%, one dropped condition 62%, `<`→`<=` 55%, `>`→`>=` 53%, missing `DISTINCT` 42%, inner→left join 33%.

## Cost and speed

| | Calls | Input tokens | Time |
| :--- | ---: | ---: | ---: |
| Calibration | 1,990 | 2.2M | 40 s |
| Reference audit | 52,534 | 26.2M | about 6 min |
| Failure labels | 95 | 0.07M | 5 s |

That is about $0.60 at $0.021 per million tokens (the price doubles on 2027-01-01). At 64 parallel requests the client sustained about 150 requests per second with no rate-limit error, which is fast enough to keep up with training.

## Limits

- One task, one small model, one round of wording. Recalibrate before using Jev on another task: edit `jev_rubric.py`, then run `scripts/jev/calibrate.py`.
- Planted mistakes are single, clean edits. Real failures mix several.
- The hand reads were done by one reader, an AI agent, and were not blind to the scores.
- Choice options are sent in alphabetical order, which may bias the failure labels.

## Reproduce

```bash
cargo build --release -p durer-cli --features jev
python scripts/jev/audit_references.py requests --out runs/jev/audit
TYPESAFE_API_KEY=... target/release/durer-cli jev-ask --requests runs/jev/audit/requests.jsonl \
  --out runs/jev/audit/answers.jsonl --cache-dir runs/jev/cache \
  --max-live-calls 60000 --concurrency 64 --max-rps 150
python scripts/jev/audit_references.py freeze --out runs/jev/audit
```
