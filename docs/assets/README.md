# Figures

Every chart and diagram here except the banner is drawn by [`scripts/generate_assets.py`](../../scripts/generate_assets.py). The charts read their numbers from the run artifacts in [`docs/fleet/artifacts/`](../fleet/artifacts/) and the loop configs in [`configs/`](../../configs/), so a figure cannot drift from the data it shows. Each one comes in a `-light` and a `-dark` version for GitHub's two themes, rendered at twice its layout size.

```bash
python3 scripts/generate_assets.py                   # redraw every figure (needs Google Chrome)
python3 scripts/generate_assets.py --only four-rings # redraw one
```

| Figure | Shows | Data |
| :--- | :--- | :--- |
| `compounding-dev-accuracy` | Dev accuracy of `Qwen3-0.6B` after each promoted round, against untrained `Qwen3-1.7B` and `Qwen3-8B` on the same rows | `campaign_2026-12-18_push/compound_hot`, `ladder_1_7b_x32`, `campaign_2026-12-17/eval_dev/qwen3-8b` |
| `paired-test-reads` | Rows won and lost on each fresh test slice, with the gain, paired `z` and outcome | `campaign_2026-12-18_push/compound_hot` |
| `drift-vs-cap` | Total-variation drift from the base for each promoted adapter, against the Lean-checked cap | `campaign_2026-12-18_push/compound_hot`, `configs/loop_text2sql_compound_hot.yaml` |
| `gated-round` | The stages of one round of `durer loop` and what each one checks | `durer/loop/runner.py` |
| `four-rings` | The four privilege rings, the edge rail and the hard invariants | `SECURITY.md`, `deploy/` |

`durer-banner.jpg` is the hero image. `four-ring-architecture.png`, `closed-loop-pipeline.png` and `text2sql-rft-results.png` are frozen copies from version 0.5.0: the README published on PyPI and crates.io with that release links to them. They describe the project as it was then, and the `text2sql` result they show was later corrected ([TRAINING_RESULTS.md §9](../fleet/TRAINING_RESULTS.md)).
