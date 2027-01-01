# Runnable Examples

Every example runs **offline in seconds** with zero GPU, zero network access, and zero external credentials.

| Example | What It Demonstrates | Command |
| :--- | :--- | :--- |
| [`01_power_and_dry_run.sh`](01_power_and_dry_run.sh) | Paired test-set power sizing (`durer.train.power`) and an offline dry-run of `durer loop` (`configs/loop_smoke.yaml`). | `bash examples/01_power_and_dry_run.sh` |
| [`02_tpl1_v2_eval_demo.py`](02_tpl1_v2_eval_demo.py) | Generates deterministic `tpl1_novel_dsl_v2` examples (`SplitMix64`), prints the SHA-256 manifest digest, and grades valid vs. missing-rule vs. broken-syntax candidates to demonstrate strict boundary-covering grading. | `python3 examples/02_tpl1_v2_eval_demo.py` |
| [`03_verify_certificates_and_interop.py`](03_verify_certificates_and_interop.py) | Verifies archived `certificate_metrics.json` and `Solution.lean` offline, plus tests `hardground`, `schlieren` (`DURER-MECH-EVAL-V1`), and `drypoint` (`durer-lean-paranoid-v1`) fail-closed wire contracts using Rust `durer._native`. | `python3 examples/03_verify_certificates_and_interop.py` |

If you installed Durer inside `.venv`, substitute `.venv/bin/python` for `python3`. The shell script `01_power_and_dry_run.sh` selects `.venv/bin/python` automatically when present.
