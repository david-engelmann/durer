#!/usr/bin/env bash
# Second unattended Colab queue (PR-077 drift frontier, PR-056 teacher on an L4):
#   bash scripts/colab/run_job.sh campaign-drift
#
# Needs the first campaign's control run (loop/pr047_compound_...) on Drive. Safe to run
# again after a disconnect. Progress is in $OUT_ROOT/campaign-drift/STATUS.txt.
# Dev rows and retention tasks only: it reads no test slice.
set -uo pipefail

RUNS="${OUT_ROOT:?OUT_ROOT must be set}"
STATE="$RUNS/campaign-drift"
CONTROL="$RUNS/loop/pr047_compound_qwen3_0_6b_text2sql_lora_r8"
RET="$RUNS/retention"
LOCAL="${LOCAL_ROOT:-/content}"
JOB=(bash scripts/colab/run_job.sh)
export OUT_ROOT
mkdir -p "$STATE"
rm -f "$LOCAL/campaign_finished"

# shellcheck source=scripts/colab/campaign_lib.sh
source scripts/colab/campaign_lib.sh

retention() { env "$@" "${JOB[@]}" retention; }

# Retention of every seed's round-1 adapter in a run, named <label>-s<seed>.
retention_run() {
  local label="$1" dir="$2" seed
  for seed in 0 1; do
    if [ -f "$dir/seed_$seed/ledger.jsonl" ]; then
      step "retention-$label-s$seed" retention NAME="$label-s$seed" \
        ADAPTER="$(adapter "$dir/seed_$seed")"
    fi
  done
}

# Paired retention against the base model for every adapter measured so far.
retention_report() {
  local name task
  for name in "$RET"/*; do
    name="$(basename "$name")"
    [ "$name" = base ] && continue
    for task in gsm8k code_pytest; do
      if [ -f "$RET/$name/$task/eval.jsonl" ]; then
        python -m durer.train.arms evals --control "$RET/base/$task/eval.jsonl" \
          --arm "$RET/$name/$task/eval.jsonl" --out "$RET/$name/${task}_vs_base.json"
      fi
    done
  done
}

note "=== session start: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo 'no GPU')"
if [ ! -f "$CONTROL/seed_0/ledger.jsonl" ] || [ ! -f "$CONTROL/seed_1/ledger.jsonl" ]; then
  note "STOP  the first campaign's control run is not on Drive (durer-runs/loop/pr047_compound_...)"
  exit 1
fi
preflight_or_exit

# 1. Retention reference points: the base model and the control adapters.
step retention-base retention NAME=base
retention_run control "$CONTROL"

# 2. The drift frontier, smallest budget first. Each arm is compared with the control.
for arm in drift_x4 drift_x16 drift_x32; do
  step "exp-$arm" exp "$arm"
  retention_run "$arm" "$RUNS/loop/exp_$arm"
done

# 3. The 8B teacher at the x16 budget, on an L4 if it fits.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
step exp-teacher_l4 exp teacher_l4
if [ -f "$STATE/exp-teacher_l4.done" ] && [ -f "$STATE/exp-drift_x16.done" ]; then
  python -m durer.train.arms runs --control "$RUNS/loop/exp_drift_x16" \
    --arm "$RUNS/loop/exp_teacher_l4" --out "$RUNS/loop/exp_teacher_l4/comparison_vs_drift_x16.json"
  retention_run teacher_l4 "$RUNS/loop/exp_teacher_l4"
fi

retention_report
finish
