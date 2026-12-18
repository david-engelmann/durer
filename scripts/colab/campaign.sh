#!/usr/bin/env bash
# Run the whole unattended Colab queue: bash scripts/colab/run_job.sh campaign
#
# Safe to run again after a disconnect: finished steps are skipped and the current one
# resumes. Progress is in $OUT_ROOT/campaign/STATUS.txt, with one log file per step.
# It never runs `confirm`, so test slices 6-9 stay unread.
set -uo pipefail

RUNS="${OUT_ROOT:?OUT_ROOT must be set}"
STATE="$RUNS/campaign"
CONTROL="$RUNS/loop/pr047_compound_qwen3_0_6b_text2sql_lora_r8"
LOCAL="${LOCAL_ROOT:-/content}"
JOB=(bash scripts/colab/run_job.sh)
export OUT_ROOT
mkdir -p "$STATE"
rm -f "$LOCAL/campaign_finished"

# shellcheck source=scripts/colab/campaign_lib.sh
source scripts/colab/campaign_lib.sh

note "=== session start: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo 'no GPU')"

# 1. Everything the long run touches, in miniature. Stop here if it fails.
preflight_or_exit

# 2. CPU-only checks, next to the GPU work.
(
  step rescore-vacuous "${JOB[@]}" rescore-vacuous
  step lean-multiround timeout 120m "${JOB[@]}" lean-multiround
) > "$LOCAL/campaign_cpu.log" 2>&1 &
CPU_JOBS=$!

# 3. The flagship run. Its round 1 is the control for every arm below.
step loop-compound "${JOB[@]}" loop-compound

if [ -f "$CONTROL/seed_0/round_01/cand_dev/eval.jsonl" ] &&
  [ -f "$CONTROL/seed_1/round_01/cand_dev/eval.jsonl" ]; then
  # 4. Experiment arms and reference evals, dev rows only.
  for arm in rescue frontier soft_reward pass_at_k control_seed2; do
    step "exp-$arm" exp "$arm"
  done
  step eval-base-vote8 eval_dev NAME=base-vote8 VOTE_N=8
  step eval-qwen3-8b eval_dev NAME=qwen3-8b MODEL=Qwen/Qwen3-8B BATCH=32
  if [ -f "$STATE/exp-control_seed2.done" ]; then
    step soup env ADAPTERS="$(adapter "$CONTROL/seed_0") $(adapter "$CONTROL/seed_1") \
$(adapter "$RUNS/loop/exp_control_seed2/seed_2")" "${JOB[@]}" soup
  fi
  step eval-control-vote8 eval_dev NAME=control-vote8 VOTE_N=8 \
    ADAPTER="$(adapter "$CONTROL/seed_0")"
  if [ -f "$STATE/exp-pass_at_k.done" ]; then
    step eval-pass_at_k-vote8 eval_dev NAME=pass_at_k-vote8 VOTE_N=8 \
      ADAPTER="$(adapter "$RUNS/loop/exp_pass_at_k/seed_0")"
  fi

  # 5. Bigger models. The last two need an A100.
  step exp-ladder_1_7b exp ladder_1_7b
  GPU_MIB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)"
  if [ "${GPU_MIB:-0}" -ge 39000 ]; then
    BASE_ACC="$(accuracy "$CONTROL/seed_0/round_01/base_dev/summary.json")"
    TEACHER_ACC="$(accuracy "$RUNS/eval-dev/qwen3-8b/summary.json" || echo 0)"
    if python -c "raise SystemExit(not float('$TEACHER_ACC') > float('$BASE_ACC'))"; then
      step exp-teacher exp teacher
    else
      note "SKIP  exp-teacher: Qwen3-8B ($TEACHER_ACC) is not better than the base ($BASE_ACC)"
    fi
    step exp-ladder_8b exp ladder_8b
  else
    note "SKIP  exp-teacher, exp-ladder_8b: they need a 40 GB GPU"
  fi
else
  note "STOP  the control run has no finished round 1 on both seeds, so no arm was started"
fi

wait "$CPU_JOBS"
finish
