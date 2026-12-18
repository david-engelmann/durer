#!/usr/bin/env bash
# Third unattended Colab queue: confirm drift_x32 on test slice 6, push the frontier on dev,
# then compound three rounds at the schedule the pre-registered rule picks (ADR-0011
# Amendment 1, `durer.train.arms pick-schedule`).
#   bash scripts/colab/run_job.sh campaign-push
#
# Needs the first two campaigns' runs on Drive (the control and exp_drift_x32). Safe to run
# again after a disconnect. Progress is in $OUT_ROOT/campaign-push/STATUS.txt.
# Test rows: slice 6 (rows 21000-24500) for drift_x32 against the base; then, only if that
# passes, 1,750-row slices 14-19 (rows 24500-35000) for the compounding run's six gates.
set -uo pipefail

RUNS="${OUT_ROOT:?OUT_ROOT must be set}"
STATE="$RUNS/campaign-push"
X32="$RUNS/loop/exp_drift_x32"
RET="$RUNS/retention"
LOCAL="${LOCAL_ROOT:-/content}"
JOB=(bash scripts/colab/run_job.sh)
export OUT_ROOT
mkdir -p "$STATE"
rm -f "$LOCAL/campaign_finished"

# shellcheck source=scripts/colab/campaign_lib.sh
source scripts/colab/campaign_lib.sh

retention_run() {
  local label="$1" dir="$2" seed
  for seed in 0 1; do
    if [ -f "$dir/seed_$seed/ledger.jsonl" ]; then
      step "retention-$label-s$seed" env NAME="$label-s$seed" \
        ADAPTER="$(adapter "$dir/seed_$seed")" "${JOB[@]}" retention
      for task in gsm8k code_pytest; do
        python -m durer.train.arms evals --control "$RET/base/$task/eval.jsonl" \
          --arm "$RET/$label-s$seed/$task/eval.jsonl" \
          --out "$RET/$label-s$seed/${task}_vs_base.json" || true
      done
    fi
  done
}

note "=== session start: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo 'no GPU')"
if [ ! -f "$X32/seed_0/ledger.jsonl" ] || [ ! -f "$X32/seed_1/ledger.jsonl" ] ||
  [ ! -f "$RET/base/gsm8k/eval.jsonl" ]; then
  note "STOP  the drift campaign's results are not on Drive (durer-runs/loop/exp_drift_x32, durer-runs/retention)"
  exit 1
fi
preflight_or_exit

# CPU, alongside the GPU queue: type-check the measured-TV envelope the compounding run relies on.
(
  step lean-multiround timeout 120m "${JOB[@]}" lean-multiround
) >"$LOCAL/campaign_cpu.log" 2>&1 &
CPU_JOBS=$!

# 1. The one test read for drift_x32: both seeds against the base model, slice 6.
step confirm-drift_x32 env NAME=drift_x32 SLICE=6 "${JOB[@]}" confirm \
  --control-adapters none --arm-adapters "$(adapter "$X32/seed_0")" "$(adapter "$X32/seed_1")"

# Drift of the x32 adapters from the base (KL and total variation), for the ADR-0011 amendment.
for seed in 0 1; do
  step "drift-x32-s$seed" env NAME="drift_x32-s$seed" ADAPTER="$(adapter "$X32/seed_$seed")" \
    "${JOB[@]}" drift
done

# Everything below builds on x32. If it did not beat the base on test, stop here and release
# the GPU rather than spend hours on schedules whose premise just failed.
if ! python -c "import json,sys; sys.exit(not json.load(open(sys.argv[1]))['beats_control'])" \
  "$RUNS/loop/confirm/drift_x32/confirm.json" 2>/dev/null; then
  note "STOP  drift_x32 did not beat the base on slice 6, or its read did not finish. See loop/confirm/drift_x32."
  wait "$CPU_JOBS"
  finish
  exit 0
fi

# 2. Push past x32 on dev: longer training, then a hotter schedule.
for arm in drift_x64 drift_hot; do
  step "exp-$arm" env EXP="$arm" "${JOB[@]}" exp
  if [ -f "$STATE/exp-$arm.done" ]; then
    python -m durer.train.arms runs --control "$X32" --arm "$RUNS/loop/exp_$arm" \
      --out "$RUNS/loop/exp_$arm/comparison_vs_drift_x32.json" || true
  fi
  retention_run "$arm" "$RUNS/loop/exp_$arm"
  if [ -f "$STATE/exp-$arm.done" ]; then
    step "drift-$arm-s1" env NAME="$arm-s1" ADAPTER="$(adapter "$RUNS/loop/exp_$arm/seed_1")" \
      "${JOB[@]}" drift
  fi
done

# 3. Compound: three rounds on two seeds at the picked schedule. Each round's measured TV
#    from its parent must stay <= 0.068 (checked before its test slice is read), so three
#    rounds stay inside the 0.205 total by MultiRoundEnvelope.measured_three_round_cap.
#    The pick is frozen in schedule.json, so a resumed session keeps it.
if [ ! -f "$STATE/schedule.json" ] && [ -f "$STATE/confirm-drift_x32.done" ]; then
  python -m durer.train.arms pick-schedule --runs "$RUNS" --tv-cap 0.068 \
    --out "$STATE/schedule.json" >/dev/null
fi
SCHEDULE="$(python -c "import json,sys; print(json.load(open(sys.argv[1]))['schedule'] or '')" \
  "$STATE/schedule.json" 2>/dev/null)"
if [ -n "$SCHEDULE" ]; then
  note "PICK  compounding schedule: $SCHEDULE (campaign-push/schedule.json)"
  STEP_TIMEOUT=10h step "compound-$SCHEDULE" env CONFIG="configs/loop_text2sql_compound_$SCHEDULE.yaml" \
    "${JOB[@]}" loop-compound
else
  note "SKIP  compounding: no schedule qualified (campaign-push/schedule.json)"
fi

# 4. Voting on top of the trained model, and the same schedule on 1.7B.
step eval-drift_x32-vote8 env NAME=drift_x32-vote8 VOTE_N=8 ADAPTER="$(adapter "$X32/seed_1")" \
  "${JOB[@]}" eval-dev
step exp-ladder_1_7b_x32 env EXP=ladder_1_7b_x32 "${JOB[@]}" exp

wait "$CPU_JOBS"
finish
