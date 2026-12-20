#!/usr/bin/env bash
# Fourth unattended Colab queue: does the hot schedule scale to 1.7B, and can a fourth round
# break the compounding run's saturation? Dev rows and retention tasks only.
#   bash scripts/colab/run_job.sh campaign-scale
#
# Needs the third campaign's runs on Drive (the hot compounding run, exp_ladder_1_7b_x32 and
# the 0.6B retention base). Safe to run again after a disconnect. Progress is in
# $OUT_ROOT/campaign-scale/STATUS.txt. Test rows: none. The held-out pool is spent.
# Steps, most important first, so a queue cut short keeps the results that matter:
#   1. vote8 dev eval of the compounding run's final seed 0 adapter
#   2. 1.7B at the hot schedule, with its 1.7B retention base, retention and drift
#   3. a fourth hot round from the compounding run, plain and with rescue (PR-055)
#   4. 1.7B at four times the hot learning rate
set -uo pipefail

RUNS="${OUT_ROOT:?OUT_ROOT must be set}"
STATE="$RUNS/campaign-scale"
LOOP="$RUNS/loop"
RET="$RUNS/retention"
COMPOUND="$LOOP/pr077_compound_hot_qwen3_0_6b_text2sql_lora_r8/seed_0"
R3="$COMPOUND/round_03/train/step_0060"  # the three-round adapter
LADDER_X32="$LOOP/exp_ladder_1_7b_x32"
LOCAL="${LOCAL_ROOT:-/content}"
JOB=(bash scripts/colab/run_job.sh)
export OUT_ROOT
mkdir -p "$STATE"
rm -f "$LOCAL/campaign_finished"

# shellcheck source=scripts/colab/campaign_lib.sh
source scripts/colab/campaign_lib.sh

# reuse_base_dev ARM SRC: every seed of ARM starts from the same model as SRC's dev eval,
# so copy it instead of evaluating it again (the loop resumes from it).
reuse_base_dev() {
  local seed dest
  [ -f "$2/summary.json" ] || return 0
  for seed in 0 1; do
    dest="$LOOP/exp_$1/seed_$seed/round_01"
    if [ ! -d "$dest/base_dev" ]; then
      mkdir -p "$dest" && cp -r "$2" "$dest/base_dev"
    fi
  done
}

# retention_run LABEL ARM_DIR MODEL BASE_LABEL: both seeds, paired with the model's base.
retention_run() {
  local label="$1" dir="$2" model="$3" base="$4" seed task
  for seed in 0 1; do
    [ -f "$dir/seed_$seed/ledger.jsonl" ] || continue
    step "retention-$label-s$seed" env NAME="$label-s$seed" MODEL="$model" \
      ADAPTER="$(adapter "$dir/seed_$seed")" "${JOB[@]}" retention
    for task in gsm8k code_pytest; do
      python -m durer.train.arms evals --control "$RET/$base/$task/eval.jsonl" \
        --arm "$RET/$label-s$seed/$task/eval.jsonl" \
        --out "$RET/$label-s$seed/${task}_vs_base.json" || true
    done
  done
}

# arm EXP CONTROL_DIR MODEL BASE_LABEL [PARENT]: run a dev arm and compare it with the
# control run (CONTROL_DIR "-" for none) and with the model it started from, then retention
# and drift (from PARENT too, for an arm that started from a trained adapter).
arm() {
  local name="$1" control="$2" model="$3" base="$4" parent="${5:-}" dir="$LOOP/exp_$1" seed
  step "exp-$name" env EXP="$name" "${JOB[@]}" exp || return 0
  if [ "$control" != - ]; then
    python -m durer.train.arms runs --control "$control" --arm "$dir" \
      --out "$dir/comparison.json" || true
  fi
  for seed in 0 1; do
    python -m durer.train.arms evals --control "$dir/seed_$seed/round_01/base_dev/eval.jsonl" \
      --arm "$dir/seed_$seed/round_01/cand_dev/eval.jsonl" \
      --out "$dir/vs_start_s$seed.json" || true
  done
  retention_run "$name" "$dir" "$model" "$base"
  step "drift-$name-s1" env NAME="$name-s1" MODEL="$model" PARENT="$parent" \
    ADAPTER="$(adapter "$dir/seed_1")" "${JOB[@]}" drift
}

note "=== session start: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo 'no GPU')"
if [ ! -d "$R3" ] || [ ! -f "$LADDER_X32/seed_1/ledger.jsonl" ] ||
  [ ! -f "$RET/base/gsm8k/eval.jsonl" ]; then
  note "STOP  the third campaign's results are not on Drive (durer-runs/loop/pr077_compound_hot_..., exp_ladder_1_7b_x32, retention/base)"
  exit 1
fi
preflight_or_exit

# 1. What inference-time voting adds on top of three compounded rounds (single sample: 0.5795).
step eval-compound_hot-vote8 env NAME=compound_hot-s0-vote8 VOTE_N=8 \
  ADAPTER="$R3" "${JOB[@]}" eval-dev

# 2. 1.7B at the hot schedule, against 1.7B at x32 on the same dev rows.
step retention-base_1_7b env NAME=base_1_7b MODEL=Qwen/Qwen3-1.7B "${JOB[@]}" retention
reuse_base_dev ladder_1_7b_hot "$LADDER_X32/seed_0/round_01/base_dev"
arm ladder_1_7b_hot "$LADDER_X32" Qwen/Qwen3-1.7B base_1_7b

# 3. A fourth round from the compounding run's seed 0 adapter: plain, then with rescue.
reuse_base_dev r4_hot "$COMPOUND/round_03/cand_dev"
reuse_base_dev r4_rescue "$COMPOUND/round_03/cand_dev"
arm r4_hot - Qwen/Qwen3-0.6B base "$R3"
if [ -f "$STATE/exp-r4_hot.done" ]; then
  arm r4_rescue "$LOOP/exp_r4_hot" Qwen/Qwen3-0.6B base "$R3"
fi

# 4. 1.7B at four times the hot learning rate, same KL budget.
reuse_base_dev ladder_1_7b_blaze "$LADDER_X32/seed_0/round_01/base_dev"
arm ladder_1_7b_blaze "$LADDER_X32" Qwen/Qwen3-1.7B base_1_7b

finish
