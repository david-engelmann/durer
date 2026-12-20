#!/usr/bin/env bash
# Shared helpers for the unattended Colab queues (campaign.sh, campaign_drift.sh,
# campaign_push.sh, campaign_scale.sh).
# The caller sets RUNS, STATE, LOCAL and JOB before sourcing this file.

note() { echo "$(date -u '+%F %H:%M') $*" | tee -a "$STATE/STATUS.txt"; }

# step NAME COMMAND...: skip if done, else run it, and once more if it fails.
# A step that runs longer than STEP_TIMEOUT (default 4h) is killed and not retried, so a
# hung step cannot burn GPU time until Colab's 24-hour limit. `timeout` cannot run shell
# functions, so a step given a function runs without the limit.
step() {
  local name="$1" start try status limit="${STEP_TIMEOUT:-4h}"
  shift
  [ -f "$STATE/$name.done" ] && return 0
  local run=("$@")
  if ! declare -F "$1" >/dev/null; then
    run=(timeout --kill-after=5m "$limit" "$@")
  fi
  start=$SECONDS
  for try in 1 2; do
    note "START $name (try $try)"
    "${run[@]}" 2>&1 | tee -a "$STATE/$name.log"
    status=${PIPESTATUS[0]}
    if [ "$status" -eq 0 ]; then
      touch "$STATE/$name.done"
      note "DONE  $name ($(((SECONDS - start) / 60)) min)"
      return 0
    fi
    if [ "$status" -eq 124 ] || [ "$status" -eq 137 ]; then
      note "TIMEOUT $name after $limit; not retried"
      break
    fi
  done
  note "FAIL  $name (see $(basename "$STATE")/$name.log)"
  return 1
}

exp() { EXP="$1" "${JOB[@]}" exp; }
eval_dev() { env "$@" "${JOB[@]}" eval-dev; }

preflight() {
  rm -rf "$LOCAL/preflight"
  python -m durer.cli loop --config configs/colab_preflight.yaml \
    --out-root "$LOCAL/preflight" --all-seeds &&
    [ -f "$LOCAL/preflight/colab_preflight/seed_0/round_01/cand_test/promotion.json" ]
}

# The adapter that round 1 of a seed selected.
adapter() {
  python - "$1/ledger.jsonl" <<'PY'
import json
import sys

for line in open(sys.argv[1], encoding="utf-8"):
    entry = json.loads(line)
    if entry["stage"] == "select_checkpoint" and int(entry["round"]) == 1:
        path = entry["artifacts"]["adapter_dir"]
print(path)
PY
}

accuracy() { python -c "import json,sys; print(json.load(open(sys.argv[1]))['accuracy'])" "$1"; }

# Run the preflight; stop the queue if it fails.
preflight_or_exit() {
  note "START preflight"
  if ! preflight 2>&1 | tee "$STATE/preflight.log"; then
    note "PREFLIGHT_FAILED (see $(basename "$STATE")/preflight.log). Nothing else was started."
    "${JOB[@]}" bundle && cp "$LOCAL/durer-results.zip" "$RUNS/durer-results.zip"
    exit 1
  fi
  note "PREFLIGHT_OK. The long run is starting; it is safe to leave it alone."
}

# Zip the results to Drive and tell the notebook to release the GPU.
finish() {
  "${JOB[@]}" bundle && cp "$LOCAL/durer-results.zip" "$RUNS/durer-results.zip"
  note "CAMPAIGN_FINISHED: $(grep -c . <(ls "$STATE"/*.done 2>/dev/null)) steps done. Results: durer-runs/durer-results.zip"
  touch "$LOCAL/campaign_finished"
}
