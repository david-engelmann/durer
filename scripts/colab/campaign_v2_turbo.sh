#!/usr/bin/env bash
# Durer v2.0 Turbo GPU Campaign (NVIDIA L4):
#   1. v2-cispo-1_7b: Colocated vLLM prefix-cached rollouts (PR-081, fallback to eager on OOM) +
#      active difficulty frontier (PR-082) + CISPO multi-epoch PPO + adaptive temp (PR-083) +
#      MuonOGD + low kl_beta + calibrated TV/spectral caps (PR-088).
#   2. v2-sdpo-1_7b: Rich execution-feedback SDPO self-distillation (PR-084) on identical split
#      for a direct apples-to-apples paired comparison (CISPO vs SDPO vs v1.0 blaze).
#   3. v2-eval-and-cert: Evaluates both arms + base on text2sql_heldout dev (greedy AND
#      repair_turns=1, PR-085), external text2sql_spider (n=500, PR-089), 512-anchor drift,
#      calibrated SafeMeasuredTVCommit Lean certificate (envelope_pass: true, PR-088), and
#      exports trialproof-run-v1 JSON records.
#
# Progress: $OUT_ROOT/campaign-v2-turbo/STATUS.txt
set -uo pipefail

RUNS="${OUT_ROOT:?OUT_ROOT must be set}"
STATE="$RUNS/campaign-v2-turbo-r2"
V2_OUT="$RUNS/v2-turbo-r2"
LOCAL="${LOCAL_ROOT:-/content}"
JOB=(bash scripts/colab/run_job.sh)
export OUT_ROOT
mkdir -p "$STATE" "$V2_OUT"
rm -f "$LOCAL/campaign_finished"

# shellcheck source=scripts/colab/campaign_lib.sh
source scripts/colab/campaign_lib.sh

ensure_vllm_venv() {
  if [ ! -x "$LOCAL/vllm-venv/bin/vllm" ]; then
    pip install -q uv
    rm -rf "$LOCAL/vllm-venv"
    uv venv --python 3.12 "$LOCAL/vllm-venv"
    uv pip install --python "$LOCAL/vllm-venv/bin/python" vllm
  fi
}

cleanup_vllm() {
  local pid="${1:-}"
  if [ -n "$pid" ]; then
    kill -- "-$pid" 2>/dev/null || kill "$pid" 2>/dev/null || true
  fi
  pkill -TERM -f "vllm serve" 2>/dev/null || true
  pkill -TERM -f "VLLM::EngineCore" 2>/dev/null || true
  for _ in $(seq 1 15); do
    if ! curl -fsS http://127.0.0.1:8000/health >/dev/null 2>&1; then
      return 0
    fi
    sleep 1
  done
  pkill -KILL -f "vllm serve" 2>/dev/null || true
  pkill -KILL -f "VLLM::EngineCore" 2>/dev/null || true
}

run_v2_cispo() {
  set -euo pipefail
  local out="$V2_OUT/cispo_1_7b"
  local vllm_pid=""
  local extra_args=()

  mkdir -p "$out"
  cleanup_vllm ""
  if ensure_vllm_venv >/dev/null 2>&1; then
    echo "=== Starting colocated vLLM prefix-cached server (Qwen/Qwen3-1.7B) ==="
    VLLM_SERVER_DEV_MODE=1 VLLM_ALLOW_RUNTIME_LORA_UPDATING=True \
      setsid "$LOCAL/vllm-venv/bin/vllm" serve Qwen/Qwen3-1.7B \
      --enable-prefix-caching \
      --enable-lora \
      --max-lora-rank 16 \
      --max-model-len 2048 \
      --gpu-memory-utilization 0.40 \
      --port 8000 > "$out/vllm.log" 2>&1 &
    vllm_pid=$!
    trap 'cleanup_vllm "$vllm_pid"' RETURN
    for _ in $(seq 1 120); do
      if curl -fsS http://127.0.0.1:8000/health >/dev/null 2>&1; then
        extra_args=(--rollout-backend-url http://127.0.0.1:8000 --rollout-lora-sync --rollout-concurrency 16)
        echo "vLLM colocated /health OK (rollout_lora_sync=true)"
        break
      fi
      sleep 2
    done
    if [ "${#extra_args[@]}" -eq 0 ]; then
      echo "WARN: colocated vLLM did not start cleanly; falling back to eager PyTorch rollouts"
      tail -n 30 "$out/vllm.log" || true
      cleanup_vllm "$vllm_pid"
      vllm_pid=""
    fi
  fi

  python -m durer.train.grpo \
    --task text2sql_heldout \
    --model Qwen/Qwen3-1.7B \
    --adapter-type lora \
    --objective cispo \
    --optimizer muon_ogd \
    --rank 16 \
    --lr 0.00010 \
    --kl-beta 0.02 \
    --ppo-epochs 2 \
    --clip-low 0.8 \
    --clip-high 1.28 \
    --adaptive-temp \
    --steps 60 \
    --prompts-per-step 8 \
    --group-size 8 \
    --max-new-tokens 256 \
    --micro-batch 2 \
    --rollout-batch-size 32 \
    --min-kept-groups 4 \
    --max-resample-rounds 3 \
    --kl-every 10 \
    --save-every 10 \
    --stop-on-tv-cap 0.068 \
    --seed 0 \
    --resume \
    --out "$out/train" \
    ${extra_args[@]+"${extra_args[@]}"}

  cleanup_vllm "$vllm_pid"
  trap - RETURN
}

run_v2_sdpo() {
  set -euo pipefail
  local out="$V2_OUT/sdpo_1_7b"
  mkdir -p "$out"
  python -m durer.train.grpo \
    --task text2sql_heldout \
    --model Qwen/Qwen3-1.7B \
    --adapter-type lora \
    --objective sdpo \
    --optimizer muon_ogd \
    --rank 16 \
    --lr 0.00008 \
    --kl-beta 0.05 \
    --sdpo-beta 0.25 \
    --adaptive-temp \
    --steps 60 \
    --prompts-per-step 8 \
    --group-size 8 \
    --max-new-tokens 256 \
    --micro-batch 2 \
    --rollout-batch-size 32 \
    --min-kept-groups 4 \
    --max-resample-rounds 3 \
    --kl-every 10 \
    --save-every 10 \
    --stop-on-tv-cap 0.068 \
    --seed 0 \
    --resume \
    --out "$out/train"
}

run_v2_eval_and_cert() {
  set -euo pipefail
  local evals="$V2_OUT/evals"
  mkdir -p "$evals"

  # Base dev (greedy + repair_turns=1)
  python -m durer.train.eval_gsm8k \
    --task text2sql_heldout --split dev --limit 2000 --seed 0 --split-seed 0 \
    --model Qwen/Qwen3-1.7B --batch-size 64 --max-new-tokens 256 --resume \
    --out "$evals/base_dev"

  for ARM in cispo_1_7b sdpo_1_7b; do
    local ad="$V2_OUT/$ARM/train/final"
    if [ ! -d "$ad" ]; then continue; fi
    python -m durer.train.eval_gsm8k \
      --task text2sql_heldout --split dev --limit 2000 --seed 0 --split-seed 0 \
      --model Qwen/Qwen3-1.7B --adapter-type lora --adapter "$ad" \
      --batch-size 64 --max-new-tokens 256 --resume \
      --out "$evals/${ARM}_dev"
    python -m durer.train.eval_gsm8k \
      --task text2sql_heldout --split dev --limit 2000 --seed 0 --split-seed 0 \
      --model Qwen/Qwen3-1.7B --adapter-type lora --adapter "$ad" \
      --batch-size 64 --max-new-tokens 256 --repair-turns 1 --resume \
      --out "$evals/${ARM}_dev_repair1"

    # Measure 512-anchor drift + calibrated SafeMeasuredTVCommit certificate (PR-088)
    python - "$ad" "$evals/${ARM}_drift.json" "$evals/${ARM}_cert" "$evals/${ARM}_dev" <<'PY'
import json
import sys
from pathlib import Path
from durer.tasks import get_task
from durer.tasks.eval_cone import build_eval_cone
from durer.train.certificate import generate_solution_lean, measure_certificate_metrics
from durer.train.kl import measure_adapter_anchor_kl
from durer.train.splits import select_split_examples

ad, drift_out, cert_dir, dev_dir = (
    Path(sys.argv[1]),
    Path(sys.argv[2]),
    Path(sys.argv[3]),
    Path(sys.argv[4]),
)
cert_dir.mkdir(parents=True, exist_ok=True)
if drift_out.is_file() and drift_out.stat().st_size > 0:
    drift = json.loads(drift_out.read_text(encoding="utf-8"))
else:
    drift = measure_adapter_anchor_kl(
        model_id="Qwen/Qwen3-1.7B",
        adapter_type="lora",
        adapter_path=str(ad),
        task_name="text2sql_heldout",
        anchor_limit=512,
        max_new_tokens=64,
        seed=0,
    )
    drift_out.write_text(json.dumps(drift, indent=2) + "\n", encoding="utf-8")
tv_base = float(drift.get("tv_vs_base", 0.0))
cone_file = dev_dir / "eval_cone.json"
if cone_file.is_file():
    cone = str(json.loads(cone_file.read_text(encoding="utf-8"))["blake3"])
else:
    task = get_task("text2sql_heldout")
    summary_path = dev_dir / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}
    manifest_sha = summary.get("manifest_sha256")
    if hasattr(task, "split_manifest_and_splits"):
        manifest, all_splits = task.split_manifest_and_splits(seed=0)
        manifest_sha = manifest_sha or manifest.get("manifest_sha256")
    else:
        all_splits = task.splits(seed=0)
    rows = select_split_examples(all_splits["dev"], limit=2000, seed=0)
    cone = str(
        build_eval_cone(
            task,
            manifest_sha256=manifest_sha,
            test_rows=rows,
            eval_config={"split": "dev", "limit": 2000, "seed": 0},
        )["blake3"]
    )
metrics = measure_certificate_metrics(
    ad,
    anchor_kl=float(drift["anchor_kl"]),
    max_logit_shift=float(drift.get("max_logit_shift", 0.0)),
    kl_budget=0.430336,
    eta_spectral_max=1.0,
    extra={
        "drift_envelope": "total_tv_le_measured_chain",
        "per_round_tv": tv_base,
        "tv_vs_base": tv_base,
        "per_round_tv_cap": 0.068,
        "total_drift_tv_cap": 0.205,
        "rounds_completed": 1,
        "max_rounds": 1,
        "n_anchors": int(drift.get("n_anchors", 512)),
        "eval_cone_blake3": cone,
    },
)
(cert_dir / "certificate.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
generate_solution_lean(metrics, out_path=cert_dir / "Solution.lean")
print(json.dumps({"arm": ad.parent.parent.name, "tv_vs_base": tv_base, "spectral_pass": metrics["spectral_pass"]}))
PY

    python - "$evals/base_dev/eval.jsonl" "$evals/${ARM}_dev/eval.jsonl" "$evals/${ARM}_drift.json" "$evals/${ARM}_promotion.json" <<'PY'
import json
import sys
from pathlib import Path
from durer.train.gate import promotion_decision

base_j, cand_j, drift_j, promo_out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
drift = json.loads(drift_j.read_text(encoding="utf-8"))
res = promotion_decision(
    base_j,
    cand_j,
    anchor_kl=float(drift["anchor_kl"]),
    max_logit_shift=float(drift.get("max_logit_shift", 0.0)),
    anchor_kl_source="measured",
    z_threshold=2.0,
    kl_budget=0.430336,
    min_n=30,
)
res["task"] = "text2sql_heldout"
promo_out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
PY

    python -m durer.cli trialproof-export \
      --base-summary "$evals/base_dev/summary.json" \
      --cand-summary "$evals/${ARM}_dev/summary.json" \
      --promotion "$evals/${ARM}_promotion.json" \
      --drift "$evals/${ARM}_drift.json" \
      --region CN \
      --lab "Alibaba Qwen" \
      --tier-class tier1_edge_1_4b \
      --regime rlvr \
      --track open-v1 \
      --model-variant base \
      --params-b 1.7 \
      --license Apache-2.0 \
      --run-id "qwen3-1.7b_${ARM}_v2-turbo-r2" \
      --out "$evals/${ARM}_trialproof.json"
  done

  # External Spider SQL transfer check (PR-089)
  python -m durer.train.eval_gsm8k \
    --task text2sql_spider --split test --limit 500 --seed 0 --split-seed 0 \
    --model Qwen/Qwen3-1.7B --batch-size 32 --max-new-tokens 256 --resume \
    --out "$evals/spider_base" || true
  if [ -d "$V2_OUT/cispo_1_7b/train/final" ]; then
    python -m durer.train.eval_gsm8k \
      --task text2sql_spider --split test --limit 500 --seed 0 --split-seed 0 \
      --model Qwen/Qwen3-1.7B --adapter-type lora --adapter "$V2_OUT/cispo_1_7b/train/final" \
      --batch-size 32 --max-new-tokens 256 --repair-turns 1 --resume \
      --out "$evals/spider_cispo_repair1" || true
  fi
  echo "V2_TURBO_EVAL_OK"
}

run_v2_tpl1() {
  set -euo pipefail
  local out="$V2_OUT/tpl1_1_7b"
  local evals="$V2_OUT/evals"
  local ad="$out/train/final"
  mkdir -p "$out" "$evals"

  python -m durer.train.eval_gsm8k \
    --task tpl1_novel_dsl --split test --limit 500 --seed 0 --split-seed 0 \
    --model Qwen/Qwen3-1.7B --batch-size 64 --max-new-tokens 192 --resume \
    --out "$evals/tpl1_base_test"

  python -m durer.train.grpo \
    --task tpl1_novel_dsl \
    --model Qwen/Qwen3-1.7B \
    --adapter-type lora \
    --objective cispo \
    --optimizer muon_ogd \
    --rank 16 \
    --lr 0.00012 \
    --kl-beta 0.02 \
    --ppo-epochs 2 \
    --clip-low 0.8 \
    --clip-high 1.28 \
    --adaptive-temp \
    --steps 40 \
    --prompts-per-step 8 \
    --group-size 8 \
    --max-new-tokens 192 \
    --micro-batch 2 \
    --rollout-batch-size 32 \
    --min-kept-groups 4 \
    --max-resample-rounds 3 \
    --kl-every 10 \
    --save-every 10 \
    --stop-on-tv-cap 0.068 \
    --seed 0 \
    --resume \
    --out "$out/train"

  python -m durer.train.eval_gsm8k \
    --task tpl1_novel_dsl --split test --limit 500 --seed 0 --split-seed 0 \
    --model Qwen/Qwen3-1.7B --adapter-type lora --adapter "$ad" \
    --batch-size 64 --max-new-tokens 192 --resume \
    --out "$evals/tpl1_1_7b_test"
  python -m durer.train.eval_gsm8k \
    --task tpl1_novel_dsl --split test --limit 500 --seed 0 --split-seed 0 \
    --model Qwen/Qwen3-1.7B --adapter-type lora --adapter "$ad" \
    --batch-size 64 --max-new-tokens 192 --repair-turns 1 --resume \
    --out "$evals/tpl1_1_7b_test_repair1"

  python - "$ad" "$evals/tpl1_1_7b_drift.json" "$evals/tpl1_1_7b_cert" "$evals/tpl1_1_7b_test" <<'PY'
import json
import sys
from pathlib import Path
from durer.tasks import get_task
from durer.tasks.eval_cone import build_eval_cone
from durer.train.certificate import generate_solution_lean, measure_certificate_metrics
from durer.train.kl import measure_adapter_anchor_kl
from durer.train.splits import select_split_examples

ad, drift_out, cert_dir, test_dir = (
    Path(sys.argv[1]),
    Path(sys.argv[2]),
    Path(sys.argv[3]),
    Path(sys.argv[4]),
)
cert_dir.mkdir(parents=True, exist_ok=True)
if drift_out.is_file() and drift_out.stat().st_size > 0:
    drift = json.loads(drift_out.read_text(encoding="utf-8"))
else:
    drift = measure_adapter_anchor_kl(
        model_id="Qwen/Qwen3-1.7B",
        adapter_type="lora",
        adapter_path=str(ad),
        task_name="tpl1_novel_dsl",
        anchor_limit=256,
        max_new_tokens=64,
        seed=0,
    )
    drift_out.write_text(json.dumps(drift, indent=2) + "\n", encoding="utf-8")
tv_base = float(drift.get("tv_vs_base", 0.0))
task = get_task("tpl1_novel_dsl")
summary_path = test_dir / "summary.json"
summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}
manifest_sha = summary.get("manifest_sha256")
if hasattr(task, "split_manifest_and_splits"):
    manifest, all_splits = task.split_manifest_and_splits(seed=0)
    manifest_sha = manifest_sha or manifest.get("manifest_sha256")
else:
    all_splits = task.splits(seed=0)
rows = select_split_examples(all_splits["test"], limit=500, seed=0)
cone = str(
    build_eval_cone(
        task,
        manifest_sha256=manifest_sha,
        test_rows=rows,
        eval_config={"split": "test", "limit": 500, "seed": 0},
    )["blake3"]
)
metrics = measure_certificate_metrics(
    ad,
    anchor_kl=float(drift["anchor_kl"]),
    max_logit_shift=float(drift.get("max_logit_shift", 0.0)),
    kl_budget=0.430336,
    eta_spectral_max=1.0,
    extra={
        "drift_envelope": "total_tv_le_measured_chain",
        "per_round_tv": tv_base,
        "tv_vs_base": tv_base,
        "per_round_tv_cap": 0.068,
        "total_drift_tv_cap": 0.205,
        "rounds_completed": 1,
        "max_rounds": 1,
        "n_anchors": int(drift.get("n_anchors", 256)),
        "eval_cone_blake3": cone,
    },
)
(cert_dir / "certificate.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
generate_solution_lean(metrics, out_path=cert_dir / "Solution.lean")
print(json.dumps({"arm": "tpl1_1_7b", "tv_vs_base": tv_base, "spectral_pass": metrics["spectral_pass"]}))
PY

  python - "$evals/tpl1_base_test/eval.jsonl" "$evals/tpl1_1_7b_test/eval.jsonl" "$evals/tpl1_1_7b_drift.json" "$evals/tpl1_1_7b_promotion.json" <<'PY'
import json
import sys
from pathlib import Path
from durer.train.gate import promotion_decision

base_j, cand_j, drift_j, promo_out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
drift = json.loads(drift_j.read_text(encoding="utf-8"))
res = promotion_decision(
    base_j,
    cand_j,
    anchor_kl=float(drift["anchor_kl"]),
    max_logit_shift=float(drift.get("max_logit_shift", 0.0)),
    anchor_kl_source="measured",
    z_threshold=2.0,
    kl_budget=0.430336,
    min_n=30,
)
res["task"] = "tpl1_novel_dsl"
promo_out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
PY

  python -m durer.cli trialproof-export \
    --base-summary "$evals/tpl1_base_test/summary.json" \
    --cand-summary "$evals/tpl1_1_7b_test/summary.json" \
    --promotion "$evals/tpl1_1_7b_promotion.json" \
    --drift "$evals/tpl1_1_7b_drift.json" \
    --region CN \
    --lab "Alibaba Qwen" \
    --tier-class tier1_edge_1_4b \
    --regime rlvr \
    --track open-v1 \
    --model-variant base \
    --params-b 1.7 \
    --license Apache-2.0 \
    --run-id "qwen3-1.7b_tpl1-cispo_v2-turbo-r2" \
    --out "$evals/tpl1_1_7b_trialproof.json"
  echo "V2_TPL1_OK"
}

note "=== session start: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo 'no GPU')"
preflight_or_exit
step v2-cispo-1_7b run_v2_cispo
step v2-sdpo-1_7b run_v2_sdpo
step v2-eval-and-cert run_v2_eval_and_cert
step v2-tpl1-1_7b run_v2_tpl1
finish
