#!/usr/bin/env bash
# Durer v2.0 Compound Campaign (NVIDIA L4):
#   1. v2-spider-transfer: External Spider SQL transfer (n=500, fixed HF validation-only loader)
#      comparing Qwen3-1.7B base vs v2-turbo-r2/sdpo_1_7b/train/final (greedy + repair_turns=1).
#   2. v2-sdpo-compound-1_7b: 3-round SDPO + MuonOGD + auto_codelora compounding loop on
#      text2sql_heldout (calibrated from v2-turbo-r2 winner: lr=8e-5, kl_beta=0.05, sdpo_beta=0.25).
#   3. v2-tpl1-sdpo-r2: Round 2 SDPO chained onto v2-turbo-r2/tpl1_1_7b/train/final via
#      --init-adapter, pushing zero-contamination tpl1_novel_dsl beyond 52.40% (208/0).
#
# Progress: $OUT_ROOT/campaign-v2-compound/STATUS.txt
set -uo pipefail

RUNS="${OUT_ROOT:?OUT_ROOT must be set}"
STATE="$RUNS/campaign-v2-compound"
OUT="$RUNS/v2-compound"
LOCAL="${LOCAL_ROOT:-/content}"
JOB=(bash scripts/colab/run_job.sh)
export OUT_ROOT
mkdir -p "$STATE" "$OUT"
rm -f "$LOCAL/campaign_finished"

# shellcheck source=scripts/colab/campaign_lib.sh
source scripts/colab/campaign_lib.sh

run_v2_spider_transfer() {
  set -euo pipefail
  local evals="$OUT/evals"
  local sdpo_ad="$RUNS/v2-turbo-r2/sdpo_1_7b/train/final"
  mkdir -p "$evals"

  python -m durer.train.eval_gsm8k \
    --task text2sql_spider --split test --limit 500 --seed 0 --split-seed 0 \
    --model Qwen/Qwen3-1.7B --batch-size 32 --max-new-tokens 256 --resume \
    --out "$evals/spider_base"

  if [ ! -d "$sdpo_ad" ]; then
    echo "ERROR: missing SDPO adapter at $sdpo_ad" >&2
    return 1
  fi

  python -m durer.train.eval_gsm8k \
    --task text2sql_spider --split test --limit 500 --seed 0 --split-seed 0 \
    --model Qwen/Qwen3-1.7B --adapter-type lora --adapter "$sdpo_ad" \
    --batch-size 32 --max-new-tokens 256 --resume \
    --out "$evals/spider_sdpo"

  python -m durer.train.eval_gsm8k \
    --task text2sql_spider --split test --limit 500 --seed 0 --split-seed 0 \
    --model Qwen/Qwen3-1.7B --adapter-type lora --adapter "$sdpo_ad" \
    --batch-size 32 --max-new-tokens 256 --repair-turns 1 --resume \
    --out "$evals/spider_sdpo_repair1"

  python - "$evals/spider_base/eval.jsonl" "$evals/spider_sdpo/eval.jsonl" "$RUNS/v2-turbo-r2/evals/sdpo_1_7b_drift.json" "$evals/spider_sdpo_promotion.json" <<'PY'
import json
import sys
from pathlib import Path
from durer.train.gate import promotion_decision

base_j, cand_j, drift_j, promo_out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
if drift_j.is_file():
    drift = json.loads(drift_j.read_text(encoding="utf-8"))
    anchor_kl = float(drift["anchor_kl"])
    max_shift = float(drift.get("max_logit_shift", 0.0))
    source = "measured"
else:
    anchor_kl = 0.0
    max_shift = 0.0
    source = "missing"
res = promotion_decision(
    base_j,
    cand_j,
    anchor_kl=anchor_kl,
    max_logit_shift=max_shift,
    anchor_kl_source=source,
    z_threshold=2.0,
    kl_budget=0.430336,
    min_n=30,
)
res["task"] = "text2sql_spider"
promo_out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
PY

  local drift_args=()
  if [ -f "$RUNS/v2-turbo-r2/evals/sdpo_1_7b_drift.json" ]; then
    drift_args=(--drift "$RUNS/v2-turbo-r2/evals/sdpo_1_7b_drift.json")
  fi
  python -m durer.cli trialproof-export \
    --base-summary "$evals/spider_base/summary.json" \
    --cand-summary "$evals/spider_sdpo/summary.json" \
    --promotion "$evals/spider_sdpo_promotion.json" \
    ${drift_args[@]+"${drift_args[@]}"} \
    --region CN \
    --lab "Alibaba Qwen" \
    --tier-class tier1_edge_1_4b \
    --regime rlvr \
    --track open-v1 \
    --model-variant base \
    --params-b 1.7 \
    --license Apache-2.0 \
    --run-id "qwen3-1.7b_spider-sdpo_v2-compound" \
    --out "$evals/spider_sdpo_trialproof.json"
  echo "V2_SPIDER_TRANSFER_OK"
}

run_v2_sdpo_compound() {
  set -euo pipefail
  python -m durer.cli loop \
    --config configs/loop_text2sql_1_7b_3round_sdpo_codelora.yaml \
    --out-root "$OUT/loop" \
    --resume
  echo "V2_SDPO_COMPOUND_OK"
}

run_v2_tpl1_sdpo_r2() {
  set -euo pipefail
  local parent_ad="$RUNS/v2-turbo-r2/tpl1_1_7b/train/final"
  local out="$OUT/tpl1_sdpo_r2"
  local evals="$OUT/evals"
  local ad="$out/train/final"
  mkdir -p "$out" "$evals"

  if [ ! -d "$parent_ad" ]; then
    echo "ERROR: missing TPL-1 parent adapter at $parent_ad" >&2
    return 1
  fi

  python -m durer.train.grpo \
    --task tpl1_novel_dsl \
    --model Qwen/Qwen3-1.7B \
    --adapter-type lora \
    --init-adapter "$parent_ad" \
    --objective sdpo \
    --optimizer muon_ogd \
    --rank 16 \
    --lr 0.00008 \
    --kl-beta 0.05 \
    --sdpo-beta 0.25 \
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
    --seed 1 \
    --resume \
    --out "$out/train"

  python -m durer.train.eval_gsm8k \
    --task tpl1_novel_dsl --split test --limit 500 --seed 0 --split-seed 0 \
    --model Qwen/Qwen3-1.7B --adapter-type lora --adapter "$ad" \
    --batch-size 64 --max-new-tokens 192 --resume \
    --out "$evals/tpl1_sdpo_r2_test"

  python -m durer.train.eval_gsm8k \
    --task tpl1_novel_dsl --split test --limit 500 --seed 0 --split-seed 0 \
    --model Qwen/Qwen3-1.7B --adapter-type lora --adapter "$ad" \
    --batch-size 64 --max-new-tokens 192 --repair-turns 1 --resume \
    --out "$evals/tpl1_sdpo_r2_test_repair1"

  python - "$ad" "$evals/tpl1_sdpo_r2_drift.json" "$evals/tpl1_sdpo_r2_cert" "$evals/tpl1_sdpo_r2_test" <<'PY'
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
        "rounds_completed": 2,
        "max_rounds": 2,
        "n_anchors": int(drift.get("n_anchors", 256)),
        "eval_cone_blake3": cone,
    },
)
(cert_dir / "certificate.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
generate_solution_lean(metrics, out_path=cert_dir / "Solution.lean")
print(json.dumps({"arm": "tpl1_sdpo_r2", "tv_vs_base": tv_base, "spectral_pass": metrics["spectral_pass"]}))
PY

  local base_eval="$RUNS/v2-turbo-r2/evals/tpl1_base_test"
  if [ ! -f "$base_eval/eval.jsonl" ]; then
    base_eval="$evals/tpl1_base_test"
    python -m durer.train.eval_gsm8k \
      --task tpl1_novel_dsl --split test --limit 500 --seed 0 --split-seed 0 \
      --model Qwen/Qwen3-1.7B --batch-size 64 --max-new-tokens 192 --resume \
      --out "$base_eval"
  fi

  python - "$base_eval/eval.jsonl" "$evals/tpl1_sdpo_r2_test/eval.jsonl" "$evals/tpl1_sdpo_r2_drift.json" "$evals/tpl1_sdpo_r2_promotion.json" <<'PY'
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
    --base-summary "$base_eval/summary.json" \
    --cand-summary "$evals/tpl1_sdpo_r2_test/summary.json" \
    --promotion "$evals/tpl1_sdpo_r2_promotion.json" \
    --drift "$evals/tpl1_sdpo_r2_drift.json" \
    --region CN \
    --lab "Alibaba Qwen" \
    --tier-class tier1_edge_1_4b \
    --regime rlvr \
    --track open-v1 \
    --model-variant base \
    --params-b 1.7 \
    --license Apache-2.0 \
    --run-id "qwen3-1.7b_tpl1-sdpo-r2_v2-compound" \
    --out "$evals/tpl1_sdpo_r2_trialproof.json"
  echo "V2_TPL1_SDPO_R2_OK"
}

note "=== session start: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo 'no GPU')"
preflight_or_exit
step v2-spider-transfer run_v2_spider_transfer
step v2-sdpo-compound-1_7b run_v2_sdpo_compound
step v2-tpl1-sdpo-r2 run_v2_tpl1_sdpo_r2
finish
