#!/usr/bin/env bash
# Resumable, crash-safe 23-model CN / US / EU trialproof standard-v1 launch sweep (Option B).
# Strictly isolated under $OUT_ROOT/campaign-trialproof-16 and $OUT_ROOT/trialproof-16.
# Auto-selects:
#   - VRAM >= 72000 MiB (A100 80 GB / H100): all (Tier 1 + Tier 3 flagships + Tier 2, 23 models)
#   - VRAM >= 36000 MiB (A100 40 GB):        tier1_tier2 (Tier 1 + Tier 2, 20 models)
#   - VRAM <  36000 MiB (L4 24 GB):          tier1 (10 models, <= 16 GB)
set -uo pipefail
export PYTHONUNBUFFERED=1

OUT_ROOT="${OUT_ROOT:-/content/drive/MyDrive/durer-runs}"
CAMP="$OUT_ROOT/campaign-trialproof-16"
RUNS="$OUT_ROOT/trialproof-16"
STATUS="$CAMP/STATUS.txt"
mkdir -p "$CAMP" "$RUNS"

DOMAIN="${DOMAIN:-tpl1_novel_dsl}"
OBJECTIVE="${OBJECTIVE:-sdpo}"
STEPS="${STEPS:-30}"
LIMIT="${LIMIT:-500}"
TIER="${TIER:-auto}"
LR="${LR:-8e-5}"
KL_BETA="${KL_BETA:-0.05}"
SDPO_BETA="${SDPO_BETA:-0.25}"
TV_CAP="${TV_CAP:-0.068}"
KL_CAP="${KL_CAP:-0.430336}"

ts() { date -u '+%Y-%m-%d %H:%M'; }
note() { echo "$(ts) $*" | tee -a "$STATUS"; }

detect_vram_mib() {
  local vram
  vram=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -n1 | tr -d '[:space:]')
  if [[ "$vram" =~ ^[0-9]+$ ]]; then
    echo "$vram"
  else
    echo "0"
  fi
}

clear_hf_cache() {
  rm -rf "${HF_HOME:-$HOME/.cache/huggingface}/hub/models--"* 2>/dev/null || true
}

preflight_or_exit() {
  note "START preflight"
  local log="$CAMP/preflight.log"
  {
    nvidia-smi -L || { echo "NO_GPU"; exit 1; }
    python - "$DOMAIN" <<'PY'
import sys
import torch
import transformers
import peft
from durer.tasks import get_task
from durer.train.device import configure_pad_token, load_causal_lm, resolve_lora_target_modules
from durer.train.gate import resolve_regime_drift_caps

domain = sys.argv[1]
task = get_task(domain)
if hasattr(task, "split_manifest_and_splits"):
    manifest, splits = task.split_manifest_and_splits(seed=0)
    msha = manifest.get("manifest_sha256")
else:
    splits = task.splits(seed=0)
    msha = None
assert msha and len(msha) == 64, f"Expected 64-hex manifest_sha256 for {domain}, got {msha!r}"
assert len(splits["test"]) > 0, f"Empty test split for {domain}"
caps = resolve_regime_drift_caps("rlvr")
print(
    f"PREFLIGHT_DEPS torch={torch.__version__} transformers={transformers.__version__} "
    f"peft={peft.__version__} domain={domain} manifest={msha[:12]}... "
    f"test_n={len(splits['test'])} kl_budget={caps['kl_budget']}"
)
_ = (configure_pad_token, load_causal_lm, resolve_lora_target_modules)
PY
  } > "$log" 2>&1
  if [ $? -ne 0 ]; then
    tail -n 30 "$log" | tee -a "$STATUS"
    note "PREFLIGHT_FAILED (see campaign-trialproof-16/preflight.log)"
    exit 1
  fi
  tail -n 5 "$log" | tee -a "$STATUS"
  note "PREFLIGHT_OK. The 23-model trialproof Option B sweep is starting; it is safe to leave it alone."
}

step() {
  local name="$1"
  shift
  local marker="$CAMP/${name}.done"
  local log="$CAMP/${name}.log"
  if [ -f "$marker" ]; then
    note "SKIP $name (already done)"
    return 0
  fi
  local t0 try rc=1
  t0=$(date +%s)
  for try in 1 2; do
    note "START $name (try $try)"
    ( "$@" ) > "$log" 2>&1
    rc=$?
    if [ "$rc" -eq 0 ]; then
      touch "$marker"
      local mins=$(( ($(date +%s) - t0) / 60 ))
      note "DONE $name (${mins} min)"
      return 0
    fi
    tail -n 15 "$log" >> "$STATUS"
    clear_hf_cache
  done
  note "FAIL $name (see campaign-trialproof-16/${name}.log)"
  return 0
}

run_model_trial() {
  local model_id="$1"
  local slug="$2"
  local region="$3"
  local lab="$4"
  local tier_class="$5"
  local variant="$6"
  local params_b="$7"
  local license_id="$8"
  local mroot="$RUNS/$slug"
  mkdir -p "$mroot"

  local eval_batch=32
  local anchor_micro=2
  local rollout_batch=16
  if [ "$tier_class" = "tier2_workstation_7_9b" ]; then
    eval_batch=16
    anchor_micro=1
    rollout_batch=8
  elif [ "$tier_class" = "tier3_flagship_20_26b" ]; then
    eval_batch=8
    anchor_micro=1
    rollout_batch=4
  fi

  echo "=== [$region] $model_id ($tier_class, $variant, ${params_b}B, $license_id, eval_bs=$eval_batch) ==="
  set -e
  trap clear_hf_cache EXIT

  python -m durer.train.eval_gsm8k \
    --task "$DOMAIN" --split test --limit "$LIMIT" --seed 0 --split-seed 0 \
    --model "$model_id" --batch-size "$eval_batch" --max-new-tokens 192 --resume \
    --out "$mroot/base_test"

  python -m durer.train.grpo \
    --task "$DOMAIN" --model "$model_id" --adapter-type lora \
    --objective "$OBJECTIVE" --optimizer muon_ogd --rank 16 \
    --lr "$LR" --kl-beta "$KL_BETA" --sdpo-beta "$SDPO_BETA" \
    --steps "$STEPS" --prompts-per-step 4 --group-size 4 \
    --max-new-tokens 192 --micro-batch 1 --rollout-batch-size "$rollout_batch" \
    --min-kept-groups 2 --max-resample-rounds 3 \
    --kl-every 10 --save-every 10 --stop-on-kl-cap "$KL_CAP" --stop-on-tv-cap "$TV_CAP" \
    --gradient-checkpointing --seed 0 --resume \
    --out "$mroot/train"

  local eval_adapter="$mroot/train/final"
  if [ -d "$mroot/train/best_in_budget" ] && [ -n "$(ls -A "$mroot/train/best_in_budget" 2>/dev/null)" ]; then
    eval_adapter="$mroot/train/best_in_budget"
    echo "ADAPTER_SELECTED=best_in_budget ($eval_adapter)"
  else
    echo "ADAPTER_SELECTED=final ($eval_adapter)"
  fi

  python -m durer.train.eval_gsm8k \
    --task "$DOMAIN" --split test --limit "$LIMIT" --seed 0 --split-seed 0 \
    --model "$model_id" --adapter-type lora --adapter "$eval_adapter" \
    --batch-size "$eval_batch" --max-new-tokens 192 --resume \
    --out "$mroot/cand_test"

  python - "$model_id" "$DOMAIN" "$eval_adapter" \
    "$mroot/base_test/eval.jsonl" "$mroot/cand_test/eval.jsonl" \
    "$mroot/drift.json" "$mroot/promotion.json" "$anchor_micro" <<'PY'
import json
import sys
from pathlib import Path
from durer.train.gate import promotion_decision, resolve_regime_drift_caps
from durer.train.kl import measure_adapter_anchor_kl

model_id, domain = sys.argv[1], sys.argv[2]
ad, base_j, cand_j, drift_p, promo_p = map(Path, sys.argv[3:8])
anchor_micro = int(sys.argv[8])
caps = resolve_regime_drift_caps("rlvr")

if drift_p.is_file() and drift_p.stat().st_size > 0:
    drift = json.loads(drift_p.read_text(encoding="utf-8"))
else:
    drift = measure_adapter_anchor_kl(
        model_id=model_id,
        adapter_type="lora",
        adapter_path=str(ad),
        task_name=domain,
        anchor_limit=256,
        max_new_tokens=64,
        micro_batch=anchor_micro,
        seed=0,
    )
    drift_p.write_text(json.dumps(drift, indent=2) + "\n", encoding="utf-8")

promo = promotion_decision(
    base_j,
    cand_j,
    anchor_kl=float(drift["anchor_kl"]),
    max_logit_shift=float(drift.get("max_logit_shift", 0.0)),
    anchor_kl_source="measured",
    z_threshold=2.0,
    kl_budget=float(caps["kl_budget"]),
    min_n=30,
    tv_vs_base=float(drift["tv_vs_base"]) if drift.get("tv_vs_base") is not None else None,
    tv_cap=float(caps["per_round_tv_cap"]),
)
promo["drift_regime"] = "rlvr"
promo["kl_budget_source"] = f"regime 'rlvr' preset ({caps['kl_budget']} nats)"
promo["task"] = domain
promo["selected_adapter"] = ad.name
promo_p.write_text(json.dumps(promo, indent=2) + "\n", encoding="utf-8")
print(json.dumps({"model": model_id, "delta": promo["delta"], "anchor_kl": drift["anchor_kl"], "tv_vs_base": drift.get("tv_vs_base"), "promote": promo["promote"]}))
PY

  python -m durer.cli trialproof-export \
    --base-summary "$mroot/base_test/summary.json" \
    --cand-summary "$mroot/cand_test/summary.json" \
    --promotion "$mroot/promotion.json" \
    --drift "$mroot/drift.json" \
    --region "$region" \
    --lab "$lab" \
    --tier-class "$tier_class" \
    --regime rlvr \
    --track standard-v1 \
    --model-variant "$variant" \
    --params-b "$params_b" \
    --license "$license_id" \
    --run-id "${slug}_${DOMAIN}_standard-v1" \
    --out "$mroot/trialproof.json"

  echo "MODEL_OK $slug"
}

VRAM_MIB=$(detect_vram_mib)
if [ "$TIER" = "auto" ]; then
  if [ "$VRAM_MIB" -ge 72000 ]; then
    EFFECTIVE_TIER="all"
  elif [ "$VRAM_MIB" -ge 36000 ]; then
    EFFECTIVE_TIER="tier1_tier2"
  else
    EFFECTIVE_TIER="tier1"
  fi
else
  EFFECTIVE_TIER="$TIER"
fi

note "=== session start: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo 'no GPU') (${VRAM_MIB} MiB) tier=$EFFECTIVE_TIER domain=$DOMAIN objective=$OBJECTIVE steps=$STEPS ==="
if [ "$EFFECTIVE_TIER" = "tier1_tier2" ]; then
  note "NOTE: VRAM < 72 GB; running Tier 1 (skipping .done) + Tier 2 (10 models). Tier 3 (Inkling-2-Mini, gpt-oss-20b) needs an 80 GB A100 or TIER=tier3."
fi
preflight_or_exit

TIER1_MODELS=(
  "HuggingFaceTB/SmolLM3-3B-Base|smollm3-3b-base|US|Hugging Face|tier1_edge_1_4b|base|3.0|Apache-2.0"
  "HuggingFaceTB/SmolLM3-3B|smollm3-3b|US|Hugging Face|tier1_edge_1_4b|instruct|3.0|Apache-2.0"
  "mistralai/Ministral-3-3B-Instruct-2512|ministral-3-3b-instruct-2512|EU|Mistral AI|tier1_edge_1_4b|instruct|3.0|Apache-2.0"
  "microsoft/Phi-4-mini-instruct|phi-4-mini-instruct|US|Microsoft|tier1_edge_1_4b|instruct|3.8|MIT"
  "Qwen/Qwen3.5-4B-Base|qwen3.5-4b-base|CN|Alibaba Qwen|tier1_edge_1_4b|base|4.0|Apache-2.0"
  "Qwen/Qwen3.5-4B|qwen3.5-4b|CN|Alibaba Qwen|tier1_edge_1_4b|instruct|4.0|Apache-2.0"
  "google/gemma-4-E4B|gemma-4-e4b|US|Google|tier1_edge_1_4b|base|4.0|Apache-2.0"
  "google/gemma-4-E4B-it|gemma-4-e4b-it|US|Google|tier1_edge_1_4b|instruct|4.0|Apache-2.0"
  "Qwen/Qwen3-0.6B|qwen3-0.6b|CN|Alibaba Qwen|tier1_edge_1_4b|base|0.6|Apache-2.0"
  "Qwen/Qwen3-1.7B|qwen3-1.7b|CN|Alibaba Qwen|tier1_edge_1_4b|base|1.7|Apache-2.0"
)

TIER3_MODELS=(
  "thinkingmachines/Inkling-2-Mini-Base|inkling-2-mini-base|US|Thinking Machines Lab|tier3_flagship_20_26b|base|26.4|Apache-2.0"
  "thinkingmachines/Inkling-2-Mini|inkling-2-mini|US|Thinking Machines Lab|tier3_flagship_20_26b|instruct|26.4|Apache-2.0"
  "openai/gpt-oss-20b|gpt-oss-20b|US|OpenAI|tier3_flagship_20_26b|instruct|20.9|Apache-2.0"
)

TIER2_MODELS=(
  "google/gemma-4-12B|gemma-4-12b|US|Google|tier2_workstation_7_9b|base|12.0|Apache-2.0"
  "google/gemma-4-12B-it|gemma-4-12b-it|US|Google|tier2_workstation_7_9b|instruct|12.0|Apache-2.0"
  "swiss-ai/Apertus-8B-2509|apertus-8b-2509|EU|Swiss AI|tier2_workstation_7_9b|base|8.0|Apache-2.0"
  "swiss-ai/Apertus-8B-Instruct-2509|apertus-8b-instruct-2509|EU|Swiss AI|tier2_workstation_7_9b|instruct|8.0|Apache-2.0"
  "Qwen/Qwen3.5-9B-Base|qwen3.5-9b-base|CN|Alibaba Qwen|tier2_workstation_7_9b|base|9.0|Apache-2.0"
  "Qwen/Qwen3.5-9B|qwen3.5-9b|CN|Alibaba Qwen|tier2_workstation_7_9b|instruct|9.0|Apache-2.0"
  "Qwen/Qwen3-8B|qwen3-8b|CN|Alibaba Qwen|tier2_workstation_7_9b|base|8.0|Apache-2.0"
  "allenai/Olmo-3-1025-7B|olmo-3-1025-7b|US|AllenAI|tier2_workstation_7_9b|base|7.0|Apache-2.0"
  "ibm-granite/granite-4.2-8b|granite-4.2-8b|US|IBM|tier2_workstation_7_9b|instruct|8.0|Apache-2.0"
  "mistralai/Ministral-3-8B-Instruct-2512|ministral-3-8b-instruct-2512|EU|Mistral AI|tier2_workstation_7_9b|instruct|8.0|Apache-2.0"
)

QUEUE=()
if [ "$EFFECTIVE_TIER" = "tier1" ] || [ "$EFFECTIVE_TIER" = "tier1_tier2" ] || [ "$EFFECTIVE_TIER" = "all" ]; then
  QUEUE+=("${TIER1_MODELS[@]}")
fi
if [ "$EFFECTIVE_TIER" = "tier3" ] || [ "$EFFECTIVE_TIER" = "all" ]; then
  QUEUE+=("${TIER3_MODELS[@]}")
fi
if [ "$EFFECTIVE_TIER" = "tier2" ] || [ "$EFFECTIVE_TIER" = "tier1_tier2" ] || [ "$EFFECTIVE_TIER" = "all" ]; then
  QUEUE+=("${TIER2_MODELS[@]}")
fi

for ENTRY in "${QUEUE[@]}"; do
  IFS='|' read -r MODEL SLUG REGION LAB TIER_CLASS VARIANT PARAMS_B LICENSE_ID <<< "$ENTRY"
  step "$SLUG" run_model_trial "$MODEL" "$SLUG" "$REGION" "$LAB" "$TIER_CLASS" "$VARIANT" "$PARAMS_B" "$LICENSE_ID"
done

DONE_COUNT=$(find "$CAMP" -maxdepth 1 -name '*.done' | wc -l | tr -d '[:space:]')
FAIL_COUNT=$(grep -c ' FAIL ' "$STATUS" 2>/dev/null || true)
FAIL_COUNT=${FAIL_COUNT:-0}
bash scripts/colab/run_job.sh bundle || true
note "TRIALPROOF_16_FINISHED: done=$DONE_COUNT fail=$FAIL_COUNT tier=$EFFECTIVE_TIER. Results: durer-runs/durer-results.zip"
