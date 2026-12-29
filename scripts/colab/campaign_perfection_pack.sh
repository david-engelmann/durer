#!/usr/bin/env bash
# Additive Colab Pro+ perfection pack (strictly non-destructive to existing Drive artifacts):
#   1. Qwen/Qwen3-8B (Arm 1 klguard) re-run under tpl1-strict-v2 + tpl1_novel_dsl_v2 eval
#   2. mistralai/Ministral-3-8B-Instruct-2512 (klguard EU rescue, --stop-on-tv-cap 0.068)
#   3. Real schlieren weight-diff JSON snapshots over trained adapters in $OUT_ROOT
#
# All outputs go strictly to isolated subdirs:
#   - $OUT_ROOT/campaign-open-v1-strict
#   - $OUT_ROOT/trialproof-open-v1-strict
#   - $OUT_ROOT/schlieren-real-diffs
set -uo pipefail
export PYTHONUNBUFFERED=1

OUT_ROOT="${OUT_ROOT:-/content/drive/MyDrive/durer-runs}"
CAMP="$OUT_ROOT/campaign-open-v1-strict"
RUNS="$OUT_ROOT/trialproof-open-v1-strict"
DIFFS="$OUT_ROOT/schlieren-real-diffs"
STATUS="$CAMP/STATUS.txt"
mkdir -p "$CAMP" "$RUNS" "$DIFFS"

DOMAIN="${DOMAIN:-tpl1_novel_dsl_v2}"
OBJECTIVE="${OBJECTIVE:-sdpo}"
STEPS="${STEPS:-30}"
LIMIT="${LIMIT:-500}"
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
  note "START perfection-pack preflight"
  local log="$CAMP/preflight.log"
  {
    nvidia-smi -L || { echo "NO_GPU"; exit 1; }
    python - "$DOMAIN" <<'PY'
import sys
import torch
import transformers
import peft
from durer.tasks import get_task
from durer.tasks.tpl1_dsl import TrialproofDSLV2Task
from durer.train.gate import resolve_regime_drift_caps
from durer.train.grpo import should_stop_on_drift_caps

domain = sys.argv[1]
task = get_task(domain)
manifest, splits = task.split_manifest_and_splits(seed=0)
msha = manifest.get("manifest_sha256")
assert msha and len(msha) == 64, f"Bad manifest_sha256: {msha!r}"
assert should_stop_on_drift_caps(0.5, 0.05, 0.430336, 0.068) == (False, False, True)
caps = resolve_regime_drift_caps("rlvr")
print(
    f"PREFLIGHT_DEPS torch={torch.__version__} transformers={transformers.__version__} "
    f"peft={peft.__version__} domain={domain} manifest={msha[:12]}... "
    f"test_n={len(splits['test'])} kl_budget={caps['kl_budget']}"
)
_ = TrialproofDSLV2Task
PY
  } > "$log" 2>&1
  if [ $? -ne 0 ]; then
    tail -n 30 "$log" | tee -a "$STATUS"
    note "PREFLIGHT_FAILED (see campaign-open-v1-strict/preflight.log)"
    exit 1
  fi
  tail -n 5 "$log" | tee -a "$STATUS"
  note "PREFLIGHT_OK"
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
  note "FAIL $name (see campaign-open-v1-strict/${name}.log)"
  return 0
}

run_strict_trial() {
  local model_id="$1"
  local slug="$2"
  local region="$3"
  local lab="$4"
  local tier_class="$5"
  local variant="$6"
  local params_b="$7"
  local license_id="$8"
  local lr="$9"
  local max_new="${10}"
  local mroot="$RUNS/$slug"
  mkdir -p "$mroot"

  echo "=== [perfection/$region] $model_id ($tier_class, $variant, ${params_b}B, lr=$lr, domain=$DOMAIN) ==="
  set -e
  trap clear_hf_cache EXIT

  if [[ "$model_id" == *"Ministral-3-8B"* ]]; then
    python -c "import kernels; p = kernels.__version__.split('.')[:3]; assert (0, 18, 2) <= tuple(int(x) for x in p) < (0, 19, 0)" 2>/dev/null \
      || pip install -q "kernels==0.18.2"
  fi

  python -m durer.train.eval_gsm8k \
    --task "$DOMAIN" --split test --limit "$LIMIT" --seed 0 --split-seed 0 \
    --model "$model_id" --batch-size 16 --max-new-tokens "$max_new" --resume \
    --out "$mroot/base_test"

  python -m durer.train.grpo \
    --task "$DOMAIN" --model "$model_id" --adapter-type lora \
    --objective "$OBJECTIVE" --optimizer muon_ogd --rank 16 \
    --lr "$lr" --kl-beta "$KL_BETA" --sdpo-beta "$SDPO_BETA" \
    --steps "$STEPS" --prompts-per-step 4 --group-size 4 \
    --max-new-tokens "$max_new" --micro-batch 1 --rollout-batch-size 8 \
    --min-kept-groups 2 --max-resample-rounds 3 \
    --kl-every 5 --save-every 5 \
    --stop-on-kl-cap "$KL_CAP" --stop-on-tv-cap "$TV_CAP" \
    --gradient-checkpointing --seed 0 --resume \
    --out "$mroot/train"

  local eval_adapter="$mroot/train/final"
  if [ -d "$mroot/train/best_in_budget" ] && [ -n "$(ls -A "$mroot/train/best_in_budget" 2>/dev/null)" ]; then
    eval_adapter="$mroot/train/best_in_budget"
    echo "ADAPTER_SELECTED=best_in_budget ($eval_adapter)"
  fi

  python -m durer.train.eval_gsm8k \
    --task "$DOMAIN" --split test --limit "$LIMIT" --seed 0 --split-seed 0 \
    --model "$model_id" --adapter-type lora --adapter "$eval_adapter" \
    --batch-size 16 --max-new-tokens "$max_new" --resume \
    --out "$mroot/cand_test"

  python - "$model_id" "$DOMAIN" "$eval_adapter" \
    "$mroot/base_test/eval.jsonl" "$mroot/cand_test/eval.jsonl" \
    "$mroot/drift.json" "$mroot/promotion.json" "$KL_CAP" "$TV_CAP" <<'PY'
import json
import sys
from pathlib import Path
from durer.train.gate import promotion_decision
from durer.train.kl import measure_adapter_anchor_kl

model_id, domain = sys.argv[1], sys.argv[2]
ad, base_j, cand_j, drift_p, promo_p = map(Path, sys.argv[3:8])
kl_cap, tv_cap = float(sys.argv[8]), float(sys.argv[9])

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
        micro_batch=1,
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
    kl_budget=kl_cap,
    min_n=30,
    tv_vs_base=float(drift["tv_vs_base"]) if drift.get("tv_vs_base") is not None else None,
    tv_cap=tv_cap,
)
promo["drift_regime"] = "rlvr"
promo["grader_version"] = "tpl1-v2"
promo["task"] = domain
promo["selected_adapter"] = ad.name
promo_p.write_text(json.dumps(promo, indent=2) + "\n", encoding="utf-8")
print(json.dumps({
    "model": model_id,
    "delta": promo["delta"],
    "anchor_kl": drift["anchor_kl"],
    "tv_vs_base": drift.get("tv_vs_base"),
    "promote": promo["promote"],
}))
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
    --track open-v1 \
    --model-variant "$variant" \
    --params-b "$params_b" \
    --license "$license_id" \
    --grader-version tpl1-v2 \
    --run-id "${slug}_${DOMAIN}_strict" \
    --out "$mroot/trialproof.json"

  echo "MODEL_OK $slug"
}

run_schlieren_real_diffs() {
  python - "$OUT_ROOT" "$DIFFS" <<'PY'
import json
import math
import sys
from pathlib import Path
from safetensors import safe_open
import torch

out_root = Path(sys.argv[1])
diffs_dir = Path(sys.argv[2])
diffs_dir.mkdir(parents=True, exist_ok=True)

candidates = sorted(out_root.glob("trialproof-open-v1/*/train/*/adapter_model.safetensors"))
candidates += sorted(out_root.glob("trialproof-open-v1-strict/*/train/*/adapter_model.safetensors"))
results = []

for st_path in candidates:
    run_slug = st_path.parents[2].name
    ckpt_name = st_path.parent.name
    if ckpt_name not in {"best_in_budget", "final"}:
        continue
    layer_stats = []
    frob_sq = 0.0
    with safe_open(str(st_path), framework="pt", device="cpu") as f:
        keys = sorted(f.keys())
        a_keys = [k for k in keys if ".lora_A." in k]
        for ak in a_keys:
            bk = ak.replace(".lora_A.", ".lora_B.")
            if bk not in keys:
                continue
            a = f.get_tensor(ak).float()
            b = f.get_tensor(bk).float()
            # Low-rank spectral norm & stable rank via QR (fast, exact on CPU!)
            qa, ra = torch.linalg.qr(a.T)
            qb, rb = torch.linalg.qr(b)
            s = torch.linalg.svdvals(rb @ ra.T)
            s_max = float(s[0].item()) if s.numel() else 0.0
            s_sq = float((s * s).sum().item())
            stable_rank = (s_sq / (s_max * s_max)) if s_max > 0 else 0.0
            frob_sq += s_sq
            layer_stats.append({
                "module": ak.replace(".lora_A.weight", ""),
                "spectral_norm": round(s_max, 6),
                "stable_rank": round(stable_rank, 4),
                "frobenius_norm": round(math.sqrt(s_sq), 6),
            })
    summary = {
        "schema": "schlieren-lora-geometry-v1",
        "run_slug": run_slug,
        "checkpoint": ckpt_name,
        "source_file": str(st_path.relative_to(out_root)),
        "layer_count": len(layer_stats),
        "global_frobenius_norm": round(math.sqrt(frob_sq), 6),
        "mean_stable_rank": round(
            sum(x["stable_rank"] for x in layer_stats) / len(layer_stats), 4
        ) if layer_stats else 0.0,
        "max_spectral_norm": round(
            max((x["spectral_norm"] for x in layer_stats), default=0.0), 6
        ),
        "layers": layer_stats,
    }
    out_file = diffs_dir / f"{run_slug}_{ckpt_name}_geometry.json"
    out_file.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    results.append(summary)
    print(f"GEOM_OK {run_slug}/{ckpt_name}: layers={len(layer_stats)} mean_sr={summary['mean_stable_rank']} max_spec={summary['max_spectral_norm']}")

(diffs_dir / "index.json").write_text(json.dumps({"count": len(results), "entries": results}, indent=2) + "\n", encoding="utf-8")
print(f"SCHLIEREN_REAL_DIFFS_DONE count={len(results)}")
PY
}

VRAM_MIB=$(detect_vram_mib)
note "=== perfection-pack start: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo 'no GPU') (${VRAM_MIB} MiB) domain=$DOMAIN ==="
preflight_or_exit

step "qwen3-8b-klguard-strict-v2" run_strict_trial \
  "Qwen/Qwen3-8B" "qwen3-8b-klguard-v2" "CN" "Alibaba Qwen" \
  "tier2_workstation_7_9b" "base" "8.0" "Apache-2.0" "8e-5" "192"

step "ministral-3-8b-klguard-eu" run_strict_trial \
  "mistralai/Ministral-3-8B-Instruct-2512" "ministral-3-8b-klguard-v2" "EU" "Mistral AI" \
  "tier2_workstation_7_9b" "instruct" "8.0" "Apache-2.0" "8e-5" "192"

step "schlieren-real-diffs" run_schlieren_real_diffs

DONE_COUNT=$(find "$CAMP" -maxdepth 1 -name '*.done' | wc -l | tr -d '[:space:]')
FAIL_COUNT=$(grep -c ' FAIL ' "$STATUS" 2>/dev/null || true)
FAIL_COUNT=${FAIL_COUNT:-0}
note "PERFECTION_PACK_FINISHED: done=$DONE_COUNT fail=$FAIL_COUNT"
