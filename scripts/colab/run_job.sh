#!/usr/bin/env bash
set -euo pipefail
export PYTHONUNBUFFERED=1

if [ $# -lt 1 ]; then
  echo "Usage: bash scripts/colab/run_job.sh <job> [extra args]" >&2
  exit 2
fi

JOB="$1"
shift

# Preserve Colab's preinstalled CUDA torch while installing pinned training dependencies.
pip install -q -r scripts/colab/requirements-colab.txt
pip install -q -e . --no-deps

nvidia-smi || true
python -c "import torch; cuda=torch.cuda.is_available(); print('torch:', torch.__version__, 'cuda:', cuda, 'bf16:', torch.cuda.is_bf16_supported() if cuda else False)"

if [ -z "${OUT_ROOT:-}" ]; then
  if [ -d /content/drive/MyDrive ]; then
    OUT_ROOT="/content/drive/MyDrive/durer-runs"
  else
    OUT_ROOT="/content/durer-runs"
  fi
fi
mkdir -p "$OUT_ROOT"
echo "OUT_ROOT=$OUT_ROOT"

case "$JOB" in
  eval-base-0.6b)
    python -m durer.train.eval_gsm8k \
      --model Qwen/Qwen3-0.6B \
      --limit 500 --seed 0 --batch-size 32 --resume \
      --out "$OUT_ROOT/eval/colab-qwen3-0.6b-base" \
      "$@"
    ;;
  eval-tinylora-0.6b)
    ADAPTER_NAME="${ADAPTER_NAME:-tinylora-u13}"
    python -m durer.train.eval_gsm8k \
      --model Qwen/Qwen3-0.6B \
      --limit 500 --seed 0 --batch-size 32 --resume \
      --adapter-type tinylora \
      --adapter-json "${ADAPTER_JSON:?ADAPTER_JSON must be set}" \
      --out "$OUT_ROOT/eval/colab-qwen3-0.6b-${ADAPTER_NAME}" \
      "$@"
    ;;
  eval-base-1.7b)
    python -m durer.train.eval_gsm8k \
      --model Qwen/Qwen3-1.7B \
      --limit 500 --seed 0 --batch-size 32 --resume \
      --out "$OUT_ROOT/eval/colab-qwen3-1.7b-base" \
      "$@"
    ;;
  gate)
    ADAPTER_NAME="${ADAPTER_NAME:-tinylora-u13}"
    python -m durer.train.gate \
      --base "$OUT_ROOT/eval/colab-qwen3-0.6b-base/eval.jsonl" \
      --cand "$OUT_ROOT/eval/colab-qwen3-0.6b-${ADAPTER_NAME}/eval.jsonl" \
      --anchor-kl "${ANCHOR_KL:?ANCHOR_KL must be set}" \
      "$@"
    cp "$OUT_ROOT/eval/colab-qwen3-0.6b-${ADAPTER_NAME}/promotion.json" \
      "$OUT_ROOT/eval/promotion-${ADAPTER_NAME}.json"
    cat "$OUT_ROOT/eval/promotion-${ADAPTER_NAME}.json"
    ;;
  grpo-0.6b)
    python -m durer.train.grpo \
      --model Qwen/Qwen3-0.6B \
      --adapter-type "${ADAPTER_TYPE:-tinylora}" \
      --u 13 --rank "${RANK:-8}" --lr "${LR:-5e-4}" \
      --steps "${STEPS:-80}" --prompts-per-step "${PPS:-8}" \
      --group-size 8 --max-new-tokens "${MAX_NEW:-320}" \
      --micro-batch "${MICRO:-8}" --kl-beta "${KL_BETA:-0.1}" \
      --lr-decay "${LR_DECAY:-cosine}" --kl-every 10 --save-every 10 \
      --max-wall-min "${MAX_WALL:-150}" --resume \
      --out "$OUT_ROOT/grpo/${RUN_NAME:?RUN_NAME must be set}" \
      "$@"
    ;;
  eval-gate-run)
    RUN_DIR="$OUT_ROOT/grpo/${RUN_NAME:?RUN_NAME must be set}"
    ADAPTER_TYPE="${ADAPTER_TYPE:-tinylora}"
    eval "$(python -m durer.train.select_checkpoint --run-dir "$RUN_DIR" --shell)"
    BASE_JSONL="$OUT_ROOT/eval/colab-qwen3-0.6b-base/eval.jsonl"
    if [ "${SEL_STEP}" != "none" ]; then
      SEL_OUT="$OUT_ROOT/eval/colab-qwen3-0.6b-${RUN_NAME}-step${SEL_STEP}"
      python -m durer.train.eval_gsm8k \
        --model Qwen/Qwen3-0.6B \
        --limit 500 --seed 0 --batch-size 32 --resume \
        --adapter-type "$ADAPTER_TYPE" \
        --adapter "$SEL_ADAPTER" \
        --out "$SEL_OUT"
      python -m durer.train.gate \
        --base "$BASE_JSONL" \
        --cand "$SEL_OUT/eval.jsonl" \
        --anchor-kl "$SEL_ANCHOR_KL"
      echo "=== PROMOTION (${RUN_NAME}-step${SEL_STEP}) ==="
      cat "$SEL_OUT/promotion.json"
    else
      echo "SEL_STEP=none (no step checkpoint within KL budget)"
    fi
    FINAL_OUT="$OUT_ROOT/eval/colab-qwen3-0.6b-${RUN_NAME}-final"
    python -m durer.train.eval_gsm8k \
      --model Qwen/Qwen3-0.6B \
      --limit 500 --seed 0 --batch-size 32 --resume \
      --adapter-type "$ADAPTER_TYPE" \
      --adapter "$FINAL_ADAPTER" \
      --out "$FINAL_OUT"
    if [ -n "$FINAL_ANCHOR_KL" ]; then
      python -m durer.train.gate \
        --base "$BASE_JSONL" \
        --cand "$FINAL_OUT/eval.jsonl" \
        --anchor-kl "$FINAL_ANCHOR_KL"
    else
      python -m durer.train.gate \
        --base "$BASE_JSONL" \
        --cand "$FINAL_OUT/eval.jsonl"
    fi
    echo "=== PROMOTION (${RUN_NAME}-final) ==="
    cat "$FINAL_OUT/promotion.json"
    ;;
  loop)
    python -m durer.cli loop \
      --config "${LOOP_CONFIG:-configs/loop_text2sql_lora.yaml}" \
      --out-root "$OUT_ROOT/loop" \
      --resume \
      "$@"
    ;;
  loop-text2sql)
    python -m durer.cli loop \
      --config configs/loop_text2sql_lora.yaml \
      --out-root "$OUT_ROOT/loop" \
      --all-seeds \
      --resume \
      "$@"
    ;;
  loop-text2sql-dapo)
    python -m durer.cli loop \
      --config configs/loop_text2sql_dapo.yaml \
      --out-root "$OUT_ROOT/loop" \
      --all-seeds \
      --resume \
      "$@"
    ;;
  loop-text2sql-sft)
    python -m durer.cli loop \
      --config configs/loop_text2sql_sft.yaml \
      --out-root "$OUT_ROOT/loop" \
      --all-seeds \
      --resume \
      "$@"
    ;;
  loop-text2sql-rft-0.6b)
    python -m durer.cli loop \
      --config configs/loop_text2sql_rft_0_6b.yaml \
      --out-root "$OUT_ROOT/loop" \
      --all-seeds \
      --resume \
      "$@"
    ;;
  loop-text2sql-sft-0.6b)
    python -m durer.cli loop \
      --config configs/loop_text2sql_sft_0_6b.yaml \
      --out-root "$OUT_ROOT/loop" \
      --all-seeds \
      --resume \
      "$@"
    ;;
  loop-text2sql-rft-kl)
    python -m durer.cli loop \
      --config configs/loop_text2sql_rft_0_6b_kl.yaml \
      --out-root "$OUT_ROOT/loop" \
      --all-seeds \
      --resume \
      "$@"
    ;;
  loop-gsm8k)
    python -m durer.cli loop \
      --config configs/loop_gsm8k_lora.yaml \
      --out-root "$OUT_ROOT/loop" \
      --all-seeds \
      --resume \
      "$@"
    ;;
  loop-v03-multiround)
    python -m durer.cli loop \
      --config configs/loop_multiround_v03_0_6b.yaml \
      --out-root "$OUT_ROOT/loop" \
      --resume \
      "$@"
    ;;
  bundle)
    (
      cd "$OUT_ROOT"
      rm -f /content/durer-results.zip
      {
        if [ -d eval ]; then
          find eval -type f \( -name '*.jsonl' -o -name '*.json' \) ! -path '*/adapter/*'
        fi
        if [ -d grpo ]; then
          find grpo -type f \
            \( -name 'metrics.jsonl' -o -name 'summary.json' -o -name 'selection.json' -o -path '*/final/*.json' \)
        fi
        if [ -d loop ]; then
          find loop -type f \( -name '*.json' -o -name '*.jsonl' -o -name 'Solution.lean' -o -name 'durer.receipt.sig' \)
        fi
      } | zip -@ /content/durer-results.zip
    )
    ls -lh /content/durer-results.zip
    ;;
  *)
    echo "Unknown job: $JOB" >&2
    exit 2
    ;;
esac
