#!/usr/bin/env bash
set -euo pipefail

if [ $# -lt 1 ]; then
  echo "Usage: bash scripts/colab/run_job.sh <job> [extra args]" >&2
  exit 2
fi

JOB="$1"
shift

# Preserve Colab's preinstalled CUDA torch while installing training dependencies.
pip install -q transformers accelerate peft datasets safetensors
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
  bundle)
    (cd "$OUT_ROOT" && zip -r /content/durer-results.zip eval -x '*/adapter/*')
    ls -lh /content/durer-results.zip
    ;;
  *)
    echo "Unknown job: $JOB" >&2
    exit 2
    ;;
esac
