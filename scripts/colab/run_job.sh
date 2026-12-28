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
if ! python -c "import durer._native as n; assert hasattr(n, 'evaluate_sleep_trigger_json')" >/dev/null 2>&1; then
  if ! command -v cargo >/dev/null 2>&1; then
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
    export PATH="$HOME/.cargo/bin:$PATH"
  fi
  pip install -q "maturin>=1.8,<2.0"
  pip install -q -e . --no-deps --no-build-isolation
fi
python -c "import durer, durer._native; print('durer:', durer.__version__, 'native blake3:', durer._native.blake3_hex(b'durer')[:12])"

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
  loop-v06-multiround)
    python -m durer.cli loop \
      --config configs/loop_multiround_v06_0_6b.yaml \
      --out-root "$OUT_ROOT/loop" \
      --resume \
      "$@"
    ;;
  loop-v10-full)
    python -m durer.cli loop \
      --config configs/loop_v10_full_0_6b.yaml \
      --out-root "$OUT_ROOT/loop" \
      --resume \
      "$@"
    ;;
  loop-compound)
    # PR-047: 3 rounds x seeds 0,1, per-round drift policy, fresh test slice per gate.
    # CONFIG picks a schedule, e.g. configs/loop_text2sql_compound_x32.yaml (PR-077).
    python -m durer.cli loop \
      --config "${CONFIG:-configs/loop_text2sql_compound_0_6b.yaml}" \
      --out-root "$OUT_ROOT/loop" \
      --all-seeds \
      --resume \
      "$@"
    ;;
  campaign)
    # The whole unattended queue, resumable (scripts/colab/campaign.sh).
    OUT_ROOT="$OUT_ROOT" bash scripts/colab/campaign.sh
    ;;
  campaign-drift)
    # The second unattended queue: drift frontier and L4 teacher (scripts/colab/campaign_drift.sh).
    OUT_ROOT="$OUT_ROOT" bash scripts/colab/campaign_drift.sh
    ;;
  campaign-push)
    # The third queue: confirm drift_x32 on slice 6, then push the frontier (campaign_push.sh).
    OUT_ROOT="$OUT_ROOT" bash scripts/colab/campaign_push.sh
    ;;
  campaign-scale)
    # The fourth queue: 1.7B at the hot schedule and breaking saturation (campaign_scale.sh).
    OUT_ROOT="$OUT_ROOT" bash scripts/colab/campaign_scale.sh
    ;;
  campaign-launch)
    # Big-launch queue: PR-049/079 1.7B compound + 2,330-row final exam + PR-044 packages + live vLLM smoke.
    OUT_ROOT="$OUT_ROOT" bash scripts/colab/campaign_launch.sh
    ;;
  campaign-v2-turbo)
    # Durer v2.0 Turbo ablation: vLLM-synced CISPO vs SDPO + multi-turn repair + Spider + trialproof.
    OUT_ROOT="$OUT_ROOT" bash scripts/colab/campaign_v2_turbo.sh
    ;;
  campaign-v2-compound)
    # Durer v2.0 Compound queue: Spider transfer + 3-round SDPO CoDe-LoRA + TPL-1 Round 2 SDPO.
    OUT_ROOT="$OUT_ROOT" bash scripts/colab/campaign_v2_compound.sh
    ;;
  campaign-trialproof-16)
    # 23-model CN/US/EU trialproof standard-v1 launch sweep (auto-selects Tier 1 on L4, all on A100).
    OUT_ROOT="$OUT_ROOT" bash scripts/colab/campaign_trialproof_16.sh "$@"
    ;;
  campaign-trialproof-open-v1)
    # 8-run open-v1 follow-up ablation campaign (KL guard, LR rescue, Harmony/5x-LR Tier 3).
    OUT_ROOT="$OUT_ROOT" bash scripts/colab/campaign_trialproof_open_v1.sh "$@"
    ;;
  drift)
    # Anchor KL and TV drift of one adapter (ADAPTER) from its base model (MODEL), on the
    # gate's 512 anchors. With PARENT, also from that adapter (`tv_vs_parent`).
    python - "${ADAPTER:?ADAPTER must be set}" "$OUT_ROOT/drift/${NAME:?NAME must be set}.json" \
      "${MODEL:-Qwen/Qwen3-0.6B}" "${PARENT:-}" <<'PY'
import json
import sys
from pathlib import Path

from durer.train.kl import measure_adapter_anchor_kl

out = measure_adapter_anchor_kl(
    model_id=sys.argv[3],
    adapter_type="lora",
    adapter_path=sys.argv[1],
    task_name="text2sql_heldout",
    anchor_limit=512,
    max_new_tokens=64,
    seed=0,
    parent_adapter_path=sys.argv[4] or None,
)
Path(sys.argv[2]).parent.mkdir(parents=True, exist_ok=True)
Path(sys.argv[2]).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
print(json.dumps(out))
PY
    ;;
  retention)
    # Retention battery for one model or adapter: NAME, and optionally MODEL, ADAPTER, TASKS.
    # Default: gsm8k (500 test rows) and code_pytest (all 40). Pass TASKS="gsm8k code_pytest code_mbpp"
    # to include the 500-problem MBPP coding battery (PR-078b). Pair runs with `durer.train.arms evals`.
    ADAPTER_ARGS=()
    if [ -n "${ADAPTER:-}" ]; then
      ADAPTER_ARGS=(--adapter-type lora --adapter "$ADAPTER")
    fi
    for RTASK in ${TASKS:-gsm8k code_pytest}; do
      RLIMIT=500
      if [ "$RTASK" = code_pytest ]; then
        RLIMIT=40
      fi
      python -m durer.train.eval_gsm8k \
        --task "$RTASK" --split test --limit "$RLIMIT" --seed 0 \
        --model "${MODEL:-Qwen/Qwen3-0.6B}" ${ADAPTER_ARGS[@]+"${ADAPTER_ARGS[@]}"} \
        --batch-size "${BATCH:-64}" --resume \
        --out "$OUT_ROOT/retention/${NAME:?NAME must be set}/$RTASK" \
        "$@"
    done
    ;;
  exp)
    # One pre-registered experiment arm (dev only), then its comparison with the control.
    EXP="${EXP:?EXP must name a file in configs/experiments (without .yaml)}"
    CONTROL="$OUT_ROOT/loop/pr047_compound_qwen3_0_6b_text2sql_lora_r8"
    BASE_DEV="$CONTROL/seed_0/round_01/base_dev"
    ARM_DIR="$OUT_ROOT/loop/exp_$EXP"
    # The base model's dev eval is the same for every 0.6B arm and seed, so reuse it. Arms
    # on another model (ladder_*) or starting from a trained adapter (r4_*) have their own.
    if [ -f "$BASE_DEV/summary.json" ] && [[ "$EXP" != ladder_* && "$EXP" != r4_* ]]; then
      for SEED_N in 0 1 2; do
        DEST="$ARM_DIR/seed_$SEED_N/round_01"
        if [ ! -d "$DEST/base_dev" ]; then
          mkdir -p "$DEST" && cp -r "$BASE_DEV" "$DEST/base_dev"
        fi
      done
    fi
    python -m durer.cli loop \
      --config "configs/experiments/$EXP.yaml" \
      --out-root "$OUT_ROOT/loop" \
      --all-seeds \
      --resume \
      "$@"
    if [ "$EXP" != control_seed2 ] && [[ "$EXP" != ladder_* && "$EXP" != r4_* ]]; then
      python -m durer.train.arms runs --control "$CONTROL" --arm "$ARM_DIR" \
        --out "$ARM_DIR/comparison.json"
    fi
    ;;
  eval-dev)
    # Dev eval of any model or adapter: NAME, and optionally MODEL, ADAPTER, VOTE_N.
    VOTE_N="${VOTE_N:-1}"
    ADAPTER_ARGS=()
    if [ -n "${ADAPTER:-}" ]; then
      ADAPTER_ARGS=(--adapter-type lora --adapter "$ADAPTER")
    fi
    python -m durer.train.eval_gsm8k \
      --task text2sql_heldout --split dev --limit 2000 --seed 0 --split-seed 0 \
      --model "${MODEL:-Qwen/Qwen3-0.6B}" ${ADAPTER_ARGS[@]+"${ADAPTER_ARGS[@]}"} \
      --vote-n "$VOTE_N" --batch-size "${BATCH:-$((128 / VOTE_N))}" \
      --max-new-tokens 256 --resume \
      --out "$OUT_ROOT/eval-dev/${NAME:?NAME must be set}" \
      "$@"
    ;;
  soup)
    # PR-058: ADAPTERS="dir dir dir" (space separated). Merge, evaluate on dev, measure KL.
    SOUP_ROOT="$OUT_ROOT/soup"
    BASE_DEV="$OUT_ROOT/loop/pr047_compound_qwen3_0_6b_text2sql_lora_r8/seed_0/round_01/base_dev"
    read -r -a SOUP_INPUTS <<< "${ADAPTERS:?ADAPTERS must list the adapter folders}"
    for METHOD in plain ties dare; do
      SOUP="$SOUP_ROOT/$METHOD"
      python -m durer.train.merge soup --adapters "${SOUP_INPUTS[@]}" \
        --method "$METHOD" --rank 8 --out "$SOUP/adapter"
      NAME="soup-$METHOD" ADAPTER="$SOUP/adapter" bash "$0" eval-dev
      python -m durer.train.gate --task text2sql_heldout --adapter-type lora \
        --adapter "$SOUP/adapter" --seed 0 \
        --base "$BASE_DEV/eval.jsonl" --cand "$OUT_ROOT/eval-dev/soup-$METHOD/eval.jsonl"
    done
    ;;
  compare-dev)
    # Paired comparison of two dev evals: CONTROL and ARM are eval.jsonl paths.
    python -m durer.train.arms evals \
      --control "${CONTROL:?}" --arm "${ARM:?}" "$@"
    ;;
  confirm)
    # The one test read an experiment gets: NAME, SLICE (6-9), then arms.py options.
    python -m durer.train.arms confirm --root "$OUT_ROOT/loop" \
      --name "${NAME:?NAME must be set}" --slice "${SLICE:?SLICE must be set (6-9)}" \
      --batch-size 128 "$@"
    ;;
  rescore-vacuous)
    # CPU only: re-score saved text2sql gates without the rows a constant query passes.
    python scripts/colab/rescore_vacuous.py "$OUT_ROOT/loop" "$@"
    ;;
  lean-multiround)
    # Type-check the new MultiRoundEnvelope proof without a full DurerVerify build.
    if ! command -v lake >/dev/null 2>&1; then
      curl -sSfL https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh \
        | sh -s -- -y --default-toolchain none
      export PATH="$HOME/.elan/bin:$PATH"
    fi
    (cd formal_lean && lake exe cache get && lake build DurerVerify.MultiRoundEnvelope)
    ;;
  linux-ring0-smoke)
    SMOKE_LOG="$OUT_ROOT/linux_ring0_smoke.txt"
    WORK_DIR="/tmp/durer-colab-smoke"
    rm -rf "$WORK_DIR"
    mkdir -p "$WORK_DIR/bin" "$WORK_DIR/keys" "$WORK_DIR/cas" "$WORK_DIR/adapter"
    {
      echo "=== uname & hardware ==="
      uname -a
      echo "=== Downloading v0.5.0 x86_64 Rust binaries ==="
      curl -fsSL "https://github.com/david-engelmann/durer/releases/download/v0.5.0/durer-ring0-x86_64-unknown-linux-gnu.tar.gz" -o "$WORK_DIR/ring0.tar.gz"
      tar -xzf "$WORK_DIR/ring0.tar.gz" -C "$WORK_DIR/bin" --strip-components=1
      chmod +x "$WORK_DIR/bin"/*
      ls -lh "$WORK_DIR/bin"

      echo "=== durer-sandbox self-check (Colab kernel) ==="
      "$WORK_DIR/bin/durer-sandbox" self-check --canary-path /tmp/durer-canary || true

      echo "=== durer-cli arch ==="
      "$WORK_DIR/bin/durer-cli" arch --model Qwen/Qwen3-0.6B

      echo "=== End-to-End Ring-0 mock-vllm + commitd + cli commit/verify ==="
      "$WORK_DIR/bin/durer-commitd" keygen --out-dir "$WORK_DIR/keys"
      PUBKEY_HEX="$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["ring0_pubkey_hex"])' "$WORK_DIR/keys/keyring.pub.json")"

      MOCK_PORT="$(python -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1]); s.close()')"
      "$WORK_DIR/bin/durer-commitd" mock-vllm --listen "127.0.0.1:${MOCK_PORT}" > "$WORK_DIR/mock_vllm.log" 2>&1 &
      MOCK_PID=$!
      "$WORK_DIR/bin/durer-commitd" serve \
        --socket "$WORK_DIR/commitd.sock" \
        --vllm-url "http://127.0.0.1:${MOCK_PORT}" \
        --cas-dir "$WORK_DIR/cas" \
        --ledger "$WORK_DIR/commits.ledger.ndjson" \
        --keyring-dir "$WORK_DIR/keys" \
        --allowed-uids "$(id -u)" > "$WORK_DIR/commitd.log" 2>&1 &
      COMMITD_PID=$!
      trap 'kill "${COMMITD_PID}" "${MOCK_PID}" 2>/dev/null || true' EXIT

      for _ in $(seq 1 50); do
        [ -S "$WORK_DIR/commitd.sock" ] && break
        sleep 0.1
      done

      printf 'colab-ring0-smoke-v0.5.0\n' > "$WORK_DIR/adapter/smoke.safetensors"
      printf '{"promote":true,"z":3.1,"z_pass":true,"kl_pass":true,"anchor_kl":0.001}\n' > "$WORK_DIR/promotion.json"

      "$WORK_DIR/bin/durer-cli" attest-adapter \
        --adapter-dir "$WORK_DIR/adapter" \
        --adapter-id smoke_lora \
        --base-model Qwen/Qwen3-0.6B \
        --task text2sql \
        --promotion "$WORK_DIR/promotion.json"

      "$WORK_DIR/bin/durer-cli" commit \
        --socket "$WORK_DIR/commitd.sock" \
        --adapter-dir "$WORK_DIR/adapter" \
        --adapter-id smoke_lora \
        --target-model Qwen/Qwen3-0.6B \
        --lean-key "$WORK_DIR/keys/lean_witness_1.sk" \
        --mech-key "$WORK_DIR/keys/mech_witness_1.sk" \
        --ring0-pubkey-hex "$PUBKEY_HEX"

      "$WORK_DIR/bin/durer-cli" verify-receipt \
        --adapter-dir "$WORK_DIR/adapter" \
        --ring0-pubkey-hex "$PUBKEY_HEX" \
        --promotion "$WORK_DIR/promotion.json"

      kill "${COMMITD_PID}" "${MOCK_PID}" 2>/dev/null || true
      trap - EXIT
      echo "COLAB_LINUX_RING0_SMOKE_OK"
    } 2>&1 | tee "$SMOKE_LOG"
    ;;
  bundle)
    (
      cd "$OUT_ROOT"
      rm -f /content/durer-results.zip
      {
        if [ -f linux_ring0_smoke.txt ]; then
          echo linux_ring0_smoke.txt
        fi
        if [ -d eval ]; then
          find eval -type f \( -name '*.jsonl' -o -name '*.json' \) ! -path '*/adapter/*'
        fi
        if [ -d grpo ]; then
          find grpo -type f \
            \( -name 'metrics.jsonl' -o -name 'summary.json' -o -name 'selection.json' -o -path '*/final/*.json' \)
        fi
        for DIR in loop soup eval-dev confirm campaign campaign-drift campaign-push campaign-scale campaign-launch campaign-v2-turbo v2-turbo campaign-v2-turbo-r2 v2-turbo-r2 campaign-v2-compound v2-compound campaign-trialproof-16 trialproof-16 campaign-open-v1 trialproof-open-v1 final-exam packages retention drift; do
          if [ -d "$DIR" ]; then
            find "$DIR" -type f \( -name '*.json' -o -name '*.jsonl' -o -name '*.txt' -o -name '*.log' -o -name 'Solution.lean' -o -name 'durer.receipt.sig' \)
          fi
        done
      } | zip -@ /content/durer-results.zip
    )
    ls -lh /content/durer-results.zip
    ;;
  *)
    echo "Unknown job: $JOB" >&2
    exit 2
    ;;
esac
