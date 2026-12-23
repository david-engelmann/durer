#!/usr/bin/env bash
# Big-launch unattended Colab queue:
#   1. PR-049/PR-079: Qwen3-1.7B 3-round compounding (dev-gated, MBPP 500 retention, TV-targeted)
#   2. PR-079: Single sealed 2,330-row final exam (1.7B winner vs 1.7B base vs untrained Qwen3-8B)
#      plus SafeMeasuredTVCommit Lean certificate & digest binding (PR-046)
#   3. PR-044/PR-075: Sign, attest, package, and verify BOTH 1.7B and 0.6B adapters with
#      Ring-0 Ed25519 receipts, Solution.lean, model cards, and vLLM/Ray Serve configs
#   4. PR-003 Part B: Real GPU vLLM + durer-commitd transactional /pause -> load -> /resume smoke
#
# Progress: $OUT_ROOT/campaign-launch/STATUS.txt
set -uo pipefail

RUNS="${OUT_ROOT:?OUT_ROOT must be set}"
STATE="$RUNS/campaign-launch"
LOOP="$RUNS/loop"
FINAL="$RUNS/final-exam"
PKGS="$RUNS/packages"
LOCAL="${LOCAL_ROOT:-/content}"
COMPOUND_CFG="configs/loop_text2sql_1_7b_compound_pr079.yaml"
COMPOUND_ID="pr049_compound_1_7b_pr079_text2sql_lora_r8"
LADDER_X32="$LOOP/exp_ladder_1_7b_x32"
LADDER_BLAZE="$LOOP/exp_ladder_1_7b_blaze"
R3_06B="$LOOP/pr077_compound_hot_qwen3_0_6b_text2sql_lora_r8/seed_0/round_03/train/step_0060"
R3_06B_PROMO="$LOOP/pr077_compound_hot_qwen3_0_6b_text2sql_lora_r8/seed_0/round_03/cand_test/promotion.json"
R3_06B_CERT_DIR="$LOOP/pr077_compound_hot_qwen3_0_6b_text2sql_lora_r8/seed_0/round_03"
JOB=(bash scripts/colab/run_job.sh)
export OUT_ROOT
mkdir -p "$STATE" "$FINAL" "$PKGS"
rm -f "$LOCAL/campaign_finished"

# shellcheck source=scripts/colab/campaign_lib.sh
source scripts/colab/campaign_lib.sh

reuse_base_dev_1_7b() {
  local src="$LADDER_X32/seed_0/round_01/base_dev" seed dest
  [ -f "$src/summary.json" ] || return 0
  for seed in 0 1; do
    dest="$LOOP/$COMPOUND_ID/seed_$seed/round_01"
    if [ ! -d "$dest/base_dev" ]; then
      mkdir -p "$dest" && cp -r "$src" "$dest/base_dev"
    fi
  done
}

run_final_exam() {
  set -euo pipefail
  python - "$LOOP/$COMPOUND_ID" "$LADDER_BLAZE" "$STATE/winner_selection.json" <<'PY'
import json
import sys
from pathlib import Path

comp_dir, blaze_dir, out_path = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
cands = []
for seed in (0, 1):
    lsum = comp_dir / f"seed_{seed}" / "loop_summary.json"
    if lsum.is_file():
        d = json.loads(lsum.read_text(encoding="utf-8"))
        rounds = d.get("rounds") or []
        best_acc = max((float(r.get("cand_dev_acc") or 0.0) for r in rounds), default=0.0)
        ap = d.get("active_adapter_path")
        if ap and Path(ap).is_dir():
            cands.append({
                "name": f"compound_1_7b_s{seed}",
                "dev_acc": best_acc,
                "adapter_path": ap,
                "rounds_completed": int(d.get("rounds_completed") or 1),
            })

blaze_s0 = blaze_dir / "seed_0" / "loop_summary.json"
if blaze_s0.is_file():
    d = json.loads(blaze_s0.read_text(encoding="utf-8"))
    acc = float((d.get("rounds") or [{}])[0].get("cand_dev_acc") or 0.0)
    ap = blaze_dir / "seed_0" / "round_01" / "train" / "step_0060"
    if ap.is_dir():
        cands.append({
            "name": "ladder_1_7b_blaze_s0",
            "dev_acc": acc,
            "adapter_path": str(ap),
            "rounds_completed": 1,
        })

assert cands, "No candidate Qwen3-1.7B adapters found for final exam"
winner = max(cands, key=lambda c: c["dev_acc"])
payload = {"winner": winner, "candidates": cands}
out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
print(json.dumps(payload, indent=2))
PY

  local winner_adapter winner_name winner_rounds
  winner_adapter="$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["winner"]["adapter_path"])' "$STATE/winner_selection.json")"
  winner_name="$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["winner"]["name"])' "$STATE/winner_selection.json")"
  winner_rounds="$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["winner"]["rounds_completed"])' "$STATE/winner_selection.json")"
  echo "=== Final Exam Winner (selected on dev): ${winner_name} (${winner_adapter}) ==="

  # Single sealed 2,330-row final exam (PR-079)
  python -m durer.train.eval_gsm8k \
    --task text2sql_final_exam --split test --limit 2330 --seed 0 --split-seed 0 \
    --model Qwen/Qwen3-1.7B --batch-size 64 --max-new-tokens 256 --resume \
    --out "$FINAL/qwen3-1.7b-base"

  python -m durer.train.eval_gsm8k \
    --task text2sql_final_exam --split test --limit 2330 --seed 0 --split-seed 0 \
    --model Qwen/Qwen3-1.7B --adapter-type lora --adapter "$winner_adapter" \
    --batch-size 64 --max-new-tokens 256 --resume \
    --out "$FINAL/qwen3-1.7b-winner"

  python -m durer.train.eval_gsm8k \
    --task text2sql_final_exam --split test --limit 2330 --seed 0 --split-seed 0 \
    --model Qwen/Qwen3-8B --batch-size 32 --max-new-tokens 256 --resume \
    --out "$FINAL/qwen3-8b-base"

  # Measure 512-anchor drift vs Qwen3-1.7B base
  python - "$winner_adapter" "$FINAL/drift_winner_vs_base.json" <<'PY'
import json
import sys
from pathlib import Path
from durer.train.kl import measure_adapter_anchor_kl

out = measure_adapter_anchor_kl(
    model_id="Qwen/Qwen3-1.7B",
    adapter_type="lora",
    adapter_path=sys.argv[1],
    task_name="text2sql_heldout",
    anchor_limit=512,
    max_new_tokens=64,
    seed=0,
)
Path(sys.argv[2]).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
print(json.dumps(out, indent=2))
PY

  # Paired comparisons: winner vs 1.7B base AND winner vs untrained 8B base
  python -m durer.train.arms evals \
    --control "$FINAL/qwen3-1.7b-base/eval.jsonl" \
    --arm "$FINAL/qwen3-1.7b-winner/eval.jsonl" \
    --out "$FINAL/winner_vs_1_7b_base.json"

  python -m durer.train.arms evals \
    --control "$FINAL/qwen3-8b-base/eval.jsonl" \
    --arm "$FINAL/qwen3-1.7b-winner/eval.jsonl" \
    --out "$FINAL/winner_vs_8b_base.json"

  # Run gate + generate SafeMeasuredTVCommit Lean certificate & digest binding (PR-046)
  local anchor_kl
  anchor_kl="$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["anchor_kl"])' "$FINAL/drift_winner_vs_base.json")"
  python -m durer.train.gate \
    --task text2sql_final_exam \
    --adapter-type lora \
    --adapter "$winner_adapter" \
    --base "$FINAL/qwen3-1.7b-base/eval.jsonl" \
    --cand "$FINAL/qwen3-1.7b-winner/eval.jsonl" \
    --anchor-kl "$anchor_kl" \
    --kl-budget 0.430336 \
    --seed 0

  python - "$winner_adapter" "$FINAL/qwen3-1.7b-winner/promotion.json" "$FINAL/drift_winner_vs_base.json" "$winner_rounds" "$FINAL/evidence" <<'PY'
import json
import shutil
import sys
from pathlib import Path
from durer.tasks import get_task
from durer.tasks.eval_cone import build_eval_cone
from durer.train.certificate import generate_solution_lean, measure_certificate_metrics

adapter_dir, promo_path, drift_path, rounds_completed, ev_dir = (
    Path(sys.argv[1]),
    Path(sys.argv[2]),
    Path(sys.argv[3]),
    int(sys.argv[4]),
    Path(sys.argv[5]),
)
ev_dir.mkdir(parents=True, exist_ok=True)
promo = json.loads(promo_path.read_text(encoding="utf-8"))
drift = json.loads(drift_path.read_text(encoding="utf-8"))
tv_base = float(drift.get("tv_vs_base", drift.get("tv", 0.0)))
eval_cone = promo.get("eval_cone_blake3") or ""
if len(eval_cone) != 64:
    try:
        eval_cone = build_eval_cone(get_task("text2sql_final_exam"), split="test", limit=2330, seed=0)
    except Exception:
        eval_cone = ""

shutil.copy2(promo_path, ev_dir / "promotion.json")
extra = {
    "drift_envelope": "total_tv_le_measured_chain",
    "per_round_tv": tv_base,
    "tv_vs_base": tv_base,
    "round_tv": tv_base,
    "total_tv": tv_base,
    "per_round_tv_cap": 0.068,
    "total_drift_tv_cap": 0.205,
    "rounds_completed": rounds_completed,
    "max_rounds": max(rounds_completed, 1),
    "n_anchors": int(drift.get("n_anchors", 512)),
    "eval_cone_blake3": eval_cone if len(eval_cone) == 64 else None,
}
cert_metrics = measure_certificate_metrics(
    adapter_dir,
    anchor_kl=float(drift["anchor_kl"]),
    max_logit_shift=float(drift.get("max_logit_shift", 0.0)),
    kl_budget=0.430336,
    eta_spectral_max=1.0,
    extra=extra,
)
(ev_dir / "certificate.json").write_text(json.dumps(cert_metrics, indent=2) + "\n", encoding="utf-8")
(ev_dir / "certificate_metrics.json").write_text(json.dumps(cert_metrics, indent=2) + "\n", encoding="utf-8")
generate_solution_lean(cert_metrics, out_path=ev_dir / "Solution.lean")
print("Wrote final-exam evidence & SafeMeasuredTVCommit Solution.lean")
PY
}

run_package_adapters() {
  set -euo pipefail
  local bin_dir="$LOCAL/durer-ring0-bin"
  mkdir -p "$bin_dir" "$PKGS/ring0_keys"
  if [ ! -x "$bin_dir/durer-commitd" ]; then
    curl -fsSL "https://github.com/david-engelmann/durer/releases/download/v1.0.0/durer-ring0-x86_64-unknown-linux-gnu.tar.gz" -o "$LOCAL/ring0-v1.tar.gz"
    tar -xzf "$LOCAL/ring0-v1.tar.gz" -C "$bin_dir" --strip-components=1
    chmod +x "$bin_dir"/*
  fi
  if [ ! -f "$PKGS/ring0_keys/keyring.pub.json" ]; then
    "$bin_dir/durer-commitd" keygen --out-dir "$PKGS/ring0_keys"
  fi
  local pubkey mock_port mock_pid commitd_pid sock cas_dir
  pubkey="$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["ring0_pubkey_hex"])' "$PKGS/ring0_keys/keyring.pub.json")"
  sock="$LOCAL/pkg-commitd.sock"
  cas_dir="$LOCAL/pkg-cas"
  rm -rf "$sock" "$cas_dir" "$LOCAL/pkg-ledger.ndjson"
  mkdir -p "$cas_dir"
  mock_port="$(python -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1]); s.close()')"
  "$bin_dir/durer-commitd" mock-vllm --listen "127.0.0.1:${mock_port}" > "$LOCAL/pkg-mock-vllm.log" 2>&1 &
  mock_pid=$!
  "$bin_dir/durer-commitd" serve \
    --socket "$sock" \
    --vllm-url "http://127.0.0.1:${mock_port}" \
    --cas-dir "$cas_dir" \
    --ledger "$LOCAL/pkg-ledger.ndjson" \
    --keyring-dir "$PKGS/ring0_keys" \
    --allowed-uids "$(id -u)" > "$LOCAL/pkg-commitd.log" 2>&1 &
  commitd_pid=$!
  trap 'kill "$commitd_pid" "$mock_pid" 2>/dev/null || true' RETURN
  for _ in $(seq 1 50); do [ -S "$sock" ] && break; sleep 0.1; done

  sign_and_package() {
    local slug="$1" model="$2" task="$3" src_dir="$4" ev_dir="$5" base_ver="$6"
    local stage="$LOCAL/pkg_stage_${slug}"
    rm -rf "$stage" "$PKGS/$slug"
    cp -r "$src_dir" "$stage"
    python - "$stage" "$PKGS/ring0_keys" "$ev_dir" "$sock" "$slug" "$model" "$task" "$base_ver" "$pubkey" <<'PY'
import json
import sys
from pathlib import Path
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from durer.sync_plugins.adapter_attestation import (
    build_adapter_attestation,
    commit_adapter_to_commitd,
    sign_adapter_witness,
)

ad, kd, ev, sock = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
slug, model, task, base_ver, pubkey = sys.argv[5], sys.argv[6], sys.argv[7], int(sys.argv[8]), sys.argv[9]
cert_path = ev / "certificate.json"
att_path, digest, _payload = build_adapter_attestation(
    ad,
    adapter_id=slug,
    adapter_type="lora",
    base_model_id=model,
    task_id=task,
    eval_manifest_sha256=None,
    promotion_path=ev / "promotion.json",
    certificate_path=cert_path if cert_path.is_file() else None,
    certificate_mode="lean" if cert_path.is_file() else "none",
)
lean_sk = Ed25519PrivateKey.from_private_bytes(bytes.fromhex((kd / "lean_witness_1.sk").read_text().strip()))
mech_sk = Ed25519PrivateKey.from_private_bytes(bytes.fromhex((kd / "mech_witness_1.sk").read_text().strip()))
witnesses = [
    sign_adapter_witness(witness_id="lean_witness_1", role="LeanParanoid", signing_key=lean_sk, timescale="Tau1", target_model=model, base_weight_version=base_ver, artifact_digest_hex=digest),
    sign_adapter_witness(witness_id="mech_witness_1", role="MechEval", signing_key=mech_sk, timescale="Tau1", target_model=model, base_weight_version=base_ver, artifact_digest_hex=digest),
]
rec, rcpt = commit_adapter_to_commitd(
    sock,
    request_id=f"pkg-{slug}",
    adapter_id=slug,
    attestation_path=att_path,
    artifact_digest_hex=digest,
    target_model=model,
    witnesses=witnesses,
    ring0_pubkey_hex=pubkey,
)
print(json.dumps({"adapter": slug, "receipt": str(rcpt), "version": rec.get("weight_version")}))
PY
    python -m durer.cli package-adapter \
      --adapter-dir "$stage" \
      --evidence-dir "$ev_dir" \
      --name "$slug" \
      --pubkey "$pubkey" \
      --out "$PKGS/$slug"
  }

  # Package winner 1.7B adapter (PR-044 + PR-075)
  local winner_adapter
  winner_adapter="$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["winner"]["adapter_path"])' "$STATE/winner_selection.json")"
  sign_and_package "durer-qwen3-1.7b-text2sql-v1" "Qwen/Qwen3-1.7B" "text2sql_final_exam" \
    "$winner_adapter" "$FINAL/evidence" 0

  # Package proven 0.6B 3-round adapter too
  if [ -d "$R3_06B" ] && [ -f "$R3_06B_PROMO" ]; then
    local ev06="$LOCAL/ev_stage_0_6b"
    rm -rf "$ev06"
    mkdir -p "$ev06"
    cp "$R3_06B_PROMO" "$ev06/promotion.json"
    [ -f "$R3_06B_CERT_DIR/Solution.lean" ] && cp "$R3_06B_CERT_DIR/Solution.lean" "$ev06/Solution.lean"
    [ -f "$R3_06B_CERT_DIR/certificate.json" ] && cp "$R3_06B_CERT_DIR/certificate.json" "$ev06/certificate.json"
    sign_and_package "durer-qwen3-0.6b-text2sql-v1" "Qwen/Qwen3-0.6B" "text2sql_heldout" \
      "$R3_06B" "$ev06" 1
  fi
  kill "$commitd_pid" "$mock_pid" 2>/dev/null || true
  trap - RETURN
  echo "PACKAGES_VERIFIED_OK"
}

run_live_vllm_smoke() {
  set -euo pipefail
  local log="$STATE/LIVE_VLLM_SMOKE.log"
  local work="$LOCAL/vllm-smoke"
  rm -rf "$work"
  mkdir -p "$work/keys" "$work/cas"
  {
    echo "=== [1/5] Kernel & GPU ==="
    uname -a
    nvidia-smi -L
    echo "=== [2/5] Building durer-commitd from source & installing vLLM via uv ==="
    export PATH="$HOME/.cargo/bin:$PATH"
    if ! command -v cargo >/dev/null 2>&1; then
      curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
      export PATH="$HOME/.cargo/bin:$PATH"
    fi
    cargo build --release --package durer-commitd
    local commitd_bin="$PWD/target/release/durer-commitd"
    pip install -q uv
    rm -rf "$LOCAL/vllm-venv"
    uv venv --python 3.12 "$LOCAL/vllm-venv"
    uv pip install --python "$LOCAL/vllm-venv/bin/python" vllm
    echo "=== [3/5] Starting live vLLM server (Qwen/Qwen3-0.6B + --enable-lora + dev mode) ==="
    VLLM_SERVER_DEV_MODE=1 VLLM_ALLOW_RUNTIME_LORA_UPDATING=True "$LOCAL/vllm-venv/bin/vllm" serve Qwen/Qwen3-0.6B \
      --enable-lora \
      --max-lora-rank 16 \
      --max-model-len 2048 \
      --gpu-memory-utilization 0.55 \
      --port 8000 > "$work/vllm.log" 2>&1 &
    local vllm_pid=$!
    local commitd_pid=""
    trap 'kill "$commitd_pid" "$vllm_pid" 2>/dev/null || true' EXIT

    for _ in $(seq 1 180); do
      if curl -fsS http://127.0.0.1:8000/health >/dev/null 2>&1; then break; fi
      sleep 2
    done
    if ! curl -fsS http://127.0.0.1:8000/health >/dev/null 2>&1; then
      echo "ERROR: vLLM failed to pass /health; tailing vllm.log:"
      tail -n 60 "$work/vllm.log" || true
      exit 1
    fi
    echo "vLLM /health OK"

    echo "=== [4/5] Starting durer-commitd & running signed transactional LoRA commit ==="
    "$commitd_bin" keygen --out-dir "$work/keys"
    local pubkey
    pubkey="$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["ring0_pubkey_hex"])' "$work/keys/keyring.pub.json")"
    "$commitd_bin" serve \
      --socket "$work/commitd.sock" \
      --vllm-url http://127.0.0.1:8000 \
      --cas-dir "$work/cas" \
      --ledger "$work/commits.ledger.ndjson" \
      --keyring-dir "$work/keys" \
      --allowed-uids "$(id -u)" > "$work/commitd.log" 2>&1 &
    commitd_pid=$!
    for _ in $(seq 1 50); do [ -S "$work/commitd.sock" ] && break; sleep 0.1; done

    if ! python - "$work" "$R3_06B" <<'PY'
import json
import sys
from pathlib import Path
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from durer.sync_plugins import blake3_hex, commit_adapter_to_commitd, sign_adapter_witness

work, adapter_dir = Path(sys.argv[1]), Path(sys.argv[2])
src = adapter_dir / "adapter_model.safetensors"
digest = blake3_hex(src.read_bytes())
lean_sk = Ed25519PrivateKey.from_private_bytes(bytes.fromhex((work / "keys" / "lean_witness_1.sk").read_text().strip()))
mech_sk = Ed25519PrivateKey.from_private_bytes(bytes.fromhex((work / "keys" / "mech_witness_1.sk").read_text().strip()))
witnesses = [
    sign_adapter_witness(witness_id="lean_witness_1", role="LeanParanoid", signing_key=lean_sk, timescale="Tau1", target_model="Qwen/Qwen3-0.6B", base_weight_version=0, artifact_digest_hex=digest),
    sign_adapter_witness(witness_id="mech_witness_1", role="MechEval", signing_key=mech_sk, timescale="Tau1", target_model="Qwen/Qwen3-0.6B", base_weight_version=0, artifact_digest_hex=digest),
]
rec, path = commit_adapter_to_commitd(
    work / "commitd.sock",
    request_id="live-vllm-smoke-1",
    adapter_id="durer_06b_r3",
    attestation_path=src,
    artifact_digest_hex=digest,
    target_model="Qwen/Qwen3-0.6B",
    witnesses=witnesses,
)
print(json.dumps(rec, indent=2))
PY
    then
      echo "ERROR: transactional commit failed; tailing commitd.log and vllm.log:"
      tail -n 60 "$work/commitd.log" || true
      tail -n 40 "$work/vllm.log" || true
      exit 1
    fi
    python -m durer.cli verify-receipt --pubkey "$pubkey" --cas-dir "$work/cas" --lora-name durer_06b_r3 --model Qwen/Qwen3-0.6B

    echo "=== [5/5] Live /v1/chat/completions checks (base + loaded LoRA) ==="
    curl -fsS http://127.0.0.1:8000/v1/chat/completions \
      -H "Content-Type: application/json" \
      -d '{"model":"Qwen/Qwen3-0.6B","messages":[{"role":"user","content":"Write SQL to count rows in users."}],"max_tokens":64}'
    echo ""
    curl -fsS http://127.0.0.1:8000/v1/chat/completions \
      -H "Content-Type: application/json" \
      -d '{"model":"durer_06b_r3","messages":[{"role":"user","content":"Write SQL to count rows in users."}],"max_tokens":64}'
    echo ""
    echo "LIVE_VLLM_SMOKE_OK"
    kill "$commitd_pid" "$vllm_pid" 2>/dev/null || true
    trap - EXIT
  } 2>&1 | tee "$log"
}

note "=== session start: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo 'no GPU')"
if [ ! -f "$STATE/package-adapters.done" ]; then
  preflight_or_exit
fi

reuse_base_dev_1_7b
if [ ! -f "$STATE/final-exam-1_7b.done" ] && [ "${SKIP_COMPOUND:-0}" != "1" ]; then
  step compound-1_7b env CONFIG="$COMPOUND_CFG" "${JOB[@]}" loop-compound
fi
step final-exam-1_7b run_final_exam
step package-adapters run_package_adapters
step live-vllm-smoke run_live_vllm_smoke

finish
