#!/usr/bin/env bash
# P1-09 / PR-003 Linux Hardware & Live vLLM Smoke Script
# Verifies Landlock ABI >= 4 via `durer-sandbox self-check` and a real transactional
# `/pause -> /v1/load_lora_adapter -> verify-receipt -> /resume` cycle through `durer-commitd`.
set -euo pipefail

VLLM_URL="${VLLM_URL:-http://127.0.0.1:8000}"
MODEL_ID="${MODEL_ID:-Qwen/Qwen3-0.6B}"
WORK_DIR="${WORK_DIR:-/tmp/durer-linux-smoke}"
LOG_OUT="${LOG_OUT:-docs/fleet/LINUX_VLLM_SMOKE_LOG.md}"

echo "[1/5] Kernel & OS info"
uname -a

echo "[2/5] Running durer-sandbox self-check (requires Linux kernel >= 6.7 / Landlock ABI >= 4)"
durer-sandbox self-check --canary-path /etc/durer-landlock-canary

echo "[3/5] Checking vLLM health endpoint at ${VLLM_URL}"
curl -fsS "${VLLM_URL}/health" >/dev/null

rm -rf "${WORK_DIR}"
mkdir -p "${WORK_DIR}/keys" "${WORK_DIR}/cas" "${WORK_DIR}/adapter"
durer-commitd keygen --out-dir "${WORK_DIR}/keys"
PUBKEY_HEX="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["ring0_pubkey_hex"])' "${WORK_DIR}/keys/keyring.pub.json")"

echo "[4/5] Starting durer-commitd against live vLLM (${VLLM_URL})"
SOCK_PATH="${WORK_DIR}/commitd.sock"
durer-commitd serve \
  --socket "${SOCK_PATH}" \
  --vllm-url "${VLLM_URL}" \
  --cas-dir "${WORK_DIR}/cas" \
  --ledger "${WORK_DIR}/commits.ledger.ndjson" \
  --keyring-dir "${WORK_DIR}/keys" \
  --allowed-uids "$(id -u)" \
  > "${WORK_DIR}/commitd.log" 2>&1 &
COMMITD_PID=$!
trap 'kill "${COMMITD_PID}" 2>/dev/null || true' EXIT

for _ in $(seq 1 50); do
  [ -S "${SOCK_PATH}" ] && break
  sleep 0.1
done
test -S "${SOCK_PATH}"

echo "[5/5] Submitting signed dummy LoRA payload & verifying Ring-0 receipt"
printf 'linux-vllm-smoke-adapter\n' > "${WORK_DIR}/adapter/smoke.safetensors"
python3 - <<PY
import json
from pathlib import Path
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from durer.sync_plugins import blake3_hex, commit_adapter_to_commitd, sign_adapter_witness

work = Path("${WORK_DIR}")
src = work / "adapter" / "smoke.safetensors"
digest = blake3_hex(src.read_bytes())
lean_sk = Ed25519PrivateKey.from_private_bytes(bytes.fromhex((work / "keys" / "lean_witness_1.sk").read_text().strip()))
mech_sk = Ed25519PrivateKey.from_private_bytes(bytes.fromhex((work / "keys" / "mech_witness_1.sk").read_text().strip()))
witnesses = [
    sign_adapter_witness(witness_id="lean_witness_1", role="LeanParanoid", signing_key=lean_sk, timescale="Tau1", target_model="${MODEL_ID}", base_weight_version=0, artifact_digest_hex=digest),
    sign_adapter_witness(witness_id="mech_witness_1", role="MechEval", signing_key=mech_sk, timescale="Tau1", target_model="${MODEL_ID}", base_weight_version=0, artifact_digest_hex=digest),
]
rec, path = commit_adapter_to_commitd(
    work / "commitd.sock",
    request_id="linux-smoke-1",
    adapter_id="smoke_lora",
    attestation_path=src,
    artifact_digest_hex=digest,
    target_model="${MODEL_ID}",
    witnesses=witnesses,
)
print(json.dumps(rec, indent=2))
PY

durer verify-receipt --pubkey "${PUBKEY_HEX}" --cas-dir "${WORK_DIR}/cas" --lora-name smoke_lora --model "${MODEL_ID}"
echo "LINUX_VLLM_SMOKE_OK"
