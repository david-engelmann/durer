#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

if [[ -x ".venv/bin/python" ]]; then
  PY=".venv/bin/python"
else
  PY="${PYTHON:-python3}"
fi

echo "==> [1/2] Sizing paired test set (p0=0.60, n=500)"
"$PY" -m durer.train.power --p0 0.60 --n 500

echo ""
echo "==> [2/2] Running offline dry-run of durer loop (configs/loop_smoke.yaml)"
TMP_OUT="$(mktemp -d)"
trap 'rm -rf "$TMP_OUT"' EXIT
"$PY" -m durer.cli loop --config configs/loop_smoke.yaml --dry-run --out-root "$TMP_OUT"
