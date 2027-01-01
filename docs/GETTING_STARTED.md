# Getting Started with Durer

This 5-minute walkthrough takes you from zero to a power-sized, dry-run-verified Durer loop, an offline Lean certificate audit, and a deployable adapter package.

---

## 1. Install `durer` and the Ring-0 Rust Daemons

Durer splits into two parts: a Python package (`durer[train]`) for RL training, evaluation, and orchestration, and two Rust binaries (`durer-commitd`, `durer-sandbox`) for Ring-0 signing and Ring-3 sandbox confinement.

```bash
# Python package + PyTorch / Transformers / PEFT training stack
pip install "durer[train]"

# Rust Ring-0 commit daemon & Ring-3 sandbox runner
cargo install durer-commitd durer-sandbox

# Sanity check
durer version
durer tasks
durer arch list
```

> **macOS 14 note:** On Darwin `< 24`, `pyproject.toml` caps `torch < 2.15` automatically to avoid an MPS crash in `2.15.0`.

### Source Install (Development)

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev,train]"
```

---

## 2. Size Your Paired Test Set Before Spending GPU Time

Underpowered evaluations waste compute and promote noise. Before launching a run, compute the minimum detectable effect (MDE) and required paired row count `n` for your task's baseline accuracy `p0`:

```bash
python -m durer.train.power --p0 0.60 --n 500
```

At `p0 = 0.60` and `n = 500` (`z_alpha = 2.0`, `power = 0.80`), the MDE is **`3.14` percentage points**. Reaching `+2 pp` power needs roughly **`1,007`** paired rows, while `+5 pp` needs **`256`**.

---

## 3. Run an Offline Dry-Run of the Gated Loop

Verify your YAML config, split manifest, statistical gate wiring, and crash-safe `ledger.jsonl` checkpointing locally with zero GPU or network downloads:

```bash
durer loop --config configs/loop_smoke.yaml --dry-run
```

Want to scaffold a custom task starter (`JSONL` + YAML)?

```bash
durer init-task --name my_policy_task --out runs/custom_task
durer loop --config runs/custom_task/loop_my_policy_task.yaml --dry-run
```

---

## 4. Launch a Real GPU Run (Local or Unattended Colab)

On a local CUDA GPU (or Apple Silicon MPS for small smoke configs):

```bash
durer loop --config configs/loop_smoke.yaml --resume
```

For unattended Colab L4 / A100 runs with automatic Drive checkpointing and resumable stage markers:

```bash
# Multi-round hot-schedule Text-to-SQL compounding
CONFIG=configs/loop_text2sql_compound_hot.yaml bash scripts/colab/run_job.sh loop-compound
```

See [`docs/fleet/COLAB_RUNBOOK.md`](fleet/COLAB_RUNBOOK.md) for campaign queues, Drive paths, and recovery tips.

---

## 5. Verify Lean Measured-TV Certificates Offline

Every promoted round writes `certificate.json` (or `certificate_metrics.json`) and a rational `Solution.lean` certificate proving the measured drift and digest invariants hold inside the cap. Verify them offline — zero GPU needed:

```bash
durer verify-certificate \
  --metrics docs/fleet/artifacts/d1_rft_kl_v2_qwen3_0_6b_text2sql_lora_r8/seed_0/certificate_metrics.json \
  --solution docs/fleet/artifacts/d1_rft_kl_v2_qwen3_0_6b_text2sql_lora_r8/seed_0/Solution.lean \
  --promotion docs/fleet/artifacts/d1_rft_kl_v2_qwen3_0_6b_text2sql_lora_r8/seed_0/promotion.json
```

When verifying a live trained adapter directory, add `--adapter-dir ./adapter` so Durer recomputes `adapter_files_blake3` and `adapter_blake3` via Rust (`durer._native`) before checking `Solution.lean`.

To verify a Ring-0 Ed25519 Merkle receipt for a signed adapter package:

```bash
durer verify-receipt \
  --pubkey <64-hex-ring0-pubkey> \
  --adapter-dir ./adapter \
  --promotion ./promotion.json \
  --certificate ./certificate.json
```

---

## 6. Package a Promoted Adapter for Serving

Build a self-contained, shareable bundle containing the adapter weights, evidence files (`promotion.json`, certificates), and model card without uploading anything:

```bash
durer package-adapter \
  --adapter-dir ./adapter \
  --evidence-dir ./evidence \
  --name my-durer-adapter-v1 \
  --out ./serving_bundle
```

Pass `--pubkey <64-hex-ring0-pubkey>` to verify the package signature automatically after bundling. When serving live behind vLLM (`--enable-lora`), register the entry point `durer_lora_receipt_resolver` (installed automatically via `pyproject.toml`) so vLLM validates `.receipt.sig` in memory before loading weights.

To render a standalone HTML5 dashboard for any run directory:

```bash
durer report --run-dir ./runs/loop/my_run
```

---

## 7. Deploy the Four-Ring Stack (Docker Compose / Kubernetes)

Run the isolated four-ring topology (`durer-commitd`, `durer-sandbox`, Ring-1 verifier, Ring-2 trainer/vLLM, loopback Edge proxy):

```bash
# Local multi-container stack
docker compose -f deploy/docker/docker-compose.yml up --build

# Kubernetes manifests (namespaces, network policies, runtime classes, workloads)
kubectl apply -k deploy/k8s/
```

Check [`docs/HOW_IT_WORKS.md`](HOW_IT_WORKS.md) for the privilege boundaries, UID mapping, and Landlock/seccomp invariants enforced by `deploy/`.

---

## Next Steps

- Explore [`examples/`](../examples/README.md) for three runnable scripts (power sizing + dry-run, `TPL-1 v2` strict grading, offline certificate & interop audit).
- Read [`docs/HOW_IT_WORKS.md`](HOW_IT_WORKS.md) for the architecture and math behind Durer's gates.
- Browse [`docs/EXPERIMENTS.md`](EXPERIMENTS.md) for all 41 verified benchmark runs.
- Open the live interactive hub at [https://durer.online/](https://durer.online/).
