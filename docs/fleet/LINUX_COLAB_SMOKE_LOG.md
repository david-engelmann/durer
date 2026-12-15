# Colab Linux x86_64 Rust Control-Plane Smoke (`v0.5.0`)

Executed on Google Colab Pro+ (`NVIDIA A100-SXM4-40GB`) on 2026-12-15 (`main` `503a089`) using the prebuilt `v0.5.0` release tarball (`durer-ring0-x86_64-unknown-linux-gnu.tar.gz`) and prebuilt PyPI `manylinux2014` `durer-0.5.0` wheel (`durer._native` verified with `durer: 0.5.0 native blake3: 811d283f6240`).

## Environment

- **Kernel**: `Linux a4a54c79daf5 6.6.159+ #1 SMP Thu Oct 22 03:07:54 UTC 2026 x86_64 GNU/Linux`
- **Binaries verified (`24M` total)**: `durer-cli`, `durer-commitd`, `durer-edge`, `durer-sandbox`

## Summary of Checks

1. **`durer-sandbox self-check --canary-path /tmp/durer-canary`**:
   - Returned exit code `1` with `error: Landlock LSM is unavailable on this kernel` (`/sys/kernel/security/lsm` absent on Colab's container kernel `6.6.159+`). Fail-closed Landlock `ABI >= 4` gating remains deferred to a Linux $\ge 6.7$ host with `vLLM` (`PR-003`).
2. **`durer-cli arch --model Qwen/Qwen3-0.6B`**:
   - Printed exact Apache-2.0 descriptor (`596,049,920` text params, `28` GQA layers).
3. **End-to-End Ring-0 Commit & Verification (`durer-commitd` + `durer-cli`)**:
   - `durer-commitd keygen --out-dir ...` generated mode-`0600` Ed25519 keyring.
   - `durer-commitd mock-vllm` + `durer-commitd serve` accepted `durer-cli attest-adapter` + `durer-cli commit` (`committed_version: 1`, `sync_mode: "lora_receipt_resolver"`, `elapsed_ms: 5`), and `durer-cli verify-receipt` verified `smoke.safetensors` against the Ring-0 Ed25519 signature and RFC-6962 BLAKE3 root (`c1549d06c61fbb38aa2fab6351de767326ce4282bfe132b9e7500fb7923b7a86`).
   - Output ended cleanly with `COLAB_LINUX_RING0_SMOKE_OK`.
