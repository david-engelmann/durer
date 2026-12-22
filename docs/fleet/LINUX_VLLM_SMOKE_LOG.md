# Live Linux GPU `vLLM` + `durer-commitd` Transactional Sync Smoke Log (`PR-003` Part B)

Verified on **2026-12-22 21:42–21:47 UTC** (4 min) via `scripts/colab/campaign_launch.sh` (`commit 083d0d8`) on an **NVIDIA L4** GPU (`Linux 5514145a8b3c 6.6.159+ x86_64`).

## Environment
- **OS / Kernel:** `Linux 5514145a8b3c 6.6.159+`
- **GPU:** `GPU 0: NVIDIA L4 (UUID: GPU-33c6477c-69e8-cac6-45a7-4ad00e26929e)`
- **Serving Runtime:** `vllm==0.35.0`, `torch==2.14.0`, `transformers==5.25.1`, Python `3.12.3` (`uv` isolated venv)
- **Control Plane:** `durer-commitd` built from source (`release`, `36.43s`) with `/pause?mode=keep`, PEFT directory staging, `VLLM_SERVER_DEV_MODE=1`, `VLLM_ALLOW_RUNTIME_LORA_UPDATING=True`, `--enable-lora --max-lora-rank 16`

## Verbatim Execution Log (Steps `[3/5]`–`[5/5]`)
```text
=== [3/5] Starting live vLLM server (Qwen/Qwen3-0.6B + --enable-lora + dev mode) ===
vLLM /health OK
=== [4/5] Starting durer-commitd & running signed transactional LoRA commit ===
generated mode-0600 Ed25519 keyring in /content/vllm-smoke/keys
{
  "adapter_id": "durer_06b_r3",
  "artifact_digest_hex": "98a99f646d7ec59dff8b77871e8d0e7f6e36c1cfef12466bc29be27e6b033450",
  "base_weight_version": 0,
  "committed_version": 1,
  "elapsed_ms": 809,
  "inclusion_proof": [],
  "leaf_index": 0,
  "merkle_root_hex": "492613c38f38af948dbc40e06beece8b9371dd89d1edc1a5c1482731428fd4bf",
  "ring0_signature_hex": "e1dff20c7340cb3edecf62f53ada6911442ae3f4737cc6c4a3290e9c48390004c89d01d085fa504aa97febd4a2cb2ed3827de5368c2186304e00e64ae760f10f",
  "sync_mode": "lora_receipt_resolver",
  "target_model": "Qwen/Qwen3-0.6B",
  "timescale": "Tau1"
}
{
  "status": "verified",
  "lora_name": "durer_06b_r3",
  "committed_version": 1,
  "artifact_digest_hex": "98a99f646d7ec59dff8b77871e8d0e7f6e36c1cfef12466bc29be27e6b033450",
  "merkle_root_hex": "492613c38f38af948dbc40e06beece8b9371dd89d1edc1a5c1482731428fd4bf",
  "leaf_index": 0
}
=== [5/5] Live /v1/chat/completions checks (base + loaded LoRA) ===
{"id":"chatcmpl-b369bc36e939cec2","object":"chat.completion","created":1797976032,"model":"Qwen/Qwen3-0.6B","choices":[{"index":0,"message":{"role":"assistant","content":"<think>\nOkay, I need to write an SQL query to count the number of rows in the 'users' table. Let me think about this.\n\nFirst, the basic structure of an SQL query is SELECT ... FROM ... WHERE ... LIMIT ... etc. But if I want to count all rows, I don't need a","refusal":null,"audio":null,"function_call":null,"reasoning":null},"logprobs":null,"finish_reason":"length","stop_reason":null,"token_ids":null,"routed_experts":null,"weight_versions":null}],"service_tier":null,"system_fingerprint":"vllm-0.35.0-b1fa87f3","usage":{"prompt_tokens":16,"total_tokens":80,"completion_tokens":64,"completion_tokens_details":null},"prompt_logprobs":null,"prompt_token_ids":null,"prompt_text":null,"kv_transfer_params":null,"ec_transfer_params":null,"metrics":null}
{"id":"chatcmpl-a15c941804254d2c","object":"chat.completion","created":1797976033,"model":"durer_06b_r3","choices":[{"index":0,"message":{"role":"assistant","content":"<think>\nOkay, the user wants an SQL query to count the number of rows in the 'users' table. Let me think about how to approach this.\n\nFirst, I remember that in SQL, the COUNT function is used to count the number of rows in a result set. The basic syntax is SELECT COUNT(*) FROM","refusal":null,"audio":null,"function_call":null,"reasoning":null},"logprobs":null,"finish_reason":"length","stop_reason":null,"token_ids":null,"routed_experts":null,"weight_versions":null}],"service_tier":null,"system_fingerprint":"vllm-0.35.0-b1fa87f3","usage":{"prompt_tokens":16,"total_tokens":80,"completion_tokens":64,"completion_tokens_details":null},"prompt_logprobs":null,"prompt_token_ids":null,"prompt_text":null,"kv_transfer_params":null,"ec_transfer_params":null,"metrics":null}
LIVE_VLLM_SMOKE_OK
```

## Notes
- `durer-commitd` performed the full dual-witness Ed25519 commit (`LeanParanoid` + `MechEval`), `/pause?mode=keep`, PEFT directory staging (`adapter_config.json` + `adapter_model.safetensors`), `/v1/load_lora_adapter`, and `/resume` in **`809 ms`** against live `vllm==0.35.0`.
- `durer verify-receipt` passed offline (`"status": "verified"`), and `/v1/chat/completions` served both base `Qwen/Qwen3-0.6B` and dynamically loaded LoRA `durer_06b_r3` without restart.
- Together with Part A (`CI` on `Linux 7.0.0-1021-aws`, `landlock_abi=8`, `EACCES` canary, `seccomp-bpf`, `--best-effort` exit `2`), **`PR-003` bare-metal/container confinement + live GPU `vLLM` transactional sync are verified.** Only a `kata-fc` Kubernetes cluster run remains pending.
