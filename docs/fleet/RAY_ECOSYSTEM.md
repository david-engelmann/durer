# Ray / Anyscale Ecosystem: Compatibility Survey for Durer

Surveyed 2026-12-17 from PyPI, GitHub releases and the Ray, vLLM and Anyscale docs. Versions move fast, so **re-check
every version and API named here at implementation time.** Items marked *unverified* could not be confirmed from a
primary source. The roadmap items are **PR-071 – PR-076** in
[`docs/ROADMAP.md`](../ROADMAP.md#ecosystem-compatibility-ray--anyscale-world).

## 1. Goal

Durer stays what it is: gated RL, with signed receipts and Lean-checked thresholds, that makes small open-weight models much better at one task. This
survey exists so Durer **speaks the formats and protocols Ray/Anyscale users already use**, and so users can **drop the
big open tools into Durer's loop as optional backends**:

- **SkyRL** (via the Tinker API) or **verl** to train
- **Ray Data** to run very large paired evals
- **Ray Tune** for population-based training across seeds
- **Ray Serve / vLLM** to serve promoted adapters

The gate, certificate and receipt flow is the same whichever backend does the work.

## 2. What exists (as of 2026-12-17)

| Component | Version / status | Integration point for Durer |
| :--- | :--- | :--- |
| Ray | `2.61.0` (2026-12-05); a PyTorch Foundation project since 2025-10. **Token auth is on by default** (`RAY_AUTH_MODE=token`). Pins vLLM `0.34.0`. | Treat the cluster token as a secret, never as identity for Ring 0 (the privileged commit daemon, `durer-commitd`). |
| Ray Train (V2 default) | `TorchTrainer`, `ray.train.report`, `UserCallback.after_report`, **`ValidationConfig(fn=...)` (alpha)**, which runs async validation on each reported checkpoint | Could host Durer's paired gate as the validation fn. Not on the roadmap yet. |
| Ray Data LLM | `ray.data.llm.build_processor` with `vLLMEngineProcessorConfig` (LoRA via `dynamic_lora_loading_path`, per-row `model`), plus `HttpRequestProcessorConfig` | Baseline-vs-candidate paired eval at large `n`; Jev questions as an HTTP stage |
| Ray Serve LLM | `LLMConfig` + `lora_config` (`dynamic_lora_loading_path`, `max_num_adapters_per_replica`); requests use `model="<base>:<adapter>"`; adapters are pulled from `s3://`, `gs://` or `abfss://` (no local paths) into a per-replica LRU. `LLMServer` accepts a `model_downloader` (`LoraModelLoader`, an **internal class**). | PR-075 publishes adapters in the layout this loader expects. A loader that checks the receipt before loading is possible later. Whether vLLM `LoRAResolver` plugins fire behind Ray's ingress is *unverified*. |
| Ray sandboxes | `ray.experimental.sandbox` (alpha, ≥ 2.58): gVisor for RL rollouts | A possible Ring-3 runtime on Ray. Whether Landlock works under gVisor is *unverified*. |
| KubeRay | `v1.8.0` (2026-11-26), now at `kuberay-project/kuberay`; RayJob, RayService, RayCluster and RayCronJob CRDs; token auth | Pod templates are full PodSpecs, so a sidecar `durer-commitd`, `runtimeClassName` and `seccompProfile` all fit |
| vLLM weight transfer | First-class `WeightTransferEngineFactory` / `WeightTransferTrainerFactory` with `register_engine`; backends include `sparse_nccl` and `sparse_disk`. No LoRA support. | PR-072 registers Durer's BLAKE3-sealed `delta_sharded` format as a backend |
| RLlib | Classic RL only | Not a target |

**RL frameworks on Ray**, roughly by adoption:

- **verl** (`v0.10.0`, ~24.6k★): `CheckpointEngineManager` over nccl/nixl, with LoRA.
- **OpenRLHF** (`v0.12.0`).
- **slime / Miles.**
- **AReaL** (`v2.1.2`).
- **SkyRL** (`v0.5.0`): Berkeley, "in collaboration with Anyscale". It implements the **Tinker API**.
- **NeMo-RL** (`v0.8.0`): includes a sparse-delta transport.

**Anyscale:**

- Its documented post-training stack is LLaMA-Factory for SFT/DPO, **SkyRL for GRPO**, Ray Train for custom loops, Ray Data for evaluation, Serve multi-LoRA for serving, and W&B / MLflow for tracking.
- LLMForge is deprecated and RayLLM is archived.
- The runtime and control plane are proprietary.
- Jobs are `anyscale job submit -f job.yaml` (`entrypoint`, `image_uri`/`containerfile`, `compute_config`, `working_dir`, `requirements`, `env_vars`). `anyscale apply` (beta) accepts plain KubeRay YAML.
- *Unverified:* whether Anyscale's operator allows user sidecars, `runtimeClassName` or privileged pods. Plan for an in-container `durer-commitd` mode there.
- Corporate: the Nscale acquisition was called off on 2026-12-09 and became a partnership.

**Provenance and artifacts in this world:**

- Ray itself has no signing story. People use cosign/SLSA for images, OpenSSF **model-signing** (`sigstore/model-transparency` `v1.1.1`), KitOps + cosign, and in-toto/DSSE.
- The common adapter format is the PEFT folder (`adapter_config.json` + `adapter_model.safetensors`). The HF Hub uses `base_model` card metadata.
- Tracking is MLflow `3.18` or W&B `0.31` through Ray's logger callbacks.
- Ray Serve does not support `oci://` model sources (the PR was closed unmerged in 2026-09).

## 3. Practical constraints for the backends

1. **Hooks that are alpha or internal:** `ValidationConfig`, `LoraModelLoader` and `ray.experimental.sandbox`. Pin
   the Ray minor version in a `[ray]` extra and add contract tests that fail loudly when a hook moves.
2. **Ray 2.61 turns on token auth by default.** Durer's Ray-job examples (PR-076) must pass the token through and must
   not treat it as Ring-0 identity.
3. **`durer-commitd` as a sidecar.** On KubeRay it fits as a native sidecar sharing an `emptyDir` socket. Set
   `shareProcessNamespace: true`, because otherwise `SO_PEERCRED` reports PID 0 across containers (*untested here*).
   On Anyscale's managed operator, user sidecars are *unverified*, so plan for in-container mode.
4. **Ray Serve LLM dynamic LoRA loads only from remote object storage** (`s3://`, `gs://`, `abfss://`), so PR-075
   publishes adapters there in PEFT layout.
5. **vLLM's weight-transfer engines do not cover LoRA.** PR-072's `delta_sharded` registration is for full-weight
   updates.
