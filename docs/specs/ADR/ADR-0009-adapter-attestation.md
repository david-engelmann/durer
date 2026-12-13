---
id: ADR-0009
profile: durer-adr-v1
status: proposed
---

# ADR-0009: Cryptographic Adapter Attestation & Ring-0 Receipt Format

## Context
`durer-commitd` (`ADR-0004`) attests numeric `CommitEnvelope` payloads and single-file `LoraAdapter` binaries via dual Ring-1 Ed25519 witnesses and an RFC-6962 `BLAKE3` Merkle ledger. On-policy PyTorch training (`TinyLoRA` `tinylora.json` and PEFT `LoRA` adapter directories) produces multi-file directories accompanied by split manifests, promotion gate outputs (`promotion.json`), measured anchor KL/logit shift telemetry, and optional certificates (`certificate.json`) rather than a single flat `.safetensors` binary.

## Decision
1. Ring 1 constructs a deterministic canonical JSON document `attestation.json` (`schema: "durer-adapter-attestation-v1"`) inside the promoted adapter directory recording:
   - `adapter_id`, `adapter_type`, `base_model_id`, `base_model_revision`, `task_id`
   - `adapter_files`: sorted map of every non-receipt file's relative path inside the adapter directory to its lowercase 64-char `BLAKE3` hex digest
   - `eval_manifest_sha256`, `promotion_json_blake3`, `measured_anchor_kl`, `max_logit_shift`, `anchor_kl_source`, `certificate_mode`, and optional `certificate_blake3`
2. The Ring-0 commit artifact digest is the `BLAKE3` hash of `attestation.json`, submitted over `/run/durer/commitd.sock` with dual Ring-1 Ed25519 witness signatures (`LeanParanoid` and `MechEval`) using `DURER-COMMIT-V1` domain separation; Ring 2 and Ring 3 never hold signing keys.
3. On commit success, Ring 0 signs the Merkle root receipt (`DURER-RECEIPT-V1`), appends the leaf to the persistent ledger, stages `attestation.json` and `.receipt.sig` in CAS, and `durer.receipt.sig` is stored alongside `attestation.json` in the adapter directory.
4. `durer verify-receipt --adapter-dir <path>` verifies the Ring-0 Ed25519 signature, re-hashes `attestation.json`, re-hashes every file in `adapter_files` (failing on modified, missing, or unexpected files), and verifies `promotion.json` (and `certificate.json` if attested) against their `BLAKE3` digests.

## Falsifiability
Flipping any byte in an adapter file, `attestation.json`, `promotion.json`, or `durer.receipt.sig` causes `verify_adapter_directory_receipt` and `durer verify-receipt --adapter-dir` to fail non-zero (`ReceiptVerificationError`).
