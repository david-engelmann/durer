"""Phase 1 weight synchronization plugins (`verl` FSDP2 sparse diff + `vLLM` receipt resolver)."""

from durer.sync_plugins._blake3 import blake3_digest, blake3_hex
from durer.sync_plugins.adapter_attestation import (
    ATTESTATION_FILENAME,
    ATTESTATION_SCHEMA,
    DIR_RECEIPT_FILENAME,
    build_adapter_attestation,
    commit_adapter_to_commitd,
    query_commitd_head,
    sign_adapter_witness,
    verify_adapter_directory_receipt,
)
from durer.sync_plugins.verl_delta_sharded import (
    SparseShardDelta,
    apply_shard_delta,
    compute_shard_delta,
    two_bucket_pack,
)
from durer.sync_plugins.vllm_lora_receipt_resolver import (
    AegisLoRAReceiptResolver,
    DurerLoRAReceiptResolver,
    ReceiptVerificationError,
    ResolvedLoRA,
    verify_merkle_inclusion_proof,
)

__all__ = [
    "ATTESTATION_FILENAME",
    "ATTESTATION_SCHEMA",
    "DIR_RECEIPT_FILENAME",
    "AegisLoRAReceiptResolver",
    "DurerLoRAReceiptResolver",
    "ReceiptVerificationError",
    "ResolvedLoRA",
    "SparseShardDelta",
    "apply_shard_delta",
    "blake3_digest",
    "blake3_hex",
    "build_adapter_attestation",
    "commit_adapter_to_commitd",
    "compute_shard_delta",
    "query_commitd_head",
    "sign_adapter_witness",
    "two_bucket_pack",
    "verify_adapter_directory_receipt",
    "verify_merkle_inclusion_proof",
]
