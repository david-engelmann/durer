"""Phase 1 weight synchronization plugins (`verl` FSDP2 sparse diff + `vLLM` receipt resolver)."""

from durer.sync_plugins._blake3 import blake3_digest, blake3_hex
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
    "AegisLoRAReceiptResolver",
    "DurerLoRAReceiptResolver",
    "ReceiptVerificationError",
    "ResolvedLoRA",
    "SparseShardDelta",
    "apply_shard_delta",
    "blake3_digest",
    "blake3_hex",
    "compute_shard_delta",
    "two_bucket_pack",
    "verify_merkle_inclusion_proof",
]
