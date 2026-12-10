---
id: TSD-001
profile: durer-spec-v1
status: accepted
---

# TSD-001: Multi-Timescale Substrates, Symmetry Registry, and Sparse Sync

## Technical Contracts

<!-- CTR:CTR-011 -> REQ-001 -->
### CTR-011: Canonical Per-Layer Architecture & Symmetry Registry
`durer.arch_registry` MUST expose exact text parameter counts, layer counts, attention types (`gqa`, `Qwen3_5GatedDeltaNet`, `full_attention`, `sliding_attention`, `full_attention_k_eq_v`), `has_v_proj` / `has_double_width_gated_q` flags, and symmetry groups (`O(d_k)`, `GL(d_k)`, `S_512`) for every Apache-2.0 checkpoint in the foundation stack.

<!-- CTR:CTR-012 -> REQ-004 -->
### CTR-012: Substrate Routing & Empirical Constraints
The substrate router MUST restrict `TinyLoRA` (`u=1..13`) strictly to binary/programmatic verifiable RL tasks, bar exact episodic/biographical records from parametric `Cartridges` baking, and require a paired `2σ` gate before ratifying `GSME` harness promotions.

<!-- CTR:CTR-013 -> REQ-004 -->
### CTR-013: IEEE-754 FP32 Side-Branch Mandate for Surgical Edits
`τ₂` `EvoEdit` / `SPACE-LoRA` surgical deltas MUST accumulate in unmerged `FP32` side-branches rather than in-place `BF16` merges to prevent `~5.4e4x` null-space quantization leakage, triggering `τ₄` sleep consolidation at 60% null-space deflation.

<!-- CTR:CTR-014 -> REQ-007 -->
### CTR-014: Shard-Local Integer-View Sparse Delta & Signed LoRA Resolver
`durer.sync_plugins.verl_delta_sharded` MUST compare FSDP2 shards using bit-exact unsigned integer views (`uint16`/`uint32`/`uint8`) and attach `BLAKE3` shard digests verified before reconstruction. `DurerLoRAReceiptResolver` MUST verify both payload `BLAKE3` digest and `Ring 0` Ed25519 `.receipt.sig` before loading adapters.
