//! Core Ring-0 protocol framing, Ed25519 dual-witness attestation, and RFC-6962 BLAKE3 Merkle ledger for Durer.
//!
//! # Example
//!
//! ```rust
//! use durer::{MerkleTree, verify_inclusion_proof};
//!
//! let mut tree = MerkleTree::new();
//! let (leaf_idx, root, proof) = tree.append(b"commit-v1".to_vec());
//! assert!(verify_inclusion_proof(b"commit-v1", leaf_idx, tree.len(), &proof, &root));
//! ```

#![forbid(unsafe_code)]

pub mod arch_registry;
pub mod attestation;
pub mod curriculum;
pub mod edge_protocol;
pub mod error;
pub mod loop_core;
pub mod mech_safety;
pub mod merkle;
pub mod protocol;
pub mod report;
pub mod rpc_client;
pub mod self_hpo;
pub mod sleep_consolidation;
pub mod spec_governor;
pub mod splits;
pub mod static_gate;
pub mod stats;
pub mod sync_core;
pub mod tasks_eval;
pub mod witness;

pub use arch_registry::{
    LayerGroupSpec, ModelArchSpec, all_model_specs, get_model_spec, validate_apache2_license,
};
pub use attestation::{
    ATTESTATION_FILENAME, ATTESTATION_SCHEMA, AdapterAttestation, AdapterReceiptRecord,
    DIR_RECEIPT_FILENAME, VerifiedAdapterReceipt, blake3_hex, build_adapter_attestation,
    hash_adapter_directory, sign_adapter_witness, verify_adapter_directory_receipt,
    verify_receipt_inclusion,
};
pub use curriculum::{
    CurriculumItem, CurriculumMix, DEFAULT_ZERO_SIGNAL_THRESHOLD, FrontierStats,
    MIN_HUMAN_ANCHOR_FRACTION, azr_proposer_reward, evaluate_frontier_stats,
    mix_curriculum_provenance,
};
pub use edge_protocol::{
    DEFAULT_ALLOWED_ORIGINS, LOOPBACK_HOSTS, REGISTERED_TASKS, export_portable_skill_md,
    handle_mcp_jsonrpc_value, is_loopback_host, is_origin_allowed,
};
pub use error::DurerError;
pub use loop_core::{
    FinalCheckpointInfo, LoopLedger, SelectedCheckpoint, build_selection_report,
    collect_certificate_file_hashes, evaluate_certificate_envelope, final_info,
    float_to_rational_expr, generate_solution_lean, select_checkpoint, select_checkpoint_by_tv,
    utc_now_rfc3339,
};
pub use mech_safety::{
    DEFAULT_MAX_FISHER_IGS, DEFAULT_MIN_CIRCUIT_CPR, DeltaCrosscoderReport, EapIgReport,
    ExternalMechAttestation, IgsReport, MECH_ATTESTATION_SCHEMA, PvgRedTeamReport,
    compute_fisher_rao_igs, evaluate_eap_ig_circuit_preservation, evaluate_pvg_redteam,
    rank_delta_crosscoder_latents, sign_external_mech_attestation,
    verify_external_mech_attestation, verify_external_mech_attestation_with_trusted_keys,
};
pub use merkle::{
    MerkleTree, PersistentLedger, empty_root, hash_leaf, hash_node, verify_inclusion_proof,
};
pub use protocol::{
    CommitReceipt, CommitRequest, DaemonRequest, DaemonResponse, MAX_FRAME_BYTES, SyncPayload,
    Timescale, WitnessAttestation, WitnessRole, read_frame, write_frame,
};
pub use report::generate_html_report;
pub use rpc_client::{commit_adapter_to_commitd_sync, query_commitd_head_sync, unix_rpc_call};
pub use self_hpo::{
    AIDE85Bandit, DRAFTING_ARMS, EDIT_SURFACES, FailureMemoryGate, GSMEArchive, GSMECell,
    HarnessPatch, default_candidate_patches, is_valid_drafting_arm, is_valid_edit_surface,
    validate_evolve_blocks,
};
pub use sleep_consolidation::{
    DEFAULT_IPO_BETA, DEFAULT_SLEEP_CYCLE_STEPS, EPISODIC_PAYLOAD_KINDS, IpoPairMetrics,
    MemoryRoutingDecision, SLEEP_DEFLATION_TRIGGER, SleepTriggerDecision,
    compute_ipo_preference_loss, evaluate_sleep_trigger, route_memory_payload,
};
pub use spec_governor::{
    DEFAULT_IS_CLIP_HIGH, DEFAULT_IS_CLIP_LOW, DEFAULT_MIN_ACCEPTANCE_RATE,
    DEFAULT_OFF_POLICY_KL_THRESHOLD, MAX_SPEC_BATCH_CONCURRENCY, MAX_SPEC_DRAFT_DEPTH,
    OffPolicyBatchMask, SequenceOffPolicyMask, SpeculativeDecision, compute_off_policy_kl_mask,
    evaluate_speculative_governor,
};
pub use splits::{
    SPLIT_NAMES, SplitManifest, assert_no_split_leakage, build_split_manifest, load_split_manifest,
    sha256_hex, write_split_manifest,
};
pub use static_gate::{
    BINARY32_UNIT_ROUNDOFF, CommitEnvelopeCert, ExternalLeanAttestation, KNOWN_PARANOID_KERNELS,
    KernelCheckOutcome, LEAN_ATTESTATION_SCHEMA, MAX_LEAN_TOKENS, MatrixF32,
    PARANOID_MULTI_KERNELS, PERMITTED_AXIOMS, ParanoidReplayReport, REQUIRED_KERNELS,
    REQUIRED_PARANOID_KERNELS, StaticAuditResult, audit_comparator_config, audit_solution_source,
    evaluate_paranoid_replay, sign_external_lean_attestation, verify_commit_envelope_numerics,
    verify_external_lean_attestation, verify_external_lean_attestation_with_trusted_keys,
    verify_lossless_rejection_sampling,
};
pub use stats::{
    DEFAULT_BET_GRID, DEFAULT_EVALUE_ALPHA, DEFAULT_KL_BUDGET, DEFAULT_MIN_N, EValueReport,
    EValueRound, KL_BUDGET_SOURCE, MultiSeedSummary, PowerReport, PromotionDecision,
    SequentialEProcess, calibrate_accept_threshold, clopper_pearson_upper,
    combine_multiseed_decisions, discordant_rate_from_regression, exact_mcnemar_pvalue,
    min_detectable_effect, normal_inv_cdf, paired_e_value, paired_z_score, power_report,
    promotion_decision_from_jsonl, promotion_decision_from_pairs, ratify_harness_promotion,
    ratify_meta_editor_ignition, required_n, sequential_e_process,
};
pub use sync_core::{
    ResolvedLora, SPARSE_DELTA_BUNDLE_SCHEMA, SparseDeltaBundle, SparseShardDeltaRaw,
    adapter_receipt_record_from_commit, apply_shard_delta_raw, compute_shard_delta_raw,
    digest_adapter_attestation_file, read_and_verify_sparse_delta_bundle, resolve_cas_lora_receipt,
    two_bucket_pack_sizes, verify_lora_source_attestation, verify_merkle_inclusion_hex,
    write_sparse_delta_bundle,
};
pub use tasks_eval::{
    extract_completion_answer, extract_reference_answer, is_gsm8k_correct, normalize_number,
};
pub use witness::{
    Keyring, canonical_commit_message, canonical_receipt_message, enforce_keyfile_permissions,
    generate_ed25519_signing_key, sign_hex, validate_blake3_hex, verify_hex,
    verify_ring0_receipt_signature,
};
