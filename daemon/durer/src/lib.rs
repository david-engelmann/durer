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

pub mod error;
pub mod merkle;
pub mod protocol;
pub mod witness;

pub use error::DurerError;
pub use merkle::{
    MerkleTree, PersistentLedger, empty_root, hash_leaf, hash_node, verify_inclusion_proof,
};
pub use protocol::{
    CommitReceipt, CommitRequest, DaemonRequest, DaemonResponse, MAX_FRAME_BYTES, SyncPayload,
    Timescale, WitnessAttestation, WitnessRole, read_frame, write_frame,
};
pub use witness::{
    Keyring, canonical_commit_message, canonical_receipt_message, enforce_keyfile_permissions,
    generate_ed25519_signing_key, sign_hex, validate_blake3_hex, verify_hex,
    verify_ring0_receipt_signature,
};
