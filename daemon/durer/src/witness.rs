use std::collections::{HashMap, HashSet};
use std::path::Path;

use ed25519_dalek::{Signature, Signer, SigningKey, VerifyingKey};

use crate::error::DurerError;
use crate::protocol::{CommitRequest, Timescale, WitnessRole};

const COMMIT_DOMAIN_SEP: &[u8] = b"DURER-COMMIT-V1\0";
const RECEIPT_DOMAIN_SEP: &[u8] = b"DURER-RECEIPT-V1\0";

/// Build the exact domain-separated canonical byte payload signed by Ring-1 witnesses.
pub fn canonical_commit_message(
    timescale: Timescale,
    target_model: &str,
    base_weight_version: u64,
    artifact_digest_hex: &str,
) -> Vec<u8> {
    let mut msg = Vec::with_capacity(128);
    msg.extend_from_slice(COMMIT_DOMAIN_SEP);
    msg.extend_from_slice(timescale.as_str().as_bytes());
    msg.push(0);
    msg.extend_from_slice(target_model.as_bytes());
    msg.push(0);
    msg.extend_from_slice(&base_weight_version.to_be_bytes());
    msg.extend_from_slice(artifact_digest_hex.as_bytes());
    msg
}

/// Build the exact domain-separated canonical byte payload signed by Ring 0 for commit receipts.
pub fn canonical_receipt_message(
    committed_version: u64,
    artifact_digest_hex: &str,
    merkle_root_hex: &str,
    leaf_index: u64,
) -> Vec<u8> {
    let mut msg = Vec::with_capacity(192);
    msg.extend_from_slice(RECEIPT_DOMAIN_SEP);
    msg.extend_from_slice(&committed_version.to_be_bytes());
    msg.extend_from_slice(artifact_digest_hex.as_bytes());
    msg.push(0);
    msg.extend_from_slice(merkle_root_hex.as_bytes());
    msg.push(0);
    msg.extend_from_slice(&leaf_index.to_be_bytes());
    msg
}

/// Validate that a hex string encodes a 32-byte lowercase or uppercase BLAKE3 digest.
pub fn validate_blake3_hex(digest_hex: &str) -> Result<[u8; 32], DurerError> {
    let bytes = hex::decode(digest_hex)
        .map_err(|e| DurerError::InvalidDigest(format!("invalid hex digest: {e}")))?;
    if bytes.len() != 32 {
        return Err(DurerError::InvalidDigest(format!(
            "expected 32-byte digest, got {} bytes",
            bytes.len()
        )));
    }
    let mut arr = [0u8; 32];
    arr.copy_from_slice(&bytes);
    Ok(arr)
}

/// Generate a fresh Ed25519 signing key using OS entropy via `getrandom`.
pub fn generate_ed25519_signing_key() -> Result<SigningKey, DurerError> {
    let mut seed = [0u8; 32];
    getrandom::fill(&mut seed)
        .map_err(|e| DurerError::InvalidSignature(format!("OS RNG failure: {e}")))?;
    Ok(SigningKey::from_bytes(&seed))
}

/// Sign a canonical message with an Ed25519 signing key and return lowercase hex.
pub fn sign_hex(signing_key: &SigningKey, msg: &[u8]) -> String {
    let sig: Signature = signing_key.sign(msg);
    hex::encode(sig.to_bytes())
}

/// Verify an Ed25519 hex signature against a verifying key.
pub fn verify_hex(
    verifying_key: &VerifyingKey,
    msg: &[u8],
    sig_hex: &str,
) -> Result<(), DurerError> {
    let sig_bytes = hex::decode(sig_hex)
        .map_err(|e| DurerError::InvalidSignature(format!("invalid signature hex: {e}")))?;
    let sig_arr: [u8; 64] = sig_bytes.try_into().map_err(|v: Vec<u8>| {
        DurerError::InvalidSignature(format!("expected 64 signature bytes, got {}", v.len()))
    })?;
    let sig = Signature::from_bytes(&sig_arr);
    verifying_key
        .verify_strict(msg, &sig)
        .map_err(|e| DurerError::InvalidSignature(format!("signature verification failed: {e}")))
}

/// Verify a Ring-0 receipt signature against a pinned Ring-0 verifying key.
pub fn verify_ring0_receipt_signature(
    ring0_pubkey: &VerifyingKey,
    committed_version: u64,
    artifact_digest_hex: &str,
    merkle_root_hex: &str,
    leaf_index: u64,
    ring0_signature_hex: &str,
) -> Result<(), DurerError> {
    let msg = canonical_receipt_message(
        committed_version,
        artifact_digest_hex,
        merkle_root_hex,
        leaf_index,
    );
    verify_hex(ring0_pubkey, &msg, ring0_signature_hex)
}

/// Enforce that private key files are mode 0600 or stricter on Unix systems.
#[cfg(unix)]
pub fn enforce_keyfile_permissions(path: &Path) -> Result<(), DurerError> {
    use std::os::unix::fs::PermissionsExt;
    let meta = std::fs::metadata(path)?;
    let mode = meta.permissions().mode() & 0o777;
    if mode & 0o077 != 0 {
        return Err(DurerError::InsecureKeyPermissions {
            path: path.display().to_string(),
            mode,
        });
    }
    Ok(())
}

#[cfg(not(unix))]
pub fn enforce_keyfile_permissions(_path: &Path) -> Result<(), DurerError> {
    Ok(())
}

/// Ring-0 keyring storing registered Ring-1 witness public keys and the Ring-0 signing key.
#[derive(Clone)]
pub struct Keyring {
    pub lean_witness_keys: HashMap<String, VerifyingKey>,
    pub mech_witness_keys: HashMap<String, VerifyingKey>,
    pub ring0_signing_key: SigningKey,
    pub trusted_external_lean_pubkeys: Vec<String>,
    pub trusted_external_mech_pubkeys: Vec<String>,
}

impl Keyring {
    pub fn new(
        lean_witness_keys: HashMap<String, VerifyingKey>,
        mech_witness_keys: HashMap<String, VerifyingKey>,
        ring0_signing_key: SigningKey,
    ) -> Self {
        Self {
            lean_witness_keys,
            mech_witness_keys,
            ring0_signing_key,
            trusted_external_lean_pubkeys: Vec::new(),
            trusted_external_mech_pubkeys: Vec::new(),
        }
    }

    pub fn with_trusted_external_pubkeys(
        mut self,
        lean_pubkeys: Vec<String>,
        mech_pubkeys: Vec<String>,
    ) -> Self {
        self.trusted_external_lean_pubkeys = lean_pubkeys;
        self.trusted_external_mech_pubkeys = mech_pubkeys;
        self
    }

    pub fn ring0_verifying_key(&self) -> VerifyingKey {
        self.ring0_signing_key.verifying_key()
    }

    /// Verify that `req` carries valid, distinct Ed25519 attestations for both LeanParanoid and MechEval.
    pub fn verify_dual_witnesses(&self, req: &CommitRequest) -> Result<(), DurerError> {
        validate_blake3_hex(&req.artifact_digest_hex)?;

        if req.witnesses.len() < 2 {
            return Err(DurerError::InsufficientWitnesses(format!(
                "expected at least 2 distinct witnesses, got {}",
                req.witnesses.len()
            )));
        }

        let msg = canonical_commit_message(
            req.timescale,
            &req.target_model,
            req.base_weight_version,
            &req.artifact_digest_hex,
        );

        let mut seen_ids: HashSet<&str> = HashSet::new();
        let mut seen_pubkeys: HashSet<[u8; 32]> = HashSet::new();
        let mut saw_lean = false;
        let mut saw_mech = false;

        for att in &req.witnesses {
            if !seen_ids.insert(att.witness_id.as_str()) {
                return Err(DurerError::DuplicateWitness(format!(
                    "duplicate witness_id '{}'",
                    att.witness_id
                )));
            }
            let vk = match att.role {
                WitnessRole::LeanParanoid => self.lean_witness_keys.get(&att.witness_id),
                WitnessRole::MechEval => self.mech_witness_keys.get(&att.witness_id),
            }
            .ok_or_else(|| {
                DurerError::UnauthorizedPeer(format!(
                    "unregistered witness '{}' for role {:?}",
                    att.witness_id, att.role
                ))
            })?;

            if !seen_pubkeys.insert(vk.to_bytes()) {
                return Err(DurerError::DuplicateWitness(format!(
                    "duplicate public key for witness '{}'",
                    att.witness_id
                )));
            }

            verify_hex(vk, &msg, &att.signature_hex)?;

            match att.role {
                WitnessRole::LeanParanoid => saw_lean = true,
                WitnessRole::MechEval => saw_mech = true,
            }
        }

        if !(saw_lean && saw_mech) {
            return Err(DurerError::InsufficientWitnesses(
                "commit requires both LeanParanoid and MechEval attestations".to_string(),
            ));
        }
        Ok(())
    }

    /// Sign a Ring-0 commit receipt after synchronization and Merkle commitment succeed.
    pub fn sign_receipt(
        &self,
        committed_version: u64,
        artifact_digest_hex: &str,
        merkle_root_hex: &str,
        leaf_index: u64,
    ) -> String {
        let msg = canonical_receipt_message(
            committed_version,
            artifact_digest_hex,
            merkle_root_hex,
            leaf_index,
        );
        sign_hex(&self.ring0_signing_key, &msg)
    }
}
