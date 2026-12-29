use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use ed25519_dalek::{SigningKey, VerifyingKey};
use serde::{Deserialize, Serialize};

use crate::error::DurerError;
use crate::merkle::verify_inclusion_proof;
use crate::protocol::{CommitReceipt, CommitRequest, Timescale, WitnessAttestation, WitnessRole};
use crate::witness::{
    canonical_commit_message, sign_hex, validate_blake3_hex, verify_ring0_receipt_signature,
};

pub const ATTESTATION_SCHEMA: &str = "durer-adapter-attestation-v1";
pub const ATTESTATION_FILENAME: &str = "attestation.json";
pub const DIR_RECEIPT_FILENAME: &str = "durer.receipt.sig";

/// Canonical adapter directory attestation hashed and submitted to `durer-commitd`.
/// Alphabetical field order mirrors Python `json.dumps(..., sort_keys=True)`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AdapterAttestation {
    pub adapter_files: BTreeMap<String, String>,
    pub adapter_id: String,
    pub adapter_type: String,
    pub anchor_kl_source: Option<String>,
    pub base_model_id: String,
    pub base_model_revision: String,
    pub certificate_blake3: Option<String>,
    pub certificate_mode: String,
    /// Digest of grader, manifest, test rows and eval settings. Omitted when absent, so
    /// attestations written before it existed keep their bytes and digest.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eval_cone_blake3: Option<String>,
    pub eval_manifest_sha256: Option<String>,
    pub max_logit_shift: Option<f64>,
    pub measured_anchor_kl: Option<f64>,
    pub promotion_json_blake3: String,
    pub schema: String,
    pub task_id: String,
}

/// Receipt record persisted inside an adapter directory as `durer.receipt.sig`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdapterReceiptRecord {
    pub adapter_id: String,
    pub artifact_digest_hex: String,
    pub committed_version: u64,
    pub base_weight_version: u64,
    pub timescale: String,
    pub target_model: String,
    pub merkle_root_hex: String,
    pub leaf_index: u64,
    pub inclusion_proof: Vec<String>,
    pub ring0_signature_hex: String,
    pub sync_mode: String,
    pub elapsed_ms: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ring0_pubkey_hex: Option<String>,
}

/// Verified adapter metadata returned by `verify_adapter_directory_receipt`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VerifiedAdapterReceipt {
    pub adapter_id: String,
    pub committed_version: u64,
    pub artifact_digest_hex: String,
    pub merkle_root_hex: String,
    pub leaf_index: u64,
    pub verified_files: Vec<String>,
}

/// Compute lowercase 64-char hex BLAKE3 digest of `data`.
pub fn blake3_hex(data: &[u8]) -> String {
    hex::encode(blake3::hash(data).as_bytes())
}

fn collect_relative_files(
    root: &Path,
    dir: &Path,
    out: &mut BTreeMap<String, String>,
) -> Result<(), DurerError> {
    let mut entries: Vec<PathBuf> = Vec::new();
    for entry in fs::read_dir(dir)? {
        entries.push(entry?.path());
    }
    entries.sort();
    for path in entries {
        if path.is_dir() {
            collect_relative_files(root, &path, out)?;
        } else if path.is_file() {
            let rel = path
                .strip_prefix(root)
                .map_err(|e| DurerError::InvalidInput(e.to_string()))?
                .to_string_lossy()
                .replace('\\', "/");
            if rel == ATTESTATION_FILENAME || rel == DIR_RECEIPT_FILENAME {
                continue;
            }
            out.insert(rel, blake3_hex(&fs::read(&path)?));
        }
    }
    Ok(())
}

/// Hash every non-attestation payload file inside `adapter_dir` using BLAKE3.
pub fn hash_adapter_directory(adapter_dir: &Path) -> Result<BTreeMap<String, String>, DurerError> {
    if !adapter_dir.is_dir() {
        return Err(DurerError::NotFound(format!(
            "adapter directory not found: {}",
            adapter_dir.display()
        )));
    }
    let mut files = BTreeMap::new();
    collect_relative_files(adapter_dir, adapter_dir, &mut files)?;
    if files.is_empty() {
        return Err(DurerError::InvalidInput(format!(
            "adapter directory contains no payload files: {}",
            adapter_dir.display()
        )));
    }
    Ok(files)
}

#[derive(Debug, Deserialize)]
struct PromotionDigestFields {
    promote: Option<bool>,
    anchor_kl: Option<f64>,
    max_logit_shift: Option<f64>,
    anchor_kl_source: Option<String>,
    eval_cone_blake3: Option<String>,
}

/// Build `attestation.json` inside `adapter_dir` and return `(path, blake3_hex, attestation)`.
#[allow(clippy::too_many_arguments)]
pub fn build_adapter_attestation(
    adapter_dir: &Path,
    adapter_id: &str,
    adapter_type: &str,
    base_model_id: &str,
    base_model_revision: &str,
    task_id: &str,
    eval_manifest_sha256: Option<&str>,
    promotion_path: &Path,
    certificate_path: Option<&Path>,
    certificate_mode: &str,
) -> Result<(PathBuf, String, AdapterAttestation), DurerError> {
    if !adapter_dir.is_dir() {
        return Err(DurerError::NotFound(format!(
            "adapter directory not found: {}",
            adapter_dir.display()
        )));
    }
    if !promotion_path.is_file() {
        return Err(DurerError::NotFound(format!(
            "promotion.json not found: {}",
            promotion_path.display()
        )));
    }
    let promo_bytes = fs::read(promotion_path)?;
    let promo: PromotionDigestFields = serde_json::from_slice(&promo_bytes)?;
    if !promo.promote.unwrap_or(false) {
        return Err(DurerError::InvalidInput(format!(
            "cannot attest unpromoted adapter ({} has promote=false)",
            promotion_path.display()
        )));
    }

    let cert_blake3 = if certificate_mode == "lean" {
        let cert_p = certificate_path.ok_or_else(|| {
            DurerError::InvalidInput(
                "certificate_mode='lean' requires --certificate pointing to a passing certificate.json"
                    .to_string(),
            )
        })?;
        if !cert_p.is_file() {
            return Err(DurerError::NotFound(format!(
                "certificate.json not found for certificate_mode='lean': {}",
                cert_p.display()
            )));
        }
        let cert_bytes = fs::read(cert_p)?;
        let cert_val: serde_json::Value = serde_json::from_slice(&cert_bytes).map_err(|e| {
            DurerError::InvalidInput(format!(
                "invalid certificate JSON {}: {e}",
                cert_p.display()
            ))
        })?;
        if cert_val.get("envelope_pass").and_then(|v| v.as_bool()) != Some(true) {
            return Err(DurerError::InvalidInput(format!(
                "cannot attest adapter with certificate_mode='lean': {} does not have envelope_pass=true",
                cert_p.display()
            )));
        }
        Some(blake3_hex(&cert_bytes))
    } else {
        match certificate_path {
            Some(p) if p.is_file() => Some(blake3_hex(&fs::read(p)?)),
            _ => None,
        }
    };

    let attestation = AdapterAttestation {
        adapter_files: hash_adapter_directory(adapter_dir)?,
        adapter_id: adapter_id.to_string(),
        adapter_type: adapter_type.to_string(),
        anchor_kl_source: promo.anchor_kl_source,
        base_model_id: base_model_id.to_string(),
        base_model_revision: base_model_revision.to_string(),
        certificate_blake3: cert_blake3,
        certificate_mode: certificate_mode.to_string(),
        eval_cone_blake3: promo.eval_cone_blake3,
        eval_manifest_sha256: eval_manifest_sha256.map(ToString::to_string),
        max_logit_shift: promo.max_logit_shift,
        measured_anchor_kl: promo.anchor_kl,
        promotion_json_blake3: blake3_hex(&promo_bytes),
        schema: ATTESTATION_SCHEMA.to_string(),
        task_id: task_id.to_string(),
    };

    let mut json_str = serde_json::to_string_pretty(&attestation)?;
    json_str.push('\n');
    let att_path = adapter_dir.join(ATTESTATION_FILENAME);
    fs::write(&att_path, json_str.as_bytes())?;
    let digest = blake3_hex(json_str.as_bytes());
    Ok((att_path, digest, attestation))
}

/// Sign a Ring-1 Ed25519 `WitnessAttestation` using canonical commit framing.
pub fn sign_adapter_witness(
    witness_id: &str,
    role: WitnessRole,
    signing_key: &SigningKey,
    timescale: Timescale,
    target_model: &str,
    base_weight_version: u64,
    artifact_digest_hex: &str,
) -> WitnessAttestation {
    let msg = canonical_commit_message(
        timescale,
        target_model,
        base_weight_version,
        artifact_digest_hex,
    );
    WitnessAttestation {
        witness_id: witness_id.to_string(),
        role,
        signature_hex: sign_hex(signing_key, &msg),
    }
}

/// Verify an RFC-6962 inclusion proof for a `CommitReceipt` given the exact committed `CommitRequest`.
pub fn verify_receipt_inclusion(
    req: &CommitRequest,
    receipt: &CommitReceipt,
) -> Result<bool, DurerError> {
    let leaf_bytes = serde_json::to_vec(req)?;
    let root = validate_blake3_hex(&receipt.merkle_root_hex)?;
    let mut path = Vec::with_capacity(receipt.inclusion_proof.len());
    for h in &receipt.inclusion_proof {
        path.push(validate_blake3_hex(h)?);
    }
    Ok(verify_inclusion_proof(
        &leaf_bytes,
        receipt.leaf_index,
        receipt.leaf_index + 1,
        &path,
        &root,
    ))
}

/// Fail-closed verification of a trained adapter directory receipt, Ring-0 Ed25519 signature, and BLAKE3 digests.
pub fn verify_adapter_directory_receipt(
    ring0_pubkey_hex: &str,
    adapter_dir: &Path,
    promotion_path: Option<&Path>,
    certificate_path: Option<&Path>,
) -> Result<VerifiedAdapterReceipt, DurerError> {
    let pub_bytes = validate_blake3_hex(ring0_pubkey_hex.trim())?;
    let vk = VerifyingKey::from_bytes(&pub_bytes)
        .map_err(|e| DurerError::InvalidSignature(format!("invalid Ring-0 public key: {e}")))?;

    let receipt_path = adapter_dir.join(DIR_RECEIPT_FILENAME);
    let att_path = adapter_dir.join(ATTESTATION_FILENAME);
    if !receipt_path.is_file() {
        return Err(DurerError::NotFound(format!(
            "missing directory receipt: {}",
            receipt_path.display()
        )));
    }
    if !att_path.is_file() {
        return Err(DurerError::NotFound(format!(
            "missing adapter attestation: {}",
            att_path.display()
        )));
    }

    let receipt: AdapterReceiptRecord = serde_json::from_slice(&fs::read(&receipt_path)?)?;
    let att_bytes = fs::read(&att_path)?;
    let att: AdapterAttestation = serde_json::from_slice(&att_bytes)?;

    let actual_att_digest = blake3_hex(&att_bytes);
    if actual_att_digest != receipt.artifact_digest_hex {
        return Err(DurerError::InvalidDigest(format!(
            "attestation BLAKE3 mismatch: expected {}, got {}",
            receipt.artifact_digest_hex, actual_att_digest
        )));
    }

    validate_blake3_hex(&receipt.merkle_root_hex)?;
    for item in &receipt.inclusion_proof {
        validate_blake3_hex(item)?;
    }

    verify_ring0_receipt_signature(
        &vk,
        receipt.committed_version,
        &receipt.artifact_digest_hex,
        &receipt.merkle_root_hex,
        receipt.leaf_index,
        &receipt.ring0_signature_hex,
    )?;

    if att.schema != ATTESTATION_SCHEMA {
        return Err(DurerError::InvalidInput(format!(
            "unexpected attestation schema: {}",
            att.schema
        )));
    }
    if att.adapter_id != receipt.adapter_id {
        return Err(DurerError::InvalidDigest(
            "attestation adapter_id does not match receipt adapter_id".to_string(),
        ));
    }

    let actual_files = hash_adapter_directory(adapter_dir)?;
    if actual_files != att.adapter_files {
        return Err(DurerError::InvalidDigest(
            "adapter directory files do not match attested BLAKE3 digests".to_string(),
        ));
    }

    let default_promo = adapter_dir.join("promotion.json");
    let promo_p = promotion_path.unwrap_or(&default_promo);
    if !promo_p.is_file() {
        return Err(DurerError::NotFound(format!(
            "missing promotion.json for verification: {}",
            promo_p.display()
        )));
    }
    if blake3_hex(&fs::read(promo_p)?) != att.promotion_json_blake3 {
        return Err(DurerError::InvalidDigest(
            "promotion.json BLAKE3 digest mismatch".to_string(),
        ));
    }

    if let Some(expected_cert_digest) = &att.certificate_blake3 {
        let default_cert = adapter_dir.join("certificate.json");
        let cert_p = certificate_path.unwrap_or(&default_cert);
        if !cert_p.is_file() {
            return Err(DurerError::NotFound(format!(
                "missing attested certificate file: {}",
                cert_p.display()
            )));
        }
        if &blake3_hex(&fs::read(cert_p)?) != expected_cert_digest {
            return Err(DurerError::InvalidDigest(
                "certificate BLAKE3 digest mismatch".to_string(),
            ));
        }
    }

    Ok(VerifiedAdapterReceipt {
        adapter_id: receipt.adapter_id,
        committed_version: receipt.committed_version,
        artifact_digest_hex: receipt.artifact_digest_hex,
        merkle_root_hex: receipt.merkle_root_hex,
        leaf_index: receipt.leaf_index,
        verified_files: actual_files.into_keys().collect(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::merkle::MerkleTree;
    use crate::protocol::{CommitRequest, SyncPayload};
    use crate::witness::{canonical_receipt_message, generate_ed25519_signing_key};
    use tempfile::tempdir;

    #[test]
    fn build_and_verify_adapter_directory_receipt_detects_tampering() {
        let dir = tempdir().unwrap();
        let ad_dir = dir.path().join("adapter");
        fs::create_dir_all(&ad_dir).unwrap();
        fs::write(ad_dir.join("adapter_model.safetensors"), b"weights-v1").unwrap();
        let promo_path = dir.path().join("promotion.json");
        fs::write(
            &promo_path,
            r#"{"promote":true,"anchor_kl":0.0012,"max_logit_shift":0.04,"anchor_kl_source":"measured"}"#,
        )
        .unwrap();

        let cert_path = dir.path().join("certificate.json");
        fs::write(&cert_path, r#"{"envelope_pass":true}"#).unwrap();

        let (att_path, digest, _) = build_adapter_attestation(
            &ad_dir,
            "adapter-001",
            "lora",
            "Qwen/Qwen3-0.6B",
            "main",
            "text2sql",
            None,
            &promo_path,
            Some(&cert_path),
            "lean",
        )
        .unwrap();
        assert!(att_path.is_file());

        // Issue #27: certificate_mode="lean" refuses missing or failing certificate.json.
        assert!(
            build_adapter_attestation(
                &ad_dir,
                "adapter-missing-cert",
                "lora",
                "Qwen/Qwen3-0.6B",
                "main",
                "text2sql",
                None,
                &promo_path,
                None,
                "lean",
            )
            .is_err()
        );
        let bad_cert_path = dir.path().join("bad_certificate.json");
        fs::write(&bad_cert_path, r#"{"envelope_pass":false}"#).unwrap();
        assert!(
            build_adapter_attestation(
                &ad_dir,
                "adapter-bad-cert",
                "lora",
                "Qwen/Qwen3-0.6B",
                "main",
                "text2sql",
                None,
                &promo_path,
                Some(&bad_cert_path),
                "lean",
            )
            .is_err()
        );

        let lean_sk = generate_ed25519_signing_key().unwrap();
        let mech_sk = generate_ed25519_signing_key().unwrap();
        let ring0_sk = generate_ed25519_signing_key().unwrap();
        let ring0_pk_hex = hex::encode(ring0_sk.verifying_key().to_bytes());

        let req = CommitRequest {
            request_id: "req-1".to_string(),
            timescale: Timescale::Tau1,
            target_model: "Qwen/Qwen3-0.6B".to_string(),
            base_weight_version: 0,
            artifact_digest_hex: digest.clone(),
            payload: SyncPayload::LoraAdapter {
                adapter_id: "adapter-001".to_string(),
                source_path: att_path.display().to_string(),
            },
            witnesses: vec![
                sign_adapter_witness(
                    "lean_witness_1",
                    WitnessRole::LeanParanoid,
                    &lean_sk,
                    Timescale::Tau1,
                    "Qwen/Qwen3-0.6B",
                    0,
                    &digest,
                ),
                sign_adapter_witness(
                    "mech_witness_1",
                    WitnessRole::MechEval,
                    &mech_sk,
                    Timescale::Tau1,
                    "Qwen/Qwen3-0.6B",
                    0,
                    &digest,
                ),
            ],
        };

        let mut tree = MerkleTree::new();
        let (leaf_idx, root, proof) = tree.append(serde_json::to_vec(&req).unwrap());
        let root_hex = hex::encode(root);
        let sig_hex = sign_hex(
            &ring0_sk,
            &canonical_receipt_message(1, &digest, &root_hex, leaf_idx),
        );

        let commit_receipt = CommitReceipt {
            committed_version: 1,
            base_weight_version: 0,
            timescale: Timescale::Tau1,
            target_model: "Qwen/Qwen3-0.6B".to_string(),
            artifact_digest_hex: digest.clone(),
            merkle_root_hex: root_hex.clone(),
            leaf_index: leaf_idx,
            inclusion_proof: proof.iter().map(hex::encode).collect(),
            ring0_signature_hex: sig_hex.clone(),
            sync_mode: "LoraHotSwap".to_string(),
            elapsed_ms: 4,
        };
        assert!(verify_receipt_inclusion(&req, &commit_receipt).unwrap());

        let dir_rec = AdapterReceiptRecord {
            adapter_id: "adapter-001".to_string(),
            artifact_digest_hex: digest,
            committed_version: 1,
            base_weight_version: 0,
            timescale: "Tau1".to_string(),
            target_model: "Qwen/Qwen3-0.6B".to_string(),
            merkle_root_hex: root_hex,
            leaf_index: leaf_idx,
            inclusion_proof: commit_receipt.inclusion_proof.clone(),
            ring0_signature_hex: sig_hex,
            sync_mode: "LoraHotSwap".to_string(),
            elapsed_ms: 4,
            ring0_pubkey_hex: Some(ring0_pk_hex.clone()),
        };
        fs::write(
            ad_dir.join(DIR_RECEIPT_FILENAME),
            serde_json::to_string_pretty(&dir_rec).unwrap(),
        )
        .unwrap();

        let verified = verify_adapter_directory_receipt(
            &ring0_pk_hex,
            &ad_dir,
            Some(&promo_path),
            Some(&cert_path),
        )
        .unwrap();
        assert_eq!(verified.committed_version, 1);
        assert_eq!(verified.verified_files, vec!["adapter_model.safetensors"]);

        // Tamper with weight file and verify fail-closed rejection (TST-018).
        fs::write(ad_dir.join("adapter_model.safetensors"), b"tampered").unwrap();
        assert!(
            verify_adapter_directory_receipt(
                &ring0_pk_hex,
                &ad_dir,
                Some(&promo_path),
                Some(&cert_path)
            )
            .is_err()
        );
    }
}
