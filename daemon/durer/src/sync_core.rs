use std::fs;
use std::path::{Path, PathBuf};

use ed25519_dalek::VerifyingKey;
use serde::{Deserialize, Serialize};

use crate::attestation::{
    ATTESTATION_FILENAME, ATTESTATION_SCHEMA, AdapterAttestation, AdapterReceiptRecord, blake3_hex,
};
use crate::error::DurerError;
use crate::merkle::verify_inclusion_proof;
use crate::witness::verify_ring0_receipt_signature;

/// Verified runtime LoRA adapter metadata returned by [`resolve_cas_lora_receipt`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResolvedLora {
    pub lora_name: String,
    pub adapter_path: PathBuf,
    pub artifact_digest_hex: String,
    pub committed_version: u64,
    pub merkle_root_hex: String,
    pub leaf_index: u64,
}

pub const SPARSE_DELTA_BUNDLE_SCHEMA: &str = "durer-sparse-delta-bundle-v1";

/// Bit-exact sparse FSDP2 shard delta encoded with raw unsigned element byte chunks.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SparseShardDeltaRaw {
    pub shard_id: String,
    pub shape: Vec<usize>,
    pub dtype_str: String,
    pub itemsize: usize,
    pub counts: Vec<i64>,
    pub idx_concat: Vec<i32>,
    pub val_bytes: Vec<u8>,
    pub total_elements: usize,
    pub changed_elements: usize,
    pub blake3_hex: String,
}

/// Verified sparse FSDP2 shard delta bundle with bounded-memory packing buckets.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SparseDeltaBundle {
    pub schema: String,
    pub max_bucket_bytes: usize,
    pub bucket_indices: Vec<Vec<usize>>,
    pub shard_digests: Vec<String>,
    pub total_changed_bytes: u64,
    pub bundle_digest_hex: String,
    pub shards: Vec<SparseShardDeltaRaw>,
}

fn decode_32_bytes(hex_str: &str, label: &str) -> Result<[u8; 32], DurerError> {
    let raw = hex::decode(hex_str.trim())
        .map_err(|e| DurerError::InvalidInput(format!("invalid {label} hex: {e}")))?;
    raw.try_into().map_err(|v: Vec<u8>| {
        DurerError::InvalidInput(format!("{label} must decode to 32 bytes, got {}", v.len()))
    })
}

/// Verify an RFC-6962 BLAKE3 inclusion proof expressed as hex strings.
pub fn verify_merkle_inclusion_hex(
    leaf_bytes: &[u8],
    leaf_index: u64,
    tree_size: u64,
    audit_path_hex: &[String],
    expected_root_hex: &str,
) -> bool {
    if tree_size == 0 || leaf_index >= tree_size {
        return false;
    }
    let Ok(expected_root) = decode_32_bytes(expected_root_hex, "expected_root") else {
        return false;
    };
    let mut audit_path = Vec::with_capacity(audit_path_hex.len());
    for node_hex in audit_path_hex {
        let Ok(node) = decode_32_bytes(node_hex, "audit_path node") else {
            return false;
        };
        audit_path.push(node);
    }
    verify_inclusion_proof(
        leaf_bytes,
        leaf_index,
        tree_size,
        &audit_path,
        &expected_root,
    )
}

#[derive(Debug, Deserialize)]
struct CasReceiptRecord {
    adapter_id: Option<String>,
    artifact_digest_hex: Option<String>,
    committed_version: Option<u64>,
    merkle_root_hex: Option<String>,
    leaf_index: Option<u64>,
    ring0_signature_hex: Option<String>,
}

/// Locate and verify `<cas_dir>/<digest>/<lora_name>.receipt.sig` fail-closed against `ring0_pubkey_hex`.
pub fn resolve_cas_lora_receipt(
    ring0_pubkey_hex: &str,
    cas_dir: &Path,
    lora_name: &str,
    artifact_digest_hex: Option<&str>,
) -> Result<ResolvedLora, DurerError> {
    let pk_bytes = decode_32_bytes(ring0_pubkey_hex, "ring0_pubkey_hex")?;
    let verifying_key = VerifyingKey::from_bytes(&pk_bytes)
        .map_err(|e| DurerError::InvalidSignature(format!("invalid Ed25519 public key: {e}")))?;

    let mut candidate_dirs: Vec<PathBuf> = Vec::new();
    if let Some(digest) = artifact_digest_hex {
        candidate_dirs.push(cas_dir.join(digest));
    } else if cas_dir.is_dir() {
        for entry in fs::read_dir(cas_dir)? {
            let p = entry?.path();
            if p.is_dir() {
                candidate_dirs.push(p);
            }
        }
        candidate_dirs.sort_by(|a, b| b.cmp(a));
    }

    let mut receipt_path: Option<PathBuf> = None;
    for dir in candidate_dirs {
        let cand = dir.join(format!("{lora_name}.receipt.sig"));
        if cand.is_file() {
            receipt_path = Some(cand);
            break;
        }
    }
    let receipt_path = receipt_path.ok_or_else(|| {
        DurerError::InvalidSignature(format!(
            "Missing Ring-0 receipt for adapter '{lora_name}' under {}",
            cas_dir.display()
        ))
    })?;

    let raw = fs::read_to_string(&receipt_path).map_err(|e| {
        DurerError::InvalidSignature(format!(
            "Unreadable receipt {}: {e}",
            receipt_path.display()
        ))
    })?;
    let receipt: CasReceiptRecord = serde_json::from_str(&raw).map_err(|e| {
        DurerError::InvalidSignature(format!(
            "Unreadable receipt {}: {e}",
            receipt_path.display()
        ))
    })?;

    if receipt.adapter_id.as_deref() != Some(lora_name) {
        return Err(DurerError::InvalidSignature(format!(
            "Receipt adapter_id {:?} != '{}'",
            receipt.adapter_id, lora_name
        )));
    }
    let digest_hex = receipt.artifact_digest_hex.unwrap_or_default();
    if let Some(expected_digest) = artifact_digest_hex
        && digest_hex != expected_digest
    {
        return Err(DurerError::InvalidSignature(
            "Receipt artifact_digest_hex mismatch".to_string(),
        ));
    }

    let parent_dir = receipt_path
        .parent()
        .ok_or_else(|| DurerError::InvalidInput("receipt has no parent directory".to_string()))?;
    let adapter_path = parent_dir.join(format!("{lora_name}.safetensors"));
    if !adapter_path.is_file() {
        return Err(DurerError::InvalidSignature(format!(
            "Missing staged adapter binary: {}",
            adapter_path.display()
        )));
    }

    let actual_digest = blake3_hex(&fs::read(&adapter_path)?);
    if actual_digest != digest_hex {
        return Err(DurerError::InvalidDigest(format!(
            "Adapter BLAKE3 mismatch: expected {digest_hex}, got {actual_digest}"
        )));
    }

    let committed_version = receipt.committed_version.ok_or_else(|| {
        DurerError::InvalidSignature("Receipt missing committed_version".to_string())
    })?;
    let merkle_root_hex = receipt
        .merkle_root_hex
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            DurerError::InvalidSignature("Receipt missing merkle_root_hex".to_string())
        })?;
    let leaf_index = receipt
        .leaf_index
        .ok_or_else(|| DurerError::InvalidSignature("Receipt missing leaf_index".to_string()))?;
    let sig_hex = receipt.ring0_signature_hex.unwrap_or_default();

    verify_ring0_receipt_signature(
        &verifying_key,
        committed_version,
        &digest_hex,
        &merkle_root_hex,
        leaf_index,
        &sig_hex,
    )
    .map_err(|e| {
        DurerError::InvalidSignature(format!(
            "Ring-0 Ed25519 signature verification failed for '{lora_name}': {e}"
        ))
    })?;

    Ok(ResolvedLora {
        lora_name: lora_name.to_string(),
        adapter_path,
        artifact_digest_hex: digest_hex,
        committed_version,
        merkle_root_hex,
        leaf_index,
    })
}

/// Build an [`AdapterReceiptRecord`] from a [`crate::protocol::CommitReceipt`].
pub fn adapter_receipt_record_from_commit(
    adapter_id: &str,
    receipt: &crate::protocol::CommitReceipt,
    ring0_pubkey_hex: Option<String>,
) -> AdapterReceiptRecord {
    AdapterReceiptRecord {
        adapter_id: adapter_id.to_string(),
        artifact_digest_hex: receipt.artifact_digest_hex.clone(),
        committed_version: receipt.committed_version,
        base_weight_version: receipt.base_weight_version,
        timescale: receipt.timescale.as_str().to_string(),
        target_model: receipt.target_model.clone(),
        merkle_root_hex: receipt.merkle_root_hex.clone(),
        leaf_index: receipt.leaf_index,
        inclusion_proof: receipt.inclusion_proof.clone(),
        ring0_signature_hex: receipt.ring0_signature_hex.clone(),
        sync_mode: receipt.sync_mode.clone(),
        elapsed_ms: receipt.elapsed_ms,
        ring0_pubkey_hex,
    }
}

/// Read `<adapter_dir>/attestation.json` and return its BLAKE3 digest.
pub fn digest_adapter_attestation_file(
    adapter_dir: &Path,
) -> Result<(PathBuf, String), DurerError> {
    let att_path = adapter_dir.join(ATTESTATION_FILENAME);
    if !att_path.is_file() {
        return Err(DurerError::NotFound(format!(
            "missing attestation file: {}",
            att_path.display()
        )));
    }
    let digest = blake3_hex(&fs::read(&att_path)?);
    Ok((att_path, digest))
}

/// Fail-closed verification of a `SyncPayload::LoraAdapter` source attestation and its Lean certificate (#27).
pub fn verify_lora_source_attestation(
    source_path: &Path,
    expected_digest_hex: &str,
) -> Result<AdapterAttestation, DurerError> {
    let att_path = if source_path.is_dir() {
        source_path.join(ATTESTATION_FILENAME)
    } else {
        source_path.to_path_buf()
    };
    if !att_path.is_file() {
        return Err(DurerError::NotFound(format!(
            "missing LoRA attestation file: {}",
            att_path.display()
        )));
    }
    let att_bytes = fs::read(&att_path)?;
    let actual_digest = blake3_hex(&att_bytes);
    if actual_digest != expected_digest_hex {
        return Err(DurerError::InvalidDigest(format!(
            "LoRA attestation BLAKE3 mismatch: expected {expected_digest_hex}, got {actual_digest}"
        )));
    }
    let att: AdapterAttestation = serde_json::from_slice(&att_bytes).map_err(|e| {
        DurerError::InvalidInput(format!(
            "invalid adapter attestation JSON {}: {e}",
            att_path.display()
        ))
    })?;
    if att.schema != ATTESTATION_SCHEMA {
        return Err(DurerError::InvalidInput(format!(
            "unexpected attestation schema '{}'",
            att.schema
        )));
    }
    if att.certificate_mode != "lean" {
        return Err(DurerError::InvalidInput(format!(
            "LoRA commit refused: certificate_mode is '{}', expected 'lean'",
            att.certificate_mode
        )));
    }
    let expected_cert_blake3 = att.certificate_blake3.as_deref().ok_or_else(|| {
        DurerError::InvalidInput(
            "LoRA commit refused: attestation missing certificate_blake3".to_string(),
        )
    })?;
    let parent = att_path
        .parent()
        .ok_or_else(|| DurerError::InvalidInput("attestation path has no parent".to_string()))?;
    let cert_path = parent.join("certificate.json");
    if !cert_path.is_file() {
        return Err(DurerError::NotFound(format!(
            "LoRA commit refused: missing certificate.json at {}",
            cert_path.display()
        )));
    }
    let cert_bytes = fs::read(&cert_path)?;
    let actual_cert_digest = blake3_hex(&cert_bytes);
    if actual_cert_digest != expected_cert_blake3 {
        return Err(DurerError::InvalidDigest(format!(
            "certificate.json BLAKE3 mismatch: expected {expected_cert_blake3}, got {actual_cert_digest}"
        )));
    }
    let cert_val: serde_json::Value = serde_json::from_slice(&cert_bytes).map_err(|e| {
        DurerError::InvalidInput(format!(
            "invalid certificate.json {}: {e}",
            cert_path.display()
        ))
    })?;
    if cert_val.get("envelope_pass").and_then(|v| v.as_bool()) != Some(true) {
        return Err(DurerError::InvalidInput(format!(
            "LoRA commit refused: {} does not have envelope_pass=true",
            cert_path.display()
        )));
    }
    Ok(att)
}

fn validate_itemsize(itemsize: usize, dtype_str: &str) -> Result<(), DurerError> {
    if matches!(itemsize, 1 | 2 | 4 | 8) {
        Ok(())
    } else {
        Err(DurerError::InvalidInput(format!(
            "Unsupported element width {itemsize} bytes for dtype {dtype_str}"
        )))
    }
}

fn validate_shape_element_count(
    shape: &[usize],
    itemsize: usize,
    raw_len: usize,
    label: &str,
) -> Result<usize, DurerError> {
    let total: usize = shape
        .iter()
        .try_fold(1usize, |acc, &dim| acc.checked_mul(dim))
        .ok_or_else(|| DurerError::InvalidInput(format!("shape element overflow for {label}")))?;
    let expected_bytes = total
        .checked_mul(itemsize)
        .ok_or_else(|| DurerError::InvalidInput(format!("byte length overflow for {label}")))?;
    if raw_len != expected_bytes {
        return Err(DurerError::InvalidInput(format!(
            "{label} byte length {raw_len} != expected {expected_bytes} (shape {shape:?} * itemsize {itemsize})"
        )));
    }
    Ok(total)
}

fn serialize_shard_payload(
    shard_id: &str,
    shape: &[usize],
    dtype_str: &str,
    idx_concat: &[i32],
    val_bytes: &[u8],
) -> Result<Vec<u8>, DurerError> {
    let ndim = u32::try_from(shape.len())
        .map_err(|_| DurerError::InvalidInput("shape rank exceeds u32::MAX".to_string()))?;
    let mut buf = Vec::with_capacity(
        shard_id.len()
            + dtype_str.len()
            + 6
            + shape.len() * 4
            + idx_concat.len() * 4
            + val_bytes.len(),
    );
    buf.extend_from_slice(shard_id.as_bytes());
    buf.push(0);
    buf.extend_from_slice(dtype_str.as_bytes());
    buf.push(0);
    buf.extend_from_slice(&ndim.to_le_bytes());
    for &dim in shape {
        let dim_u32 = u32::try_from(dim)
            .map_err(|_| DurerError::InvalidInput(format!("dimension {dim} exceeds u32::MAX")))?;
        buf.extend_from_slice(&dim_u32.to_le_bytes());
    }
    for &idx in idx_concat {
        buf.extend_from_slice(&idx.to_le_bytes());
    }
    buf.extend_from_slice(val_bytes);
    Ok(buf)
}

/// Compute a bit-exact sparse shard delta over raw contiguous tensor byte buffers.
pub fn compute_shard_delta_raw(
    shard_id: &str,
    shape: &[usize],
    dtype_str: &str,
    itemsize: usize,
    base_bytes: &[u8],
    new_bytes: &[u8],
) -> Result<SparseShardDeltaRaw, DurerError> {
    validate_itemsize(itemsize, dtype_str)?;
    let total_elements = validate_shape_element_count(shape, itemsize, base_bytes.len(), "base")?;
    let new_total = validate_shape_element_count(shape, itemsize, new_bytes.len(), "new")?;
    if total_elements != new_total {
        return Err(DurerError::InvalidInput("Shape mismatch".to_string()));
    }
    if i32::try_from(total_elements).is_err() {
        return Err(DurerError::InvalidInput(format!(
            "Shard element count {total_elements} exceeds int32 coordinate range"
        )));
    }

    let mut idx_concat = Vec::new();
    let mut val_bytes = Vec::new();
    for (idx, (a, b)) in base_bytes
        .chunks_exact(itemsize)
        .zip(new_bytes.chunks_exact(itemsize))
        .enumerate()
    {
        if a != b {
            idx_concat.push(idx as i32);
            val_bytes.extend_from_slice(b);
        }
    }

    let changed_elements = idx_concat.len();
    let counts = vec![changed_elements as i64];
    let payload = serialize_shard_payload(shard_id, shape, dtype_str, &idx_concat, &val_bytes)?;
    let digest = blake3_hex(&payload);

    Ok(SparseShardDeltaRaw {
        shard_id: shard_id.to_string(),
        shape: shape.to_vec(),
        dtype_str: dtype_str.to_string(),
        itemsize,
        counts,
        idx_concat,
        val_bytes,
        total_elements,
        changed_elements,
        blake3_hex: digest,
    })
}

/// Verify BLAKE3 shard digest fail-closed and reconstruct exact updated contiguous shard bytes.
#[allow(clippy::too_many_arguments)]
pub fn apply_shard_delta_raw(
    shard_id: &str,
    shape: &[usize],
    dtype_str: &str,
    itemsize: usize,
    base_bytes: &[u8],
    idx_concat: &[i32],
    val_bytes: &[u8],
    expected_blake3_hex: &str,
) -> Result<Vec<u8>, DurerError> {
    validate_itemsize(itemsize, dtype_str)?;
    let total_elements = validate_shape_element_count(shape, itemsize, base_bytes.len(), "base")?;
    let expected_val_bytes = idx_concat
        .len()
        .checked_mul(itemsize)
        .ok_or_else(|| DurerError::InvalidInput("delta val_bytes length overflow".to_string()))?;
    if val_bytes.len() != expected_val_bytes {
        return Err(DurerError::InvalidInput(format!(
            "val_bytes length {} != expected {} for {} changed elements",
            val_bytes.len(),
            expected_val_bytes,
            idx_concat.len()
        )));
    }

    let payload = serialize_shard_payload(shard_id, shape, dtype_str, idx_concat, val_bytes)?;
    let computed = blake3_hex(&payload);
    if computed != expected_blake3_hex {
        return Err(DurerError::InvalidDigest(format!(
            "Shard '{shard_id}' BLAKE3 mismatch: expected {expected_blake3_hex}, got {computed}"
        )));
    }

    let mut out = base_bytes.to_vec();
    for (slot_idx, chunk) in idx_concat.iter().zip(val_bytes.chunks_exact(itemsize)) {
        let elem_idx = usize::try_from(*slot_idx).map_err(|_| {
            DurerError::InvalidInput(format!("Negative shard delta index {slot_idx}"))
        })?;
        if elem_idx >= total_elements {
            return Err(DurerError::InvalidInput(format!(
                "Shard delta index {elem_idx} out of bounds for {total_elements} elements"
            )));
        }
        let byte_start = elem_idx * itemsize;
        out[byte_start..byte_start + itemsize].copy_from_slice(chunk);
    }
    Ok(out)
}

/// Partition delta payloads (specified by byte sizes) into bounded-memory streaming buckets.
pub fn two_bucket_pack_sizes(
    delta_byte_sizes: &[usize],
    max_bucket_bytes: usize,
) -> Result<Vec<Vec<usize>>, DurerError> {
    if max_bucket_bytes == 0 {
        return Err(DurerError::InvalidInput(
            "max_bucket_bytes must be positive".to_string(),
        ));
    }
    let mut buckets: Vec<Vec<usize>> = Vec::new();
    let mut current: Vec<usize> = Vec::new();
    let mut current_bytes: usize = 0;

    for (idx, &delta_bytes) in delta_byte_sizes.iter().enumerate() {
        if !current.is_empty() && current_bytes.saturating_add(delta_bytes) > max_bucket_bytes {
            buckets.push(current);
            current = Vec::new();
            current_bytes = 0;
        }
        current.push(idx);
        current_bytes = current_bytes.saturating_add(delta_bytes);
    }
    if !current.is_empty() {
        buckets.push(current);
    }
    Ok(buckets)
}

#[derive(Debug, Serialize)]
struct SparseBundleDigestPayload<'a> {
    schema: &'a str,
    shard_digests: &'a [String],
    total_changed_bytes: u64,
    shards: &'a [SparseShardDeltaRaw],
}

fn verify_shard_integrity(shard: &SparseShardDeltaRaw) -> Result<(), DurerError> {
    validate_itemsize(shard.itemsize, &shard.dtype_str)?;
    let expected_val_len = shard
        .idx_concat
        .len()
        .checked_mul(shard.itemsize)
        .ok_or_else(|| DurerError::InvalidInput("shard val_bytes overflow".to_string()))?;
    if shard.val_bytes.len() != expected_val_len {
        return Err(DurerError::InvalidDigest(format!(
            "Shard '{}' val_bytes len {} != expected {}",
            shard.shard_id,
            shard.val_bytes.len(),
            expected_val_len
        )));
    }
    if shard.changed_elements != shard.idx_concat.len() {
        return Err(DurerError::InvalidDigest(format!(
            "Shard '{}' changed_elements {} != idx_concat len {}",
            shard.shard_id,
            shard.changed_elements,
            shard.idx_concat.len()
        )));
    }
    let payload = serialize_shard_payload(
        &shard.shard_id,
        &shard.shape,
        &shard.dtype_str,
        &shard.idx_concat,
        &shard.val_bytes,
    )?;
    let computed = blake3_hex(&payload);
    if computed != shard.blake3_hex {
        return Err(DurerError::InvalidDigest(format!(
            "Shard '{}' BLAKE3 mismatch: expected {}, got {}",
            shard.shard_id, shard.blake3_hex, computed
        )));
    }
    Ok(())
}

/// Package and verify sparse FSDP2 shard deltas into a self-verifying bundle JSON artifact.
pub fn write_sparse_delta_bundle(
    shards: &[SparseShardDeltaRaw],
    max_bucket_bytes: usize,
    out_path: &Path,
) -> Result<SparseDeltaBundle, DurerError> {
    if shards.is_empty() {
        return Err(DurerError::InvalidInput(
            "shards must be non-empty".to_string(),
        ));
    }
    let mut byte_sizes = Vec::with_capacity(shards.len());
    let mut shard_digests = Vec::with_capacity(shards.len());
    let mut total_changed_bytes: u64 = 0;

    for shard in shards {
        verify_shard_integrity(shard)?;
        let sz = shard
            .idx_concat
            .len()
            .saturating_mul(4)
            .saturating_add(shard.val_bytes.len());
        byte_sizes.push(sz);
        shard_digests.push(shard.blake3_hex.clone());
        total_changed_bytes = total_changed_bytes.saturating_add(shard.val_bytes.len() as u64);
    }

    let bucket_indices = two_bucket_pack_sizes(&byte_sizes, max_bucket_bytes)?;
    let digest_payload = SparseBundleDigestPayload {
        schema: SPARSE_DELTA_BUNDLE_SCHEMA,
        shard_digests: &shard_digests,
        total_changed_bytes,
        shards,
    };
    let bundle_digest_hex = blake3_hex(&serde_json::to_vec(&digest_payload)?);
    let bundle = SparseDeltaBundle {
        schema: SPARSE_DELTA_BUNDLE_SCHEMA.to_string(),
        max_bucket_bytes,
        bucket_indices,
        shard_digests,
        total_changed_bytes,
        bundle_digest_hex,
        shards: shards.to_vec(),
    };

    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    fs::write(out_path, serde_json::to_string_pretty(&bundle)? + "\n")?;
    Ok(bundle)
}

/// Load a `SparseDeltaBundle` JSON file and verify all per-shard and bundle-level BLAKE3 digests.
pub fn read_and_verify_sparse_delta_bundle(path: &Path) -> Result<SparseDeltaBundle, DurerError> {
    if !path.is_file() {
        return Err(DurerError::NotFound(format!(
            "Sparse delta bundle not found: {}",
            path.display()
        )));
    }
    let raw = fs::read_to_string(path)?;
    let bundle: SparseDeltaBundle = serde_json::from_str(&raw)?;
    if bundle.schema != SPARSE_DELTA_BUNDLE_SCHEMA {
        return Err(DurerError::InvalidInput(format!(
            "Unsupported sparse delta bundle schema '{}'",
            bundle.schema
        )));
    }
    if bundle.shards.is_empty() {
        return Err(DurerError::InvalidDigest(
            "Sparse delta bundle contains no shards".to_string(),
        ));
    }

    let mut computed_digests = Vec::with_capacity(bundle.shards.len());
    let mut computed_changed_bytes: u64 = 0;
    for shard in &bundle.shards {
        verify_shard_integrity(shard)?;
        computed_digests.push(shard.blake3_hex.clone());
        computed_changed_bytes =
            computed_changed_bytes.saturating_add(shard.val_bytes.len() as u64);
    }

    if computed_digests != bundle.shard_digests {
        return Err(DurerError::InvalidDigest(
            "Sparse delta bundle shard_digests mismatch".to_string(),
        ));
    }
    if computed_changed_bytes != bundle.total_changed_bytes {
        return Err(DurerError::InvalidDigest(format!(
            "Sparse delta bundle total_changed_bytes {} != computed {}",
            bundle.total_changed_bytes, computed_changed_bytes
        )));
    }
    let digest_payload = SparseBundleDigestPayload {
        schema: &bundle.schema,
        shard_digests: &bundle.shard_digests,
        total_changed_bytes: bundle.total_changed_bytes,
        shards: &bundle.shards,
    };
    let expected_bundle_digest = blake3_hex(&serde_json::to_vec(&digest_payload)?);
    if expected_bundle_digest != bundle.bundle_digest_hex {
        return Err(DurerError::InvalidDigest(format!(
            "Sparse delta bundle BLAKE3 mismatch: expected {}, got {}",
            bundle.bundle_digest_hex, expected_bundle_digest
        )));
    }
    Ok(bundle)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::merkle::MerkleTree;
    use crate::witness::{canonical_receipt_message, generate_ed25519_signing_key, sign_hex};
    use tempfile::tempdir;

    #[test]
    fn merkle_hex_verification_roundtrip() {
        let mut tree = MerkleTree::new();
        for i in 0..5u8 {
            tree.append(vec![i; 8]);
        }
        let (size, root, path) = tree.inclusion_proof(3).unwrap();
        let root_hex = hex::encode(root);
        let path_hex: Vec<String> = path.iter().map(hex::encode).collect();
        assert!(verify_merkle_inclusion_hex(
            &[3u8; 8], 3, size, &path_hex, &root_hex
        ));
        assert!(!verify_merkle_inclusion_hex(
            b"tampered",
            3,
            size,
            &path_hex,
            &root_hex
        ));
    }

    #[test]
    fn cas_lora_receipt_resolver_valid_and_tampered() {
        let dir = tempdir().unwrap();
        let cas_dir = dir.path().join("cas");
        let sk = generate_ed25519_signing_key().unwrap();
        let pk_hex = hex::encode(sk.verifying_key().to_bytes());

        let adapter_bytes = b"durer-tau1-weights";
        let digest = blake3_hex(adapter_bytes);
        let entry_dir = cas_dir.join(&digest);
        fs::create_dir_all(&entry_dir).unwrap();
        let adapter_file = entry_dir.join("tiny_1.safetensors");
        fs::write(&adapter_file, adapter_bytes).unwrap();

        let root_hex = "a".repeat(64);
        let sig_hex = sign_hex(&sk, &canonical_receipt_message(1, &digest, &root_hex, 0));
        let receipt_path = entry_dir.join("tiny_1.receipt.sig");
        fs::write(
            &receipt_path,
            serde_json::json!({
                "adapter_id": "tiny_1",
                "artifact_digest_hex": digest,
                "committed_version": 1,
                "merkle_root_hex": root_hex,
                "leaf_index": 0,
                "ring0_signature_hex": sig_hex,
            })
            .to_string(),
        )
        .unwrap();

        let resolved =
            resolve_cas_lora_receipt(&pk_hex, &cas_dir, "tiny_1", Some(&digest)).unwrap();
        assert_eq!(resolved.committed_version, 1);
        assert_eq!(resolved.adapter_path, adapter_file);

        let wrong_pk = hex::encode(
            generate_ed25519_signing_key()
                .unwrap()
                .verifying_key()
                .to_bytes(),
        );
        assert!(resolve_cas_lora_receipt(&wrong_pk, &cas_dir, "tiny_1", None).is_err());

        fs::write(&adapter_file, b"tampered").unwrap();
        assert!(matches!(
            resolve_cas_lora_receipt(&pk_hex, &cas_dir, "tiny_1", None),
            Err(DurerError::InvalidDigest(_))
        ));
    }

    #[test]
    fn shard_delta_raw_bit_exact_nan_signed_zero_and_tamper() {
        let mut base = vec![0u8; 4 * 4 * 4];
        let mut new_buf = base.clone();
        // Put +0.0 vs -0.0 at index 0, NaN at index 5, and 1.5f32 at index 9.
        base[0..4].copy_from_slice(&0.0f32.to_le_bytes());
        new_buf[0..4].copy_from_slice(&(-0.0f32).to_le_bytes());
        new_buf[20..24].copy_from_slice(&f32::NAN.to_bits().to_le_bytes());
        new_buf[36..40].copy_from_slice(&1.5f32.to_le_bytes());

        let delta = compute_shard_delta_raw("layer.0.down", &[4, 4], "float32", 4, &base, &new_buf)
            .unwrap();
        assert_eq!(delta.idx_concat, vec![0, 5, 9]);
        assert_eq!(delta.changed_elements, 3);

        let recon = apply_shard_delta_raw(
            "layer.0.down",
            &[4, 4],
            "float32",
            4,
            &base,
            &delta.idx_concat,
            &delta.val_bytes,
            &delta.blake3_hex,
        )
        .unwrap();
        assert_eq!(recon, new_buf);

        assert!(matches!(
            apply_shard_delta_raw(
                "layer.0.down",
                &[4, 4],
                "float32",
                4,
                &base,
                &delta.idx_concat,
                &delta.val_bytes,
                &"0".repeat(64),
            ),
            Err(DurerError::InvalidDigest(_))
        ));

        let buckets = two_bucket_pack_sizes(&[60, 50, 40, 20], 100).unwrap();
        assert_eq!(buckets, vec![vec![0], vec![1, 2], vec![3]]);
    }

    #[test]
    fn sparse_delta_bundle_roundtrip_and_tamper_detection() {
        let dir = tempdir().unwrap();
        let base = vec![0u8; 32];
        let mut updated = base.clone();
        updated[8..12].copy_from_slice(&2.25f32.to_le_bytes());

        let delta = compute_shard_delta_raw("w0", &[8], "float32", 4, &base, &updated).unwrap();
        let bundle_path = dir.path().join("delta_bundle.json");
        let bundle = write_sparse_delta_bundle(&[delta], 1024, &bundle_path).unwrap();
        assert_eq!(bundle.total_changed_bytes, 4);

        let verified = read_and_verify_sparse_delta_bundle(&bundle_path).unwrap();
        assert_eq!(verified.bundle_digest_hex, bundle.bundle_digest_hex);

        // Tamper bundle digest -> must fail closed.
        let mut raw_val: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(&bundle_path).unwrap()).unwrap();
        raw_val["bundle_digest_hex"] = serde_json::json!("f".repeat(64));
        fs::write(&bundle_path, serde_json::to_string(&raw_val).unwrap()).unwrap();
        assert!(matches!(
            read_and_verify_sparse_delta_bundle(&bundle_path),
            Err(DurerError::InvalidDigest(_))
        ));
    }

    #[test]
    fn lora_source_attestation_rejects_failing_and_missing_certs() {
        use crate::attestation::build_adapter_attestation;

        let dir = tempdir().unwrap();
        let promo_path = dir.path().join("promotion.json");
        fs::write(&promo_path, r#"{"promote":true,"anchor_kl":0.001}"#).unwrap();

        // Case 1: valid passing certificate
        let ok_dir = dir.path().join("ok");
        fs::create_dir_all(&ok_dir).unwrap();
        fs::write(ok_dir.join("adapter_model.safetensors"), b"weights").unwrap();
        let ok_cert = ok_dir.join("certificate.json");
        fs::write(&ok_cert, r#"{"envelope_pass":true}"#).unwrap();
        let (ok_att, ok_digest, _) = build_adapter_attestation(
            &ok_dir,
            "ok-1",
            "lora",
            "Qwen/Qwen3-1.7B",
            "main",
            "text2sql_final_exam",
            None,
            &promo_path,
            Some(&ok_cert),
            "lean",
        )
        .unwrap();
        assert!(verify_lora_source_attestation(&ok_att, &ok_digest).is_ok());

        // Case 2: "none" certificate_mode rejected by commitd check
        let none_dir = dir.path().join("none");
        fs::create_dir_all(&none_dir).unwrap();
        fs::write(none_dir.join("adapter_model.safetensors"), b"two").unwrap();
        let (none_att, none_digest, _) = build_adapter_attestation(
            &none_dir,
            "none",
            "lora",
            "Qwen/Qwen3-1.7B",
            "main",
            "text2sql_final_exam",
            None,
            &promo_path,
            None,
            "none",
        )
        .unwrap();
        assert!(verify_lora_source_attestation(&none_att, &none_digest).is_err());

        // Case 3: forged attestation pointing to envelope_pass=false certificate rejected
        let fail_dir = dir.path().join("failing");
        fs::create_dir_all(&fail_dir).unwrap();
        fs::write(fail_dir.join("adapter_model.safetensors"), b"one").unwrap();
        let fail_cert = fail_dir.join("certificate.json");
        let fail_cert_bytes = br#"{"envelope_pass":false,"spectral_pass":false}"#;
        fs::write(&fail_cert, fail_cert_bytes).unwrap();
        let fail_att_json = serde_json::json!({
            "adapter_files": {"adapter_model.safetensors": blake3_hex(b"one")},
            "adapter_id": "failing",
            "adapter_type": "lora",
            "anchor_kl_source": null,
            "base_model_id": "Qwen/Qwen3-1.7B",
            "base_model_revision": "main",
            "certificate_blake3": blake3_hex(fail_cert_bytes),
            "certificate_mode": "lean",
            "eval_manifest_sha256": null,
            "max_logit_shift": null,
            "measured_anchor_kl": null,
            "promotion_json_blake3": blake3_hex(&fs::read(&promo_path).unwrap()),
            "schema": ATTESTATION_SCHEMA,
            "task_id": "text2sql_final_exam"
        });
        let fail_att_bytes = serde_json::to_vec(&fail_att_json).unwrap();
        let fail_att_path = fail_dir.join(ATTESTATION_FILENAME);
        fs::write(&fail_att_path, &fail_att_bytes).unwrap();
        assert!(
            verify_lora_source_attestation(&fail_att_path, &blake3_hex(&fail_att_bytes)).is_err()
        );
    }
}
