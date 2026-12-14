use std::fs;
use std::path::{Path, PathBuf};

use serde_json::{Value, json};

use crate::attestation::DIR_RECEIPT_FILENAME;
use crate::error::DurerError;
use crate::protocol::MAX_FRAME_BYTES;

/// Send one length-prefixed JSON RPC request over a Unix domain socket synchronously.
#[cfg(unix)]
pub fn unix_rpc_call(socket_path: &Path, payload: &Value) -> Result<Value, DurerError> {
    use std::io::{Read, Write};
    use std::os::unix::net::UnixStream;

    let raw = serde_json::to_vec(payload)?;
    let len_u32 = u32::try_from(raw.len()).map_err(|_| DurerError::FrameTooLarge(raw.len()))?;
    if raw.is_empty() || raw.len() > MAX_FRAME_BYTES {
        return Err(DurerError::FrameTooLarge(raw.len()));
    }

    let mut stream = UnixStream::connect(socket_path)?;
    stream.write_all(&len_u32.to_be_bytes())?;
    stream.write_all(&raw)?;
    stream.flush()?;

    let mut hdr = [0u8; 4];
    stream.read_exact(&mut hdr)?;
    let resp_len = u32::from_be_bytes(hdr) as usize;
    if resp_len == 0 || resp_len > MAX_FRAME_BYTES {
        return Err(DurerError::FrameTooLarge(resp_len));
    }
    let mut body = vec![0u8; resp_len];
    stream.read_exact(&mut body)?;
    Ok(serde_json::from_slice(&body)?)
}

/// Non-Unix stub returning a structured [`DurerError::InvalidInput`].
#[cfg(not(unix))]
pub fn unix_rpc_call(_socket_path: &Path, _payload: &Value) -> Result<Value, DurerError> {
    Err(DurerError::InvalidInput(
        "Unix domain socket RPC is only supported on Unix hosts".to_string(),
    ))
}

/// Fetch the current committed `weight_version` and Merkle head from `durer-commitd`.
pub fn query_commitd_head_sync(socket_path: &Path) -> Result<Value, DurerError> {
    let resp = unix_rpc_call(socket_path, &json!({ "op": "GetHead" }))?;
    if resp.get("status").and_then(Value::as_str) != Some("Head") {
        return Err(DurerError::InvalidInput(format!(
            "commitd GetHead failed: {resp}"
        )));
    }
    Ok(resp)
}

/// Submit a dual-witnessed adapter attestation to `durer-commitd` and write `durer.receipt.sig`.
#[allow(clippy::too_many_arguments)]
pub fn commit_adapter_to_commitd_sync(
    socket_path: &Path,
    request_id: &str,
    adapter_id: &str,
    attestation_path: &Path,
    artifact_digest_hex: &str,
    target_model: &str,
    witnesses: &[Value],
    timescale: &str,
    base_weight_version: Option<u64>,
    ring0_pubkey_hex: Option<&str>,
) -> Result<(Value, PathBuf), DurerError> {
    let base_ver = match base_weight_version {
        Some(v) => v,
        None => query_commitd_head_sync(socket_path)?
            .get("weight_version")
            .and_then(Value::as_u64)
            .ok_or_else(|| {
                DurerError::InvalidInput("commitd GetHead missing weight_version".to_string())
            })?,
    };

    let req = json!({
        "op": "Commit",
        "request_id": request_id,
        "timescale": timescale,
        "target_model": target_model,
        "base_weight_version": base_ver,
        "artifact_digest_hex": artifact_digest_hex,
        "payload": {
            "kind": "LoraAdapter",
            "adapter_id": adapter_id,
            "source_path": attestation_path.display().to_string(),
        },
        "witnesses": witnesses,
    });
    let resp = unix_rpc_call(socket_path, &req)?;
    if resp.get("status").and_then(Value::as_str) != Some("Committed") {
        return Err(DurerError::InvalidSignature(format!(
            "commitd rejected adapter commit: {resp}"
        )));
    }

    let mut receipt_map = serde_json::Map::new();
    receipt_map.insert("adapter_id".into(), Value::String(adapter_id.to_string()));
    for key in [
        "artifact_digest_hex",
        "committed_version",
        "base_weight_version",
        "timescale",
        "target_model",
        "merkle_root_hex",
        "leaf_index",
        "inclusion_proof",
        "ring0_signature_hex",
        "sync_mode",
        "elapsed_ms",
    ] {
        if let Some(val) = resp.get(key) {
            receipt_map.insert(key.to_string(), val.clone());
        }
    }
    if let Some(pk) = ring0_pubkey_hex {
        receipt_map.insert("ring0_pubkey_hex".into(), Value::String(pk.to_string()));
    }

    let receipt_record = Value::Object(receipt_map);
    let parent = attestation_path.parent().ok_or_else(|| {
        DurerError::InvalidInput(format!(
            "attestation path has no parent: {}",
            attestation_path.display()
        ))
    })?;
    let receipt_path = parent.join(DIR_RECEIPT_FILENAME);
    let text = serde_json::to_string_pretty(&receipt_record)? + "\n";
    fs::write(&receipt_path, text.as_bytes())?;
    Ok((receipt_record, receipt_path))
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::os::unix::net::UnixListener;
    use std::thread;
    use tempfile::tempdir;

    #[test]
    fn unix_rpc_get_head_and_commit_roundtrip() {
        let dir = tempdir().unwrap();
        let sock_path = dir.path().join("commitd.sock");
        let listener = UnixListener::bind(&sock_path).unwrap();

        let server = thread::spawn(move || {
            for _ in 0..2 {
                let (mut stream, _) = listener.accept().unwrap();
                let mut hdr = [0u8; 4];
                stream.read_exact(&mut hdr).unwrap();
                let n = u32::from_be_bytes(hdr) as usize;
                let mut body = vec![0u8; n];
                stream.read_exact(&mut body).unwrap();
                let req: Value = serde_json::from_slice(&body).unwrap();
                let resp = match req.get("op").and_then(Value::as_str) {
                    Some("GetHead") => json!({
                        "status": "Head",
                        "weight_version": 7,
                        "tree_size": 7,
                        "merkle_root_hex": "b".repeat(64),
                    }),
                    _ => json!({
                        "status": "Committed",
                        "committed_version": 8,
                        "base_weight_version": 7,
                        "timescale": "Tau1",
                        "target_model": "Qwen/Qwen3-8B",
                        "artifact_digest_hex": "c".repeat(64),
                        "merkle_root_hex": "d".repeat(64),
                        "leaf_index": 7,
                        "inclusion_proof": [],
                        "ring0_signature_hex": "e".repeat(128),
                        "sync_mode": "lora-cas",
                        "elapsed_ms": 1,
                    }),
                };
                let out = serde_json::to_vec(&resp).unwrap();
                stream.write_all(&(out.len() as u32).to_be_bytes()).unwrap();
                stream.write_all(&out).unwrap();
                stream.flush().unwrap();
            }
        });

        let ad_dir = dir.path().join("adapter");
        fs::create_dir_all(&ad_dir).unwrap();
        let att_path = ad_dir.join("attestation.json");
        fs::write(&att_path, "{}").unwrap();

        let (rec, rcpt_path) = commit_adapter_to_commitd_sync(
            &sock_path,
            "req-1",
            "tiny-v1",
            &att_path,
            &"c".repeat(64),
            "Qwen/Qwen3-8B",
            &[],
            "Tau1",
            None,
            Some(&"f".repeat(64)),
        )
        .unwrap();
        assert_eq!(rec["committed_version"], 8);
        assert!(rcpt_path.is_file());
        server.join().unwrap();
    }
}
