use serde::{Deserialize, Serialize};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};

use crate::error::DurerError;

/// Maximum length-prefixed JSON frame size accepted by Ring 0 (1 MiB).
pub const MAX_FRAME_BYTES: usize = 1024 * 1024;

/// Multi-timescale weight modification substrates (tau_0 through tau_5).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Timescale {
    Tau0,
    Tau1,
    Tau2,
    Tau3,
    Tau4,
    Tau5,
}

impl Timescale {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Tau0 => "Tau0",
            Self::Tau1 => "Tau1",
            Self::Tau2 => "Tau2",
            Self::Tau3 => "Tau3",
            Self::Tau4 => "Tau4",
            Self::Tau5 => "Tau5",
        }
    }
}

/// Independent Ring-1 witness role required to authorize a commit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum WitnessRole {
    LeanParanoid,
    MechEval,
}

/// Ed25519 signature attesting that a candidate artifact passed a Ring-1 gate.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WitnessAttestation {
    pub witness_id: String,
    pub role: WitnessRole,
    pub signature_hex: String,
}

/// Payload descriptor specifying how Ring 0 synchronizes the committed weight update to vLLM.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", deny_unknown_fields)]
pub enum SyncPayload {
    LoraAdapter {
        adapter_id: String,
        source_path: String,
    },
    SparseDelta {
        shard_digests: Vec<String>,
        total_changed_bytes: u64,
        delta_path: String,
    },
}

/// Request from Ring 1/2 to commit a dual-witnessed update at `base_weight_version`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CommitRequest {
    pub request_id: String,
    pub timescale: Timescale,
    pub target_model: String,
    pub base_weight_version: u64,
    pub artifact_digest_hex: String,
    pub payload: SyncPayload,
    pub witnesses: Vec<WitnessAttestation>,
}

/// Top-level framed RPC request accepted on the Ring-0 socket.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "op", deny_unknown_fields)]
pub enum DaemonRequest {
    Commit(CommitRequest),
    GetHead {},
    VerifyInclusion { leaf_index: u64 },
}

/// Signed receipt emitted by Ring 0 once vLLM synchronization and Merkle persistence succeed.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CommitReceipt {
    pub committed_version: u64,
    pub base_weight_version: u64,
    pub timescale: Timescale,
    pub target_model: String,
    pub artifact_digest_hex: String,
    pub merkle_root_hex: String,
    pub leaf_index: u64,
    pub inclusion_proof: Vec<String>,
    pub ring0_signature_hex: String,
    pub sync_mode: String,
    pub elapsed_ms: u64,
}

/// Top-level framed RPC response emitted by Ring 0.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", deny_unknown_fields)]
pub enum DaemonResponse {
    Committed(CommitReceipt),
    Head {
        weight_version: u64,
        tree_size: u64,
        merkle_root_hex: String,
    },
    Inclusion {
        leaf_index: u64,
        tree_size: u64,
        merkle_root_hex: String,
        audit_path_hex: Vec<String>,
        verified: bool,
    },
    Error {
        code: String,
        message: String,
    },
}

/// Read a 4-byte big-endian length-prefixed JSON frame, rejecting 0 or oversized payloads pre-allocation.
pub async fn read_frame<R: AsyncRead + Unpin>(reader: &mut R) -> Result<Vec<u8>, DurerError> {
    let mut len_buf = [0u8; 4];
    reader.read_exact(&mut len_buf).await?;
    let frame_len = u32::from_be_bytes(len_buf) as usize;
    if frame_len == 0 || frame_len > MAX_FRAME_BYTES {
        return Err(DurerError::FrameTooLarge(frame_len));
    }
    let mut payload = vec![0u8; frame_len];
    reader.read_exact(&mut payload).await?;
    Ok(payload)
}

/// Write a 4-byte big-endian length-prefixed JSON frame.
pub async fn write_frame<W: AsyncWrite + Unpin>(
    writer: &mut W,
    payload: &[u8],
) -> Result<(), DurerError> {
    if payload.is_empty() || payload.len() > MAX_FRAME_BYTES {
        return Err(DurerError::FrameTooLarge(payload.len()));
    }
    let len_u32 =
        u32::try_from(payload.len()).map_err(|_| DurerError::FrameTooLarge(payload.len()))?;
    writer.write_all(&len_u32.to_be_bytes()).await?;
    writer.write_all(payload).await?;
    writer.flush().await?;
    Ok(())
}
