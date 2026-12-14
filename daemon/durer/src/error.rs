use thiserror::Error;

/// Errors returned by the Ring-0 protocol, cryptographic gate, Merkle ledger, and vLLM coordinator.
#[derive(Debug, Error)]
pub enum DurerError {
    #[error("frame length {0} is invalid or exceeds MAX_FRAME_BYTES")]
    FrameTooLarge(usize),

    #[error("invalid JSON payload: {0}")]
    InvalidJson(#[from] serde_json::Error),

    #[error("unauthorized peer: {0}")]
    UnauthorizedPeer(String),

    #[error("insufficient witnesses: {0}")]
    InsufficientWitnesses(String),

    #[error("duplicate witness id or public key: {0}")]
    DuplicateWitness(String),

    #[error("invalid cryptographic signature: {0}")]
    InvalidSignature(String),

    #[error("invalid artifact digest: {0}")]
    InvalidDigest(String),

    #[error("weight version conflict: expected base_weight_version={expected}, got {actual}")]
    VersionConflict { expected: u64, actual: u64 },

    #[error("merkle ledger integrity violation: {0}")]
    LedgerCorrupted(String),

    #[error("vLLM sync failed and rolled back cleanly: {0}")]
    SyncFailedRolledBack(String),

    #[error("vLLM sync AND rollback failed; server left paused (fail-closed): {0}")]
    SyncRollbackFailedPaused(String),

    #[error("insecure keyfile permissions on {path}: mode {mode:#o} allows group/world access")]
    InsecureKeyPermissions { path: String, mode: u32 },

    #[error("invalid input: {0}")]
    InvalidInput(String),

    #[error("zero variance across nonzero paired differences")]
    ZeroVariance,

    #[error("static formal gate violation: {0}")]
    StaticGate(String),

    #[error("required artifact or record not found: {0}")]
    NotFound(String),

    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

impl DurerError {
    /// Stable machine-readable error code returned over the Ring-0 socket protocol.
    pub fn code(&self) -> &'static str {
        match self {
            Self::FrameTooLarge(_) => "FRAME_TOO_LARGE",
            Self::InvalidJson(_) => "INVALID_JSON",
            Self::UnauthorizedPeer(_) => "UNAUTHORIZED_PEER",
            Self::InsufficientWitnesses(_) => "INSUFFICIENT_WITNESSES",
            Self::DuplicateWitness(_) => "DUPLICATE_WITNESS",
            Self::InvalidSignature(_) => "INVALID_SIGNATURE",
            Self::InvalidDigest(_) => "INVALID_DIGEST",
            Self::VersionConflict { .. } => "VERSION_CONFLICT",
            Self::LedgerCorrupted(_) => "LEDGER_CORRUPTED",
            Self::SyncFailedRolledBack(_) => "SYNC_FAILED_ROLLED_BACK",
            Self::SyncRollbackFailedPaused(_) => "SYNC_ROLLBACK_FAILED_PAUSED",
            Self::InsecureKeyPermissions { .. } => "INSECURE_KEY_PERMISSIONS",
            Self::InvalidInput(_) => "INVALID_INPUT",
            Self::ZeroVariance => "ZERO_VARIANCE",
            Self::StaticGate(_) => "STATIC_GATE_FAILED",
            Self::NotFound(_) => "NOT_FOUND",
            Self::Io(_) => "IO_ERROR",
        }
    }
}
