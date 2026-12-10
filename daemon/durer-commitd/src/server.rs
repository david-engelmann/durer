use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use durer::{
    CommitReceipt, CommitRequest, DaemonRequest, DaemonResponse, DurerError, Keyring,
    PersistentLedger, read_frame, verify_inclusion_proof, write_frame,
};
use tokio::net::{UnixListener, UnixStream};
use tokio::sync::Mutex;

use crate::peercred::{PeerAuthPolicy, extract_peer_credentials};
use crate::vllm_tx::VllmTxCoordinator;

/// Mutable Ring-0 state protected by an async commit mutex so version transitions serialize cleanly.
pub struct CommitdState {
    pub weight_version: u64,
    pub ledger: PersistentLedger,
    pub vllm_tx: VllmTxCoordinator,
}

/// Shared immutable + serialized state for the Ring-0 Unix socket server.
pub struct CommitdServer {
    pub keyring: Keyring,
    pub peer_policy: PeerAuthPolicy,
    pub cas_dir: PathBuf,
    pub state: Mutex<CommitdState>,
}

impl CommitdServer {
    pub fn new(
        keyring: Keyring,
        peer_policy: PeerAuthPolicy,
        cas_dir: PathBuf,
        ledger: PersistentLedger,
        vllm_tx: VllmTxCoordinator,
    ) -> Self {
        let initial_version = ledger.tree().len();
        Self {
            keyring,
            peer_policy,
            cas_dir,
            state: Mutex::new(CommitdState {
                weight_version: initial_version,
                ledger,
                vllm_tx,
            }),
        }
    }

    pub async fn handle_request(&self, req: DaemonRequest) -> DaemonResponse {
        match req {
            DaemonRequest::GetHead {} => {
                let guard = self.state.lock().await;
                DaemonResponse::Head {
                    weight_version: guard.weight_version,
                    tree_size: guard.ledger.tree().len(),
                    merkle_root_hex: hex::encode(guard.ledger.tree().root()),
                }
            }
            DaemonRequest::VerifyInclusion { leaf_index } => {
                let guard = self.state.lock().await;
                let tree = guard.ledger.tree();
                match (tree.leaf(leaf_index), tree.inclusion_proof(leaf_index)) {
                    (Some(leaf), Some((tree_size, root, path))) => {
                        let verified =
                            verify_inclusion_proof(leaf, leaf_index, tree_size, &path, &root);
                        DaemonResponse::Inclusion {
                            leaf_index,
                            tree_size,
                            merkle_root_hex: hex::encode(root),
                            audit_path_hex: path.into_iter().map(hex::encode).collect(),
                            verified,
                        }
                    }
                    _ => DaemonResponse::Error {
                        code: "NOT_FOUND".to_string(),
                        message: format!("leaf index {leaf_index} out of bounds"),
                    },
                }
            }
            DaemonRequest::Commit(commit_req) => match self.process_commit(commit_req).await {
                Ok(receipt) => DaemonResponse::Committed(receipt),
                Err(err) => DaemonResponse::Error {
                    code: err.code().to_string(),
                    message: err.to_string(),
                },
            },
        }
    }

    async fn process_commit(&self, req: CommitRequest) -> Result<CommitReceipt, DurerError> {
        let started = Instant::now();

        // 1. Verify dual independent Ed25519 witnesses before touching state or vLLM.
        self.keyring.verify_dual_witnesses(&req)?;

        let mut guard = self.state.lock().await;

        // 2. Optimistic version check prevents stale / replayed commits.
        if req.base_weight_version != guard.weight_version {
            return Err(DurerError::VersionConflict {
                expected: guard.weight_version,
                actual: req.base_weight_version,
            });
        }

        let next_version = guard.weight_version + 1;
        let leaf_bytes = serde_json::to_vec(&req)?;
        let (leaf_index, preview_root, _) = guard.ledger.preview_append(&leaf_bytes);
        let preview_root_hex = hex::encode(preview_root);
        let ring0_sig_hex = self.keyring.sign_receipt(
            next_version,
            &req.artifact_digest_hex,
            &preview_root_hex,
            leaf_index,
        );
        let ring0_pubkey_hex = hex::encode(self.keyring.ring0_verifying_key().to_bytes());

        // 3. Execute transactional vLLM synchronization (rolls back on any error without mutating ledger).
        let sync_mode = guard
            .vllm_tx
            .execute_commit_sync(
                &req,
                next_version,
                &preview_root_hex,
                leaf_index,
                &ring0_sig_hex,
                &ring0_pubkey_hex,
                &self.cas_dir,
            )
            .await?;

        // 4. Persist leaf in fsync-backed RFC-6962 BLAKE3 Merkle ledger.
        let (committed_idx, committed_root, audit_path) =
            guard.ledger.append_and_sync(leaf_bytes)?;
        debug_assert_eq!(committed_idx, leaf_index);
        debug_assert_eq!(committed_root, preview_root);
        guard.weight_version = next_version;

        Ok(CommitReceipt {
            committed_version: next_version,
            base_weight_version: req.base_weight_version,
            timescale: req.timescale,
            target_model: req.target_model,
            artifact_digest_hex: req.artifact_digest_hex,
            merkle_root_hex: preview_root_hex,
            leaf_index,
            inclusion_proof: audit_path.into_iter().map(hex::encode).collect(),
            ring0_signature_hex: ring0_sig_hex,
            sync_mode,
            elapsed_ms: started.elapsed().as_millis() as u64,
        })
    }
}

/// Accept loop on an AF_UNIX socket enforcing kernel SO_PEERCRED and framed strict JSON.
pub async fn serve_unix_socket(
    listener: UnixListener,
    server: Arc<CommitdServer>,
) -> std::io::Result<()> {
    loop {
        let (stream, _) = listener.accept().await?;
        let srv = server.clone();
        tokio::spawn(async move {
            let _ = handle_connection(stream, srv).await;
        });
    }
}

async fn handle_connection(
    mut stream: UnixStream,
    server: Arc<CommitdServer>,
) -> Result<(), DurerError> {
    let peer = match extract_peer_credentials(&stream) {
        Ok(p) => p,
        Err(err) => {
            let resp = DaemonResponse::Error {
                code: err.code().to_string(),
                message: err.to_string(),
            };
            let bytes = serde_json::to_vec(&resp)?;
            let _ = write_frame(&mut stream, &bytes).await;
            return Err(err);
        }
    };

    if let Err(err) = server.peer_policy.authorize(&peer) {
        let resp = DaemonResponse::Error {
            code: err.code().to_string(),
            message: err.to_string(),
        };
        let bytes = serde_json::to_vec(&resp)?;
        let _ = write_frame(&mut stream, &bytes).await;
        return Err(err);
    }

    loop {
        let raw_frame = match read_frame(&mut stream).await {
            Ok(frame) => frame,
            Err(DurerError::Io(io_err)) if io_err.kind() == std::io::ErrorKind::UnexpectedEof => {
                return Ok(());
            }
            Err(err) => {
                let resp = DaemonResponse::Error {
                    code: err.code().to_string(),
                    message: err.to_string(),
                };
                let bytes = serde_json::to_vec(&resp)?;
                let _ = write_frame(&mut stream, &bytes).await;
                return Err(err);
            }
        };

        let resp = match serde_json::from_slice::<DaemonRequest>(&raw_frame) {
            Ok(req) => server.handle_request(req).await,
            Err(json_err) => DaemonResponse::Error {
                code: "INVALID_JSON".to_string(),
                message: json_err.to_string(),
            },
        };
        let resp_bytes = serde_json::to_vec(&resp)?;
        write_frame(&mut stream, &resp_bytes).await?;
    }
}
