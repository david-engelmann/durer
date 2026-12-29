use std::path::Path;

use durer::{CommitRequest, DurerError, SyncPayload, verify_lora_source_attestation};
use reqwest::Client;
use serde::{Deserialize, Serialize};

#[derive(Debug, Serialize)]
struct PauseReq<'a> {
    mode: &'a str,
}

#[derive(Debug, Serialize)]
struct LoadLoraReq<'a> {
    lora_name: &'a str,
    lora_path: &'a str,
    artifact_digest_hex: &'a str,
}

#[derive(Debug, Serialize)]
struct StartUpdateReq<'a> {
    version: u64,
    artifact_digest_hex: &'a str,
    shard_digests: &'a [String],
}

#[derive(Debug, Serialize)]
struct UpdateWeightsReq<'a> {
    version: u64,
    artifact_digest_hex: &'a str,
    shard_digests: &'a [String],
    total_changed_bytes: u64,
    delta_path: &'a str,
}

#[derive(Debug, Serialize)]
struct FinishUpdateReq<'a> {
    version: u64,
    artifact_digest_hex: &'a str,
}

#[derive(Debug, Deserialize)]
struct FinishUpdateResp {
    active_digest_hex: String,
    verified_shard_digests: Vec<String>,
}

#[derive(Debug, Serialize)]
struct RollbackReq<'a> {
    target_version: u64,
    target_digest_hex: &'a str,
}

#[derive(Debug, Deserialize)]
struct RollbackResp {
    weight_version: u64,
    active_digest_hex: String,
}

/// Sidecar `.receipt.sig` JSON staged alongside LoRA adapters for `DurerLoRAReceiptResolver`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StagedLoraReceipt {
    pub adapter_id: String,
    pub artifact_digest_hex: String,
    pub committed_version: u64,
    pub merkle_root_hex: String,
    pub leaf_index: u64,
    pub ring0_signature_hex: String,
    pub ring0_pubkey_hex: String,
}

/// Transactional four-phase vLLM weight-synchronization coordinator.
pub struct VllmTxCoordinator {
    client: Client,
    vllm_base_url: String,
    pub last_good_version: u64,
    pub last_good_digest: String,
}

impl VllmTxCoordinator {
    pub fn new(vllm_base_url: impl Into<String>, initial_digest: impl Into<String>) -> Self {
        Self {
            client: Client::new(),
            vllm_base_url: vllm_base_url.into().trim_end_matches('/').to_string(),
            last_good_version: 0,
            last_good_digest: initial_digest.into(),
        }
    }

    pub fn sync_pinned_state(&mut self, version: u64, digest: impl Into<String>) {
        self.last_good_version = version;
        self.last_good_digest = digest.into();
    }

    /// Execute `/pause` -> LoRA or Sparse FSDP2 sync -> checksum verify -> `/resume`,
    /// rolling back fail-closed on any mid-transfer failure.
    #[allow(clippy::too_many_arguments)]
    pub async fn execute_commit_sync(
        &mut self,
        req: &CommitRequest,
        next_version: u64,
        merkle_root_hex: &str,
        leaf_index: u64,
        ring0_sig_hex: &str,
        ring0_pubkey_hex: &str,
        cas_dir: &Path,
    ) -> Result<String, DurerError> {
        // Phase 1: Pause EngineCore in keep mode.
        let pause_url = format!("{}/pause?mode=keep", self.vllm_base_url);
        let pause_resp = self
            .client
            .post(&pause_url)
            .json(&PauseReq { mode: "keep" })
            .send()
            .await
            .map_err(|e| DurerError::SyncFailedRolledBack(format!("pause request error: {e}")))?;

        if !pause_resp.status().is_success() {
            return Err(DurerError::SyncFailedRolledBack(format!(
                "vLLM /pause failed with status {}",
                pause_resp.status()
            )));
        }

        // Phase 2: Perform payload-specific weight transfer.
        let sync_res = match &req.payload {
            SyncPayload::LoraAdapter {
                adapter_id,
                source_path,
            } => {
                self.sync_lora_adapter(
                    req,
                    adapter_id,
                    source_path,
                    next_version,
                    merkle_root_hex,
                    leaf_index,
                    ring0_sig_hex,
                    ring0_pubkey_hex,
                    cas_dir,
                )
                .await
            }
            SyncPayload::SparseDelta {
                shard_digests,
                total_changed_bytes,
                delta_path,
            } => {
                self.sync_sparse_delta(
                    req,
                    next_version,
                    shard_digests,
                    *total_changed_bytes,
                    delta_path,
                )
                .await
            }
        };

        let sync_mode = match sync_res {
            Ok(mode) => mode,
            Err(sync_err) => {
                // Fail-closed rollback before attempting /resume.
                self.rollback_and_maybe_resume(sync_err).await?;
                unreachable!("rollback_and_maybe_resume always returns Err");
            }
        };

        // Phase 3: Resume serving only after verification succeeds.
        if let Err(resume_err) = self.resume().await {
            self.rollback_and_maybe_resume(resume_err).await?;
            unreachable!("rollback_and_maybe_resume always returns Err");
        }

        self.last_good_version = next_version;
        self.last_good_digest = req.artifact_digest_hex.clone();
        Ok(sync_mode)
    }

    #[allow(clippy::too_many_arguments)]
    async fn sync_lora_adapter(
        &self,
        req: &CommitRequest,
        adapter_id: &str,
        source_path: &str,
        next_version: u64,
        merkle_root_hex: &str,
        leaf_index: u64,
        ring0_sig_hex: &str,
        ring0_pubkey_hex: &str,
        cas_dir: &Path,
    ) -> Result<String, String> {
        let src = Path::new(source_path);
        verify_lora_source_attestation(src, &req.artifact_digest_hex)
            .map_err(|e| format!("LoRA attestation/certificate verification failed: {e}"))?;
        let att_path = if src.is_dir() {
            src.join("attestation.json")
        } else {
            src.to_path_buf()
        };
        let payload_bytes = std::fs::read(&att_path)
            .map_err(|e| format!("failed to read LoRA source '{}': {e}", att_path.display()))?;
        let computed_digest = blake3::hash(&payload_bytes).to_hex().to_string();
        if computed_digest != req.artifact_digest_hex {
            return Err(format!(
                "LoRA digest mismatch: expected {}, got {}",
                req.artifact_digest_hex, computed_digest
            ));
        }

        let target_dir = cas_dir.join(&req.artifact_digest_hex);
        std::fs::create_dir_all(&target_dir)
            .map_err(|e| format!("failed to create CAS dir: {e}"))?;
        let staged_adapter = target_dir.join(format!("{adapter_id}.safetensors"));
        std::fs::write(&staged_adapter, &payload_bytes)
            .map_err(|e| format!("failed to stage LoRA adapter: {e}"))?;

        let lora_load_path = if let Some(cfg_src) = src
            .parent()
            .map(|p| p.join("adapter_config.json"))
            .filter(|p| p.is_file())
        {
            std::fs::copy(&cfg_src, target_dir.join("adapter_config.json"))
                .map_err(|e| format!("failed to stage adapter_config.json: {e}"))?;
            std::fs::write(target_dir.join("adapter_model.safetensors"), &payload_bytes)
                .map_err(|e| format!("failed to stage adapter_model.safetensors: {e}"))?;
            target_dir.to_string_lossy().into_owned()
        } else {
            staged_adapter.to_string_lossy().into_owned()
        };

        let receipt = StagedLoraReceipt {
            adapter_id: adapter_id.to_string(),
            artifact_digest_hex: req.artifact_digest_hex.clone(),
            committed_version: next_version,
            merkle_root_hex: merkle_root_hex.to_string(),
            leaf_index,
            ring0_signature_hex: ring0_sig_hex.to_string(),
            ring0_pubkey_hex: ring0_pubkey_hex.to_string(),
        };
        let receipt_path = target_dir.join(format!("{adapter_id}.receipt.sig"));
        let receipt_json = serde_json::to_vec_pretty(&receipt)
            .map_err(|e| format!("failed to encode receipt: {e}"))?;
        std::fs::write(&receipt_path, receipt_json)
            .map_err(|e| format!("failed to write staged receipt: {e}"))?;

        let url = format!("{}/v1/load_lora_adapter", self.vllm_base_url);
        let resp = self
            .client
            .post(&url)
            .json(&LoadLoraReq {
                lora_name: adapter_id,
                lora_path: &lora_load_path,
                artifact_digest_hex: &req.artifact_digest_hex,
            })
            .send()
            .await
            .map_err(|e| format!("load_lora_adapter HTTP error: {e}"))?;

        if !resp.status().is_success() {
            return Err(format!(
                "load_lora_adapter failed with status {}",
                resp.status()
            ));
        }
        Ok("lora_receipt_resolver".to_string())
    }

    async fn sync_sparse_delta(
        &self,
        req: &CommitRequest,
        next_version: u64,
        shard_digests: &[String],
        total_changed_bytes: u64,
        delta_path: &str,
    ) -> Result<String, String> {
        let start_url = format!("{}/start_weight_update", self.vllm_base_url);
        let start_resp = self
            .client
            .post(&start_url)
            .json(&StartUpdateReq {
                version: next_version,
                artifact_digest_hex: &req.artifact_digest_hex,
                shard_digests,
            })
            .send()
            .await
            .map_err(|e| format!("start_weight_update HTTP error: {e}"))?;
        if !start_resp.status().is_success() {
            return Err(format!(
                "start_weight_update failed with status {}",
                start_resp.status()
            ));
        }

        let update_url = format!("{}/update_weights", self.vllm_base_url);
        let update_resp = self
            .client
            .post(&update_url)
            .json(&UpdateWeightsReq {
                version: next_version,
                artifact_digest_hex: &req.artifact_digest_hex,
                shard_digests,
                total_changed_bytes,
                delta_path,
            })
            .send()
            .await
            .map_err(|e| format!("update_weights HTTP error: {e}"))?;
        if !update_resp.status().is_success() {
            return Err(format!(
                "update_weights failed with status {}",
                update_resp.status()
            ));
        }

        let finish_url = format!("{}/finish_weight_update", self.vllm_base_url);
        let finish_resp = self
            .client
            .post(&finish_url)
            .json(&FinishUpdateReq {
                version: next_version,
                artifact_digest_hex: &req.artifact_digest_hex,
            })
            .send()
            .await
            .map_err(|e| format!("finish_weight_update HTTP error: {e}"))?;
        if !finish_resp.status().is_success() {
            return Err(format!(
                "finish_weight_update failed with status {}",
                finish_resp.status()
            ));
        }

        let body: FinishUpdateResp = finish_resp
            .json()
            .await
            .map_err(|e| format!("finish_weight_update bad JSON: {e}"))?;
        if body.active_digest_hex != req.artifact_digest_hex
            || body.verified_shard_digests != shard_digests
        {
            return Err(
                "vLLM shard checksum verification mismatch after finish_weight_update".to_string(),
            );
        }
        Ok("verl_delta_sharded".to_string())
    }

    async fn resume(&self) -> Result<(), String> {
        let url = format!("{}/resume", self.vllm_base_url);
        let resp = self
            .client
            .post(&url)
            .send()
            .await
            .map_err(|e| format!("resume HTTP error: {e}"))?;
        if !resp.status().is_success() {
            return Err(format!("vLLM /resume failed with status {}", resp.status()));
        }
        Ok(())
    }

    async fn rollback_and_maybe_resume(&self, original_err: String) -> Result<(), DurerError> {
        let rb_url = format!("{}/rollback_weights", self.vllm_base_url);
        let rb_res = self
            .client
            .post(&rb_url)
            .json(&RollbackReq {
                target_version: self.last_good_version,
                target_digest_hex: &self.last_good_digest,
            })
            .send()
            .await;

        let Ok(resp) = rb_res else {
            return Err(DurerError::SyncRollbackFailedPaused(format!(
                "{original_err}; rollback transport failed"
            )));
        };
        if !resp.status().is_success() {
            return Err(DurerError::SyncRollbackFailedPaused(format!(
                "{original_err}; rollback returned status {}",
                resp.status()
            )));
        }
        let Ok(rb_body) = resp.json::<RollbackResp>().await else {
            return Err(DurerError::SyncRollbackFailedPaused(format!(
                "{original_err}; rollback returned unreadable JSON"
            )));
        };
        if rb_body.weight_version != self.last_good_version
            || rb_body.active_digest_hex != self.last_good_digest
        {
            return Err(DurerError::SyncRollbackFailedPaused(format!(
                "{original_err}; rollback state mismatch"
            )));
        }

        if let Err(resume_err) = self.resume().await {
            return Err(DurerError::SyncRollbackFailedPaused(format!(
                "{original_err}; post-rollback resume failed: {resume_err}"
            )));
        }

        Err(DurerError::SyncFailedRolledBack(original_err))
    }
}
