use std::collections::HashMap;
use std::net::SocketAddr;
use std::sync::Arc;

use axum::extract::State;
use axum::http::StatusCode;
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::{Deserialize, Serialize};
use tokio::net::TcpListener;
use tokio::sync::Mutex;

/// Deterministic fault injection modes for testing transactional rollback invariants.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FaultMode {
    None,
    FailPause,
    FailLoraLoad,
    FailStartUpdate,
    FailUpdateMidStream,
    CorruptChecksum,
    FailFinishUpdate,
    FailRollback,
}

#[derive(Debug, Clone)]
pub struct PendingUpdate {
    pub version: u64,
    pub artifact_digest_hex: String,
    pub shard_digests: Vec<String>,
    pub weights_applied: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct MockVllmSnapshot {
    pub paused: bool,
    pub weight_version: u64,
    pub active_digest_hex: String,
    pub has_in_progress_update: bool,
    pub loaded_lora_count: usize,
    pub corrupted_serving_events: u64,
}

#[derive(Debug)]
pub struct MockVllmState {
    pub paused: bool,
    pub weight_version: u64,
    pub active_digest_hex: String,
    pub in_progress_update: Option<PendingUpdate>,
    pub loaded_loras: HashMap<String, String>,
    pub corrupted_serving_events: u64,
    pub injected_fault: FaultMode,
}

impl MockVllmState {
    pub fn new(initial_digest: impl Into<String>) -> Self {
        Self {
            paused: false,
            weight_version: 0,
            active_digest_hex: initial_digest.into(),
            in_progress_update: None,
            loaded_loras: HashMap::new(),
            corrupted_serving_events: 0,
            injected_fault: FaultMode::None,
        }
    }

    pub fn snapshot(&self) -> MockVllmSnapshot {
        MockVllmSnapshot {
            paused: self.paused,
            weight_version: self.weight_version,
            active_digest_hex: self.active_digest_hex.clone(),
            has_in_progress_update: self.in_progress_update.is_some(),
            loaded_lora_count: self.loaded_loras.len(),
            corrupted_serving_events: self.corrupted_serving_events,
        }
    }
}

pub type SharedMockVllmState = Arc<Mutex<MockVllmState>>;

#[derive(Debug, Deserialize)]
struct PausePayload {
    mode: String,
}

#[derive(Debug, Deserialize)]
struct LoadLoraPayload {
    lora_name: String,
    lora_path: String,
    artifact_digest_hex: String,
}

#[derive(Debug, Deserialize)]
struct StartUpdatePayload {
    version: u64,
    artifact_digest_hex: String,
    shard_digests: Vec<String>,
}

#[derive(Debug, Deserialize)]
struct UpdateWeightsPayload {
    version: u64,
    artifact_digest_hex: String,
    #[allow(dead_code)]
    shard_digests: Vec<String>,
    #[allow(dead_code)]
    total_changed_bytes: u64,
    #[allow(dead_code)]
    delta_path: String,
}

#[derive(Debug, Deserialize)]
struct FinishUpdatePayload {
    version: u64,
    artifact_digest_hex: String,
}

#[derive(Debug, Serialize)]
struct FinishUpdateAck {
    active_digest_hex: String,
    verified_shard_digests: Vec<String>,
}

#[derive(Debug, Deserialize)]
struct RollbackPayload {
    target_version: u64,
    target_digest_hex: String,
}

#[derive(Debug, Serialize)]
struct RollbackAck {
    weight_version: u64,
    active_digest_hex: String,
}

#[derive(Debug, Deserialize)]
struct InjectFaultPayload {
    fault: FaultMode,
}

pub fn mock_vllm_router(state: SharedMockVllmState) -> Router {
    Router::new()
        .route("/health", get(handle_health))
        .route("/state", get(handle_state))
        .route("/pause", post(handle_pause))
        .route("/resume", post(handle_resume))
        .route("/v1/load_lora_adapter", post(handle_load_lora))
        .route("/start_weight_update", post(handle_start_update))
        .route("/update_weights", post(handle_update_weights))
        .route("/finish_weight_update", post(handle_finish_update))
        .route("/rollback_weights", post(handle_rollback))
        .route("/admin/inject_fault", post(handle_inject_fault))
        .with_state(state)
}

pub async fn spawn_mock_vllm(
    bind_addr: SocketAddr,
    initial_digest: impl Into<String>,
) -> std::io::Result<(SocketAddr, SharedMockVllmState, tokio::task::JoinHandle<()>)> {
    let state = Arc::new(Mutex::new(MockVllmState::new(initial_digest)));
    let listener = TcpListener::bind(bind_addr).await?;
    let local_addr = listener.local_addr()?;
    let router = mock_vllm_router(state.clone());
    let handle = tokio::spawn(async move {
        let _ = axum::serve(listener, router).await;
    });
    Ok((local_addr, state, handle))
}

async fn handle_health() -> StatusCode {
    StatusCode::OK
}

async fn handle_state(State(state): State<SharedMockVllmState>) -> Json<MockVllmSnapshot> {
    let guard = state.lock().await;
    Json(guard.snapshot())
}

async fn handle_pause(
    State(state): State<SharedMockVllmState>,
    Json(req): Json<PausePayload>,
) -> StatusCode {
    let mut guard = state.lock().await;
    if guard.injected_fault == FaultMode::FailPause {
        guard.injected_fault = FaultMode::None;
        return StatusCode::SERVICE_UNAVAILABLE;
    }
    if req.mode != "keep" {
        return StatusCode::BAD_REQUEST;
    }
    guard.paused = true;
    StatusCode::OK
}

async fn handle_resume(State(state): State<SharedMockVllmState>) -> StatusCode {
    let mut guard = state.lock().await;
    if guard.in_progress_update.is_some() {
        // Resuming while a partial update is open constitutes serving state corruption.
        guard.corrupted_serving_events += 1;
    }
    guard.paused = false;
    StatusCode::OK
}

async fn handle_load_lora(
    State(state): State<SharedMockVllmState>,
    Json(req): Json<LoadLoraPayload>,
) -> StatusCode {
    let mut guard = state.lock().await;
    if !guard.paused {
        return StatusCode::CONFLICT;
    }
    if guard.injected_fault == FaultMode::FailLoraLoad {
        guard.injected_fault = FaultMode::None;
        return StatusCode::INTERNAL_SERVER_ERROR;
    }
    guard.loaded_loras.insert(
        req.lora_name,
        format!("{}:{}", req.lora_path, req.artifact_digest_hex),
    );
    guard.weight_version += 1;
    guard.active_digest_hex = req.artifact_digest_hex;
    StatusCode::OK
}

async fn handle_start_update(
    State(state): State<SharedMockVllmState>,
    Json(req): Json<StartUpdatePayload>,
) -> StatusCode {
    let mut guard = state.lock().await;
    if !guard.paused {
        return StatusCode::CONFLICT;
    }
    if guard.injected_fault == FaultMode::FailStartUpdate {
        guard.injected_fault = FaultMode::None;
        return StatusCode::INTERNAL_SERVER_ERROR;
    }
    guard.in_progress_update = Some(PendingUpdate {
        version: req.version,
        artifact_digest_hex: req.artifact_digest_hex,
        shard_digests: req.shard_digests,
        weights_applied: false,
    });
    StatusCode::OK
}

async fn handle_update_weights(
    State(state): State<SharedMockVllmState>,
    Json(req): Json<UpdateWeightsPayload>,
) -> StatusCode {
    let mut guard = state.lock().await;
    if guard.injected_fault == FaultMode::FailUpdateMidStream {
        guard.injected_fault = FaultMode::None;
        return StatusCode::INTERNAL_SERVER_ERROR;
    }
    let Some(pending) = guard.in_progress_update.as_mut() else {
        return StatusCode::BAD_REQUEST;
    };
    if pending.version != req.version || pending.artifact_digest_hex != req.artifact_digest_hex {
        return StatusCode::BAD_REQUEST;
    }
    pending.weights_applied = true;
    StatusCode::OK
}

async fn handle_finish_update(
    State(state): State<SharedMockVllmState>,
    Json(req): Json<FinishUpdatePayload>,
) -> Result<Json<FinishUpdateAck>, StatusCode> {
    let mut guard = state.lock().await;
    if guard.injected_fault == FaultMode::FailFinishUpdate {
        guard.injected_fault = FaultMode::None;
        return Err(StatusCode::INTERNAL_SERVER_ERROR);
    }
    let corrupt = guard.injected_fault == FaultMode::CorruptChecksum;
    if corrupt {
        guard.injected_fault = FaultMode::None;
    }

    let pending = guard
        .in_progress_update
        .take()
        .ok_or(StatusCode::BAD_REQUEST)?;
    if !pending.weights_applied
        || pending.version != req.version
        || pending.artifact_digest_hex != req.artifact_digest_hex
    {
        return Err(StatusCode::BAD_REQUEST);
    }

    if corrupt {
        guard.in_progress_update = Some(pending);
        return Ok(Json(FinishUpdateAck {
            active_digest_hex: "0".repeat(64),
            verified_shard_digests: vec!["bad_digest".to_string()],
        }));
    }

    guard.weight_version = pending.version;
    guard.active_digest_hex = pending.artifact_digest_hex.clone();
    Ok(Json(FinishUpdateAck {
        active_digest_hex: pending.artifact_digest_hex,
        verified_shard_digests: pending.shard_digests,
    }))
}

async fn handle_rollback(
    State(state): State<SharedMockVllmState>,
    Json(req): Json<RollbackPayload>,
) -> Result<Json<RollbackAck>, StatusCode> {
    let mut guard = state.lock().await;
    if guard.injected_fault == FaultMode::FailRollback {
        guard.injected_fault = FaultMode::None;
        return Err(StatusCode::INTERNAL_SERVER_ERROR);
    }
    guard.in_progress_update = None;
    guard.weight_version = req.target_version;
    guard.active_digest_hex = req.target_digest_hex.clone();
    Ok(Json(RollbackAck {
        weight_version: guard.weight_version,
        active_digest_hex: guard.active_digest_hex.clone(),
    }))
}

async fn handle_inject_fault(
    State(state): State<SharedMockVllmState>,
    Json(req): Json<InjectFaultPayload>,
) -> StatusCode {
    let mut guard = state.lock().await;
    guard.injected_fault = req.fault;
    StatusCode::OK
}
