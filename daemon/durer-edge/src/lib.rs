use std::io::{BufRead, Write};
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use axum::Router;
use axum::body::Bytes;
use axum::extract::State;
use axum::http::{HeaderMap, HeaderName, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use durer::{
    DaemonRequest, DaemonResponse, DurerError, MAX_FRAME_BYTES, all_model_specs,
    audit_solution_source, read_frame, verify_adapter_directory_receipt, write_frame,
};
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use tokio::net::{TcpListener, UnixStream};

pub const DEFAULT_ALLOWED_ORIGINS: [&str; 4] = [
    "http://127.0.0.1",
    "http://localhost",
    "https://127.0.0.1",
    "https://localhost",
];

pub const REGISTERED_TASKS: [&str; 4] = ["gsm8k", "text2sql", "arithmetic", "code_pytest"];

/// Validate whether a bind host is restricted to loopback interfaces.
pub fn is_loopback_host(host: &str) -> bool {
    matches!(host, "127.0.0.1" | "localhost" | "::1")
}

/// Validate an HTTP `Origin` header against the allowlist (DNS rebinding guard).
pub fn is_origin_allowed(origin: Option<&str>, allowed_origins: &[String]) -> bool {
    let Some(raw) = origin else {
        return true;
    };
    let trimmed = raw.trim().trim_end_matches('/');
    allowed_origins.iter().any(|allowed| {
        let base = allowed.trim_end_matches('/');
        trimmed == base || trimmed.starts_with(&format!("{base}:"))
    })
}

/// Runtime configuration for `durer-edge` HTTP and MCP stdio modes.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EdgeConfig {
    pub host: String,
    pub port: u16,
    pub allow_non_loopback: bool,
    pub allowed_origins: Vec<String>,
    pub upstream_url: Option<String>,
    pub upstream_api_key: Option<String>,
    pub commitd_socket: Option<PathBuf>,
    pub pinned_model: Option<String>,
    pub timeout_secs: u64,
}

impl Default for EdgeConfig {
    fn default() -> Self {
        Self {
            host: "127.0.0.1".to_string(),
            port: 8420,
            allow_non_loopback: false,
            allowed_origins: DEFAULT_ALLOWED_ORIGINS
                .iter()
                .map(|s| (*s).to_string())
                .collect(),
            upstream_url: None,
            upstream_api_key: None,
            commitd_socket: None,
            pinned_model: None,
            timeout_secs: 120,
        }
    }
}

/// Resolved Ring-0 commit head snapshot.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HeadInfo {
    pub weight_version: u64,
    pub tree_size: Option<u64>,
    pub merkle_root_hex: Option<String>,
}

/// Shared state held by `durer-edge` Axum handlers and MCP dispatchers.
pub struct EdgeState {
    pub config: EdgeConfig,
    pub client: Client,
    override_version: Option<AtomicU64>,
}

impl EdgeState {
    pub fn new(mut config: EdgeConfig) -> Result<Self, DurerError> {
        if let Some(ref mut url) = config.upstream_url {
            *url = url.trim_end_matches('/').to_string();
        }
        let client = Client::builder()
            .timeout(Duration::from_secs(config.timeout_secs.max(1)))
            .build()
            .map_err(|e| DurerError::InvalidInput(format!("failed to build HTTP client: {e}")))?;
        Ok(Self {
            config,
            client,
            override_version: None,
        })
    }

    pub fn with_override_version(mut self, version: u64) -> Self {
        self.override_version = Some(AtomicU64::new(version));
        self
    }

    pub fn set_override_version(&self, version: u64) {
        if let Some(v) = &self.override_version {
            v.store(version, Ordering::SeqCst);
        }
    }

    pub async fn resolve_head(&self) -> Result<HeadInfo, DurerError> {
        if let Some(v) = &self.override_version {
            return Ok(HeadInfo {
                weight_version: v.load(Ordering::SeqCst),
                tree_size: None,
                merkle_root_hex: None,
            });
        }
        if let Some(ref sock_path) = self.config.commitd_socket {
            return query_commitd_head(sock_path).await;
        }
        Ok(HeadInfo {
            weight_version: 0,
            tree_size: None,
            merkle_root_hex: None,
        })
    }

    pub fn resolve_head_sync(&self) -> Result<HeadInfo, DurerError> {
        if let Some(v) = &self.override_version {
            return Ok(HeadInfo {
                weight_version: v.load(Ordering::SeqCst),
                tree_size: None,
                merkle_root_hex: None,
            });
        }
        if let Some(ref sock_path) = self.config.commitd_socket {
            return query_commitd_head_sync(sock_path);
        }
        Ok(HeadInfo {
            weight_version: 0,
            tree_size: None,
            merkle_root_hex: None,
        })
    }
}

/// Query `durer-commitd` over Unix domain socket (`GetHead`) asynchronously.
pub async fn query_commitd_head(socket_path: &Path) -> Result<HeadInfo, DurerError> {
    let mut stream = UnixStream::connect(socket_path).await?;
    let payload = serde_json::to_vec(&DaemonRequest::GetHead {})?;
    write_frame(&mut stream, &payload).await?;
    let resp_bytes = read_frame(&mut stream).await?;
    parse_head_response(&resp_bytes)
}

/// Synchronous `GetHead` query for CLI/stdio contexts.
pub fn query_commitd_head_sync(socket_path: &Path) -> Result<HeadInfo, DurerError> {
    use std::io::{Read, Write};
    use std::os::unix::net::UnixStream as StdUnixStream;

    let mut stream = StdUnixStream::connect(socket_path)?;
    let payload = serde_json::to_vec(&DaemonRequest::GetHead {})?;
    let len_bytes = (payload.len() as u32).to_be_bytes();
    stream.write_all(&len_bytes)?;
    stream.write_all(&payload)?;
    stream.flush()?;

    let mut hdr = [0_u8; 4];
    stream.read_exact(&mut hdr)?;
    let frame_len = u32::from_be_bytes(hdr) as usize;
    if frame_len == 0 || frame_len > MAX_FRAME_BYTES {
        return Err(DurerError::FrameTooLarge(frame_len));
    }
    let mut body = vec![0_u8; frame_len];
    stream.read_exact(&mut body)?;
    parse_head_response(&body)
}

fn parse_head_response(bytes: &[u8]) -> Result<HeadInfo, DurerError> {
    match serde_json::from_slice::<DaemonResponse>(bytes)? {
        DaemonResponse::Head {
            weight_version,
            tree_size,
            merkle_root_hex,
        } => Ok(HeadInfo {
            weight_version,
            tree_size: Some(tree_size),
            merkle_root_hex: Some(merkle_root_hex),
        }),
        DaemonResponse::Error { code, message } => Err(DurerError::InvalidInput(format!(
            "commitd GetHead error {code}: {message}"
        ))),
        other => Err(DurerError::InvalidInput(format!(
            "unexpected commitd response: {other:?}"
        ))),
    }
}

/// Dispatch stateless MCP JSON-RPC 2.0 requests (`initialize`, `tools/list`, `tools/call`).
pub fn handle_mcp_jsonrpc(req: &Value, state: &EdgeState, weight_version: u64) -> Value {
    let req_id = req.get("id").cloned().unwrap_or(Value::Null);
    let method = req.get("method").and_then(Value::as_str).unwrap_or("");
    let params = req
        .get("params")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();

    match method {
        "initialize" => json!({
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": "2026-07-28",
                "serverInfo": {
                    "name": "durer-mcp",
                    "version": env!("CARGO_PKG_VERSION"),
                },
                "capabilities": { "tools": {} }
            }
        }),
        "tools/list" => json!({
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "tools": [
                    {
                        "name": "durer.head",
                        "description": "Return latest Ring-0 committed weight_version.",
                        "inputSchema": {"type": "object", "properties": {}}
                    },
                    {
                        "name": "durer.arch_list",
                        "description": "List registered Apache-2.0 open-weight checkpoints.",
                        "inputSchema": {"type": "object", "properties": {}}
                    },
                    {
                        "name": "durer.tasks",
                        "description": "List registered Durer evaluation/training task plugins.",
                        "inputSchema": {"type": "object", "properties": {}}
                    },
                    {
                        "name": "durer.status",
                        "description": "Return Durer Edge gateway status, Ring-0 weight_version, and tasks.",
                        "inputSchema": {"type": "object", "properties": {}}
                    },
                    {
                        "name": "durer.audit_lean",
                        "description": "Run out-of-process static AST & token security audit on Lean 4 source.",
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "source": {"type": "string"},
                                "allow_axioms": {"type": "boolean"}
                            },
                            "required": ["source"]
                        }
                    },
                    {
                        "name": "durer.verify_receipt",
                        "description": "Verify an adapter directory Ed25519 receipt and all attested BLAKE3 digests.",
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "adapter_dir": {"type": "string"},
                                "ring0_pubkey_hex": {"type": "string"}
                            },
                            "required": ["adapter_dir", "ring0_pubkey_hex"]
                        }
                    }
                ]
            }
        }),
        "tools/call" => {
            let tool_name = params.get("name").and_then(Value::as_str).unwrap_or("");
            let args = params
                .get("arguments")
                .and_then(Value::as_object)
                .cloned()
                .unwrap_or_default();

            match tool_name {
                "durer.head" => json!({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{
                            "type": "text",
                            "text": format!("weight_version={weight_version}")
                        }]
                    }
                }),
                "durer.arch_list" => {
                    let mut models = Map::new();
                    for spec in all_model_specs() {
                        if let Ok(val) = serde_json::to_value(spec) {
                            models.insert(spec.model_id.to_string(), val);
                        }
                    }
                    json!({
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "content": [{"type": "json", "json": models}]
                        }
                    })
                }
                "durer.tasks" => json!({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "json", "json": {"tasks": REGISTERED_TASKS}}]
                    }
                }),
                "durer.status" => json!({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{
                            "type": "json",
                            "json": {
                                "version": env!("CARGO_PKG_VERSION"),
                                "weight_version": weight_version,
                                "upstream_configured": state.config.upstream_url.is_some(),
                                "tasks": REGISTERED_TASKS,
                            }
                        }]
                    }
                }),
                "durer.audit_lean" => {
                    let Some(source) = args.get("source").and_then(Value::as_str) else {
                        return json!({
                            "jsonrpc": "2.0",
                            "id": req_id,
                            "error": {"code": -32602, "message": "Missing required string parameter 'source'"}
                        });
                    };
                    let allow_axioms = args
                        .get("allow_axioms")
                        .and_then(Value::as_bool)
                        .unwrap_or(false);
                    let audit = audit_solution_source(source, durer::MAX_LEAN_TOKENS, allow_axioms);
                    json!({
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "content": [{"type": "json", "json": audit}]
                        }
                    })
                }
                "durer.verify_receipt" => {
                    let Some(ad_dir) = args.get("adapter_dir").and_then(Value::as_str) else {
                        return json!({
                            "jsonrpc": "2.0",
                            "id": req_id,
                            "error": {"code": -32602, "message": "Missing required string parameter 'adapter_dir'"}
                        });
                    };
                    let Some(pk) = args.get("ring0_pubkey_hex").and_then(Value::as_str) else {
                        return json!({
                            "jsonrpc": "2.0",
                            "id": req_id,
                            "error": {"code": -32602, "message": "Missing required string parameter 'ring0_pubkey_hex'"}
                        });
                    };
                    match verify_adapter_directory_receipt(pk, Path::new(ad_dir), None, None) {
                        Ok(verified) => json!({
                            "jsonrpc": "2.0",
                            "id": req_id,
                            "result": {
                                "content": [{"type": "json", "json": verified}]
                            }
                        }),
                        Err(err) => json!({
                            "jsonrpc": "2.0",
                            "id": req_id,
                            "error": {"code": -32001, "message": err.to_string()}
                        }),
                    }
                }
                _ => json!({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32601, "message": format!("Unknown tool: '{tool_name}'")}
                }),
            }
        }
        _ => json!({
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": format!("Unknown method: '{method}'")}
        }),
    }
}

/// Serve newline-delimited MCP JSON-RPC 2.0 over stdio (logs never written to stdout) (`TST-016`).
pub fn run_mcp_stdio<R: BufRead, W: Write>(
    reader: R,
    mut writer: W,
    state: &EdgeState,
) -> Result<(), DurerError> {
    for line_res in reader.lines() {
        let raw_line = line_res?;
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        let resp = match serde_json::from_str::<Value>(line) {
            Err(err) => json!({
                "jsonrpc": "2.0",
                "id": Value::Null,
                "error": {"code": -32700, "message": format!("Parse error: {err}")}
            }),
            Ok(Value::Object(_)) => {
                let req: Value = serde_json::from_str(line)?;
                match state.resolve_head_sync() {
                    Ok(head) => handle_mcp_jsonrpc(&req, state, head.weight_version),
                    Err(err) => json!({
                        "jsonrpc": "2.0",
                        "id": req.get("id").cloned().unwrap_or(Value::Null),
                        "error": {"code": -32603, "message": format!("Internal error: {err}")}
                    }),
                }
            }
            Ok(_) => json!({
                "jsonrpc": "2.0",
                "id": Value::Null,
                "error": {"code": -32600, "message": "Invalid Request: expected JSON object"}
            }),
        };
        serde_json::to_writer(&mut writer, &resp)?;
        writer.write_all(b"\n")?;
        writer.flush()?;
    }
    Ok(())
}

fn header_str<'a>(headers: &'a HeaderMap, name: &str) -> Option<&'a str> {
    headers.get(name).and_then(|v| v.to_str().ok())
}

fn json_response_with_headers(
    status: StatusCode,
    payload: Value,
    extra_headers: Vec<(&'static str, String)>,
) -> Response {
    let mut resp = (status, axum::Json(payload)).into_response();
    for (k, v) in extra_headers {
        if let (Ok(hn), Ok(hv)) = (
            HeaderName::from_bytes(k.as_bytes()),
            HeaderValue::from_str(&v),
        ) {
            resp.headers_mut().insert(hn, hv);
        }
    }
    resp
}

async fn get_health(State(state): State<Arc<EdgeState>>) -> Response {
    let head = match state.resolve_head().await {
        Ok(h) => h,
        Err(err) => {
            return json_response_with_headers(
                StatusCode::BAD_GATEWAY,
                json!({"detail": err.to_string()}),
                vec![],
            );
        }
    };
    let mut body = json!({
        "status": "ok",
        "weight_version": head.weight_version,
        "version": env!("CARGO_PKG_VERSION"),
        "upstream_configured": state.config.upstream_url.is_some(),
        "pinned_model": state.config.pinned_model,
    });
    if let Some(root) = head.merkle_root_hex {
        body["merkle_root_hex"] = Value::String(root);
    }
    if let Some(sz) = head.tree_size {
        body["tree_size"] = json!(sz);
    }
    json_response_with_headers(
        StatusCode::OK,
        body,
        vec![("x-durer-weight-version", head.weight_version.to_string())],
    )
}

async fn post_mcp(
    State(state): State<Arc<EdgeState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let origin = header_str(&headers, "origin");
    if !is_origin_allowed(origin, &state.config.allowed_origins) {
        return json_response_with_headers(
            StatusCode::FORBIDDEN,
            json!({"detail": "Forbidden Origin"}),
            vec![],
        );
    }
    if let Some(accept) = header_str(&headers, "accept") {
        let lower = accept.to_ascii_lowercase();
        if !lower.contains("application/json")
            && !lower.contains("text/event-stream")
            && !lower.contains("*/*")
        {
            return json_response_with_headers(
                StatusCode::NOT_ACCEPTABLE,
                json!({"detail": "Accept header must permit application/json or text/event-stream"}),
                vec![],
            );
        }
    }
    let req_json: Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(err) => {
            return json_response_with_headers(
                StatusCode::BAD_REQUEST,
                json!({"detail": format!("Invalid JSON body: {err}")}),
                vec![],
            );
        }
    };
    let head = match state.resolve_head().await {
        Ok(h) => h,
        Err(err) => {
            return json_response_with_headers(
                StatusCode::BAD_GATEWAY,
                json!({"detail": err.to_string()}),
                vec![],
            );
        }
    };

    let rpc_method = req_json
        .get("method")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let mut extra = vec![
        ("mcp-method", rpc_method.clone()),
        ("x-durer-weight-version", head.weight_version.to_string()),
    ];
    if rpc_method == "tools/call"
        && let Some(tname) = req_json
            .get("params")
            .and_then(|p| p.get("name"))
            .and_then(Value::as_str)
    {
        extra.push(("mcp-name", tname.to_string()));
    }
    let resp = handle_mcp_jsonrpc(&req_json, &state, head.weight_version);
    json_response_with_headers(StatusCode::OK, resp, extra)
}

async fn proxy_upstream(
    state: &EdgeState,
    method: reqwest::Method,
    path: &str,
    raw_body: Option<&Bytes>,
    pinned_version: u64,
) -> Response {
    let Some(ref base) = state.config.upstream_url else {
        return json_response_with_headers(
            StatusCode::INTERNAL_SERVER_ERROR,
            json!({"detail": "upstream_url missing"}),
            vec![],
        );
    };
    let url = format!("{base}{path}");
    let mut builder = state
        .client
        .request(method.clone(), &url)
        .header("X-Durer-Weight-Version", pinned_version.to_string());
    if let Some(ref key) = state.config.upstream_api_key {
        builder = builder.bearer_auth(key);
    }
    if method == reqwest::Method::POST {
        let mut req_json: Value = match raw_body {
            Some(b) if !b.is_empty() => match serde_json::from_slice(b) {
                Ok(v) => v,
                Err(err) => {
                    return json_response_with_headers(
                        StatusCode::BAD_REQUEST,
                        json!({"detail": format!("Invalid JSON body: {err}")}),
                        vec![],
                    );
                }
            },
            _ => json!({}),
        };
        if let Some(ref pinned_model) = state.config.pinned_model
            && let Some(obj) = req_json.as_object_mut()
        {
            obj.insert("model".to_string(), Value::String(pinned_model.clone()));
        }
        builder = builder.json(&req_json);
    }

    let upstream_resp = match builder.send().await {
        Ok(r) => r,
        Err(err) => {
            return json_response_with_headers(
                StatusCode::BAD_GATEWAY,
                json!({
                    "detail": format!("Upstream inference error: {err}"),
                    "durer_weight_version": pinned_version,
                }),
                vec![("x-durer-weight-version", pinned_version.to_string())],
            );
        }
    };

    let status =
        StatusCode::from_u16(upstream_resp.status().as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);
    let text = match upstream_resp.text().await {
        Ok(t) => t,
        Err(err) => {
            return json_response_with_headers(
                StatusCode::BAD_GATEWAY,
                json!({
                    "detail": format!("Upstream body read error: {err}"),
                    "durer_weight_version": pinned_version,
                }),
                vec![("x-durer-weight-version", pinned_version.to_string())],
            );
        }
    };

    let payload = match serde_json::from_str::<Value>(&text) {
        Ok(mut v) => {
            if let Some(obj) = v.as_object_mut() {
                obj.insert("durer_weight_version".to_string(), json!(pinned_version));
            }
            v
        }
        Err(_) => json!({
            "detail": "Upstream returned non-JSON payload",
            "status_code": status.as_u16(),
            "body": text,
            "durer_weight_version": pinned_version,
        }),
    };

    json_response_with_headers(
        status,
        payload,
        vec![("x-durer-weight-version", pinned_version.to_string())],
    )
}

async fn get_models(State(state): State<Arc<EdgeState>>) -> Response {
    let head = match state.resolve_head().await {
        Ok(h) => h,
        Err(err) => {
            return json_response_with_headers(
                StatusCode::BAD_GATEWAY,
                json!({"detail": err.to_string()}),
                vec![],
            );
        }
    };
    if state.config.upstream_url.is_some() {
        return proxy_upstream(
            &state,
            reqwest::Method::GET,
            "/v1/models",
            None,
            head.weight_version,
        )
        .await;
    }
    let mut models: Vec<Value> = all_model_specs()
        .iter()
        .map(|spec| json!({"id": spec.model_id, "object": "model", "owned_by": "durer"}))
        .collect();
    if let Some(ref pinned) = state.config.pinned_model
        && !all_model_specs().iter().any(|s| s.model_id == pinned)
    {
        models.insert(
            0,
            json!({"id": pinned, "object": "model", "owned_by": "durer-pinned"}),
        );
    }
    json_response_with_headers(
        StatusCode::OK,
        json!({
            "object": "list",
            "data": models,
            "durer_weight_version": head.weight_version,
        }),
        vec![("x-durer-weight-version", head.weight_version.to_string())],
    )
}

async fn post_openai(state: Arc<EdgeState>, path: &'static str, body: Bytes) -> Response {
    let head = match state.resolve_head().await {
        Ok(h) => h,
        Err(err) => {
            return json_response_with_headers(
                StatusCode::BAD_GATEWAY,
                json!({"detail": err.to_string()}),
                vec![],
            );
        }
    };
    if state.config.upstream_url.is_some() {
        return proxy_upstream(
            &state,
            reqwest::Method::POST,
            path,
            Some(&body),
            head.weight_version,
        )
        .await;
    }
    let req_json: Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(err) => {
            return json_response_with_headers(
                StatusCode::BAD_REQUEST,
                json!({"detail": format!("Invalid JSON body: {err}")}),
                vec![],
            );
        }
    };
    let model = state
        .config
        .pinned_model
        .as_deref()
        .or_else(|| req_json.get("model").and_then(Value::as_str))
        .unwrap_or("Qwen/Qwen3-8B")
        .to_string();

    let payload = if path == "/v1/chat/completions" {
        json!({
            "id": format!("chatcmpl-durer-v{}", head.weight_version),
            "object": "chat.completion",
            "model": model,
            "durer_weight_version": head.weight_version,
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": format!("Served pinned to Ring-0 weight_version={}", head.weight_version),
                },
                "finish_reason": "stop",
            }]
        })
    } else {
        json!({
            "id": format!("resp-durer-v{}", head.weight_version),
            "object": "response",
            "model": model,
            "durer_weight_version": head.weight_version,
            "output_text": format!("Served pinned to Ring-0 weight_version={}", head.weight_version),
        })
    };
    json_response_with_headers(
        StatusCode::OK,
        payload,
        vec![("x-durer-weight-version", head.weight_version.to_string())],
    )
}

async fn post_chat_completions(State(state): State<Arc<EdgeState>>, body: Bytes) -> Response {
    post_openai(state, "/v1/chat/completions", body).await
}

async fn post_responses(State(state): State<Arc<EdgeState>>, body: Bytes) -> Response {
    post_openai(state, "/v1/responses", body).await
}

/// Build the Axum router exposing `/health`, `/mcp`, `/v1/models`, `/v1/chat/completions`, `/v1/responses`.
pub fn build_router(state: Arc<EdgeState>) -> Router {
    Router::new()
        .route("/health", get(get_health))
        .route("/mcp", post(post_mcp))
        .route("/v1/models", get(get_models))
        .route("/v1/chat/completions", post(post_chat_completions))
        .route("/v1/responses", post(post_responses))
        .with_state(state)
}

/// Bind and serve the HTTP gateway, refusing non-loopback hosts unless `allow_non_loopback == true` (`TST-016`).
pub async fn serve_http(config: EdgeConfig) -> Result<(), DurerError> {
    if !config.allow_non_loopback && !is_loopback_host(&config.host) {
        return Err(DurerError::UnauthorizedPeer(format!(
            "refusing non-loopback bind host '{}' without allow_non_loopback=true",
            config.host
        )));
    }
    let bind_host = if config.host == "localhost" {
        "127.0.0.1".to_string()
    } else {
        config.host.clone()
    };
    let addr: SocketAddr = format!("{bind_host}:{}", config.port)
        .parse()
        .map_err(|e| DurerError::InvalidInput(format!("invalid bind address: {e}")))?;
    let state = Arc::new(EdgeState::new(config)?);
    let listener = TcpListener::bind(addr).await?;
    axum::serve(listener, build_router(state))
        .await
        .map_err(DurerError::Io)
}
