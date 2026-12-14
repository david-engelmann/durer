use std::io::Cursor;
use std::sync::Arc;

use axum::http::StatusCode;
use axum::routing::{get, post};
use axum::{Json, Router};
use durer_edge::{EdgeConfig, EdgeState, build_router, run_mcp_stdio, serve_http};
use serde_json::{Value, json};
use tokio::net::TcpListener;

async fn spawn_edge(cfg: EdgeConfig, version: u64) -> String {
    let state = Arc::new(EdgeState::new(cfg).unwrap().with_override_version(version));
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(listener, build_router(state)).await;
    });
    format!("http://{addr}")
}

#[tokio::test]
async fn mcp_origin_guard_accept_check_and_tools_work_end_to_end() {
    let base = spawn_edge(EdgeConfig::default(), 7).await;
    let client = reqwest::Client::new();

    // Health exposes weight_version and X-Durer-Weight-Version
    let health = client.get(format!("{base}/health")).send().await.unwrap();
    assert_eq!(health.status(), StatusCode::OK);
    assert_eq!(
        health
            .headers()
            .get("x-durer-weight-version")
            .unwrap()
            .to_str()
            .unwrap(),
        "7"
    );
    let h_json: Value = health.json().await.unwrap();
    assert_eq!(h_json["weight_version"], 7);

    // DNS rebinding guard: evil Origin rejected 403 (TST-016)
    let bad = client
        .post(format!("{base}/mcp"))
        .header("Origin", "https://evil.example")
        .json(&json!({"jsonrpc":"2.0","id":1,"method":"initialize"}))
        .send()
        .await
        .unwrap();
    assert_eq!(bad.status(), StatusCode::FORBIDDEN);

    // Disallowed Accept header rejected 406
    let bad_accept = client
        .post(format!("{base}/mcp"))
        .header("Origin", "http://127.0.0.1:8420")
        .header("Accept", "text/xml")
        .json(&json!({"jsonrpc":"2.0","id":1,"method":"initialize"}))
        .send()
        .await
        .unwrap();
    assert_eq!(bad_accept.status(), StatusCode::NOT_ACCEPTABLE);

    // Allowed loopback origin + tools/call durer.audit_lean
    let good = client
        .post(format!("{base}/mcp"))
        .header("Origin", "http://localhost:3000")
        .json(&json!({
            "jsonrpc": "2.0",
            "id": 42,
            "method": "tools/call",
            "params": {
                "name": "durer.audit_lean",
                "arguments": {"source": "theorem bad : True := by sorry"}
            }
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(good.status(), StatusCode::OK);
    assert_eq!(
        good.headers().get("mcp-method").unwrap().to_str().unwrap(),
        "tools/call"
    );
    assert_eq!(
        good.headers().get("mcp-name").unwrap().to_str().unwrap(),
        "durer.audit_lean"
    );
    let body: Value = good.json().await.unwrap();
    assert_eq!(body["result"]["content"][0]["json"]["passed"], false);
}

#[tokio::test]
async fn openai_proxy_pins_model_injects_weight_version_and_fails_502_when_down() {
    let mock_router = Router::new()
        .route(
            "/v1/models",
            get(|| async { Json(json!({"object":"list","data":[{"id":"upstream-model"}]})) }),
        )
        .route(
            "/v1/chat/completions",
            post(|Json(payload): Json<Value>| async move {
                Json(json!({
                    "id": "mock-1",
                    "echo_model": payload["model"],
                    "choices": [{"index":0,"message":{"role":"assistant","content":"ok"}}]
                }))
            }),
        );
    let mock_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let mock_addr = mock_listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(mock_listener, mock_router).await;
    });

    let cfg = EdgeConfig {
        upstream_url: Some(format!("http://{mock_addr}")),
        pinned_model: Some("Qwen/Qwen3-0.6B".to_string()),
        ..EdgeConfig::default()
    };
    let base = spawn_edge(cfg, 19).await;
    let client = reqwest::Client::new();

    let resp = client
        .post(format!("{base}/v1/chat/completions"))
        .json(&json!({"model":"other-model","messages":[{"role":"user","content":"hi"}]}))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(
        resp.headers()
            .get("x-durer-weight-version")
            .unwrap()
            .to_str()
            .unwrap(),
        "19"
    );
    let data: Value = resp.json().await.unwrap();
    assert_eq!(data["echo_model"], "Qwen/Qwen3-0.6B");
    assert_eq!(data["durer_weight_version"], 19);

    // Closed upstream port returns HTTP 502 Bad Gateway
    let closed_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let closed_port = closed_listener.local_addr().unwrap().port();
    drop(closed_listener);
    let down_cfg = EdgeConfig {
        upstream_url: Some(format!("http://127.0.0.1:{closed_port}")),
        ..EdgeConfig::default()
    };
    let down_base = spawn_edge(down_cfg, 3).await;
    let err_resp = client
        .get(format!("{down_base}/v1/models"))
        .send()
        .await
        .unwrap();
    assert_eq!(err_resp.status(), StatusCode::BAD_GATEWAY);
}

#[tokio::test]
async fn non_loopback_bind_refused_without_explicit_opt_in() {
    let cfg = EdgeConfig {
        host: "0.0.0.0".to_string(),
        allow_non_loopback: false,
        ..EdgeConfig::default()
    };
    assert!(serve_http(cfg).await.is_err());
}

#[test]
fn mcp_stdio_handles_requests_and_parse_errors_cleanly() {
    let state = EdgeState::new(EdgeConfig::default())
        .unwrap()
        .with_override_version(11);
    let input = concat!(
        "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\"}\n",
        "{not-json\n",
        "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/call\",\"params\":{\"name\":\"durer.head\"}}\n"
    );
    let mut out = Vec::new();
    run_mcp_stdio(Cursor::new(input.as_bytes()), &mut out, &state).unwrap();
    let lines: Vec<Value> = String::from_utf8(out)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(lines.len(), 3);
    assert_eq!(lines[0]["result"]["protocolVersion"], "2026-07-28");
    assert_eq!(lines[1]["error"]["code"], -32700);
    assert_eq!(
        lines[2]["result"]["content"][0]["text"],
        "weight_version=11"
    );
}
