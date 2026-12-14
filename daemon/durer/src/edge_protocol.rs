use std::path::Path;

use serde_json::{Map, Value, json};

use crate::arch_registry::all_model_specs;
use crate::attestation::verify_adapter_directory_receipt;
use crate::static_gate::{MAX_LEAN_TOKENS, audit_solution_source};

pub const DEFAULT_ALLOWED_ORIGINS: [&str; 4] = [
    "http://127.0.0.1",
    "http://localhost",
    "https://127.0.0.1",
    "https://localhost",
];

pub const LOOPBACK_HOSTS: [&str; 3] = ["127.0.0.1", "localhost", "::1"];

pub const REGISTERED_TASKS: [&str; 4] = ["gsm8k", "text2sql", "arithmetic", "code_pytest"];

/// Return true if `host` binds strictly to a loopback interface.
pub fn is_loopback_host(host: &str) -> bool {
    matches!(host.trim(), "127.0.0.1" | "localhost" | "::1")
}

/// Validate an HTTP `Origin` header against an allowlist (DNS rebinding guard).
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

/// Dispatch stateless MCP JSON-RPC 2.0 requests (`initialize`, `tools/list`, `tools/call`).
pub fn handle_mcp_jsonrpc_value(
    payload: &Value,
    server_version: &str,
    weight_version: u64,
    upstream_configured: bool,
    tasks: &[String],
) -> Value {
    let req_id = payload.get("id").cloned().unwrap_or(Value::Null);
    let method = payload.get("method").and_then(Value::as_str).unwrap_or("");
    let params = payload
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
                "serverInfo": { "name": "durer-mcp", "version": server_version },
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
                        "inputSchema": { "type": "object", "properties": {} }
                    },
                    {
                        "name": "durer.arch_list",
                        "description": "List registered Apache-2.0 open-weight checkpoints.",
                        "inputSchema": { "type": "object", "properties": {} }
                    },
                    {
                        "name": "durer.tasks",
                        "description": "List registered Durer evaluation/training task plugins.",
                        "inputSchema": { "type": "object", "properties": {} }
                    },
                    {
                        "name": "durer.status",
                        "description": "Return Durer Edge gateway status, Ring-0 weight_version, and tasks.",
                        "inputSchema": { "type": "object", "properties": {} }
                    },
                    {
                        "name": "durer.audit_lean",
                        "description": "Run out-of-process static AST & token security audit on Lean 4 source.",
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "source": { "type": "string" },
                                "allow_axioms": { "type": "boolean" }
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
                                "adapter_dir": { "type": "string" },
                                "ring0_pubkey_hex": { "type": "string" }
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
                        "content": [{ "type": "text", "text": format!("weight_version={weight_version}") }]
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
                        "result": { "content": [{ "type": "json", "json": Value::Object(models) }] }
                    })
                }
                "durer.tasks" => json!({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": { "content": [{ "type": "json", "json": { "tasks": tasks } }] }
                }),
                "durer.status" => json!({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{
                            "type": "json",
                            "json": {
                                "version": server_version,
                                "weight_version": weight_version,
                                "upstream_configured": upstream_configured,
                                "tasks": tasks,
                            }
                        }]
                    }
                }),
                "durer.audit_lean" => {
                    let Some(source) = args.get("source").and_then(Value::as_str) else {
                        return json!({
                            "jsonrpc": "2.0",
                            "id": req_id,
                            "error": { "code": -32602, "message": "Missing required string parameter 'source'" }
                        });
                    };
                    let allow_axioms = args
                        .get("allow_axioms")
                        .and_then(Value::as_bool)
                        .unwrap_or(false);
                    let audit = audit_solution_source(source, MAX_LEAN_TOKENS, allow_axioms);
                    json!({
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": { "content": [{ "type": "json", "json": audit }] }
                    })
                }
                "durer.verify_receipt" => {
                    let Some(ad_dir) = args.get("adapter_dir").and_then(Value::as_str) else {
                        return json!({
                            "jsonrpc": "2.0",
                            "id": req_id,
                            "error": { "code": -32602, "message": "Missing required string parameter 'adapter_dir'" }
                        });
                    };
                    let Some(pk) = args.get("ring0_pubkey_hex").and_then(Value::as_str) else {
                        return json!({
                            "jsonrpc": "2.0",
                            "id": req_id,
                            "error": { "code": -32602, "message": "Missing required string parameter 'ring0_pubkey_hex'" }
                        });
                    };
                    match verify_adapter_directory_receipt(pk, Path::new(ad_dir), None, None) {
                        Ok(verified) => json!({
                            "jsonrpc": "2.0",
                            "id": req_id,
                            "result": { "content": [{ "type": "json", "json": verified }] }
                        }),
                        Err(err) => json!({
                            "jsonrpc": "2.0",
                            "id": req_id,
                            "error": { "code": -32001, "message": err.to_string() }
                        }),
                    }
                }
                other => json!({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": { "code": -32601, "message": format!("Unknown tool: '{other}'") }
                }),
            }
        }
        other => json!({
            "jsonrpc": "2.0",
            "id": req_id,
            "error": { "code": -32601, "message": format!("Unknown method: '{other}'") }
        }),
    }
}

/// One-way shim exporter emitting portable `SKILL.md` with `disable-model-invocation: true` guard.
pub fn export_portable_skill_md(name: &str, description: &str, body: &str) -> String {
    format!(
        "---\nname: {name}\ndescription: {description}\ndisable-model-invocation: true\n---\n\n{}\n",
        body.trim()
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn origin_and_mcp_dispatch_and_skill_export() {
        let allowed: Vec<String> = DEFAULT_ALLOWED_ORIGINS
            .iter()
            .map(|s| (*s).to_string())
            .collect();
        assert!(is_origin_allowed(None, &allowed));
        assert!(is_origin_allowed(Some("http://127.0.0.1:8080/"), &allowed));
        assert!(!is_origin_allowed(Some("https://evil.example"), &allowed));
        assert!(is_loopback_host("127.0.0.1"));
        assert!(!is_loopback_host("0.0.0.0"));

        let tasks: Vec<String> = REGISTERED_TASKS.iter().map(|s| (*s).to_string()).collect();
        let init = handle_mcp_jsonrpc_value(
            &json!({"jsonrpc": "2.0", "id": 1, "method": "initialize"}),
            "0.4.0",
            9,
            true,
            &tasks,
        );
        assert_eq!(init["result"]["protocolVersion"], "2026-07-28");

        let head = handle_mcp_jsonrpc_value(
            &json!({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "durer.head"}}),
            "0.4.0",
            9,
            true,
            &tasks,
        );
        assert_eq!(head["result"]["content"][0]["text"], "weight_version=9");

        let skill = export_portable_skill_md("durer-audit", "Audit gate", "  run cli gate  ");
        assert!(skill.contains("disable-model-invocation: true"));
        assert!(skill.ends_with("run cli gate\n"));
    }
}
