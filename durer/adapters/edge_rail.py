"""Universal Edge Adapter Rail: MCP (stdio & 2026-07-28 HTTP), OpenAI proxy, shim exporter."""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from dataclasses import asdict
from typing import Any

from durer import __version__
from durer.arch_registry import ARCH_REGISTRY

DEFAULT_ALLOWED_ORIGINS = frozenset(
    {
        "http://127.0.0.1",
        "http://localhost",
        "https://127.0.0.1",
        "https://localhost",
    }
)


def is_origin_allowed(origin: str | None, allowed_origins: frozenset[str]) -> bool:
    """Validate Origin header against loopback allowlist (DNS rebinding protection)."""
    if origin is None:
        return True
    stripped = origin.strip().rstrip("/")
    for allowed in allowed_origins:
        if stripped == allowed or stripped.startswith(f"{allowed}:"):
            return True
    return False


def handle_mcp_jsonrpc(
    payload: dict[str, Any],
    *,
    get_weight_version: Callable[[], int],
) -> dict[str, Any]:
    """Dispatch stateless MCP JSON-RPC 2.0 requests (`initialize`, `tools/list`, `tools/call`)."""
    req_id = payload.get("id")
    method = payload.get("method")
    params = payload.get("params") or {}

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": "2026-07-28",
                "serverInfo": {"name": "durer-mcp", "version": __version__},
                "capabilities": {"tools": {}},
            },
        }

    if method == "tools/list":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "tools": [
                    {
                        "name": "durer.head",
                        "description": "Return latest Ring-0 committed weight_version.",
                        "inputSchema": {"type": "object", "properties": {}},
                    },
                    {
                        "name": "durer.arch_list",
                        "description": "List registered Apache-2.0 open-weight checkpoints.",
                        "inputSchema": {"type": "object", "properties": {}},
                    },
                ]
            },
        }

    if method == "tools/call":
        tool_name = params.get("name")
        if tool_name == "durer.head":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": f"weight_version={get_weight_version()}"}]
                },
            }
        if tool_name == "durer.arch_list":
            models = {k: asdict(v) for k, v in ARCH_REGISTRY.items()}
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"content": [{"type": "json", "json": models}]},
            }
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Unknown tool: {tool_name!r}"},
        }

    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Unknown method: {method!r}"},
    }


class EdgeASGIApp:
    """Zero-dependency ASGI 3.0 application exposing `/health`, `/mcp`, and OpenAI endpoints."""

    def __init__(
        self,
        get_weight_version: Callable[[], int],
        allowed_origins: frozenset[str],
    ) -> None:
        self._version_fn = get_weight_version
        self._allowed_origins = allowed_origins

    async def __call__(
        self,
        scope: dict[str, Any],
        receive: Callable[[], Awaitable[dict[str, Any]]],
        send: Callable[[dict[str, Any]], Awaitable[None]],
    ) -> None:
        if scope["type"] != "http":
            return

        method = str(scope.get("method", "GET")).upper()
        path = str(scope.get("path", "/"))
        headers = {
            k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope.get("headers", [])
        }

        body_chunks: list[bytes] = []
        while True:
            event = await receive()
            if event.get("body"):
                body_chunks.append(bytes(event["body"]))
            if not event.get("more_body", False):
                break
        raw_body = b"".join(body_chunks)

        status = 200
        resp_headers: list[tuple[bytes, bytes]] = [(b"content-type", b"application/json")]
        payload: dict[str, Any]

        if method == "GET" and path == "/health":
            payload = {
                "status": "ok",
                "weight_version": self._version_fn(),
                "version": __version__,
            }
        elif method == "POST" and path == "/mcp":
            origin = headers.get("origin")
            if not is_origin_allowed(origin, self._allowed_origins):
                status = 403
                payload = {"detail": "Forbidden Origin"}
            else:
                req_json = json.loads(raw_body.decode("utf-8"))
                rpc_method = str(req_json.get("method", ""))
                resp_headers.append((b"mcp-method", rpc_method.encode("latin-1")))
                if rpc_method == "tools/call":
                    tname = str((req_json.get("params") or {}).get("name", ""))
                    resp_headers.append((b"mcp-name", tname.encode("latin-1")))
                payload = handle_mcp_jsonrpc(req_json, get_weight_version=self._version_fn)
        elif method == "POST" and path == "/v1/chat/completions":
            req_json = json.loads(raw_body.decode("utf-8"))
            model = str(req_json.get("model", "Qwen/Qwen3-8B"))
            pinned_version = self._version_fn()
            payload = {
                "id": f"chatcmpl-durer-v{pinned_version}",
                "object": "chat.completion",
                "model": model,
                "durer_weight_version": pinned_version,
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": f"Served pinned to Ring-0 weight_version={pinned_version}",
                        },
                        "finish_reason": "stop",
                    }
                ],
            }
        elif method == "POST" and path == "/v1/responses":
            req_json = json.loads(raw_body.decode("utf-8"))
            model = str(req_json.get("model", "Qwen/Qwen3-8B"))
            pinned_version = self._version_fn()
            payload = {
                "id": f"resp-durer-v{pinned_version}",
                "object": "response",
                "model": model,
                "durer_weight_version": pinned_version,
                "output_text": f"Served pinned to Ring-0 weight_version={pinned_version}",
            }
        else:
            status = 404
            payload = {"detail": "Not Found"}

        encoded = json.dumps(payload).encode("utf-8")
        resp_headers.append((b"content-length", str(len(encoded)).encode("latin-1")))
        await send({"type": "http.response.start", "status": status, "headers": resp_headers})
        await send({"type": "http.response.body", "body": encoded, "more_body": False})


def create_edge_app(
    get_weight_version: Callable[[], int] | None = None,
    *,
    allowed_origins: frozenset[str] = DEFAULT_ALLOWED_ORIGINS,
) -> Any:
    """Create read-only Edge Rail ASGI app exposing `/mcp` and OpenAI-compatible endpoints."""
    version_fn = get_weight_version or (lambda: 0)
    try:
        from fastapi import FastAPI, Header, HTTPException, Request, Response

        app = FastAPI(title="Dürer Edge Adapter Rail", version=__version__)

        @app.get("/health")
        def health() -> dict[str, Any]:
            return {"status": "ok", "weight_version": version_fn(), "version": __version__}

        @app.post("/mcp")
        async def mcp_endpoint(
            request: Request,
            response: Response,
            origin: str | None = Header(default=None),
        ) -> dict[str, Any]:
            if not is_origin_allowed(origin, allowed_origins):
                raise HTTPException(status_code=403, detail="Forbidden Origin")
            body = await request.json()
            method = str(body.get("method", ""))
            response.headers["Mcp-Method"] = method
            if method == "tools/call":
                tool_name = str((body.get("params") or {}).get("name", ""))
                response.headers["Mcp-Name"] = tool_name
            return handle_mcp_jsonrpc(body, get_weight_version=version_fn)

        @app.post("/v1/chat/completions")
        async def chat_completions(request: Request) -> dict[str, Any]:
            body = await request.json()
            model = str(body.get("model", "Qwen/Qwen3-8B"))
            pinned_version = version_fn()
            return {
                "id": f"chatcmpl-durer-v{pinned_version}",
                "object": "chat.completion",
                "model": model,
                "durer_weight_version": pinned_version,
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": f"Served pinned to Ring-0 weight_version={pinned_version}",
                        },
                        "finish_reason": "stop",
                    }
                ],
            }

        @app.post("/v1/responses")
        async def responses_endpoint(request: Request) -> dict[str, Any]:
            body = await request.json()
            model = str(body.get("model", "Qwen/Qwen3-8B"))
            pinned_version = version_fn()
            return {
                "id": f"resp-durer-v{pinned_version}",
                "object": "response",
                "model": model,
                "durer_weight_version": pinned_version,
                "output_text": f"Served pinned to Ring-0 weight_version={pinned_version}",
            }

        return app
    except (ImportError, TypeError):
        return EdgeASGIApp(version_fn, allowed_origins)


def export_portable_skill_md(name: str, description: str, body: str) -> str:
    """One-way shim exporter emitting SKILL.md with `disable-model-invocation: true` guard."""
    return (
        "---\n"
        f"name: {name}\n"
        f"description: {description}\n"
        "disable-model-invocation: true\n"
        "---\n\n"
        f"{body.strip()}\n"
    )
