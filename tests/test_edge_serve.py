"""Tests for live Edge Rail upstream proxy, commitd head pinning, MCP stdio, and `durer serve`."""

from __future__ import annotations

import asyncio
import io
import json
import threading
import urllib.request

import httpx
import pytest

from durer.adapters.edge_rail import (
    create_edge_app,
    make_edge_http_server,
    run_mcp_stdio,
)
from durer.cli import main as cli_main


def test_edge_upstream_proxy_pins_model_and_weight_version() -> None:
    seen_requests: list[tuple[str, str, dict[str, str], dict | None]] = []

    def _upstream_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8")) if request.content else None
        seen_requests.append((request.method, request.url.path, dict(request.headers), body))
        if request.url.path == "/v1/models":
            return httpx.Response(
                200,
                json={"object": "list", "data": [{"id": "adapter-v4"}]},
            )
        if request.url.path == "/v1/chat/completions":
            return httpx.Response(
                200,
                json={
                    "id": "chatcmpl-upstream",
                    "object": "chat.completion",
                    "model": body["model"],
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "SELECT 1;"},
                            "finish_reason": "stop",
                        }
                    ],
                },
            )
        return httpx.Response(
            200,
            json={
                "id": "resp-upstream",
                "object": "response",
                "model": body["model"],
                "output_text": "SELECT 1;",
            },
        )

    app = create_edge_app(
        get_weight_version=lambda: 4,
        upstream_url="http://vllm.local:8000",
        upstream_api_key="test-token",
        pinned_model="durer-r04",
        http_transport=httpx.MockTransport(_upstream_handler),
    )

    async def _exercise() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
            health = await client.get("/health")
            assert health.status_code == 200
            assert health.json()["upstream_configured"] is True
            assert health.json()["pinned_model"] == "durer-r04"

            models = await client.get("/v1/models")
            assert models.status_code == 200
            assert models.headers["x-durer-weight-version"] == "4"
            assert models.json()["durer_weight_version"] == 4

            chat = await client.post(
                "/v1/chat/completions",
                json={"model": "client-requested", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert chat.status_code == 200
            assert chat.headers["x-durer-weight-version"] == "4"
            assert chat.json()["durer_weight_version"] == 4
            assert chat.json()["model"] == "durer-r04"
            assert chat.json()["choices"][0]["message"]["content"] == "SELECT 1;"

            resp = await client.post(
                "/v1/responses",
                json={"model": "client-requested", "input": "hi"},
            )
            assert resp.status_code == 200
            assert resp.json()["durer_weight_version"] == 4
            assert resp.json()["output_text"] == "SELECT 1;"

            # New MCP tools report registered tasks and gateway status
            tasks_resp = await client.post(
                "/mcp",
                headers={"Origin": "http://127.0.0.1:8080"},
                json={
                    "jsonrpc": "2.0",
                    "id": 10,
                    "method": "tools/call",
                    "params": {"name": "durer.tasks"},
                },
            )
            assert tasks_resp.status_code == 200
            assert "text2sql" in tasks_resp.json()["result"]["content"][0]["json"]["tasks"]

            status_resp = await client.post(
                "/mcp",
                headers={"Origin": "http://localhost:3000"},
                json={
                    "jsonrpc": "2.0",
                    "id": 11,
                    "method": "tools/call",
                    "params": {"name": "durer.status"},
                },
            )
            status_obj = status_resp.json()["result"]["content"][0]["json"]
            assert status_obj["weight_version"] == 4
            assert status_obj["upstream_configured"] is True

    asyncio.run(_exercise())

    assert len(seen_requests) == 3
    for _, _, headers, _ in seen_requests:
        assert headers["authorization"] == "Bearer test-token"
        assert headers["x-durer-weight-version"] == "4"


def test_edge_upstream_transport_failure_returns_502() -> None:
    def _failing_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    app = create_edge_app(
        get_weight_version=lambda: 2,
        upstream_url="http://127.0.0.1:59999",
        http_transport=httpx.MockTransport(_failing_handler),
    )

    async def _exercise() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
            res = await client.post(
                "/v1/chat/completions",
                json={"model": "Qwen/Qwen3-8B", "messages": []},
            )
            assert res.status_code == 502
            assert res.json()["durer_weight_version"] == 2

    asyncio.run(_exercise())


def test_mcp_stdio_roundtrip_and_parse_error() -> None:
    in_buf = io.StringIO(
        "\n"
        + json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
        + "\n"
        + "{not-json}\n"
        + json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "durer.head"},
            }
        )
        + "\n"
    )
    out_buf = io.StringIO()
    rc = run_mcp_stdio(
        get_weight_version=lambda: 9,
        upstream_configured=True,
        stdin=in_buf,
        stdout=out_buf,
    )
    assert rc == 0
    lines = [json.loads(line) for line in out_buf.getvalue().splitlines() if line.strip()]
    assert len(lines) == 3
    assert lines[0]["result"]["protocolVersion"] == "2026-07-28"
    assert lines[1]["error"]["code"] == -32700
    assert lines[2]["result"]["content"][0]["text"] == "weight_version=9"


def test_edge_http_server_enforces_loopback_and_serves_live_requests() -> None:
    app = create_edge_app(get_weight_version=lambda: 5)
    with pytest.raises(ValueError, match="loopback"):
        make_edge_http_server(app, host="0.0.0.0", port=0)

    server = make_edge_http_server(app, host="127.0.0.1", port=0)
    port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as resp:
            assert resp.status == 200
            data = json.loads(resp.read().decode("utf-8"))
            assert data["weight_version"] == 5

        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=json.dumps({"model": "Qwen/Qwen3-0.6B", "messages": []}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            assert resp.status == 200
            chat = json.loads(resp.read().decode("utf-8"))
            assert chat["durer_weight_version"] == 5
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_cli_serve_help_exposes_expected_flags(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        cli_main(["serve", "--help"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert "--upstream" in out
    assert "--commitd-socket" in out
    assert "--stdio" in out
