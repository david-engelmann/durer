"""Universal Edge Adapter Rail: thin ASGI/HTTP/stdio wrapper backed by compiled Rust."""

from __future__ import annotations

import asyncio
import json
import sys
from collections.abc import Awaitable, Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, TextIO

import httpx

from durer import __version__, _native
from durer.arch_registry import ARCH_REGISTRY
from durer.sync_plugins.adapter_attestation import query_commitd_head
from durer.tasks import list_tasks

DEFAULT_ALLOWED_ORIGINS = frozenset(
    {
        "http://127.0.0.1",
        "http://localhost",
        "https://127.0.0.1",
        "https://localhost",
    }
)

LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def is_origin_allowed(origin: str | None, allowed_origins: frozenset[str]) -> bool:
    """Validate Origin header against loopback allowlist via Rust `durer._native`."""
    return bool(_native.is_origin_allowed(origin, sorted(allowed_origins)))


def _build_version_resolver(
    get_weight_version: Callable[[], int] | None,
    commitd_socket: str | Path | None,
) -> Callable[[], int]:
    if get_weight_version is not None:
        return get_weight_version
    if commitd_socket is not None:
        sock_path = Path(commitd_socket)
        return lambda: int(query_commitd_head(sock_path)["weight_version"])
    return lambda: 0


def handle_mcp_jsonrpc(
    payload: dict[str, Any],
    *,
    get_weight_version: Callable[[], int],
    upstream_configured: bool = False,
) -> dict[str, Any]:
    """Dispatch stateless MCP JSON-RPC 2.0 requests via compiled Rust `durer._native`."""
    resp_json = _native.handle_mcp_jsonrpc_json(
        json.dumps(payload),
        __version__,
        int(get_weight_version()),
        bool(upstream_configured),
        list(list_tasks()),
    )
    return dict(json.loads(resp_json))


def run_mcp_stdio(
    *,
    get_weight_version: Callable[[], int] | None = None,
    commitd_socket: str | Path | None = None,
    upstream_configured: bool = False,
    stdin: TextIO | None = None,
    stdout: TextIO | None = None,
) -> int:
    """Serve newline-delimited MCP JSON-RPC 2.0 over stdio (logs never written to stdout)."""
    in_stream = stdin if stdin is not None else sys.stdin
    out_stream = stdout if stdout is not None else sys.stdout
    version_fn = _build_version_resolver(get_weight_version, commitd_socket)

    for raw_line in in_stream:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError as exc:
            resp: dict[str, Any] = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32700, "message": f"Parse error: {exc}"},
            }
        else:
            if not isinstance(req, dict):
                resp = {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32600, "message": "Invalid Request: expected JSON object"},
                }
            else:
                try:
                    resp = handle_mcp_jsonrpc(
                        req,
                        get_weight_version=version_fn,
                        upstream_configured=upstream_configured,
                    )
                except Exception as exc:
                    resp = {
                        "jsonrpc": "2.0",
                        "id": req.get("id"),
                        "error": {"code": -32603, "message": f"Internal error: {exc}"},
                    }
        out_stream.write(json.dumps(resp, separators=(",", ":")) + "\n")
        out_stream.flush()
    return 0


class EdgeASGIApp:
    """ASGI 3.0 Edge gateway exposing `/health`, `/mcp`, and pinned OpenAI endpoints."""

    def __init__(
        self,
        get_weight_version: Callable[[], int] | None,
        allowed_origins: frozenset[str],
        *,
        upstream_url: str | None = None,
        upstream_api_key: str | None = None,
        commitd_socket: str | Path | None = None,
        pinned_model: str | None = None,
        http_transport: httpx.AsyncBaseTransport | None = None,
        timeout_s: float = 120.0,
    ) -> None:
        self._commitd_socket = Path(commitd_socket) if commitd_socket is not None else None
        self._explicit_version_fn = get_weight_version
        self._version_fn = _build_version_resolver(get_weight_version, commitd_socket)
        self._allowed_origins = allowed_origins
        self._upstream_url = upstream_url.rstrip("/") if upstream_url else None
        self._upstream_api_key = upstream_api_key
        self._pinned_model = pinned_model
        self._http_transport = http_transport
        self._timeout_s = float(timeout_s)

    def get_head_info(self) -> dict[str, Any]:
        """Fetch latest committed `weight_version` (and Merkle metadata if commitd is active)."""
        if self._explicit_version_fn is None and self._commitd_socket is not None:
            head = query_commitd_head(self._commitd_socket)
            return {
                "weight_version": int(head["weight_version"]),
                "merkle_root_hex": head.get("merkle_root_hex"),
                "leaf_count": head.get("leaf_count"),
            }
        return {"weight_version": int(self._version_fn())}

    async def _proxy_upstream(
        self,
        *,
        method: str,
        path: str,
        raw_body: bytes,
        pinned_version: int,
        resp_headers: list[tuple[bytes, bytes]],
    ) -> tuple[int, Any]:
        assert self._upstream_url is not None
        url = f"{self._upstream_url}{path}"
        headers = {"X-Durer-Weight-Version": str(pinned_version)}
        if self._upstream_api_key:
            headers["Authorization"] = f"Bearer {self._upstream_api_key}"

        req_kwargs: dict[str, Any] = {"headers": headers}
        if method == "POST":
            req_json = json.loads(raw_body.decode("utf-8")) if raw_body else {}
            if self._pinned_model is not None and isinstance(req_json, dict):
                req_json["model"] = self._pinned_model
            req_kwargs["json"] = req_json

        try:
            async with httpx.AsyncClient(
                transport=self._http_transport,
                timeout=self._timeout_s,
            ) as client:
                upstream_resp = await client.request(method, url, **req_kwargs)
        except httpx.HTTPError as exc:
            return 502, {
                "detail": f"Upstream inference error: {exc}",
                "durer_weight_version": pinned_version,
            }

        resp_headers.append((b"x-durer-weight-version", str(pinned_version).encode("latin-1")))
        try:
            body_json = upstream_resp.json()
        except ValueError:
            return upstream_resp.status_code, {
                "detail": "Upstream returned non-JSON payload",
                "status_code": upstream_resp.status_code,
                "body": upstream_resp.text,
                "durer_weight_version": pinned_version,
            }
        if isinstance(body_json, dict):
            body_json["durer_weight_version"] = pinned_version
        return upstream_resp.status_code, body_json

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
        payload: Any

        try:
            if method == "GET" and path == "/health":
                head = self.get_head_info()
                payload = {
                    "status": "ok",
                    "weight_version": head["weight_version"],
                    "version": __version__,
                    "upstream_configured": self._upstream_url is not None,
                    "pinned_model": self._pinned_model,
                }
                if head.get("merkle_root_hex") is not None:
                    payload["merkle_root_hex"] = head["merkle_root_hex"]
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
                    payload = handle_mcp_jsonrpc(
                        req_json,
                        get_weight_version=lambda: int(self.get_head_info()["weight_version"]),
                        upstream_configured=self._upstream_url is not None,
                    )
            elif method == "GET" and path == "/v1/models":
                pinned_version = int(self.get_head_info()["weight_version"])
                if self._upstream_url is not None:
                    status, payload = await self._proxy_upstream(
                        method="GET",
                        path=path,
                        raw_body=raw_body,
                        pinned_version=pinned_version,
                        resp_headers=resp_headers,
                    )
                else:
                    models = [
                        {"id": mid, "object": "model", "owned_by": "durer"}
                        for mid in sorted(ARCH_REGISTRY)
                    ]
                    if self._pinned_model and self._pinned_model not in ARCH_REGISTRY:
                        models.insert(
                            0,
                            {
                                "id": self._pinned_model,
                                "object": "model",
                                "owned_by": "durer-pinned",
                            },
                        )
                    payload = {
                        "object": "list",
                        "data": models,
                        "durer_weight_version": pinned_version,
                    }
            elif method == "POST" and path in {"/v1/chat/completions", "/v1/responses"}:
                pinned_version = int(self.get_head_info()["weight_version"])
                if self._upstream_url is not None:
                    status, payload = await self._proxy_upstream(
                        method="POST",
                        path=path,
                        raw_body=raw_body,
                        pinned_version=pinned_version,
                        resp_headers=resp_headers,
                    )
                else:
                    req_json = json.loads(raw_body.decode("utf-8"))
                    model = self._pinned_model or str(req_json.get("model", "Qwen/Qwen3-8B"))
                    if path == "/v1/chat/completions":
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
                                        "content": (
                                            f"Served pinned to Ring-0 weight_version="
                                            f"{pinned_version}"
                                        ),
                                    },
                                    "finish_reason": "stop",
                                }
                            ],
                        }
                    else:
                        payload = {
                            "id": f"resp-durer-v{pinned_version}",
                            "object": "response",
                            "model": model,
                            "durer_weight_version": pinned_version,
                            "output_text": (
                                f"Served pinned to Ring-0 weight_version={pinned_version}"
                            ),
                        }
            else:
                status = 404
                payload = {"detail": "Not Found"}
        except json.JSONDecodeError as exc:
            status = 400
            payload = {"detail": f"Invalid JSON request body: {exc}"}

        encoded = json.dumps(payload).encode("utf-8")
        resp_headers.append((b"content-length", str(len(encoded)).encode("latin-1")))
        await send({"type": "http.response.start", "status": status, "headers": resp_headers})
        await send({"type": "http.response.body", "body": encoded, "more_body": False})


def create_edge_app(
    get_weight_version: Callable[[], int] | None = None,
    *,
    allowed_origins: frozenset[str] = DEFAULT_ALLOWED_ORIGINS,
    upstream_url: str | None = None,
    upstream_api_key: str | None = None,
    commitd_socket: str | Path | None = None,
    pinned_model: str | None = None,
    http_transport: httpx.AsyncBaseTransport | None = None,
    timeout_s: float = 120.0,
) -> EdgeASGIApp:
    """Create Edge Rail ASGI app exposing `/mcp` and OpenAI-compatible endpoints."""
    return EdgeASGIApp(
        get_weight_version,
        allowed_origins,
        upstream_url=upstream_url,
        upstream_api_key=upstream_api_key,
        commitd_socket=commitd_socket,
        pinned_model=pinned_model,
        http_transport=http_transport,
        timeout_s=timeout_s,
    )


def make_edge_http_server(
    app: EdgeASGIApp,
    host: str = "127.0.0.1",
    port: int = 8080,
    *,
    allow_remote: bool = False,
) -> ThreadingHTTPServer:
    """Bind a loopback-enforced `ThreadingHTTPServer` wrapping `EdgeASGIApp`."""
    if not allow_remote and not _native.is_loopback_host(host):
        raise ValueError(
            f"Refusing non-loopback Edge host {host!r} without allow_remote=True "
            "(ADR/Edge security policy binds strictly to loopback by default)"
        )

    class _EdgeHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            sys.stderr.write(f"[durer-edge] {format % args}\n")

        def _dispatch(self, method: str) -> None:
            length = int(self.headers.get("Content-Length", "0") or "0")
            body = self.rfile.read(length) if length > 0 else b""
            path_only, _, query_str = self.path.partition("?")
            raw_headers = [
                (k.lower().encode("latin-1"), v.encode("latin-1")) for k, v in self.headers.items()
            ]
            scope = {
                "type": "http",
                "asgi": {"version": "3.0"},
                "http_version": "1.1",
                "method": method,
                "path": path_only,
                "raw_path": path_only.encode("latin-1"),
                "query_string": query_str.encode("latin-1"),
                "headers": raw_headers,
            }

            sent_status = 500
            sent_headers: list[tuple[bytes, bytes]] = []
            sent_chunks: list[bytes] = []
            delivered = False

            async def _receive() -> dict[str, Any]:
                nonlocal delivered
                if delivered:
                    return {"type": "http.request", "body": b"", "more_body": False}
                delivered = True
                return {"type": "http.request", "body": body, "more_body": False}

            async def _send(event: dict[str, Any]) -> None:
                nonlocal sent_status, sent_headers
                if event["type"] == "http.response.start":
                    sent_status = int(event["status"])
                    sent_headers = list(event.get("headers", []))
                elif event["type"] == "http.response.body":
                    chunk = event.get("body") or b""
                    if chunk:
                        sent_chunks.append(bytes(chunk))

            asyncio.run(app(scope, _receive, _send))
            out_bytes = b"".join(sent_chunks)
            self.send_response(sent_status)
            has_cl = any(k.lower() == b"content-length" for k, _ in sent_headers)
            for hk, hv in sent_headers:
                self.send_header(hk.decode("latin-1"), hv.decode("latin-1"))
            if not has_cl:
                self.send_header("Content-Length", str(len(out_bytes)))
            self.end_headers()
            self.wfile.write(out_bytes)

        def do_GET(self) -> None:
            self._dispatch("GET")

        def do_POST(self) -> None:
            self._dispatch("POST")

    return ThreadingHTTPServer((host, port), _EdgeHandler)


def serve_edge_http(
    app: EdgeASGIApp,
    host: str = "127.0.0.1",
    port: int = 8080,
    *,
    allow_remote: bool = False,
) -> None:
    """Run blocking Edge HTTP server until KeyboardInterrupt."""
    server = make_edge_http_server(app, host=host, port=port, allow_remote=allow_remote)
    bound_host, bound_port = server.server_address[:2]
    sys.stderr.write(f"[durer-edge] listening on http://{bound_host}:{bound_port}\n")
    sys.stderr.flush()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def export_portable_skill_md(name: str, description: str, body: str) -> str:
    """One-way shim exporter emitting SKILL.md with `disable-model-invocation: true` guard."""
    return str(_native.export_portable_skill_md(name, description, body))


class AdaptiveExecutionRouter:
    """Inference-time compute router (`PR-090`): greedy -> repair -> execution-clustered vote."""

    def __init__(self, backend: Any, task: Any) -> None:
        self.backend = backend
        self.task = task

    def infer(
        self,
        example: dict[str, Any],
        *,
        model: str,
        max_tokens: int = 256,
        repair_turns: int = 1,
        vote_n: int = 1,
        min_agreement: float = 0.6,
        temperature: float = 0.7,
        calibrator: Any | None = None,
        confidence_threshold: float | None = None,
    ) -> dict[str, Any]:
        """Run 1 fast greedy pass, repairing only failing executions and voting if requested."""
        from durer.train.eval_gsm8k import execution_vote
        from durer.train.multiturn import format_repair_prompt

        sys_prompt = getattr(self.task, "system_instruction", None)
        if sys_prompt is None and "SYSTEM_INSTRUCTION" in type(self.task).__dict__:
            sys_prompt = str(type(self.task).__dict__["SYSTEM_INSTRUCTION"])
        err_fn = getattr(self.task, "execution_error", None)

        first = self.backend.generate_batch(
            [str(example["question"])],
            model=model,
            n=1,
            max_tokens=max_tokens,
            temperature=0.0,
            system_prompt=sys_prompt,
        )[0][0]
        turns_used = 1
        cur = first
        cur_err = err_fn(example, cur) if callable(err_fn) else None

        for _ in range(max(int(repair_turns), 0)):
            if cur_err is None:
                break
            r_prompt = format_repair_prompt(
                _SimplePromptTok(),
                self.task,
                example,
                prev_completion=cur,
                error_text=cur_err,
            )
            cur = self.backend.generate_batch(
                [r_prompt],
                model=model,
                n=1,
                max_tokens=max_tokens,
                temperature=0.0,
            )[0][0]
            turns_used += 1
            cur_err = err_fn(example, cur) if callable(err_fn) else None

        voted = False
        agreement = 1.0 if cur_err is None else 0.0
        cal_conf = (
            float(calibrator.predict(agreement)) if calibrator is not None else float(agreement)
        )
        need_vote = vote_n > 1 and hasattr(self.task, "execution_key")
        if need_vote and (
            cur_err is not None
            or (confidence_threshold is not None and cal_conf < float(confidence_threshold))
            or confidence_threshold is None
        ):
            candidates = self.backend.generate_batch(
                [str(example["question"])],
                model=model,
                n=int(vote_n),
                max_tokens=max_tokens,
                temperature=float(temperature),
                system_prompt=sys_prompt,
            )[0]
            win_idx, agreement = execution_vote(self.task, example, candidates)
            cur = candidates[win_idx]
            cur_err = err_fn(example, cur) if callable(err_fn) else None
            cal_conf = (
                float(calibrator.predict(agreement)) if calibrator is not None else float(agreement)
            )
            voted = True
            turns_used += 1

        thresh = (
            float(confidence_threshold)
            if confidence_threshold is not None
            else float(min_agreement)
        )
        return {
            "completion": cur,
            "turns_used": turns_used,
            "voted": voted,
            "agreement": round(float(agreement), 4),
            "calibrated_confidence": round(float(cal_conf), 4),
            "confident": cal_conf >= thresh and cur_err is None,
            "execution_ok": cur_err is None,
            "error": cur_err,
        }


class _SimplePromptTok:
    def apply_chat_template(
        self,
        msgs: list[dict[str, str]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        enable_thinking: bool = False,
    ) -> str:
        _ = tokenize, add_generation_prompt, enable_thinking
        return "\n".join(str(m["content"]) for m in msgs)


def benchmark_adaptive_router(
    router: AdaptiveExecutionRouter,
    examples: list[dict[str, Any]],
    *,
    model: str,
    max_tokens: int = 256,
    repair_turns: int = 1,
    vote_n: int = 1,
    calibrator: Any | None = None,
    confidence_threshold: float | None = None,
) -> dict[str, Any]:
    """Run `AdaptiveExecutionRouter.infer` over `examples` and report calibration metrics."""
    from durer.train.brier_cal import brier_score, compute_ece

    if not examples:
        raise ValueError("examples must be non-empty")

    confs: list[float] = []
    labels: list[float] = []
    turns: list[int] = []
    votes = 0
    exec_ok = 0

    for ex in examples:
        res = router.infer(
            ex,
            model=model,
            max_tokens=max_tokens,
            repair_turns=repair_turns,
            vote_n=vote_n,
            calibrator=calibrator,
            confidence_threshold=confidence_threshold,
        )
        ok = bool(router.task.is_correct(ex, res["completion"]))
        labels.append(1.0 if ok else 0.0)
        confs.append(float(res["calibrated_confidence"]))
        turns.append(int(res["turns_used"]))
        if res.get("voted"):
            votes += 1
        if res.get("execution_ok"):
            exec_ok += 1

    n = len(examples)
    return {
        "n": n,
        "accuracy": round(sum(labels) / n, 6),
        "execution_ok_rate": round(exec_ok / n, 6),
        "mean_turns": round(sum(turns) / n, 4),
        "vote_rate": round(votes / n, 6),
        "brier_score": round(brier_score(confs, labels), 6),
        "ece": round(compute_ece(confs, labels), 6),
    }
