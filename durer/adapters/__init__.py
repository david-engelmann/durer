"""Edge Rail: Unprivileged protocol adapters (MCP, OpenAI proxy, one-way shim exporter)."""

from durer.adapters.edge_rail import (
    DEFAULT_ALLOWED_ORIGINS,
    LOOPBACK_HOSTS,
    EdgeASGIApp,
    create_edge_app,
    export_portable_skill_md,
    handle_mcp_jsonrpc,
    is_origin_allowed,
    make_edge_http_server,
    run_mcp_stdio,
    serve_edge_http,
)

__all__ = [
    "DEFAULT_ALLOWED_ORIGINS",
    "EdgeASGIApp",
    "LOOPBACK_HOSTS",
    "create_edge_app",
    "export_portable_skill_md",
    "handle_mcp_jsonrpc",
    "is_origin_allowed",
    "make_edge_http_server",
    "run_mcp_stdio",
    "serve_edge_http",
]
