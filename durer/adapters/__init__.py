"""Edge Rail: Unprivileged protocol adapters (MCP, OpenAI proxy, one-way shim exporter)."""

from durer.adapters.edge_rail import (
    DEFAULT_ALLOWED_ORIGINS,
    create_edge_app,
    export_portable_skill_md,
    handle_mcp_jsonrpc,
    is_origin_allowed,
)

__all__ = [
    "DEFAULT_ALLOWED_ORIGINS",
    "create_edge_app",
    "export_portable_skill_md",
    "handle_mcp_jsonrpc",
    "is_origin_allowed",
]
