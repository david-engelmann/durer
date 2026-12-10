# MCP Adapter (`stdio` & Streamable HTTP `2026-07-28`)

Phase 6 edge adapter bound strictly to `127.0.0.1`, enforcing `Origin` validation (`HTTP 403 Forbidden` on mismatched origins) and routing unprivileged client requests to the latest Ring-0 committed `weight_version`.
