# MCP Adapter (`stdio` & Streamable HTTP `2026-07-28`)

Edge adapter bound to `127.0.0.1`. It validates `Origin` (`HTTP 403 Forbidden` on a mismatch) and routes unprivileged client requests to the latest `weight_version` committed by Ring 0. Start it with `durer serve`.

Implementation: [`durer/adapters/edge_rail.py`](../edge_rail.py) and [`daemon/durer-edge`](../../../daemon/durer-edge/).
