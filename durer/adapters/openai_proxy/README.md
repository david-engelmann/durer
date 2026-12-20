# OpenAI-Compatible Inference Proxy

Read-only HTTP proxy (`/v1/responses`, `/v1/chat/completions`, `/v1/models`) pinned to the latest `weight_version` committed by Ring 0, with no write access to Rings 0–2. Start it with `durer serve --upstream <url>`.

Implementation: [`durer/adapters/edge_rail.py`](../edge_rail.py) and [`daemon/durer-edge`](../../../daemon/durer-edge/).
