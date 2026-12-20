# One-Way Client Shim Exporter

`durer-cli export-skill` writes a portable `SKILL.md` for client tools, with a `disable-model-invocation: true` guard. Durer itself never reads external IDE configuration files.

Implementation: [`durer/adapters/edge_rail.py`](../edge_rail.py) and [`daemon/durer-edge`](../../../daemon/durer-edge/).
