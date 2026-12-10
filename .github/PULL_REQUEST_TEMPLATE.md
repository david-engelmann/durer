## Summary

Describe the change and link any affected `REQ-*`, `CTR-*`, or `TST-*` identifiers in `docs/specs/`.

## Checklist

- [ ] `cargo fmt --all -- --check` and `cargo clippy --workspace --all-targets -- -D warnings` pass
- [ ] `cargo test --workspace` passes
- [ ] `ruff check durer tests` and `ruff format --check durer tests` pass
- [ ] `pytest -v` passes (including `test_spec_traceability.py` and `test_isolation_manifests.py`)
- [ ] Zero external IDE files (`.agents/`, `.claude/`, `.opencode/`, `GEMINI.md`, `AGENTS.md`) added
