# Contributing to Durer (`durer`)

## Development Setup

1. Install Rust (via `rustup`) and Python `>= 3.11`:
   ```bash
   pip install -e ".[dev]"
   ```
2. Run formatting, linting, and tests via `make`:
   ```bash
   make fmt
   make lint
   make test
   make launch-check
   ```

## Engineering Rules

- **Single-Direction Spec Traceability**: Requirements (`REQ-*` in `PRD-001`) map to Contracts (`CTR-*` in `SDD`/`TSD`), which map to Acceptance Scenarios (`TST-*` in `BDD-001`). Run `pytest tests/test_spec_traceability.py` to validate.
- **Zero External IDE Artifacts**: Never commit `.agents/`, `.claude/`, `.opencode/`, `.pi/`, `GEMINI.md`, `AGENTS.md`, `CLAUDE.md`, or `GROK.md` files; CI enforces their absence.
- **Fail-Closed Confinement**: Never add `--best-effort` fallbacks to `durer-sandbox` or weaken container `NetworkPolicy` / `seccomp` rules.
- **Permissive Licensing**: All registered foundation checkpoints must carry `Apache-2.0`, and dependencies must comply with `deny.toml`.
