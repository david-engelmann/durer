## Summary

Describe the change and link any affected `REQ-*`, `CTR-*`, or `TST-*` identifiers in `docs/specs/`.

## Checklist

- [ ] `make launch-check` passes (Rust fmt, clippy and tests, `cargo deny`, ruff, pytest, the power calculator and a loop dry run)
- [ ] New results come with their artifacts under `docs/fleet/artifacts/` and a section in `docs/fleet/TRAINING_RESULTS.md`
- [ ] No external IDE or assistant files added (`.agents/`, `.claude/`, `.opencode/`, `.pi/`, `GEMINI.md`, `AGENTS.md`, `CLAUDE.md`, `GROK.md`)
