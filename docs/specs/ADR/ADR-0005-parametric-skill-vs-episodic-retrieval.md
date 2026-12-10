---
id: ADR-0005
profile: durer-adr-v1
status: accepted
---

# ADR-0005: Separate Parametric Skill Compilation from Non-Parametric Episodic Retrieval

## Context
June 2026 Leonard Project replications demonstrated that compiling raw documents into parametric weights or `Cartridges` KV prefixes scores 8% vs 92% for plain retrieval on exact biographical/factual recall.

## Decision
`τ₄` `Cartridges` and `Prompt Pursuit` are strictly limited to procedural patterns, tool schemas, and domain framing; exact episodic facts, commit hashes, and timestamps remain in content-addressed retrieval alongside parametric adapters.

## Falsifiability
Substrate routing rejects episodic/hash datasets targeting parametric `Cartridges` compilation.
