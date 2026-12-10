---
id: ADR-0004
profile: durer-adr-v1
status: accepted
---

# ADR-0004: Dual-Witness Ed25519 + RFC-6962 BLAKE3 Merkle Commit Receipts

## Context
Single-verifier or unsigned weight updates permit correlated judge failures or mid-reload `vLLM` state corruption (`POST /update_weights` partial updates while `/health` returns 200).

## Decision
`Ring 0` (`durer-commitd`) requires two distinct registered Ed25519 witness signatures (`LeanParanoid` and `MechEval`), executes transactional `vLLM` `/pause` → sync → checksum verify → `/resume` with automated rollback, and logs every accepted commit into an RFC-6962 `BLAKE3` Merkle ledger.

## Falsifiability
Tested via 1,000 fault-injected sync cycles asserting zero corrupted serving events and rejection of single/duplicate/forged witnesses.
