---
id: ADR-0010
profile: durer-adr-v1
status: accepted
---

# ADR-0010: Measured-TV Commit Certificates With Digest Binding (`v2`)

## Context
Earlier `v1` certificates (`SafeWeightCommit` in `formal_lean/DurerVerify/Challenge.lean`) verified that four measured rational metrics sat below configured thresholds. However, `SafeWeightCommit` carried an `epsLogitInfMax` field in `CommitEnvelope` that was only lower-bounded (`0 ≤ maxLogitShift`), never enforced against the candidate's measured logit shift, and the certificate did not bind the adapter's content digest or evaluation-cone digest. Under `ADR-0011` Amendment 1, training at the `drift_hot` schedule relies on measured mean total variation (`per_round_tv_cap` and `total_drift_tv_cap`) rather than the Pinsker KL bound.

## Decision
1. **Additive `v2` measured-TV certificate (`SafeMeasuredTVCommit`).** `formal_lean/DurerVerify/Challenge.lean` adds `MeasuredTVEnvelope`, `MeasuredTVCandidate`, and `SafeMeasuredTVCommit` alongside the unchanged `v1` definitions so every archived `v1` certificate continues compiling in CI. `SafeMeasuredTVCommit` omits the unenforced `epsLogitInfMax` field and checks `spectralBound`, `nullResidual`, `roundTv`, `totalTv`, `(roundsCompleted : ℚ) * perRoundTvCap ≤ totalDriftTvCap`, `minAnchors ≤ nAnchors`, and 64-hex lengths for both `adapterDigestBlake3` and `evalConeBlake3`.
2. **Direct chain theorem link.** When `drift_envelope == "total_tv_le_measured_chain"` and all measured-TV fields plus 64-hex `adapter_blake3` and `eval_cone_blake3` digests are present, Rust `generate_solution_lean` emits `Solution.lean` proving both `SafeMeasuredTVCommit` and `candidate_chain_bounded` (directly applying `DurerVerify.MultiRoundEnvelope.total_tv_le_measured_chain`), plus the anti-vacuity negative canary `candidate_rejects_bad_canary`.
3. **Offline verification CLI (`durer verify-certificate`).** `durer verify-certificate` checks `certificate_metrics.json`, optional `--adapter-dir` BLAKE3 file hashes and canonical `adapter_blake3`, optional `--solution` static gate and verbatim digest binding, and optional `--promotion` `eval_cone_blake3` agreement, failing closed with exit code `1` on any mismatch.
4. **Anchor sample size and honest drift reporting.** The flagship gate measures drift over `≥ 512` fixed anchor prompts and records `anchor_kl_ucb95` alongside point estimates. The empirical KL budget (`0.003362` nats default, `0.430336` nats `drift_hot` schedule knob) is documented as a training/selection knob rather than a logit-shift-enforced bound.

## Consequences
- Certificates emitted under `ADR-0011` Amendment 1 cannot be replayed against altered adapter weights or a different grader/row evaluation cone.
- All historical `v1` certificates under `docs/fleet/artifacts/` remain valid and continue passing CI without migration.
- `SafeWeightCommit` and `StrictLogitEnvelope` remain available for cumulative-KL runs that strictly enforce `maxLogitShift ≤ epsLogitInfMax`.

## Falsifiability
`daemon/durer/src/loop_core.rs` (`select_checkpoint_by_tv_and_measured_tv_solution`), `tests/test_certificate.py` (including `durer verify-certificate` tamper and cone-mismatch checks), `scripts/ci/check_lean_axioms.py` (compiling both `v1` and `v2` `Solution.lean` under the 3-axiom allowlist), and `.github/workflows/lean.yml` (`paranoid-multi-kernel` replay through `lean4lean`, `con-ron`, and `nanoda_bin`).
