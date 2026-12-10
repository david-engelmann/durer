"""Ring-1 LeanParanoid Ed25519 witness signer bridging Lean 4 gates to durer-commitd."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

import numpy as np
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from durer.prover_agent.static_gate import (
    CommitEnvelopeCert,
    audit_comparator_config,
    audit_solution_source,
    verify_commit_envelope_numerics,
)
from durer.sync_plugins.vllm_lora_receipt_resolver import canonical_commit_message


class ComparatorRunner(Protocol):
    """Protocol for running `lake comparator --paranoid` over Challenge vs Solution."""

    def verify_solution(
        self, comparator_config: Path, solution_source: str
    ) -> tuple[bool, str]: ...


class LeanParanoidWitnessSigner:
    """Issues `LeanParanoid` Ed25519 witness attestations only after static + numeric gates."""

    def __init__(
        self,
        witness_id: str,
        signing_key: Ed25519PrivateKey,
        comparator_config: Path,
        comparator_runner: ComparatorRunner | None = None,
    ) -> None:
        self.witness_id = witness_id
        self._signing_key = signing_key
        self.comparator_config = comparator_config
        self.comparator_runner = comparator_runner

    def attest_and_sign(
        self,
        *,
        timescale: str,
        target_model: str,
        base_weight_version: int,
        artifact_digest_hex: str,
        solution_source: str,
        cert: CommitEnvelopeCert,
        w_base: np.ndarray,
        delta_cand: np.ndarray,
        k_anchor: np.ndarray,
        bad_canary_delta: np.ndarray,
        max_logit_shift: float,
    ) -> dict[str, str]:
        """Run comparator config audit, static gate, numeric gate, and sign commit message."""
        comp_audit = audit_comparator_config(self.comparator_config)
        if not comp_audit.passed:
            raise ValueError(f"comparator.json failed audit: {comp_audit.violations}")

        src_audit = audit_solution_source(solution_source)
        if not src_audit.passed:
            raise ValueError(f"Solution.lean failed static gate: {src_audit.violations}")

        if self.comparator_runner is not None:
            ok, msg = self.comparator_runner.verify_solution(
                self.comparator_config, solution_source
            )
            if not ok:
                raise ValueError(f"lake comparator --paranoid failed: {msg}")

        num_audit = verify_commit_envelope_numerics(
            cert,
            w_base=w_base,
            delta_cand=delta_cand,
            k_anchor=k_anchor,
            bad_canary_delta=bad_canary_delta,
            max_logit_shift=max_logit_shift,
        )
        if not num_audit.passed:
            raise ValueError(f"CommitEnvelope numerics failed: {num_audit.violations}")

        msg = canonical_commit_message(
            timescale, target_model, base_weight_version, artifact_digest_hex
        )
        sig_hex = self._signing_key.sign(msg).hex()
        return {
            "witness_id": self.witness_id,
            "role": "LeanParanoid",
            "signature_hex": sig_hex,
        }
